"""Self-exclusion stage: keep v_i out of the aggregate inside attention rather than projecting it out."""
import json
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from xsa.evaluate import comparison_hash
from xsa.initialize import architecture
from xsa.model import (GPT, SELF_EXCLUSION_MODES, ModelConfig, exclude_self_attention, operator_metadata,
                       project)

SMALL = dict(vocab_size=64, n_layers=4, d_model=32, n_heads=2, head_dim=16, seq_len=16)
KINDS = tuple(SELF_EXCLUSION_MODES)


def qkv(seed=0, shape=(2, 3, 9, 8), dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(*shape, generator=g, dtype=dtype) for _ in range(3)]


def reference(q, k, v, mode):
    """Explicit per-row softmax, written independently of the SDPA mask construction."""
    t, d = q.size(-2), q.size(-1)
    s = (q @ k.transpose(-1, -2)) / math.sqrt(d)
    out = torch.zeros_like(q)
    for i in range(t):
        e = s[..., i, :i + 1].exp()                      # scores for j <= i
        other = e[..., :i]                               # j < i
        if mode == 'mask':
            if i == 0:
                out[..., 0, :] = v[..., 0, :]
                continue
            w, den = other, other.sum(-1, keepdim=True)
        elif mode == 'mask_null':
            w, den = other, 1 + other.sum(-1, keepdim=True)
        elif mode == 'zero':
            w, den = other, e.sum(-1, keepdim=True)
        out[..., i, :] = (w / den).unsqueeze(-2).matmul(v[..., :i, :]).squeeze(-2) if i else 0
    return out


@pytest.mark.parametrize('mode', ['mask', 'mask_null', 'zero'])
def test_matches_explicit_reference_and_never_uses_own_value(mode):
    q, k, v = qkv()
    y = exclude_self_attention(q, k, v, mode)
    torch.testing.assert_close(y, reference(q, k, v, mode), atol=1e-10, rtol=1e-10)
    # Changing v_i must not change y_i (beyond position 0 in "mask", which keeps self).
    v2 = v.clone(); v2[..., 4, :] += 100
    torch.testing.assert_close(exclude_self_attention(q, k, v2, mode)[..., 4, :], y[..., 4, :])
    # Causality: future tokens cannot change earlier outputs.
    q3, k3, v3 = [x.clone() for x in (q, k, v)]
    for x in (q3, k3, v3): x[..., 6:, :] += 20
    torch.testing.assert_close(exclude_self_attention(q3, k3, v3, mode)[..., :6, :], y[..., :6, :])


def test_position_zero_conventions_and_mode_relations():
    q, k, v = qkv(1)
    torch.testing.assert_close(exclude_self_attention(q, k, v, 'mask')[..., 0, :], v[..., 0, :])
    for mode in ('mask_null', 'zero'):
        assert exclude_self_attention(q, k, v, mode)[..., 0, :].abs().max() == 0
    # Zero-self is masked attention scaled by (1 - a_ii); its weights sum to < 1.
    y_mask, y_zero = exclude_self_attention(q, k, v, 'mask'), exclude_self_attention(q, k, v, 'zero')
    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
    a_ii = s.masked_fill(~torch.ones(9, 9, dtype=torch.bool).tril(), -float('inf')).softmax(-1).diagonal(dim1=-2, dim2=-1)
    torch.testing.assert_close(y_zero[..., 1:, :], (1 - a_ii[..., 1:, None]) * y_mask[..., 1:, :])


@pytest.mark.parametrize('mode', ['mask', 'mask_null', 'zero'])
def test_gradcheck(mode):
    q, k, v = [x[:1, :1, :5, :4].clone().requires_grad_() for x in qkv(2)]
    assert torch.autograd.gradcheck(lambda q, k, v: exclude_self_attention(q, k, v, mode), (q, k, v))


@pytest.mark.parametrize('kind', KINDS)
def test_types_validate_keep_parameters_and_train(kind):
    cfg = ModelConfig(**SMALL, attention_type=kind)
    meta = operator_metadata(cfg)
    assert meta['attention'] == kind and meta['self_exclusion_mode'] == SELF_EXCLUSION_MODES[kind]
    torch.manual_seed(0)
    sa, other = GPT(ModelConfig(**SMALL)), GPT(cfg)
    assert [(n, p.shape) for n, p in sa.named_parameters()] == [(n, p.shape) for n, p in other.named_parameters()]
    other.load_state_dict(sa.state_dict())
    x = torch.randint(64, (2, 16))
    other(x).logsumexp(-1).mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in other.parameters() if p.grad is not None)
    assert not torch.allclose(other(x), sa(x))


def test_exclusion_from_layer_validation_and_fallback():
    with pytest.raises(ValueError): ModelConfig(**SMALL, exclusion_from_layer=1)              # sa
    with pytest.raises(ValueError): ModelConfig(**SMALL, attention_type='sa_maskself', exclusion_from_layer=4)
    with pytest.raises(ValueError): ModelConfig(**SMALL, attention_type='sa_maskself', exclusion_from_layer=True)
    torch.manual_seed(0)
    late = GPT(ModelConfig(**SMALL, attention_type='xsa_maskself_null', exclusion_from_layer=2))
    assert [(b.attn.exclusion, b.attn.correction) for b in late.blocks] == \
        [(None, 'xsa'), (None, 'xsa'), ('mask_null', 'xsa_maskself_null'), ('mask_null', 'xsa_maskself_null')]
    # exclusion_from_layer=0 is identical to applying it everywhere.
    a = GPT(ModelConfig(**SMALL, attention_type='sa_zeroself', exclusion_from_layer=0))
    b = GPT(ModelConfig(**SMALL, attention_type='sa_zeroself')); b.load_state_dict(a.state_dict())
    x = torch.randint(64, (1, 16))
    torch.testing.assert_close(a(x), b(x))


def test_early_layers_match_plain_sa_exactly():
    torch.manual_seed(4)
    sa = GPT(ModelConfig(**SMALL))
    late = GPT(ModelConfig(**SMALL, attention_type='sa_maskself_null', exclusion_from_layer=3))
    late.load_state_dict(sa.state_dict())
    seen = {}
    for name, m in (('sa', sa), ('late', late)):
        for i, blk in enumerate(m.blocks):
            blk.attn.diagnostic_sink = lambda q, k, v, y, z, i=i, name=name: seen.__setitem__((name, i), z)
        m(torch.randint(64, (1, 16), generator=torch.Generator().manual_seed(5)))
    for i in range(3):
        torch.testing.assert_close(seen[('sa', i)], seen[('late', i)])
    assert not torch.allclose(seen[('sa', 3)], seen[('late', 3)])


def test_xsa_variant_output_is_orthogonal_to_own_value():
    torch.manual_seed(1)
    seen = {}
    model = GPT(ModelConfig(**SMALL, attention_type='xsa_maskself_null'))
    model.blocks[1].attn.diagnostic_sink = lambda q, k, v, y, z: seen.update(v=v, y=y, z=z)
    model(torch.randint(64, (1, 16)))
    torch.testing.assert_close(seen['z'], project(seen['y'], seen['v']))
    assert torch.allclose(F.cosine_similarity(seen['z'], seen['v'], dim=-1), torch.zeros(1), atol=1e-5)


def test_configs_change_only_the_method_and_keep_the_study_hash():
    ref = json.loads(Path('configs/discard_sanull.json').read_text())
    paths = sorted(Path('configs').glob('selfex_*.json'))
    assert len(paths) == 5
    for path in paths:
        cfg = json.loads(path.read_text())
        assert cfg['model']['attention_type'] in KINDS
        assert architecture(cfg) == architecture(ref)
        assert comparison_hash(cfg) == comparison_hash(ref)
        assert {k: v for k, v in cfg.items() if k not in ('model', 'label')} == \
            {k: v for k, v in ref.items() if k not in ('model', 'label')}


def test_cuda_bf16_is_finite():
    if not torch.cuda.is_available(): pytest.skip('allocated CUDA GPU required')
    for kind in KINDS:
        model = GPT(ModelConfig(**SMALL, attention_type=kind)).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(torch.randint(64, (2, 16), device='cuda'))
        out.float().logsumexp(-1).mean().backward()
        assert torch.isfinite(out.float()).all()
