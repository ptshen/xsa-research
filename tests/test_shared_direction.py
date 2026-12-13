"""Shared-direction stage: remove the running-mean value direction, and/or add a per-head output bias."""
import pytest
import torch
from torch.nn import functional as F

from test_pipeline import config, tiny_data
from xsa.model import GPT, HBIAS_TYPES, ModelConfig, correct_aggregate, mean_project, project, running_mean

SMALL = dict(vocab_size=64, n_layers=2, d_model=32, n_heads=2, head_dim=16, seq_len=16)
NEW = ("sa_mean", "xsa_mean", "sa_hbias", "xsa_hbias", "xsa_mean_hbias")


def qkv(seed=0, shape=(2, 3, 9, 8), dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(*shape, generator=g, dtype=dtype) for _ in range(3)]


def test_running_mean_is_causal_mean():
    _, _, v = qkv()
    m = running_mean(v)
    for i in range(v.size(-2)):
        torch.testing.assert_close(m[..., i, :], v[..., :i + 1, :].mean(-2))


def test_mean_project_removes_the_right_span():
    y, _, v = qkv(1)
    m = running_mean(v)
    z = mean_project(y, v, keep_self=True)
    assert (F.cosine_similarity(z, m, dim=-1).abs() < 1e-10).all()
    z2 = mean_project(y, v, keep_self=False)
    assert (F.cosine_similarity(z2[..., 1:, :], v[..., 1:, :], dim=-1).abs() < 1e-10).all()
    assert (F.cosine_similarity(z2[..., 1:, :], m[..., 1:, :], dim=-1).abs() < 1e-10).all()
    # Residual is the least-squares remainder: y - z2 lies in span{v_i, m_i}.
    basis = torch.stack((v, m), -1)
    coef = torch.linalg.lstsq(basis, (y - z2).unsqueeze(-1)).solution
    torch.testing.assert_close(basis @ coef, (y - z2).unsqueeze(-1), atol=1e-10, rtol=1e-10)
    # Position 0: m_0 = v_0, so xsa_mean equals XSA there.
    torch.testing.assert_close(z2[..., 0, :], project(y, v)[..., 0, :])


def test_mean_project_gradcheck_and_degenerate_inputs():
    y, _, v = [x[:1, :1, :4, :3].clone().requires_grad_() for x in qkv(2)]
    assert torch.autograd.gradcheck(lambda y, v: mean_project(y, v, keep_self=False), (y, v))
    assert torch.autograd.gradcheck(lambda y, v: mean_project(y, v, keep_self=True), (y, v))
    same = torch.ones(1, 1, 5, 4, dtype=torch.float64)       # all values identical: m = v everywhere
    out = mean_project(same * 3, same, keep_self=False)
    assert torch.isfinite(out).all() and out.abs().max() < 1e-12


@pytest.mark.parametrize('kind', NEW)
def test_types_validate_train_and_bias_only_where_declared(kind):
    cfg = ModelConfig(**SMALL, attention_type=kind)
    torch.manual_seed(0)
    sa, other = GPT(ModelConfig(**SMALL)), GPT(cfg)
    has_bias = [n for n, _ in other.named_parameters() if n.endswith('head_bias')]
    assert len(has_bias) == (SMALL['n_layers'] if kind in HBIAS_TYPES else 0)
    missing, unexpected = other.load_state_dict(sa.state_dict(), strict=False)
    assert not unexpected and all(k.endswith('head_bias') for k in missing)
    x = torch.randint(64, (2, 16))
    other(x).logsumexp(-1).mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in other.parameters() if p.grad is not None)
    if kind in HBIAS_TYPES:  # zero-initialized bias: the model starts exactly as its base operator
        base = GPT(ModelConfig(**SMALL, attention_type=kind.replace('_hbias', '')))
        base.load_state_dict(sa.state_dict())
        torch.testing.assert_close(other(x), base(x))
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for n, p in other.named_parameters() if n.endswith('head_bias'))


def test_correct_aggregate_dispatch():
    y, _, v = qkv(3)
    torch.testing.assert_close(correct_aggregate(y, v, 'sa_hbias'), y)
    torch.testing.assert_close(correct_aggregate(y, v, 'xsa_hbias'), project(y, v))
    torch.testing.assert_close(correct_aggregate(y, v, 'xsa_mean_hbias'), mean_project(y, v, False))
    torch.testing.assert_close(correct_aggregate(y, v, 'sa_mean'), mean_project(y, v, True))


def test_trainer_loads_shared_init_and_excludes_bias_from_weight_decay(tmp_path):
    from xsa.initialize import create_initial_state
    from xsa.train import Trainer
    c = config(); data = tiny_data(tmp_path / 'data')
    create_initial_state(c, tmp_path / 'init.pt')
    c['model'].update(attention_type='xsa_mean_hbias'); c['initial_state_path'] = str(tmp_path / 'init.pt')
    t = Trainer(c, data, tmp_path / 'run', 'cpu')
    biases = {id(p) for n, p in t.model.named_parameters() if n.endswith('head_bias')}
    decayed = {id(p) for p in t.optimizer.param_groups[0]['params']}
    assert biases and not biases & decayed
    t.run()
