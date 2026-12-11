import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

from xsa.evaluate import comparison_hash
from xsa.model import GPT, ModelConfig, attention, cap_alignment, operator_metadata, partial_project, project
from test_pipeline import config, tiny_data

BETAS = (0., .25, .5, .75, .9, 1.)


def inputs(seed=3):
    torch.manual_seed(seed)
    v = torch.randn(2, 3, 7, 8, dtype=torch.float64)
    return (torch.randn_like(v) + .8 * v).requires_grad_(), v.requires_grad_()


@pytest.mark.parametrize('beta', BETAS)
def test_partial_removal_matches_independent_reference_and_gradcheck(beta):
    y, v = inputs()
    expected = torch.stack([yy - beta * (yy @ vv) / (vv @ vv) * vv
                            for yy, vv in zip(y.reshape(-1, 8), v.reshape(-1, 8))]).reshape(y.shape)
    actual = partial_project(y, v, beta)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-11)
    # beta=0 returns y itself, so v is unused (no gradient to compare).
    wrt = (y,) if beta == 0 else (y, v)
    for a, b in zip(torch.autograd.grad(actual.square().sum(), wrt, retain_graph=True),
                    torch.autograd.grad(expected.square().sum(), wrt)):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-10)
    if beta == 0: return
    small = [x.detach()[:1, :1, :3].clone().requires_grad_() for x in (y, v)]
    assert torch.autograd.gradcheck(lambda a, b: partial_project(a, b, beta), tuple(small))


def test_partial_removal_endpoints_are_exact_and_component_scales_by_one_minus_beta():
    y, v = [x.detach() for x in inputs()]
    assert torch.equal(partial_project(y, v, 1.), project(y, v))
    assert torch.equal(partial_project(y, v, 0.), y)
    u = F.normalize(v, dim=-1)
    c = (y * u).sum(-1)
    for beta in BETAS:
        z = partial_project(y, v, beta)
        torch.testing.assert_close((z * u).sum(-1), (1 - beta) * c)
        torch.testing.assert_close(z - (z * u).sum(-1, keepdim=True) * u, project(y, v))
    zero = torch.zeros_like(v)
    torch.testing.assert_close(partial_project(y, zero, .5), y, atol=0, rtol=0)


def test_cap_is_a_token_dependent_beta():
    # The cap equals partial removal with beta_eff = max(0, 1 - b/|c|) per token.
    y, v = [x.detach() for x in inputs(7)]
    tau = .5
    u = F.normalize(v, dim=-1); c = (y * u).sum(-1, keepdim=True); r = y - c * u
    b = tau / (1 - tau ** 2) ** .5 * r.norm(dim=-1, keepdim=True)
    beta = torch.clamp(1 - b / c.abs(), min=0)
    torch.testing.assert_close(cap_alignment(y, v, tau), y - beta * c * u)
    assert (beta > 0).any() and (beta == 0).any()


def test_config_validation_metadata_and_comparison_hash():
    for bad in (None, -.1, 1.1, True, float('nan')):
        with pytest.raises(ValueError): ModelConfig(attention_type='partial_xsa', removal_beta=bad)
    with pytest.raises(ValueError): ModelConfig(attention_type='xsa', removal_beta=.5)
    with pytest.raises(ValueError, match='float32'):
        ModelConfig(attention_type='partial_xsa', removal_beta=.5, projection_precision='native')
    assert operator_metadata(ModelConfig(attention_type='partial_xsa', removal_beta=.75))['removal_beta'] == .75
    assert 'removal_beta' not in operator_metadata(ModelConfig(attention_type='xsa'))
    pilot = json.loads(Path('configs/pilot.json').read_text())
    for tag in ('beta050', 'beta075', 'beta090', 'tau050', 'tau060'):
        assert comparison_hash(json.loads(Path(f'configs/removal_{tag}.json').read_text())) == comparison_hash(pilot)


def test_model_partial_removal_endpoints_match_sa_and_xsa():
    kw = dict(vocab_size=31, n_layers=2, d_model=12, n_heads=2, head_dim=8, seq_len=8)
    x = torch.randint(31, (2, 8))
    for beta, kind in ((0., 'sa'), (1., 'xsa')):
        torch.manual_seed(1); a = GPT(ModelConfig(attention_type='partial_xsa', removal_beta=beta, **kw))
        torch.manual_seed(1); b = GPT(ModelConfig(attention_type=kind, **kw))
        torch.testing.assert_close(a(x), b(x), atol=0, rtol=0)
    torch.manual_seed(1); model = GPT(ModelConfig(attention_type='partial_xsa', removal_beta=.5, **kw)).eval()
    altered = x.clone(); altered[:, 4:] = (altered[:, 4:] + 1) % 31
    torch.testing.assert_close(model(altered)[:, :4], model(x)[:, :4], atol=0, rtol=0)


def test_sdpa_matches_reference_backend():
    torch.manual_seed(2)
    q, k, v = [torch.randn(1, 2, 6, 8) for _ in range(3)]
    torch.testing.assert_close(attention(q, k, v, 'partial_xsa', beta=.75),
                               attention(q, k, v, 'partial_xsa', backend='reference', beta=.75), atol=2e-6, rtol=2e-5)


def test_cuda_bf16_uses_fp32_reductions():
    if not torch.cuda.is_available(): pytest.skip('allocated CUDA GPU required')
    torch.manual_seed(9)
    q, k, v = [torch.randn(2, 3, 33, 8, device='cuda', dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        z = attention(q, k, v, 'partial_xsa', beta=.75)
    y = attention(q, k, v)
    torch.testing.assert_close(z, partial_project(y.float(), v.float(), .75).to(torch.bfloat16), atol=0, rtol=0)
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(z.float().square().sum(), (q, k, v)))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_training_resume_is_exact(tmp_path, device):
    from xsa.train import Trainer
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('allocated CUDA GPU required')
    c = config(); c['model'].update(attention_type='partial_xsa', removal_beta=.75)
    if device == 'cuda': c['train']['precision'] = 'bfloat16'
    data = tiny_data(tmp_path/'data')
    full = Trainer(c, data, tmp_path/'full', device); full.run()
    split = Trainer(c, data, tmp_path/'split', device); split.run(stop_after=2)
    resumed = Trainer(c, data, tmp_path/'split', device, resume=True); resumed.run()
    for k, v in full.model.state_dict().items():
        torch.testing.assert_close(v, resumed.model.state_dict()[k], atol=0, rtol=0)
    other = copy.deepcopy(c); other['model']['removal_beta'] = .5
    with pytest.raises(ValueError, match='configuration'):
        Trainer(other, data, tmp_path/'split', device, resume=True)


def test_existing_methods_unchanged_against_frozen_source():
    spec = importlib.util.spec_from_file_location('pre_removal', 'evidence/removal/pre_removal_model.py')
    old = importlib.util.module_from_spec(spec); sys.modules[spec.name] = old; spec.loader.exec_module(old)
    variants = [dict(attention_type=k) for k in ('sa', 'xsa', 'output_geometry', 'norm_matched_sa', 'norm_restored_xsa')]
    variants += [dict(attention_type='alignment_cap', alignment_tau=t) for t in (.25, .5, .6, .75)]
    variants += [dict(attention_type='value_penalty', similarity_lambda=s, query_chunk_size=3) for s in (.1, 1.)]
    for settings in variants:
        kw = dict(vocab_size=31, n_layers=2, d_model=12, n_heads=2, head_dim=8, seq_len=8, **settings)
        torch.manual_seed(17); before = old.GPT(old.ModelConfig(**kw))
        torch.manual_seed(17); after = GPT(ModelConfig(**kw))
        x = torch.randint(31, (2, 8)); a, b = before(x), after(x)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        a.square().mean().backward(); b.square().mean().backward()
        for p, q in zip(before.parameters(), after.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)
        assert old.operator_metadata(before.cfg) == operator_metadata(after.cfg)


def test_analysis_records_removed_self_component_for_the_cap(tmp_path):
    from xsa.mechanism_analysis import analyze
    from xsa.removal import matched_beta
    from xsa.train import Trainer
    c = config(); c['model'].update(attention_type='alignment_cap', alignment_tau=.5, dropout=0.)
    data = tiny_data(tmp_path/'data'); Trainer(c, data, tmp_path/'run').run()
    result = analyze(tmp_path/'run'/'checkpoint.pt', data, windows=2, batch=1)
    heads = [h for layer in result['layers'] for h in layer['heads']]
    for h in heads:
        assert h['all']['removed_self_component']['count'] == h['all']['abs_self_component']['count'] == 16
    beta = matched_beta(heads)
    assert 0 <= beta <= 1
    # Position 0 (y = v) is always fully removed, so some removal happened.
    assert beta > 0


def test_partial_removal_trains_from_a_shared_sa_initial_state(tmp_path):
    from xsa.initialize import create_initial_state
    from xsa.train import Trainer
    base = config(); data = tiny_data(tmp_path/'data')
    initial = tmp_path/'initial.pt'; create_initial_state(base, initial)
    c = copy.deepcopy(base); c['initial_state_path'] = str(initial)
    c['model'].update(attention_type='partial_xsa', removal_beta=.75)
    sa = copy.deepcopy(base); sa['initial_state_path'] = str(initial)
    trainer = Trainer(c, data, tmp_path/'run')
    assert trainer.initial_hash == Trainer(sa, data, tmp_path/'sa').initial_hash
    trainer.run()
