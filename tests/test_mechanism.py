import copy
import importlib.util
import math
import sys

import pytest
import torch
from torch.nn import functional as F

from xsa.model import (GPT, ModelConfig, NORM_RESTORE_CAP, attention, norm_matched_sa,
                       norm_restored_xsa, project)
from xsa.evaluate import comparison_hash
from xsa.initialize import architecture, create_initial_state
from xsa.train import Trainer
from test_pipeline import config, tiny_data

KINDS = ('norm_matched_sa', 'norm_restored_xsa')


def reference(y, v, kind, cap=NORM_RESTORE_CAP):
    # Independent per-vector formulas: cos via F.cosine_similarity, no shared helpers.
    rows = []
    for yy, vv in zip(y.reshape(-1, y.size(-1)), v.reshape(-1, v.size(-1))):
        cosine = F.cosine_similarity(yy, vv, dim=0)
        retention = torch.sqrt(1 - cosine.square())
        r = yy - (yy @ vv) / (vv @ vv) * vv
        rows.append(yy * retention if kind == 'norm_matched_sa' else r * torch.clamp(1 / retention, max=cap))
    return torch.stack(rows).reshape(y.shape)


def inputs(seed=5, alignment=1.):
    torch.manual_seed(seed)
    v = torch.randn(2, 3, 7, 8, dtype=torch.float64)
    y = torch.randn_like(v) + alignment * v
    return y.requires_grad_(), v.requires_grad_()


@pytest.mark.parametrize('kind', KINDS)
def test_reference_outputs_gradients_and_gradcheck(kind):
    y, v = inputs()
    op = norm_matched_sa if kind == 'norm_matched_sa' else norm_restored_xsa
    actual, expected = op(y, v), reference(y, v, kind)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-11)
    for a, b in zip(torch.autograd.grad(actual.square().sum(), (y, v), retain_graph=True),
                    torch.autograd.grad(expected.square().sum(), (y, v))):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-10)
    small = [x.detach()[:1, :2, :3].clone().requires_grad_() for x in (y, v)]
    assert torch.autograd.gradcheck(op, tuple(small))
    # Gradients reach v through the rescaling factor (nothing detached).
    assert torch.autograd.grad(actual.sum(), v)[0].abs().sum() > 0


def test_norm_and_direction_invariants():
    y, v = inputs(alignment=.5)
    y, v = y.detach(), v.detach()
    r = project(y, v)
    matched, restored = norm_matched_sa(y, v), norm_restored_xsa(y, v)
    one = torch.ones(y.shape[:-1], dtype=torch.float64)
    # Norm-matched SA: SA direction, XSA norm.
    torch.testing.assert_close(F.cosine_similarity(matched, y, dim=-1), one)
    torch.testing.assert_close(matched.norm(dim=-1), r.norm(dim=-1))
    # Norm-restored XSA: XSA direction (orthogonal to v), SA norm where uncapped.
    uncapped = r.norm(dim=-1) >= y.norm(dim=-1) / NORM_RESTORE_CAP
    assert uncapped.all()
    torch.testing.assert_close(F.cosine_similarity(restored, r, dim=-1), one)
    torch.testing.assert_close(restored.norm(dim=-1), y.norm(dim=-1))
    torch.testing.assert_close((restored * v).sum(-1), torch.zeros_like(one), atol=1e-12, rtol=0)
    # Retention identity sqrt(1 - cos^2).
    cosine = F.cosine_similarity(y, v, dim=-1)
    torch.testing.assert_close(matched.norm(dim=-1) / y.norm(dim=-1), torch.sqrt(1 - cosine.square()))


def test_restoration_cap_near_collinear():
    v = torch.tensor([[1., 0., 0.]], dtype=torch.float64)
    for perpendicular in (1e-2, 5e-2, 1e-4):
        y = torch.tensor([[3., perpendicular, 0.]], dtype=torch.float64)
        z = norm_restored_xsa(y, v)
        retention = perpendicular / y.norm()
        assert retention < 1 / NORM_RESTORE_CAP
        torch.testing.assert_close(z, torch.tensor([[0., NORM_RESTORE_CAP * perpendicular, 0.]], dtype=torch.float64))
    # Exactly at the boundary the factor equals the cap; just above it restores exactly.
    y = torch.tensor([[3., 1., 0.]], dtype=torch.float64)
    torch.testing.assert_close(norm_restored_xsa(y, v).norm(), y.norm())


@pytest.mark.parametrize('kind', KINDS)
def test_degenerate_zero_and_collinear_cases_are_finite(kind):
    op = norm_matched_sa if kind == 'norm_matched_sa' else norm_restored_xsa
    v = torch.tensor([[1., 2., -1.]], dtype=torch.float64)
    cases = [(torch.zeros_like(v), v), (2 * v, v), (-3 * v, v), (v, v * 1e-14),
             (torch.tensor([[1., 0., 0.]], dtype=torch.float64), torch.zeros_like(v))]
    for y, vv in cases:
        y, vv = y.clone().requires_grad_(), vv.clone().requires_grad_()
        z = op(y, vv)
        assert torch.isfinite(z).all()
        assert all(torch.isfinite(g).all() for g in torch.autograd.grad(z.square().sum() + z.sum(), (y, vv)))
    # Zero aggregate returns zero; collinear returns (near) zero; zero v leaves y unchanged as in XSA.
    torch.testing.assert_close(op(torch.zeros_like(v), v), torch.zeros_like(v), atol=0, rtol=0)
    assert op(2 * v, v).norm() <= 1.1e-12  # bounded by the eps norm floor
    y = torch.tensor([[1., 0., 0.]], dtype=torch.float64)
    torch.testing.assert_close(op(y, torch.zeros_like(y)), y, atol=0, rtol=0)


@pytest.mark.parametrize('kind', KINDS)
def test_first_position_sdpa_reference_and_causality(kind):
    torch.manual_seed(2)
    q, k, v = [torch.randn(1, 2, 6, 8, requires_grad=True) for _ in range(3)]
    fast = attention(q, k, v, kind)
    ref = attention(q, k, v, kind, backend='reference')
    torch.testing.assert_close(fast, ref, atol=2e-6, rtol=2e-5)
    # Position 0 attends only to itself: y == v, so both controls output ~0.
    assert fast[:, :, 0].norm() < 1e-5
    changed = [x.detach().clone() for x in (q, k, v)]
    for x in changed: x[:, :, 3:] += 7
    torch.testing.assert_close(attention(*changed, kind)[:, :, :3], fast[:, :, :3].detach())


@pytest.mark.parametrize('kind', KINDS)
def test_model_shared_parameters_initialization_and_causality(tmp_path, kind):
    c = config(); data = tiny_data(tmp_path/'data')
    initial = tmp_path/'initial.pt'; create_initial_state(c, initial); c['initial_state_path'] = str(initial)
    baseline = Trainer(c, data, tmp_path/'sa')
    changed = copy.deepcopy(c); changed['model']['attention_type'] = kind
    trainer = Trainer(changed, data, tmp_path/'new')
    assert architecture(c) == architecture(changed)
    assert comparison_hash(c) == comparison_hash(changed)
    assert baseline.initial_hash == trainer.initial_hash
    assert baseline.model.parameter_counts() == trainer.model.parameter_counts()
    assert list(baseline.model.state_dict()) == list(trainer.model.state_dict())
    mc = ModelConfig(vocab_size=31, n_layers=2, d_model=12, n_heads=2, head_dim=8, seq_len=8, attention_type=kind)
    model = GPT(mc).eval(); x = torch.randint(31, (2, 8)); altered = x.clone(); altered[:, 4:] = (altered[:, 4:] + 1) % 31
    logits = model(x); torch.testing.assert_close(model(altered)[:, :4], logits[:, :4], atol=0, rtol=0)
    logits.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_config_rejects_native_precision_and_unknown_kind():
    for kind in KINDS:
        with pytest.raises(ValueError, match='float32'):
            ModelConfig(attention_type=kind, projection_precision='native')
        with pytest.raises(ValueError):
            ModelConfig(attention_type=kind, alignment_tau=.5)
    with pytest.raises(ValueError):
        ModelConfig(attention_type='norm_restored')


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_resume_and_method_change_rejection(tmp_path, kind, device):
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('allocated CUDA GPU required')
    c = config(); c['model']['attention_type'] = kind
    if device == 'cuda': c['train']['precision'] = 'bfloat16'
    data = tiny_data(tmp_path/'data')
    full = Trainer(c, data, tmp_path/'full', device); full.run()
    split = Trainer(c, data, tmp_path/'split', device); split.run(stop_after=2)
    resumed = Trainer(c, data, tmp_path/'split', device, resume=True); resumed.run()
    assert full.batch_hashes == resumed.batch_hashes
    for k, v in full.model.state_dict().items():
        torch.testing.assert_close(v, resumed.model.state_dict()[k], atol=0, rtol=0)
    other = copy.deepcopy(c); other['model']['attention_type'] = 'xsa'
    with pytest.raises(ValueError, match='configuration'):
        Trainer(other, data, tmp_path/'split', device, resume=True)


@pytest.mark.parametrize('kind', KINDS)
def test_cuda_bf16_matches_fp32_reductions_and_has_finite_gradients(kind):
    if not torch.cuda.is_available(): pytest.skip('allocated CUDA GPU required')
    torch.manual_seed(9)
    q, k, v = [torch.randn(2, 3, 33, 8, device='cuda', dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        z = attention(q, k, v, kind)
    y = attention(q, k, v)  # bf16 SDPA aggregate, as in training.
    op = norm_matched_sa if kind == 'norm_matched_sa' else norm_restored_xsa
    torch.testing.assert_close(z, op(y.float(), v.float()).to(torch.bfloat16), atol=0, rtol=0)
    assert torch.isfinite(z).all()
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(z.float().square().sum(), (q, k, v)))


def test_existing_methods_unchanged_against_frozen_source():
    spec = importlib.util.spec_from_file_location('pre_mechanism', 'evidence/mechanism/pre_mechanism_model.py')
    old = importlib.util.module_from_spec(spec); sys.modules[spec.name] = old; spec.loader.exec_module(old)
    variants = [dict(attention_type='sa'), dict(attention_type='xsa'), dict(attention_type='output_geometry')]
    variants += [dict(attention_type='alignment_cap', alignment_tau=t) for t in (.25, .5, .75)]
    variants += [dict(attention_type='value_penalty', similarity_lambda=s, query_chunk_size=3) for s in (.1, .5, 1.)]
    for settings in variants:
        kw = dict(vocab_size=31, n_layers=2, d_model=12, n_heads=2, head_dim=8, seq_len=8, **settings)
        torch.manual_seed(17); before = old.GPT(old.ModelConfig(**kw))
        torch.manual_seed(17); after = GPT(ModelConfig(**kw))
        x = torch.randint(31, (2, 8)); a, b = before(x), after(x)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        a.square().mean().backward(); b.square().mean().backward()
        for p, q in zip(before.parameters(), after.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)
        assert old.operator_metadata(before.cfg) == __import__('xsa.model').model.operator_metadata(after.cfg)


@pytest.mark.parametrize('kind', KINDS)
def test_diagnostics_report_retention_and_cap(kind):
    from xsa.diagnostics import diagnostic_stats
    q = k = torch.zeros(1, 1, 3, 2)
    v = torch.tensor([[[[1., 0.], [0., 1.], [1., .001]]]])
    y = attention(q, k, v)
    z = attention(q, k, v, kind)
    stats = diagnostic_stats(q, k, v, y, z, rescale=kind)
    assert 0 <= stats['norm_retention_mean'][0] <= 1
    # Position 0 is exactly collinear: the cap is active there for the restored variant.
    if kind == 'norm_restored_xsa':
        assert stats['restore_cap_active_fraction'][0] >= 1 / 3
    else:
        assert stats['restore_cap_active_fraction'] == [None]


@pytest.mark.parametrize('kind,tau', [('sa', None), ('xsa', None), ('alignment_cap', .5), ('norm_restored_xsa', None)])
def test_mechanism_analysis_decomposition_and_plots(tmp_path, kind, tau):
    import json
    from xsa.mechanism_analysis import analyze, plot, token_quantities
    c = config(); c['model'].update(attention_type=kind, alignment_tau=tau, dropout=0.)
    data = tiny_data(tmp_path/'data')
    Trainer(c, data, tmp_path/'run').run()
    result = analyze(tmp_path/'run'/'checkpoint.pt', data, windows=2, batch=1)
    json.dumps(result, allow_nan=False)
    assert result['numerical_checks']['decomposition_rel_error'] < 1e-5
    head = result['layers'][0]['heads'][0]
    total = head['all']['raw_cos']['count'] + head['all']['raw_cos']['excluded']
    assert total == 2 * c['model']['seq_len']
    assert head['by_position']['0-0']['diagonal_mass']['mean'] == pytest.approx(1.)
    assert ('effective_beta' in head['all']) == (tau is not None)
    plot([result, result], tmp_path/'plots')
    assert len(list((tmp_path/'plots').glob('*.png'))) == 5
    # Exact decomposition on a hand-checkable case: equal weights over two positions.
    q = k = torch.zeros(1, 1, 2, 2); v = torch.tensor([[[[1., 0.], [1., 1.]]]])
    y = attention(q, k, v)
    out, _, _ = token_quantities(torch.ones(1, 2, 2), q, k, v, y, y, torch.eye(2))
    norm = math.sqrt(2)
    assert out['c_self_over_y'][0, 0, 1] == pytest.approx(.5 * norm / y[0, 0, 1].norm())
    assert out['c_context_over_y'][0, 0, 1] == pytest.approx(.5 * (1 / norm) / y[0, 0, 1].norm())
