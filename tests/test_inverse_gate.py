"""Inverse adaptive gate (grid stage): y - s**gamma (y.u) u, position 0 -> XSA."""
import itertools
import json
import math

import pytest
import torch

from xsa.evaluate import comparison_hash
from xsa.initialize import architecture
from xsa.model import (GATE_S_MIN, GPT, ModelConfig, inverse_gate, operator_metadata, partial_project, project)

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def inputs(seed=5, shape=(2, 3, 7, 8), dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=dtype), torch.randn(*shape, generator=g, dtype=dtype)


def reference(y, v, gamma, s_min=GATE_S_MIN):
    """Independent per-token loop."""
    out = torch.empty_like(y)
    for idx in itertools.product(*map(range, y.shape[:-1])):
        yi, vi = y[idx], v[idx]
        u = vi / vi.norm()
        c = yi @ u
        r = yi - c * u
        beta = 1.0 if idx[-1] == 0 else float(min(max(r.norm() / yi.norm(), s_min), 1.0)) ** gamma
        out[idx] = yi - beta * c * u
    return out


@pytest.mark.parametrize('gamma', [.25, 1., 4.])
def test_gate_matches_independent_reference(gamma):
    y, v = inputs()
    assert torch.allclose(inverse_gate(y, v, gamma), reference(y, v, gamma), atol=1e-12)


def test_position_zero_is_exactly_xsa_and_other_positions_are_not():
    y, v = inputs()
    z = inverse_gate(y, v, 1.)
    assert torch.equal(z[..., 0, :], project(y, v)[..., 0, :])
    assert not torch.allclose(z[..., 1:, :], project(y, v)[..., 1:, :])


def test_removal_rises_with_perpendicular_strength_and_falls_with_gamma():
    u = torch.tensor([1., 0.], dtype=torch.float64)
    # Position 1 tokens (position 0 is XSA) with the same c and growing perpendicular part.
    kept = []
    for perp in (.1, .5, 2., 10.):
        y = torch.tensor([[0., 0.], [1., perp]], dtype=torch.float64)
        v = torch.stack([u, u])
        kept.append(float(inverse_gate(y, v, 1.)[1] @ u))
    assert all(a > b for a, b in zip(kept, kept[1:]))  # more perpendicular -> less self kept
    y = torch.tensor([[0., 0.], [1., 1.]], dtype=torch.float64); v = torch.stack([u, u])
    keep = [float(inverse_gate(y, v, g)[1] @ u) for g in (.25, 1., 4.)]
    assert keep[0] < keep[1] < keep[2]  # smaller gamma removes more


def test_gate_preserves_the_perpendicular_part_and_sign_of_c():
    y, v = inputs()
    z = inverse_gate(y, v, .5)
    assert torch.allclose(project(z, v), project(y, v), atol=1e-12)
    u = v / v.norm(dim=-1, keepdim=True)
    c, kept = (y * u).sum(-1)[..., 1:], (z * u).sum(-1)[..., 1:]
    assert ((kept * c) >= 0).all() and (kept.abs() <= c.abs() + 1e-12).all()


def test_collinear_and_zero_inputs_are_finite_with_finite_gradients():
    v = torch.randn(1, 1, 4, 8, dtype=torch.float64)
    y = (2 * v).clone().requires_grad_(True)  # exactly collinear: s = 0 -> clamped to s_min
    z = inverse_gate(y, v, .25)
    assert torch.allclose(z[..., 1:, :], y[..., 1:, :] * (1 - GATE_S_MIN ** .25), atol=1e-9)
    z.sum().backward(); assert torch.isfinite(y.grad).all()
    zeros = torch.zeros(1, 1, 3, 8, dtype=torch.float64, requires_grad=True)
    out = inverse_gate(zeros, torch.randn(1, 1, 3, 8, dtype=torch.float64), 1.)
    assert torch.equal(out, torch.zeros_like(out)); out.sum().backward(); assert torch.isfinite(zeros.grad).all()
    y = torch.randn(1, 1, 3, 8, dtype=torch.float64)
    assert torch.equal(inverse_gate(y, torch.zeros_like(y), 1.)[..., 1:, :], y[..., 1:, :])  # zero v: c = 0


@pytest.mark.parametrize('gamma', [.25, 1., 4.])
def test_gradcheck_away_from_the_clamp(gamma):
    y, v = inputs(shape=(1, 2, 4, 6))
    assert torch.autograd.gradcheck(lambda a, b: inverse_gate(a, b, gamma),
                                    (y.requires_grad_(True), v.requires_grad_(True)))


@pytest.mark.parametrize('device', DEVICES)
def test_low_precision_uses_fp32_reductions_and_matches(device):
    y, v = inputs(dtype=torch.float32)
    y, v = y.to(device), v.to(device)
    low = inverse_gate(y.bfloat16(), v.bfloat16(), 1.)
    assert low.dtype == torch.bfloat16 and torch.isfinite(low).all()
    assert torch.allclose(low.float(), inverse_gate(y.bfloat16().float(), v.bfloat16().float(), 1.), atol=2e-2)


def test_config_validation_metadata_hashes_and_initialization():
    for bad in (0, -1, float('inf'), True, None):
        with pytest.raises(ValueError): ModelConfig(attention_type='inverse_gate', gate_gamma=bad)
    with pytest.raises(ValueError): ModelConfig(attention_type='xsa', gate_gamma=1.)
    meta = operator_metadata(ModelConfig(attention_type='inverse_gate', gate_gamma=.25))
    assert (meta['gate_gamma'], meta['gate_s_min'], meta['gate_position0']) == (.25, GATE_S_MIN, 'xsa')
    assert 'gate_gamma' not in operator_metadata(ModelConfig(attention_type='partial_xsa', removal_beta=.9))
    pilot = json.load(open('configs/pilot.json'))
    cap = json.load(open('configs/removal_tau050.json'))
    for name in ('gam025', 'gam100', 'gam400', 'tau005', 'tau010', 'tau020', 'tau035'):
        cfg = json.load(open(f'configs/grid_{name}.json'))
        assert architecture(cfg) == architecture(pilot)
        assert comparison_hash(cfg) == comparison_hash(cap)


def test_gate_model_has_unchanged_parameters_and_runs_forward_backward():
    torch.manual_seed(0)
    small = dict(vocab_size=64, n_layers=2, d_model=32, n_heads=2, head_dim=16, seq_len=16)
    sa = GPT(ModelConfig(**small)); gate = GPT(ModelConfig(**small, attention_type='inverse_gate', gate_gamma=1.))
    assert [(n, p.shape) for n, p in sa.named_parameters()] == [(n, p.shape) for n, p in gate.named_parameters()]
    gate.load_state_dict(sa.state_dict())
    x = torch.randint(64, (2, 16))
    loss = gate(x).float().logsumexp(-1).mean(); loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in gate.parameters() if p.grad is not None)
    assert not torch.allclose(gate(x), sa(x))


@pytest.mark.parametrize('gamma', [.25, 1., 4.])
def test_gate_at_a_fixed_angle_equals_fixed_removal_with_beta_sin_theta_to_gamma(gamma):
    theta = .6
    v = torch.randn(1, 2, 5, 8, dtype=torch.float64)
    u = v / v.norm(dim=-1, keepdim=True)
    w = torch.randn_like(v); w = w - (w * u).sum(-1, keepdim=True) * u; w = w / w.norm(dim=-1, keepdim=True)
    y = 3 * (math.cos(theta) * u + math.sin(theta) * w)
    expected = partial_project(y, v, math.sin(theta) ** gamma)
    assert torch.allclose(inverse_gate(y, v, gamma)[..., 1:, :], expected[..., 1:, :], atol=1e-12)


def test_analysis_records_realized_removal_for_the_gate():
    from xsa.mechanism_analysis import token_quantities
    torch.manual_seed(1)
    b, h, t, d = 1, 2, 6, 8
    q, k, v = (torch.randn(b, h, t, d) for _ in range(3))
    mask = torch.ones(t, t, dtype=torch.bool).tril()
    y = ((q @ k.transpose(-1, -2)) / d ** .5).masked_fill(~mask, -float('inf')).softmax(-1) @ v
    z = inverse_gate(y, v, 1.)
    out, _, _ = token_quantities(torch.randn(b, t, h * d), q, k, v, y, z, torch.randn(h * d, h * d), gate=True)
    u = v / v.norm(dim=-1, keepdim=True)
    c = (y * u).sum(-1)
    s = (y - c[..., None] * u).norm(dim=-1) / y.norm(dim=-1)
    s[..., 0] = 1.
    assert torch.allclose(out['effective_beta'], s.clamp(GATE_S_MIN, 1), atol=1e-5)
    assert torch.allclose(out['removed_self_component'], s.clamp(GATE_S_MIN, 1) * c.abs(), atol=1e-5)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_gate_training_and_resume_are_exact(tmp_path, device):
    import copy
    from xsa.train import Trainer
    from test_removal import config, tiny_data
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('allocated CUDA GPU required')
    c = config(); c['model'].update(attention_type='inverse_gate', gate_gamma=.25)
    if device == 'cuda': c['train']['precision'] = 'bfloat16'
    data = tiny_data(tmp_path/'data')
    full = Trainer(c, data, tmp_path/'full', device); full.run()
    split = Trainer(c, data, tmp_path/'split', device); split.run(stop_after=2)
    resumed = Trainer(c, data, tmp_path/'split', device, resume=True); resumed.run()
    for k, v in full.model.state_dict().items():
        torch.testing.assert_close(v, resumed.model.state_dict()[k], atol=0, rtol=0)
    other = copy.deepcopy(c); other['model']['gate_gamma'] = 1.
    with pytest.raises(ValueError, match='configuration'):
        Trainer(other, data, tmp_path/'split', device, resume=True)
