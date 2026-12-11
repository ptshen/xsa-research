"""Discard-channel stage: off-by-one / previous-token operators, probe harness, readings."""
import copy
import json
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from xsa import discard
from xsa.evaluate import comparison_hash
from xsa.initialize import architecture
from xsa.model import GPT, ModelConfig, null_attention, operator_metadata, partial_project, prev_project, project
from test_pipeline import config, tiny_data

SMALL = dict(vocab_size=64, n_layers=2, d_model=32, n_heads=2, head_dim=16, seq_len=16)


def qkv(seed=0, shape=(2, 3, 9, 8), dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(*shape, generator=g, dtype=dtype) for _ in range(3)]


def test_null_attention_is_softmax_off_by_one():
    q, k, v = qkv()
    t, d = q.size(-2), q.size(-1)
    s = (q @ k.transpose(-1, -2)) / math.sqrt(d)
    e = s.exp().masked_fill(~torch.ones(t, t, dtype=torch.bool).tril(), 0)
    expected = (e / (1 + e.sum(-1, keepdim=True))) @ v
    assert torch.allclose(null_attention(q, k, v), expected, atol=1e-10)
    # Very negative scores put (almost) all weight on the null slot: output ~ 0.
    assert null_attention(q, k, v).abs().max() > 1e-3
    assert null_attention(q, torch.zeros_like(k), v).norm() < null_attention(q, k, v).norm() * 10


def test_prev_project_matches_reference_and_position_zero_is_xsa():
    y, v, _ = qkv(1)
    z = prev_project(y, v)
    u = v / v.norm(dim=-1, keepdim=True)
    for i in range(1, y.size(-2)):
        w = u[..., i - 1, :]
        assert torch.allclose(z[..., i, :], y[..., i, :] - (y[..., i, :] * w).sum(-1, keepdim=True) * w, atol=1e-12)
    assert torch.allclose(z[..., 0, :], project(y, v)[..., 0, :], atol=1e-12)
    assert torch.allclose((z[..., 1:, :] * u[..., :-1, :]).sum(-1), torch.zeros(1, dtype=torch.float64), atol=1e-12)


@pytest.mark.parametrize('kind', ['sa_null', 'xsa_null', 'xsa_prev'])
def test_new_types_validate_hash_like_the_study_and_keep_parameters(kind):
    cfg = ModelConfig(**SMALL, attention_type=kind)
    assert operator_metadata(cfg)['attention'] == kind
    with pytest.raises(ValueError): ModelConfig(**SMALL, attention_type=kind, removal_beta=.5)
    torch.manual_seed(0)
    sa, other = GPT(ModelConfig(**SMALL)), GPT(cfg)
    assert [(n, p.shape) for n, p in sa.named_parameters()] == [(n, p.shape) for n, p in other.named_parameters()]
    other.load_state_dict(sa.state_dict())
    x = torch.randint(64, (2, 16))
    loss = other(x).logsumexp(-1).mean(); loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in other.parameters() if p.grad is not None)
    assert not torch.allclose(other(x), sa(x))


def test_model_xsa_null_output_is_orthogonal_to_values_and_sa_null_differs_from_sa():
    torch.manual_seed(1)
    seen = {}
    model = GPT(ModelConfig(**SMALL, attention_type='xsa_null'))
    model.blocks[0].attn.diagnostic_sink = lambda q, k, v, y, z: seen.update(v=v, y=y, z=z)
    model(torch.randint(64, (1, 16)))
    assert torch.allclose(F.cosine_similarity(seen['z'], seen['v'], dim=-1)[..., 1:], torch.zeros(1), atol=1e-5)  # position 0: z ~ 0
    assert torch.allclose(seen['z'], project(seen['y'], seen['v']))


def test_discard_configs_change_only_the_method_and_share_the_study_hash():
    ref = json.loads(Path('configs/mechanism_xsa.json').read_text())
    study = json.loads((discard.baseline_record_dir(17, 'sa')/'evaluation.json').read_text())['study_config_sha256']
    for seed, tag in discard.RUN_KEYS:
        cfg = discard.effective_config(seed, tag)
        assert cfg['model']['attention_type'] == discard.KINDS[tag] and architecture(cfg) == architecture(ref)
        assert (cfg['seed'], cfg['data_seed'], cfg['eval_seed']) == (seed, seed + 1000, 2017)
        cfg['initial_state_path'] = f'runs/initial/pilot-s{seed}.pt'
        assert comparison_hash(cfg, across_seeds=True) == study


@pytest.mark.parametrize('kind', ['xsa_null', 'xsa_prev'])
def test_training_resume_is_exact(tmp_path, kind):
    from xsa.train import Trainer
    c = config(); c['model'].update(attention_type=kind)
    data = tiny_data(tmp_path/'data')
    full = Trainer(c, data, tmp_path/'full', 'cpu'); full.run()
    split = Trainer(c, data, tmp_path/'split', 'cpu'); split.run(stop_after=2)
    resumed = Trainer(c, data, tmp_path/'split', 'cpu', resume=True); resumed.run()
    for k, v in full.model.state_dict().items():
        torch.testing.assert_close(v, resumed.model.state_dict()[k], atol=0, rtol=0)


def test_cuda_bf16_null_and_prev_are_finite():
    if not torch.cuda.is_available(): pytest.skip('allocated CUDA GPU required')
    for kind in ('sa_null', 'xsa_null', 'xsa_prev'):
        model = GPT(ModelConfig(**SMALL, attention_type=kind)).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(torch.randint(64, (2, 16), device='cuda'))
        out.float().logsumexp(-1).mean().backward()
        assert torch.isfinite(out.float()).all()


# ---------- probe harness ----------

def probe_model(kind='xsa', **extra):
    torch.manual_seed(3)
    return GPT(ModelConfig(**SMALL, attention_type=kind, **extra)).eval()


def run(model, spec, x):
    m = copy.deepcopy(model); discard.install_probe(m, spec)
    with torch.no_grad(): return m(x)


@pytest.mark.parametrize('kind,keep', [('xsa', 0.), ('sa', 1.)])
def test_probe_restore_endpoints_reproduce_native(kind, keep):
    model, x = probe_model(kind), torch.randint(64, (2, 16))
    with torch.no_grad(): native = model(x)
    assert torch.allclose(run(model, {'kind': 'native'}, x), native, atol=1e-6)
    assert torch.allclose(run(model, {'kind': 'restore', 'keep': keep}, x), native, atol=1e-5)


def test_probe_restore_equals_partial_removal_and_split_sums():
    model, x = probe_model('partial_xsa', removal_beta=.9), torch.randint(64, (2, 16))
    with torch.no_grad(): native = model(x)
    assert torch.allclose(run(model, {'kind': 'restore', 'keep': .1}, x), native, atol=1e-5)
    q, k, v = qkv(4, (1, 2, 7, 8), torch.float32)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    z0 = project(y, v)
    full = discard.probe_operator(q, k, v, y, z0, 0, {'kind': 'restore', 'keep': 1.})
    ctx = discard.probe_operator(q, k, v, y, z0, 0, {'kind': 'restore', 'keep': 1., 'part': 'context'})
    slf = discard.probe_operator(q, k, v, y, z0, 0, {'kind': 'restore', 'keep': 1., 'part': 'self'})
    assert torch.allclose(full, y, atol=1e-5) and torch.allclose(ctx + slf - z0, y, atol=1e-5)
    a = (q @ k.transpose(-1, -2) / math.sqrt(8)).masked_fill(~torch.ones(7, 7, dtype=torch.bool).tril(), -float('inf')).softmax(-1)
    assert torch.allclose(discard.self_weight(q, k), a.diagonal(dim1=-2, dim2=-1), atol=1e-6)


def test_probe_head_selection_and_wrong_directions():
    q, k, v = qkv(5, (1, 2, 7, 8), torch.float32)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    z0 = project(y, v)
    one = discard.probe_operator(q, k, v, y, z0, 1, {'kind': 'restore', 'keep': 1., 'heads': [(1, 0)]})
    assert torch.allclose(one[:, 0], y[:, 0], atol=1e-5) and torch.equal(one[:, 1], z0[:, 1])
    other_layer = discard.probe_operator(q, k, v, y, z0, 0, {'kind': 'restore', 'keep': 1., 'heads': [(1, 0)]})
    assert torch.equal(other_layer, z0)
    u = F.normalize(v, dim=-1)
    for how in discard.WRONG:
        z = discard.probe_operator(q, k, v, y, z0, 0, {'kind': 'wrong', 'direction': how})
        w = discard.wrong_directions(u, how, 0)
        assert torch.allclose((z * w).sum(-1), torch.zeros(1), atol=1e-5)
        assert torch.allclose(w.norm(dim=-1), torch.ones(1), atol=1e-5)
    perm = discard.derangement(7)
    assert sorted(perm.tolist()) == list(range(7)) and not (perm == torch.arange(7)).any()
    assert torch.allclose(discard.probe_operator(q, k, v, y, z0, 0, {'kind': 'wrong', 'direction': 'prev'}), prev_project(y, v), atol=1e-6)


def test_geometry_runs_and_is_bounded():
    model = probe_model('xsa')

    class Tokens:
        def batch(self, locs): return torch.randint(64, (1, 16)), None
    g = discard.geometry(model, Tokens(), [0, 1], 'cpu')
    for key in ('raw_cos', 'sink_mass', 'attention_value_similarity_corr', 'common_direction_share'):
        assert len(g[key]) == 2 and len(g[key][0]) == 2
    assert all(0 <= x <= 1 for row in g['sink_mass'] for x in row)
    assert all(-1 <= x <= 1 for row in g['attention_value_similarity_corr'] for x in row)
    assert all(b.attn.diagnostic_sink is None and not b._forward_pre_hooks for b in model.blocks)


def test_probe_specs_cover_the_protocol():
    names = lambda t: [s['name'] for s in discard.probe_specs(t)]
    assert len(names('xsa')) == 1 + 7 + 4 + 3 + 36 and len(names('sa')) == 15 and len(names('tau050')) == 8
    assert 'restore_all_eps0.0' in names('xsa') and 'restore_context_eps1.0' in names('sa')


# ---------- predeclared readings ----------

def fake_probes(scale_ctx=3., head_harm=lambda l, h: l * 6 + h):
    out = {}
    for s in discard.PROBE_SEEDS:
        for tag in discard.PROBE_TAGS:
            probes = {'native': {'cross_entropy': 4.8}}
            for e in discard.EPSILONS:
                probes[f'restore_all_eps{e}'] = {'cross_entropy': 4.8 + (e if tag == 'xsa' else .1 * (1 - e))}
            for part, mult in (('context', scale_ctx), ('self', 1.)):
                for e in discard.SPLIT_EPSILONS:
                    probes[f'restore_{part}_eps{e}'] = {'cross_entropy': 4.8 + .1 * mult * e}
            for w in discard.WRONG: probes[f'wrong_{w}'] = {'cross_entropy': 4.8 + .9}
            for l in range(6):
                for h in range(6): probes[f'restore_head_L{l + 1}H{h + 1}'] = {'cross_entropy': 4.8 + .01 * head_harm(l, h)}
            dump = [[(l * 6 + h) / 36 for h in range(6)] for l in range(6)]
            geo = {'c_context_over_y': dump,
                   'attention_value_similarity_corr': [[.2 if tag == 'xsa' else .1] * 6] * 6,
                   'common_direction_share': [[.3] * 6] * 6,
                   'sink_mass': [[.1 if tag == 'xsa' else .3] * 6] * 6}
            out[f'{tag}-s{s}'] = {'probes': probes, 'geometry': geo}
    return out


def test_readings_on_synthetic_probes():
    numbers, v = discard.readings(fake_probes())
    assert v['leakage_shape'] == 'smooth'  # linear leak: 0.1 of the full damage at eps 0.1
    assert v['xsa_relies_more_than_sa'] == 'XSA hurt more by restoring than SA by removing'
    assert v['context_vs_self'] == 'restoring the context part dominates'
    assert v['wrong_direction'] == 'token-specific self removal required'
    assert v['per_head_harm_vs_dump'] == 'consistent with exploitation'
    assert v['attention_targets_aligned_values'] == 'XSA targets aligned values more than SA'
    assert v['shared_value_confound'] == 'no confound'
    assert v['attention_sinks'] == 'XSA has weaker sinks'
    _, v2 = discard.readings(fake_probes(scale_ctx=1., head_harm=lambda l, h: 35 - (l * 6 + h)))
    assert v2['context_vs_self'] == 'mixed' and v2['per_head_harm_vs_dump'] == 'against'
    assert discard.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)


def test_training_readings():
    ce = {17: dict(sa=4.89, xsa=4.80, sanull=4.84, xsanull=4.80, xsaprev=4.88),
          29: dict(sa=4.90, xsa=4.82, sanull=4.85, xsanull=4.82, xsaprev=4.89)}
    numbers, v = discard.training_readings(ce)
    assert v['noop'] == 'no-op explains much of the XSA gain (candidate)'
    assert v['sa_null_vs_sa'] == 'off-by-one helps SA' and v['self_specificity'] == 'self direction specific'
    same = {s: dict(r, sanull=r['sa'], xsaprev=r['xsa']) for s, r in ce.items()}
    _, v = discard.training_readings(same)
    assert v['noop'] == 'no-op does not explain the XSA gain' and v['self_specificity'] == 'any token direction works'


def test_plan_fits_and_budget():
    budget = json.loads(Path('evidence/discard/budget.json').read_text())
    plan = discard.allocation_plan([650.] * 3, 5 * 2**30, discard.CHECKPOINT_BYTES, budget)
    assert plan['fits'] and plan['train_seconds'] == [1200] * 6


@pytest.mark.parametrize('kind', ['xsa', 'sa'])
def test_probe_pipeline_end_to_end_on_a_trained_fixture_checkpoint(tmp_path, kind):
    from xsa.data import TokenData
    from xsa.evaluate import evaluate, load_model
    from xsa.grid import window_losses
    from xsa.train import Trainer
    c = config(); c['model'].update(attention_type=kind)
    data = tiny_data(tmp_path/'data')
    Trainer(c, data, tmp_path/'run', 'cpu').run()
    record = evaluate(tmp_path/'run'/'checkpoint.pt', data, 'cpu')
    model, state = load_model(tmp_path/'run'/'checkpoint.pt', 'cpu')
    cfg = state['config']
    tokens = TokenData(data, 'val', cfg['model']['seq_len'])
    locations = tokens.fixed_windows(cfg['train']['eval_windows'], cfg['eval_seed'])
    native = window_losses(model, tokens, locations, 'cpu', cfg['train']['precision'])
    assert sum(native) / len(native) == pytest.approx(record['cross_entropy'], abs=1e-6)
    g = discard.geometry(model.float(), tokens, locations, 'cpu')
    assert len(g['c_context_over_y']) == cfg['model']['n_layers']
    endpoint = 'restore_all_eps0.0' if kind == 'xsa' else 'restore_all_eps1.0'
    specs = [s for s in discard.probe_specs(kind) if 'head_L' not in s['name'] or s['name'].endswith(('L1H1', 'L2H2'))]
    results = {}
    for spec in specs:
        if spec.get('heads') and spec['heads'][0][0] >= cfg['model']['n_layers']: continue
        discard.install_probe(model, spec)
        losses = window_losses(model, tokens, locations, 'cpu', cfg['train']['precision'])
        results[spec['name']] = sum(losses) / len(losses)
        assert math.isfinite(results[spec['name']])
    assert results['native'] == pytest.approx(record['cross_entropy'], abs=1e-6)
    assert results[endpoint] == pytest.approx(record['cross_entropy'], abs=1e-4)


def test_chain_dependencies_scripts_and_budget():
    from xsa.discard_submission import budget_view, chain_plan, sbatch_command
    budget = json.loads(Path('evidence/discard/budget.json').read_text())
    jobs = chain_plan('verify', {'verify': 1200, 'probe': 3600, 'train': [1200] * 6, 'collect': 1800})
    assert [j[1] for j in jobs] == ['verify', 'probe'] + ['train'] * 6 + ['collect']
    assert jobs[1][4] == [('afterok', 'discard-verify-v1')] and jobs[2][4] == [('afterok', 'discard-verify-v1')]
    assert all(('afterany', jobs[i - 1][0]) in jobs[i][4] for i in range(3, 8))
    assert {k for _, k in jobs[-1][4]} == {j[0] for j in jobs if j[1] in ('train', 'probe')}
    gpu = sum(s for _, k, _, s, _ in jobs if k != 'collect')
    assert gpu <= budget['gpu_seconds'] and 1800 <= budget['cpu_seconds']
    assert budget_view([{'kind': 'probe', 'seconds': 1}]) == [{'kind': 'train', 'seconds': 1}]
    assert sbatch_command('k', 'probe', None, 60)[-1] == 'slurm/discard_probe.sbatch'
    text = Path('slurm/discard_train.sbatch').read_text()
    assert all(t in text for t in discard.TRAIN_TAGS) and 'xsa.discard' in text
    for name in ('verify', 'probe', 'collect'):
        script = Path(f'slurm/discard_{name}.sbatch').read_text()
        assert 'xsa.discard' in script and 'grid' not in script
