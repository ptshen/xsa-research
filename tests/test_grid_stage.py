import json
from pathlib import Path

import pytest

from xsa import grid
from xsa.grid import (CAP_SEEDS, CAP_TAGS, CHAINS, GATE_SEEDS, GATE_TAGS, KINDS, PARAM_KEYS, PARAMS, RUN_KEYS, SEEDS,
                      TAGS, allocation_plan, cap_strictness_verdict, effective_config, frontier_verdict, interpolate,
                      peak_bytes, reliance_verdict, select, sign_verdict, summarize)
from xsa.grid_submission import budget_view, chain_plan, sbatch_command

BUDGET = json.loads(Path('evidence/grid/budget.json').read_text())


def test_run_plan_covers_caps_on_three_seeds_and_gates_on_two_in_one_chain():
    assert sorted(RUN_KEYS) == sorted([(s, t) for s in CAP_SEEDS for t in CAP_TAGS] + [(s, t) for s in GATE_SEEDS for t in GATE_TAGS])
    assert len(RUN_KEYS) == len(set(RUN_KEYS)) == 18 and [len(c) for c in CHAINS] == [18] and grid.PARALLEL == 1
    assert SEEDS == (17, *json.loads(Path('configs/confirmation.json').read_text())['paired_seeds'][1:])


def test_effective_configs_change_only_method_parameter_seed_fields_and_label():
    for seed, tag in RUN_KEYS:
        cfg = effective_config(seed, tag)
        base = json.loads(Path('configs/removal_tau050.json').read_text())
        assert cfg['model'].pop(PARAM_KEYS[KINDS[tag]]) == PARAMS[tag]
        assert cfg['model'].pop('attention_type') == KINDS[tag]
        base['model'].pop('alignment_tau'); base['model'].pop('attention_type')
        assert (cfg['seed'], cfg['data_seed'], cfg['eval_seed']) == (seed, seed + 1000, 2017)
        for k in ('seed', 'data_seed', 'label'): cfg.pop(k); base.pop(k)
        assert cfg == base


def test_effective_configs_share_the_recorded_study_hash():
    from xsa.evaluate import comparison_hash
    study = json.loads((grid.baseline_record_dir(17, 'sa')/'evaluation.json').read_text())['study_config_sha256']
    for seed, tag in RUN_KEYS:
        cfg = effective_config(seed, tag); cfg['initial_state_path'] = f'runs/initial/pilot-s{seed}.pt'
        assert comparison_hash(cfg, across_seeds=True) == study


def test_reused_baselines_are_complete_matched_records():
    hashes = {}
    for seed in SEEDS:
        for tag in ('sa', 'xsa', 'tau050') + grid.fixed_beta_tags(seed):
            r = json.loads((grid.baseline_record_dir(seed, tag)/'evaluation.json').read_text())
            assert (r['seed'], r['update'], r['tokens'], len(r['window_losses'])) == (seed, 2048, 67108864, 64)
            hashes.setdefault(seed, set()).add(r['initial_state_sha256'])
        assert grid.cap050_analysis(seed).exists()
        fixed = [json.loads((grid.baseline_record_dir(seed, t)/'evaluation.json').read_text())['removal_beta']
                 for t in grid.fixed_beta_tags(seed)]
        assert all(0 < b < 1 for b in fixed)
    assert all(len(h) == 1 for h in hashes.values()) and len(set.union(*hashes.values())) == 3
    assert {s: h.pop() for s, h in hashes.items()} == grid.recorded_initial_hashes()


def test_plan_fits_budget_and_storage_at_the_minimum_walltime():
    plan = allocation_plan([600.] * len(TAGS), 4 * 2**30, grid.CHECKPOINT_BYTES, BUDGET)
    assert plan['fits'] and plan['train_seconds'] == [1200] * 18
    assert peak_bytes(0, 18, 1, 1) == 20 + 128 * 2**20
    assert not allocation_plan([600.] * len(TAGS), 6 * 2**30, grid.CHECKPOINT_BYTES, BUDGET)['fits']


def test_chain_dependencies_and_budget_accounting():
    seconds = {'verify': 1200, 'train': [1200] * 18, 'interventions': 1200, 'collect': 2400}
    jobs = chain_plan('verify', seconds)
    keys = [j[0] for j in jobs]
    assert keys[0] == 'grid-verify-v1' and keys[-1] == 'grid-collect-v1' and len(jobs) == 21
    trains = [j for j in jobs if j[1] == 'train']
    firsts = [j for j in trains if j[4] == [('afterok', 'grid-verify-v1')]]
    assert len(firsts) == 1 and all(('afterok', 'grid-verify-v1') in j[4] for j in trains)
    assert jobs[-2][1] == 'interventions' and jobs[-2][4] == [('afterok', 'grid-verify-v1')]
    assert {k for _, k in jobs[-1][4]} == {j[0] for j in jobs if j[1] in ('train', 'interventions')}
    gpu = sum(s for _, k, _, s, _ in jobs if k in ('verify', 'train', 'interventions'))
    assert gpu <= BUDGET['gpu_seconds'] and 2400 <= BUDGET['cpu_seconds']
    assert budget_view([{'kind': 'interventions', 'seconds': 5}]) == [{'kind': 'train', 'seconds': 5}]
    assert sbatch_command('k', 'interventions', None, 1200)[-1] == 'slurm/grid_interventions.sbatch'
    assert '--gres=gpu:A6000:1' in sbatch_command('k', 'interventions', None, 1200)
    assert '--gres=gpu:A6000:1' not in sbatch_command('k', 'collect', None, 1200)


def test_train_script_maps_every_tag():
    text = Path('slurm/grid_train.sbatch').read_text()
    assert all(t in text for t in TAGS) and 'configs/grid_$tag.json' in text


def test_swapped_operator_endpoints_equal_sa_and_xsa():
    import torch
    from xsa.model import GPT, ModelConfig
    small = dict(vocab_size=64, n_layers=2, d_model=32, n_heads=2, head_dim=16, seq_len=16)
    torch.manual_seed(0)
    cap = GPT(ModelConfig(**small, attention_type='alignment_cap', alignment_tau=.5)).eval()
    x = torch.randint(64, (2, 16))
    for beta, kind in ((0., 'sa'), (1., 'xsa')):
        ref = GPT(ModelConfig(**small, attention_type=kind)).eval(); ref.load_state_dict(cap.state_dict())
        swapped = grid.swapped_config(cap.cfg, beta)
        for block in cap.blocks: block.attn.cfg = swapped
        assert torch.equal(cap(x), ref(x))


def test_verdict_rules():
    assert sign_verdict([.02, .03, .01], 'XSA better', 'cap better') == 'XSA better'
    assert sign_verdict([.002, -.003, .001], 'XSA better', 'cap better') == 'no consistent difference'
    assert sign_verdict([.03, -.01, .01], 'XSA better', 'cap better') == 'mixed'
    assert cap_strictness_verdict({.05: 'XSA better', .1: 'XSA better', .2: 'XSA better', .35: 'XSA better'}) == \
        'cap deficit persists when strict'
    assert cap_strictness_verdict({.05: 'no consistent difference', .1: 'XSA better', .2: 'XSA better', .35: 'XSA better'}) == \
        'cap was too permissive'
    assert cap_strictness_verdict({.05: 'mixed', .1: 'XSA better', .2: 'XSA better', .35: 'XSA better'}) == 'inconclusive'
    assert interpolate([(0, 1.), (1, 0.)], .25) == .75 and interpolate([(.5, 1.), (1, 0.)], .2) is None
    assert frontier_verdict([-.03, -.025]) == 'allocation advantage (candidate)'
    assert frontier_verdict([.03, .01]) == 'not distinguishable from fixed β'
    assert frontier_verdict([None, .1]) == 'outside the fixed-β range'
    dx = {s: {0.: .5, .5: .2, .9: .05, 1.: 0.} for s in SEEDS}
    ds = {s: {0.: 0., .5: .01, .9: .02, 1.: .03} for s in SEEDS}
    assert reliance_verdict(dx, ds) == 'consistent with reliance on the discarded direction'
    assert reliance_verdict(ds, dx) == 'against'
    assert select({'a': 4.80, 'b': 4.797, 'c': 4.85}, ('a', 'b', 'c')) == 'a'
    assert select({'a': 4.81, 'b': 4.80, 'c': 4.85}, ('a', 'b', 'c')) == 'b'


def test_summary_on_synthetic_inputs():
    table, removal, fixed = {}, {}, {}
    for s in SEEDS:
        table[s] = {'sa': 4.9, 'xsa': 4.8, 'tau050': 4.83, **{t: 4.8 + .01 * PARAMS[t] for t in CAP_TAGS}}
        removal[s] = {'tau050': .72, **{t: .9 for t in CAP_TAGS}}
        fixed[s] = [(0., 4.9), (.75, 4.85), (.9, 4.81), (1., 4.8)]
        if s in GATE_SEEDS:
            table[s].update({t: 4.75 for t in GATE_TAGS}); removal[s].update({t: .9 for t in GATE_TAGS})
    d = {s: {0.: .1, .5: .05, .9: .01, 1.: 0.} for s in SEEDS}
    out = summarize(table, removal, fixed, d, {s: {b: .001 for b in d[s]} for s in SEEDS})
    assert out['verdicts']['H3_cap_strictness'] == 'cap was too permissive'
    assert out['gates']['gam100']['frontier_advantage'] == pytest.approx([-.06, -.06])
    assert out['verdicts']['H4_inverse_gate_vs_fixed_beta']['gam100'] == 'allocation advantage (candidate)'
    assert out['verdicts']['H4_inverse_gate_vs_xsa']['gam100'] == 'gate better'
    assert out['caps']['xsa']['gap_recovered']['mean'] == pytest.approx(1.)
    assert out['selected_for_replication'] == {'cap': 'tau005', 'inverse_gate': 'gam025'}
    json.dumps(out, allow_nan=False)
