import json
from pathlib import Path

import pytest

from xsa import seeds
from xsa.seeds import (KINDS, PARAMS, RUN_KEYS, SEEDS, TAGS, allocation_plan, effective_config, norm_verdict,
                       param_key, peak_bytes, seed_stats, sign_verdict, stability_verdict, summarize_seeds)
from xsa.stage_submission import check_budget

BUDGET = json.loads(Path('evidence/seeds/budget.json').read_text())


def test_seeds_are_the_predeclared_confirmation_seeds():
    confirmation = json.loads(Path('configs/confirmation.json').read_text())
    assert [17, *SEEDS] == confirmation['paired_seeds']


def test_effective_configs_differ_from_seed17_only_in_seed_fields_and_label():
    for seed in SEEDS:
        for tag in TAGS:
            cfg = effective_config(seed, tag, .7123 if tag == 'bmatch' else None)
            base = json.loads(Path(seeds.BASE_CONFIGS[tag]).read_text())
            assert cfg['model']['attention_type'] == KINDS[tag]
            assert (cfg['seed'], cfg['data_seed'], cfg['eval_seed']) == (seed, seed + 1000, 2017)
            assert base['eval_seed'] == 2017 and base['data_seed'] == base['seed'] + 1000
            if tag == 'bmatch':
                assert cfg['model'].pop('removal_beta') == .7123; base['model'].pop('removal_beta')
            elif tag in PARAMS:
                assert cfg['model'][param_key(tag)] == PARAMS[tag]
            for k in ('seed', 'data_seed', 'label'): cfg.pop(k); base.pop(k)
            assert cfg == base
    with pytest.raises(ValueError): effective_config(29, 'bmatch')


def test_effective_configs_share_the_recorded_study_hash():
    from xsa.evaluate import comparison_hash
    study = json.loads((seeds.SEED17['sa']/'evaluation.json').read_text())['study_config_sha256']
    for seed, tag in RUN_KEYS:
        cfg = effective_config(seed, tag, .7 if tag == 'bmatch' else None)
        cfg['initial_state_path'] = f'runs/initial/pilot-s{seed}.pt'
        assert comparison_hash(cfg, across_seeds=True) == study


def test_effective_config_matches_train_seed_override():
    from xsa.config import load_config
    for tag in ('sa', 'tau050'):
        cfg = load_config(seeds.BASE_CONFIGS[tag])
        cfg.update(seed=43, data_seed=43 + 1000, eval_seed=2017)  # xsa.train main --seed 43
        mine = effective_config(43, tag); mine.pop('label'); cfg.pop('label')
        assert mine == cfg


def test_seed17_records_are_complete_and_cover_every_tag():
    for tag in TAGS:
        r = json.loads((seeds.SEED17[tag]/'evaluation.json').read_text())
        assert (r['seed'], r['update'], r['attention']) == (17, 2048, KINDS[tag]) and len(r['window_losses']) == 64
    assert json.loads(seeds.SEED17_MATCHED.read_text())['beta'] == .717


def test_allocation_plan_budget_and_storage():
    after_cleanup = 4_300_000_000
    plan = allocation_plan([620] * 7, after_cleanup, seeds.CHECKPOINT_BYTES, BUDGET)
    assert plan['train_seconds'] == [1200] * 14 and plan['fits']
    assert plan['project_peak_bytes'] == after_cleanup + 18 * seeds.CHECKPOINT_BYTES + 128 * 2**20
    # Before cleanup (9.75 GB) the stage does not fit the 12 GiB cap.
    assert not allocation_plan([620] * 7, 9_750_627_294, seeds.CHECKPOINT_BYTES, BUDGET)['fits']
    assert not allocation_plan([620] * 6, after_cleanup, seeds.CHECKPOINT_BYTES, BUDGET)['fits']
    assert not allocation_plan([900] * 7, after_cleanup, seeds.CHECKPOINT_BYTES, BUDGET)['fits']


def test_chain_plan_dependencies_parallel_seeds_and_budget():
    from xsa.mechanism_submission import dependency_flag
    from xsa.seeds_submission import chain_plan, sbatch_command
    seconds = {'verify': 1200, 'train': [1200] * 14, 'collect': 1800}
    plan = chain_plan('verify', seconds)
    keys = [k for k, *_ in plan]
    assert keys == ['seeds-verify-v1'] + [f'seeds-{t}-s{s}-v1' for s in SEEDS for t in TAGS] + ['seeds-collect-v1']
    deps = {k: d for k, _, _, _, d in plan}
    for s in SEEDS:
        assert deps[f'seeds-sa-s{s}-v1'] == [('afterok', 'seeds-verify-v1')]  # both seeds start together
        assert deps[f'seeds-xsa-s{s}-v1'] == [('afterok', 'seeds-verify-v1'), ('afterany', f'seeds-sa-s{s}-v1')]
        assert deps[f'seeds-bmatch-s{s}-v1'] == [('afterok', 'seeds-verify-v1'), ('afterok', f'seeds-tau050-s{s}-v1')]
    # No cross-seed ordering.
    for k, d in deps.items():
        if '-s29-' in k: assert not any('-s43-' in x for _, x in d)
    assert deps['seeds-collect-v1'] == [('afterok', k) for k in keys[1:-1]]
    proposed = []
    for key, kind, run, secs, _ in plan:
        check_budget(proposed, BUDGET, key, kind, secs, [])
        proposed.append({'key': key, 'kind': kind, 'seconds': secs, 'job_id': 'planned'})
    ids = {k: str(100 + i) for i, k in enumerate(keys)}
    assert dependency_flag(deps['seeds-bmatch-s43-v1'], ids) == f"afterok:{ids['seeds-verify-v1']}:{ids['seeds-tau050-s43-v1']}"
    cmd = sbatch_command('seeds-bmatch-s43-v1', 'train', (43, 'bmatch'), 1200, 'afterok:1')
    assert '--job-name=xsa-seed-train-bmatch-s43' in cmd and '--kill-on-invalid-dep=yes' in cmd
    assert cmd[-1] == 'slurm/seeds_train.sbatch' and '--gres=gpu:A6000:1' in cmd
    assert '--gres=gpu:A6000:1' not in sbatch_command('c', 'collect', None, 1800)
    with pytest.raises(ValueError): chain_plan('prepare', seconds)


def test_second_verify_fits_but_not_a_third():
    jobs = [{'key': 'v1', 'kind': 'verify', 'seconds': 1200, 'job_id': '1'}]
    check_budget(jobs, BUDGET, 'v2', 'verify', 600, [])
    with pytest.raises(ValueError): check_budget(jobs, BUDGET, 'v2', 'verify', 1200, [])


def write_run(root, seed, tag, update=2048, **extra):
    run = root/f'runs/seeds-{tag}-s{seed}'; run.mkdir(parents=True)
    (run/'checkpoint.pt').write_bytes(b'final')
    (run/'checkpoint.previous.pt').write_bytes(b'previous')
    record = {'update': update, 'tokens': 67108864 if update == 2048 else 1, 'attention': KINDS[tag], 'seed': seed,
              'checkpoint_sha256': seeds.sha256(run/'checkpoint.pt'), **extra}
    (run/'evaluation.json').write_text(json.dumps(record))
    return run


def test_check_complete_requires_seed_and_parameter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_run(tmp_path, 29, 'beta090', removal_beta=.9)
    seeds.check_complete(29, 'beta090')
    write_run(tmp_path, 43, 'beta090', removal_beta=.75)
    with pytest.raises(ValueError, match='trained with'): seeds.check_complete(43, 'beta090')
    write_run(tmp_path, 29, 'sa', update=1000)
    with pytest.raises(ValueError, match='incomplete'): seeds.check_complete(29, 'sa')
    run = write_run(tmp_path, 43, 'sa')
    record = json.loads((run/'evaluation.json').read_text()); record['seed'] = 17
    (run/'evaluation.json').write_text(json.dumps(record))
    with pytest.raises(ValueError): seeds.check_complete(43, 'sa')


def test_drop_backup_records_hash_then_removes_and_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = write_run(tmp_path, 29, 'sa')
    expected = seeds.sha256(run/'checkpoint.previous.pt')
    entry = seeds.drop_backup(29, 'sa')
    assert entry['sha256'] == expected and not (run/'checkpoint.previous.pt').exists()
    assert (run/'checkpoint.pt').exists()
    assert seeds.drop_backup(29, 'sa') == entry
    # Never on an incomplete run, never if the final checkpoint differs from the record.
    partial = write_run(tmp_path, 43, 'sa', update=100)
    with pytest.raises(ValueError): seeds.drop_backup(43, 'sa')
    assert (partial/'checkpoint.previous.pt').exists()
    bad = write_run(tmp_path, 43, 'xsa'); (bad/'checkpoint.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='differs'): seeds.drop_backup(43, 'xsa')
    assert (bad/'checkpoint.previous.pt').exists()


def test_free_storage_checks_everything_before_deleting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runs = [write_run(tmp_path, 29, t) for t in ('sa', 'xsa')]
    cache = tmp_path/'cache/huggingface'; (cache/'hub').mkdir(parents=True); (cache/'hub/shard').write_bytes(b'x' * 10)
    (tmp_path/'cache/tiktoken').mkdir(); (tmp_path/'cache/tiktoken/enc').write_bytes(b'y')
    (runs[1]/'checkpoint.pt').write_bytes(b'corrupt')
    out = tmp_path/'freed.json'
    with pytest.raises(ValueError): seeds.free_storage(runs, cache, out)
    assert all((r/'checkpoint.previous.pt').exists() for r in runs) and cache.exists() and not out.exists()
    (runs[1]/'checkpoint.pt').write_bytes(b'final')
    record = seeds.free_storage(runs, cache, out)
    assert len(record['removed_checkpoints']) == 2 and record['removed_cache_bytes'] == 10
    assert not any((r/'checkpoint.previous.pt').exists() for r in runs) and all((r/'checkpoint.pt').exists() for r in runs)
    assert not cache.exists() and (tmp_path/'cache/tiktoken/enc').exists()
    with pytest.raises(ValueError, match='already'): seeds.free_storage(runs, cache, out)


def fake_heads(removed, total):
    return {'layers': [{'heads': [{'all': {'removed_self_component': {'mean': removed, 'count': 10},
                                           'abs_self_component': {'mean': total, 'count': 10},
                                           'effective_beta': {'mean': .5}}}]}],
            'windows': 64, 'tokens_per_head': 32768}


def test_derive_beta_per_seed_frozen_and_reused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in set(seeds.BASE_CONFIGS.values()):
        (tmp_path/f).parent.mkdir(exist_ok=True); (tmp_path/f).write_text(Path(Path(__file__).parent.parent/f).read_text())
    (tmp_path/'evidence/seeds').mkdir(parents=True)
    write_run(tmp_path, 29, 'tau050', alignment_tau=.5); write_run(tmp_path, 43, 'tau050', alignment_tau=.5)
    calls = []
    r29 = seeds.derive_beta(29, lambda c, d: calls.append(c) or fake_heads(.7, 1.))
    r43 = seeds.derive_beta(43, lambda c, d: calls.append(c) or fake_heads(.6, 1.))
    assert (r29['beta'], r43['beta']) == (.7, .6) and r29['seed'] == 29
    assert calls == [Path('runs/seeds-tau050-s29/checkpoint.pt'), Path('runs/seeds-tau050-s43/checkpoint.pt')]
    cfg = json.loads(seeds.matched_config_path(43).read_text())
    assert cfg['model']['removal_beta'] == .6 and cfg['seed'] == 43 and cfg['data_seed'] == 1043
    assert seeds.derive_beta(29, lambda *a: pytest.fail('re-analyzed')) == r29
    seeds.write_json(seeds.matched_config_path(29), seeds.matched_config(29, .5))
    with pytest.raises(ValueError, match='derived config'): seeds.derive_beta(29)
    write_run(tmp_path, 29, 'bmatch', removal_beta=.7)
    seeds.write_json(seeds.matched_config_path(29), seeds.matched_config(29, .7))
    seeds.check_complete(29, 'bmatch')


def test_seed_stats_t_interval():
    s = seed_stats([1., 2., 3.])
    assert s['mean'] == 2 and s['sd'] == 1
    assert s['t_95ci'] == pytest.approx([2 - 4.302652729911275 / 3 ** .5, 2 + 4.302652729911275 / 3 ** .5])


def test_verdict_rules():
    assert sign_verdict([-.01, -.02, -.006], 'A', 'B') == 'B'
    assert sign_verdict([.01, .02, .006], 'A', 'B') == 'A'
    assert sign_verdict([-.01, .01, .002], 'A', 'B') == 'no consistent difference'
    assert sign_verdict([-.03, .01, -.002], 'A', 'B') == 'mixed'
    assert sign_verdict([-.004, -.003, -.002], 'A', 'B') == 'no consistent difference'
    assert norm_verdict([.06, .1, .2], [1.05, .9, .8]) == 'replicates'
    assert norm_verdict([.06, .6, .2], [1.05, .9, .8]) == 'fails on at least one seed'
    assert norm_verdict([.06, .3, .2], [1.05, .9, .8]) == 'mixed'
    assert stability_verdict([.717, .70, .74]) == 'stable' and stability_verdict([.717, .6, .74]) != 'stable'


def test_summarize_seeds_contrasts():
    def seed_table(shift, beta):
        ce = {'sa': 4.9, 'xsa': 4.8, 'nmsa': 4.895, 'nrxsa': 4.795, 'beta090': 4.79, 'tau050': 4.84, 'bmatch': 4.85}
        out = {t: {'cross_entropy': v + shift, 'gap': (4.9 - v) / .1} for t, v in ce.items()}
        out.update(_matched_beta=beta, _cap_removed=beta)
        return out
    summary = summarize_seeds({17: seed_table(0, .717), 29: seed_table(.01, .70), 43: seed_table(-.01, .73)})
    assert summary['contrasts']['beta090_minus_xsa']['mean'] == pytest.approx(-.01)
    assert summary['verdicts'] == {'xsa_beats_sa_every_seed': True, 'norm_vs_direction': 'replicates',
                                   'beta090_vs_xsa': 'β=0.9 better', 'cap_vs_matched_beta': 'cap better',
                                   'matched_beta': 'stable'}
    assert summary['gap_recovered']['nmsa']['mean'] == pytest.approx(.05)


def test_gate_checks_walltime_per_seed_and_tag(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = {'fits': True, 'train_seconds': [1200] * 13 + [1500]}
    (tmp_path/'evidence/seeds').mkdir(parents=True)
    seeds.write_json('SEEDS_PLAN.json', plan)
    monkeypatch.setattr(seeds, 'source_hashes', lambda: {'x': '1'})
    seeds.write_json(tmp_path/'evidence/seeds/verification.json', {'passed': True, 'source_sha256': {'x': '1'}, 'plan': plan})
    seeds.gate(43, 'tau050', 1200)
    with pytest.raises(ValueError, match='walltime'): seeds.gate(43, 'bmatch', 1200)
    seeds.gate(43, 'bmatch', 1500)
    monkeypatch.setattr(seeds, 'source_hashes', lambda: {'x': '2'})
    with pytest.raises(ValueError, match='frozen sources'): seeds.gate()


def test_peak_storage_counts_two_in_flight_runs():
    assert peak_bytes(0, 14, 1) == 14 + 4 + 128 * 2**20


def test_initialization_is_seed_deterministic_and_seed_specific(tmp_path):
    import torch
    from xsa.initialize import create_initial_state
    from xsa.train import load_checkpoint
    cfg = json.loads(Path('configs/smoke.json').read_text())
    hashes = {}
    for seed, name in ((29, 'a'), (29, 'b'), (43, 'c')):
        create_initial_state(dict(cfg, seed=seed), tmp_path/f'{name}.pt')
        state = load_checkpoint(tmp_path/f'{name}.pt')
        hashes[name] = torch.cat([p.flatten() for p in state['model'].values()])
        assert state['seed'] == seed
    assert torch.equal(hashes['a'], hashes['b']) and not torch.equal(hashes['a'], hashes['c'])
