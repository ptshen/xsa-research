import json
from pathlib import Path

import pytest

from xsa.removal import (KINDS, PARAMS, TAGS, allocation_plan, matched_beta, matched_config, param_key)
from xsa.mechanism import CHECKPOINT_BYTES
from xsa.stage_submission import check_budget

BUDGET = json.loads(Path('evidence/removal/budget.json').read_text())


def head(removed, total, count=100):
    return {'all': {'removed_self_component': {'mean': removed, 'count': count},
                    'abs_self_component': {'mean': total, 'count': count}}}


def test_matched_beta_pools_removed_over_total_magnitude():
    assert matched_beta([head(.5, 1.), head(.9, 1.)]) == pytest.approx(.7)
    # Weighted by magnitude, not a mean of per-head ratios.
    assert matched_beta([head(.1, .1), head(0., 1.9)]) == pytest.approx(.05)
    with pytest.raises(ValueError): matched_beta([head(0., 0.)])


def test_frozen_configs_differ_from_pilot_only_in_method_parameter_and_label():
    pilot = json.loads(Path('configs/pilot.json').read_text())
    for tag in TAGS:
        cfg = matched_config(.6123) if tag == 'bmatch' else json.loads(Path(f'configs/removal_{tag}.json').read_text())
        assert cfg['model'].pop('attention_type') == KINDS[tag]
        value = cfg['model'].pop(param_key(tag))
        assert value == (PARAMS[tag] if tag != 'bmatch' else .6123)
        base = dict(pilot['model']); base.pop('attention_type')
        assert cfg['model'] == base and cfg['train'] == pilot['train']
        assert {k: v for k, v in cfg.items() if k not in ('label', 'model')} == \
               {k: v for k, v in pilot.items() if k not in ('label', 'model')}
    assert matched_config(.612345)['model']['removal_beta'] == .6123


def test_cap_configs_equal_direction_a_configs_except_label():
    for tag, old in (('tau050', 'direction_a_050'),):
        new, before = [json.loads(Path(f'configs/{n}.json').read_text()) for n in (f'removal_{tag}', old)]
        new.pop('label'); before.pop('label')
        assert new == before


def test_allocation_plan_budget_and_storage():
    plan = allocation_plan([620] * 6, 5_100_000_000, CHECKPOINT_BYTES, BUDGET)
    assert plan['train_seconds'] == [1200] * 6 and plan['fits']
    assert not allocation_plan([620] * 5, 5_100_000_000, CHECKPOINT_BYTES, BUDGET)['fits']
    assert not allocation_plan([620] * 6, 9 * 2**30, CHECKPOINT_BYTES, BUDGET)['fits']
    assert not allocation_plan([1200] * 6, 5_100_000_000, CHECKPOINT_BYTES, BUDGET)['fits']


def test_chain_plan_dependencies_and_budget():
    from xsa.mechanism_submission import dependency_flag
    from xsa.removal_submission import chain_plan, sbatch_command
    seconds = {'verify': 600, 'train': [1200] * 6, 'collect': 1200}
    plan = chain_plan('verify', seconds)
    assert [k for k, *_ in plan] == ['rem-verify-v1'] + [f'rem-{t}-v1' for t in TAGS] + ['rem-collect-v1']
    deps = {k: d for k, _, _, _, d in plan}
    assert deps['rem-tau050-v1'] == [('afterok', 'rem-verify-v1')]
    # The matched run needs its source run to have succeeded.
    assert deps['rem-bmatch-v1'] == [('afterok', 'rem-verify-v1'), ('afterok', 'rem-tau050-v1')]
    assert deps['rem-beta050-v1'] == [('afterok', 'rem-verify-v1'), ('afterany', 'rem-bmatch-v1')]
    assert deps['rem-collect-v1'] == [('afterok', f'rem-{t}-v1') for t in TAGS]
    ids = {k: str(100 + i) for i, (k, *_) in enumerate(plan)}
    assert dependency_flag(deps['rem-bmatch-v1'], ids) == 'afterok:100:101'
    cmd = sbatch_command('rem-bmatch-v1', 'train', 'bmatch', 1200, 'afterok:100:101')
    assert cmd[-1] == 'slurm/removal_train.sbatch' and '--kill-on-invalid-dep=yes' in cmd and '--time=00:20:00' in cmd
    assert '--gres=gpu:A6000:1' not in sbatch_command('rem-collect-v1', 'collect', None, 1200)
    jobs = []
    for key, kind, tag, secs, _ in plan:
        check_budget(jobs, BUDGET, key, kind, secs, [])
        jobs.append({'key': key, 'kind': kind, 'seconds': secs, 'job_id': 'planned'})
    with pytest.raises(ValueError): check_budget(jobs, BUDGET, 'extra', 'train', 1201, [])
    assert chain_plan('train', seconds, 'v2')[0] == ('rem-tau050-v2', 'train', 'tau050', 1200, [])
    with pytest.raises(ValueError): chain_plan('prepare', seconds)


def test_complete_check_requires_full_run_and_frozen_parameter(tmp_path, monkeypatch):
    from xsa.removal import check_complete
    monkeypatch.chdir(tmp_path)
    run = tmp_path/'runs/removal-beta075-s17'; run.mkdir(parents=True)
    record = {'update': 1990, 'tokens': 1990 * 32768, 'attention': 'partial_xsa', 'removal_beta': .75}
    (run/'evaluation.json').write_text(json.dumps(record))
    with pytest.raises(ValueError, match='incomplete'): check_complete('beta075')
    record.update(update=2048, tokens=67108864); (run/'evaluation.json').write_text(json.dumps(record))
    assert check_complete('beta075')['update'] == 2048
    record['removal_beta'] = .5; (run/'evaluation.json').write_text(json.dumps(record))
    with pytest.raises(ValueError, match='trained with'): check_complete('beta075')


def test_derive_beta_is_frozen_once_and_reused(tmp_path, monkeypatch):
    import shutil
    import xsa.removal as removal
    monkeypatch.chdir(tmp_path)
    (tmp_path/'configs').mkdir(); shutil.copy(Path(__file__).parents[1]/'configs/removal_beta050.json', tmp_path/'configs')
    with pytest.raises(ValueError, match='incomplete'): removal.derive_beta(analyze=lambda *a: None)
    run = tmp_path/'runs/removal-tau050-s17'; run.mkdir(parents=True)
    (run/'evaluation.json').write_text(json.dumps({'update': 2048, 'tokens': 67108864, 'attention': 'alignment_cap',
                                                   'alignment_tau': .5, 'checkpoint_sha256': 'abc'}))
    calls = []
    def fake(checkpoint, data):
        calls.append(checkpoint)
        h = dict(head(.6, 1.)); h['all']['effective_beta'] = {'mean': .4}
        return {'layers': [{'heads': [h, h]}], 'windows': 64, 'tokens_per_head': 32768}
    record = removal.derive_beta(analyze=fake)
    assert record['beta'] == .6 and record['source_checkpoint_sha256'] == 'abc'
    cfg = json.loads((tmp_path/'evidence/removal/derived/removal_bmatch.json').read_text())
    assert cfg['model']['removal_beta'] == .6 and cfg['model']['attention_type'] == 'partial_xsa'
    assert removal.derive_beta(analyze=fake) == record and len(calls) == 1  # resume reuses
    cfg['model']['removal_beta'] = .7
    (tmp_path/'evidence/removal/derived/removal_bmatch.json').write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='derived config'): removal.derive_beta(analyze=fake)


def test_gate_enforces_verified_walltime(tmp_path, monkeypatch):
    import xsa.removal as removal
    monkeypatch.chdir(tmp_path); (tmp_path/'evidence/removal').mkdir(parents=True)
    monkeypatch.setattr(removal, 'source_hashes', lambda: {'x': '1'})
    plan = {'fits': True, 'train_seconds': [1200, 1260, 1200, 1200, 1200, 1200]}
    (tmp_path/'evidence/removal/verification.json').write_text(json.dumps({'passed': True, 'source_sha256': {'x': '1'}, 'plan': plan}))
    (tmp_path/'REMOVAL_PLAN.json').write_text(json.dumps(plan))
    removal.gate(); removal.gate('bmatch', 1260)
    with pytest.raises(ValueError, match='walltime'): removal.gate('bmatch', 1200)
    monkeypatch.setattr(removal, 'source_hashes', lambda: {'x': 'changed'})
    with pytest.raises(ValueError, match='sources changed'): removal.gate()


def test_every_stage_config_matches_the_shared_initialization_architecture():
    # Regression: removal_beta must not count as architecture (verify job 14310814 failed on this).
    from xsa.initialize import architecture
    pilot = architecture(json.loads(Path('configs/pilot.json').read_text()))
    for tag in TAGS:
        cfg = matched_config(.6123) if tag == 'bmatch' else json.loads(Path(f'configs/removal_{tag}.json').read_text())
        assert architecture(cfg) == pilot, tag


def test_only_never_started_cancelled_jobs_are_released_from_the_budget():
    from xsa.removal_submission import chain_plan, counted_jobs
    accounting = 'JobID|State|ElapsedRaw|ExitCode\n1|FAILED|64|1:0\n2|CANCELLED|0|0:0\n3|CANCELLED by 5|0|0:0\n4|CANCELLED|30|0:15\n'
    jobs = [{'key': f'k{i}', 'kind': 'train', 'seconds': 1200, 'job_id': str(i)} for i in range(1, 5)]
    assert [j['job_id'] for j in counted_jobs(jobs, accounting)] == ['1', '4']
    # The failed first chain (verify ran, everything else unstarted) leaves room for a full second chain.
    first = [{'key': 'rem-verify-v1', 'kind': 'verify', 'seconds': 600, 'job_id': '10'}]
    rows = ['JobID|State|ElapsedRaw|ExitCode', '10|FAILED|64|1:0']
    for i, (key, kind, *_rest) in enumerate(chain_plan('verify', {'verify': 600, 'train': [1200] * 6, 'collect': 1200})[1:]):
        first.append({'key': key, 'kind': kind, 'seconds': 1200, 'job_id': str(11 + i)}); rows.append(f'{11 + i}|CANCELLED|0|0:0')
    proposed = counted_jobs(first, '\n'.join(rows))
    for key, kind, tag, secs, _ in chain_plan('verify', {'verify': 600, 'train': [1200] * 6, 'collect': 1200}, 'v2'):
        check_budget(proposed, BUDGET, key, kind, secs, [])
        proposed.append({'key': key, 'kind': kind, 'seconds': secs, 'job_id': 'planned'})
    with pytest.raises(ValueError, match='budget'): check_budget(proposed, BUDGET, 'x', 'train', 700, [])
