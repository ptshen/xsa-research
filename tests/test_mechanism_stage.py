import copy
import json
from pathlib import Path

import pytest

from xsa.mechanism import (CHECKPOINT_BYTES, KINDS, TAGS, allocation_plan, check_matched, paired,
                           reference_identity, reproduction)
from xsa.mechanism_submission import ACCOUNTING, check_stage_order, storage_headroom
from xsa.stage_submission import check_budget

BUDGET = json.loads(Path('evidence/mechanism/budget.json').read_text())


def records():
    root = Path('evidence/direction_a/results')
    return [json.loads((root/f'pilot-{k}-s17/evaluation.json').read_text()) for k in ('sa', 'xsa')]


def test_paired_summary_fraction_recovered_and_intervals():
    sa, xsa = records()
    mid = copy.deepcopy(sa); mid['attention'] = 'norm_matched_sa'
    mid['window_losses'] = [(a + b) / 2 for a, b in zip(sa['window_losses'], xsa['window_losses'])]
    mid['cross_entropy'] = sum(mid['window_losses']) / 64
    rows = paired([sa, xsa, mid], {'sa': sa, 'xsa': xsa})
    assert [r['fraction_of_sa_xsa_gap_recovered'] for r in rows] == pytest.approx([0., 1., .5])
    assert rows[1]['minus_sa'] == pytest.approx(-0.08713721, abs=1e-7)
    low, high = rows[1]['minus_sa_window_bootstrap_95ci']
    assert low < rows[1]['minus_sa'] < high < 0
    bad = copy.deepcopy(mid); bad['cross_entropy'] += 1e-6
    with pytest.raises(ValueError): paired([bad], {'sa': sa, 'xsa': xsa})


def test_matched_identity_checks():
    sa, xsa = records()
    check_matched([sa, xsa])
    for key, value in [('tokens', 1), ('initial_state_sha256', 'x'), ('seed', 29)]:
        bad = copy.deepcopy(xsa); bad[key] = value
        with pytest.raises(ValueError): check_matched([sa, bad])


def test_recorded_identity_is_the_committed_pilot():
    recorded = reference_identity()
    assert recorded['data_manifest_sha256'] == 'a026487cdc6f9c1404016c87dd1799e8def657e65af871513b31c20986719ce4'
    assert recorded['initial_state_sha256'] == '800499a31616c203ec7ee0267d1c99505b74d9ed88d2df0228528491ddcefade'
    # The committed manifest copy is byte-identical to the recorded data manifest.
    import hashlib
    assert hashlib.sha256(Path('evidence/pilot/data_manifest.json').read_bytes()).hexdigest() == recorded['data_manifest_sha256']


def test_reproduction_report_detects_differences():
    sa, xsa = records()
    root = Path('evidence/direction_a/results')
    history = lambda k: [json.loads(s) for s in (root/f'pilot-{k}-s17/metrics.jsonl').read_text().splitlines()]
    from xsa.direction_a import committed_training
    rows = [committed_training(history(k)) for k in ('sa', 'xsa')]
    same = reproduction([sa, xsa], rows)
    assert same['sa']['max_window_loss_difference'] == 0 and same['xsa']['all_batch_hashes_equal_recorded']
    assert same['sa']['checkpoint_bitwise_equal_recorded']
    shifted = copy.deepcopy(sa); shifted['window_losses'][3] += .01; shifted['cross_entropy'] += .01 / 64
    changed = reproduction([shifted, xsa], [rows[0][::-1], rows[1]])
    assert changed['sa']['max_window_loss_difference'] == pytest.approx(.01)
    assert not changed['sa']['all_batch_hashes_equal_recorded']


def test_allocation_plan_and_storage_headroom():
    plan = allocation_plan([570, 600, 600, 600], 3 * 2**30, CHECKPOINT_BYTES, BUDGET)
    assert plan['train_seconds'] == [1200] * 4 and plan['fits']
    assert plan['project_peak_bytes'] == 3 * 2**30 + 9 * CHECKPOINT_BYTES + 128 * 2**20
    assert not allocation_plan([570, 600, 600], 3 * 2**30, CHECKPOINT_BYTES, BUDGET)['fits']
    assert not allocation_plan([2000, 600, 600, 600], 3 * 2**30, CHECKPOINT_BYTES, BUDGET)['fits']
    assert not allocation_plan([570] * 4, 9 * 2**30, CHECKPOINT_BYTES, BUDGET)['fits']
    assert storage_headroom(3 * 2**30, CHECKPOINT_BYTES, 4, BUDGET['project_bytes'])
    assert not storage_headroom(9 * 2**30, CHECKPOINT_BYTES, 4, BUDGET['project_bytes'])


def test_budget_accounting_covers_full_stage():
    assert ACCOUNTING['setup'] == ACCOUNTING['prepare'] == 'collect'
    jobs = [{'key': 's0', 'kind': 'collect', 'seconds': 1800, 'job_id': '0'},  # failed setup, still reserved
            {'key': 's', 'kind': 'collect', 'seconds': 1800, 'job_id': '1'},
            {'key': 'p', 'kind': 'collect', 'seconds': 1200, 'job_id': '2'},
            {'key': 'v', 'kind': 'verify', 'seconds': 600, 'job_id': '3'}]
    for i in range(3): jobs.append({'key': f't{i}', 'kind': 'train', 'seconds': 1200, 'job_id': str(4 + i)})
    check_budget(jobs, BUDGET, 't3', 'train', 1200, [])
    check_budget(jobs, BUDGET, 'c', 'collect', 1200, [])
    with pytest.raises(ValueError): check_budget(jobs, BUDGET, 't3', 'train', 1201, [])
    with pytest.raises(ValueError): check_budget(jobs, BUDGET, 'c', 'collect', 1201, [])
    with pytest.raises(ValueError): check_budget(jobs, BUDGET, 't0', 'train', 10, [])
    with pytest.raises(ValueError): check_budget(jobs, BUDGET, 'x', 'train', 10, ['99|xsa-mech-train|RUNNING'])


def test_stage_order_refuses_repeats_and_skips(tmp_path):
    venv = tmp_path/'venv'
    with pytest.raises(ValueError): check_stage_order('prepare', tmp_path, venv)
    with pytest.raises(ValueError): check_stage_order('verify', tmp_path, venv)
    check_stage_order('setup', tmp_path, venv)
    venv.mkdir()  # Interrupted setup: retry allowed, preparation still refused.
    check_stage_order('setup', tmp_path, venv)
    with pytest.raises(ValueError): check_stage_order('prepare', tmp_path, venv)
    (tmp_path/'.venv').symlink_to(venv)
    with pytest.raises(ValueError): check_stage_order('setup', tmp_path, venv)
    check_stage_order('prepare', tmp_path, venv)
    (tmp_path/'data/pilot-v2').mkdir(parents=True); (tmp_path/'data/pilot-v2/manifest.json').write_text('{}')
    with pytest.raises(ValueError): check_stage_order('prepare', tmp_path, venv)
    with pytest.raises(ValueError): check_stage_order('train', tmp_path, venv)
    (tmp_path/'runs/initial').mkdir(parents=True); (tmp_path/'runs/initial/pilot-s17.pt').write_text('x')
    check_stage_order('train', tmp_path, venv)


def test_frozen_configs_differ_from_pilot_only_in_method_and_label():
    pilot = json.loads(Path('configs/pilot.json').read_text())
    for tag in TAGS:
        cfg = json.loads(Path(f'configs/mechanism_{tag}.json').read_text())
        assert cfg['model'].pop('attention_type') == KINDS[tag]
        pilot_model = dict(pilot['model']); pilot_model.pop('attention_type')
        assert cfg['model'] == pilot_model and cfg['train'] == pilot['train']
        assert {k: v for k, v in cfg.items() if k not in ('label', 'model')} == \
               {k: v for k, v in pilot.items() if k not in ('label', 'model')}


def test_chain_dependencies_gate_training_without_cascading_failures():
    from xsa.mechanism_submission import chain_plan, dependency_flag, sbatch_command
    seconds = {'prepare': 1200, 'verify': 600, 'train': [1200] * 4, 'collect': 1200}
    plan = chain_plan('prepare', seconds)
    assert [k for k, *_ in plan] == ['mech-prepare-v1', 'mech-verify-v1', 'mech-sa-v1', 'mech-xsa-v1',
                                     'mech-nmsa-v1', 'mech-nrxsa-v1', 'mech-collect-v1']
    deps = {k: d for k, _, _, _, d in plan}
    assert deps['mech-verify-v1'] == [('afterok', 'mech-prepare-v1')]
    assert deps['mech-sa-v1'] == [('afterok', 'mech-verify-v1')]
    assert deps['mech-xsa-v1'] == [('afterok', 'mech-verify-v1'), ('afterany', 'mech-sa-v1')]
    assert deps['mech-collect-v1'] == [('afterok', f'mech-{t}-v1') for t in TAGS]
    ids = {k: str(100 + i) for i, (k, *_) in enumerate(plan)}
    assert dependency_flag(deps['mech-xsa-v1'], ids) == 'afterok:101,afterany:102'
    assert dependency_flag(deps['mech-collect-v1'], ids) == 'afterok:102:103:104:105'
    cmd = sbatch_command('mech-xsa-v1', 'train', 'xsa', 1200, 'afterok:101,afterany:102')
    assert '--dependency=afterok:101,afterany:102' in cmd and '--kill-on-invalid-dep=yes' in cmd
    assert '--gres=gpu:A6000:1' in cmd and cmd[-1] == 'slurm/mechanism_train.sbatch' and '--time=00:20:00' in cmd
    assert '--gres=gpu:A6000:1' not in sbatch_command('mech-collect-v1', 'collect', None, 1200)
    later = chain_plan('train', seconds, 'v2')
    assert later[0] == ('mech-sa-v2', 'train', 'sa', 1200, []) and len(later) == 5
    # The whole chain from preparation fits the remaining budget after two setup attempts.
    jobs = [{'key': f's{i}', 'kind': 'collect', 'seconds': 1800, 'job_id': str(i)} for i in range(2)]
    for key, kind, tag, secs, _ in plan:
        check_budget(jobs, BUDGET, key, ACCOUNTING[kind], secs, [])
        jobs.append({'key': key, 'kind': ACCOUNTING[kind], 'seconds': secs, 'job_id': 'planned'})
    with pytest.raises(ValueError): chain_plan('setup', seconds)


def test_complete_check_rejects_clean_early_stop(tmp_path, monkeypatch):
    from xsa.mechanism import check_complete
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match='incomplete'): check_complete('nmsa')
    run = tmp_path/'runs/mechanism-nmsa-s17'; run.mkdir(parents=True)
    record = {'update': 1990, 'tokens': 1990 * 32768, 'attention': 'norm_matched_sa'}
    (run/'evaluation.json').write_text(json.dumps(record))
    with pytest.raises(ValueError, match='incomplete'): check_complete('nmsa')
    record.update(update=2048, tokens=67108864); (run/'evaluation.json').write_text(json.dumps(record))
    assert check_complete('nmsa')['update'] == 2048
    record['attention'] = 'xsa'; (run/'evaluation.json').write_text(json.dumps(record))
    with pytest.raises(ValueError): check_complete('nmsa')


def test_gate_enforces_verified_walltime(tmp_path, monkeypatch):
    import xsa.mechanism as mechanism
    monkeypatch.chdir(tmp_path); (tmp_path/'evidence/mechanism').mkdir(parents=True)
    monkeypatch.setattr(mechanism, 'source_hashes', lambda: {'x': '1'})
    plan = {'fits': True, 'train_seconds': [1200, 1200, 1260, 1200]}
    (tmp_path/'evidence/mechanism/verification.json').write_text(json.dumps({'passed': True, 'source_sha256': {'x': '1'}, 'plan': plan}))
    (tmp_path/'MECHANISM_PLAN.json').write_text(json.dumps(plan))
    mechanism.gate(); mechanism.gate('nmsa', 1260)
    with pytest.raises(ValueError, match='walltime'): mechanism.gate('nmsa', 1200)
    with pytest.raises(ValueError, match='walltime'): mechanism.gate('sa', None)
    monkeypatch.setattr(mechanism, 'source_hashes', lambda: {'x': 'changed'})
    with pytest.raises(ValueError, match='sources changed'): mechanism.gate()
