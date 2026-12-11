"""Mechanism stage: direction/magnitude controls, verification gate, collection.

Runs from a fresh account: the data and shared initialization are re-created
and must match the recorded hashes; SA/XSA are retrained beside the two new
controls (norm-matched SA, norm-restored XSA) so all four share one software
and hardware environment. Experiment 2 geometry analysis runs on CPU.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

from .direction_a import committed_training

ROOT = Path('evidence/mechanism')
TAGS = ('sa', 'xsa', 'nmsa', 'nrxsa')
KINDS = {'sa': 'sa', 'xsa': 'xsa', 'nmsa': 'norm_matched_sa', 'nrxsa': 'norm_restored_xsa'}
LABELS = {'sa': 'SA', 'xsa': 'XSA', 'nmsa': 'Norm-matched SA', 'nrxsa': 'Norm-restored XSA'}
RUNS = [Path(f'runs/mechanism-{tag}-s17') for tag in TAGS]
DATA = Path('data/pilot-v2')
INITIAL = Path('runs/initial/pilot-s17.pt')
# Committed compact records of the original SA/XSA pilot runs (other account).
REFERENCE = {k: Path(f'evidence/direction_a/results/pilot-{k}-s17') for k in ('sa', 'xsa')}
# Largest measured pilot checkpoint (B/C report); no local checkpoint exists before training.
CHECKPOINT_BYTES = 359_483_267
MIN_TESTS = 127
PROJECT_CAP = 12 * 2**30


def reference_identity():
    """Recorded data/initialization/recipe hashes that the re-created inputs must match."""
    records = [json.loads((REFERENCE[k]/'evaluation.json').read_text()) for k in ('sa', 'xsa')]
    keys = ('data_manifest_sha256', 'initial_state_sha256', 'comparison_config_sha256', 'evaluation_windows_sha256')
    if any(records[0][k] != records[1][k] for k in keys): raise ValueError('reference records disagree')
    return {k: records[0][k] for k in keys}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def source_hashes():
    paths = list(Path('xsa').glob('*.py')) + list(Path('tests').glob('*.py'))
    paths += [Path(f'configs/mechanism_{tag}.json') for tag in TAGS]
    paths += list(Path('slurm').glob('mechanism_*.sbatch')) + [Path('slurm/train.sbatch'), Path('slurm/prepare.sbatch')]
    paths += [ROOT/'budget.json', ROOT/'pre_mechanism_model.py', Path('MECHANISM_PROTOCOL.md')]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def allocation_plan(compute_seconds, project_bytes, checkpoint_bytes, budget):
    """Same margins as B/C: 50% compute + 120s, >=20 min; retained pairs for all runs + one temporary."""
    seconds = [max(1200, math.ceil((t * 1.5 + 120) / 60) * 60) for t in compute_seconds]
    peak = project_bytes + (2 * len(TAGS) + 1) * checkpoint_bytes + 128 * 2**20
    return {'train_seconds': seconds, 'compute_only_seconds': compute_seconds, 'project_peak_bytes': peak,
            'fits': len(seconds) == len(TAGS) and sum(seconds) + budget['verification_gpu_seconds'] <= budget['gpu_seconds']
                    and peak <= budget['project_bytes'],
            'assumptions': 'Same A6000/batch/precision as B/C; 50% compute margin +120s per run; latest/previous '
                           'pairs for all four runs, one atomic temporary, 128MiB metadata allowance. The virtual '
                           'environment lives outside the project (symlinked .venv) and is not counted. Queue time excluded.'}


def paired(records, baselines):
    """CE, paired differences and 2000-resample window bootstrap (RNG 2026), as in B/C."""
    import numpy as np
    sa, xsa = baselines['sa'], baselines['xsa']
    gap = sa['cross_entropy'] - xsa['cross_entropy']
    rows = []
    for r in records:
        if len(r['window_losses']) != 64 or not all(math.isfinite(x) for x in r['window_losses']):
            raise ValueError('invalid window losses')
        ce = float(np.mean(r['window_losses']))
        if not math.isclose(ce, r['cross_entropy'], rel_tol=0, abs_tol=1e-10):
            raise ValueError('reported CE disagrees with window losses')
        row = {'attention': r['attention'], 'cross_entropy': ce, 'perplexity': math.exp(ce),
               'fraction_of_sa_xsa_gap_recovered': (sa['cross_entropy'] - ce) / gap}
        for name, base in (('sa', sa), ('xsa', xsa)):
            delta = np.asarray(r['window_losses']) - np.asarray(base['window_losses'])
            boot = np.random.default_rng(2026).choice(delta, (2000, 64), replace=True).mean(1)
            row[f'minus_{name}'] = float(delta.mean())
            row[f'minus_{name}_window_bootstrap_95ci'] = np.quantile(boot, [.025, .975]).tolist()
        rows.append(row)
    return rows


def check_matched(records):
    for r in records:
        if (r['tokens'], r['update'], r['seed'], r['scientific_result'], r['evaluated_tokens']) != (67108864, 2048, 17, True, 32768):
            raise ValueError(f"incomplete or unmatched run: {r['attention']}")
    for key in ('comparison_config_sha256', 'data_manifest_sha256', 'evaluation_windows_sha256', 'initial_state_sha256'):
        if len({r[key] for r in records}) != 1:
            raise ValueError(f'unmatched {key}')


def gate(tag=None, reserved_seconds=None):
    """Standard-library check run before every training job (also inside the job itself)."""
    proof = json.loads((ROOT/'verification.json').read_text())
    if not proof['passed'] or proof['source_sha256'] != source_hashes():
        raise ValueError('GPU verification absent/failed or frozen sources changed')
    plan = json.loads(Path('MECHANISM_PLAN.json').read_text())
    if not plan['fits'] or plan != proof['plan']:
        raise ValueError('resource plan changed or does not fit')
    if tag is not None and (reserved_seconds is None or reserved_seconds < plan['train_seconds'][TAGS.index(tag)]):
        raise ValueError(f'walltime {reserved_seconds}s below the verified plan for {tag}')
    return proof


def check_complete(tag):
    """A clean early stop (SIGUSR1 before walltime) still exits 0 and writes an evaluation;
    fail the job unless the full budget was trained, so the run is resumed, not collected."""
    path = RUNS[TAGS.index(tag)]/'evaluation.json'
    record = json.loads(path.read_text()) if path.exists() else {}
    if (record.get('update'), record.get('tokens'), record.get('attention')) != (2048, 67108864, KINDS[tag]):
        raise ValueError(f'{tag} incomplete: update={record.get("update")}; resume from its checkpoint')
    return record


def verify(test_xml):
    import xml.etree.ElementTree as ET
    from .benchmark import benchmark
    from .config import load_config
    from .data import checksum, validate_manifest
    from .evaluate import comparison_hash
    from .initialize import architecture
    from .model import GPT, ModelConfig
    from .train import load_checkpoint, state_hash
    suites = list(ET.parse(test_xml).getroot().iter('testsuite'))
    counts = {k: sum(int(s.attrib.get(k, 0)) for s in suites) for k in ('tests', 'failures', 'errors', 'skipped')}
    if counts['tests'] < MIN_TESTS or any(counts[k] for k in ('failures', 'errors', 'skipped')):
        raise ValueError(f'CUDA correctness gate failed: {counts}')
    recorded = reference_identity()
    validate_manifest(DATA)
    if checksum(DATA/'manifest.json') != recorded['data_manifest_sha256']:
        raise ValueError('re-created data manifest differs from the recorded pilot data')
    initial = load_checkpoint(INITIAL)
    configs = []
    for tag in TAGS:
        cfg = load_config(f'configs/mechanism_{tag}.json')
        if cfg['model']['attention_type'] != KINDS[tag]: raise ValueError('config/method mismatch')
        if architecture(cfg) != initial['architecture'] or cfg['seed'] != initial['seed']:
            raise ValueError('initialization architecture mismatch')
        cfg['initial_state_path'] = str(INITIAL)
        if comparison_hash(cfg) != recorded['comparison_config_sha256']: raise ValueError('pilot recipe changed')
        model = GPT(ModelConfig(**cfg['model'])); model.load_state_dict(initial['model'])
        if state_hash(model) != recorded['initial_state_sha256']:
            raise ValueError('re-created initialization differs from the recorded state')
        configs.append(cfg); del model
    del initial
    profile = benchmark(load_config('configs/pilot.json'), 8, 3, 12,
                        variants=[dict(attention_type=KINDS[t]) for t in TAGS])
    write_json(ROOT/'profile.json', profile)
    compute = [r['estimated_run_gpu_hours'] * 3600 for r in profile['results']]
    disk = int(subprocess.check_output(['du', '-sb', '.'], text=True).split()[0])
    budget = json.loads((ROOT/'budget.json').read_text())
    plan = allocation_plan(compute, disk, CHECKPOINT_BYTES, budget)
    quota = subprocess.check_output(['/usr/lpp/mmfs/bin/mmlsquota', '-u', os.environ['USER'], 'insomnia'], text=True)
    (ROOT/'quota-at-verification.txt').write_text(quota)
    home = next(line.split() for line in quota.splitlines() if line.split()[:2] == ['insomnia', 'home'])
    quota_free = (int(home[5]) - int(home[3]) - int(home[6])) * 1024
    plan['home_quota_free_bytes'] = quota_free
    plan['fits'] = plan['fits'] and plan['project_peak_bytes'] - disk < quota_free
    plan['configs'] = configs
    write_json('MECHANISM_PLAN.json', plan)
    proof = {'passed': True, 'tests': counts, 'recorded_identity': recorded, 'data_manifest_matches_record': True,
             'initial_state_matches_record': True, 'source_sha256': source_hashes(), 'plan': plan, 'project_bytes': disk,
             'initial_file_sha256': checksum(INITIAL), 'job_id': os.environ.get('SLURM_JOB_ID')}
    write_json(ROOT/'verification.json', proof)
    if not plan['fits']: raise ValueError('mechanism runs exceed time/storage/quota')
    print(json.dumps(proof), flush=True)


def plot_curves(paths, labels, output, minimum_update=0, title='Seed 17 mechanism controls'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .collect import committed_evaluations
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for path, label in zip(paths, labels):
        events = [json.loads(s) for s in (path/'metrics.jsonl').read_text().splitlines()]
        rows = [r for r in committed_evaluations(events, 2048) if r['update'] >= minimum_update]
        for ax, key in zip(axes, ('tokens', 'elapsed_seconds')):
            ax.plot([r[key] for r in rows], [r['cross_entropy'] for r in rows], label=label, marker='.', markersize=3)
            ax.set(xlabel='Processed training tokens' if key == 'tokens' else 'Training/evaluation loop seconds',
                   ylabel='Validation cross-entropy (nats/token)')
            ax.grid(alpha=.2)
    axes[1].legend(fontsize=9)
    fig.suptitle(title + ('; second half enlarged' if minimum_update else ''))
    fig.savefig(output, dpi=170); plt.close(fig)


def reproduction(records, histories):
    """Compare retrained SA/XSA with the committed original records (another account/node)."""
    out = {}
    for tag in ('sa', 'xsa'):
        ref = json.loads((REFERENCE[tag]/'evaluation.json').read_text())
        ref_rows = committed_training([json.loads(s) for s in (REFERENCE[tag]/'metrics.jsonl').read_text().splitlines()])
        new, rows = records[TAGS.index(tag)], histories[TAGS.index(tag)]
        deltas = [abs(a - b) for a, b in zip(new['window_losses'], ref['window_losses'])]
        out[tag] = {'cross_entropy_new': new['cross_entropy'], 'cross_entropy_recorded': ref['cross_entropy'],
                    'cross_entropy_difference': new['cross_entropy'] - ref['cross_entropy'],
                    'max_window_loss_difference': max(deltas),
                    'all_batch_hashes_equal_recorded': [r['batch_sha256'] for r in rows] == [r['batch_sha256'] for r in ref_rows],
                    'checkpoint_bitwise_equal_recorded': new['checkpoint_sha256'] == ref['checkpoint_sha256'],
                    'software_new': new['software'], 'software_recorded': ref['software']}
    return out


def collect():
    import torch
    from .config import tokens_per_update
    from .data import checksum, validate_manifest
    from .evaluate import comparison_hash, load_model
    from .mechanism_analysis import analyze, plot
    gate(); validate_manifest(DATA)
    records, histories, identities, timing, reference = [], [], [], [], None
    for path, tag in zip(RUNS, TAGS):
        record = json.loads((path/'evaluation.json').read_text())
        model, state = load_model(path/'checkpoint.pt', 'cpu')
        if record['attention'] != KINDS[tag] or state['config']['model']['attention_type'] != KINDS[tag]:
            raise ValueError('method mismatch')
        if not all(torch.isfinite(p).all() for p in model.parameters()): raise ValueError(f'nonfinite weights: {path}')
        if checksum(path/'checkpoint.pt') != record['checkpoint_sha256']: raise ValueError('checkpoint/evaluation mismatch')
        if comparison_hash(state['config']) != record['comparison_config_sha256']: raise ValueError('config mismatch')
        if (state['update'], state['tokens_seen'], tokens_per_update(state['config'])) != (2048, 67108864, 32768):
            raise ValueError('incomplete checkpoint/token budget')
        identity = (state['batch_hashes'], state['data_state'], state['initial_state_sha256'],
                    state['data_manifest_sha256'], state['evaluation_windows_sha256'], comparison_hash(state['config']))
        reference = reference or identity
        if identity != reference: raise ValueError(f'checkpoint identity mismatch: {path}')
        rows = committed_training([json.loads(s) for s in (path/'metrics.jsonl').read_text().splitlines()])
        if [r['update'] for r in rows] != list(range(1, 2049)): raise ValueError('incomplete committed history')
        if [r['batch_sha256'] for r in rows] != state['batch_hashes']: raise ValueError('batch history differs')
        if not all(math.isfinite(r['loss']) and math.isfinite(r['grad_norm']) for r in rows):
            raise ValueError('invalid training metrics')
        runtimes = [json.loads(p.read_text()) for p in path.glob('runtime-*.json')]
        timing.append({'run': str(path), 'training_loop_seconds': state['elapsed_seconds'],
                       'training_loop_tokens_per_second': 67108864 / state['elapsed_seconds'],
                       'peak_training_allocated_bytes': max((r['peak_allocated_bytes'] or 0 for r in runtimes), default=None)})
        identities.append({'run': str(path), 'checkpoint_sha256': record['checkpoint_sha256'],
                           'previous_checkpoint_sha256': checksum(path/'checkpoint.previous.pt'),
                           'parameters': model.parameter_counts()})
        records.append(record); histories.append(rows); del model, state
    check_matched(records)
    recorded = reference_identity()
    for key in ('data_manifest_sha256', 'initial_state_sha256', 'comparison_config_sha256', 'evaluation_windows_sha256'):
        if records[0][key] != recorded[key]: raise ValueError(f'{key} differs from the recorded pilot')
    summary = {'results': paired(records, {'sa': records[0], 'xsa': records[1]}),
               'baselines': 'SA/XSA retrained in this account with the same data, initialization and batch order',
               'reproduction_of_recorded_pilot': reproduction(records, histories),
               'primary_metric': 'token-weighted held-out CE (nats/token)', 'training_seeds': 1, 'selection_data': 'validation',
               'uncertainty_note': '2000 paired window resamples, RNG 2026; windows share documents so intervals may be '
                                   'optimistic; no training-seed variability; no untouched test.'}
    out = ROOT/'results'; out.mkdir(exist_ok=True)
    for path in RUNS:
        shutil.copytree(path, out/path.name, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.pt', '*.tmp'))
    for name, value in [('summary', summary), ('identity', identities), ('timing', timing)]:
        write_json(out/f'{name}.json', value)
    labels = [LABELS[t] for t in TAGS]
    plot_curves(RUNS, labels, out/'curves.png'); plot_curves(RUNS, labels, out/'curves_zoom.png', 1024)
    analysis = ROOT/'analysis'; analysis.mkdir(exist_ok=True)
    results = []
    for path in RUNS:
        result = analyze(path/'checkpoint.pt', DATA)
        write_json(analysis/f'{path.name}.json', result); results.append(result)
    plot(results[:2], analysis/'plots_sa_xsa'); plot(results, analysis/'plots_all')
    for log in Path('logs').glob('mech-*.log'): shutil.copy2(log, ROOT/log.name)
    disk = int(subprocess.check_output(['du', '-sb', '.'], text=True).split()[0])
    if disk > PROJECT_CAP: raise ValueError('project storage exceeded')
    write_json('MECHANISM_MANIFEST.json', {
        'collected': True, 'source_sha256': source_hashes(),
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'summary': summary, 'identities': identities, 'timing': timing, 'project_bytes': disk,
        'jobs': json.loads((ROOT/'job_ledger.json').read_text()), 'next_stage_launched': False})
    print(json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['verify', 'gate', 'complete', 'collect'])
    p.add_argument('--test-xml'); p.add_argument('--tag', choices=TAGS); p.add_argument('--reserved-seconds', type=int)
    a = p.parse_args()
    if a.action == 'verify': verify(a.test_xml)
    elif a.action == 'gate': gate(a.tag, a.reserved_seconds)
    elif a.action == 'complete': check_complete(a.tag)
    else: collect()


if __name__ == '__main__': main()
