"""Partial-removal stage: fixed beta versus the adaptive alignment cap (Direction A).

Six new seed-17 pilot runs in the same account, data, initialization and batch
order as the mechanism stage, whose SA/XSA checkpoints are the baselines:
fixed partial removal z = y - beta (y.u) u at beta in {0.5, 0.75, 0.9}, the cap
at tau in {0.5, 0.6}, and a fixed beta matched to the trained tau=0.5 model
(derived inside its job, after tau=0.5 finishes, from a predeclared rule).
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess

from .direction_a import committed_training
from .mechanism import (CHECKPOINT_BYTES, DATA, INITIAL, check_matched, paired, plot_curves,
                        reference_identity, write_json)

ROOT = Path('evidence/removal')
# Order matters: tau050 trains before bmatch, whose beta is derived from it.
TAGS = ('tau050', 'bmatch', 'beta050', 'beta075', 'beta090', 'tau060')
KINDS = {'tau050': 'alignment_cap', 'tau060': 'alignment_cap', 'bmatch': 'partial_xsa',
         'beta050': 'partial_xsa', 'beta075': 'partial_xsa', 'beta090': 'partial_xsa'}
# Frozen operator parameter per tag; bmatch is derived (None until then).
PARAMS = {'tau050': 0.5, 'tau060': 0.6, 'beta050': 0.5, 'beta075': 0.75, 'beta090': 0.9, 'bmatch': None}
LABELS = {'tau050': 'Cap τ=0.50', 'tau060': 'Cap τ=0.60', 'bmatch': 'Fixed β, matched to τ=0.50',
          'beta050': 'Fixed β=0.50', 'beta075': 'Fixed β=0.75', 'beta090': 'Fixed β=0.90'}
RUNS = [Path(f'runs/removal-{tag}-s17') for tag in TAGS]
BASELINE_TAGS = ('sa', 'xsa')
BASELINES = [Path(f'runs/mechanism-{tag}-s17') for tag in BASELINE_TAGS]
# Committed compact records of those baselines (mechanism stage, commit 18e6a94).
BASELINE_RECORDS = [Path(f'evidence/mechanism/results/mechanism-{tag}-s17') for tag in BASELINE_TAGS]
MATCHED = ROOT/'matched_beta.json'
MATCHED_CONFIG = ROOT/'derived/removal_bmatch.json'
MATCH_SOURCE = 'tau050'
MIN_TESTS = 154
PROJECT_CAP = 12 * 2**30


def param_key(tag):
    return 'alignment_tau' if KINDS[tag] == 'alignment_cap' else 'removal_beta'


def config_path(tag):
    return MATCHED_CONFIG if tag == 'bmatch' else Path(f'configs/removal_{tag}.json')


def source_hashes():
    import hashlib
    paths = list(Path('xsa').glob('*.py')) + list(Path('tests').glob('*.py'))
    paths += [Path(f'configs/removal_{tag}.json') for tag in TAGS if tag != 'bmatch']
    paths += list(Path('slurm').glob('removal_*.sbatch')) + [Path('slurm/train.sbatch')]
    paths += [ROOT/'budget.json', ROOT/'pre_removal_model.py', Path('REMOVAL_PROTOCOL.md')]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def allocation_plan(compute_seconds, project_bytes, checkpoint_bytes, budget):
    """Same margins as earlier stages: 50% compute + 120 s, at least 20 min per run."""
    seconds = [max(1200, math.ceil((t * 1.5 + 120) / 60) * 60) for t in compute_seconds]
    peak = project_bytes + (2 * len(TAGS) + 1) * checkpoint_bytes + 128 * 2**20
    return {'train_seconds': seconds, 'compute_only_seconds': compute_seconds, 'project_peak_bytes': peak,
            'fits': len(seconds) == len(TAGS) and sum(seconds) + budget['verification_gpu_seconds'] <= budget['gpu_seconds']
                    and peak <= budget['project_bytes'],
            'assumptions': 'A6000, pilot batch/precision; 50% compute margin +120 s per run; latest/previous pairs '
                           'for all six runs, one atomic temporary, 128 MiB metadata. Queue time excluded.'}


def matched_beta(heads):
    """Predeclared matching rule: the fixed beta removing the same total self-component
    magnitude as the cap on its own trained activations, sum(beta_eff |c|) / sum(|c|),
    pooled over all analysis tokens, layers and heads (equal token counts per head)."""
    removed = sum(h['all']['removed_self_component']['mean'] * h['all']['removed_self_component']['count'] for h in heads)
    total = sum(h['all']['abs_self_component']['mean'] * h['all']['abs_self_component']['count'] for h in heads)
    if not total > 0: raise ValueError('no self-component to match')
    return removed / total


def matched_config(beta):
    cfg = json.loads(Path('configs/removal_beta050.json').read_text())
    cfg['model']['removal_beta'] = round(beta, 4)
    cfg['label'] = f'Removal bmatch: partial_xsa beta={round(beta, 4)} matched to tau=0.50, seed 17'
    return cfg


def derive_beta(analyze=None):
    """Run inside the bmatch job before training. Idempotent: a resume reuses the frozen value."""
    if MATCHED.exists():
        record = json.loads(MATCHED.read_text())
        if json.loads(MATCHED_CONFIG.read_text()) != matched_config(record['beta']):
            raise ValueError('derived config does not match the recorded beta')
        return record
    if analyze is None:
        from .mechanism_analysis import analyze
    source = RUNS[TAGS.index(MATCH_SOURCE)]
    evaluation = check_complete(MATCH_SOURCE)
    result = analyze(source/'checkpoint.pt', DATA)
    heads = [h for layer in result['layers'] for h in layer['heads']]
    beta = matched_beta(heads)
    token_mean = sum(h['all']['effective_beta']['mean'] for h in heads) / len(heads)
    record = {'beta': round(beta, 4), 'beta_unrounded': beta, 'rule': matched_beta.__doc__.strip(),
              'secondary_token_mean_effective_beta': token_mean,
              'source_run': str(source), 'source_checkpoint_sha256': evaluation['checkpoint_sha256'],
              'analysis_windows': result['windows'], 'tokens_per_head': result['tokens_per_head']}
    MATCHED_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    write_json(MATCHED_CONFIG, matched_config(beta))
    write_json(MATCHED, record)
    return record


def gate(tag=None, reserved_seconds=None):
    """Standard-library check run before every training job (and inside it)."""
    proof = json.loads((ROOT/'verification.json').read_text())
    if not proof['passed'] or proof['source_sha256'] != source_hashes():
        raise ValueError('GPU verification absent/failed or frozen sources changed')
    plan = json.loads(Path('REMOVAL_PLAN.json').read_text())
    if not plan['fits'] or plan != proof['plan']:
        raise ValueError('resource plan changed or does not fit')
    if tag is not None and (reserved_seconds is None or reserved_seconds < plan['train_seconds'][TAGS.index(tag)]):
        raise ValueError(f'walltime {reserved_seconds}s below the verified plan for {tag}')
    return proof


def expected_param(tag):
    if tag != 'bmatch': return PARAMS[tag]
    return json.loads(MATCHED.read_text())['beta'] if MATCHED.exists() else None


def check_complete(tag):
    """Fail unless all 2048 updates were trained with the frozen method and parameter."""
    path = RUNS[TAGS.index(tag)]/'evaluation.json'
    record = json.loads(path.read_text()) if path.exists() else {}
    if (record.get('update'), record.get('tokens'), record.get('attention')) != (2048, 67108864, KINDS[tag]):
        raise ValueError(f'{tag} incomplete: update={record.get("update")}; resume from its checkpoint')
    if record.get(param_key(tag)) != expected_param(tag):
        raise ValueError(f'{tag} trained with {param_key(tag)}={record.get(param_key(tag))}')
    return record


def check_baselines():
    """Mechanism-stage SA/XSA must be the committed, complete runs."""
    out = []
    for run, committed, tag in zip(BASELINES, BASELINE_RECORDS, BASELINE_TAGS):
        record = json.loads((run/'evaluation.json').read_text())
        if record != json.loads((committed/'evaluation.json').read_text()):
            raise ValueError(f'baseline {tag} differs from the committed mechanism record')
        if (record['attention'], record['update'], record['tokens']) != (tag, 2048, 67108864):
            raise ValueError(f'baseline {tag} incomplete')
        out.append(record)
    return out


def verify(test_xml):
    import os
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
    if checksum(DATA/'manifest.json') != recorded['data_manifest_sha256']: raise ValueError('data differs from record')
    baselines = check_baselines()
    for b in baselines:
        if any(b[k] != recorded[k] for k in recorded): raise ValueError('baseline identity differs from record')
    initial = load_checkpoint(INITIAL)
    configs = []
    for tag in TAGS:
        cfg = matched_config(0.5) if tag == 'bmatch' else load_config(str(config_path(tag)))
        if cfg['model']['attention_type'] != KINDS[tag]: raise ValueError('config/method mismatch')
        if tag != 'bmatch' and cfg['model'][param_key(tag)] != PARAMS[tag]: raise ValueError(f'{tag} parameter mismatch')
        if architecture(cfg) != initial['architecture'] or cfg['seed'] != initial['seed']:
            raise ValueError('initialization architecture mismatch')
        cfg['initial_state_path'] = str(INITIAL)
        if comparison_hash(cfg) != recorded['comparison_config_sha256']: raise ValueError('pilot recipe changed')
        model = GPT(ModelConfig(**cfg['model'])); model.load_state_dict(initial['model'])
        if state_hash(model) != recorded['initial_state_sha256']: raise ValueError('initialization differs')
        configs.append(cfg); del model
    del initial
    variants = [{'attention_type': KINDS[t], param_key(t): PARAMS[t] if t != 'bmatch' else 0.5} for t in TAGS]
    profile = benchmark(load_config('configs/pilot.json'), 8, 3, 12, variants=variants)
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
    write_json('REMOVAL_PLAN.json', plan)
    proof = {'passed': True, 'tests': counts, 'recorded_identity': recorded, 'baselines_match_committed': True,
             'source_sha256': source_hashes(), 'plan': plan, 'project_bytes': disk,
             'initial_file_sha256': checksum(INITIAL), 'job_id': os.environ.get('SLURM_JOB_ID')}
    write_json(ROOT/'verification.json', proof)
    if not plan['fits']: raise ValueError('removal runs exceed time/storage/quota')
    print(json.dumps(proof), flush=True)


def removal_curve(rows, output):
    """Gap recovered against the fraction of self-component removed (fixed beta: beta itself)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    fixed = sorted((r['removed_fraction'], r['fraction_of_sa_xsa_gap_recovered'], r['label']) for r in rows if r['kind'] in ('sa', 'xsa', 'partial_xsa'))
    ax.plot([f[0] for f in fixed], [f[1] for f in fixed], marker='o', label='Fixed β (SA = 0, XSA = 1)')
    for r in rows:
        if r['kind'] == 'alignment_cap':
            ax.scatter([r['removed_fraction']], [r['fraction_of_sa_xsa_gap_recovered']], marker='s', s=60, zorder=3,
                       label=f"{r['label']} (x = its removed fraction)")
    ax.axhline(1, color='gray', lw=.6); ax.axhline(0, color='gray', lw=.6)
    ax.set(xlabel='Fraction of self-component magnitude removed', ylabel='Fraction of SA→XSA gap recovered',
           title='Seed 17, pilot scale (one seed; rerun noise ≈ 0.05 of the gap)')
    ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(output, dpi=170); plt.close(fig)


def collect():
    import torch
    from .config import tokens_per_update
    from .data import checksum, validate_manifest
    from .evaluate import comparison_hash, load_model
    from .mechanism_analysis import analyze, plot
    gate(); validate_manifest(DATA)
    baselines = check_baselines()
    records, identities, timing, reference = [], [], [], None
    for path, tag in zip(BASELINES + RUNS, BASELINE_TAGS + TAGS):
        record = json.loads((path/'evaluation.json').read_text())
        if tag in TAGS: check_complete(tag)
        model, state = load_model(path/'checkpoint.pt', 'cpu')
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
        if not all(math.isfinite(r['loss']) and math.isfinite(r['grad_norm']) for r in rows):
            raise ValueError('invalid training metrics')
        runtimes = [json.loads(p.read_text()) for p in path.glob('runtime-*.json')]
        timing.append({'run': str(path), 'training_loop_seconds': state['elapsed_seconds'],
                       'training_loop_tokens_per_second': 67108864 / state['elapsed_seconds'],
                       'peak_training_allocated_bytes': max((r['peak_allocated_bytes'] or 0 for r in runtimes), default=None)})
        identities.append({'run': str(path), 'checkpoint_sha256': record['checkpoint_sha256']})
        records.append(record); del model, state
    check_matched(records)
    out = ROOT/'results'; out.mkdir(exist_ok=True)
    analysis = ROOT/'analysis'; analysis.mkdir(exist_ok=True)
    results = []
    for path in BASELINES + RUNS:
        result = analyze(path/'checkpoint.pt', DATA)
        write_json(analysis/f'{path.name}.json', result); results.append(result)
    rows = paired(records, {'sa': baselines[0], 'xsa': baselines[1]})
    for row, record, tag, result in zip(rows, records, BASELINE_TAGS + TAGS, results):
        row.update(tag=tag, kind=record['attention'], label=LABELS.get(tag, tag.upper()),
                   parameter=None if tag in BASELINE_TAGS else record[param_key(tag)])
        if record['attention'] == 'alignment_cap':
            row['removed_fraction'] = matched_beta([h for layer in result['layers'] for h in layer['heads']])
        else:
            row['removed_fraction'] = {'sa': 0.0, 'xsa': 1.0}.get(tag, row['parameter'])
    matched = json.loads(MATCHED.read_text())
    # Retrained cap tau=0.5 against the recorded Direction A screen (other account, same recipe).
    old = json.loads(Path('evidence/direction_a/results/direction-a-tau050-s17/evaluation.json').read_text())
    new = records[len(BASELINE_TAGS) + TAGS.index('tau050')]
    reproduction = {'cross_entropy_new': new['cross_entropy'], 'cross_entropy_recorded': old['cross_entropy'],
                    'cross_entropy_difference': new['cross_entropy'] - old['cross_entropy'],
                    'same_comparison_config': new['comparison_config_sha256'] == old['comparison_config_sha256']}
    summary = {'results': rows, 'matched_beta': matched, 'reproduction_of_direction_a_tau050': reproduction,
               'baselines': 'mechanism-stage SA/XSA (same account, data, initialization, batch order)',
               'primary_metric': 'token-weighted held-out CE (nats/token)', 'training_seeds': 1,
               'selection_data': 'validation',
               'uncertainty_note': '2000 paired window resamples, RNG 2026; windows share documents so intervals may be '
                                   'optimistic; no training-seed variability (rerun differences up to ~0.005 nats); '
                                   'no untouched test.'}
    for path in RUNS:
        shutil.copytree(path, out/path.name, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.pt', '*.tmp'))
    for name, value in [('summary', summary), ('identity', identities), ('timing', timing)]:
        write_json(out/f'{name}.json', value)
    labels = ['SA', 'XSA'] + [LABELS[t] for t in TAGS]
    title = 'Seed 17 partial removal: fixed β versus cap'
    plot_curves(BASELINES + RUNS, labels, out/'curves.png', title=title)
    plot_curves(BASELINES + RUNS, labels, out/'curves_zoom.png', 1024, title=title)
    removal_curve(rows, out/'gap_vs_removed_fraction.png')
    plot(results, analysis/'plots_all')
    for log in Path('logs').glob('rem-*.log'): shutil.copy2(log, ROOT/log.name)
    disk = int(subprocess.check_output(['du', '-sb', '.'], text=True).split()[0])
    if disk > PROJECT_CAP: raise ValueError('project storage exceeded')
    write_json('REMOVAL_MANIFEST.json', {
        'collected': True, 'source_sha256': source_hashes(),
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'summary': summary, 'identities': identities, 'timing': timing, 'project_bytes': disk,
        'jobs': json.loads((ROOT/'job_ledger.json').read_text()), 'next_stage_launched': False})
    print(json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['verify', 'gate', 'complete', 'derive-beta', 'collect'])
    p.add_argument('--test-xml'); p.add_argument('--tag', choices=TAGS); p.add_argument('--reserved-seconds', type=int)
    a = p.parse_args()
    if a.action == 'verify': verify(a.test_xml)
    elif a.action == 'gate': gate(a.tag, a.reserved_seconds)
    elif a.action == 'complete': check_complete(a.tag)
    elif a.action == 'derive-beta': print(json.dumps(derive_beta()), flush=True)
    else: collect()


if __name__ == '__main__': main()
