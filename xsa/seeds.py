"""Seed replication stage: every seed-17 claim retrained on seeds 29 and 43.

Seven runs per seed (SA, XSA, norm-matched SA, norm-restored XSA, fixed beta=0.9,
cap tau=0.5, and a fixed beta matched to that seed's own tau=0.5 model with the
frozen removal-stage rule), same data and recipe; each seed has its own
initialization (torch seed = training seed), data order (seed + 1000) and the
shared evaluation windows (eval seed 2017). Seed 17 enters from committed records.
Module-level imports are standard library only (gates run on login nodes).
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

ROOT = Path('evidence/seeds')
SEEDS = (29, 43)
# Order matters: tau050 trains immediately before bmatch, whose beta is derived from it.
TAGS = ('sa', 'xsa', 'nmsa', 'nrxsa', 'beta090', 'tau050', 'bmatch')
KINDS = {'sa': 'sa', 'xsa': 'xsa', 'nmsa': 'norm_matched_sa', 'nrxsa': 'norm_restored_xsa',
         'beta090': 'partial_xsa', 'tau050': 'alignment_cap', 'bmatch': 'partial_xsa'}
PARAMS = {'beta090': 0.9, 'tau050': 0.5}
BASE_CONFIGS = {'sa': 'configs/mechanism_sa.json', 'xsa': 'configs/mechanism_xsa.json',
                'nmsa': 'configs/mechanism_nmsa.json', 'nrxsa': 'configs/mechanism_nrxsa.json',
                'beta090': 'configs/removal_beta090.json', 'tau050': 'configs/removal_tau050.json',
                'bmatch': 'configs/removal_beta050.json'}
LABELS = {'sa': 'SA', 'xsa': 'XSA', 'nmsa': 'Norm-matched SA', 'nrxsa': 'Norm-restored XSA',
          'beta090': 'Fixed β=0.90', 'tau050': 'Cap τ=0.50', 'bmatch': 'Fixed β, matched to τ=0.50'}
RUN_KEYS = [(seed, tag) for seed in SEEDS for tag in TAGS]
DATA = Path('data/pilot-v2')
# Committed seed-17 records (mechanism stage 18e6a94, removal stage ce09ad4).
SEED17 = {**{t: Path(f'evidence/mechanism/results/mechanism-{t}-s17') for t in ('sa', 'xsa', 'nmsa', 'nrxsa')},
          **{t: Path(f'evidence/removal/results/removal-{t}-s17') for t in ('beta090', 'tau050', 'bmatch')}}
SEED17_CAP_ANALYSIS = Path('evidence/removal/analysis/removal-tau050-s17.json')
SEED17_MATCHED = Path('evidence/removal/matched_beta.json')
# Finished runs whose crash-recovery copies are released (user-approved 2026-12-08).
FINISHED = [Path(f'runs/mechanism-{t}-s17') for t in ('sa', 'xsa', 'nmsa', 'nrxsa')] + \
           [Path(f'runs/removal-{t}-s17') for t in ('tau050', 'bmatch', 'beta050', 'beta075', 'beta090', 'tau060')]
DOWNLOAD_CACHE = Path('cache/huggingface')
CHECKPOINT_BYTES = 359_483_267  # largest measured pilot checkpoint
PARALLEL = len(SEEDS)
MIN_TESTS = 172
PROJECT_CAP = 12 * 2**30
T_975_DF2 = 4.302652729911275  # Student t, 97.5% quantile, 2 degrees of freedom (three seeds)


def run_dir(seed, tag):
    return Path(f'runs/seeds-{tag}-s{seed}')


def initial_path(seed):
    return Path(f'runs/initial/pilot-s{seed}.pt')


def matched_path(seed):
    return ROOT/f'matched_beta-s{seed}.json'


def matched_config_path(seed):
    return ROOT/'derived'/f'bmatch-s{seed}.json'


def param_key(tag):
    return {'partial_xsa': 'removal_beta', 'alignment_cap': 'alignment_tau'}.get(KINDS[tag])


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''): h.update(block)
    return h.hexdigest()


def effective_config(seed, tag, beta=None):
    """The configuration training uses: the frozen seed-17 config with the seed override
    `xsa.train --seed` applies (seed, data_seed = seed + 1000, eval_seed 2017)."""
    cfg = json.loads(Path(BASE_CONFIGS[tag]).read_text())
    if tag == 'bmatch':
        if beta is None: raise ValueError('bmatch needs its derived beta')
        cfg['model']['removal_beta'] = round(beta, 4)
    cfg['label'] = f'Seeds {tag}: {KINDS[tag]}' + (f' {param_key(tag)}={cfg["model"][param_key(tag)]}' if param_key(tag) else '') + f', seed {seed}'
    cfg.update(seed=seed, data_seed=seed + 1000, eval_seed=2017)
    return cfg


def source_hashes():
    paths = list(Path('xsa').glob('*.py')) + list(Path('tests').glob('*.py'))
    paths += sorted({Path(p) for p in BASE_CONFIGS.values()}) + [Path('configs/pilot.json')]
    paths += list(Path('slurm').glob('seeds_*.sbatch')) + [Path('slurm/train.sbatch')]
    paths += [ROOT/'budget.json', Path('SEEDS_PROTOCOL.md')]
    return {str(p): sha256(p) for p in sorted(paths)}


def peak_bytes(project_bytes, runs, checkpoint_bytes, parallel=PARALLEL):
    """Each finished run keeps one checkpoint; each in-flight run also holds its previous
    copy and one atomic temporary; 128 MiB metadata allowance."""
    return project_bytes + runs * checkpoint_bytes + 2 * parallel * checkpoint_bytes + 128 * 2**20


def allocation_plan(compute_seconds, project_bytes, checkpoint_bytes, budget):
    """Per tag measured compute -> per run walltime: 50% margin + 120 s, at least 20 min."""
    per_tag = [max(1200, math.ceil((t * 1.5 + 120) / 60) * 60) for t in compute_seconds]
    seconds = [per_tag[TAGS.index(tag)] for _, tag in RUN_KEYS] if len(per_tag) == len(TAGS) else []
    peak = peak_bytes(project_bytes, len(RUN_KEYS), checkpoint_bytes)
    return {'train_seconds': seconds, 'run_keys': [list(k) for k in RUN_KEYS],
            'compute_only_seconds_per_tag': compute_seconds, 'project_peak_bytes': peak,
            'fits': len(seconds) == len(RUN_KEYS) and sum(seconds) + budget['verification_gpu_seconds'] <= budget['gpu_seconds']
                    and peak <= budget['project_bytes'],
            'assumptions': 'A6000, pilot batch/precision; 50% compute margin +120 s per run; one final checkpoint '
                           'per finished run (crash-recovery copy dropped after the completeness check), two runs '
                           'in flight each with previous + temporary, 128 MiB metadata. Queue time excluded.'}


def gate(seed=None, tag=None, reserved_seconds=None):
    """Standard-library check run before every training job (and inside it)."""
    proof = json.loads((ROOT/'verification.json').read_text())
    if not proof['passed'] or proof['source_sha256'] != source_hashes():
        raise ValueError('GPU verification absent/failed or frozen sources changed')
    plan = json.loads(Path('SEEDS_PLAN.json').read_text())
    if not plan['fits'] or plan != proof['plan']:
        raise ValueError('resource plan changed or does not fit')
    if tag is not None:
        need = plan['train_seconds'][RUN_KEYS.index((seed, tag))]
        if reserved_seconds is None or reserved_seconds < need:
            raise ValueError(f'walltime {reserved_seconds}s below the verified plan for {tag} seed {seed}')
    return proof


def expected_param(seed, tag):
    if tag == 'bmatch':
        return json.loads(matched_path(seed).read_text())['beta'] if matched_path(seed).exists() else None
    return PARAMS.get(tag)


def check_complete(seed, tag):
    """Fail unless all 2048 updates were trained with the frozen method, seed and parameter."""
    path = run_dir(seed, tag)/'evaluation.json'
    record = json.loads(path.read_text()) if path.exists() else {}
    if (record.get('update'), record.get('tokens'), record.get('attention'), record.get('seed')) != \
            (2048, 67108864, KINDS[tag], seed):
        raise ValueError(f'{tag} seed {seed} incomplete: update={record.get("update")}; resume from its checkpoint')
    if param_key(tag) and record.get(param_key(tag)) != expected_param(seed, tag):
        raise ValueError(f'{tag} seed {seed} trained with {param_key(tag)}={record.get(param_key(tag))}')
    return record


def drop_backup(seed, tag):
    """After the completeness check: record the crash-recovery copy's hash, then remove it.
    The final checkpoint (hash in evaluation.json) is kept."""
    record = check_complete(seed, tag)
    run = run_dir(seed, tag)
    previous, note = run/'checkpoint.previous.pt', run/'previous_checkpoint.json'
    if sha256(run/'checkpoint.pt') != record['checkpoint_sha256']: raise ValueError('final checkpoint differs from record')
    if not previous.exists():
        if note.exists(): return json.loads(note.read_text())
        raise ValueError('no crash-recovery copy and no record of its removal')
    entry = {'path': str(previous), 'sha256': sha256(previous), 'bytes': previous.stat().st_size,
             'final_checkpoint_sha256': record['checkpoint_sha256'], 'removed': True}
    write_json(note, entry); previous.unlink()
    return entry


def free_storage(runs=FINISHED, cache=DOWNLOAD_CACHE, output=ROOT/'freed_storage.json'):
    """One-off (user-approved 2026-12-08): drop crash-recovery copies of finished runs and
    the download cache. Every final checkpoint is checked against its record first, and
    every removed file's hash is written before anything is deleted."""
    if output.exists(): raise ValueError('storage already freed; inspect the record')
    entries = []
    for run in runs:
        record = json.loads((run/'evaluation.json').read_text())
        if (record['update'], record['tokens']) != (2048, 67108864): raise ValueError(f'{run} incomplete')
        if sha256(run/'checkpoint.pt') != record['checkpoint_sha256']: raise ValueError(f'{run} final checkpoint differs')
        previous = run/'checkpoint.previous.pt'
        entries.append({'path': str(previous), 'sha256': sha256(previous), 'bytes': previous.stat().st_size,
                        'final_checkpoint_sha256': record['checkpoint_sha256']})
    cache_bytes = sum(p.stat().st_size for p in Path(cache).rglob('*') if p.is_file() and not p.is_symlink()) \
        if Path(cache).exists() else 0
    write_json(output, {'authorization': 'user approved 2026-12-08: drop backups + download cache',
                        'removed_checkpoints': entries, 'removed_cache': str(cache), 'removed_cache_bytes': cache_bytes,
                        'kept': 'every final checkpoint.pt (hash verified above) and the prepared data'})
    for e in entries: Path(e['path']).unlink()
    if Path(cache).exists(): shutil.rmtree(cache)
    return json.loads(output.read_text())


def matched_config(seed, beta):
    return effective_config(seed, 'bmatch', beta)


def derive_beta(seed, analyze=None):
    """Run inside the bmatch job before training; idempotent on resume."""
    from .removal import matched_beta
    if matched_path(seed).exists():
        record = json.loads(matched_path(seed).read_text())
        if json.loads(matched_config_path(seed).read_text()) != matched_config(seed, record['beta']):
            raise ValueError('derived config does not match the recorded beta')
        return record
    if analyze is None:
        from .mechanism_analysis import analyze
    evaluation = check_complete(seed, 'tau050')
    source = run_dir(seed, 'tau050')
    result = analyze(source/'checkpoint.pt', DATA)
    heads = [h for layer in result['layers'] for h in layer['heads']]
    beta = matched_beta(heads)
    token_mean = sum(h['all']['effective_beta']['mean'] for h in heads) / len(heads)
    record = {'beta': round(beta, 4), 'beta_unrounded': beta, 'rule': matched_beta.__doc__.strip(), 'seed': seed,
              'secondary_token_mean_effective_beta': token_mean, 'source_run': str(source),
              'source_checkpoint_sha256': evaluation['checkpoint_sha256'],
              'analysis_windows': result['windows'], 'tokens_per_head': result['tokens_per_head']}
    matched_config_path(seed).parent.mkdir(parents=True, exist_ok=True)
    write_json(matched_config_path(seed), matched_config(seed, beta))
    write_json(matched_path(seed), record)
    return record


def verify(test_xml):
    import os
    import xml.etree.ElementTree as ET
    import torch
    from .benchmark import benchmark
    from .config import load_config
    from .data import checksum, validate_manifest
    from .evaluate import comparison_hash
    from .initialize import architecture
    from .mechanism import reference_identity
    from .model import GPT, ModelConfig
    from .train import load_checkpoint, state_hash
    suites = list(ET.parse(test_xml).getroot().iter('testsuite'))
    counts = {k: sum(int(s.attrib.get(k, 0)) for s in suites) for k in ('tests', 'failures', 'errors', 'skipped')}
    if counts['tests'] < MIN_TESTS or any(counts[k] for k in ('failures', 'errors', 'skipped')):
        raise ValueError(f'CUDA correctness gate failed: {counts}')
    recorded = reference_identity()
    study = json.loads((SEED17['sa']/'evaluation.json').read_text())['study_config_sha256']
    validate_manifest(DATA)
    if checksum(DATA/'manifest.json') != recorded['data_manifest_sha256']: raise ValueError('data differs from record')
    pilot = load_config('configs/pilot.json')

    def fresh(seed):
        torch.manual_seed(seed)
        return state_hash(GPT(ModelConfig(**pilot['model'])))
    # The initialization procedure reproduces the recorded seed-17 state.
    if fresh(17) != recorded['initial_state_sha256']: raise ValueError('initialization procedure differs from record')
    initial_hashes, configs = {}, []
    for seed in SEEDS:
        initial = load_checkpoint(initial_path(seed))
        if initial['seed'] != seed: raise ValueError(f'initial state seed {initial["seed"]} != {seed}')
        model = GPT(ModelConfig(**pilot['model'])); model.load_state_dict(initial['model'])
        initial_hashes[seed] = state_hash(model)
        if initial_hashes[seed] != fresh(seed): raise ValueError(f'seed {seed} initialization not reproducible')
        if initial_hashes[seed] == recorded['initial_state_sha256']: raise ValueError('seed did not change initialization')
        for tag in TAGS:
            cfg = effective_config(seed, tag, 0.5 if tag == 'bmatch' else None)
            ModelConfig(**cfg['model'])
            if cfg['model']['attention_type'] != KINDS[tag]: raise ValueError('config/method mismatch')
            if tag in PARAMS and cfg['model'][param_key(tag)] != PARAMS[tag]: raise ValueError(f'{tag} parameter mismatch')
            if architecture(cfg) != initial['architecture']: raise ValueError('initialization architecture mismatch')
            cfg['initial_state_path'] = str(initial_path(seed))
            if comparison_hash(cfg, across_seeds=True) != study: raise ValueError('pilot recipe changed')
            configs.append(cfg)
        del initial, model
    variants = [{'attention_type': KINDS[t], **({param_key(t): PARAMS.get(t, 0.5)} if param_key(t) else {})} for t in TAGS]
    profile = benchmark(pilot, 8, 3, 12, variants=variants)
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
    write_json('SEEDS_PLAN.json', plan)
    proof = {'passed': True, 'tests': counts, 'recorded_identity': recorded, 'study_config_sha256': study,
             'initial_state_sha256': {str(s): h for s, h in initial_hashes.items()},
             'initial_file_sha256': {str(s): checksum(initial_path(s)) for s in SEEDS},
             'source_sha256': source_hashes(), 'plan': plan, 'project_bytes': disk,
             'job_id': os.environ.get('SLURM_JOB_ID')}
    write_json(ROOT/'verification.json', proof)
    if not plan['fits']: raise ValueError('seed runs exceed time/storage/quota')
    print(json.dumps(proof), flush=True)


# ---------- cross-seed statistics (pure; unit-tested) ----------

def seed_stats(values):
    """Mean, sample SD and a t interval over seeds (three seeds: 2 degrees of freedom)."""
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else None
    half = T_975_DF2 * sd / math.sqrt(n) if n == 3 else None
    return {'values': values, 'mean': mean, 'sd': sd, 'min': min(values), 'max': max(values),
            't_95ci': [mean - half, mean + half] if half is not None else None}


def sign_verdict(deltas, positive, negative, tolerance=0.005):
    """Predeclared: a consistent sign on every seed with |mean| > tolerance names a winner;
    |mean| <= tolerance is no consistent difference; anything else is mixed."""
    mean = sum(deltas) / len(deltas)
    if all(d > 0 for d in deltas) and mean > tolerance: return positive
    if all(d < 0 for d in deltas) and mean < -tolerance: return negative
    if abs(mean) <= tolerance: return 'no consistent difference'
    return 'mixed'


def norm_verdict(nmsa_gaps, nrxsa_gaps):
    """Predeclared: direction-not-magnitude replicates if on every seed norm-matched SA
    recovers < 0.25 of the gap and norm-restored XSA > 0.75."""
    if all(g < .25 for g in nmsa_gaps) and all(g > .75 for g in nrxsa_gaps): return 'replicates'
    if any(g > .5 for g in nmsa_gaps) or any(g < .5 for g in nrxsa_gaps): return 'fails on at least one seed'
    return 'mixed'


def stability_verdict(betas, width=0.05):
    return 'stable' if max(betas) - min(betas) <= width else 'varies across seeds'


def summarize_seeds(per_seed):
    """per_seed: {seed: {tag: {'cross_entropy', 'gap', ...}, '_matched_beta': b, '_cap_removed': f}}."""
    seeds = sorted(per_seed)
    ce = {t: [per_seed[s][t]['cross_entropy'] for s in seeds] for t in TAGS}
    gaps = {t: [per_seed[s][t]['gap'] for s in seeds] for t in TAGS}
    contrasts = {'xsa_minus_sa': ('xsa', 'sa'), 'nmsa_minus_sa': ('nmsa', 'sa'), 'nrxsa_minus_xsa': ('nrxsa', 'xsa'),
                 'beta090_minus_xsa': ('beta090', 'xsa'), 'bmatch_minus_tau050': ('bmatch', 'tau050'),
                 'tau050_minus_xsa': ('tau050', 'xsa')}
    deltas = {name: [a - b for a, b in zip(ce[x], ce[y])] for name, (x, y) in contrasts.items()}
    betas = [per_seed[s]['_matched_beta'] for s in seeds]
    return {'seeds': seeds,
            'cross_entropy': {t: seed_stats(v) for t, v in ce.items()},
            'gap_recovered': {t: seed_stats(v) for t, v in gaps.items()},
            'contrasts': {name: seed_stats(v) for name, v in deltas.items()},
            'matched_beta': seed_stats(betas),
            'cap_removed_fraction': seed_stats([per_seed[s]['_cap_removed'] for s in seeds]),
            'verdicts': {
                'xsa_beats_sa_every_seed': all(d < 0 for d in deltas['xsa_minus_sa']),
                'norm_vs_direction': norm_verdict(gaps['nmsa'], gaps['nrxsa']),
                'beta090_vs_xsa': sign_verdict(deltas['beta090_minus_xsa'], 'XSA better', 'β=0.9 better'),
                'cap_vs_matched_beta': sign_verdict(deltas['bmatch_minus_tau050'], 'cap better', 'matched β better'),
                'matched_beta': stability_verdict(betas)}}


def seed_plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    markers = dict(zip(summary['seeds'], 'os^D'))
    for i, tag in enumerate(TAGS):
        stats = summary['gap_recovered'][tag]
        for seed, v in zip(summary['seeds'], stats['values']):
            ax.scatter([i], [v], marker=markers[seed], color='C0', alpha=.7, label=f'seed {seed}' if i == 0 else None)
        ax.hlines(stats['mean'], i - .3, i + .3, color='k', lw=2, label='mean' if i == 0 else None)
    ax.axhline(0, color='gray', lw=.6); ax.axhline(1, color='gray', lw=.6)
    ax.set_xticks(range(len(TAGS)), [LABELS[t] for t in TAGS], rotation=20, ha='right', fontsize=8)
    ax.set(ylabel='Fraction of SA→XSA gap recovered (per seed)', title='Three training seeds (17, 29, 43), pilot scale')
    ax.grid(alpha=.2, axis='y'); ax.legend(fontsize=8)
    fig.savefig(output, dpi=170); plt.close(fig)


def collect():
    import torch
    from .config import tokens_per_update
    from .data import checksum, validate_manifest
    from .direction_a import committed_training
    from .evaluate import comparison_hash, load_model
    from .mechanism import paired, plot_curves
    from .mechanism_analysis import analyze, plot
    from .removal import matched_beta
    proof = gate(); validate_manifest(DATA)
    out, analysis = ROOT/'results', ROOT/'analysis'
    out.mkdir(exist_ok=True); analysis.mkdir(exist_ok=True)
    per_seed, rows_by_seed, identities, timing, results = {}, {}, [], [], []
    # Seed 17 from committed records.
    records17 = {t: json.loads((SEED17[t]/'evaluation.json').read_text()) for t in TAGS}
    cap17 = json.loads(SEED17_CAP_ANALYSIS.read_text())
    all_records = list(records17.values())
    for seed in SEEDS:
        records, reference = {}, None
        for tag in TAGS:
            path = run_dir(seed, tag); record = check_complete(seed, tag)
            model, state = load_model(path/'checkpoint.pt', 'cpu')
            if not all(torch.isfinite(p).all() for p in model.parameters()): raise ValueError(f'nonfinite weights: {path}')
            if checksum(path/'checkpoint.pt') != record['checkpoint_sha256']: raise ValueError('checkpoint/evaluation mismatch')
            if comparison_hash(state['config']) != record['comparison_config_sha256']: raise ValueError('config mismatch')
            if (state['update'], state['tokens_seen'], tokens_per_update(state['config'])) != (2048, 67108864, 32768):
                raise ValueError('incomplete checkpoint/token budget')
            if state['initial_state_sha256'] != proof['initial_state_sha256'][str(seed)]:
                raise ValueError('run did not start from its verified initialization')
            identity = (state['batch_hashes'], state['data_state'], state['initial_state_sha256'],
                        state['data_manifest_sha256'], state['evaluation_windows_sha256'], comparison_hash(state['config']))
            reference = reference or identity
            if identity != reference: raise ValueError(f'checkpoint identity mismatch within seed {seed}: {path}')
            history = committed_training([json.loads(s) for s in (path/'metrics.jsonl').read_text().splitlines()])
            if [r['update'] for r in history] != list(range(1, 2049)): raise ValueError('incomplete committed history')
            if not all(math.isfinite(r['loss']) and math.isfinite(r['grad_norm']) for r in history):
                raise ValueError('invalid training metrics')
            runtimes = [json.loads(p.read_text()) for p in path.glob('runtime-*.json')]
            timing.append({'run': str(path), 'training_loop_seconds': state['elapsed_seconds'],
                           'peak_training_allocated_bytes': max((r['peak_allocated_bytes'] or 0 for r in runtimes), default=None)})
            identities.append({'run': str(path), 'checkpoint_sha256': record['checkpoint_sha256']})
            records[tag] = record; del model, state
            result = analyze(path/'checkpoint.pt', DATA)
            write_json(analysis/f'{path.name}.json', result); results.append(result)
            if tag == 'tau050': cap_result = result
        per_seed[seed] = records
        all_records += list(records.values())
        rows_by_seed[seed] = (records, cap_result)
    # Shared across all three seeds: data, evaluation windows and recipe.
    for key in ('data_manifest_sha256', 'evaluation_windows_sha256', 'study_config_sha256'):
        if len({r[key] for r in all_records}) != 1: raise ValueError(f'seeds differ in {key}')
    if len({r['initial_state_sha256'] for r in all_records}) != 3: raise ValueError('expected three initializations')
    table, rows_out = {}, {}
    for seed, records, cap in [(17, records17, cap17)] + [(s, *rows_by_seed[s]) for s in SEEDS]:
        rows = paired([records[t] for t in TAGS], {'sa': records['sa'], 'xsa': records['xsa']})
        entry = {}
        for tag, row in zip(TAGS, rows):
            row.update(tag=tag, label=LABELS[tag], seed=seed, parameter=records[tag].get(param_key(tag)) if param_key(tag) else None)
            entry[tag] = {'cross_entropy': row['cross_entropy'], 'gap': row['fraction_of_sa_xsa_gap_recovered']}
        beta = json.loads((SEED17_MATCHED if seed == 17 else matched_path(seed)).read_text())['beta']
        entry['_matched_beta'] = beta
        entry['_cap_removed'] = matched_beta([h for layer in cap['layers'] for h in layer['heads']])
        entry['_sa_xsa_gap_nats'] = records['sa']['cross_entropy'] - records['xsa']['cross_entropy']
        table[seed] = entry; rows_out[seed] = rows
    summary = summarize_seeds(table)
    summary.update(per_seed_rows={str(s): r for s, r in rows_out.items()},
                   sa_xsa_gap_nats={str(s): table[s]['_sa_xsa_gap_nats'] for s in table},
                   matched_beta_records={str(s): json.loads(matched_path(s).read_text()) for s in SEEDS},
                   primary_metric='token-weighted held-out CE (nats/token) on the shared 64 windows',
                   training_seeds=[17, *SEEDS], seed17_source='committed mechanism (18e6a94) and removal (ce09ad4) records',
                   uncertainty_note='Seed-level mean, SD and t interval (2 df) over three seeds; per-seed window '
                                    'bootstrap intervals (2000 resamples, RNG 2026) in per_seed_rows. Validation '
                                    'windows were also used for earlier selection; no untouched test.')
    for seed, tag in RUN_KEYS:
        path = run_dir(seed, tag)
        shutil.copytree(path, out/path.name, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.pt', '*.tmp'))
    for name, value in [('summary', summary), ('identity', identities), ('timing', timing)]:
        write_json(out/f'{name}.json', value)
    for seed in SEEDS:
        paths = [run_dir(seed, t) for t in TAGS]
        plot_curves(paths, [LABELS[t] for t in TAGS], out/f'curves_zoom-s{seed}.png', 1024, title=f'Seed {seed}')
    seed_plot(summary, out/'gap_by_seed.png')
    plot(results, analysis/'plots_all')
    for log in Path('logs').glob('seeds-*.log'): shutil.copy2(log, ROOT/log.name)
    disk = int(subprocess.check_output(['du', '-sb', '.'], text=True).split()[0])
    if disk > PROJECT_CAP: raise ValueError('project storage exceeded')
    write_json('SEEDS_MANIFEST.json', {
        'collected': True, 'source_sha256': source_hashes(),
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'summary': summary, 'identities': identities, 'timing': timing, 'project_bytes': disk,
        'jobs': json.loads((ROOT/'job_ledger.json').read_text()), 'next_stage_launched': False})
    print(json.dumps(summary['verdicts']), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['verify', 'gate', 'complete', 'derive-beta', 'drop-backup', 'free-storage', 'collect'])
    p.add_argument('--test-xml'); p.add_argument('--tag', choices=TAGS); p.add_argument('--seed', type=int, choices=SEEDS)
    p.add_argument('--reserved-seconds', type=int)
    a = p.parse_args()
    if a.action in ('complete', 'derive-beta', 'drop-backup') and a.seed is None: p.error('--seed required')
    if a.action == 'verify': verify(a.test_xml)
    elif a.action == 'gate': gate(a.seed, a.tag, a.reserved_seconds)
    elif a.action == 'complete': check_complete(a.seed, a.tag)
    elif a.action == 'derive-beta': print(json.dumps(derive_beta(a.seed)), flush=True)
    elif a.action == 'drop-backup': print(json.dumps(drop_backup(a.seed, a.tag)), flush=True)
    elif a.action == 'free-storage': print(json.dumps(free_storage()), flush=True)
    else: collect()


if __name__ == '__main__': main()
