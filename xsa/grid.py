"""Grid stage: cap strictness on three seeds, inverse gate on two, frozen-checkpoint interventions.

Training: cap tau in {0.05, 0.10, 0.20, 0.35} on seeds 17, 29, 43 and the inverse gate
beta = s**gamma, gamma in {0.25, 1, 4}, on seeds 17 and 29 (18 runs, same recipe and per-seed
initialization/data order as the seed stage). Baselines (SA, XSA, fixed beta, cap tau=0.5) are
reused from committed records. Interventions swap the attention operator at inference on
trained SA / XSA / beta=0.9 / tau=0.5 checkpoints (no parameter changes).
Module-level imports are standard library only (gates run on login nodes).
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

ROOT = Path('evidence/grid')
CAP_TAGS = ('tau005', 'tau010', 'tau020', 'tau035')
GATE_TAGS = ('gam025', 'gam100', 'gam400')
TAGS = CAP_TAGS + GATE_TAGS
CAP_SEEDS = (17, 29, 43)
GATE_SEEDS = (17, 29)
SEEDS = (17, 29, 43)
KINDS = {**{t: 'alignment_cap' for t in CAP_TAGS}, **{t: 'inverse_gate' for t in GATE_TAGS}}
PARAMS = {'tau005': .05, 'tau010': .1, 'tau020': .2, 'tau035': .35, 'gam025': .25, 'gam100': 1., 'gam400': 4.}
PARAM_KEYS = {'alignment_cap': 'alignment_tau', 'inverse_gate': 'gate_gamma'}
LABELS = {**{t: f'Cap τ={PARAMS[t]:.2f}' for t in CAP_TAGS}, **{t: f'Inverse gate γ={PARAMS[t]:g}' for t in GATE_TAGS}}
# One sequential chain (user decision 2026-12-08: keeps storage peak under the cap with every
# intervention checkpoint retained; same GPU cost as two chains, about twice the wall time).
CHAINS = ([(17, t) for t in TAGS] + [(29, t) for t in TAGS] + [(43, t) for t in CAP_TAGS],)
RUN_KEYS = [k for chain in CHAINS for k in chain]
DATA = Path('data/pilot-v2')
CHECKPOINT_BYTES = 359_483_267  # largest measured pilot checkpoint
PARALLEL = len(CHAINS)
MIN_TESTS = 201
PROJECT_CAP = 12 * 2**30
T_975 = {2: 4.302652729911275, 1: 12.706204736174698}  # Student t 97.5% quantiles by df

# ---------- reused baselines (committed records) ----------
_MECH = 'evidence/mechanism/results/mechanism-{t}-s17'
_REM = 'evidence/removal/results/removal-{t}-s17'
_SEED = 'evidence/seeds/results/seeds-{t}-s{s}'


def baseline_record_dir(seed, tag):
    """tag in sa, xsa, beta050, beta075, beta090, bmatch, tau050, tau060 (seed 17) or
    sa, xsa, beta090, bmatch, tau050 (seeds 29/43)."""
    if seed == 17:
        return Path((_MECH if tag in ('sa', 'xsa') else _REM).format(t=tag))
    return Path(_SEED.format(t=tag, s=seed))


def cap050_analysis(seed):
    return Path('evidence/removal/analysis/removal-tau050-s17.json') if seed == 17 else \
        Path(f'evidence/seeds/analysis/seeds-tau050-s{seed}.json')


def fixed_beta_tags(seed):
    return ('beta050', 'bmatch', 'beta075', 'beta090') if seed == 17 else ('bmatch', 'beta090')


# Checkpoints on the cluster used for interventions (kept; never archived).
INTERVENTION_TAGS = ('sa', 'xsa', 'beta090', 'tau050')
SWAP_BETAS = (0., .5, .9, 1.)


def intervention_checkpoint(seed, tag):
    if seed == 17:
        return Path(f'runs/mechanism-{tag}-s17' if tag in ('sa', 'xsa') else f'runs/removal-{tag}-s17')
    return Path(f'runs/seeds-{tag}-s{seed}')


def run_dir(seed, tag):
    return Path(f'runs/grid-{tag}-s{seed}')


def initial_path(seed):
    return Path(f'runs/initial/pilot-s{seed}.pt')


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''): h.update(block)
    return h.hexdigest()


def effective_config(seed, tag):
    """The frozen grid config with the `xsa.train --seed` override (seed, data_seed = seed + 1000,
    eval_seed 2017); seed 17 reproduces the recorded seed-17 settings exactly."""
    cfg = json.loads(Path(f'configs/grid_{tag}.json').read_text())
    key = PARAM_KEYS[KINDS[tag]]
    cfg['label'] = f'Grid {tag}: {KINDS[tag]} {key}={cfg["model"][key]}, seed {seed}'
    cfg.update(seed=seed, data_seed=seed + 1000, eval_seed=2017)
    return cfg


def source_hashes():
    paths = list(Path('xsa').glob('*.py')) + list(Path('tests').glob('*.py'))
    paths += [Path(f'configs/grid_{t}.json') for t in TAGS] + [Path('configs/pilot.json')]
    paths += list(Path('slurm').glob('grid_*.sbatch')) + [Path('slurm/train.sbatch')]
    paths += [ROOT/'budget.json', Path('GRID_PROTOCOL.md')]
    return {str(p): sha256(p) for p in sorted(paths)}


def peak_bytes(project_bytes, runs, checkpoint_bytes, parallel=PARALLEL):
    """Each finished run keeps one checkpoint; each in-flight run also holds its previous copy
    and one atomic temporary; 128 MiB metadata allowance."""
    return project_bytes + runs * checkpoint_bytes + 2 * parallel * checkpoint_bytes + 128 * 2**20


def allocation_plan(compute_seconds, project_bytes, checkpoint_bytes, budget):
    """Per tag measured compute -> per run walltime: 50% margin + 120 s, at least 20 min."""
    per_tag = [max(1200, math.ceil((t * 1.5 + 120) / 60) * 60) for t in compute_seconds]
    seconds = [per_tag[TAGS.index(tag)] for _, tag in RUN_KEYS] if len(per_tag) == len(TAGS) else []
    peak = peak_bytes(project_bytes, len(RUN_KEYS), checkpoint_bytes)
    gpu = sum(seconds) + budget['verification_gpu_seconds'] + budget['intervention_gpu_seconds']
    return {'train_seconds': seconds, 'run_keys': [list(k) for k in RUN_KEYS],
            'compute_only_seconds_per_tag': compute_seconds, 'project_peak_bytes': peak,
            'fits': len(seconds) == len(RUN_KEYS) and gpu <= budget['gpu_seconds'] and peak <= budget['project_bytes'],
            'assumptions': 'A6000, pilot batch/precision; 50% compute margin +120 s per run; one final checkpoint '
                           'per finished run (crash-recovery copy dropped after the completeness check), two runs '
                           'in flight each with previous + temporary, 128 MiB metadata. Queue time excluded.'}


def gate(seed=None, tag=None, reserved_seconds=None):
    """Standard-library check run before every training job (and inside it)."""
    proof = json.loads((ROOT/'verification.json').read_text())
    if not proof['passed'] or proof['source_sha256'] != source_hashes():
        raise ValueError('GPU verification absent/failed or frozen sources changed')
    plan = json.loads(Path('GRID_PLAN.json').read_text())
    if not plan['fits'] or plan != proof['plan']:
        raise ValueError('resource plan changed or does not fit')
    if tag is not None:
        need = plan['train_seconds'][RUN_KEYS.index((seed, tag))]
        if reserved_seconds is None or reserved_seconds < need:
            raise ValueError(f'walltime {reserved_seconds}s below the verified plan for {tag} seed {seed}')
    return proof


def check_complete(seed, tag):
    """Fail unless all 2048 updates were trained with the frozen method, seed and parameter."""
    path = run_dir(seed, tag)/'evaluation.json'
    record = json.loads(path.read_text()) if path.exists() else {}
    if (record.get('update'), record.get('tokens'), record.get('attention'), record.get('seed')) != \
            (2048, 67108864, KINDS[tag], seed):
        raise ValueError(f'{tag} seed {seed} incomplete: update={record.get("update")}; resume from its checkpoint')
    key = PARAM_KEYS[KINDS[tag]]
    if record.get(key) != PARAMS[tag]:
        raise ValueError(f'{tag} seed {seed} trained with {key}={record.get(key)}')
    return record


def drop_backup(seed, tag):
    """After the completeness check: record the crash-recovery copy's hash, then remove it."""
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


def recorded_initial_hashes():
    """Seed 17 from the recorded pilot identity; seeds 29/43 from the seed stage's verification."""
    seeds_proof = json.loads(Path('evidence/seeds/verification.json').read_text())
    return {17: seeds_proof['recorded_identity']['initial_state_sha256'],
            **{int(s): h for s, h in seeds_proof['initial_state_sha256'].items()}}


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
    study = json.loads((baseline_record_dir(17, 'sa')/'evaluation.json').read_text())['study_config_sha256']
    validate_manifest(DATA)
    if checksum(DATA/'manifest.json') != recorded['data_manifest_sha256']: raise ValueError('data differs from record')
    pilot = load_config('configs/pilot.json')
    expected = recorded_initial_hashes()
    initial_hashes, configs = {}, []
    for seed in SEEDS:
        initial = load_checkpoint(initial_path(seed))
        if initial['seed'] != seed: raise ValueError(f'initial state seed {initial["seed"]} != {seed}')
        model = GPT(ModelConfig(**pilot['model'])); model.load_state_dict(initial['model'])
        initial_hashes[seed] = state_hash(model)
        if initial_hashes[seed] != expected[seed]: raise ValueError(f'seed {seed} initial state differs from record')
        for s, tag in RUN_KEYS:
            if s != seed: continue
            cfg = effective_config(seed, tag)
            ModelConfig(**cfg['model'])
            if cfg['model']['attention_type'] != KINDS[tag] or cfg['model'][PARAM_KEYS[KINDS[tag]]] != PARAMS[tag]:
                raise ValueError(f'{tag} config/method mismatch')
            if architecture(cfg) != initial['architecture']: raise ValueError('initialization architecture mismatch')
            cfg['initial_state_path'] = str(initial_path(seed))
            if comparison_hash(cfg, across_seeds=True) != study: raise ValueError('pilot recipe changed')
            configs.append(cfg)
        del initial, model
    # Reused baselines: complete records with this seed's initialization; intervention checkpoints intact.
    for seed in SEEDS:
        for tag in ('sa', 'xsa', 'tau050') + fixed_beta_tags(seed):
            r = json.loads((baseline_record_dir(seed, tag)/'evaluation.json').read_text())
            if (r['seed'], r['update'], r['tokens'], r['initial_state_sha256'], r['study_config_sha256']) != \
                    (seed, 2048, 67108864, expected[seed], study):
                raise ValueError(f'baseline {tag} seed {seed} is not a matched complete record')
        for tag in INTERVENTION_TAGS:
            path = intervention_checkpoint(seed, tag)
            r = json.loads((path/'evaluation.json').read_text())
            if checksum(path/'checkpoint.pt') != r['checkpoint_sha256']: raise ValueError(f'{path} checkpoint changed')
            committed = json.loads((baseline_record_dir(seed, tag)/'evaluation.json').read_text())
            if committed['checkpoint_sha256'] != r['checkpoint_sha256']: raise ValueError(f'{path} differs from committed record')
    variants = [{'attention_type': KINDS[t], PARAM_KEYS[KINDS[t]]: PARAMS[t]} for t in TAGS]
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
    write_json('GRID_PLAN.json', plan)
    proof = {'passed': True, 'tests': counts, 'recorded_identity': recorded, 'study_config_sha256': study,
             'initial_state_sha256': {str(s): h for s, h in initial_hashes.items()},
             'source_sha256': source_hashes(), 'plan': plan, 'project_bytes': disk,
             'job_id': os.environ.get('SLURM_JOB_ID')}
    write_json(ROOT/'verification.json', proof)
    if not plan['fits']: raise ValueError('grid runs exceed time/storage/quota')
    print(json.dumps(proof), flush=True)


# ---------- frozen-checkpoint interventions ----------

def swapped_config(cfg, beta):
    """The checkpoint's model config with the operator replaced by fixed removal beta
    (beta=0 is SA and beta=1 is XSA, both exact in partial_project)."""
    from dataclasses import replace
    return replace(cfg, attention_type='partial_xsa', removal_beta=float(beta), alignment_tau=None, gate_gamma=None)


def window_losses(model, tokens, locations, device, precision):
    """The evaluate.py protocol: one window at a time, bf16 autocast as in training."""
    from contextlib import nullcontext
    import torch
    from torch.nn import functional as F
    losses = []
    with torch.no_grad():
        for loc in locations:
            x, y = tokens.batch([loc])
            ctx = torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16) \
                if precision == 'bfloat16' else nullcontext()
            with ctx:
                logits = model(x.to(device))
                nll = F.cross_entropy(logits.float().flatten(0, 1), y.to(device).flatten(), reduction='sum')
            losses.append(float(nll) / y.numel())
    return losses


def interventions(device='cuda'):
    import torch
    from .data import TokenData, checksum
    from .evaluate import load_model
    gate()
    rows = []
    for seed in SEEDS:
        for tag in INTERVENTION_TAGS:
            path = intervention_checkpoint(seed, tag)
            record = json.loads((path/'evaluation.json').read_text())
            if checksum(path/'checkpoint.pt') != record['checkpoint_sha256']: raise ValueError(f'{path} changed')
            model, state = load_model(path/'checkpoint.pt', device)
            cfg = state['config']
            tokens = TokenData(DATA, 'val', cfg['model']['seq_len'])
            locations = tokens.fixed_windows(cfg['train']['eval_windows'], cfg['eval_seed'])
            native_cfg = model.cfg
            native = window_losses(model, tokens, locations, device, cfg['train']['precision'])
            native_ce = sum(native) / len(native)
            max_window = max(abs(a - b) for a, b in zip(native, record['window_losses']))
            base = {'seed': seed, 'checkpoint': tag, 'native_attention': native_cfg.attention_type,
                    'checkpoint_sha256': record['checkpoint_sha256'], 'native_cross_entropy': native_ce,
                    'recorded_cross_entropy': record['cross_entropy'],
                    'native_reproduces_record': abs(native_ce - record['cross_entropy']) <= 1e-4,
                    'native_max_window_difference': max_window}
            for beta in SWAP_BETAS:
                swapped = swapped_config(native_cfg, beta)
                for block in model.blocks: block.attn.cfg = swapped
                losses = window_losses(model, tokens, locations, device, cfg['train']['precision'])
                rows.append({**base, 'swap': 'all_layers', 'layer': None, 'beta': beta,
                             'cross_entropy': sum(losses) / len(losses), 'window_losses': losses})
            if tag in ('sa', 'xsa'):
                opposite = 1. if tag == 'sa' else 0.
                for layer in range(len(model.blocks)):
                    for i, block in enumerate(model.blocks):
                        block.attn.cfg = swapped_config(native_cfg, opposite) if i == layer else native_cfg
                    losses = window_losses(model, tokens, locations, device, cfg['train']['precision'])
                    rows.append({**base, 'swap': 'one_layer', 'layer': layer + 1, 'beta': opposite,
                                 'cross_entropy': sum(losses) / len(losses), 'window_losses': losses})
            del model, state
            if device == 'cuda': torch.cuda.empty_cache()
    write_json(ROOT/'interventions.json', {'rows': rows, 'swap_betas': list(SWAP_BETAS),
                                           'protocol': 'evaluate.py windows/precision; operator swapped at '
                                                       'inference, parameters unchanged'})
    if not all(r['native_reproduces_record'] for r in rows):
        raise ValueError('a native re-evaluation does not reproduce its record; interventions not interpretable')
    print(json.dumps({'rows': len(rows)}), flush=True)


# ---------- statistics and predeclared readings (pure; unit-tested) ----------

def seed_stats(values):
    """Mean, sample SD and a t interval over seeds (df = n - 1; n = 2 or 3)."""
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else None
    half = T_975[n - 1] * sd / math.sqrt(n) if n - 1 in T_975 else None
    return {'values': values, 'mean': mean, 'sd': sd, 'min': min(values), 'max': max(values),
            't_95ci': [mean - half, mean + half] if half is not None else None}


def sign_verdict(deltas, positive, negative, tolerance=0.005):
    """Consistent sign on every seed with |mean| > tolerance names a winner;
    |mean| <= tolerance is no consistent difference; anything else is mixed."""
    mean = sum(deltas) / len(deltas)
    if all(d > 0 for d in deltas) and mean > tolerance: return positive
    if all(d < 0 for d in deltas) and mean < -tolerance: return negative
    if abs(mean) <= tolerance: return 'no consistent difference'
    return 'mixed'


def cap_strictness_verdict(per_tau):
    """H3. per_tau: {tau: verdict of CE(cap) - CE(XSA)} for tau in {0.05, 0.10, 0.20, 0.35}."""
    if any(per_tau[t] in ('no consistent difference', 'cap better') for t in per_tau):
        return 'cap was too permissive'
    if all(per_tau[t] == 'XSA better' for t in (.05, .1, .2)):
        return 'cap deficit persists when strict'
    return 'inconclusive'


def interpolate(points, x):
    """Piecewise-linear interpolation through sorted (x, y) points; None outside their range."""
    points = sorted(points)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return None


def frontier_verdict(advantages, threshold=0.02):
    """H4. advantages: per-seed A = CE(gate) - CE_fixed(R). Thresholds exceed the fixed-beta seed SD."""
    if any(a is None for a in advantages): return 'outside the fixed-β range'
    if all(a < -threshold for a in advantages): return 'allocation advantage (candidate)'
    if all(a > threshold for a in advantages): return 'allocation disadvantage (candidate)'
    return 'not distinguishable from fixed β'


def reliance_verdict(delta_x, delta_s):
    """H5. delta_x / delta_s: {seed: {beta: CE(swapped) - CE(native)}} for XSA / SA checkpoints.
    Consistent with reliance if on every seed XSA is hurt more by adding the self-component back
    than SA is by removing it, at beta 0.5 and at the endpoints, and XSA's damage rises as beta falls."""
    seeds = sorted(delta_x)
    consistent = all(delta_x[s][.5] > delta_s[s][.5] and delta_x[s][0.] > delta_s[s][1.]
                     and delta_x[s][.9] <= delta_x[s][.5] <= delta_x[s][0.] for s in seeds)
    if consistent: return 'consistent with reliance on the discarded direction'
    against = sum(delta_x[s][.5] <= delta_s[s][.5] for s in seeds)
    return 'against' if against >= 2 else 'mixed'


def select(ce_means, order):
    """Lowest mean CE; ties within 0.005 go to the earliest tag in `order` (closest to XSA)."""
    best = min(ce_means.values())
    return next(t for t in order if ce_means[t] - best <= 0.005)


def summarize(table, removal, fixed, deltas_x, deltas_s):
    """table: {seed: {tag: CE}} incl. 'sa', 'xsa', 'tau050'; removal: {seed: {tag: R}};
    fixed: {seed: [(beta, CE)]} incl. (0, SA) and (1, XSA)."""
    gap = lambda s, ce: (table[s]['sa'] - ce) / (table[s]['sa'] - table[s]['xsa'])
    caps = {}
    for tag, tau in [('xsa', 0.)] + [(t, PARAMS[t]) for t in CAP_TAGS] + [('tau050', .5)]:
        ce = [table[s][tag] for s in CAP_SEEDS]
        caps[tag] = {'tau': tau, 'cross_entropy': seed_stats(ce),
                     'gap_recovered': seed_stats([gap(s, table[s][tag]) for s in CAP_SEEDS]),
                     'minus_xsa': seed_stats([table[s][tag] - table[s]['xsa'] for s in CAP_SEEDS]),
                     'removed_fraction': seed_stats([removal[s][tag] for s in CAP_SEEDS]) if tag != 'xsa' else None}
    per_tau = {PARAMS[t]: sign_verdict(caps[t]['minus_xsa']['values'], 'XSA better', 'cap better') for t in CAP_TAGS}
    gates = {}
    for tag in GATE_TAGS:
        adv = [None if (f := interpolate(fixed[s], removal[s][tag])) is None else table[s][tag] - f for s in GATE_SEEDS]
        deltas = [table[s][tag] - table[s]['xsa'] for s in GATE_SEEDS]
        gates[tag] = {'gamma': PARAMS[tag], 'cross_entropy': seed_stats([table[s][tag] for s in GATE_SEEDS]),
                      'gap_recovered': seed_stats([gap(s, table[s][tag]) for s in GATE_SEEDS]),
                      'removed_fraction': seed_stats([removal[s][tag] for s in GATE_SEEDS]),
                      'minus_xsa': seed_stats(deltas), 'frontier_advantage': adv,
                      'vs_fixed_beta': frontier_verdict(adv),
                      'vs_xsa': sign_verdict(deltas, 'XSA better', 'gate better', tolerance=.010)}
    return {'caps': caps, 'gates': gates,
            'verdicts': {'cap_per_tau_vs_xsa': {str(k): v for k, v in per_tau.items()},
                         'H3_cap_strictness': cap_strictness_verdict(per_tau),
                         'H4_inverse_gate_vs_fixed_beta': {t: gates[t]['vs_fixed_beta'] for t in GATE_TAGS},
                         'H4_inverse_gate_vs_xsa': {t: gates[t]['vs_xsa'] for t in GATE_TAGS},
                         'H5_reliance': reliance_verdict(deltas_x, deltas_s)},
            'selected_for_replication': {
                'cap': select({t: caps[t]['cross_entropy']['mean'] for t in CAP_TAGS}, CAP_TAGS),
                'inverse_gate': select({t: gates[t]['cross_entropy']['mean'] for t in GATE_TAGS}, GATE_TAGS)}}


def intervention_deltas(rows, tag):
    out = {}
    for r in rows:
        if r['checkpoint'] == tag and r['swap'] == 'all_layers':
            out.setdefault(r['seed'], {})[r['beta']] = r['cross_entropy'] - r['native_cross_entropy']
    return out


# ---------- plots ----------

def plots(summary, table, removal, fixed, rows, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    outdir.mkdir(parents=True, exist_ok=True)
    markers = dict(zip(SEEDS, 'os^'))
    # Cap strictness: gap recovered vs tau.
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    taus = [summary['caps'][t]['tau'] for t in summary['caps']]
    for i, s in enumerate(CAP_SEEDS):
        ax.plot(taus, [summary['caps'][t]['gap_recovered']['values'][i] for t in summary['caps']],
                marker=markers[s], alpha=.6, label=f'seed {s}')
    ax.plot(taus, [summary['caps'][t]['gap_recovered']['mean'] for t in summary['caps']], 'k-', lw=2, label='mean')
    ax.axhline(1, color='gray', lw=.6); ax.axhline(0, color='gray', lw=.6)
    ax.set(xlabel='cap τ (0 = XSA)', ylabel='fraction of SA→XSA gap recovered', title='Cap strictness, three seeds')
    ax.legend(fontsize=8); fig.savefig(outdir/'cap_tau_gap.png', dpi=170); plt.close(fig)
    # CE minus XSA vs realized removal, all families.
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for s in SEEDS:
        pts = sorted(fixed[s])
        ax.plot([b for b, _ in pts], [c - table[s]['xsa'] for _, c in pts], color='C0', marker=markers[s], alpha=.6,
                label='fixed β' if s == 17 else None)
        caps = [t for t in CAP_TAGS + ('tau050',) if t in removal[s]]
        ax.scatter([removal[s][t] for t in caps], [table[s][t] - table[s]['xsa'] for t in caps], color='C1',
                   marker=markers[s], label='cap' if s == 17 else None)
        gates = [t for t in GATE_TAGS if t in removal[s]]
        ax.scatter([removal[s][t] for t in gates], [table[s][t] - table[s]['xsa'] for t in gates], color='C2',
                   marker=markers[s], label='inverse gate' if s == 17 else None)
    ax.axhline(0, color='gray', lw=.6)
    ax.set(xlabel='realized removal R = Σ(|c|−|c′|)/Σ|c|', ylabel='CE − CE(XSA), same seed (nats/token)',
           title='Loss vs removal (markers: seed 17 ○, 29 □, 43 △)')
    ax.legend(fontsize=8); fig.savefig(outdir/'ce_vs_removal.png', dpi=170); plt.close(fig)
    # Interventions: damage vs swapped beta.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for j, tag in enumerate(INTERVENTION_TAGS):
        for s, d in intervention_deltas(rows, tag).items():
            axes[0].plot(SWAP_BETAS, [d[b] for b in SWAP_BETAS], color=f'C{j}', marker=markers[s], alpha=.7,
                         label=tag if s == 17 else None)
    axes[0].set(xlabel='β swapped in at inference (0 = SA, 1 = XSA)', ylabel='CE − native CE',
                title='All layers swapped'); axes[0].legend(fontsize=8); axes[0].axhline(0, color='gray', lw=.6)
    for j, tag in enumerate(('sa', 'xsa')):
        for s in SEEDS:
            pts = sorted((r['layer'], r['cross_entropy'] - r['native_cross_entropy']) for r in rows
                         if r['checkpoint'] == tag and r['swap'] == 'one_layer' and r['seed'] == s)
            axes[1].plot([p[0] for p in pts], [p[1] for p in pts], color=f'C{j}', marker=markers[s], alpha=.7,
                         label=f'{tag}: swap one layer to {"XSA" if tag == "sa" else "SA"}' if s == 17 else None)
    axes[1].set(xlabel='layer swapped', ylabel='CE − native CE', title='One layer swapped to the opposite operator')
    axes[1].legend(fontsize=8); axes[1].axhline(0, color='gray', lw=.6)
    fig.savefig(outdir/'interventions.png', dpi=170); plt.close(fig)


def collect():
    import torch
    from .config import tokens_per_update
    from .data import checksum, validate_manifest
    from .direction_a import committed_training
    from .evaluate import comparison_hash, load_model
    from .mechanism import plot_curves
    from .mechanism_analysis import analyze, plot
    from .removal import matched_beta
    proof = gate(); validate_manifest(DATA)
    out, analysis = ROOT/'results', ROOT/'analysis'
    out.mkdir(exist_ok=True); analysis.mkdir(exist_ok=True)
    records, identities, timing, results = {}, [], [], []
    references = {}
    for seed in SEEDS:  # batch-order identity per seed from its (kept) SA checkpoint
        _, state = load_model(intervention_checkpoint(seed, 'sa')/'checkpoint.pt', 'cpu')
        references[seed] = (state['batch_hashes'], state['data_state'], state['initial_state_sha256'],
                            state['data_manifest_sha256'], state['evaluation_windows_sha256'])
        del state
    for seed, tag in RUN_KEYS:
        path = run_dir(seed, tag); record = check_complete(seed, tag)
        model, state = load_model(path/'checkpoint.pt', 'cpu')
        if not all(torch.isfinite(p).all() for p in model.parameters()): raise ValueError(f'nonfinite weights: {path}')
        if checksum(path/'checkpoint.pt') != record['checkpoint_sha256']: raise ValueError('checkpoint/evaluation mismatch')
        if comparison_hash(state['config']) != record['comparison_config_sha256']: raise ValueError('config mismatch')
        if record['study_config_sha256'] != proof['study_config_sha256']: raise ValueError('recipe mismatch')
        if (state['update'], state['tokens_seen'], tokens_per_update(state['config'])) != (2048, 67108864, 32768):
            raise ValueError('incomplete checkpoint/token budget')
        if state['initial_state_sha256'] != proof['initial_state_sha256'][str(seed)]:
            raise ValueError('run did not start from its verified initialization')
        identity = (state['batch_hashes'], state['data_state'], state['initial_state_sha256'],
                    state['data_manifest_sha256'], state['evaluation_windows_sha256'])
        if identity != references[seed]: raise ValueError(f'batch order/data/windows differ from seed {seed} SA: {path}')
        history = committed_training([json.loads(s) for s in (path/'metrics.jsonl').read_text().splitlines()])
        if [r['update'] for r in history] != list(range(1, 2049)): raise ValueError('incomplete committed history')
        if not all(math.isfinite(r['loss']) and math.isfinite(r['grad_norm']) for r in history):
            raise ValueError('invalid training metrics')
        runtimes = [json.loads(p.read_text()) for p in path.glob('runtime-*.json')]
        timing.append({'run': str(path), 'training_loop_seconds': state['elapsed_seconds'],
                       'peak_training_allocated_bytes': max((r['peak_allocated_bytes'] or 0 for r in runtimes), default=None)})
        identities.append({'run': str(path), 'checkpoint_sha256': record['checkpoint_sha256']})
        records[(seed, tag)] = record; del model, state
        result = analyze(path/'checkpoint.pt', DATA)
        write_json(analysis/f'{path.name}.json', result); results.append(result)
        records[(seed, tag)]['_removed'] = matched_beta([h for layer in result['layers'] for h in layer['heads']])
    table, removal, fixed = {}, {}, {}
    for seed in SEEDS:
        base = {t: json.loads((baseline_record_dir(seed, t)/'evaluation.json').read_text())
                for t in ('sa', 'xsa', 'tau050') + fixed_beta_tags(seed)}
        table[seed] = {t: r['cross_entropy'] for t, r in base.items()}
        table[seed].update({t: records[(s, t)]['cross_entropy'] for s, t in RUN_KEYS if s == seed})
        cap = json.loads(cap050_analysis(seed).read_text())
        removal[seed] = {'tau050': matched_beta([h for layer in cap['layers'] for h in layer['heads']])}
        removal[seed].update({t: records[(s, t)]['_removed'] for s, t in RUN_KEYS if s == seed})
        fixed[seed] = [(0., table[seed]['sa']), (1., table[seed]['xsa'])] + \
                      [(base[t]['removal_beta'], base[t]['cross_entropy']) for t in fixed_beta_tags(seed)]
    rows = json.loads((ROOT/'interventions.json').read_text())['rows']
    if not all(r['native_reproduces_record'] for r in rows): raise ValueError('interventions not interpretable')
    summary = summarize(table, removal, fixed, intervention_deltas(rows, 'xsa'), intervention_deltas(rows, 'sa'))
    summary.update(cross_entropy_table={str(s): v for s, v in table.items()},
                   removed_fraction={str(s): v for s, v in removal.items()},
                   fixed_beta_points={str(s): v for s, v in fixed.items()},
                   interventions={t: {str(s): {str(b): d for b, d in v.items()} for s, v in intervention_deltas(rows, t).items()}
                                  for t in INTERVENTION_TAGS},
                   primary_metric='token-weighted held-out CE (nats/token) on the shared 64 windows',
                   uncertainty_note='Seed-level mean, SD and t interval (df = seeds − 1). Validation windows were '
                                    'also used for earlier selection; no untouched test.')
    for seed, tag in RUN_KEYS:
        path = run_dir(seed, tag)
        shutil.copytree(path, out/path.name, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.pt', '*.tmp'))
    for name, value in [('summary', summary), ('identity', identities), ('timing', timing)]:
        write_json(out/f'{name}.json', value)
    for seed in SEEDS:
        tags = [t for s, t in RUN_KEYS if s == seed]
        plot_curves([intervention_checkpoint(seed, 'xsa')] + [run_dir(seed, t) for t in tags],
                    ['XSA'] + [LABELS[t] for t in tags], out/f'curves_zoom-s{seed}.png', 1024, title=f'Seed {seed}')
    plots(summary, table, removal, fixed, rows, out)
    plot(results, analysis/'plots_all')
    for log in Path('logs').glob('grid-*.log'): shutil.copy2(log, ROOT/log.name)
    disk = int(subprocess.check_output(['du', '-sb', '.'], text=True).split()[0])
    if disk > PROJECT_CAP: raise ValueError('project storage exceeded')
    write_json('GRID_MANIFEST.json', {
        'collected': True, 'source_sha256': source_hashes(),
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'summary': summary, 'identities': identities, 'timing': timing, 'project_bytes': disk,
        'jobs': json.loads((ROOT/'job_ledger.json').read_text()), 'next_stage_launched': False})
    print(json.dumps(summary['verdicts']), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['verify', 'gate', 'complete', 'drop-backup', 'interventions', 'collect'])
    p.add_argument('--test-xml'); p.add_argument('--tag', choices=TAGS); p.add_argument('--seed', type=int, choices=SEEDS)
    p.add_argument('--reserved-seconds', type=int)
    a = p.parse_args()
    if a.action in ('complete', 'drop-backup') and (a.seed is None or a.tag is None): p.error('--seed and --tag required')
    if a.tag and (a.seed, a.tag) not in RUN_KEYS: p.error('not a planned run')
    if a.action == 'verify': verify(a.test_xml)
    elif a.action == 'gate': gate(a.seed, a.tag, a.reserved_seconds)
    elif a.action == 'complete': check_complete(a.seed, a.tag)
    elif a.action == 'drop-backup': print(json.dumps(drop_backup(a.seed, a.tag)), flush=True)
    elif a.action == 'interventions': interventions()
    else: collect()


if __name__ == '__main__': main()
