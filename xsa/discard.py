"""Discard-channel stage: does a trained XSA model actively use the self-value direction as a
discard channel?

Phase A (no training): probes on frozen SA / XSA / beta=0.9 / cap tau=0.5 checkpoints of seeds
17, 29, 43 -- graded restoration of the removed component, context-only vs self-only restoration,
removal along the wrong direction, per-head restoration, and value/attention geometry.
Phase B (training): SA and XSA with softmax-off-by-one (a head can attend to nothing), and XSA
projecting off the previous token's value, on seeds 17 and 29.
Module-level imports are standard library only (gates run on login nodes).
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess

from .grid import (baseline_record_dir, intervention_checkpoint, recorded_initial_hashes, seed_stats, sha256,
                   sign_verdict, window_losses, write_json)

ROOT = Path('evidence/discard')
PROBE_SEEDS = (17, 29, 43)
PROBE_TAGS = ('sa', 'xsa', 'beta090', 'tau050')
EPSILONS = (0., .01, .05, .1, .25, .5, 1.)  # kept fraction of the self-component c u
SPLIT_EPSILONS = (.1, 1.)
WRONG = ('shuffle', 'prev', 'random')
TRAIN_TAGS = ('sanull', 'xsanull', 'xsaprev')
TRAIN_SEEDS = (17, 29)
KINDS = {'sanull': 'sa_null', 'xsanull': 'xsa_null', 'xsaprev': 'xsa_prev'}
LABELS = {'sanull': 'SA + off-by-one', 'xsanull': 'XSA + off-by-one', 'xsaprev': 'XSA, previous-token direction'}
RUN_KEYS = [(s, t) for s in TRAIN_SEEDS for t in TRAIN_TAGS]
DATA = Path('data/pilot-v2')
CHECKPOINT_BYTES = 359_483_267
PARALLEL = 1  # one training run in flight; the probe job writes no checkpoints
MIN_TESTS = 223
PROJECT_CAP = 12 * 2**30
SINK_MIN_QUERY = 16


def run_dir(seed, tag):
    return Path(f'runs/discard-{tag}-s{seed}')


def initial_path(seed):
    return Path(f'runs/initial/pilot-s{seed}.pt')


def effective_config(seed, tag):
    cfg = json.loads(Path(f'configs/discard_{tag}.json').read_text())
    cfg['label'] = f'Discard {tag}: {KINDS[tag]}, seed {seed}'
    cfg.update(seed=seed, data_seed=seed + 1000, eval_seed=2017)
    return cfg


def source_hashes():
    paths = list(Path('xsa').glob('*.py')) + list(Path('tests').glob('*.py'))
    paths += [Path(f'configs/discard_{t}.json') for t in TRAIN_TAGS] + [Path('configs/pilot.json')]
    paths += list(Path('slurm').glob('discard_*.sbatch')) + [Path('slurm/train.sbatch')]
    paths += [ROOT/'budget.json', Path('DISCARD_PROTOCOL.md')]
    return {str(p): sha256(p) for p in sorted(paths)}


def peak_bytes(project_bytes, runs, checkpoint_bytes):
    """One kept checkpoint per run; the one in-flight run also holds previous + temporary."""
    return project_bytes + runs * checkpoint_bytes + 2 * checkpoint_bytes + 128 * 2**20


def allocation_plan(compute_seconds, project_bytes, checkpoint_bytes, budget):
    per_tag = [max(1200, math.ceil((t * 1.5 + 120) / 60) * 60) for t in compute_seconds]
    seconds = [per_tag[TRAIN_TAGS.index(tag)] for _, tag in RUN_KEYS] if len(per_tag) == len(TRAIN_TAGS) else []
    peak = peak_bytes(project_bytes, len(RUN_KEYS), checkpoint_bytes)
    gpu = sum(seconds) + budget['verification_gpu_seconds'] + budget['probe_gpu_seconds']
    return {'train_seconds': seconds, 'run_keys': [list(k) for k in RUN_KEYS],
            'compute_only_seconds_per_tag': compute_seconds, 'project_peak_bytes': peak,
            'fits': len(seconds) == len(RUN_KEYS) and gpu <= budget['gpu_seconds'] and peak <= budget['project_bytes'],
            'assumptions': 'A6000, pilot batch/precision; 50% compute margin +120 s per run; one kept checkpoint '
                           'per finished run, one run in flight with previous + temporary, 128 MiB metadata.'}


def gate(seed=None, tag=None, reserved_seconds=None):
    proof = json.loads((ROOT/'verification.json').read_text())
    if not proof['passed'] or proof['source_sha256'] != source_hashes():
        raise ValueError('GPU verification absent/failed or frozen sources changed')
    plan = json.loads(Path('DISCARD_PLAN.json').read_text())
    if not plan['fits'] or plan != proof['plan']:
        raise ValueError('resource plan changed or does not fit')
    if tag is not None:
        need = plan['train_seconds'][RUN_KEYS.index((seed, tag))]
        if reserved_seconds is None or reserved_seconds < need:
            raise ValueError(f'walltime {reserved_seconds}s below the verified plan for {tag} seed {seed}')
    return proof


def check_complete(seed, tag):
    path = run_dir(seed, tag)/'evaluation.json'
    record = json.loads(path.read_text()) if path.exists() else {}
    if (record.get('update'), record.get('tokens'), record.get('attention'), record.get('seed')) != \
            (2048, 67108864, KINDS[tag], seed):
        raise ValueError(f'{tag} seed {seed} incomplete: update={record.get("update")}; resume from its checkpoint')
    return record


def drop_backup(seed, tag):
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


# ---------- phase A: probe operators (torch imported lazily) ----------

def derangement(t, seed=2026):
    """Fixed permutation of positions with no fixed points (resampled deterministically)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    while True:
        perm = torch.randperm(t, generator=g)
        if not (perm == torch.arange(t)).any(): return perm


def wrong_directions(u, how, layer, seed=2026):
    """Unit directions other than the token's own: another position's value (shuffle), the
    previous token's value (prev; position 0 keeps its own), or fixed random unit vectors."""
    import torch
    t = u.size(-2)
    if how == 'shuffle':
        return u[..., derangement(t, seed).to(u.device), :]
    if how == 'prev':
        return torch.cat((u[..., :1, :], u[..., :-1, :]), dim=-2)
    if how == 'random':
        g = torch.Generator().manual_seed(seed + 1000 * (layer + 1))
        w = torch.randn(u.size(1), t, u.size(-1), generator=g, dtype=torch.float64)
        w = (w / w.norm(dim=-1, keepdim=True)).to(u.dtype).to(u.device)
        return w.expand_as(u)
    raise ValueError(how)


def self_weight(q, k):
    """Diagonal attention weight a_ii of the causal softmax (fp32)."""
    import torch
    t, d = q.size(-2), q.size(-1)
    mask = torch.ones(t, t, dtype=torch.bool, device=q.device).tril()
    scores = ((q @ k.transpose(-1, -2)) / math.sqrt(d)).masked_fill(~mask, -float('inf'))
    return (scores.diagonal(dim1=-2, dim2=-1) - scores.logsumexp(-1)).exp()


def probe_operator(q, k, v, y, z_native, layer, spec, eps=1e-12):
    """Head outputs under a probe spec (computed in fp32, cast to y's dtype).

    restore: z = r + eps_keep * c_part * u on the selected heads (all heads if 'heads' is None),
             native output elsewhere; part = all | context | self, with c = c_self + c_context.
    wrong:   z = y - (y.w) w along a direction w other than the token's own (all heads).
    """
    import torch
    from torch.nn import functional as F
    dtype = y.dtype
    qf, kf, vf, yf = (a.float() for a in (q, k, v, y))
    u = F.normalize(vf, dim=-1, eps=eps)
    if spec['kind'] == 'wrong':
        w = wrong_directions(u, spec['direction'], layer)
        return (yf - (yf * w).sum(-1, keepdim=True) * w).to(dtype)
    c = (yf * u).sum(-1, keepdim=True)
    r = yf - c * u
    part = spec.get('part', 'all')
    if part == 'all':
        kept = c
    else:
        c_self = self_weight(qf, kf).unsqueeze(-1) * (vf * u).sum(-1, keepdim=True)
        kept = c_self if part == 'self' else c - c_self
    z = (r + spec['keep'] * kept * u).to(dtype)
    heads = spec.get('heads')
    if heads is None: return z
    selected = torch.zeros(1, y.size(1), 1, 1, dtype=torch.bool, device=y.device)
    for l, h in heads:
        if l == layer: selected[0, h] = True
    return torch.where(selected, z, z_native)


def install_probe(model, spec):
    """Replace every attention forward with the probe operator (parameters unchanged).
    Only for checkpoints with ordinary causal softmax (SA/XSA/partial/cap)."""
    import types
    from torch.nn import functional as F
    from .model import correct_aggregate, rope

    def make(layer):
        def forward(self, x):
            b, t, _ = x.shape
            q, k, v = [a.view(b, t, self.cfg.n_heads, self.cfg.head_dim).transpose(1, 2)
                       for a in self.c_attn(x).split(self.width, dim=-1)]
            q, k = rope(q, base=self.cfg.rope_base), rope(k, base=self.cfg.rope_base)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            z_native = correct_aggregate(y, v, self.cfg.attention_type, self.cfg.projection_eps,
                                         self.cfg.projection_precision, self.cfg.alignment_tau, self.cfg.removal_beta,
                                         self.cfg.gate_gamma)
            z = z_native if spec['kind'] == 'native' else probe_operator(q, k, v, y, z_native, layer, spec,
                                                                          self.cfg.projection_eps)
            return self.resid_dropout(self.c_proj(z.transpose(1, 2).contiguous().view(b, t, self.width)))
        return forward
    for i, block in enumerate(model.blocks):
        block.attn.forward = types.MethodType(make(i), block.attn)


def geometry(model, tokens, locations, device):
    """Per layer/head fp32 statistics on the evaluation windows (no autocast)."""
    import torch
    from torch.nn import functional as F
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    keys = ('raw_cos', 'c_self_over_y', 'c_context_over_y', 'value_pair_cos', 'common_direction_share',
            'attention_value_similarity_corr', 'sink_mass')
    sums = {k: torch.zeros(n_layers, n_heads, dtype=torch.float64) for k in keys}
    outlier = torch.zeros(n_layers, dtype=torch.float64)
    captured = {}
    handles = []
    for i, block in enumerate(model.blocks):
        handles.append(block.register_forward_pre_hook(lambda m, a, i=i: captured.__setitem__(('x', i), a[0].detach())))
        block.attn.diagnostic_sink = lambda q, k, v, y, z, i=i: captured.__setitem__(i, (q, k, v, y))
    with torch.no_grad():
        for loc in locations:
            x, _ = tokens.batch([loc]); captured.clear(); model(x.to(device))
            for i in range(n_layers):
                q, k, v, y = (a.double()[0] for a in captured[i])  # [heads, t, d]
                t, d = v.shape[-2:]
                mask = torch.ones(t, t, dtype=torch.bool, device=v.device).tril()
                a = ((q @ k.transpose(-1, -2)) / math.sqrt(d)).masked_fill(~mask, -float('inf')).softmax(-1)
                u = F.normalize(v, dim=-1, eps=1e-12)
                c = (y * u).sum(-1); yn = y.norm(dim=-1).clamp_min(1e-12)
                c_self = a.diagonal(dim1=-2, dim2=-1) * v.norm(dim=-1)
                cos = u @ u.transpose(-1, -2)
                pairs = mask & ~torch.eye(t, dtype=torch.bool, device=v.device)
                av, cv = a[:, pairs], cos[:, pairs]
                av, cv = av - av.mean(-1, keepdim=True), cv - cv.mean(-1, keepdim=True)
                corr = (av * cv).sum(-1) / (av.norm(dim=-1) * cv.norm(dim=-1)).clamp_min(1e-12)
                stats = {'raw_cos': (c / yn).mean(-1), 'c_self_over_y': (c_self / yn).mean(-1),
                         'c_context_over_y': ((c - c_self) / yn).mean(-1), 'value_pair_cos': cos[:, pairs].mean(-1),
                         'common_direction_share': v.mean(-2).square().sum(-1) / v.square().sum(-1).mean(-1),
                         'attention_value_similarity_corr': corr, 'sink_mass': a[:, min(SINK_MIN_QUERY, t - 1):, 0].mean(-1)}
                for key, value in stats.items(): sums[key][i] += value.cpu()
                xa = captured[('x', i)].double().abs()
                outlier[i] += float(xa.max() / xa.median().clamp_min(1e-12))
    n = len(locations)
    for block in model.blocks: block.attn.diagnostic_sink = None
    for h in handles: h.remove()
    return {**{k: (v / n).tolist() for k, v in sums.items()}, 'residual_max_over_median': (outlier / n).tolist(),
            'conventions': f'fp64 from fp32 forward; per head, averaged over {n} windows; pairs are causal j<i; '
                           f'sink_mass = attention on window position 0 for queries >= {SINK_MIN_QUERY}; '
                           'common_direction_share = ||mean_t v||^2 / mean_t ||v||^2.'}


def probe_specs(tag):
    """The probe list for one checkpoint (all-layer restoration sweep on every checkpoint;
    split, wrong-direction and per-head probes on SA and XSA checkpoints)."""
    specs = [{'name': 'native', 'kind': 'native'}]
    specs += [{'name': f'restore_all_eps{e}', 'kind': 'restore', 'keep': e} for e in EPSILONS]
    if tag in ('sa', 'xsa'):
        specs += [{'name': f'restore_{p}_eps{e}', 'kind': 'restore', 'keep': e, 'part': p}
                  for p in ('context', 'self') for e in SPLIT_EPSILONS]
        specs += [{'name': f'wrong_{w}', 'kind': 'wrong', 'direction': w} for w in WRONG]
    if tag == 'xsa':
        specs += [{'name': f'restore_head_L{l + 1}H{h + 1}', 'kind': 'restore', 'keep': 1., 'heads': [(l, h)]}
                  for l in range(6) for h in range(6)]
    return specs


def probe(device='cuda'):
    import torch
    from .data import TokenData, checksum
    from .evaluate import load_model
    gate()
    out = {}
    for seed in PROBE_SEEDS:
        for tag in PROBE_TAGS:
            path = intervention_checkpoint(seed, tag)
            record = json.loads((path/'evaluation.json').read_text())
            if checksum(path/'checkpoint.pt') != record['checkpoint_sha256']: raise ValueError(f'{path} changed')
            model, state = load_model(path/'checkpoint.pt', device)
            cfg = state['config']
            tokens = TokenData(DATA, 'val', cfg['model']['seq_len'])
            locations = tokens.fixed_windows(cfg['train']['eval_windows'], cfg['eval_seed'])
            native = window_losses(model, tokens, locations, device, cfg['train']['precision'])
            entry = {'checkpoint_sha256': record['checkpoint_sha256'], 'recorded_cross_entropy': record['cross_entropy'],
                     'model_cross_entropy': sum(native) / len(native), 'probes': {}}
            entry['reproduces_record'] = abs(entry['model_cross_entropy'] - record['cross_entropy']) <= 1e-4
            entry['geometry'] = geometry(model.float(), tokens, locations, device)
            for spec in probe_specs(tag):
                install_probe(model, spec)
                losses = window_losses(model, tokens, locations, device, cfg['train']['precision'])
                entry['probes'][spec['name']] = {'cross_entropy': sum(losses) / len(losses), 'window_losses': losses}
            # Harness checks: the probe path reproduces the native operator where they coincide.
            ce = lambda name: entry['probes'][name]['cross_entropy']
            same = {'native': 'native', 'xsa': 'restore_all_eps0.0', 'sa': 'restore_all_eps1.0'}
            checks = [abs(ce('native') - entry['model_cross_entropy'])]
            if tag in same: checks.append(abs(ce(same[tag]) - entry['model_cross_entropy']))
            if tag == 'beta090': checks.append(abs(ce('restore_all_eps0.1') - entry['model_cross_entropy']))
            entry['harness_max_difference'] = max(checks)
            entry['harness_ok'] = entry['harness_max_difference'] <= 1e-3
            out[f'{tag}-s{seed}'] = entry
            del model, state
            if device == 'cuda': torch.cuda.empty_cache()
            write_json(ROOT/'probes.json', out)  # incremental: a timeout keeps finished checkpoints
    if not all(e['reproduces_record'] and e['harness_ok'] for e in out.values()):
        raise ValueError('probe harness or native re-evaluation failed; probes not interpretable')
    print(json.dumps({k: e['harness_max_difference'] for k, e in out.items()}), flush=True)


# ---------- verification ----------

def verify(test_xml):
    import os
    import xml.etree.ElementTree as ET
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
    for seed in TRAIN_SEEDS:
        initial = load_checkpoint(initial_path(seed))
        model = GPT(ModelConfig(**pilot['model'])); model.load_state_dict(initial['model'])
        initial_hashes[seed] = state_hash(model)
        if initial['seed'] != seed or initial_hashes[seed] != expected[seed]:
            raise ValueError(f'seed {seed} initial state differs from record')
        for tag in TRAIN_TAGS:
            cfg = effective_config(seed, tag); ModelConfig(**cfg['model'])
            if architecture(cfg) != initial['architecture']: raise ValueError('initialization architecture mismatch')
            cfg['initial_state_path'] = str(initial_path(seed))
            if comparison_hash(cfg, across_seeds=True) != study: raise ValueError('pilot recipe changed')
            configs.append(cfg)
        for tag in ('sa', 'xsa'):
            r = json.loads((baseline_record_dir(seed, tag)/'evaluation.json').read_text())
            if (r['seed'], r['update'], r['initial_state_sha256'], r['study_config_sha256']) != (seed, 2048, expected[seed], study):
                raise ValueError(f'baseline {tag} seed {seed} is not a matched complete record')
    for seed in PROBE_SEEDS:
        for tag in PROBE_TAGS:
            path = intervention_checkpoint(seed, tag)
            r = json.loads((path/'evaluation.json').read_text())
            committed = json.loads((baseline_record_dir(seed, tag)/'evaluation.json').read_text())
            if checksum(path/'checkpoint.pt') != r['checkpoint_sha256'] or committed['checkpoint_sha256'] != r['checkpoint_sha256']:
                raise ValueError(f'{path} differs from its committed record')
    profile = benchmark(pilot, 8, 3, 12, variants=[{'attention_type': KINDS[t]} for t in TRAIN_TAGS])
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
    write_json('DISCARD_PLAN.json', plan)
    proof = {'passed': True, 'tests': counts, 'recorded_identity': recorded, 'study_config_sha256': study,
             'initial_state_sha256': {str(s): h for s, h in initial_hashes.items()},
             'source_sha256': source_hashes(), 'plan': plan, 'project_bytes': disk,
             'job_id': os.environ.get('SLURM_JOB_ID')}
    write_json(ROOT/'verification.json', proof)
    if not plan['fits']: raise ValueError('discard stage exceeds time/storage/quota')
    print(json.dumps(proof), flush=True)


# ---------- predeclared readings (pure; unit-tested) ----------

def spearman(a, b):
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i]); r = [0.] * len(x)
        for rank, i in enumerate(order): r[i] = float(rank)
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else 0.


def all_or(flags_hi, flags_lo, hi, lo, other):
    return hi if all(flags_hi) else lo if all(flags_lo) else other


def readings(probes):
    """probes: {'<tag>-s<seed>': entry}. Returns per-seed numbers and the predeclared verdicts."""
    def d(tag, seed, name):
        e = probes[f'{tag}-s{seed}']
        return e['probes'][name]['cross_entropy'] - e['probes']['native']['cross_entropy']
    def geo(tag, seed, key):
        g = probes[f'{tag}-s{seed}']['geometry'][key]
        flat = [x for row in g for x in row]
        return sum(flat) / len(flat)
    seeds = PROBE_SEEDS
    leak = {s: {e: d('xsa', s, f'restore_all_eps{e}') for e in EPSILONS} for s in seeds}
    removal_sa = {s: {e: d('sa', s, f'restore_all_eps{e}') for e in EPSILONS} for s in seeds}
    full_x, full_s = [leak[s][1.] for s in seeds], [removal_sa[s][0.] for s in seeds]
    ctx = [d('xsa', s, 'restore_context_eps1.0') for s in seeds]
    slf = [d('xsa', s, 'restore_self_eps1.0') for s in seeds]
    wrong = {w: [d('xsa', s, f'wrong_{w}') for s in seeds] for w in WRONG}
    rho = []
    for s in seeds:
        harm = [d('xsa', s, f'restore_head_L{l + 1}H{h + 1}') for l in range(6) for h in range(6)]
        dump = [x for row in probes[f'xsa-s{s}']['geometry']['c_context_over_y'] for x in row]
        rho.append(spearman(harm, dump))
    diff = lambda key: [geo('xsa', s, key) - geo('sa', s, key) for s in seeds]
    target, share, sink = diff('attention_value_similarity_corr'), diff('common_direction_share'), diff('sink_mass')
    verdicts = {
        'leakage_shape': all_or([leak[s][.1] >= .25 * leak[s][1.] for s in seeds],
                                [leak[s][.1] <= .1 * leak[s][1.] for s in seeds],
                                'sharp (cancellation-sensitive)', 'smooth', 'intermediate'),
        'xsa_relies_more_than_sa': all_or([x > s_ for x, s_ in zip(full_x, full_s)], [x < s_ for x, s_ in zip(full_x, full_s)],
                                          'XSA hurt more by restoring than SA by removing',
                                          'SA hurt more by removing than XSA by restoring', 'mixed'),
        'context_vs_self': all_or([c > 2 * s_ for c, s_ in zip(ctx, slf)], [s_ > 2 * c for c, s_ in zip(ctx, slf)],
                                  'restoring the context part dominates', 'restoring the self part dominates', 'mixed'),
        'wrong_direction': all_or([all(wrong[w][i] >= .5 * full_x[i] for w in WRONG) for i in range(len(seeds))],
                                  [all(wrong[w][i] <= .1 * full_x[i] for w in WRONG) for i in range(len(seeds))],
                                  'token-specific self removal required', 'any direction works', 'mixed'),
        'per_head_harm_vs_dump': 'consistent with exploitation' if all(r >= .5 for r in rho) else
                                 'against' if sum(r < .2 for r in rho) >= 2 else 'mixed',
        'attention_targets_aligned_values': all_or([x > .05 for x in target], [abs(x) <= .02 for x in target],
                                                   'XSA targets aligned values more than SA', 'no targeting difference', 'mixed'),
        'shared_value_confound': all_or([x > .1 for x in share], [x < .05 for x in share],
                                        'confound present', 'no confound', 'mixed'),
        'attention_sinks': all_or([x < -.02 for x in sink], [x > .02 for x in sink],
                                  'XSA has weaker sinks', 'XSA has stronger sinks', 'no consistent difference')}
    numbers = {'leak_xsa': leak, 'removal_sa': removal_sa, 'restore_context': ctx, 'restore_self': slf,
               'wrong_direction': wrong, 'per_head_spearman': rho, 'xsa_minus_sa_attention_value_corr': target,
               'xsa_minus_sa_common_direction_share': share, 'xsa_minus_sa_sink_mass': sink,
               'restore_beta090': {s: {e: d('beta090', s, f'restore_all_eps{e}') for e in EPSILONS} for s in seeds},
               'restore_tau050': {s: {e: d('tau050', s, f'restore_all_eps{e}') for e in EPSILONS} for s in seeds}}
    return numbers, verdicts


def training_readings(ce):
    """ce: {seed: {'sa', 'xsa', 'sanull', 'xsanull', 'xsaprev'}}."""
    seeds = sorted(ce)
    gap = [ce[s]['sa'] - ce[s]['xsa'] for s in seeds]
    gap_null = [ce[s]['sanull'] - ce[s]['xsanull'] for s in seeds]
    prev = [(ce[s]['sa'] - ce[s]['xsaprev']) / g for s, g in zip(seeds, gap)]
    if all(n < .5 * g for n, g in zip(gap_null, gap)): noop = 'no-op explains much of the XSA gain (candidate)'
    elif all(abs(n - g) <= .02 for n, g in zip(gap_null, gap)): noop = 'no-op does not explain the XSA gain'
    else: noop = 'mixed'
    numbers = {'sa_xsa_gap': gap, 'sanull_xsanull_gap': gap_null, 'xsaprev_gap_recovered': prev,
               'sanull_minus_sa': [ce[s]['sanull'] - ce[s]['sa'] for s in seeds],
               'xsanull_minus_xsa': [ce[s]['xsanull'] - ce[s]['xsa'] for s in seeds]}
    verdicts = {'noop': noop,
                'sa_null_vs_sa': sign_verdict(numbers['sanull_minus_sa'], 'SA better', 'off-by-one helps SA'),
                'self_specificity': all_or([p < .5 for p in prev], [p > .8 for p in prev],
                                           'self direction specific', 'any token direction works', 'mixed')}
    return numbers, verdicts


# ---------- collection ----------

def plots(numbers, probes, train_numbers, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    outdir.mkdir(parents=True, exist_ok=True)
    markers = dict(zip(PROBE_SEEDS, 'os^'))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
    for s in PROBE_SEEDS:
        for j, (key, label) in enumerate([('leak_xsa', 'XSA: restore ε of c·u'), ('removal_sa', 'SA: keep ε of c·u'),
                                          ('restore_beta090', 'β=0.9 model: keep ε'), ('restore_tau050', 'cap τ=0.5 model: keep ε')]):
            axes[0].plot(EPSILONS, [numbers[key][s][e] for e in EPSILONS], color=f'C{j}', marker=markers[s], alpha=.7,
                         label=label if s == 17 else None)
    axes[0].set(xscale='symlog', xlabel='kept fraction ε of the self-component (all layers/heads; symlog)',
                ylabel='CE − native CE', title='Graded restoration / removal'); axes[0].legend(fontsize=7)
    x = range(len(PROBE_SEEDS))
    w = .15
    bars = [('context only', numbers['restore_context']), ('self only', numbers['restore_self']),
            ('all (ε=1)', [numbers['leak_xsa'][s][1.] for s in PROBE_SEEDS])] + \
           [(f'wrong: {k}', numbers['wrong_direction'][k]) for k in WRONG]
    for j, (label, vals) in enumerate(bars):
        axes[1].bar([i + (j - 2.5) * w for i in x], vals, w, label=label)
    axes[1].set(xticks=list(x), xticklabels=[f'seed {s}' for s in PROBE_SEEDS], ylabel='CE − native CE',
                title='XSA checkpoints: what is restored / which direction is removed'); axes[1].legend(fontsize=7)
    for s in PROBE_SEEDS:
        e = probes[f'xsa-s{s}']
        harm = [e['probes'][f'restore_head_L{l + 1}H{h + 1}']['cross_entropy'] - e['probes']['native']['cross_entropy']
                for l in range(6) for h in range(6)]
        dump = [v for row in e['geometry']['c_context_over_y'] for v in row]
        axes[2].scatter(dump, harm, marker=markers[s], alpha=.7, label=f'seed {s}')
    axes[2].set(xlabel='head dump size: mean c_context/‖y‖', ylabel='CE increase when this head alone is restored',
                title='Per-head restoration (XSA)'); axes[2].legend(fontsize=7)
    fig.savefig(outdir/'probes.png', dpi=160); plt.close(fig)
    if train_numbers:
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        ax.bar([0, 1], [sum(train_numbers['sa_xsa_gap']) / 2, sum(train_numbers['sanull_xsanull_gap']) / 2], color=['C0', 'C1'])
        for i, s in enumerate(TRAIN_SEEDS):
            ax.scatter([0, 1], [train_numbers['sa_xsa_gap'][i], train_numbers['sanull_xsanull_gap'][i]], color='k',
                       marker=markers[s], zorder=3, label=f'seed {s}')
        ax.set(xticks=[0, 1], xticklabels=['SA − XSA', 'SA+null − XSA+null'], ylabel='CE gap (nats/token)',
               title='Does a no-op option shrink XSA’s advantage?'); ax.legend(fontsize=8)
        fig.savefig(outdir/'noop_gap.png', dpi=160); plt.close(fig)


def collect():
    import torch
    from .config import tokens_per_update
    from .data import checksum, validate_manifest
    from .direction_a import committed_training
    from .evaluate import comparison_hash, load_model
    from .mechanism import plot_curves
    proof = gate(); validate_manifest(DATA)
    out = ROOT/'results'; out.mkdir(exist_ok=True)
    probes = json.loads((ROOT/'probes.json').read_text())
    if len(probes) != len(PROBE_SEEDS) * len(PROBE_TAGS) or not all(e['reproduces_record'] and e['harness_ok'] for e in probes.values()):
        raise ValueError('probes incomplete or not interpretable')
    numbers, verdicts = readings(probes)
    identities, timing, ce = [], [], {}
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
        _, ref = load_model(intervention_checkpoint(seed, 'sa')/'checkpoint.pt', 'cpu')
        if (state['batch_hashes'], state['data_state'], state['evaluation_windows_sha256']) != \
                (ref['batch_hashes'], ref['data_state'], ref['evaluation_windows_sha256']):
            raise ValueError(f'batch order/windows differ from seed {seed} SA: {path}')
        history = committed_training([json.loads(s) for s in (path/'metrics.jsonl').read_text().splitlines()])
        if [r['update'] for r in history] != list(range(1, 2049)): raise ValueError('incomplete committed history')
        if not all(math.isfinite(r['loss']) and math.isfinite(r['grad_norm']) for r in history):
            raise ValueError('invalid training metrics')
        runtimes = [json.loads(p.read_text()) for p in path.glob('runtime-*.json')]
        timing.append({'run': str(path), 'training_loop_seconds': state['elapsed_seconds'],
                       'peak_training_allocated_bytes': max((r['peak_allocated_bytes'] or 0 for r in runtimes), default=None)})
        identities.append({'run': str(path), 'checkpoint_sha256': record['checkpoint_sha256']})
        ce.setdefault(seed, {})[tag] = record['cross_entropy']; del model, state, ref
    for seed in TRAIN_SEEDS:
        for tag in ('sa', 'xsa'):
            ce[seed][tag] = json.loads((baseline_record_dir(seed, tag)/'evaluation.json').read_text())['cross_entropy']
    train_numbers, train_verdicts = training_readings(ce)
    summary = {'probe_numbers': numbers, 'probe_verdicts': verdicts, 'training_cross_entropy': {str(s): v for s, v in ce.items()},
               'training_numbers': train_numbers, 'training_verdicts': train_verdicts,
               'harness_max_difference': {k: e['harness_max_difference'] for k, e in probes.items()},
               'geometry_means': {k: {g: sum(x for row in e['geometry'][g] for x in row) / 36
                                      for g in e['geometry'] if g not in ('conventions', 'residual_max_over_median')}
                                  | {'residual_max_over_median': e['geometry']['residual_max_over_median']}
                                  for k, e in probes.items()},
               'uncertainty_note': 'Probe numbers are per seed (three seeds); training numbers per seed (two seeds). '
                                   'Operator swaps are distribution shifts; all phase A readings are correlational.'}
    summary = json.loads(json.dumps(summary, default=str))
    for seed, tag in RUN_KEYS:
        path = run_dir(seed, tag)
        shutil.copytree(path, out/path.name, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.pt', '*.tmp'))
    for name, value in [('summary', summary), ('identity', identities), ('timing', timing)]:
        write_json(out/f'{name}.json', value)
    for seed in TRAIN_SEEDS:
        plot_curves([intervention_checkpoint(seed, 'sa'), intervention_checkpoint(seed, 'xsa')] + [run_dir(seed, t) for t in TRAIN_TAGS],
                    ['SA', 'XSA'] + [LABELS[t] for t in TRAIN_TAGS], out/f'curves_zoom-s{seed}.png', 1024, title=f'Seed {seed}')
    plots(numbers, probes, train_numbers, out)
    for log in Path('logs').glob('discard-*.log'): shutil.copy2(log, ROOT/log.name)
    disk = int(subprocess.check_output(['du', '-sb', '.'], text=True).split()[0])
    if disk > PROJECT_CAP: raise ValueError('project storage exceeded')
    write_json('DISCARD_MANIFEST.json', {
        'collected': True, 'source_sha256': source_hashes(),
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'summary': summary, 'identities': identities, 'timing': timing, 'project_bytes': disk,
        'jobs': json.loads((ROOT/'job_ledger.json').read_text()), 'next_stage_launched': False})
    print(json.dumps({'probe': verdicts, 'training': train_verdicts}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['verify', 'gate', 'complete', 'drop-backup', 'probe', 'collect'])
    p.add_argument('--test-xml'); p.add_argument('--tag', choices=TRAIN_TAGS); p.add_argument('--seed', type=int, choices=TRAIN_SEEDS)
    p.add_argument('--reserved-seconds', type=int)
    a = p.parse_args()
    if a.action in ('complete', 'drop-backup') and (a.seed is None or a.tag is None): p.error('--seed and --tag required')
    if a.action == 'verify': verify(a.test_xml)
    elif a.action == 'gate': gate(a.seed, a.tag, a.reserved_seconds)
    elif a.action == 'complete': check_complete(a.seed, a.tag)
    elif a.action == 'drop-backup': print(json.dumps(drop_backup(a.seed, a.tag)), flush=True)
    elif a.action == 'probe': probe()
    else: collect()


if __name__ == '__main__': main()
