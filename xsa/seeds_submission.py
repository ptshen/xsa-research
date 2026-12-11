"""Seed replication reservations; standard library only, safe on login nodes.

`chain` submits verify -> two parallel per-seed chains of seven training runs ->
collect at once with Slurm dependencies: verify gates all training (afterok);
within a seed, runs are sequential and independent (afterany), except that the
matched-beta run needs its seed's tau=0.5 run (afterok); the two seeds run in
parallel (two GPUs, the QOS limit); collection needs all fourteen (afterok).
Only this stage's ledger (evidence/seeds/job_ledger.json) is reconciled.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from .bc_submission import check_prior_states, check_training_target, save_ledger
from .mechanism_submission import VENV, check_stage_order, dependency_flag
from .removal_submission import counted_jobs
from .seeds import CHECKPOINT_BYTES, PARALLEL, ROOT, RUN_KEYS, SEEDS, TAGS, gate, initial_path, peak_bytes, run_dir
from .stage_submission import check_budget


def train_key(seed, tag, version):
    return f'seeds-{tag}-s{seed}-{version}'


def chain_plan(start, seconds, version='v1'):
    """Ordered jobs [(key, kind, (seed, tag) or None, seconds, dependencies)]."""
    if start not in ('verify', 'train'): raise ValueError('chain starts at verify or train')
    jobs, verify_key = [], None
    if start == 'verify':
        verify_key = f'seeds-verify-{version}'
        jobs.append((verify_key, 'verify', None, seconds['verify'], []))
    for seed in SEEDS:
        previous = None
        for tag in TAGS:
            deps = [('afterok', verify_key)] if verify_key else []
            if tag == 'bmatch': deps.append(('afterok', train_key(seed, 'tau050', version)))
            elif previous: deps.append(('afterany', previous))
            key = train_key(seed, tag, version)
            jobs.append((key, 'train', (seed, tag), seconds['train'][RUN_KEYS.index((seed, tag))], deps))
            previous = key
    jobs.append((f'seeds-collect-{version}', 'collect', None, seconds['collect'],
                 [('afterok', key) for key, kind, *_ in jobs if kind == 'train']))
    return jobs


def sbatch_command(key, kind, run, seconds, dependency=None):
    hours, rest = divmod(seconds, 3600); minutes, secs = divmod(rest, 60)
    name = f'xsa-seed-{kind}' + (f'-{run[1]}-s{run[0]}' if run else '')
    cmd = ['sbatch', '--parsable', '--no-requeue', '--account=edu', '--partition=short', f'--job-name={name}',
           f'--time={hours:02d}:{minutes:02d}:{secs:02d}', f'--output=logs/{key}-%j.log']
    if dependency: cmd += [f'--dependency={dependency}', '--kill-on-invalid-dep=yes']
    cmd += ['--cpus-per-task=4', '--mem=16G'] if kind == 'collect' else \
           ['--gres=gpu:A6000:1', '--cpus-per-task=8', '--mem=32G']
    return cmd + [f'slurm/seeds_{kind}.sbatch']


def submit(path, jobs, key, kind, run, seconds, resume=False, dependency=None):
    cmd = sbatch_command(key, kind, run, seconds, dependency)
    env = dict(os.environ, XSA_SEED_VALUE=str(run[0]) if run else '', XSA_SEED_TAG=run[1] if run else '',
               XSA_RESUME='1' if resume else '0', XSA_VENV=str(VENV), XSA_RESERVED_SECONDS=str(seconds))
    entry = {'key': key, 'kind': kind, 'seconds': seconds, 'seed': run[0] if run else None, 'tag': run[1] if run else None,
             'resume': resume, 'dependency': dependency,
             'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
             'job_id': None, 'submitted_at': time.time(), 'command': cmd, 'state': 'submission_pending'}
    # Ledger first: an uncertain sbatch outcome blocks further submissions until reconciled.
    jobs.append(entry); save_ledger(path, jobs)
    result = subprocess.check_output(cmd, env=env, text=True).strip()
    entry.update(job_id=result.split(';')[0], state='submitted')
    save_ledger(path, jobs); print(json.dumps(entry, indent=2), flush=True)
    return entry['job_id']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('kind', choices=['verify', 'train', 'collect', 'chain']); p.add_argument('--key')
    p.add_argument('--seconds', type=int); p.add_argument('--tag', choices=TAGS); p.add_argument('--seed', type=int, choices=SEEDS)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--start', choices=['verify', 'train'], help='chain: first step')
    p.add_argument('--verify-seconds', type=int, default=1200); p.add_argument('--train-seconds', type=int, default=1200)
    p.add_argument('--collect-seconds', type=int, default=1800); p.add_argument('--version', default='v1')
    a = p.parse_args()
    if a.kind != 'chain':
        if not a.key or a.seconds is None: p.error('--key and --seconds are required')
        if not a.key.replace('-', '').replace('_', '').isalnum(): p.error('simple alphanumeric key required')
    if (a.tag or a.seed) and a.kind != 'train': p.error('--tag/--seed are only valid for training')
    ROOT.mkdir(exist_ok=True); Path('logs').mkdir(exist_ok=True)
    with (ROOT/'submission.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = ROOT/'job_ledger.json'; jobs = json.loads(path.read_text()) if path.exists() else []
        queue = subprocess.check_output(['squeue', '--me', '-h', '-o', '%i|%j|%T'], text=True)
        ids = [str(j['job_id']) for j in jobs if j.get('job_id')]
        accounting = subprocess.check_output(['sacct', '-X', '-P', '-j', ','.join(ids), '-o',
                                              'JobID,State,ElapsedRaw,ExitCode'], text=True) if ids else ''
        (ROOT/f'pre-submit-{a.key or "chain-" + a.version}.txt').write_text(queue + '\n' + accounting)
        check_prior_states(ids, accounting)
        budget = json.loads((ROOT/'budget.json').read_text())
        disk = int(subprocess.check_output(['du', '-sb', '.'], text=True).split()[0])
        if disk >= budget['project_bytes']: raise ValueError('project storage cap reached')
        check_stage_order('train')  # data and the seed-17 initialization must exist
        if not (ROOT/'freed_storage.json').exists(): raise ValueError('free storage first (xsa.seeds free-storage)')
        unfinished = sum(not (run_dir(*k)/'evaluation.json').exists() for k in RUN_KEYS)
        if peak_bytes(disk, unfinished, CHECKPOINT_BYTES, min(PARALLEL, unfinished)) > budget['project_bytes']:
            raise ValueError('remaining runs lack conservative storage headroom')

        if a.kind == 'chain':
            if not a.start: p.error('chain requires --start')
            train_seconds = [a.train_seconds] * len(RUN_KEYS)
            if a.start == 'train':
                proof = gate()
                train_seconds = [max(a.train_seconds, s) for s in proof['plan']['train_seconds']]
                for k in RUN_KEYS: check_training_target(run_dir(*k), False)
            else:
                for seed in SEEDS:
                    if initial_path(seed).exists(): raise ValueError(f'{initial_path(seed)} exists; inspect it')
            seconds = {'verify': a.verify_seconds, 'train': train_seconds, 'collect': a.collect_seconds}
            plan = chain_plan(a.start, seconds, a.version)
            proposed = counted_jobs(jobs, accounting)
            for key, kind, run, secs, _ in plan:
                check_budget(proposed, budget, key, kind, secs, queue.splitlines())
                proposed.append({'key': key, 'kind': kind, 'seconds': secs, 'job_id': 'planned'})
            job_ids = {}
            for key, kind, run, secs, deps in plan:
                job_ids[key] = submit(path, jobs, key, kind, run, secs, dependency=dependency_flag(deps, job_ids) or None)
            return

        check_budget(counted_jobs(jobs, accounting), budget, a.key, a.kind, a.seconds, queue.splitlines())
        run = None
        if a.kind == 'train':
            if not (a.tag and a.seed): p.error('training requires --seed and --tag')
            run = (a.seed, a.tag)
            proof = gate(); i = RUN_KEYS.index(run)
            check_training_target(run_dir(*run), a.resume)
            if not a.resume and a.seconds < proof['plan']['train_seconds'][i]:
                raise ValueError('walltime below frozen conservative run estimate')
        elif a.kind == 'collect':
            gate()
            for k in RUN_KEYS:
                record = json.loads((run_dir(*k)/'evaluation.json').read_text())
                if (record['update'], record['tokens']) != (2048, 67108864): raise ValueError('runs incomplete')
        submit(path, jobs, a.key, a.kind, run, a.seconds, a.resume)


if __name__ == '__main__': main()
