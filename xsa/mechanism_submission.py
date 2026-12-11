"""Mechanism-stage reservations; standard library only, safe on login nodes.

Runs in a fresh account, so only this stage's own ledger is reconciled with
sacct (earlier stages' jobs belong to another user). Order: setup (CPU) ->
prepare (CPU) -> verify (GPU gate) -> train x4 (GPU, sequential) -> collect (CPU).

`chain` submits the remaining steps at once with Slurm dependencies so they run
unattended: verify must succeed (afterok) before any training starts; each
training run waits for the previous one to finish either way (afterany), so one
failed run does not cancel the others; collection needs all four (afterok).
Dependents of a failed afterok are cancelled (--kill-on-invalid-dep=yes).
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from .bc_submission import check_prior_states, check_training_target, save_ledger
from .mechanism import CHECKPOINT_BYTES, DATA, INITIAL, ROOT, RUNS, TAGS, gate
from .stage_submission import check_budget

# Budget accounting kind for each submission kind (setup/prepare are CPU, like collection).
ACCOUNTING = {'setup': 'collect', 'prepare': 'collect', 'verify': 'verify', 'train': 'train', 'collect': 'collect'}
VENV = Path.home() / 'algollms/venvs/xsa-mechanism'


def storage_headroom(disk, checkpoint, unfinished, cap):
    """Retained pairs for unfinished runs, one atomic temporary and 128MiB metadata."""
    return disk + (2 * unfinished + 1) * checkpoint + 128 * 2**20 <= cap


def check_stage_order(kind, root=Path('.'), venv=VENV):
    """Refuse to repeat completed setup/preparation or to skip a prerequisite."""
    # .venv is linked only after a successful install; a venv directory without it is
    # an interrupted setup, which a retry reuses (pip install is idempotent).
    has_venv = (root/'.venv').exists()
    has_inputs = (root/DATA).exists() or (root/INITIAL).exists()
    if kind == 'setup' and has_venv:
        raise ValueError('environment exists; inspect it instead of rebuilding')
    if kind == 'prepare':
        if not has_venv: raise ValueError('run setup first')
        if has_inputs: raise ValueError('data/initialization exist; the writer refuses to overwrite')
    if kind in ('verify', 'train', 'collect') and not ((root/DATA/'manifest.json').exists() and (root/INITIAL).exists()):
        raise ValueError('prepare data and initialization first')


def chain_plan(start, seconds, version='v1'):
    """Ordered jobs [(key, kind, tag, seconds, dependency)] from `start` to collection.

    Dependencies refer to earlier keys; afterok on verify gates all training, and
    afterany between training runs keeps one GPU at a time without cascading failures.
    """
    if start not in ('prepare', 'verify', 'train'):
        raise ValueError('chain starts at prepare, verify or train')
    steps = ['prepare', 'verify', 'train'][['prepare', 'verify', 'train'].index(start):]
    jobs, previous_train = [], None
    verify_key = None
    for step in steps:
        if step == 'prepare':
            jobs.append((f'mech-prepare-{version}', 'prepare', None, seconds['prepare'], []))
        elif step == 'verify':
            verify_key = f'mech-verify-{version}'
            deps = [('afterok', f'mech-prepare-{version}')] if 'prepare' in steps else []
            jobs.append((verify_key, 'verify', None, seconds['verify'], deps))
        else:
            for tag, train_seconds in zip(TAGS, seconds['train']):
                deps = [('afterok', verify_key)] if verify_key else []
                if previous_train: deps.append(('afterany', previous_train))
                key = f'mech-{tag}-{version}'
                jobs.append((key, 'train', tag, train_seconds, deps))
                previous_train = key
    jobs.append((f'mech-collect-{version}', 'collect', None, seconds['collect'],
                 [('afterok', key) for key, kind, *_ in jobs if kind == 'train']))
    return jobs


def dependency_flag(deps, job_ids):
    """Slurm syntax: types joined by ',' (all must hold); ids of one type joined by ':'."""
    by_type = {}
    for kind, key in deps:
        by_type.setdefault(kind, []).append(job_ids[key])
    return ','.join(f'{kind}:' + ':'.join(ids) for kind, ids in by_type.items())


def sbatch_command(key, kind, tag, seconds, dependency=None):
    hours, rest = divmod(seconds, 3600); minutes, secs = divmod(rest, 60)
    cmd = ['sbatch', '--parsable', '--no-requeue', '--account=edu', '--partition=short',
           f'--job-name=xsa-mech-{kind}' + (f'-{tag}' if tag else ''), f'--time={hours:02d}:{minutes:02d}:{secs:02d}',
           f'--output=logs/{key}-%j.log']
    if dependency: cmd += [f'--dependency={dependency}', '--kill-on-invalid-dep=yes']
    cmd += ['--cpus-per-task=4', '--mem=16G'] if ACCOUNTING[kind] == 'collect' else \
           ['--gres=gpu:A6000:1', '--cpus-per-task=8', '--mem=32G']
    return cmd + [f'slurm/mechanism_{kind}.sbatch']


def submit(path, jobs, key, kind, tag, seconds, resume=False, dependency=None):
    cmd = sbatch_command(key, kind, tag, seconds, dependency)
    env = dict(os.environ, XSA_MECH_TAG=tag or '', XSA_RESUME='1' if resume else '0', XSA_VENV=str(VENV),
               XSA_RESERVED_SECONDS=str(seconds))
    entry = {'key': key, 'kind': kind, 'seconds': seconds, 'tag': tag, 'resume': resume, 'dependency': dependency,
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
    p.add_argument('kind', choices=list(ACCOUNTING) + ['chain']); p.add_argument('--key')
    p.add_argument('--seconds', type=int); p.add_argument('--tag', choices=TAGS)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--start', choices=['prepare', 'verify', 'train'], help='chain: first step')
    p.add_argument('--prepare-seconds', type=int, default=1200); p.add_argument('--verify-seconds', type=int, default=600)
    p.add_argument('--train-seconds', type=int, default=1200); p.add_argument('--collect-seconds', type=int, default=1200)
    p.add_argument('--version', default='v1')
    a = p.parse_args()
    if a.kind != 'chain':
        if not a.key or a.seconds is None: p.error('--key and --seconds are required')
        if not a.key.replace('-', '').replace('_', '').isalnum(): p.error('simple alphanumeric key required')
    if a.tag and a.kind != 'train': p.error('--tag is only valid for training')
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
        accounted = [dict(j, kind=ACCOUNTING[j['kind']]) for j in jobs]
        disk = int(subprocess.check_output(['du', '-sb', '.'], text=True).split()[0])
        if disk >= budget['project_bytes']: raise ValueError('project storage cap reached')

        if a.kind == 'chain':
            if not a.start: p.error('chain requires --start')
            train_seconds = [a.train_seconds] * len(TAGS)
            if a.start == 'train':
                check_stage_order('train')
                proof = gate()  # Verified plan exists: use its measured walltimes.
                train_seconds = [max(a.train_seconds, s) for s in proof['plan']['train_seconds']]
                for run in RUNS: check_training_target(run, False)
                if not storage_headroom(disk, CHECKPOINT_BYTES, len(RUNS), budget['project_bytes']):
                    raise ValueError('runs lack conservative storage headroom')
            else:
                check_stage_order(a.start)
            seconds = {'prepare': a.prepare_seconds, 'verify': a.verify_seconds, 'train': train_seconds,
                       'collect': a.collect_seconds}
            plan = chain_plan(a.start, seconds, a.version)
            # Whole chain must fit the budget and be free of duplicates, checked before any sbatch.
            proposed = list(accounted)
            for key, kind, tag, secs, _ in plan:
                check_budget(proposed, budget, key, ACCOUNTING[kind], secs, queue.splitlines())
                proposed.append({'key': key, 'kind': ACCOUNTING[kind], 'seconds': secs, 'job_id': 'planned'})
            job_ids = {}
            for key, kind, tag, secs, deps in plan:
                job_ids[key] = submit(path, jobs, key, kind, tag, secs, dependency=dependency_flag(deps, job_ids) or None)
            return

        check_budget(accounted, budget, a.key, ACCOUNTING[a.kind], a.seconds, queue.splitlines())
        check_stage_order(a.kind)
        if a.kind == 'train':
            if not a.tag: p.error('training requires --tag')
            proof = gate(); i = TAGS.index(a.tag)
            check_training_target(RUNS[i], a.resume)
            remaining = [t for t in TAGS if t != a.tag and not any(j['kind'] == 'train' and j['tag'] == t for j in jobs)]
            reserved = sum(j['seconds'] for j in accounted if j['kind'] in ('verify', 'train')) + a.seconds
            if reserved + sum(proof['plan']['train_seconds'][TAGS.index(t)] for t in remaining) > budget['gpu_seconds']:
                raise ValueError('submission leaves insufficient reservation for the remaining runs')
            if not a.resume and a.seconds < proof['plan']['train_seconds'][i]:
                raise ValueError('walltime below frozen conservative run estimate')
            unfinished = sum(not (run/'evaluation.json').exists() for run in RUNS)
            if not storage_headroom(disk, CHECKPOINT_BYTES, unfinished, budget['project_bytes']):
                raise ValueError('remaining runs lack conservative storage headroom')
        elif a.kind == 'collect':
            gate()
            for run in RUNS:
                record = json.loads((run/'evaluation.json').read_text())
                if (record['update'], record['tokens']) != (2048, 67108864): raise ValueError('runs incomplete')
        submit(path, jobs, a.key, a.kind, a.tag, a.seconds, a.resume)


if __name__ == '__main__': main()
