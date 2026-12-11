"""Partial-removal stage reservations; standard library only, safe on login nodes.

`chain` submits verify -> six training runs -> collect at once with Slurm
dependencies: verify gates all training (afterok); training runs are sequential
and independent (afterany), except that the matched-beta run also needs the
tau=0.5 run it is derived from (afterok); collection needs all six (afterok).
Only this stage's ledger (evidence/removal/job_ledger.json) is reconciled.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from .bc_submission import check_prior_states, check_training_target, save_ledger
from .mechanism import CHECKPOINT_BYTES
from .mechanism_submission import VENV, check_stage_order, dependency_flag, storage_headroom
from .removal import MATCH_SOURCE, ROOT, RUNS, TAGS, gate
from .stage_submission import check_budget

ACCOUNTING = {'verify': 'verify', 'train': 'train', 'collect': 'collect'}


def counted_jobs(jobs, accounting):
    """Ledger entries that count against the budget. A job sacct confirms CANCELLED
    with 0 s elapsed never started and reserved nothing (approved 2026-12-08); every
    other entry, including failed jobs, keeps its full reservation."""
    rows = [line.split('|') for line in accounting.splitlines()[1:] if line]
    unstarted = {r[0] for r in rows if len(r) >= 3 and r[1].startswith('CANCELLED') and r[2] == '0'}
    return [j for j in jobs if str(j.get('job_id')) not in unstarted]


def chain_plan(start, seconds, version='v1'):
    """Ordered jobs [(key, kind, tag, seconds, dependencies)] from `start` to collection."""
    if start not in ('verify', 'train'): raise ValueError('chain starts at verify or train')
    jobs, previous, verify_key = [], None, None
    if start == 'verify':
        verify_key = f'rem-verify-{version}'
        jobs.append((verify_key, 'verify', None, seconds['verify'], []))
    for tag, train_seconds in zip(TAGS, seconds['train']):
        deps = [('afterok', verify_key)] if verify_key else []
        if tag == 'bmatch': deps.append(('afterok', f'rem-{MATCH_SOURCE}-{version}'))
        elif previous: deps.append(('afterany', previous))
        key = f'rem-{tag}-{version}'
        jobs.append((key, 'train', tag, train_seconds, deps)); previous = key
    jobs.append((f'rem-collect-{version}', 'collect', None, seconds['collect'],
                 [('afterok', key) for key, kind, *_ in jobs if kind == 'train']))
    return jobs


def sbatch_command(key, kind, tag, seconds, dependency=None):
    hours, rest = divmod(seconds, 3600); minutes, secs = divmod(rest, 60)
    cmd = ['sbatch', '--parsable', '--no-requeue', '--account=edu', '--partition=short',
           f'--job-name=xsa-rem-{kind}' + (f'-{tag}' if tag else ''), f'--time={hours:02d}:{minutes:02d}:{secs:02d}',
           f'--output=logs/{key}-%j.log']
    if dependency: cmd += [f'--dependency={dependency}', '--kill-on-invalid-dep=yes']
    cmd += ['--cpus-per-task=4', '--mem=16G'] if kind == 'collect' else \
           ['--gres=gpu:A6000:1', '--cpus-per-task=8', '--mem=32G']
    return cmd + [f'slurm/removal_{kind}.sbatch']


def submit(path, jobs, key, kind, tag, seconds, resume=False, dependency=None):
    cmd = sbatch_command(key, kind, tag, seconds, dependency)
    env = dict(os.environ, XSA_REM_TAG=tag or '', XSA_RESUME='1' if resume else '0', XSA_VENV=str(VENV),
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
    p.add_argument('--start', choices=['verify', 'train'], help='chain: first step')
    p.add_argument('--verify-seconds', type=int, default=600); p.add_argument('--train-seconds', type=int, default=1200)
    p.add_argument('--collect-seconds', type=int, default=1200); p.add_argument('--version', default='v1')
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
        disk = int(subprocess.check_output(['du', '-sb', '.'], text=True).split()[0])
        if disk >= budget['project_bytes']: raise ValueError('project storage cap reached')
        check_stage_order('train')  # data and initialization must exist

        if a.kind == 'chain':
            if not a.start: p.error('chain requires --start')
            train_seconds = [a.train_seconds] * len(TAGS)
            if a.start == 'train':
                proof = gate()
                train_seconds = [max(a.train_seconds, s) for s in proof['plan']['train_seconds']]
                for run in RUNS: check_training_target(run, False)
                if not storage_headroom(disk, CHECKPOINT_BYTES, len(RUNS), budget['project_bytes']):
                    raise ValueError('runs lack conservative storage headroom')
            seconds = {'verify': a.verify_seconds, 'train': train_seconds, 'collect': a.collect_seconds}
            plan = chain_plan(a.start, seconds, a.version)
            proposed = counted_jobs(jobs, accounting)
            for key, kind, tag, secs, _ in plan:
                check_budget(proposed, budget, key, kind, secs, queue.splitlines())
                proposed.append({'key': key, 'kind': kind, 'seconds': secs, 'job_id': 'planned'})
            job_ids = {}
            for key, kind, tag, secs, deps in plan:
                job_ids[key] = submit(path, jobs, key, kind, tag, secs, dependency=dependency_flag(deps, job_ids) or None)
            return

        check_budget(counted_jobs(jobs, accounting), budget, a.key, a.kind, a.seconds, queue.splitlines())
        if a.kind == 'train':
            if not a.tag: p.error('training requires --tag')
            proof = gate(); i = TAGS.index(a.tag)
            check_training_target(RUNS[i], a.resume)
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
