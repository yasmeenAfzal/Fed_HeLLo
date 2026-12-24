"""Stage 0 of the CP-10d 0052 pipeline: GPU profile of every new candidate against FedHera M2 (docs/SWEEP_D.md
amendment 2026-12-24). One job, <= 1 h, RTX PRO 6000 (scripts/sbatch/profile_0052.sbatch, submitted through
pipeline_0052.py profile-submit). Writes log/profile_0052.json; pipeline_0052.py stepl-submit refuses unless every new
candidate passes (or is withdrawn).

  python scripts/analysis/profile_0052.py run [--out log/profile_0052.json] [--deadline-min 52]   # on the GPU node
  python scripts/analysis/profile_0052.py plan                                                    # what it runs

Runs (seed 0, one process each, sequentially, the same GPU): on each of DATASETS the main-setting Stage C config of
each arm in ARMS with ROUNDS[ds] rounds, CLIENTS[ds] clients per round and no evaluation (test and validation off;
evaluation is the same code in every arm). FedHera M2 runs first and last; its reference time is the mean of the
two. Measured per run (rounds.jsonl, rounds >= 1, when the F1 term and the Fisher download exist):
  s_per_round     mean of times_s svd + train + aggregate (the parts a candidate can change)
  peak_alloc_gb   max over rounds and phases of the CUDA peak allocated memory (utils/mem.py PhaseMem)
  mb_up_fisher    Fisher upload per round (MB, fp16)
Budgets (pipeline_0052.py): s_per_round <= 1.10 x and peak_alloc_gb <= 1.05 x FedHera M2 on every dataset. A run that
does not finish before the deadline, or fails, is recorded with its status and fails the gate (it is never estimated).
The clients per round are reduced from 10 to fit the hour; both ratios are per-client costs and do not depend on it.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import cand_0052 as CA  # noqa: E402

DATASETS = ['cifar100', 'natural_instruction']
MAIN = {'cifar100': 'pat10_roc631', 'natural_instruction': 'pat15_roc631'}
ROUNDS = {'cifar100': 3, 'natural_instruction': 2}
CLIENTS = {'cifar100': 5, 'natural_instruction': 2}
NEW_PROFILED = list(CA.FAMILIES) + [CA.PROFILE_COMBO]
ARMS = [CA.REFERENCE, CA.METHOD_0051] + NEW_PROFILED + [CA.REFERENCE]
NO_EVAL = ('prism_val_holdout = 0\nprism_eval_schedule = "sparse"\nprism_eval_test_every = 1000000\n'
           'prism_eval_test_last = 0\n')


def config_text(ds, arm):
    d = CA.definition(arm)
    base = d[0] if d else arm
    flags = ''.join(f'{k} = {v!r}\n' for k, v in sorted((d[1] if d else {}).items()))
    return (f"_base_ = ['{REPO}/config/experiments/stage_c/{ds}/{MAIN[ds]}/sc_{base}.yaml']\n"
            f'round = {ROUNDS[ds]}\nnum_selected_users = {CLIENTS[ds]}\n' + NO_EVAL + flags)


def measure(rows):
    rs = [r for r in rows if r.get('round', 0) >= 1]
    if not rs:
        return None
    t = [sum((r.get('times_s') or {}).get(k, 0.0) for k in ('svd', 'train', 'aggregate')) for r in rs]
    pk = 0.0
    for r in rows:
        for ph in ((r.get('mem') or {}).get('phases') or {}).values():
            pk = max(pk, float(ph.get('peak_alloc_gb') or 0.0))
    fu = [(r.get('fisher') or {}).get('mb_up') for r in rs]
    return {'s_per_round': sum(t) / len(t), 'peak_alloc_gb': pk, 'rounds_measured': len(rs),
            'mb_up_fisher': fu[-1] if fu and fu[-1] is not None else 0.0,
            'mb_up': rs[-1].get('bytes_up', 0) / 2 ** 20}


def run(out, deadline_min, launcher=None):
    t0 = time.time()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg_dir = out.parent / 'profile_0052_cfg'
    cfg_dir.mkdir(exist_ok=True)
    gpu = os.environ.get('GPU_TYPE') or 'unknown'
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True,
                             text=True).stdout.strip().splitlines()[0] or gpu
    except (OSError, IndexError):
        pass
    res = {'gpu': gpu, 'date': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'repo': _git(), 'rounds': ROUNDS,
           'clients_per_round': CLIENTS, 'rows': {}, 'runs': []}
    launcher = launcher or ['accelerate', 'launch', '--config_file', 'accelerate_single_gpu.yaml', 'main.py']
    for ds in DATASETS:
        refs = []
        for i, arm in enumerate(ARMS):
            el = (time.time() - t0) / 60
            row = {'arm': arm, 'dataset': ds, 'order': i}
            if el > deadline_min:
                row['status'] = f'not run (deadline {deadline_min} min reached)'
            else:
                cfg = cfg_dir / f'{ds}_{arm}_{i}.py'
                cfg.write_text(config_text(ds, arm))
                env = dict(os.environ, FEDPRISM_RUN_TAG=f'profile0052_{ds}_{arm}_{i}')
                s = time.time()
                p = subprocess.run(launcher + ['--config_name', str(cfg.resolve()), '--seed', '0'], cwd=str(REPO),
                                   env=env, capture_output=True, text=True)
                row['wall_s'] = time.time() - s
                rd = re.findall(r'\[PRISM\] run_dir (\S+)', p.stdout)
                if p.returncode or not rd:
                    row['status'] = f'failed (exit {p.returncode})'
                    row['stderr_tail'] = p.stderr[-1500:]
                else:
                    rows = [json.loads(x) for x in open(os.path.join(rd[-1], 'rounds.jsonl')) if x.strip()]
                    m = measure(rows)
                    row.update(m or {})
                    row['status'] = 'ok' if m else 'no measured round'
                    row['run_dir'] = rd[-1]
            res['runs'].append(row)
            if arm == CA.REFERENCE:
                refs.append(row)
            elif row['status'] == 'ok' or arm not in res['rows'].get(ds, {}):
                res['rows'].setdefault(ds, {})[arm] = {k: row.get(k) for k in ('status', 's_per_round', 'peak_alloc_gb',
                                                                              'mb_up_fisher', 'mb_up', 'wall_s')}
            ok = [r for r in refs if r['status'] == 'ok']
            res['rows'].setdefault(ds, {})[CA.REFERENCE] = (
                {'status': 'ok', 's_per_round': sum(r['s_per_round'] for r in ok) / len(ok),
                 'peak_alloc_gb': max(r['peak_alloc_gb'] for r in ok), 'mb_up': ok[0]['mb_up'], 'n_runs': len(ok)}
                if ok else {'status': refs[-1]['status'] if refs else 'missing'})
            out.write_text(json.dumps(res, indent=1) + '\n')
            print(f"[{(time.time() - t0) / 60:5.1f} min] {ds} {arm}: {row['status']} "
                  + (f"{row.get('s_per_round', 0):.1f} s/round, {row.get('peak_alloc_gb', 0):.2f} GB" if row['status'] == 'ok'
                     else ''), flush=True)
    return res


def _git():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=str(REPO), capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'plan'])
    ap.add_argument('--out', default='log/profile_0052.json')
    ap.add_argument('--deadline-min', type=float, default=52.0)
    a = ap.parse_args(argv)
    if a.cmd == 'plan':
        for ds in DATASETS:
            for arm in ARMS:
                print(f'{ds:20s} {arm:40s} {ROUNDS[ds]} rounds, {CLIENTS[ds]} clients per round')
        return 0
    run(a.out, a.deadline_min)
    return 0


if __name__ == '__main__':
    sys.exit(main())
