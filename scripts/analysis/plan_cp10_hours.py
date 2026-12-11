"""Plan CP-10 submissions: GPU type per (setting, seed) group, packing, time limits, GPU hours.

Usage:
  python scripts/analysis/plan_cp10_hours.py --groups main:0,1,2 budget_3_6_12:0,1,2 \
      --arms fedprism:fedprism_s1:fedprism_s2:fedprism_nokalman:fedprism_nokalman_step055 [--pack] [--measured log/]

- A group keeps the GPU type of any run it already has (from the manifests under --measured); the other groups
  alternate L40 / RTX6000 so about half go to each. A group is never split across GPU types.
- With --pack, a group is split into jobs of at most 2 arms (L40S 48 GB) or 4 arms (RTX PRO 6000 96 GB), by the
  memory guard n x 18.5 GB <= 0.9 x GPU memory.
- Time limit per job = 1.3 x (first round + (rounds - 1) x median later round), measured from runs on the same GPU
  type with the same number of packed processes. Without such runs it uses the unpacked measurement x the pack
  size (conservative, flagged); without any measurement on that GPU type it uses 03:00:00 (flagged).
All times are planning projections from logs, not results.
"""
import argparse
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import load_runs  # noqa: E402

MEM_MIB = {'L40': 46068, 'RTX6000': 97887}
PER_ARM_GB = 18.5


def gpu_type(name):
    name = str(name or '')
    return 'L40' if 'L40' in name else 'RTX6000' if 'RTX' in name else None


def rounds_of(setting):
    try:
        from mmengine.config import Config
        return int(Config.fromfile(f'config/experiments/fedprism_cp10/{setting}/setting.yaml').get('round', 100))
    except Exception:
        return 500 if setting == 'r500' else 30 if setting.startswith('diag') else 100


def measure(runs):
    """{(gpu type, pack n): (first-round s, median later-round s, n runs)}"""
    acc = defaultdict(lambda: ([], []))
    for r in runs.values():
        g = gpu_type(r['gpu'])
        rt = [x['times_s']['round'] for x in r['rounds']]
        if not g or len(rt) < 3:
            continue
        n = int(r['man'].get('pack_n') or 1)
        acc[(g, n)][0].append(rt[0])
        acc[(g, n)][1].extend(rt[1:])
    return {k: (max(v[0]), statistics.median(v[1]), len(v[0])) for k, v in acc.items()}


def fmt(h):
    h = max(1, math.ceil(h))
    return f'{h // 24}-{h % 24:02d}:00:00' if h >= 24 else f'{h:02d}:00:00'


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument('--groups', nargs='+', required=True, help='setting:seed,seed,...')
    ap.add_argument('--arms', required=True, help='colon-separated arm names')
    ap.add_argument('--pack', action='store_true')
    ap.add_argument('--measured', nargs='*', default=['log/'])
    a = ap.parse_args()
    arms = a.arms.split(':')
    runs = load_runs(a.measured, verbose=False) if a.measured else {}
    meas = measure(runs)
    print('== measured per-round times (s), by GPU type and packed processes')
    for (g, n), (r0, rm, k) in sorted(meas.items()):
        print(f'  {g:8s} pack {n}: first round {r0:7.1f}, later rounds median {rm:6.1f}  ({k} runs)')
    existing = defaultdict(set)
    for (s, _, k), r in runs.items():
        if gpu_type(r['gpu']):
            existing[(s, k)].add(gpu_type(r['gpu']))
    groups = [(g.split(':')[0], int(k)) for g in a.groups for k in g.split(':')[1].split(',')]
    turn, total, cmds = 0, 0.0, []
    print('\n== plan (projection, not a result)')
    for s, k in groups:
        if len(existing[(s, k)]) > 1:
            print(f'  !! ({s}, seed {k}) already has runs on two GPU types: {existing[(s, k)]}; resolve first')
            continue
        if existing[(s, k)]:
            g = next(iter(existing[(s, k)]))
            why = 'existing runs'
        else:
            g = ['L40', 'RTX6000'][turn % 2]
            turn += 1
            why = 'alternating'
        maxn = max(1, int(0.9 * MEM_MIB[g] // (PER_ARM_GB * 1024))) if a.pack else 1
        chunks = [arms[i:i + maxn] for i in range(0, len(arms), maxn)]
        R = rounds_of(s)
        for ch in chunks:
            n = len(ch) if a.pack else 1
            if (g, n) in meas:
                r0, rm, _ = meas[(g, n)]
                hours, note = (r0 + (R - 1) * rm) / 3600, 'measured'
            elif (g, 1) in meas:
                r0, rm, _ = meas[(g, 1)]
                hours, note = n * (r0 + (R - 1) * rm) / 3600, f'unpacked x {n} (conservative)'
            else:
                hours, note = 3.0, 'NO MEASUREMENT: default 03:00:00'
            limit = fmt(1.3 * hours) if note != 'NO MEASUREMENT: default 03:00:00' else '03:00:00'
            gpu_h = hours if a.pack else hours * len(ch)
            total += gpu_h
            print(f'  ({s}, seed {k}) -> {g} ({why}); arms {":".join(ch)}; {R} rounds; '
                  f'projected {hours:.2f} h wall, {gpu_h:.2f} GPU h; time limit {limit} [{note}]')
            if a.pack:
                cmds.append(f'GPU={g} SETTING={s} SEED={k} ARMS={":".join(ch)} TIME={limit} PACK=1 '
                            f'scripts/sbatch/submit_cp10.sh')
        if not a.pack:
            cmds.append(f'GPU={g} SETTING={s} SEED={k} ARMS={":".join(arms)} TIME={limit} scripts/sbatch/submit_cp10.sh')
    print(f'\n  TOTAL projected {total:.1f} GPU h')
    print('\n== commands')
    for c in cmds:
        print(c)


if __name__ == '__main__':
    main()
