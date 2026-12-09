"""GPU-hour plan for CP-10b, projected from the measured seed-0 CP-10 run.

Usage: python scripts/analysis/plan_cp10_hours.py log/cp10_<seed0_array_job_id>

Reads times_s (round, train, eval) from each arm's rounds.jsonl in the seed-0 run and projects every planned run.
These are PROJECTIONS for planning (labelled as such), not results. Rules, all conservative:
  main      measured round time + 0.5 x measured eval time (the 5,000-image validation pass; test is 10,000)
  budget_3_6_12   same as main (fewer trained layers can only make training cheaper)
  k5        main with the training part halved (5 instead of 10 clients per round)
  r500      5 x main
  FedAvgM variants use the measured Fed-HeLLo arm (the server step is a few tensor additions).
It then prints the total and a --time per setting (1.5 x the slowest arm, rounded up to the hour).
"""
import json
import math
import statistics
import sys
from pathlib import Path

ARMS = ['fedprism', 'fedprism_nokalman', 'fedhello', 'fedhello_fedavgm_m05', 'fedhello_fedavgm_m09']
SOURCE = {'fedhello_fedavgm_m05': 'fedhello', 'fedhello_fedavgm_m09': 'fedhello'}
PLAN = [  # (setting, seed, array indices)
    ('main', 0, [0, 1, 2, 3, 4]),    # 0-2 re-run with the validation hold-out so seed 0 is paired with 3-4
    ('main', 1, [0, 1, 2, 3, 4]),
    ('main', 2, [0, 1, 2, 3, 4]),
    ('budget_3_6_12', 0, [0, 1, 2, 3, 4]),
    ('k5', 0, [0, 1, 2, 3, 4]),
    ('r500', 0, [0, 1, 2, 3, 4]),
]


def measured(root):
    out = {}
    for a in ['fedprism', 'fedprism_nokalman', 'fedhello']:
        p = Path(root) / a / 'rounds.jsonl'
        rs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        t = [r['times_s'] for r in rs]
        out[a] = dict(n=len(rs), round=statistics.mean(x['round'] for x in t),
                      train=statistics.mean(x['train'] for x in t), eval=statistics.mean(x['eval'] for x in t),
                      total_h=sum(x['round'] for x in t) / 3600)
    return out


def per_round(m, setting):
    base = m['round'] + 0.5 * m['eval']
    if setting == 'k5':
        base -= 0.5 * m['train']
    return base


def main(root):
    m = measured(root)
    print('== measured, seed-0 CP-10 run (source: rounds.jsonl of each arm)')
    for a, x in m.items():
        print(f'  {a:18s} rounds {x["n"]:3d}  mean round {x["round"]:7.1f} s  (train {x["train"]:.1f}, '
              f'eval {x["eval"]:.1f})  total {x["total_h"]:.2f} h')
    print('\n== projected plan (planning estimate, not a result)')
    total, tlim = 0.0, {}
    for setting, seed, idx in PLAN:
        rounds = 500 if setting == 'r500' else 100
        hs = []
        for i in idx:
            a = ARMS[i]
            hs.append(per_round(m[SOURCE.get(a, a)], setting) * rounds / 3600)
        total += sum(hs)
        tlim[setting] = max(tlim.get(setting, 0), max(hs))
        print(f'  {setting:14s} seed {seed}  arms {",".join(map(str, idx))}: ' +
              ', '.join(f'{h:.1f}' for h in hs) + f'  = {sum(hs):.1f} GPU h')
    print(f'\n  TOTAL {total:.1f} GPU h over {sum(len(i) for _, _, i in PLAN)} runs')
    print('\n== sbatch commands (time limit = 1.5 x slowest projected arm, rounded up)')
    for setting, seed, idx in PLAN:
        h = max(2, math.ceil(1.5 * tlim[setting]))
        tl = f'{h // 24}-{h % 24:02d}:00:00' if h >= 24 else f'{h:02d}:00:00'
        print(f'sbatch --export=ALL,SETTING={setting},SEED={seed} --array={",".join(map(str, idx))} '
              f'--time={tl} scripts/sbatch/cp10_arms.sbatch')


if __name__ == '__main__':
    main(sys.argv[1])
