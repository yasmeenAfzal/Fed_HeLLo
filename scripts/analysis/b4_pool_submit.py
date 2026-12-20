"""B4 full pool (CP-10d 0037, docs/PRISM_R.md "B4 full pool"): write the ONE submit file for the development runs the
pre-registered B4 pool still lacks. Reads log/ only (CPU, seconds); submits nothing.

Pool: settings main, budget_3_6_12, k5; development seeds 0-4 (validation hold-out); arms fedhera_m2 and
fedhera_prismagg_m2 in every group, plus fedprism (r16, frozen S2) in the k5 groups. A run is needed when it is
missing, incomplete or NOT PAIRED (pre-0007c). The device model of a group is the one its existing paired runs used
(scripts/analysis/gpu_of_group.py; a group whose runs disagree is an error); a group with no runs alternates L40S /
RTX6000. Every line:
  bash scripts/sbatch/submit_cp10.sh GPU=<model> SETTING=<s> SEED=<k> ARMS=<a:b> TIME=07:00:00 PACK=1

  python scripts/analysis/b4_pool_submit.py log/                 # writes submit_b4_pool.sh and prints it
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import is_paired, load_runs  # noqa: E402
from gpu_of_group import models  # noqa: E402

SETTINGS = ['main', 'budget_3_6_12', 'k5']
SEEDS = [0, 1, 2, 3, 4]
ARMS = {'main': ['fedhera_m2', 'fedhera_prismagg_m2'], 'budget_3_6_12': ['fedhera_m2', 'fedhera_prismagg_m2'],
        'k5': ['fedprism', 'fedhera_m2', 'fedhera_prismagg_m2']}
RESULT = {'fedprism': 'fedprism_s2'}      # the loader names cp10_fedprism runs by their flags (S2)
TIME = '07:00:00'


def plan(runs):
    lines, notes, alt = [], [], 0
    for s in SETTINGS:
        for k in SEEDS:
            need = []
            for a in ARMS[s]:
                r = runs.get((s, RESULT.get(a, a), k))
                if r is None:
                    need.append(a)
                elif not r['complete']:
                    need.append(a)
                    notes.append(f'{s}/seed {k}/{a}: INCOMPLETE ({r["n_rounds"]}/{r["expected_rounds"]}), re-run')
                elif not is_paired(r):
                    need.append(a)
                    notes.append(f'{s}/seed {k}/{a}: NOT PAIRED (pre-0007c), re-run')
            if not need:
                continue
            m = models(runs, s, k)
            if len(m) > 1:
                raise SystemExit(f'!! ({s}, seed {k}) already has runs on {m}: resolve before submitting')
            if m:
                gpu = m[0]
            else:
                gpu = ['L40S', 'RTX6000'][alt % 2]
                alt += 1
                notes.append(f'{s}/seed {k}: no existing runs, device model {gpu} (alternating)')
            lines.append(f'bash scripts/sbatch/submit_cp10.sh GPU={gpu} SETTING={s} SEED={k} ARMS={":".join(need)} '
                         f'TIME={TIME} PACK=1')
    return lines, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--out', default='submit_b4_pool.sh')
    a = ap.parse_args(argv)
    lines, notes = plan(load_runs(a.paths, verbose=False))
    for n in notes:
        print('# ' + n, file=sys.stderr)
    Path(a.out).write_text(''.join(x + '\n' for x in lines))
    print('\n'.join(lines))
    print(f'== {len(lines)} lines written to {a.out} (run it with: bash {a.out})', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
