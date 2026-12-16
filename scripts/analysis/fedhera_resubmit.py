"""Resubmission of the FedHera confirmation arms only (CP-10d 0025): fedhera_m1 + fedhera_m2 packed in ONE job per
(setting, seed) group, each group on the device model of its other confirmation arms (submit_confirm.sh, 2026-12-16).
Prints the submit_cp10.sh commands; submits nothing.

  python scripts/analysis/fedhera_resubmit.py --smoke L40S=log/fedhera_smoke_<job> RTX6000=log/fedhera_smoke_<job> \
      [--log log/]

TIME per job = 1.3 x the slower of the two packed arms' projected duration, first round + (rounds - 1) x median of
the later rounds, measured in the FedHera smoke job (both arms packed, confirmation flags) on THAT device model;
rounded up to the hour (as plan_cp10_hours.py). Without a smoke run for a model its groups are refused.
With --log, a group is refused if its existing 0007c+ runs (any arm, crashed FedHera runs included) are on another
device model; submit_cp10.sh repeats that check before calling sbatch.
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import is_paired, load_runs  # noqa: E402

ARMS = ['fedhera_m1', 'fedhera_m2']
# the device model of every confirmation group, as submitted by submit_confirm.sh (Yasmeen, 2026-12-16)
CONFIRM_MODELS = {
    'confirm_main': {5: 'L40S', 6: 'RTX6000', 7: 'L40S', 8: 'RTX6000', 9: 'L40S'},
    'confirm_budget_3_6_12': {5: 'RTX6000', 6: 'L40S', 7: 'RTX6000', 8: 'L40S', 9: 'RTX6000'},
    'confirm_k5': {5: 'L40S', 6: 'RTX6000', 7: 'L40S', 8: 'RTX6000', 9: 'L40S'},
    'confirm_r500': {5: 'RTX6000', 6: 'L40S', 7: 'RTX6000'},
}
ROUNDS = {'confirm_main': 100, 'confirm_budget_3_6_12': 100, 'confirm_k5': 100, 'confirm_r500': 500}


def smoke_times(d):
    """{arm: (first round s, median later round s)} from a fedhera_smoke.sbatch output dir."""
    out = {}
    for a in ARMS:
        p = Path(d) / a / 'rounds.jsonl'
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
        t = [r['times_s']['round'] for r in rows if 'times_s' in r]
        if len(t) < 3:
            raise SystemExit(f'!! {p}: {len(t)} rounds with times (the smoke needs 3); did the smoke pass?')
        out[a] = (t[0], statistics.median(t[1:]))
    return out


def fmt(h):
    h = max(1, math.ceil(h))
    return f'{h // 24}-{h % 24:02d}:00:00' if h >= 24 else f'{h:02d}:00:00'


def plan(smoke, runs=None, out=print):
    existing = {}
    for (s, _, k), r in (runs or {}).items():
        if r['model'] != '?' and is_paired(r):
            existing.setdefault((s, k), set()).add(r['model'])
    for g, tm in sorted(smoke.items()):
        out(f'  smoke {g}: ' + ', '.join(f'{a} first {t0:.1f} s, later median {tl:.1f} s' for a, (t0, tl) in tm.items()))
    cmds, total, refused = [], 0.0, []
    for s, seeds in CONFIRM_MODELS.items():
        for k, g in seeds.items():
            if g not in smoke:
                refused.append(f'({s}, seed {k}): no smoke measurement on {g}')
                continue
            ex = existing.get((s, k), set())
            if ex and ex != {g}:
                refused.append(f'({s}, seed {k}): existing runs on {sorted(ex)}, plan says {g}')
                continue
            R = ROUNDS[s]
            hours = max(t0 + (R - 1) * tl for t0, tl in smoke[g].values()) / 3600
            total += hours
            lim = fmt(1.3 * hours)
            out(f'  ({s}, seed {k}) -> {g}; {R} rounds; projected {hours:.2f} h wall = GPU h (2 arms packed); '
                f'time limit {lim}' + (f'; existing runs on {g}' if ex else ''))
            cmds.append(f'GPU={g} SETTING={s} SEED={k} ARMS={":".join(ARMS)} TIME={lim} PACK=1 '
                        'scripts/sbatch/submit_cp10.sh')
    out(f'\n  TOTAL projected {total:.1f} GPU h, {len(cmds)} jobs')
    for r in refused:
        out(f'  !! refused {r}')
    out('\n== commands (one job per group, both FedHera arms packed)')
    for c in cmds:
        out(c)
    return cmds, refused


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--smoke', nargs='+', required=True, help='MODEL=<fedhera_smoke output dir>')
    ap.add_argument('--log', nargs='*', default=None)
    a = ap.parse_args()
    smoke = {}
    for x in a.smoke:
        g, d = x.split('=', 1)
        smoke[g] = smoke_times(d)
    runs = load_runs(a.log, verbose=False) if a.log else None
    _, refused = plan(smoke, runs)
    sys.exit(1 if refused else 0)


if __name__ == '__main__':
    main()
