"""Write scripts/stage_d/submit_all.sh (CP-10d 0036): the ONE Stage D submit script. Every line is
  bash scripts/stage_d/submit_job.sh <GPU> <TIME> <job> <seed> <configs> <arms>
in the planner's order (cheapest datasets first by reserved GPU-hours; within a dataset P, S2, S1, S3). Groups
(dataset, setting, seed) alternate L40S / RTX PRO 6000 within each dataset. TIME = max(floor, 2 x measured s/round x
rounds); floor 8 h, 500-round and LLM jobs 16 h; jobs without a measurement get the floor (--floor-unmeasured).
Needs the B4 record. Regenerate after the smoke to use measured times:
  python scripts/stage_d/make_submit.py                                   # floors only (nothing measured yet)
  python scripts/stage_d/make_submit.py --smoke log/stage_c_smoke_*/smoke.json --runs log/
  python scripts/stage_d/make_submit.py --check [same options]            # compare with the committed file
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry as R  # noqa: E402
import plan as P  # noqa: E402

OUT = os.path.join(R.REPO, 'scripts', 'stage_d', 'submit_all.sh')
SMOKE_OUT = os.path.join(R.REPO, 'scripts', 'stage_c', 'smoke_submit_all.sh')
SMOKE_LINES = ('bash scripts/stage_c/submit_smoke_half.sh A L40S 16:00:00\n'
               'bash scripts/stage_c/submit_smoke_half.sh B RTX6000 16:00:00\n')


def lines(winner, meas):
    jobs = P.build(winner, meas, floor_unmeasured=True)
    out = []
    for i, j in enumerate(jobs):
        out.append(f"bash scripts/stage_d/submit_job.sh {j['gpu']} {j['time']} {i} {j['seed']} "
                   f"{':'.join(j['configs'])} {':'.join(j['arms'])}\n")
    return ''.join(out), jobs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', nargs='*', default=[])
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args(argv)
    rec, why = R.read_b4()
    if rec is None:
        print(f'!! {why}')
        return 3
    text, jobs = lines(rec['winner'], P.measurements(a.smoke, a.runs))
    if a.check:
        same = os.path.exists(OUT) and open(OUT).read() == text and \
            os.path.exists(SMOKE_OUT) and open(SMOKE_OUT).read() == SMOKE_LINES
        print('OK submit scripts' if same else 'DIFFER: regenerate with make_submit.py')
        return 0 if same else 1
    open(OUT, 'w').write(text)
    open(SMOKE_OUT, 'w').write(SMOKE_LINES)
    P.summary(jobs)
    print(f'wrote {len(jobs)} lines to {os.path.relpath(OUT, R.REPO)} (FedPRISM = {rec["winner"]}) and '
          f'{os.path.relpath(SMOKE_OUT, R.REPO)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
