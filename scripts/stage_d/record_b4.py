"""Record the B4 decision (CP-10d 0035, docs/STAGE_D.md): writes docs/B4_RECORD.json, the file that unlocks Stage D
(plan.py --emit and submit_stage_d.sh refuse to run without it). You run this once, after the B4 verdict exists, and
commit the file; it is never edited afterwards.

  python scripts/stage_d/record_b4.py --winner fedprism_r32 --report <B4 verdict output file> --by "Yasmeen"

Checks: the winner is a B4 candidate (docs/PRISM_R.md "B4 update"); it has a config for every Stage D run (FedPRISM-R
has none yet, so it cannot be recorded until its configs exist); the report file exists (its sha256 is stored, so the
record points at one exact verdict); no record exists yet (--force is not offered: a B4 record is final).
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry as R  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--winner', required=True, choices=sorted(R.CANDIDATES))
    ap.add_argument('--report', required=True, help='the B4 verdict output (text) the decision is based on')
    ap.add_argument('--by', required=True, help='who made the decision')
    ap.add_argument('--note', default='')
    ap.add_argument('--out', default=R.B4_RECORD)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f'!! {a.out} exists: B4 is already recorded ({json.load(open(a.out)).get("winner")}); a record is final')
        return 2
    if not os.path.isfile(a.report):
        print(f'!! report {a.report} not found')
        return 2
    miss = R.missing_configs(a.winner)
    if miss:
        print(f'!! {a.winner} has no config for {len(miss)} Stage D runs (e.g. {miss[0]}); add its configs first')
        return 2
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=R.REPO, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = None
    rec = {'winner': a.winner, 'description': R.CANDIDATES[a.winner], 'recorded_by': a.by,
           'date': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
           'b4_report': os.path.relpath(os.path.abspath(a.report), R.REPO),
           'b4_report_sha256': hashlib.sha256(open(a.report, 'rb').read()).hexdigest(),
           'git_commit': commit, 'note': a.note,
           'rule': 'docs/PRISM_R.md "B4 update": pooled validation (main + budget_3_6_12 + k5, dev seeds 0-4), no '
                   'collapse, upload bytes <= FedHera M2, per-tier memory <= budget, ties < 0.001 to the simpler method'}
    with open(a.out, 'w') as f:
        json.dump(rec, f, indent=1)
        f.write('\n')
    print(f'recorded B4: FedPRISM = {a.winner} -> {a.out} (commit this file)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
