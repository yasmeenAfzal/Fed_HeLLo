"""Record the B4 decision (CP-10d 0035, docs/STAGE_D.md): writes docs/B4_RECORD.json, the file that unlocks Stage D
(plan.py --emit and submit_stage_d.sh refuse to run without it). You run this once, after the B4 verdict exists, and
commit the file; it is never edited afterwards.

  python scripts/stage_d/record_b4.py --winner fedprism_r32 --report <B4 verdict output file> --by "Yasmeen"

Checks: the winner is a B4 candidate (docs/PRISM_R.md "B4 update"); it has a config for every Stage D run (FedPRISM-R
has none yet, so it cannot be recorded until its configs exist); the report file exists (its sha256 is stored, so the
record points at one exact verdict); no record exists yet (--force is not offered).

CP-10d 0037 (Yasmeen, 2026-12-20): the record is PROVISIONAL until the pre-registered full-pool check is in.
  python scripts/stage_d/record_b4.py --freeze        # (done in 0037) adds the full-pool rule and the sha256 of
                                                      # docs/STAGE_D.md and scripts/stage_d/registry.py
  python scripts/analysis/prism_r_report.py log/ --b4-full-pool --json b4_full_pool.json
  python scripts/stage_d/record_b4.py --finalize --full-pool b4_full_pool.json
--finalize applies the rule as the report computed it (STANDS: fedhera_prismagg_m2; REVERTS: fedprism r16), stores
the report's sha256 and sets status 'final'; it refuses a WITHHELD report and a record that is already final.

CP-10d 0040: a dated amendment of docs/STAGE_D.md (operational rules only, made before any Stage D run) is recorded by
  python scripts/stage_d/record_b4.py --amend 2026-12-21
It requires a heading "## Amendment <date>" in docs/STAGE_D.md, re-hashes the two frozen files and appends
{date, old and new sha256} to the record's 'amendments'; winner, status and every other field are unchanged (it works
on a provisional or a final record). Commit docs/B4_RECORD.json afterwards.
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


FULL_POOL_RULE = ('Pre-registered 2026-12-20 (Yasmeen), before the runs exist: pool = main + budget_3_6_12 + k5 x '
                  'development seeds 0-4, arms fedhera_m2 and fedhera_prismagg_m2, validation accuracy (last-10 mean '
                  'per run, mean over the 15 runs). The decision (fedhera_prismagg_m2) stands iff its full-pool gain '
                  'over fedhera_m2 is > 0 and it has no collapse; otherwise FedPRISM r16 (frozen S2, arm fedprism) is '
                  'the method. Incomplete runs never count; a missing run withholds the check.')


def freeze(out):
    rec = json.load(open(out))
    if rec.get('status') == 'final':
        print('!! the record is final')
        return 2
    rec['status'] = 'provisional'
    rec['full_pool_rule'] = FULL_POOL_RULE
    for k, f in R.FROZEN.items():
        rec[k] = R.sha256_of(f)
    rec['frozen_date'] = '2026-12-20'
    json.dump(rec, open(out, 'w'), indent=1)
    open(out, 'a').write('\n')
    print(f'{out}: status provisional, full-pool rule and frozen hashes recorded')
    return 0


def amend(out, date):
    import re
    rec = json.load(open(out))
    text = open(R.FROZEN['stage_d_frozen_sha256']).read()
    # CP-10d 0044: a second amendment on the same day carries a letter suffix (2026-12-23b)
    if not re.fullmatch(r'\d{4}-\d\d-\d\d[b-z]?', date or '') or not re.search(
            rf'^## Amendment {re.escape(date)}$', text, re.M):
        print(f'!! docs/STAGE_D.md has no heading "## Amendment {date}"')
        return 2
    if any(a.get('date') == date for a in rec.get('amendments', [])):
        print(f'!! amendment {date} is already recorded')
        return 2
    old = {k: rec.get(k) for k in R.FROZEN}
    new = {k: R.sha256_of(f) for k, f in R.FROZEN.items()}
    rec.setdefault('amendments', []).append({'date': date, 'old': old, 'new': new,
                                             'recorded': datetime.datetime.now().astimezone().isoformat(
                                                 timespec='seconds')})
    rec.update(new)
    json.dump(rec, open(out, 'w'), indent=1)
    open(out, 'a').write('\n')
    print(f'{out}: amendment {date} recorded (status {rec.get("status")}); frozen hashes ' +
          ', '.join(f'{k} {v[:12]}' for k, v in new.items()))
    return 0


def finalize(out, full_pool):
    rec = json.load(open(out))
    if rec.get('status') == 'final':
        print(f'!! B4 is already final ({rec["winner"]})')
        return 2
    if rec.get('status') != 'provisional' or 'full_pool_rule' not in rec:
        print('!! no pre-registered full-pool rule in the record (record_b4.py --freeze first)')
        return 2
    if not full_pool or not os.path.isfile(full_pool):
        print('!! --full-pool <json> from prism_r_report.py --b4-full-pool --json is required')
        return 2
    res = json.load(open(full_pool))
    if res.get('verdict') not in ('STANDS', 'REVERTS') or res.get('winner') not in ('fedhera_prismagg_m2', 'fedprism'):
        print(f"!! the full-pool check is {res.get('verdict')}: {res.get('problems')}")
        return 2
    want = 'fedhera_prismagg_m2' if res['verdict'] == 'STANDS' else 'fedprism'
    if res['winner'] != want:
        print('!! inconsistent full-pool result')
        return 2
    miss = R.missing_configs(want)
    if miss:
        print(f'!! {want} has no config for {len(miss)} Stage D runs')
        return 2
    rec.update(status='final', provisional_winner=rec['winner'], winner=want, description=R.CANDIDATES[want],
               full_pool_result={'verdict': res['verdict'], 'gain': res['gain'], 'pooled': res['pooled']},
               full_pool_report=os.path.relpath(os.path.abspath(full_pool), R.REPO),
               full_pool_sha256=hashlib.sha256(open(full_pool, 'rb').read()).hexdigest(),
               finalized=datetime.datetime.now().astimezone().isoformat(timespec='seconds'))
    json.dump(rec, open(out, 'w'), indent=1)
    open(out, 'a').write('\n')
    print(f"B4 FINAL: {res['verdict']} (gain {res['gain']:+.4f}) -> FedPRISM = {want}. Commit {out} and "
          f"{rec['full_pool_report']}.")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--winner', choices=sorted(R.CANDIDATES))
    ap.add_argument('--report', help='the B4 verdict output (text) the decision is based on')
    ap.add_argument('--by', help='who made the decision')
    ap.add_argument('--note', default='')
    ap.add_argument('--out', default=R.B4_RECORD)
    ap.add_argument('--freeze', action='store_true')
    ap.add_argument('--finalize', action='store_true')
    ap.add_argument('--full-pool', help='with --finalize: the JSON of prism_r_report.py --b4-full-pool --json')
    ap.add_argument('--amend', metavar='YYYY-MM-DD',
                    help='record the dated amendment of docs/STAGE_D.md (CP-10d 0040); a second amendment on the same '
                         'day: YYYY-MM-DDb (CP-10d 0044)')
    a = ap.parse_args(argv)
    if a.amend:
        return amend(a.out, a.amend)
    if a.freeze:
        return freeze(a.out)
    if a.finalize:
        return finalize(a.out, a.full_pool)
    if not (a.winner and a.report and a.by):
        ap.error('--winner, --report and --by are required to record')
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
