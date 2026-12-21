"""Stage C 3-round GPU smoke (CP-10d 0034): every arm of every dataset's MAIN setting (non-IID, RoC 6:3:1), 3 rounds,
through main.py and the real configs, to show that each (dataset, arm) starts, trains, aggregates, evaluates and logs
on the cluster's GPUs. Not an accuracy run: nothing from it is a result, and its runs are written under
config/experiments/stage_c_smoke/..., which the analysis loaders (scripts/analysis/cp10_runs.py) never match.

  python scripts/stage_c/smoke.py plan [--half A|B] [--datasets d1,d2]   # 'dataset arm' lines
  python scripts/stage_c/smoke.py write [--check]                        # wrapper configs (committed; --check compares)
  python scripts/stage_c/smoke.py check --tag smoke_<job> [--half A|B] [--datasets ...] [--json out.json]
  python scripts/stage_c/smoke.py failed [--write scripts/stage_c/resubmit_failed_smoke.sh]   # CP-10d 0038
  python scripts/stage_c/smoke.py merge [--out log/stage_c_smoke_merged.json]                 # CP-10d 0038
--only ds:arm,ds:arm (plan, check) restricts a job to those runs (the resubmission of failed runs).

Halves: in each dataset the arms (sorted) alternate between half A and half B; scripts/stage_c/submit_smoke.sh runs
half A on an L40S and half B on an RTX PRO 6000, so every dataset is exercised on both device models.
The wrapper config adds only: round = 3; for the LLMs the test set (full, greedy generation) is evaluated in the last
round only (prism_eval_schedule sparse, test_last 1), because generation dominates their cost; so the third round's
time is a measured round WITH the every-round evaluation of the real runs. Nothing else changes.
The check prints, per run: status, rounds logged, last metric, s_round_full = measured seconds of one round with
the real runs' evaluation (fedprism-family engines: median of the 3 rounds' times, LLMs: the third round; the original
engine logs no round times: its wall time / 3 from exit.tsv, which includes loading and is flagged) and the GPU, and ends with "== SMOKE PASS" or
"== SMOKE FAIL (<n> runs)". Per-round seconds feed the Stage D planner (docs/STAGE_D.md) as measurements.
"""
import argparse
import glob
import json
import math
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_c'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'analysis'))
import make_configs as mc  # noqa: E402

SMOKE_ROUNDS = 3
LLM_EVAL = "prism_eval_schedule = 'sparse'\nprism_eval_test_every = 1000000\nprism_eval_test_last = 1\n"
SMOKE_DIR = os.path.join(REPO, 'config', 'experiments', 'stage_c_smoke')
SC = os.path.join(REPO, 'config', 'experiments', 'stage_c')


def plan(half=None, datasets=None, only=None):
    main = mc.main_settings()
    out = []
    for ds in sorted(main):
        if datasets and ds not in datasets:
            continue
        arms = sorted(mc.arms(ds))
        for j, arm in enumerate(arms):
            h = 'A' if j % 2 == 0 else 'B'
            if (half is None or h == half) and (only is None or (ds, arm) in only):
                out.append((ds, main[ds], arm, h))
    return out


def parse_only(text):
    """'ds:arm,ds:arm' -> {(ds, arm)}; every pair must be a planned smoke run."""
    if not text:
        return None
    pairs = {tuple(x.split(':', 1)) for x in text.split(',') if x.strip()}
    known = {(ds, arm) for ds, _, arm, _ in plan()}
    bad = sorted(p for p in pairs if p not in known)
    if bad:
        raise SystemExit(f'!! not smoke runs: {bad}')
    return pairs


# ------------------------------------------------------------------ CP-10d 0038: failed runs, resubmission, merge
HALF_GPU = {'A': 'L40S', 'B': 'RTX6000'}
SMOKE_TIME = '16:00:00'
_JOB = re.compile(r'stage_c_smoke_(\d+)$')


def smoke_jobs(log_root='log'):
    """[(job id, folder)] of the smoke jobs under log_root, oldest first."""
    out = []
    for d in glob.glob(os.path.join(log_root, 'stage_c_smoke_*')):
        m = _JOB.search(d.rstrip('/'))
        if m and os.path.isdir(d):
            out.append((int(m.group(1)), d))
    return sorted(out)


def _rows(d):
    p = os.path.join(d, 'smoke.json')
    try:
        return json.load(open(p)) if os.path.exists(p) else []
    except json.JSONDecodeError:
        return []


def _exits(d):
    out = {}
    p = os.path.join(d, 'exit.tsv')
    if os.path.exists(p):
        for line in open(p):
            f = line.rstrip('\n').split('\t')
            if len(f) >= 4:
                out[(f[0], f[1])] = (int(f[2]), float(f[3]))
    return out


def status(log_root='log'):
    """{(ds, arm): (ok, reason, job)} over every smoke job: ok if any job's check passed it (smoke.json ok);
    otherwise the latest job's reason: its exit code in exit.tsv, its failed check, or never run."""
    st = {(ds, arm): (False, 'never run', None) for ds, _, arm, _ in plan()}
    for job, d in smoke_jobs(log_root):
        rows = {(r['dataset'], r['arm']): r for r in _rows(d)}
        for key, (code, _) in _exits(d).items():
            if key not in st or st[key][0]:
                continue
            r = rows.get(key)
            if r is not None and r.get('ok'):
                st[key] = (True, 'ok', job)
            elif code != 0:
                st[key] = (False, f'exit code {code} (job {job}, {d}/{key[0]}_{key[1]}.err)', job)
            else:
                st[key] = (False, f"check failed: {(r or {}).get('error', 'not in smoke.json')} (job {job})", job)
        for key, r in rows.items():          # a passed check counts even without an exit.tsv line
            if key in st and r.get('ok') and not st[key][0]:
                st[key] = (True, 'ok', job)
    return st


def resubmit_lines(st):
    """One line per half with failed runs: bash scripts/stage_c/submit_smoke_half.sh <half> <GPU> 16:00:00 <ds:arm,..>
    (each run keeps its half, so its device model)."""
    half = {(ds, arm): h for ds, _, arm, h in plan()}
    by = {}
    for key in sorted(st):
        if not st[key][0]:
            by.setdefault(half[key], []).append(f'{key[0]}:{key[1]}')
    return [f'bash scripts/stage_c/submit_smoke_half.sh {h} {HALF_GPU[h]} {SMOKE_TIME} {",".join(v)}'
            for h, v in sorted(by.items())]


def merge(log_root='log'):
    """One row per smoke run (all 94): the passed row of the latest job that passed it, else the latest row seen
    (ok False), else a 'never run' row. Each row gets smoke_job. make_submit.py / plan.py read only ok rows."""
    best = {}
    for job, d in smoke_jobs(log_root):
        for r in _rows(d):
            key = (r['dataset'], r['arm'])
            r = dict(r, smoke_job=job)
            if key not in best or r.get('ok') or not best[key].get('ok'):
                best[key] = r
    out = []
    for ds, setting, arm, _ in plan():
        out.append(best.get((ds, arm), dict(dataset=ds, setting=setting, arm=arm, ok=False, error='never run')))
    return out


def config_rel(ds, setting, arm):
    return f'experiments/stage_c_smoke/{ds}/{setting}/sc_{arm}.py'


def write(rounds=SMOKE_ROUNDS, check=False):
    """Write the wrapper configs (they are committed); check=True only compares and returns the differing paths."""
    n, diff = 0, []
    for ds, setting, arm, _ in plan():
        path = os.path.join(REPO, 'config', config_rel(ds, setting, arm))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        body = (f"# CP-10d 0034 smoke wrapper (scripts/stage_c/smoke.py): the real config, {rounds} rounds. NOT a result.\n"
                f"_base_ = ['../../../stage_c/{ds}/{setting}/sc_{arm}.yaml']\nround = {rounds}\n")
        if ds in mc.LLM:
            body += LLM_EVAL
        if check:
            if not os.path.exists(path) or open(path).read() != body:
                diff.append(path)
        else:
            with open(path, 'w') as f:
                f.write(body)
        n += 1
    return diff if check else n


_ORIG_T = re.compile(r't\s+(\d+): train_loss = [^,]+, norm = [^,]+, (test_acc|test_macro_f1) = ([0-9.]+)')


def _find(ds, setting, arm, tag, log_root):
    """The run directory of (ds, setting, arm) with FEDPRISM_RUN_TAG = tag: <...>/sc_<arm>_<ts>/prism_<tag> for the
    fedprism-family engines, <...>/sc_<arm>_<ts>_<tag> for the original engine (main.py appends the tag)."""
    stem = re.escape(f'/experiments/stage_c_smoke/{ds}/{setting}/sc_{arm}') + r'_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d'
    pr, orr = re.compile(stem + '/prism_' + re.escape(tag) + '$'), re.compile(stem + '_' + re.escape(tag) + '$')
    prism, orig = [], []
    for root, dirs, _ in os.walk(os.path.join(log_root, ds)):
        for dd in dirs:
            p = os.path.join(root, dd)
            if pr.search(p):
                prism.append(p)
            elif orr.search(p):
                orig.append(p)
    if prism:
        return sorted(prism)[-1], 'prism'
    if orig:
        return sorted(orig)[-1], 'original'
    return None, None


def check_one(ds, setting, arm, tag, log_root='log', rounds=SMOKE_ROUNDS, wall=None):
    d, kind = _find(ds, setting, arm, tag, log_root)
    row = dict(dataset=ds, setting=setting, arm=arm, run_dir=d, ok=False)
    if d is None:
        row['error'] = 'no run directory'
        return row
    if kind == 'prism':
        def jl(n):
            p = os.path.join(d, n)
            return [json.loads(x) for x in open(p) if x.strip()] if os.path.exists(p) else []
        n_r = rounds
        rounds, ev = jl('rounds.jsonl'), jl('eval.jsonl')
        accs = [e.get('test_acc') for e in ev]
        secs = [r.get('times_s', {}).get('round') for r in rounds]
        man = os.path.join(d, 'run_manifest.json')
        gpu = None
        if os.path.exists(man):
            m = json.load(open(man))
            gpu = (m.get('env') or {}).get('gpu') if isinstance(m.get('env'), dict) else m.get('gpu')
        secs = [x for x in secs if x is not None]
        llm = ds in mc.LLM
        tested = [a for a in accs if a is not None]
        row.update(rounds=len(rounds), evals=len(ev), last_metric=accs[-1] if accs else None,
                   metric=(ev[-1].get('metric') if ev else None) or 'accuracy', s_per_round=secs, gpu=gpu,
                   pack_n=(m.get('pack_n') if os.path.exists(man) else None))
        if secs:
            row['s_round_full'] = secs[-1] if llm else sorted(secs)[len(secs) // 2]
            row['s_round_source'] = 'last round (full test)' if llm else 'median of rounds'
        good = (len(rounds) == n_r and len(ev) == n_r and bool(accs) and accs[-1] is not None and
                all(math.isfinite(a) and 0 <= a <= 1 for a in tested) and (llm or len(tested) == n_r))
    else:
        lines = open(os.path.join(d, 'exp_log.txt')).read().splitlines() if os.path.exists(
            os.path.join(d, 'exp_log.txt')) else []
        ts = [(int(m.group(1)), float(m.group(3))) for m in map(_ORIG_T.search, lines) if m]
        row.update(rounds=len(ts), evals=len(ts), last_metric=ts[-1][1] if ts else None,
                   metric='macro_f1' if any('test_macro_f1' in x for x in lines) else 'accuracy', s_per_round=[])
        good = [t for t, _ in ts] == list(range(rounds)) and all(0 <= a <= 1 for _, a in ts)
        if wall is not None:
            row['s_round_full'] = wall / rounds
            row['s_round_source'] = 'wall / rounds (includes loading)'
    row['ok'] = bool(good)
    if not good:
        row['error'] = 'incomplete or invalid metric'
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['plan', 'write', 'check', 'failed', 'merge'])
    ap.add_argument('--only', help='ds:arm,ds:arm: only these runs (plan, check)')
    ap.add_argument('--write', help='failed: write the resubmit lines to this file')
    ap.add_argument('--out', help='merge: output file (default <log-root>/stage_c_smoke_merged.json)')
    ap.add_argument('--half', choices=['A', 'B'])
    ap.add_argument('--datasets')
    ap.add_argument('--tag')
    ap.add_argument('--json')
    ap.add_argument('--check', action='store_true', help='write: only compare the committed wrappers')
    ap.add_argument('--log-root', default='log')
    ap.add_argument('--exit', help='exit.tsv of the job (dataset, arm, code, seconds): wall times')
    a = ap.parse_args(argv)
    dsl = a.datasets.split(',') if a.datasets else None
    only = parse_only(a.only)
    if a.cmd == 'failed':
        st = status(a.log_root)
        bad = sorted(k for k, v in st.items() if not v[0])
        print(f'== {len(smoke_jobs(a.log_root))} smoke job(s); {len(st) - len(bad)} of {len(st)} runs passed; '
              f'{len(bad)} to resubmit')
        for k in bad:
            print(f'   {k[0]} {k[1]}: {st[k][1]}')
        lines = resubmit_lines(st)
        if a.write:
            with open(a.write, 'w') as f:
                f.write(''.join(x + '\n' for x in lines))
            print(f'== wrote {len(lines)} line(s) to {a.write}')
        print('\n'.join(lines))
        return 0
    if a.cmd == 'merge':
        rows = merge(a.log_root)
        out = a.out or os.path.join(a.log_root, 'stage_c_smoke_merged.json')
        with open(out, 'w') as f:
            json.dump(rows, f, indent=1)
        ok = sum(1 for r in rows if r.get('ok'))
        print(f'== {out}: {ok} of {len(rows)} smoke runs measured (ok)')
        for r in rows:
            if not r.get('ok'):
                print(f"   not ok: {r['dataset']} {r['arm']}: {r.get('error', '')}")
        return 0 if ok == len(rows) else 1
    if a.cmd == 'plan':
        for ds, setting, arm, h in plan(a.half, dsl, only):
            print(ds, setting, arm, config_rel(ds, setting, arm))
        return 0
    if a.cmd == 'write':
        if a.check:
            diff = write(check=True)
            print('OK smoke configs' if not diff else 'DIFFER: ' + ' '.join(diff))
            return 1 if diff else 0
        print(f'wrote {write()} smoke configs under {SMOKE_DIR}')
        return 0
    if not a.tag:
        ap.error('check needs --tag')
    walls = {}
    if a.exit and os.path.exists(a.exit):
        for line in open(a.exit):
            f = line.split('\t')
            if len(f) >= 4:
                walls[(f[0], f[1])] = float(f[3])
    rows = [check_one(ds, s, arm, f'{a.tag}_{arm}', a.log_root, wall=walls.get((ds, arm)))
            for ds, s, arm, _ in plan(a.half, dsl, only)]
    print('| dataset | arm | ok | rounds | metric | last | s per round (with eval) | note |')
    print('|---|---|---|---|---|---|---|---|')
    for r in rows:
        med = '' if r.get('s_round_full') is None else f"{r['s_round_full']:.1f} ({r['s_round_source']})"
        last = r.get('last_metric')
        print(f"| {r['dataset']} | {r['arm']} | {'yes' if r['ok'] else 'NO'} | {r.get('rounds', 0)} | "
              f"{r.get('metric', '')} | {'' if last is None else f'{last:.4f}'} | {med} | {r.get('error', '')} |")
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(rows, f, indent=1)
    bad = [r for r in rows if not r['ok']]
    print('== SMOKE PASS' if not bad else f'== SMOKE FAIL ({len(bad)} runs)')
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
