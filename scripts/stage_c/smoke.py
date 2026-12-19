"""Stage C 3-round GPU smoke (CP-10d 0034): every arm of every dataset's MAIN setting (non-IID, RoC 6:3:1), 3 rounds,
through main.py and the real configs, to show that each (dataset, arm) starts, trains, aggregates, evaluates and logs
on the cluster's GPUs. Not an accuracy run: nothing from it is a result, and its runs are written under
config/experiments/stage_c_smoke/..., which the analysis loaders (scripts/analysis/cp10_runs.py) never match.

  python scripts/stage_c/smoke.py plan [--half A|B] [--datasets d1,d2]   # 'dataset arm' lines
  python scripts/stage_c/smoke.py write [--check]                        # wrapper configs (committed; --check compares)
  python scripts/stage_c/smoke.py check --tag smoke_<job> [--half A|B] [--datasets ...] [--json out.json]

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


def plan(half=None, datasets=None):
    main = mc.main_settings()
    out = []
    for ds in sorted(main):
        if datasets and ds not in datasets:
            continue
        arms = sorted(mc.arms(ds))
        for j, arm in enumerate(arms):
            h = 'A' if j % 2 == 0 else 'B'
            if half is None or h == half:
                out.append((ds, main[ds], arm, h))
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
    ap.add_argument('cmd', choices=['plan', 'write', 'check'])
    ap.add_argument('--half', choices=['A', 'B'])
    ap.add_argument('--datasets')
    ap.add_argument('--tag')
    ap.add_argument('--json')
    ap.add_argument('--check', action='store_true', help='write: only compare the committed wrappers')
    ap.add_argument('--log-root', default='log')
    ap.add_argument('--exit', help='exit.tsv of the job (dataset, arm, code, seconds): wall times')
    a = ap.parse_args(argv)
    dsl = a.datasets.split(',') if a.datasets else None
    if a.cmd == 'plan':
        for ds, setting, arm, h in plan(a.half, dsl):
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
            for ds, s, arm, _ in plan(a.half, dsl)]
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
