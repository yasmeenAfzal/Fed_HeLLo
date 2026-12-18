"""Plan CP-10 submissions: exact GPU device model per (setting, seed) group, packing, time limits, GPU hours.

Usage:
  python scripts/analysis/plan_cp10_hours.py --groups main:0,1,2 budget_3_6_12:0,1,2 \
      --arms fedprism:fedprism_s1:fedprism_s2:fedprism_nokalman:fedprism_nokalman_step055 [--pack] [--measured log/]
  # after selection: re-run what is missing, incomplete or NOT PAIRED (pre-0007c), e.g. the baselines:
  python scripts/analysis/plan_cp10_hours.py --groups main:0,1,2 budget_3_6_12:0,1,2 --rerun-baselines \
      --chosen <arm chosen by select_cp10.py> --pack --measured log/

- Device model = exact CUDA device name: L40, L40S, RTX6000 (RTX PRO 6000). aoraki_gpu_L40 holds L40 and L40S,
  so the partition is not enough; submit_cp10.sh pins the model (scripts/sbatch/aoraki_gpu_nodes.conf).
- A group keeps the model of its existing 0007c+ (paired) runs; older runs do not pin it. Groups without such runs
  alternate over --models (default L40S, RTX6000). A group is never split across models.
- With --pack, at most MAX_PACK arms per job (conf file; 2 on every model: memory guard on L40/L40S, measured
  throughput on RTX, where 4 packed gave ~1.3x the single-arm throughput).
- Time limit per job = 1.3 x (first round + (rounds - 1) x median later round), from runs on the same model with
  the same number of packed processes; else the single-arm measurement x the pack size (flagged); else 03:00:00
  (flagged).
- --only-missing (implied by --rerun-baselines) keeps only arms whose run in that group is missing, incomplete or
  NOT PAIRED. --rerun-baselines sets the arms to fedhello, fedhello_fedavgm_m05, fedhello_fedavgm_m09 (+ --chosen).
- CP-10d 0028: --per-arm measures each arm separately (pooled over settings, keyed by device model and pack size)
  and --proxy NEW=MEASURED uses a measured arm for one without runs (flagged); --factor (default 1.3) and
  --min-hours (default 0) set the limit = max(factor x projection, min-hours). Stage B1/B1b (docs/PRISM_R.md):
  --factor 1.5 --min-hours 4 --per-arm.
All times are planning projections from logs, not results.
"""
import argparse
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import FEDPRISM, is_paired, load_runs  # noqa: E402

PER_ARM_GB = 18.5
CONF = Path(__file__).resolve().parents[1] / 'sbatch' / 'aoraki_gpu_nodes.conf'
BASELINES = ['fedhello', 'fedhello_fedavgm_m05', 'fedhello_fedavgm_m09']


def read_conf(path=CONF):
    """{model: (mem_mib, max_pack)} from scripts/sbatch/aoraki_gpu_nodes.conf."""
    out = {}
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if f and not f[0].startswith('#') and len(f) >= 5:
            out[f[0]] = (int(f[3]), int(f[4]))
    return out


def rounds_of(setting):
    try:
        from mmengine.config import Config
        return int(Config.fromfile(f'config/experiments/fedprism_cp10/{setting}/setting.yaml').get('round', 100))
    except Exception:
        return 500 if setting == 'r500' else 30 if setting.startswith('diag') else 100


def measure(runs):
    """{(model, pack n): (first-round s, median later-round s, n runs)}"""
    acc = defaultdict(lambda: ([], []))
    for r in runs.values():
        rt = [x['times_s']['round'] for x in r['rounds'] if 'times_s' in x]
        if r['model'] == '?' or len(rt) < 3:
            continue
        n = int(r['man'].get('pack_n') or 1)
        acc[(r['model'], n)][0].append(rt[0])
        acc[(r['model'], n)][1].extend(rt[1:])
    return {k: (max(v[0]), statistics.median(v[1]), len(v[0])) for k, v in acc.items()}


def measure_arm(runs):
    """{(arm, model, pack n): (first-round s, median later-round s, n runs)} (CP-10d 0028)."""
    acc = defaultdict(lambda: ([], []))
    for (s, a, k), r in runs.items():
        rt = [x['times_s']['round'] for x in r['rounds'] if 'times_s' in x]
        if r['model'] == '?' or len(rt) < 3:
            continue
        n = int(r['man'].get('pack_n') or 1)
        acc[(a, r['model'], n)][0].append(rt[0])
        acc[(a, r['model'], n)][1].extend(rt[1:])
    return {k: (max(v[0]), statistics.median(v[1]), len(v[0])) for k, v in acc.items()}


def fmt(h):
    h = max(1, math.ceil(h))
    return f'{h // 24}-{h % 24:02d}:00:00' if h >= 24 else f'{h:02d}:00:00'


def plan(runs, groups, arms, pack, models, conf, only_missing=False, out=print, base_suffix=None, factor=1.3,
         min_hours=0.0, per_arm=False, proxy=None):
    meas = measure(runs)
    marm = measure_arm(runs) if per_arm else {}
    proxy = proxy or {}
    canon = {'fedprism': FEDPRISM}
    out('== measured per-round times (s), by device model and packed processes')
    for (g, n), (r0, rm, k) in sorted(meas.items()):
        out(f'  {g:8s} pack {n}: first round {r0:7.1f}, later rounds median {rm:6.1f}  ({k} runs)')
    existing = defaultdict(set)
    for (s, _, k), r in runs.items():
        if r['model'] != '?' and is_paired(r):
            existing[(s, k)].add(r['model'])
    turn, total, cmds = 0, 0.0, []
    out('\n== plan (projection, not a result)')
    for s, k in groups:
        R = rounds_of(s)
        todo = arms
        if only_missing:
            todo = []
            for x in arms:
                r = runs.get((s, FEDPRISM if x == 'fedprism' else x, k))   # config fedprism = S2 since 0010
                why = 'missing' if r is None else 'NOT PAIRED' if not is_paired(r) else \
                    'incomplete' if not r['complete'] else None
                if why:
                    todo.append(x)
                    out(f'  re-run ({s}, seed {k}) {x}: {why}')
        if not todo:
            continue
        if len(existing[(s, k)]) > 1:
            out(f'  !! ({s}, seed {k}) already has paired runs on several models: {sorted(existing[(s, k)])}; '
                f'resolve first (re-run the minority arms on the majority model)')
            continue
        base = s[:-len(base_suffix)] if base_suffix and s.endswith(base_suffix) else None
        if existing[(s, k)]:
            g, why = next(iter(existing[(s, k)])), 'existing paired runs'
        elif base is not None and len(existing[(base, k)]) == 1:
            g, why = next(iter(existing[(base, k)])), f'model of ({base}, seed {k}), paired across regimes'
        elif base is not None:
            out(f'  !! ({s}, seed {k}): base group ({base}, seed {k}) has models {sorted(existing[(base, k)])}; '
                'need exactly one to pair the regimes; skipped')
            continue
        else:
            g, why = models[turn % len(models)], 'alternating'
            turn += 1
        mem, maxpack = conf[g]
        maxn = max(1, min(maxpack, int(0.9 * mem // (PER_ARM_GB * 1024)))) if pack else 1
        chunks = [todo[i:i + maxn] for i in range(0, len(todo), maxn)] if pack else [todo]
        for ch in chunks:
            n = len(ch) if pack else 1
            est = []
            for x in ch if per_arm else []:
                src = canon.get(proxy.get(x, x), proxy.get(x, x))
                tag = f'{x} from {proxy[x]} (proxy)' if x in proxy else x
                packed = sorted(m for (a2, g2, m) in marm if a2 == src and g2 == g and m > n)
                if (src, g, n) in marm:
                    r0, rm, _ = marm[(src, g, n)]
                    est.append(((r0 + (R - 1) * rm) / 3600, f'{tag}: measured'))
                elif (src, g, 1) in marm:
                    r0, rm, _ = marm[(src, g, 1)]
                    est.append((n * (r0 + (R - 1) * rm) / 3600, f'{tag}: single-arm x {n}'))
                elif packed:   # only packed runs measured: their per-round time is an upper bound for fewer processes
                    r0, rm, _ = marm[(src, g, packed[-1])]
                    est.append(((r0 + (R - 1) * rm) / 3600, f'{tag}: pack-{packed[-1]} measurement (conservative)'))
                else:
                    est.append((None, f'{tag}: no per-arm measurement on {g}'))
            if est and all(h is not None for h, _ in est):
                hours = max(h for h, _ in est)
                note = 'per arm, slowest: ' + '; '.join(t for _, t in est)
            elif (g, n) in meas:
                r0, rm, _ = meas[(g, n)]
                hours, note = (r0 + (R - 1) * rm) / 3600, 'measured'
            elif (g, 1) in meas:
                r0, rm, _ = meas[(g, 1)]
                hours, note = n * (r0 + (R - 1) * rm) / 3600, f'single-arm x {n} (conservative)'
            else:
                hours, note = 3.0, 'NO MEASUREMENT: default 03:00:00'
            if est and not all(h is not None for h, _ in est):
                note += ' [' + '; '.join(t for h, t in est if h is None) + ': pooled measurement used]'
            limit = fmt(max(3.0, min_hours)) if note.startswith('NO MEASUREMENT') else fmt(max(factor * hours, min_hours))
            gpu_h = hours if pack else hours * len(ch)
            total += gpu_h
            out(f'  ({s}, seed {k}) -> {g} ({why}); arms {":".join(ch)}; {R} rounds; '
                f'projected {hours:.2f} h wall, {gpu_h:.2f} GPU h; time limit {limit} [{note}]')
            cmds.append(f'GPU={g} SETTING={s} SEED={k} ARMS={":".join(ch)} TIME={limit}'
                        + (' PACK=1' if pack else '') + ' scripts/sbatch/submit_cp10.sh')
    out(f'\n  TOTAL projected {total:.1f} GPU h')
    by_model = defaultdict(int)
    for c in cmds:
        by_model[c.split()[0][4:]] += 1
    out('  jobs per device model: ' + ', '.join(f'{m} {k}' for m, k in sorted(by_model.items())))
    out('\n== commands')
    for c in cmds:
        out(c)
    return cmds


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument('--groups', nargs='+', required=True, help='setting:seed,seed,...')
    ap.add_argument('--arms', default=None, help='colon-separated arm names')
    ap.add_argument('--pack', action='store_true')
    ap.add_argument('--measured', nargs='*', default=['log/'])
    ap.add_argument('--models', default='L40S:RTX6000', help='alternation order for groups without paired runs')
    ap.add_argument('--only-missing', action='store_true')
    ap.add_argument('--rerun-baselines', action='store_true')
    ap.add_argument('--chosen', default=None, help='arm chosen by select_cp10.py (added with --rerun-baselines)')
    ap.add_argument('--factor', type=float, default=1.3, help='time limit = factor x projection (CP-10d 0028)')
    ap.add_argument('--min-hours', type=float, default=0.0, help='minimum time limit in hours (CP-10d 0028)')
    ap.add_argument('--per-arm', action='store_true', help='measure each arm separately (CP-10d 0028)')
    ap.add_argument('--proxy', nargs='*', default=[], metavar='NEW=MEASURED',
                    help='use the measured times of MEASURED for NEW (flagged in the plan)')
    ap.add_argument('--model-of-base', default=None, metavar='SUFFIX',
                    help='for settings <base><SUFFIX> without runs, use the device model of (<base>, seed) '
                         '(e.g. _headagg: pairs the head regimes on the same model)')
    a = ap.parse_args()
    if a.rerun_baselines:
        arms = BASELINES + ([a.chosen] if a.chosen else [])
        a.only_missing = True
    elif a.arms:
        arms = a.arms.split(':')
    else:
        ap.error('give --arms or --rerun-baselines')
    runs = load_runs(a.measured, verbose=False) if a.measured else {}
    groups = [(g.split(':')[0], int(k)) for g in a.groups for k in g.split(':')[1].split(',')]
    plan(runs, groups, arms, a.pack, a.models.split(':'), read_conf(), a.only_missing, base_suffix=a.model_of_base,
         factor=a.factor, min_hours=a.min_hours, per_arm=a.per_arm, proxy=dict(p.split('=', 1) for p in a.proxy))


if __name__ == '__main__':
    main()
