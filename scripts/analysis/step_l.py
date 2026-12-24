"""Step L: fair local-lr tuning on development seeds (CP-10d 0052, docs/SWEEP_D.md amendment 2026-12-24).
Reads log/ only (CPU, seconds); submits nothing.

  python scripts/analysis/step_l.py configs [--check]          # write / check the step-L configs
  python scripts/analysis/step_l.py report log/                 # per (setting, arm): pooled validation score per lr
  (record: python scripts/analysis/pipeline_0052.py stepl-record log/, which writes docs/STEP_L_RECORD.json)
  (submit: python scripts/analysis/pipeline_0052.py stepl-submit, which checks the GPU profile first)
  python scripts/analysis/step_l.py hours log/ --smoke <merged smoke.json>    # runs, packed jobs, GPU-hours
  python scripts/analysis/step_l.py propose --smoke <merged smoke.json>       # LEDGAR / NI / Dolly: rule and cost

Grid: local_lr in GRID = {0.01, 0.02, 0.04, 0.08} on seeds 0-2. Every arm of PLAN gets every lr; PLAN and SETTINGS are
plain dicts, so an arm or a dataset is added by one entry. Extension (Yasmeen, 2026-12-24): when an arm's choice is the
largest lr run so far, the next lr (x2: 0.16, then 0.32) is added for that (setting, arm) and run on the same seeds;
it stops at the first choice below the largest lr (a diverged lr is never chosen, so divergence stops it) and at
GRID_MAX. plan_runs(runs) therefore depends on the results; the pipeline (pipeline_0052.py stepl-submit) writes only
runs that were never written before. Arms (cand_0052.STEP_L_ARMS): FedHera M2, FedHera + PRISM, the four baselines
and the four new candidate families, on both settings.
  main     CIFAR-100, pat-10, RoC 6:3:1, 100 rounds, validation hold-out 5000 (the CP-10 development setting, the
           Stage D main setting's config with round 100, prism_val_holdout 5000, prism_eval_schedule sparse)
  dn_main  DomainNet-121, pat-15 one domain, RoC 6:3:1, 100 rounds, validation hold-out 2420 (20 per class), the
           Stage D main setting's config with the same three keys changed
Score of a run: mean validation accuracy of its last 10 rounds (select_cp10.last10). A run DIVERGES if a round's
training loss is not finite, if it collapses (select_cp10.collapsed_rounds: one predicted class after round 2), or
if its score is below DIVERGE_SCORE. Rule (pre-registered): per (setting, arm), among the lrs with no diverged seed,
the best pooled score over the 3 seeds; every lr within TIE (0.5 points) of it ties, and the smallest tied lr is
chosen. A choice at the grid's largest lr is flagged EDGE (the grid would need extending by a dated amendment).
Existing runs with the same config name are used as they are (CIFAR main: fedhera_m2 and fedhera_prismagg_m2 at lr
0.01 from CP-10 / B4, fedhera_m2 at 0.02 from sweep D wave 1); nothing is re-run.
"""
import argparse
import datetime
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
CONF = REPO / 'config' / 'experiments' / 'fedprism_cp10'
RECORD = Path(os.environ.get('STEP_L_RECORD') or (REPO / 'docs' / 'STEP_L_RECORD.json'))
GRID = [0.01, 0.02, 0.04, 0.08]
GRID_EXT = [0.16, 0.32]    # added one at a time while the choice is the largest lr run
GRID_MAX = 0.32
FULL_GRID = GRID + GRID_EXT
DEFAULT_LR = 0.01          # every arm's current lr on both settings
SEEDS = [0, 1, 2]
TIE = 0.005                # 0.5 points
DIVERGE_SCORE = 0.05       # CIFAR-100 chance 1%, DomainNet-121 chance 0.8%
ROUNDS = 100
SETTINGS = {
    'main': {'dataset': 'cifar100', 'stage_c': 'cifar100/pat10_roc631', 'holdout': 5000},
    'dn_main': {'dataset': 'domainnet121', 'stage_c': 'domainnet121/pat15d1_roc631', 'holdout': 2420},
}
import cand_0052 as CA  # noqa: E402
PLAN = {'main': list(CA.STEP_L_ARMS), 'dn_main': list(CA.STEP_L_ARMS)}
PACK_CAP = 3               # runs per RTX6000 job (amendment 2026-12-24); the L40S keeps aoraki_gpu_nodes.conf MAX_PACK
PACK_TOTAL_GB = 85.0
TIME_FACTOR = 2.0          # time limit = 2 x expected (Yasmeen: times from wave 1 x 2)
PACK_SLOWDOWN = {1: 1.0, 2: 1.0, 3: 1.5}   # measured run times are from 2-arm packs; a 3-arm pack is assumed 1.5x


_TAG = {0.005: '005', 0.01: '01', 0.02: '02', 0.04: '04', 0.08: '08', 0.16: '16', 0.32: '32'}


def name(arm, lr):
    """Config / result name, as sweep D: the arm at its default lr, else arm_lr<tag> (fedhera_m2_lr02)."""
    return arm if lr == DEFAULT_LR else f'{arm}_lr{_TAG[lr]}'


def grids(runs=None):
    """{(setting, arm): [lrs]}: GRID, extended by GRID_EXT one lr at a time while the rule's choice on the complete
    grid so far is its largest lr (see the module doc)."""
    out = {}
    for s, arms in PLAN.items():
        for a in arms:
            g = list(GRID)
            while runs is not None and max(g) < GRID_MAX:
                cells = _cells(runs, s, a, g)[0]
                if any(c['pooled'] is None for c in cells.values()):
                    break
                lr, _ = choose(cells, final=False)
                if lr != max(g):
                    break
                g.append(FULL_GRID[FULL_GRID.index(max(g)) + 1])
            out[(s, a)] = g
    return out


def plan_runs(runs=None):
    g = grids(runs)
    return [(s, a, lr, k) for s, arms in PLAN.items() for a in arms for lr in g[(s, a)] for k in SEEDS]


def _sweep_d_files():
    import sweep_d
    return set(sweep_d.tree())


def tree():
    """{relative path under config/experiments/fedprism_cp10: text}; files of the CP-10 / sweep-D trees are used as
    they are and not written here."""
    files, existing = {}, _sweep_d_files()
    for s, arms in PLAN.items():
        st = SETTINGS[s]
        for a in arms:
            base = f'cp10_{a}.yaml'
            d = CA.definition(a)
            if d is not None:   # a new candidate: its base arm's development config plus exactly its flags
                files[f'{s}/{base}'] = (f"_base_ : ['./cp10_{d[0]}.yaml']\n# CP-10d 0052 candidate {a} "
                                        f"(scripts/analysis/cand_0052.py): {d[0]} plus these flags.\n"
                                        + CA.yaml_flags(d[1]))
            elif not (CONF / s / base).exists() or (s, base) in _OWN:
                files[f'{s}/{base}'] = (
                    f"_base_ : ['../../stage_c/{st['stage_c']}/sc_{a}.yaml']\n"
                    f"# CP-10d 0052 step L (docs/SWEEP_D.md): the Stage D main-setting config of {a} as a development run:\n"
                    f"# {ROUNDS} rounds, validation hold-out {st['holdout']}, test only every 5th and last 10 rounds.\n"
                    f"round: {ROUNDS}\nprism_val_holdout: {st['holdout']}\nprism_eval_schedule: sparse\n")
            for lr in FULL_GRID:
                n = f'cp10_{name(a, lr)}.yaml'
                if lr == DEFAULT_LR or (s == 'main' and n in existing):
                    continue
                files[f'{s}/{n}'] = (f"_base_ : ['./{base}']\n# CP-10d 0052 step L: only the local lr changes.\n"
                                     f'local_lr: {lr}\n')
    return files


# the base files step L owns (written by it); the others (CP-10 main fedhera arms) exist and are never rewritten
_OWN = {('main', f'cp10_{a}.yaml') for a in CA.BASELINES} | \
    {('dn_main', f'cp10_{a}.yaml') for a in PLAN['dn_main'] if CA.definition(a) is None}


def configs(check=False):
    bad = []
    for rel, txt in sorted(tree().items()):
        p = CONF / rel
        if check:
            if not p.exists() or p.read_text() != txt:
                bad.append(rel)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt)
    for s, arms in PLAN.items():
        for a in arms:
            for lr in FULL_GRID:
                if not (CONF / s / f'cp10_{name(a, lr)}.yaml').exists() and not check:
                    bad.append(f'{s}/cp10_{name(a, lr)}.yaml (missing)')
    if bad:
        print('MISMATCH: ' + ', '.join(bad))
        return 1
    print(f'OK {len(tree())} step-L configs written / checked under {CONF.relative_to(REPO)}; '
          f'{len(plan_runs())} planned runs')
    return 0


# ------------------------------------------------------------------------------------------------- scores and rule
def run_score(r):
    """(score, diverged reasons) of one complete run."""
    from select_cp10 import collapsed_rounds, last10
    why = []
    v = last10(r['ev'], 'val_acc')
    if any(not math.isfinite(float(x.get('train_loss', 0.0) if x.get('train_loss') is not None else 0.0))
           for x in r.get('rounds') or []):
        why.append('non-finite training loss')
    c = collapsed_rounds(r['ev'])
    if c:
        why.append(f'collapse (rounds {c[:3]}{"..." if len(c) > 3 else ""})')
    if v is not None and v < DIVERGE_SCORE:
        why.append(f'score {v:.4f} < {DIVERGE_SCORE}')
    return v, why


def _cells(runs, s, a, lrs, seeds=None, run_name=None):
    """{lr: {'per_seed', 'pooled', 'diverged'}}, problems, for one (setting, arm) over lrs."""
    seeds = SEEDS if seeds is None else seeds
    run_name = run_name or name
    cells, prob = {}, []
    for lr in lrs:
        c = cells.setdefault(lr, {'per_seed': {}, 'pooled': None, 'diverged': []})
        for k in seeds:
            n = run_name(a, lr)
            r = runs.get((s, n, k))
            if r is None:
                prob.append(f'MISSING {s}/{n}/seed {k}')
                continue
            if not r['complete']:
                prob.append(f'INCOMPLETE {s}/{n}/seed {k} ({r["n_rounds"]}/{r["expected_rounds"]})')
                continue
            v, why = run_score(r)
            if v is None:
                prob.append(f'NO VAL {s}/{n}/seed {k}')
                continue
            c['per_seed'][k] = v
            c['diverged'] += [f'seed {k}: {w}' for w in why]
        if len(c['per_seed']) == len(seeds):
            c['pooled'] = float(np.mean([c['per_seed'][k] for k in seeds]))
    return cells, prob


def table(runs):
    """{(setting, arm): {lr: {'per_seed': {k: score}, 'pooled': x or None, 'diverged': [..]}}}, problems [..]."""
    out, prob = {}, []
    for (s, a), g in grids(runs).items():
        out[(s, a)], p = _cells(runs, s, a, g)
        prob += p
    for s in PLAN:   # one device model per (setting, seed) group
        for k in SEEDS:
            ms = {runs[(s, name(a, lr), k)]['model'] for a in PLAN[s] for lr in FULL_GRID if (s, name(a, lr), k) in runs}
            if len(ms) > 1:
                prob.append(f'{s} seed {k}: runs on several device models {sorted(ms)}')
    return out, prob


def choose(cells, final=True):
    """The pre-registered rule on one (setting, arm): (lr, flags) or (None, flags) if every lr diverged. final: the
    EDGE flag when the choice is GRID_MAX (the extension cannot go further)."""
    ok = {lr: c['pooled'] for lr, c in cells.items() if c['pooled'] is not None and not c['diverged']}
    flags = [f'lr {lr} DIVERGED ({"; ".join(c["diverged"])})' for lr, c in sorted(cells.items()) if c['diverged']]
    if not ok:
        return None, flags + ['every lr diverged']
    best = max(ok.values())
    lr = min(x for x, v in ok.items() if v >= best - TIE)
    if final and lr == GRID_MAX:
        flags.append(f'EDGE: chosen lr {lr} is GRID_MAX, the end of the extension (amendment 2026-12-24)')
    elif final and lr == max(cells):
        flags.append(f'EDGE: chosen lr {lr} is the largest lr run')
    return lr, flags


def report(runs, out=print):
    tab, prob = table(runs)
    out('== Step L (docs/SWEEP_D.md amendment 2026-12-24): local lr on development seeds '
        + ','.join(map(str, SEEDS)) + '; score = mean validation accuracy of the last 10 rounds')
    choice = {}
    for (s, a), cells in tab.items():
        out(f'\n-- {s} ({SETTINGS[s]["dataset"]}), {a}')
        out('  lr       ' + ' '.join(f'  s{k}  ' for k in SEEDS) + '  pooled  diverged')
        for lr in sorted(cells):
            c = cells[lr]
            per = ' '.join('  -   ' if k not in c['per_seed'] else f'{c["per_seed"][k]:.4f}' for k in SEEDS)
            pooled = '   -  ' if c['pooled'] is None else f"{c['pooled']:.4f}"
            out(f'  {lr:<7g}  {per}  {pooled}  ' + ('; '.join(c['diverged']) or 'no'))
        if all(c['pooled'] is not None for c in cells.values()):
            lr, flags = choose(cells)
            choice[(s, a)] = (lr, flags)
            out(f'  -> chosen lr: {lr}' + (f'  [{"; ".join(flags)}]' if flags else ''))
        else:
            out('  -> WITHHELD (every lr on every seed must be complete)')
    if prob:
        out('\nproblems:')
        for p in prob:
            out('  ' + p)
    return tab, choice, prob


def record(runs, out=print):
    if RECORD.exists():
        out(f'!! {RECORD} exists: step L is recorded once (delete it only by a dated amendment)')
        return 2
    tab, choice, prob = report(runs, out)
    if prob or len(choice) != len(tab):
        out('!! not recorded: step L is incomplete or has problems (above)')
        return 3
    rec = {'status': 'final', 'grid': GRID, 'seeds': SEEDS, 'tie': TIE, 'diverge_score': DIVERGE_SCORE,
           'rule': 'best pooled validation score among non-diverged lrs; ties within TIE -> the smallest lr',
           'recorded': datetime.datetime.now().astimezone().isoformat(timespec='seconds'), 'settings': {}}
    for (s, a), cells in tab.items():
        lr, flags = choice[(s, a)]
        rec['settings'].setdefault(s, {'dataset': SETTINGS[s]['dataset'], 'arms': {}})['arms'][a] = {
            'lr': lr, 'flags': flags,
            'pooled': {str(x): c['pooled'] for x, c in cells.items()},
            'per_seed': {str(x): {str(k): v for k, v in c['per_seed'].items()} for x, c in cells.items()}}
    RECORD.write_text(json.dumps(rec, indent=1) + '\n')
    out(f'wrote {RECORD}')
    return 0


def read_record(path=None):
    """The step-L record, or None if missing or not final."""
    p = Path(path or RECORD)
    if not p.exists():
        return None
    rec = json.loads(p.read_text())
    return rec if rec.get('status') == 'final' else None


def tuned_lrs(rec=None):
    """{(dataset, arm): lr} from the record (None: no record)."""
    rec = rec if rec is not None else read_record()
    if rec is None:
        return None
    return {(v['dataset'], a): d['lr'] for v in rec['settings'].values() for a, d in v['arms'].items()
            if d['lr'] is not None}


# ------------------------------------------------------------------------------------------------- submit and hours
def _smoke_peaks_secs(smoke):
    sys.path.insert(0, str(REPO / 'scripts' / 'stage_d'))
    import plan as P
    pk = P.peaks([smoke]) if smoke else {}
    meas = P.measurements([smoke]) if smoke else {}
    return pk, meas, P


def base_arm(n):
    """The arm whose measured time / peak a run uses: the run name without its lr tag, a new candidate its base arm
    (same model and client work; the profile stage bounds the extra time at 1.10x), the combination its server base."""
    a = n.split('_lr')[0]
    d = CA.definition(a)
    if d is None and a == CA.COMBO:
        return 'fedhera_prismagg_m2'
    return d[0] if d is not None else a


def arm_hours(runs, s, a, meas, settings_of=None):
    """Expected hours of one run of `a` on setting s (ROUNDS rounds): the mean measured wall time of complete runs of
    the same arm at any lr on this setting (sum of rounds.jsonl times_s.round), else the Stage C smoke's seconds per
    round on the dataset's main setting x ROUNDS (any device model). None if neither exists (no estimates)."""
    v = [sum((x.get('times_s') or {}).get('round', 0.0) for x in r['rounds']) / 3600.0
         for (s_, a_, _), r in runs.items() if s_ == s and r['complete'] and r.get('rounds')
         and base_arm(a_) == a]
    if v:
        return float(np.mean(v)), 'measured dev runs'
    key = (settings_of or SETTINGS)[s]['stage_c']
    sm = [sec for (k, arm_, _), (sec, _) in meas.items() if k == key and arm_ == a]
    if sm:
        return max(sm) * (settings_of or SETTINGS)[s].get('rounds', ROUNDS) / 3600.0, 'smoke s/round x rounds'
    return None, 'UNMEASURED'


def jobs(runs, smoke=None, written=(), need_runs=None, settings_of=None):
    """Packed jobs of the runs still needed: [{setting, seed, gpu, arms, expected_h, time, per_arm_gb}], problems.
    written: (setting, run name, seed) already written to a submit file (pipeline_0052.py's ledger), never repeated.
    need_runs: [(setting, run name, seed)] to place instead of step L's plan (the later stages use this packer)."""
    from cp10_runs import is_paired
    from gpu_of_group import models
    pk, meas, P = _smoke_peaks_secs(smoke)
    out, prob = [], []
    written = set(tuple(x) for x in written)
    if need_runs is None:
        need_runs = [(s, name(a, lr), k) for s, a, lr, k in plan_runs(runs)]
    groups = defaultdict(list)
    for s, n, k in need_runs:
        if (s, n, k) in written or ((s, n, k) in runs and runs[(s, n, k)]['complete'] and is_paired(runs[(s, n, k)])):
            continue
        if n not in groups[(s, k)]:
            groups[(s, k)].append(n)
    for (s, k), need in sorted(groups.items()):
        if True:
            m = models(runs, s, k)
            if len(m) > 1:
                prob.append(f'({s}, seed {k}) already has runs on {m}: resolve before submitting')
                continue
            gpu = m[0] if m else 'RTX6000'     # groups not yet run: RTX6000 first (amendment 2026-12-24)
            base = base_arm   # noqa: E731
            ds = (settings_of or SETTINGS)[s]['dataset']
            peaks = {n: pk.get((ds, base(n))) for n in need}
            cap = PACK_CAP if gpu == 'RTX6000' else P.max_pack().get(gpu, 1)
            if any(v is None for v in peaks.values()) and ds != 'cifar100':
                prob.append(f'{s} seed {k}: no measured peak for {sorted(n for n, v in peaks.items() if v is None)} '
                            '(pass --smoke with the merged smoke file)')
                continue
            cur = []
            for n in need + [None]:
                g = peaks.get(n) if n else None
                g = 18.5 if g is None else g     # CIFAR without a smoke peak: the CP-10 per-arm guard (18.5 GB)
                if n is None or (cur and (len(cur) >= cap or sum(peaks.get(x) or 18.5 for x in cur) + g > PACK_TOTAL_GB)):
                    if cur:
                        hs = [arm_hours(runs, s, base(x), meas, settings_of) for x in cur]
                        if any(h is None for h, _ in hs):
                            prob.append(f'{s} seed {k}: UNMEASURED time for {[x for x, (h, _) in zip(cur, hs) if h is None]}')
                        else:
                            exp = max(h for h, _ in hs) * PACK_SLOWDOWN[len(cur)]
                            lim = min(168.0, max(1.0, TIME_FACTOR * exp))
                            out.append(dict(setting=s, seed=k, gpu=gpu, arms=list(cur), expected_h=exp, limit_h=lim,
                                            time=P.hms(lim), sources=sorted({src for _, src in hs}),
                                            per_arm_gb=max(peaks.get(x) or 18.5 for x in cur)))
                    cur = []
                if n is not None:
                    cur.append(n)
    return out, prob


def submit_lines(js):
    qidx = defaultdict(int)
    lines = []
    for j in js:
        # PER_ARM_GB is the largest measured peak of the job's arms, so submit_cp10.sh's guard packs them together
        lines.append(f"bash scripts/sbatch/submit_cp10.sh GPU={j['gpu']} SETTING={j['setting']} SEED={j['seed']} "
                     f"ARMS={':'.join(j['arms'])} TIME={j['time']} PACK=1 PER_ARM_GB={j['per_arm_gb']:.1f} "
                     f"QOS_INDEX={qidx[j['gpu']]}")
        qidx[j['gpu']] += 1
    return lines


def hours(runs, smoke, out=print):
    js, prob = jobs(runs, smoke)
    for p in prob:
        out('!! ' + p)
    n = sum(len(j['arms']) for j in js)
    by = defaultdict(lambda: [0, 0, 0.0, 0.0])
    for j in js:
        b = by[(j['setting'], j['gpu'])]
        b[0] += 1
        b[1] += len(j['arms'])
        b[2] += j['expected_h']
        b[3] += j['limit_h']
    out(f'step L: {len(plan_runs(runs))} planned runs so far (grid extensions included), {n} to write in {len(js)} packed jobs')
    for (s, g), (nj, nr, e, r) in sorted(by.items()):
        out(f'  {s} on {g}: {nj} jobs, {nr} runs, expected {e:.1f} GPU-h, reserved {r:.1f} GPU-h')
    out(f'  total: expected {sum(j["expected_h"] for j in js):.1f} GPU-h, reserved {sum(j["limit_h"] for j in js):.1f} GPU-h'
        f'; time sources: {", ".join(sorted({x for j in js for x in j["sources"]})) or "-"}')
    return js, prob


# ------------------------------------------------------------------------------------------------- LLM / LEDGAR proposal
PROPOSE = {   # dataset: (main setting, a-priori lr, grid factors, rounds of the short horizon, of the full run)
    'ledgar': ('ledgar/pat10_roc631', 0.0005, (0.5, 1.0, 2.0), 100, 500),
    'natural_instruction': ('natural_instruction/pat15_roc631', 0.0003, (0.5, 1.0, 2.0), 25, 25),
    'dolly15k': ('dolly15k/pat1_roc631', 0.0003, (0.5, 1.0, 2.0), 25, 25),
}
PROPOSE_ARMS = ('fedhera_m2', 'fedhera_prismagg_m2')


def propose(smoke, out=print):
    """Not submitted. Two cheap rules for LEDGAR / NI / Dolly and their GPU cost from the smoke's s/round."""
    _, meas, _ = _smoke_peaks_secs(smoke)
    out('== proposal (NOT submitted; needs a dated amendment and, for a validation score, a hold-out for these datasets)')
    out('rule A, short-horizon grid: lr in {0.5, 1, 2} x the a-priori lr, the method and FedHera M2 only, main setting, '
        'seeds 0-2; LEDGAR 100 of 500 rounds, NI / Dolly their full 25 rounds; same choice rule as step L.')
    tot = 0.0
    for ds, (key, lr0, fac, rs, _) in PROPOSE.items():
        h = []
        for a in PROPOSE_ARMS:
            sec = [v for (k, a_, _), (v, _) in meas.items() if k == key and a_ == a]
            h.append(max(sec) * rs / 3600.0 if sec else None)
        n = len(PROPOSE_ARMS) * len(fac) * len(SEEDS)
        if None in h:
            out(f'  {ds}: {n} runs (lrs {", ".join(f"{f * lr0:g}" for f in fac)}); GPU-h n/a (no smoke time)')
            continue
        gh = float(np.mean(h)) * n
        tot += gh
        out(f'  {ds}: {n} runs (lrs {", ".join(f"{f * lr0:g}" for f in fac)}), {rs} rounds each: about {gh:.1f} '
            'GPU-h expected (smoke s/round x rounds, 1 run per GPU)')
    out(f'  rule A total: {tot:.1f} GPU-h expected (x2 reserved)')
    out('rule B, lr transfer (no runs): each method keeps its a-priori lr on LEDGAR / NI / Dolly multiplied by its own '
        'step-L ratio (tuned / 0.01) on CIFAR-100 and DomainNet-121 when both ratios agree, else the a-priori lr. Cost '
        '0 GPU-h; untested assumption that the optimum scales with the default across model families.')
    return tot


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['configs', 'report', 'record', 'submit', 'hours', 'propose'])
    ap.add_argument('paths', nargs='*')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--smoke')
    a = ap.parse_args(argv)
    if a.cmd == 'configs':
        return configs(a.check)
    if a.cmd == 'propose':
        propose(a.smoke)
        return 0
    from cp10_runs import load_runs
    runs = load_runs(a.paths, verbose=False) if a.paths else {}
    if a.cmd == 'report':
        report(runs)
        return 0
    if a.cmd == 'record':
        return record(runs)
    if a.cmd == 'submit':
        print('!! step L is submitted through the pipeline, which checks the GPU profile first and keeps a ledger of '
              'written runs: python scripts/analysis/pipeline_0052.py stepl-submit log/ --smoke <merged smoke.json>')
        return 2
    hours(runs, a.smoke)
    return 0


if __name__ == '__main__':
    sys.exit(main())
