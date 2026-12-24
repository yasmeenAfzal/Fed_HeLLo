"""Write the Stage D submit file(s) (CP-10d 0036, rules of 0037): every line
  bash scripts/stage_d/submit_job.sh <GPU> <TIME> <job> <seed> <configs> <arms>
in the planner's order: cheapest datasets first (reserved GPU-hours), within a dataset P, S2, S1, S3; groups
(dataset, setting, seed) run on ONE device model each (CP-10d 0042: chosen by memory and balanced, see below).
TIME = max(4 h, 2 x measured smoke seconds per round x rounds), capped at 7 days. The smoke measures each (dataset,
arm) on the dataset's main setting; other settings of that dataset use it (flagged 'proxy: main'); S3 uses the CIFAR
CP-10 confirmation runs (--runs log/). Incomplete runs are never used. An unmeasured job stops the whole file.
Prints: the number of jobs; GPU-hours (expected = measured, reserved = limits) per dataset and per device model; the
expected wall-clock time with 8 concurrent jobs per QOS (each model has its own QOS; jobs start in file order).
CP-10d 0051: each device model may use several QOS (scripts/sbatch/aoraki_qos.conf, MODEL QOS MAX_JOBS on|off, in fill
order); its concurrency is the sum of its `on` QOS limits (RTX6000: rtx6000_unlimited 8 + rtx6000_advanced 4; L40S:
gpu_advanced 8; gpu_unlimited off until its limit is known). Every line gets its QOS as the 7th argument: per device
model, a round-robin over its `on` QOS in proportion to MaxJobsPU (8 : 4 = 2 : 1) in file order; the wall-clock runs
each QOS's jobs on its own slots and takes the latest end.
With a per-user submit limit N (--max-submit N, from `sacctmgr show assoc user=$USER format=MaxSubmitJobs,...`):
waves scripts/stage_d/submit_wave_01.sh, ... of at most N lines each, cheapest datasets first; submit a wave when the
previous one has left the queue.
Refuses unless B4 is final and docs/STAGE_D.md / registry.py match their frozen hashes.
CP-10d 0042 (docs/STAGE_D.md, amendment 2026-12-23): groups go to the L40S or the RTX PRO 6000 by measured memory and
are balanced to minimise the expected wall-clock (plan.balance); prints GPU-hours per device model and per block,
the expected wall-clock per QOS and overall, every job that uses a proxy time; refuses (exit 5) if the overall
expected wall-clock exceeds 14 days (plan.MAX_WALL_DAYS) and prints what would need cutting: per (block, dataset)
the runs, GPU-hours and the overall wall-clock without it, and the smallest cut in the order S5, S4, S3, S1, S2 (largest
segment first within a block) that reaches 14 days. P is never proposed for cutting. It chooses nothing for you.
CP-10d 0044 (amendment 2026-12-23b): opt-in block S5 (ablations of the method on the FedHera client side); its jobs,
runs and GPU-hours are printed on their own either way; --include-s5 submits it. S5 is first in the cut order.

CP-10d 0049 (sweep D, docs/SWEEP_D.md): --sweep-safe writes scripts/stage_d/submit_safe.sh with ONLY the jobs whose
configs no sweep-D outcome can change, and scripts/stage_d/sweep_pins.json (the device model of every (dataset,
setting, seed) group of the full plan, the safe runs with their resolved-config hashes, the next job id). Held: every
run of the method arm (fedhera_prismagg_m2), all of S5 (its reference is the method), every FedHera-family arm
(config method 'fedhera') on CIFAR-100 (lr may become lr_F), and any FedHera-D arm (fedhera_d_beta > 0). Prints jobs,
runs, GPU-hours and wall-clock of the safe part and of the held part (as configured now). --sweep-held, later,
writes scripts/stage_d/submit_held.sh: every run of the then-current plan not in the safe list, on the pinned models;
it refuses if a safe run's config has changed since.
CP-10d 0051: --sweep-safe writes its files whatever the full plan's wall-clock (printed, with the cut table when over 14
days); the 14-day refusal applies to --sweep-held and the full submit only.

  python scripts/stage_d/make_submit.py --smoke log/stage_c_smoke_*/smoke.json --runs log/ [--max-submit N]
      [--include-s4] [--include-s5] [--sweep-safe | --sweep-held]
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry as R  # noqa: E402
import plan as P  # noqa: E402

OUT_DIR = os.environ.get('STAGE_D_SUBMIT_DIR') or os.path.join(R.REPO, 'scripts', 'stage_d')   # env: tests only
OUT = os.path.join(OUT_DIR, 'submit_all.sh')
SMOKE_OUT = (os.path.join(OUT_DIR, 'smoke_submit_all.sh') if os.environ.get('STAGE_D_SUBMIT_DIR')
             else os.path.join(R.REPO, 'scripts', 'stage_c', 'smoke_submit_all.sh'))
SAFE_OUT = os.path.join(OUT_DIR, 'submit_safe.sh')       # CP-10d 0049
HELD_OUT = os.path.join(OUT_DIR, 'submit_held.sh')
PINS = os.path.join(OUT_DIR, 'sweep_pins.json')
METHOD_ARM = 'fedhera_prismagg_m2'                          # the arm an ADOPTED sweep-D amendment changes
SMOKE_LINES = ('bash scripts/stage_c/submit_smoke_half.sh A L40S 16:00:00\n'
               'bash scripts/stage_c/submit_smoke_half.sh B RTX6000 16:00:00\n')


def qos_of():
    out = {}
    for line in open(os.path.join(R.REPO, 'scripts', 'sbatch', 'aoraki_gpu_nodes.conf')):
        f = line.split()
        if f and not line.startswith('#'):
            out[f[0]] = f[2]
    return out


def line_of(i, j):
    """CP-10d 0051: the QOS (plan.assign_qos) is the 7th argument when set."""
    return (f"bash scripts/stage_d/submit_job.sh {j['gpu']} {j['time']} {i} {j['seed']} "
            f"{':'.join(j['configs'])} {':'.join(j['arms'])}" + (f" {j['qos']}" if j.get('qos') else '') + '\n')


def wall_clock(jobs, key='expected_h', slots=None):
    """Hours until the last job of each device model ends, its `on` QOS in parallel (scripts/sbatch/aoraki_qos.conf,
    CP-10d 0051), jobs started in file order."""
    return P.wall_clock(jobs, key, slots)


def existing_pins():
    """CP-10d 0051: {(dataset, setting_key, seed): model} from scripts/stage_d/sweep_pins.json, if it exists."""
    if not os.path.exists(PINS):
        return {}
    return {(ds, key, int(seed)): g for ds, key, seed, g in json.load(open(PINS))['pins']}


def pack_report(jobs, pk, out=print):
    """CP-10d 0051: per (dataset, device model, runs per job): jobs, packed GPU-hours and the per-job peak (the sum of
    the measured peaks of the job's arms; the max over the jobs)."""
    by = defaultdict(lambda: [0, 0.0, 0.0, 0.0, False])
    for j in jobs:
        b = by[(j['dataset'], j['gpu'], len(j['runs']))]
        peaks = [pk.get((j['dataset'], R.timing_arm(a))) for a in j['arms']]
        b[0] += 1
        b[1] += j['expected_h'] or 0.0
        b[2] += j['limit_h'] or 0.0
        if None in peaks:
            b[4] = True
        else:
            b[3] = max(b[3], sum(peaks))
    out(f'\npacked jobs (RTX6000: n x max peak <= {P.RTX_PACK_TOTAL_GB:g} GB, caps '
        + ', '.join(f'{d} {c}' for d, c in sorted(P.RTX_PACK_CAP.items())) + '):')
    out('| dataset | device | runs per job | jobs | packed expected GPU-h | packed reserved GPU-h | per-job peak GB (max) |')
    out('|---|---|---|---|---|---|---|')
    for (ds, g, n), (k, e, r, pkg, miss) in sorted(by.items()):
        out(f'| {ds} | {g} | {n} | {k} | {e:.1f} | {r:.1f} | {pkg:.1f}{" (some unmeasured)" if miss else ""} |')


def qos_report(jobs, name='', out=print):
    """CP-10d 0051: the QOS of every model (slots) and how many jobs of the file each QOS gets."""
    pools = P.qos_slots()
    n = defaultdict(int)
    for j in jobs:
        n[(j['gpu'], j.get('qos'))] += 1
    for m in sorted({j['gpu'] for j in jobs}):
        out(f'  {name}QOS on {m} (round-robin by MaxJobsPU; {P.model_slots(m, pools)} concurrent): '
            + ', '.join(f'{q} max {k}: {n[(m, q)]} jobs' for q, k in pools.get(m, [])))


def overall_days(jobs):
    w = wall_clock(jobs)
    return max(w.values()) / 24.0 if w else 0.0


def proxy_report(jobs, out=print):
    """CP-10d 0042: every job with a proxy time (the arm's main-setting measurement, scaled by clients per round)."""
    rows = [(j['dataset'], j['setting_key'], j['seed'], j['gpu'], a, src) for j in jobs
            for a, src in zip(j['arms'], j['sources']) if 'proxy: main' in src]
    out(f'\nproxy times (main-setting measurement x clients/round, x the job rounds): {len(rows)} runs in '
        f'{len({r[:4] for r in rows})} jobs')
    by = defaultdict(list)
    for ds, key, seed, g, a, src in rows:
        by[(ds, key, g, src.split(' (')[0])].append((seed, a))
    for (ds, key, g, kind), v in sorted(by.items()):
        out(f'  {key} on {g}: {kind}: {len(v)} runs (arms {", ".join(sorted({a for _, a in v}))}; '
            f'seeds {", ".join(str(x) for x in sorted({s_ for s_, _ in v}))})')


CUT_ORDER = ('S5', 'S4', 'S3', 'S1', 'S2')   # never P; the opt-in blocks first
PREFER_FIRST = (('S2', 'natural_instruction'), ('S2', 'dolly15k'))   # CP-10d 0049: printed alternative only


def cut_report(build_fn, jobs, out=print):
    """CP-10d 0042: what would need cutting to reach MAX_WALL_DAYS. build_fn(exclude) -> jobs."""
    seg = defaultdict(lambda: [0, 0.0])
    for j in jobs:
        for b in j['blocks']:
            seg[(b, j['dataset'])][0] += len([r for r in j['runs'] if r['block'] == b])
            seg[(b, j['dataset'])][1] += (j['expected_h'] or 0.0) * sum(1 for r in j['runs'] if r['block'] == b) \
                / len(j['runs'])
    out(f'\nwhat would need cutting (target <= {P.MAX_WALL_DAYS:g} days expected wall-clock; nothing is cut here):')
    out('| block | dataset | runs | expected GPU-h | overall wall-clock without it (days) |')
    out('|---|---|---|---|---|')
    for k in sorted(seg, key=lambda k: (('P', 'S1', 'S2', 'S3', 'S4', 'S5').index(k[0]), -seg[k][1], k[1])):
        w = overall_days(build_fn({k}))
        out(f'| {k[0]} | {k[1]} | {seg[k][0]} | {seg[k][1]:.1f} | {w:.1f} |')
    cut, days = [], overall_days(jobs)
    for b in CUT_ORDER:
        for k in sorted((k for k in seg if k[0] == b), key=lambda k: -seg[k][1]):
            if days <= P.MAX_WALL_DAYS:
                break
            cut.append(k)
            days = overall_days(build_fn(set(cut)))
    if days <= P.MAX_WALL_DAYS:
        out(f'smallest cut in the order {", ".join(CUT_ORDER)} (largest first) reaching {days:.1f} days: '
            + ', '.join(f'{b} {d}' for b, d in cut))
    else:
        out(f'!! even without every S block the expected wall-clock is {days:.1f} days: P alone exceeds '
            f'{P.MAX_WALL_DAYS:g} days')
    # CP-10d 0049 (Yasmeen): the same search, but S2 on NI and Dolly-15k first (largest first), then the order above.
    # Printed only; a cut needs a dated amendment.
    pref = [k for k in PREFER_FIRST if k in seg]
    rest = [k for b in CUT_ORDER for k in sorted((k for k in seg if k[0] == b and k not in pref), key=lambda k: -seg[k][1])]
    cut2, days2 = [], overall_days(jobs)
    for k in sorted(pref, key=lambda k: -seg[k][1]) + rest:
        if days2 <= P.MAX_WALL_DAYS:
            break
        cut2.append(k)
        days2 = overall_days(build_fn(set(cut2)))
    if days2 <= P.MAX_WALL_DAYS:
        out(f'cut preferring S2 on NI / Dolly-15k first, reaching {days2:.1f} days: '
            + ', '.join(f'{b} {d}' for b, d in cut2))
    return cut


def report(jobs, out=print):
    out(f'jobs: {len(jobs)} ({sum(len(j["runs"]) for j in jobs)} runs)')
    P.summary(jobs, out=out)
    flagged = defaultdict(int)
    for j in jobs:
        for s in j['sources']:
            if s != 'measured':
                flagged[s.split(' (')[0]] += 1
    if flagged:
        out('measurement sources other than the job\'s own (setting, arm, model): ' +
            ', '.join(f'{k}: {v} runs' for k, v in sorted(flagged.items())))
    capped = sum(1 for j in jobs if j.get('capped'))
    if capped:
        out(f'!! {capped} jobs need more than 2 x measured > 7 days: capped at 7 days (they may not finish)')
    we, wr = wall_clock(jobs, 'expected_h'), wall_clock(jobs, 'limit_h')
    for qos in sorted(we):
        out(f'wall-clock, {qos}: expected {we[qos]:.1f} h '
            f'({we[qos] / 24:.1f} days); if every job used its whole limit {wr[qos]:.1f} h ({wr[qos] / 24:.1f} days)')
    if we:
        out(f'wall-clock overall (device models and their QOS in parallel): expected {max(we.values()):.1f} h '
            f'({max(we.values()) / 24:.1f} days)' + (' (measured jobs only)' if any(j['expected_h'] is None
                                                                                   for j in jobs) else ''))


def memory_report(jobs, pk, out=print, phases=None):
    """CP-10d 0040: per dataset, the device pin, the measured peaks (latest smoke attempt) and the packs chosen."""
    mem = P.gpu_mem_gb()
    out(f'\nmemory packing ({P.PACK_MEM_FACTOR} x measured peak reserved GB; usable = GPU GB - {P.CONTEXT_GB}: '
        + ', '.join(f'{g} {mem[g] - P.CONTEXT_GB:.1f} GB' for g in P.GPUS) + ')')
    out('| dataset | devices | measured peak GB (min-max over arms; arms measured) | runs per job (jobs) |')
    out('|---|---|---|---|')
    for ds in sorted({j['dataset'] for j in jobs}):
        dj = [j for j in jobs if j['dataset'] == ds]
        arms = sorted({a for j in dj for a in j['arms']})
        got = [pk[(ds, a)] for a in arms if (ds, a) in pk]
        packs = defaultdict(int)
        for j in dj:
            packs[(j['gpu'], len(j['arms']))] += 1
        out(f"| {ds} | {'/'.join(sorted({j['gpu'] for j in dj}))}{' (pinned)' if dj[0].get('pinned') else ''} | "
            f"{(f'{min(got):.1f}-{max(got):.1f}' if got else '-')} ({len(got)}/{len(arms)}) | "
            + ', '.join(f'{g} x{n}: {c}' for (g, n), c in sorted(packs.items())) + ' |')
    if phases is not None:   # CP-10d 0042: per (dataset, arm) of LEDGAR / Dolly / NI: peak, phases, L40S fit
        usable = mem['L40S'] - P.CONTEXT_GB
        out(f'\nper-arm peaks (latest smoke attempt; fits the L40S if {P.PACK_MEM_FACTOR} x peak <= {usable:.1f} GB):')
        out('| dataset | arm | peak GB | train | eval | generate | teacher_forced | L40S |')
        out('|---|---|---|---|---|---|---|---|')
        for ds in ('ledgar', 'dolly15k', 'natural_instruction'):
            for a_ in sorted({a for j in jobs if j['dataset'] == ds for a in j['arms']}):
                g, ph = pk.get((ds, a_)), phases.get((ds, a_), {})
                f = lambda v: '-' if v is None else f'{v:.1f}'   # noqa: E731
                fit = 'no measurement' if g is None else ('yes' if P.PACK_MEM_FACTOR * g <= usable else 'no')
                out(f"| {ds} | {a_} | {f(g)} | {f(ph.get('train'))} | {f(ph.get('eval'))} | "
                    f"{f(ph.get('generate'))} | {f(ph.get('teacher_forced'))} | {fit} |")
    for ds, arm in (('ledgar', None), ('cifar100', 'fedplora')):
        sel = sorted((a, g) for (d, a), g in pk.items() if d == ds and (arm is None or a == arm))
        if sel:
            out(f'  {ds}{" " + arm if arm else ""}: measured peak ' + ', '.join(f'{a} {g:.1f} GB' for a, g in sel))
        else:
            out(f'  {ds}{" " + arm if arm else ""}: no measured peak yet (runs alone)')


def s4_report(s4, included, out=print):
    """CP-10d 0041: block S4 (opt-in) on its own: jobs, runs and GPU-hours, so the decision can be made first."""
    _opt_in_report('S4', 'PRISM as a plug-in', '--include-s4', 'times of the plain arms: same client work', s4,
                   included, out)


def s5_report(s5, included, out=print):
    """CP-10d 0044: block S5 (opt-in ablations of the method) on its own, as S4."""
    _opt_in_report('S5', 'ablations of the method, FedHera client side', '--include-s5',
                   'times of each arm\'s base arm (fedhera_prismagg_m2 or fedhera_m2): same client work', s5, included,
                   out)
    # CP-10d 0045: per arm, and what amendment 2026-12-23c added (new arms, seeds 13-14) over 0044's block (GPU-hours of
    # a packed job are shared equally by its runs)
    per, added = defaultdict(lambda: [0, 0.0, 0.0]), [0, 0.0, 0.0]
    for j in s5:
        for r in j['runs']:
            share = [1, (j['expected_h'] or 0.0) / len(j['runs']), (j['limit_h'] or 0.0) / len(j['runs'])]
            per[r['arm']] = [x + y for x, y in zip(per[r['arm']], share)]
            if r['arm'] not in R.S5_ARMS_0044 or r['seed'] not in R.S5_SEEDS_0044:
                added = [x + y for x, y in zip(added, share)]
    for arm, (n, e, r) in sorted(per.items()):
        out(f'  S5 arm {arm}: {n} runs, expected {e:.1f} / reserved {r:.1f} GPU-h')
    out(f'  S5 added by amendment 2026-12-23c (arms noshrink / renorm_only / exclude_only, seeds 13-14 of the 0044 '
        f'arms): {added[0]} runs, expected {added[1]:.1f} / reserved {added[2]:.1f} GPU-h')


def _opt_in_report(block, what, flag, timing, s4, included, out):
    exp = sum(j['expected_h'] or 0.0 for j in s4)
    res = sum(j['limit_h'] or 0.0 for j in s4)
    un = sum(1 for j in s4 if j['expected_h'] is None)
    by = defaultdict(lambda: [0, 0.0, 0.0])
    for j in s4:
        by[(j['dataset'], j['gpu'])][0] += len(j['runs'])
        by[(j['dataset'], j['gpu'])][1] += j['expected_h'] or 0.0
        by[(j['dataset'], j['gpu'])][2] += j['limit_h'] or 0.0
    out(f'block {block} ({what}, opt-in; {"INCLUDED" if included else "NOT included: " + flag}): '
        f'{len(s4)} jobs, {sum(len(j["runs"]) for j in s4)} runs, expected {exp:.1f} GPU-h, reserved {res:.1f} GPU-h'
        + (f', {un} unmeasured' if un else '') + f' ({timing})')
    for (ds, g), (n, e, r) in sorted(by.items()):
        out(f'  {block} {ds} on {g}: {n} runs, expected {e:.1f} / reserved {r:.1f} GPU-h')


def conversion_report(jobs, meas, out=print):
    """CP-10d 0041: the L40S / RTX6000 ratio and every (dataset, setting, arm, GPU) whose time was converted from the
    other device model. False if a job uses an unconverted other-model time (no ratio)."""
    ratio, n, pairs = P.gpu_ratio(meas)
    if ratio is None:
        out('\nGPU conversion: no (setting, arm) measured on both device models: no ratio')
    else:
        rs = [r for _, _, r in pairs]
        out(f'\nGPU conversion: s_round(L40S) / s_round(RTX6000) = {ratio:.3f} (median of {n} (setting, arm) pairs '
            f'measured on both models; range {min(rs):.3f}-{max(rs):.3f}); converted times then get the x'
            f'{P.R.TIME_FACTOR:g} margin')
    conv = defaultdict(set)
    bad = 0
    for j in jobs:
        for arm, src in zip(j['arms'], j['sources']):
            if 'converted from' in src:
                conv[(j['dataset'], j['gpu'])].add((j['setting_key'], arm))
            elif 'other GPU (' in src:
                bad += 1
    for (ds, g), v in sorted(conv.items()):
        arms = sorted({a for _, a in v})
        out(f'  converted to {g}: {ds}: {len(v)} (setting, arm) from the other model; arms: {", ".join(arms)}')
    return bad == 0


# ------------------------------------------------------------------------------------------ CP-10d 0049 sweep D
_CFG = {}


def resolved(config):
    """The resolved config of a registry run (config/<config>, _base_ chain followed) as a plain dict."""
    if config not in _CFG:
        from mmengine.config import Config
        _CFG[config] = Config.fromfile(os.path.join(R.REPO, 'config', config)).to_dict()
    return _CFG[config]


def config_hash(config):
    return hashlib.sha256(json.dumps(resolved(config), sort_keys=True, default=str).encode()).hexdigest()


def held_reason(run, winner):
    """Why an ADOPTED sweep-D amendment (docs/SWEEP_D.md) could change this run, or None if it cannot."""
    c = resolved(run['config'])
    if run['arm'] in (METHOD_ARM, winner):
        return 'the method arm'
    if run['block'] == 'S5':
        return 'S5 (its reference is the method)'
    if float(c.get('fedhera_d_beta') or 0.0) > 0:
        return 'FedHera-D'
    if run['dataset'] == 'cifar100' and c.get('method') == 'fedhera':
        return 'CIFAR-100 FedHera family (local_lr may become lr_F)'
    return None


def part_report(name, jobs, out=print):
    exp = sum(j['expected_h'] or 0.0 for j in jobs)
    res = sum(j['limit_h'] or 0.0 for j in jobs)
    out(f'{name}: {len(jobs)} jobs, {sum(len(j["runs"]) for j in jobs)} runs, expected {exp:.1f} GPU-h, '
        f'reserved {res:.1f} GPU-h')
    by = defaultdict(lambda: [0, 0, 0.0, 0.0])
    for j in jobs:
        b = by[(j['dataset'], j['gpu'])]
        b[0] += 1
        b[1] += len(j['runs'])
        b[2] += j['expected_h'] or 0.0
        b[3] += j['limit_h'] or 0.0
    for (ds, g), (n, r, e, l_) in sorted(by.items()):
        out(f'  {name} {ds} on {g}: {n} jobs, {r} runs, expected {e:.1f} / reserved {l_:.1f} GPU-h')
    we = wall_clock(jobs)
    for qos in sorted(we):
        out(f'  {name} wall-clock, {qos}: expected {we[qos]:.1f} h '
            f'({we[qos] / 24:.1f} days)')
    out(f'  {name} wall-clock overall: expected {max(we.values()) if we else 0.0:.1f} h '
        f'({(max(we.values()) if we else 0.0) / 24:.1f} days)')
    return exp, res


def sweep_safe(build_fn, jobs, winner, blocks, out=print):
    """Split the full plan `jobs` into the safe part (written) and the held part (reported); write the pins."""
    pins = {(j['dataset'], j['setting_key'], j['seed']): j['gpu'] for j in jobs}
    safe = build_fn(keep=lambda r: held_reason(r, winner) is None, pins=pins)
    held = build_fn(keep=lambda r: held_reason(r, winner) is not None, pins=pins)
    why = defaultdict(int)
    for j in held:
        for r in j['runs']:
            why[held_reason(r, winner)] += 1
    out('\n== sweep-safe split (docs/SWEEP_D.md; device model of every group pinned from the full plan)')
    part_report('SAFE', safe, out)
    part_report('HELD (as configured now; an ADOPTED amendment changes it)', held, out)
    out('  held runs by reason: ' + ', '.join(f'{k}: {v}' for k, v in sorted(why.items())))
    w = wall_clock(safe + held)
    out(f'  safe then held, in that order: expected overall wall-clock {max(w.values()) if w else 0.0:.1f} h '
        f'({(max(w.values()) if w else 0.0) / 24:.1f} days)')
    runs = sorted({(r['config'], r['seed']) for j in safe for r in j['runs']})
    json.dump({'winner': winner, 'blocks': list(blocks),
               'pins': [[ds, key, seed, g] for (ds, key, seed), g in sorted(pins.items())],
               'safe_runs': [[c, k, config_hash(c)] for c, k in runs], 'next_job_id': len(safe)},
              open(PINS, 'w'), indent=1)
    P.assign_qos(safe)
    qos_report(safe, 'SAFE ', out)
    open(SAFE_OUT, 'w').write(''.join(line_of(i, j) for i, j in enumerate(safe)))
    out(f'wrote {SAFE_OUT} ({len(safe)} lines) and {PINS} ({len(pins)} group pins, {len(runs)} safe runs)')
    return safe, held


def sweep_held(build_fn, winner, out=print):
    """The later submit: every run of the current plan not in the safe list, on the pinned device models."""
    if not os.path.exists(PINS):
        out(f'!! {PINS} not found: run --sweep-safe first (it records the group pins)')
        return None
    d = json.load(open(PINS))
    changed = [(c, k) for c, k, h in d['safe_runs'] if not os.path.exists(os.path.join(R.REPO, 'config', c))
               or config_hash(c) != h]
    if changed:
        out(f'!! {len(changed)} safe runs have a changed or missing config since --sweep-safe (e.g. {changed[:3]}): '
            'nothing written')
        return None
    safe = {(c, k) for c, k, _ in d['safe_runs']}
    pins = {(ds, key, seed): g for ds, key, seed, g in d['pins']}
    held = build_fn(keep=lambda r: (r['config'], r['seed']) not in safe, pins=pins)
    new = sorted({(j['dataset'], j['setting_key'], j['seed']) for j in held} - set(pins))
    if new:
        out(f'  {len(new)} groups have no pin (new since --sweep-safe): placed by the planner, e.g. {new[:3]}')
    part_report('HELD', held, out)
    first = int(d['next_job_id'])
    P.assign_qos(held)
    qos_report(held, 'HELD ', out)
    open(HELD_OUT, 'w').write(''.join(line_of(first + i, j) for i, j in enumerate(held)))
    out(f'wrote {HELD_OUT} ({len(held)} lines, job ids from {first})')
    return held


def unmeasured_report(un, meas, smoke, out=print):
    """CP-10d 0049: per unmeasured (dataset, timing arm): what the measurements and the latest smoke rows hold for it,
    so the reason is visible (no main-setting time, a failed smoke row, a row with no device model, ...)."""
    rows = P.smoke_rows(smoke)
    todo = sorted({(j['dataset'], R.timing_arm(a_)) for j in un for a_, s in zip(j['arms'], j['s_round']) if s is None})
    out(f'unmeasured (dataset, timed arm): {len(todo)}')
    for ds, arm in todo:
        have = sorted(f'{k}@{g}' for (k, a_, g) in meas if a_ == arm and k.startswith(ds + '/'))
        sm = [(s_, r.get('ok'), r.get('s_round_full') is not None, r.get('gpu') or r.get('peak_gpu'), r.get('error'))
              for (d, s_, a_), (_, _, rs) in rows.items() if d == ds and a_ == arm for r in rs]
        out(f'  {ds} {arm}: measured at {", ".join(have) or "nothing"}; smoke rows (setting, ok, has time, device, '
            f'error): {sm or "none"}')


def files_for(jobs, max_submit=None):
    lines = [line_of(i, j) for i, j in enumerate(jobs)]
    if not max_submit or max_submit >= len(lines):
        return {OUT: ''.join(lines)}
    return {os.path.join(OUT_DIR, f'submit_wave_{w + 1:02d}.sh'): ''.join(lines[i:i + max_submit])
            for w, i in enumerate(range(0, len(lines), max_submit))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--smoke', nargs='*', default=[])
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--no-proxy', action='store_true', help='do not use the main-setting smoke time for other settings')
    ap.add_argument('--max-submit', type=int, help='per-user submit limit: split into waves of at most N lines')
    ap.add_argument('--include-s4', action='store_true',
                    help='CP-10d 0041: also submit the opt-in block S4 (PRISM as a plug-in); its GPU-hours are printed '
                         'separately either way')
    ap.add_argument('--include-s5', action='store_true',
                    help='CP-10d 0044: also submit the opt-in block S5 (ablations of the method on the FedHera client '
                         'side); its GPU-hours are printed separately either way')
    ap.add_argument('--sweep-safe', action='store_true',
                    help='CP-10d 0049: write submit_safe.sh (only jobs no sweep-D outcome can change) and sweep_pins.json')
    ap.add_argument('--sweep-held', action='store_true',
                    help='CP-10d 0049: later, write submit_held.sh (the rest, on the pinned device models)')
    a = ap.parse_args(argv)
    if a.sweep_safe and a.sweep_held:
        print('!! --sweep-safe and --sweep-held are separate steps')
        return 2
    rec, why = R.read_b4()
    if rec is None:
        print(f'!! {why}')
        return 3
    # CP-10d 0052 (docs/STAGE_D.md amendment 2026-12-24c): Stage D runs only with the pipeline's records: the adopted
    # method, every arm at its recorded lr, S5 re-based (scripts/stage_d/tuned.py)
    import tuned as TU
    ok, why = TU.ready()
    if not ok:
        print(f'!! Stage D refused: {why}')
        return 3
    if a.sweep_safe or a.sweep_held:
        print('!! --sweep-safe / --sweep-held are superseded by the CP-10d 0052 records (amendment 2026-12-24c): '
              'every Stage D run now uses the recorded lrs; run make_submit.py without them')
        return 2
    trec = TU.record()
    TU.install(trec)
    tfiles = {}

    def rewrite(runs):
        new, files = TU.rewrite(runs, trec, rec['winner'])
        tfiles.update(files)
        TU.write(files)
        return new
    method = TU.method_def(trec)[0]
    smoke = [f for pat in a.smoke for f in glob.glob(pat)]
    pk = P.peaks(smoke)
    meas = P.measurements(smoke, a.runs)
    blocks = ('P', 'S1', 'S2', 'S3') + (('S4',) if a.include_s4 else ()) + (('S5',) if a.include_s5 else ())

    old_pins = existing_pins()   # CP-10d 0051: groups pinned by an earlier --sweep-safe keep their model

    def build_fn(exclude=(), keep=None, pins=None):
        return P.build(rec['winner'], meas, allow_proxy=not a.no_proxy, pk=pk, blocks=blocks, exclude=exclude,
                       keep=keep, pins={**old_pins, **(pins or {})} or None, rewrite=rewrite)
    if old_pins:
        print(f'{len(old_pins)} groups keep the device model pinned in {PINS}')
    jobs = build_fn()
    # CP-10d 0042: S4 is placed together with the other blocks (one build) when included, so its groups keep one model;
    # CP-10d 0044: the same for S5
    opt_all = jobs if (a.include_s4 and a.include_s5) else P.build(
        rec['winner'], meas, allow_proxy=not a.no_proxy, pk=pk, blocks=('P', 'S1', 'S2', 'S3', 'S4', 'S5'),
        rewrite=rewrite)
    s4_report([j for j in opt_all if j['blocks'] == ['S4']], a.include_s4)
    s5_report([j for j in opt_all if j['blocks'] == ['S5']], a.include_s5)
    report(jobs)
    memory_report(jobs, pk, phases=P.peak_phases(smoke))
    pack_report(jobs, pk)
    proxy_report(jobs)
    if not conversion_report(jobs, meas):
        print('!! some jobs use a time measured on the other device model, and no (setting, arm) was measured on both '
              'models, so it cannot be converted: no submit file written. Pass --runs log/ (CP-10 confirmation runs).')
        return 4
    un = [j for j in jobs if j['limit_h'] is None]
    if un:
        ex = sorted({(j['setting_key'], a_) for j in un for a_, s in zip(j['arms'], j['s_round']) if s is None})
        print(f'!! {len(un)} jobs have no measurement (e.g. {ex[:3]}): no submit file written. '
              'Run the smoke (bash scripts/stage_c/smoke_submit_all.sh) and pass --smoke / --runs.')
        unmeasured_report(un, meas, smoke)
        return 4
    days = overall_days(jobs)
    if a.sweep_safe:   # CP-10d 0051 (Yasmeen): the 14-day rule does not block the safe subset; it still holds for
        # --sweep-held and the full submit
        print(f'full plan: overall expected wall-clock {days:.1f} days '
              f'({"<=" if days <= P.MAX_WALL_DAYS else ">"} {P.MAX_WALL_DAYS:g} days; the 14-day refusal applies to '
              '--sweep-held and the full submit, not to --sweep-safe)')
        if days > P.MAX_WALL_DAYS:
            cut_report(build_fn, jobs)
        sweep_safe(build_fn, jobs, rec['winner'], blocks)
        return 0
    if days > P.MAX_WALL_DAYS:
        print(f'!! overall expected wall-clock {days:.1f} days > {P.MAX_WALL_DAYS:g} days: no submit file written')
        cut_report(build_fn, jobs)
        return 5
    print(f'overall expected wall-clock {days:.1f} days <= {P.MAX_WALL_DAYS:g} days')
    if a.sweep_held:
        return 0 if sweep_held(build_fn, rec['winner']) is not None else 6
    for old in glob.glob(os.path.join(OUT_DIR, 'submit_wave_*.sh')) + [OUT]:
        if os.path.exists(old):
            os.remove(old)
    P.assign_qos(jobs)
    qos_report(jobs)
    files = files_for(jobs, a.max_submit)
    for path, text in files.items():
        open(path, 'w').write(text)
        print(f'wrote {path} ({text.count(chr(10))} lines)')
    open(SMOKE_OUT, 'w').write(SMOKE_LINES)
    print(f'FedPRISM = {method} (CP-10d 0052 records; B4 winner {rec["winner"]}); {len(tfiles)} tuned configs under '
          f'config/{TU.TUNED_DIR}; {len(files)} file(s), cheapest datasets first')
    return 0


if __name__ == '__main__':
    sys.exit(main())
