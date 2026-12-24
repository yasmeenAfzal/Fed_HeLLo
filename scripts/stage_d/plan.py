"""Stage D planner (CP-10d 0035, docs/STAGE_D.md): every pre-registered run (registry.py), packed into jobs of one
(dataset, setting, seed) group on ONE device model (groups alternate L40S / RTX PRO 6000 within each dataset), with
time limits from MEASURED seconds per round x rounds x 2 (at least 4 h, at most 7 days), and the GPU-hours
per dataset (cheapest first), per block and in total.

Measurements (never estimates): seconds of one round WITH every-round test evaluation, per (setting, arm, device model),
  --smoke log/stage_c_smoke_*/smoke.json    3-round smoke (scripts/stage_c/smoke.py check): s_round_full
  --runs log/                               any finished or running run with every-round test evaluation: median
                                            of rounds.jsonl times_s.round (CP-10 confirmation runs, Stage C runs);
                                            S3's staged_<s> also use confirm_<s> runs (identical configs)
Lookup for a job's arm: the same (setting, arm, device model); else the same (setting, arm) on the other device model
(flagged 'other GPU'); else, only with --allow-proxy, the same arm on the dataset's MAIN setting (flagged 'proxy:
main'). Anything else is UNMEASURED: it gets no time and no GPU-hours, the totals say how many jobs lack a
measurement, and --emit refuses (exit 4). Time limit = max(4 h, 2 x measured s/round x rounds), capped at 7 days
(CP-10d 0037). Incomplete runs are never used as measurements.

  python scripts/stage_d/plan.py --smoke log/stage_c_smoke_*/smoke.json --runs log/           # B4 must be recorded
  python scripts/stage_d/plan.py --winner fedprism_r32 --smoke ...                             # planning only
  python scripts/stage_d/plan.py --emit jobs.tsv ...                                           # for submit_stage_d.sh

CP-10d 0040 (docs/STAGE_D.md, amendment 2026-12-21), memory-based packing and device pins:
  * smoke measurements use only the LATEST smoke attempt of each (dataset, arm) (the merged file of
    scripts/stage_c/smoke.py merge, or the highest job id among several per-job smoke.json files);
  * per-arm memory = PACK_MEM_FACTOR (1.3) x the measured peak reserved GPU memory of that arm (smoke peak_gb, any
    device model, the dataset's main setting); a job packs n = min(MAX_PACK, floor(usable GB / max per-arm memory of
    its arms)) runs, usable GB = the conf's GPU_MEM_MIB / 1024 - CONTEXT_GB; NI / Dolly 1 per job; an arm without a
    measured peak runs alone (n = 1, flagged);
  * CP-10d 0041 (amendment 2026-12-22): LEDGAR one run per job whatever its measured peak (PIN_PACK);
  * CP-10d 0041 (amendment 2026-12-22): a time measured only on the other device model is converted with the
    measured L40S / RTX6000 ratio (gpu_ratio: median over every (setting, arm) measured on both models, e.g. the CIFAR
    CP-10 confirmation runs) before the x2 margin; make_submit.py prints the ratio and every converted arm, and refuses
    if a conversion is needed but no pair measured on both models exists;
  * device pins: LEDGAR runs on the RTX PRO 6000 only (PIN_GPU); any other dataset with an arm whose per-arm memory
    exceeds the L40S's usable memory is pinned the same way (printed). Every group still runs on ONE device model.

CP-10d 0042 (docs/STAGE_D.md, amendment 2026-12-23, compute budget, no results seen):
  * devices by memory, balanced: a (dataset, setting, seed) group may run on the L40S only if EVERY arm it runs has a
    measured peak with 1.3 x peak <= the L40S's usable memory (NI arms additionally need a measurement with per-phase
    peaks, i.e. from the 0042 code: REMEASURE_FOR_L40S); otherwise it runs on the RTX PRO 6000 (an unmeasured peak
    counts as not fitting). Among the groups that fit both, the models are chosen to minimise the overall expected
    wall-clock (balance(): largest groups first onto the model that finishes earlier, then single-group moves while
    the simulated wall-clock of the submit order drops). Each group still runs on ONE model. PIN_GPU is gone:
    LEDGAR follows the same rule (its measured peaks do not fit the L40S); PIN_PACK (LEDGAR 1 per GPU) stays.
  * proxy (allow_proxy, make_submit's default): an arm without a measurement on its own setting uses the same arm's
    main-setting measurement x (clients per round of the job's config / of the main config); the job's own rounds
    multiply it as for every job. Flagged 'proxy: main (<GPU>) x<f> clients/round'; make_submit.py lists them.

CP-10d 0051 (docs/STAGE_D.md, amendment 2026-12-24, capacity, no results seen; Yasmeen's capacity check: L40S 9 GPUs
all in use, RTX6000 32 GPUs with 25 in use by others):
  * RTX6000 first (RTX_FIRST): every (dataset, setting, seed) group runs on the RTX PRO 6000, except groups pinned by
    scripts/stage_d/sweep_pins.json (kept unchanged); one model per group as before.
  * packing on the RTX PRO 6000 by measured peak (pack_chunks): in arm order, a run joins the job while the job holds
    fewer than the cap (3 on CIFAR-100 / DomainNet-121, 2 on LEDGAR / NI / Dolly-15k) and the sum of the measured
    peaks stays <= 85 GB; an arm with no measured peak runs alone (replaces LEDGAR 1 per GPU and NI / Dolly 1 per job);
  * wall-clock: jobs of a model start in file order on the planned concurrency of aoraki_plan_slots.conf (RTX6000 8,
    L40S 3, conservative); submission spreads RTX6000 jobs 2 : 1 over the two QOS of aoraki_qos.conf.
"""
import argparse
import glob
import json
import math
import os
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import registry as R  # noqa: E402

sys.path.insert(0, os.path.join(R.REPO, 'scripts', 'analysis'))
GPUS = ['L40S', 'RTX6000']
PACK_MEM_FACTOR = 1.3          # Yasmeen, 2026-12-21: per-arm memory = 1.3 x measured peak
CONTEXT_GB = 1.0               # per GPU: CUDA context / driver, not counted in torch's reserved memory
PIN_GPU = {}                      # CP-10d 0042 (amendment 2026-12-23): devices by measured memory (was LEDGAR -> RTX6000)
PIN_PACK = {'ledgar': 1}          # CP-10d 0041 (docs/STAGE_D.md amendment 2026-12-22): LEDGAR one run per GPU
REMEASURE_FOR_L40S = ('natural_instruction',)   # CP-10d 0042 (Yasmeen): NI on the L40S only after a 0042 measurement
RTX_FIRST = True                  # CP-10d 0051 (Yasmeen, 2026-12-24): L40S 9 GPUs, all busy: new groups on RTX6000
MAX_WALL_DAYS = 14.0              # CP-10d 0042 (Yasmeen): make_submit refuses above 14 days expected wall-clock


def gpu_model(name):
    from cp10_runs import gpu_model as gm
    return gm(name)


def max_pack():
    out = {}
    for line in open(os.path.join(R.REPO, 'scripts', 'sbatch', 'aoraki_gpu_nodes.conf')):
        f = line.split()
        if f and not line.startswith('#') and f[0] in GPUS:
            out[f[0]] = int(f[4])
    return out


def gpu_mem_gb():
    out = {}
    for line in open(os.path.join(R.REPO, 'scripts', 'sbatch', 'aoraki_gpu_nodes.conf')):
        f = line.split()
        if f and not line.startswith('#') and f[0] in GPUS:
            out[f[0]] = int(f[3]) / 1024.0
    return out


def _job_of(f, r):
    import re
    if r.get('smoke_job') is not None:
        return int(r['smoke_job'])
    m = re.search(r'stage_c_smoke_(\d+)', f)
    return int(m.group(1)) if m else -1


def smoke_rows(smoke_files=()):
    """The latest attempt's row per (dataset, setting, arm) over the given smoke files (CP-10d 0040)."""
    best = {}
    for pat in smoke_files:
        for f in glob.glob(pat):
            for r in json.load(open(f)):
                key = (r['dataset'], r.get('setting'), r['arm'])
                job = _job_of(f, r)
                if key not in best or job > best[key][0]:
                    best[key] = (job, f, [r])
                elif job == best[key][0]:          # the same attempt (e.g. a file with one row per device model)
                    best[key][2].append(r)
    return best


def peaks(smoke_files=()):
    """{(dataset, arm): peak reserved GB} of the latest attempt, if it passed and logged its peak (largest over
    settings)."""
    out = {}
    for (ds, _, arm), (_, _, rows) in smoke_rows(smoke_files).items():
        for r in rows:
            if ds in REMEASURE_FOR_L40S and not r.get('peak_phases'):   # CP-10d 0042: before the 0042 memory fixes
                continue
            if r.get('ok') and r.get('peak_gb'):
                out[(ds, arm)] = max(out.get((ds, arm), 0.0), float(r['peak_gb']))
    return out


def peak_phases(smoke_files=()):
    """CP-10d 0042: {(dataset, arm): {phase: peak reserved GB}} from the latest attempt's STAGE_C_PEAK_MEM phases."""
    out = {}
    for (ds, _, arm), (_, _, rows) in smoke_rows(smoke_files).items():
        for r in rows:
            if r.get('ok') and r.get('peak_phases'):
                out[(ds, arm)] = {k: v.get('peak_reserved_gb') for k, v in r['peak_phases'].items()}
    return out


RTX_PACK_CAP = {'cifar100': 3, 'domainnet121': 3, 'ledgar': 2, 'natural_instruction': 2, 'dolly15k': 2}
RTX_PACK_TOTAL_GB = 85.0   # CP-10d 0051 (Yasmeen, 2026-12-24): runs per RTX6000 job: n x max measured peak <= 85 GB


def pack_for(ds, arms, model, pk, pack_conf, mem):
    """(runs per job, note) for the arms of one group on `model` (module doc).
    CP-10d 0051 (docs/STAGE_D.md amendment 2026-12-24): on the RTX PRO 6000, n = min(RTX_PACK_CAP[ds], floor(85 GB /
    max measured peak of the group's arms)) (CIFAR-100 / DomainNet up to 3, LEDGAR / NI / Dolly up to 2; the LEDGAR 1
    per GPU and NI / Dolly 1 per job rules are replaced); an arm without a measured peak runs alone. On the L40S as
    before (1.3 x peak, MAX_PACK)."""
    arms = [R.timing_arm(a) for a in arms]   # CP-10d 0042 / 0044: S4 and S5 arms use their timing arm's peak
    got = [pk[(ds, a)] for a in arms if (ds, a) in pk]
    if model == 'RTX6000' and ds in RTX_PACK_CAP:
        if len(got) < len(arms):
            return 1, 'memory unmeasured: 1 per job'
        n = max(1, min(RTX_PACK_CAP[ds], int(RTX_PACK_TOTAL_GB // max(got))))
        return n, f'peak {max(got):.1f} GB -> {n} per job (<= {RTX_PACK_TOTAL_GB:g} GB, cap {RTX_PACK_CAP[ds]})'
    if ds in R.mc.LLM:
        return R.PACK_LLM, 'LLM: 1 per job'
    if ds in PIN_PACK:
        return PIN_PACK[ds], f'{ds}: {PIN_PACK[ds]} per job (amendment 2026-12-22)'
    need = [PACK_MEM_FACTOR * g for g in got]
    if len(need) < len(arms):
        return 1, 'memory unmeasured: 1 per job'
    usable = mem[model] - CONTEXT_GB
    n = max(1, min(pack_conf.get(model, 1), int(usable // max(need))))
    return n, f'{PACK_MEM_FACTOR} x peak {max(need) / PACK_MEM_FACTOR:.1f} GB -> {n} per {usable:.1f} GB'


def device_pins(pk, mem):
    """{dataset: 'RTX6000'}: PIN_GPU plus every dataset with an arm whose per-arm memory exceeds the L40S."""
    pins = dict(PIN_GPU)
    for (ds, a), g in pk.items():
        if PACK_MEM_FACTOR * g > mem['L40S'] - CONTEXT_GB:
            pins.setdefault(ds, 'RTX6000')
    return pins


def fits_l40s(ds, arms, pk, mem):
    """CP-10d 0042: every arm has a measured peak and 1.3 x peak <= the L40S's usable memory."""
    usable = mem['L40S'] - CONTEXT_GB
    arms = [R.timing_arm(a) for a in arms]   # S4 / S5 arms: the timing arm's peak (same client work)
    return all((ds, a) in pk and PACK_MEM_FACTOR * pk[(ds, a)] <= usable for a in arms)


_CLIENTS = {}


def clients(rel):
    """Clients per round (num_selected_users) of a config (mmengine, as main.py reads it)."""
    if rel not in _CLIENTS:
        from mmengine.config import Config
        p = os.path.join(R.REPO, 'config', rel)
        _CLIENTS[rel] = int(Config.fromfile(p).num_selected_users) if os.path.exists(p) else None
    return _CLIENTS[rel]


def measurements(smoke_files=(), run_paths=()):
    """{(setting_key, config_arm, model): (seconds per round, source)}; several values -> their median. Smoke files:
    the latest attempt of each (dataset, arm) only (CP-10d 0040)."""
    vals = defaultdict(list)
    for _, (job, f, rows) in smoke_rows(smoke_files).items():
        for r in rows:
            if r.get('ok') and r.get('s_round_full'):
                # CP-10d 0049: original-engine rows carry no 'gpu' (no run manifest); their device is the one main.py's
                # STAGE_C_PEAK_MEM record names (peak_gpu). Without it they matched no device model and every job of
                # those arms was UNMEASURED.
                vals[(f"{r['dataset']}/{r['setting']}", r['arm'], gpu_model(r.get('gpu') or r.get('peak_gpu')))].append(
                    (float(r['s_round_full']), f'smoke {job}'))
    if run_paths:
        from cp10_runs import load_runs
        for (setting, arm, seed), r in load_runs(list(run_paths), verbose=False).items():
            if not r['complete']:          # CP-10d 0037: incomplete runs are never used
                continue
            if (r['man'].get('prism') or {}).get('prism_eval_schedule') != 'every':
                continue
            secs = [x.get('times_s', {}).get('round') for x in r['rounds']]
            secs = [s for s in secs if s is not None]
            if secs:
                vals[(setting, R.config_arm(arm), r['model'])].append((statistics.median(secs), f'run seed {seed}'))
    return {k: (statistics.median(s for s, _ in v), ', '.join(sorted({src for _, src in v}))) for k, v in vals.items()}


def gpu_ratio(meas):
    """CP-10d 0041: (ratio, n, pairs) with ratio = median over every (setting, arm) measured on BOTH device models of
    s_round(L40S) / s_round(RTX6000) (CP-10 confirmation runs, smoke); (None, 0, []) without such a pair."""
    pairs = sorted((k, arm, meas[(k, arm, 'L40S')][0] / meas[(k, arm, 'RTX6000')][0])
                   for (k, arm, g) in meas if g == 'L40S' and (k, arm, 'RTX6000') in meas
                   and meas[(k, arm, 'RTX6000')][0] > 0)
    if not pairs:
        return None, 0, []
    return statistics.median(r for _, _, r in pairs), len(pairs), pairs


def _convert(s, frm, to, ratio):
    """Seconds measured on `frm` expressed on `to` with ratio = L40S / RTX6000."""
    if frm == to:
        return s
    return s * ratio if to == 'L40S' else s / ratio


def lookup(meas, job_key, arm, model, ds, allow_proxy, ratio=None, config=None):
    if arm in R.S4_ARMS:   # CP-10d 0041: block S4 arms are timed by their plain arm (same client work; server-side only)
        s, src = lookup(meas, job_key, R.S4_ARMS[arm], model, ds, allow_proxy, ratio, config)
        return s, (f'plain arm {R.S4_ARMS[arm]}: {src}' if s is not None else src)
    if arm in R.S5_ARMS:   # CP-10d 0044: block S5 arms are timed by their base arm (same client work)
        base = R.timing_arm(arm)
        s, src = lookup(meas, job_key, base, model, ds, allow_proxy, ratio, config)
        return s, (f'base arm {base}: {src}' if s is not None else src)
    s, src = _lookup(meas, job_key, arm, model, ds, allow_proxy, ratio)
    if s is not None and src.startswith('proxy: main (') and config and ds in R.MAIN:
        # CP-10d 0042: scaled by clients per round (job config / main config); rounds multiply later
        c_job, c_main = clients(config), clients(R.stage_c_config(ds, R.MAIN[ds], arm))
        if c_job and c_main:
            f = c_job / c_main
            s, src = s * f, src.replace('proxy: main (', 'proxy: main x' + f'{f:.2f} clients/round (', 1)
    return s, src


def _lookup(meas, job_key, arm, model, ds, allow_proxy, ratio=None):
    """ratio (CP-10d 0041): L40S / RTX6000 seconds ratio (gpu_ratio); a time measured only on the other device model is
    converted with it ('converted from <GPU> x<factor>'). Without a ratio the raw time is returned, flagged
    'other GPU (<GPU>)', and make_submit.py refuses to write the submit file."""
    if ratio is not None:
        s, src = _lookup(meas, job_key, arm, model, ds, allow_proxy)
        if s is not None and ('other GPU (' in src or (src.startswith('proxy: main (') and model not in src)):
            frm = 'RTX6000' if 'RTX6000' in src else 'L40S'
            f = ratio if model == 'L40S' else 1.0 / ratio
            return _convert(s, frm, model, ratio), f'{src}, converted from {frm} x{f:.3f}'
        return s, src
    # S3 folders staged_<s> hold the same configs as the CP-10 confirmation folders confirm_<s>
    keys = [job_key] + ([job_key.replace('staged_', 'confirm_', 1)] if job_key.startswith('staged_') else [])
    for k in keys:
        if (k, arm, model) in meas:
            return meas[(k, arm, model)][0], 'measured' if k == job_key else f'measured ({k}, same config)'
    for k in keys:
        other = [g for g in GPUS if g != model and (k, arm, g) in meas]
        if other:
            return meas[(k, arm, other[0])][0], f'other GPU ({other[0]})'
    if allow_proxy and ds in R.MAIN:
        mk = f'{ds}/{R.MAIN[ds]}'
        for g in [model] + [x for x in GPUS if x != model]:
            if (mk, arm, g) in meas:
                return meas[(mk, arm, g)][0], f'proxy: main ({g})'
    return None, 'UNMEASURED'


def hms(h):
    """Slurm time limit, rounded up to the minute: HH:MM:SS, or D-HH:MM:SS from 24 h on."""
    m = int(math.ceil(h * 60.0 - 1e-9))
    d, m = divmod(m, 24 * 60)
    return (f'{d}-' if d else '') + f'{m // 60:02d}:{m % 60:02d}:00'


def qos_of():
    out = {}
    for line in open(os.path.join(R.REPO, 'scripts', 'sbatch', 'aoraki_gpu_nodes.conf')):
        f = line.split()
        if f and not line.startswith('#'):
            out[f[0]] = f[2]
    return out


QOS_CONF = os.path.join(R.REPO, 'scripts', 'sbatch', 'aoraki_qos.conf')


def qos_slots(path=None):
    """CP-10d 0051: {model: [(qos, max_jobs), ...]} in fill order, `on` lines of scripts/sbatch/aoraki_qos.conf only.
    A model with no `on` line falls back to its aoraki_gpu_nodes.conf QOS with R.CONCURRENT_PER_QOS slots."""
    out = defaultdict(list)
    path = path or os.environ.get('AORAKI_QOS_CONF') or QOS_CONF
    if os.path.exists(path):
        for line in open(path):
            f = line.split()
            if not f or line.lstrip().startswith('#'):
                continue
            if len(f) != 4 or f[3] not in ('on', 'off') or not f[2].isdigit():
                raise ValueError(f'{path}: bad line {line.strip()!r} (MODEL QOS MAX_JOBS on|off)')
            if f[3] == 'on' and int(f[2]) > 0:
                out[f[0]].append((f[1], int(f[2])))
    for m, q in qos_of().items():
        if m not in out:
            out[m] = [(q, R.CONCURRENT_PER_QOS)]
    return dict(out)


def pool_label(model, pools=None, slots=None):
    pools = pools or qos_slots()
    n = slots or plan_slots().get(model) or model_slots(model, pools)
    return f"{model} ({n} concurrent planned; QOS {' + '.join(f'{q} {k}' for q, k in pools.get(model, []))})"


def qos_cycle(pool, k):
    """CP-10d 0051 (Yasmeen): the QOS of the k-th job (0-based) of one device model in a submit file: smooth
    weighted round-robin over the model's `on` QOS, weights = MaxJobsPU (8 : 4 gives u, a, u, u, a, u, ...: 2 : 1 in
    every 3 jobs). scripts/sbatch/aoraki_gpus.sh qos_pick computes the same sequence."""
    cw = [0] * len(pool)
    tot = sum(n for _, n in pool)
    pick = 0
    for _ in range(k + 1):
        cw = [c + n for c, (_, n) in zip(cw, pool)]
        pick = max(range(len(pool)), key=lambda x: (cw[x], -x))
        cw[pick] -= tot
    return pool[pick][0]


PLAN_SLOTS_CONF = os.path.join(R.REPO, 'scripts', 'sbatch', 'aoraki_plan_slots.conf')


def plan_slots(path=None):
    """CP-10d 0051: {model: concurrent jobs assumed by the wall-clock} (aoraki_plan_slots.conf); a model not listed:
    the sum of its `on` QOS limits."""
    out = {}
    path = path or os.environ.get('AORAKI_PLAN_SLOTS_CONF') or PLAN_SLOTS_CONF
    if os.path.exists(path):
        for line in open(path):
            f = line.split()
            if not f or line.lstrip().startswith('#'):
                continue
            if len(f) != 2 or not f[1].isdigit() or int(f[1]) < 1:
                raise ValueError(f'{path}: bad line {line.strip()!r} (MODEL SLOTS)')
            out[f[0]] = int(f[1])
    return out


def schedule(jobs, key='expected_h', slots=None, pools=None):
    """CP-10d 0051: each job's QOS is the 2:1 (MaxJobsPU-weighted) round-robin over its device model's `on` QOS, in
    file order (qos_cycle). Timing: the jobs of a model start in file order on plan_slots()[model] concurrent slots
    (RTX6000 8, L40S 3: the conservative planning assumption, whatever the QOS limits). Returns ({model: hours until
    its last job ends}, [qos of each job]). slots=N: N slots per model. Unmeasured jobs get a QOS, take no time."""
    import heapq
    pools = pools or qos_slots()
    ps = plan_slots()
    heaps, count, end, qos = {}, defaultdict(int), defaultdict(float), []
    for j in jobs:
        m = j['gpu']
        pl = pools.get(m) or [(m, R.CONCURRENT_PER_QOS)]
        qos.append(qos_cycle(pl, count[m]))
        count[m] += 1
        if m not in heaps:
            heaps[m] = [0.0] * (slots or ps.get(m) or model_slots(m, pools))
        t = heapq.heappop(heaps[m])
        d = j[key] or 0.0
        heapq.heappush(heaps[m], t + d)
        if j[key] is not None:
            end[m] = max(end[m], t + d)
    return dict(end), qos


def wall_clock(jobs, key='expected_h', slots=None, pools=None):
    """Hours until the last job of each device model ends (keys: pool_label, e.g. 'RTX6000 (8 concurrent planned; QOS
    rtx6000_unlimited 8 + rtx6000_advanced 4)'), the models in parallel, jobs started in file order (CP-10d 0051)."""
    pools = pools or qos_slots()
    end, _ = schedule([j for j in jobs if j[key] is not None], key, slots, pools)
    return {pool_label(m, pools, slots): h for m, h in end.items()}


def assign_qos(jobs, key='expected_h'):
    """CP-10d 0051: set j['qos'] for every job of a submit file (in its order), by schedule()."""
    _, qos = schedule(jobs, key)
    for j, q in zip(jobs, qos):
        j['qos'] = q
    return jobs


def model_slots(model, pools=None):
    return sum(n for _, n in (pools or qos_slots()).get(model, [])) or R.CONCURRENT_PER_QOS


def pack_chunks(ds, members, model, pk, n):
    """CP-10d 0051: the jobs of a group. On the RTX PRO 6000 (datasets of RTX_PACK_CAP): in arm order, a run joins the
    current job while the job has fewer than the cap and the sum of the measured peaks stays <= RTX_PACK_TOTAL_GB; an
    arm with no measured peak runs alone. Elsewhere: consecutive chunks of n (pack_for)."""
    if not (model == 'RTX6000' and ds in RTX_PACK_CAP):
        return [members[i:i + n] for i in range(0, len(members), n)]
    out, cur, tot = [], [], 0.0
    for j in members:
        g = pk.get((ds, R.timing_arm(j['arm'])))
        if g is None:
            out += [cur] if cur else []
            out.append([j])
            cur, tot = [], 0.0
            continue
        if cur and (len(cur) >= RTX_PACK_CAP[ds] or tot + g > RTX_PACK_TOTAL_GB):
            out.append(cur)
            cur, tot = [], 0.0
        cur.append(j)
        tot += g
    return out + ([cur] if cur else [])


def _group_jobs(ds, key, seed, members, model, meas, allow_proxy, floor_unmeasured, pk, pack, mem, ratio, pinned):
    n, pack_note = pack_for(ds, [j['arm'] for j in members], model, pk, pack, mem)
    out = []
    for chunk in pack_chunks(ds, members, model, pk, n):
        rnds = max(R.rounds(j['config']) for j in chunk)
        secs, srcs = [], []
        for j in chunk:
            s, src = lookup(meas, key, j['arm'], model, ds, allow_proxy, ratio=ratio, config=j['config'])
            secs.append(s)
            srcs.append(src)
        ok = all(s is not None for s in secs)
        wall_h = rnds * max(secs) / 3600.0 if ok else None
        floor = R.min_hours(ds, rnds)
        limit_h = (min(R.MAX_HOURS, max(floor, R.TIME_FACTOR * wall_h)) if ok
                   else (floor if floor_unmeasured else None))
        out.append(dict(dataset=ds, setting_key=key, seed=seed, gpu=model, rounds=rnds, runs=chunk,
                        arms=[j['arm'] for j in chunk], configs=[j['config'] for j in chunk],
                        blocks=sorted({j['block'] for j in chunk}), sources=srcs, s_round=secs,
                        expected_h=wall_h, limit_h=limit_h, time=hms(limit_h) if limit_h else None,
                        floor_only=not ok, capped=bool(ok and R.TIME_FACTOR * wall_h > R.MAX_HOURS),
                        pack_n=n, pack_note=pack_note, pinned=pinned))
    return out


def balance(options, max_moves=2000):
    """CP-10d 0042: options {unit: {model: [jobs]}} (one model = fixed). Returns {unit: model} minimising the overall
    expected wall-clock (max over models of wall_clock of order_cheapest(all jobs)): largest units first onto the
    model whose load (expected hours / the model's slots summed over its `on` QOS, CP-10d 0051) ends lower, then
    single-unit moves while the simulated wall-clock drops."""
    pools = qos_slots()

    def tot(js):
        return sum(j['expected_h'] or 0.0 for j in js)
    assign, load = {}, defaultdict(float)
    for u in sorted(options, key=lambda u: (-max(tot(v) for v in options[u].values()), u)):
        best = min(options[u], key=lambda m: (max([load[x] for x in options[u]] +
                                                   [load[m] + tot(options[u][m]) / (plan_slots().get(m) or model_slots(m, pools))]),
                                              load[m], m))
        assign[u] = best
        load[best] += tot(options[u][best]) / (plan_slots().get(best) or model_slots(best, pools))

    def wall(a):
        w = wall_clock(order_cheapest([j for u, m in a.items() for j in options[u][m]]))
        return max(w.values()) if w else 0.0
    cur = wall(assign)
    flex = sorted((u for u in options if len(options[u]) > 1),
                  key=lambda u: -max(tot(v) for v in options[u].values()))
    moves, improved = 0, True
    while improved and moves < max_moves:
        improved = False
        for u in flex:
            for m in options[u]:
                if m == assign[u]:
                    continue
                old = assign[u]
                assign[u] = m
                w = wall(assign)
                moves += 1
                if w < cur - 1e-9:
                    cur, improved = w, True
                    break
                assign[u] = old
            if moves >= max_moves:
                break
    return assign


def build(winner, meas, allow_proxy=False, blocks=('P', 'S1', 'S2', 'S3'), floor_unmeasured=False, pk=None,
          exclude=(), keep=None, pins=None, rewrite=None):
    """pk: {(dataset, arm): measured peak GB} (peaks()); None = no memory measurements (every non-LLM job 1 run, every
    group on the RTX PRO 6000). exclude: {(block, dataset)} left out (make_submit's what-to-cut table).
    CP-10d 0049 (make_submit --sweep-safe / --sweep-held): keep(run) -> bool keeps only those runs; pins
    {(dataset, setting_key, seed): model} fixes the device model of those groups (no balancing for them).
    CP-10d 0052: rewrite(runs) -> runs replaces the registered runs (make_submit passes tuned.rewrite)."""
    runs = [j for j in R.jobs(winner, check=False, blocks=blocks) if (j['block'], j['dataset']) not in set(exclude)
            and (keep is None or keep(j))]
    if rewrite is not None:   # CP-10d 0052 (scripts/stage_d/tuned.py): method slot, tuned lrs, S5 re-based
        runs = rewrite(runs)
    groups = defaultdict(list)
    for j in runs:
        # CP-10d 0041: block S4 runs are their own jobs (same group, so the same device model as the plain arms), so
        # S4's GPU-hours are separate
        # CP-10d 0044: the same for block S5
        groups[(j['dataset'], j['setting_key'], j['seed'], j['block'] if j['block'] in R.OPT_IN else '')].append(j)
    pack = max_pack()
    mem = gpu_mem_gb()
    pk = pk or {}
    ratio = gpu_ratio(meas)[0]
    units = defaultdict(list)
    for g in groups:
        units[g[:3]].append(g)
    options = {}
    for u, gs in units.items():
        ds = u[0]
        arms = sorted({j['arm'] for g in gs for j in groups[g]})
        models = [PIN_GPU[ds]] if ds in PIN_GPU else (GPUS if fits_l40s(ds, arms, pk, mem) else ['RTX6000'])
        if RTX_FIRST:   # CP-10d 0051: every group not pinned runs on the RTX PRO 6000
            models = ['RTX6000']
        if pins and tuple(u) in pins:
            models = [pins[tuple(u)]]
        options[u] = {m: [x for g in sorted(gs) for x in _group_jobs(
            ds, u[1], u[2], sorted(groups[g], key=lambda j: j['arm']), m, meas, allow_proxy, floor_unmeasured, pk,
            pack, mem, ratio, pinned=len(models) == 1)] for m in models}
    assign = balance(options)
    return order_cheapest([j for u in sorted(options) for j in options[u][assign[u]]])


def order_cheapest(jobs):
    """Datasets in increasing reserved GPU-hours (the sum of the jobs' time limits), then by block, setting, seed."""
    tot = defaultdict(float)
    for j in jobs:
        tot[j['dataset']] += j['limit_h'] or 0.0
    rank = {d: i for i, d in enumerate(sorted(tot, key=lambda d: (tot[d], d)))}
    bo = {'P': 0, 'S2': 1, 'S1': 2, 'S3': 3, 'S4': 4, 'S5': 5}
    return sorted(jobs, key=lambda j: (rank[j['dataset']], min(bo[b] for b in j['blocks']), j['setting_key'], j['seed'],
                                       j['arms']))


def summary(jobs, out=print):
    def agg(key):
        d = defaultdict(lambda: [0, 0, 0.0, 0.0, 0])   # jobs, runs, expected h, reserved h, unmeasured jobs
        for j in jobs:
            a = d[key(j)]
            a[0] += 1
            a[1] += len(j['runs'])
            if j['expected_h'] is None:
                a[4] += 1
            else:
                a[2] += j['expected_h']
            a[3] += j['limit_h'] or 0.0
        return d
    out('| dataset | jobs | runs | expected GPU-h (measured s/round x rounds) | reserved GPU-h (time limits) | unmeasured jobs (floor limit) |')
    out('|---|---|---|---|---|---|')
    d = agg(lambda j: j['dataset'])
    for ds in sorted(d, key=lambda k: (d[k][3], k)):                    # cheapest first (reserved GPU-h)
        a = d[ds]
        out(f'| {ds} | {a[0]} | {a[1]} | {a[2]:.1f} | {a[3]:.1f} | {a[4]} |')
    t = [sum(x[i] for x in d.values()) for i in range(5)]
    out(f'| TOTAL | {t[0]} | {t[1]} | {t[2]:.1f} | {t[3]:.1f} | {t[4]} |')
    out('\n| block | jobs | runs | expected GPU-h | reserved GPU-h | unmeasured jobs |\n|---|---|---|---|---|---|')
    b = agg(lambda j: '+'.join(j['blocks']))
    for k in sorted(b):
        a = b[k]
        out(f'| {k} | {a[0]} | {a[1]} | {a[2]:.1f} | {a[3]:.1f} | {a[4]} |')
    out('\n| block | device | jobs | runs | expected GPU-h | reserved GPU-h |\n|---|---|---|---|---|---|')
    bg = agg(lambda j: ('+'.join(j['blocks']), j['gpu']))
    for k in sorted(bg):
        a = bg[k]
        out(f'| {k[0]} | {k[1]} | {a[0]} | {a[1]} | {a[2]:.1f} | {a[3]:.1f} |')
    g = agg(lambda j: j['gpu'])
    out('\n' + '; '.join(f'{k}: {v[0]} jobs, {v[2]:.1f} expected / {v[3]:.1f} reserved GPU-h' for k, v in sorted(g.items())))
    if t[4]:
        out(f'\n!! {t[4]} of {t[0]} jobs have NO measurement: no expected hours for them (no estimates); with '
            '--floor-unmeasured their limit is the 4 h floor and is in the reserved column.')
    return t


def emit(jobs, path):
    with open(path, 'w') as f:
        f.write('job\tgpu\ttime\tseed\tsetting\tconfigs\tarms\tblocks\texpected_h\n')
        for i, j in enumerate(jobs):
            f.write(f"{i}\t{j['gpu']}\t{j['time']}\t{j['seed']}\t{j['setting_key']}\t{':'.join(j['configs'])}\t"
                    f"{':'.join(j['arms'])}\t{'+'.join(j['blocks'])}\t"
                    f"{'floor' if j['expected_h'] is None else format(j['expected_h'], '.2f')}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--winner', help='planning only, before B4 is recorded (refused together with --emit)')
    ap.add_argument('--smoke', nargs='*', default=[])
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--allow-proxy', action='store_true')
    ap.add_argument('--floor-unmeasured', action='store_true',
                    help='planning only: unmeasured jobs get the 4 h floor instead of being refused (never for --emit)')
    ap.add_argument('--blocks', default='P,S1,S2,S3')
    ap.add_argument('--emit')
    ap.add_argument('--jobs', action='store_true', help='print every job')
    ap.add_argument('--check-b4', action='store_true', help='exit 0 if B4 is recorded and valid, else 3')
    a = ap.parse_args(argv)
    rec, why = R.read_b4()
    if rec is None and a.winner is None and not a.check_b4 and not a.emit:
        prov, _ = R.read_b4(require_final=False)
        if prov is not None:
            print(f'!! {why}')
            print(f"   planning with the provisional winner {prov['winner']} (no --emit until B4 is final)")
            a.winner = prov['winner']
    if a.check_b4:
        print(f"B4 recorded: FedPRISM = {rec['winner']} ({rec['date']}, {rec['recorded_by']})" if rec else f'!! {why}')
        return 0 if rec else 3
    if a.emit and a.winner:
        print('!! --emit needs the recorded B4 winner (docs/B4_RECORD.json); --winner is for planning only')
        return 3
    if rec is None and not a.winner:
        print(f'!! {why}. Stage D cannot be planned for submission before B4 is recorded; '
              'use --winner <candidate> to see a planning-only table.')
        return 3
    winner = rec['winner'] if rec else a.winner
    if winner not in R.CANDIDATES:
        print(f'!! {winner!r} is not a B4 candidate ({", ".join(R.CANDIDATES)})')
        return 2
    miss = R.missing_configs(winner)
    blocks = tuple(a.blocks.split(','))
    print(('STAGE D PLAN' if rec else 'PLANNING ONLY (B4 not recorded)') +
          f': FedPRISM = {winner} ({R.CANDIDATES[winner]})' +
          (f", recorded {rec['date']} by {rec['recorded_by']}" if rec else '') +
          f'; blocks {", ".join(blocks)}; seeds {R.SEEDS_FULL} (secondary 500-round / LLM: {R.SEEDS_SHORT})')
    if miss:
        print(f'!! {winner} has no config for {len(miss)} runs (e.g. {miss[0]}); these jobs cannot run')
    meas = measurements(a.smoke, a.runs)
    print(f'measurements: {len(meas)} (setting, arm, device model) entries')
    jobs = build(winner, meas, a.allow_proxy, blocks, a.floor_unmeasured, pk=peaks(a.smoke))
    if a.jobs:
        print('\n| job | dataset | setting | seed | GPU | rounds | arms | s/round | source | expected h | limit |')
        print('|---|---|---|---|---|---|---|---|---|---|---|')
        for i, j in enumerate(jobs):
            sr = ', '.join('-' if s is None else f'{s:.1f}' for s in j['s_round'])
            eh = '-' if j['expected_h'] is None else f"{j['expected_h']:.1f}"
            print(f"| {i} | {j['dataset']} | {j['setting_key']} | {j['seed']} | {j['gpu']} | {j['rounds']} | "
                  f"{', '.join(j['arms'])} | {sr} | {', '.join(sorted(set(j['sources'])))} | "
                  f"{eh} | {j['time'] or '-'} |")
    print()
    t = summary(jobs)
    flagged = sum(1 for j in jobs for s in j['sources'] if s != 'measured')
    if flagged:
        print(f'note: {flagged} run times are not from the job\'s own (setting, arm, device model); see --jobs')
    if a.emit:
        if t[4] or miss:
            print('!! refusing to write the job list: every job needs a measurement (or --floor-unmeasured) and a config')
            return 4
        emit(jobs, a.emit)
        print(f'wrote {len(jobs)} jobs to {a.emit}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
