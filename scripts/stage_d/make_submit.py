"""Write the Stage D submit file(s) (CP-10d 0036, rules of 0037): every line
  bash scripts/stage_d/submit_job.sh <GPU> <TIME> <job> <seed> <configs> <arms>
in the planner's order: cheapest datasets first (reserved GPU-hours), within a dataset P, S2, S1, S3; groups
(dataset, setting, seed) alternate L40S / RTX PRO 6000 within each dataset.
TIME = max(4 h, 2 x measured smoke seconds per round x rounds), capped at 7 days. The smoke measures each (dataset,
arm) on the dataset's main setting; other settings of that dataset use it (flagged 'proxy: main'); S3 uses the CIFAR
CP-10 confirmation runs (--runs log/). Incomplete runs are never used. An unmeasured job stops the whole file.
Prints: the number of jobs; GPU-hours (expected = measured, reserved = limits) per dataset and per device model; the
expected wall-clock time with 8 concurrent jobs per QOS (each model has its own QOS; jobs start in file order).
With a per-user submit limit N (--max-submit N, from `sacctmgr show assoc user=$USER format=MaxSubmitJobs,...`):
waves scripts/stage_d/submit_wave_01.sh, ... of at most N lines each, cheapest datasets first; submit a wave when the
previous one has left the queue.
Refuses unless B4 is final and docs/STAGE_D.md / registry.py match their frozen hashes.

  python scripts/stage_d/make_submit.py --smoke log/stage_c_smoke_*/smoke.json --runs log/ [--max-submit N]
"""
import argparse
import glob
import heapq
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
    return (f"bash scripts/stage_d/submit_job.sh {j['gpu']} {j['time']} {i} {j['seed']} "
            f"{':'.join(j['configs'])} {':'.join(j['arms'])}\n")


def wall_clock(jobs, key='expected_h', slots=R.CONCURRENT_PER_QOS):
    """Hours until the last job ends when each QOS runs at most `slots` jobs at once, started in file order."""
    q = qos_of()
    per = defaultdict(list)
    for j in jobs:
        if j[key] is not None:          # unmeasured jobs have no hours (make_submit refuses them anyway)
            per[q.get(j['gpu'], j['gpu'])].append(j[key])
    res = {}
    for qos, durs in per.items():
        h = [0.0] * slots
        end = 0.0
        for d in durs:
            t = heapq.heappop(h)
            heapq.heappush(h, t + d)
            end = max(end, t + d)
        res[qos] = end
    return res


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
        out(f'wall-clock, QOS {qos}, {R.CONCURRENT_PER_QOS} concurrent: expected {we[qos]:.1f} h '
            f'({we[qos] / 24:.1f} days); if every job used its whole limit {wr[qos]:.1f} h ({wr[qos] / 24:.1f} days)')
    if we:
        out(f'wall-clock overall (QOS in parallel): expected {max(we.values()):.1f} h '
            f'({max(we.values()) / 24:.1f} days)' + (' (measured jobs only)' if any(j['expected_h'] is None
                                                                                   for j in jobs) else ''))


def memory_report(jobs, pk, out=print):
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
    for ds, arm in (('ledgar', None), ('cifar100', 'fedplora')):
        sel = sorted((a, g) for (d, a), g in pk.items() if d == ds and (arm is None or a == arm))
        if sel:
            out(f'  {ds}{" " + arm if arm else ""}: measured peak ' + ', '.join(f'{a} {g:.1f} GB' for a, g in sel))
        else:
            out(f'  {ds}{" " + arm if arm else ""}: no measured peak yet (runs alone)')


def s4_report(s4, included, out=print):
    """CP-10d 0041: block S4 (opt-in) on its own: jobs, runs and GPU-hours, so the decision can be made first."""
    exp = sum(j['expected_h'] or 0.0 for j in s4)
    res = sum(j['limit_h'] or 0.0 for j in s4)
    un = sum(1 for j in s4 if j['expected_h'] is None)
    by = defaultdict(lambda: [0, 0.0, 0.0])
    for j in s4:
        by[(j['dataset'], j['gpu'])][0] += len(j['runs'])
        by[(j['dataset'], j['gpu'])][1] += j['expected_h'] or 0.0
        by[(j['dataset'], j['gpu'])][2] += j['limit_h'] or 0.0
    out(f'block S4 (PRISM as a plug-in, opt-in; {"INCLUDED" if included else "NOT included: --include-s4"}): '
        f'{len(s4)} jobs, {sum(len(j["runs"]) for j in s4)} runs, expected {exp:.1f} GPU-h, reserved {res:.1f} GPU-h'
        + (f', {un} unmeasured' if un else '') + ' (times of the plain arms: same client work)')
    for (ds, g), (n, e, r) in sorted(by.items()):
        out(f'  S4 {ds} on {g}: {n} runs, expected {e:.1f} / reserved {r:.1f} GPU-h')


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
    a = ap.parse_args(argv)
    rec, why = R.read_b4()
    if rec is None:
        print(f'!! {why}')
        return 3
    smoke = [f for pat in a.smoke for f in glob.glob(pat)]
    pk = P.peaks(smoke)
    meas = P.measurements(smoke, a.runs)
    jobs = P.build(rec['winner'], meas, allow_proxy=not a.no_proxy, pk=pk)
    s4 = P.build(rec['winner'], meas, allow_proxy=not a.no_proxy, pk=pk, blocks=('S4',))
    s4_report(s4, a.include_s4)
    if a.include_s4:
        jobs = P.order_cheapest(jobs + s4)
    report(jobs)
    memory_report(jobs, pk)
    if not conversion_report(jobs, meas):
        print('!! some jobs use a time measured on the other device model, and no (setting, arm) was measured on both '
              'models, so it cannot be converted: no submit file written. Pass --runs log/ (CP-10 confirmation runs).')
        return 4
    un = [j for j in jobs if j['limit_h'] is None]
    if un:
        ex = sorted({(j['setting_key'], a_) for j in un for a_, s in zip(j['arms'], j['s_round']) if s is None})
        print(f'!! {len(un)} jobs have no measurement (e.g. {ex[:3]}): no submit file written. '
              'Run the smoke (bash scripts/stage_c/smoke_submit_all.sh) and pass --smoke / --runs.')
        return 4
    for old in glob.glob(os.path.join(OUT_DIR, 'submit_wave_*.sh')) + [OUT]:
        if os.path.exists(old):
            os.remove(old)
    files = files_for(jobs, a.max_submit)
    for path, text in files.items():
        open(path, 'w').write(text)
        print(f'wrote {path} ({text.count(chr(10))} lines)')
    open(SMOKE_OUT, 'w').write(SMOKE_LINES)
    print(f'FedPRISM = {rec["winner"]}; {len(files)} file(s), cheapest datasets first')
    return 0


if __name__ == '__main__':
    sys.exit(main())
