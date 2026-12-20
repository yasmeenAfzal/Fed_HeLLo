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


def measurements(smoke_files=(), run_paths=()):
    """{(setting_key, config_arm, model): (seconds per round, source)}; several values -> their median."""
    vals = defaultdict(list)
    for pat in smoke_files:
        for f in glob.glob(pat):
            for r in json.load(open(f)):
                if r.get('ok') and r.get('s_round_full'):
                    vals[(f"{r['dataset']}/{r['setting']}", r['arm'], gpu_model(r.get('gpu')))].append(
                        (float(r['s_round_full']), f'smoke {os.path.basename(os.path.dirname(f))}'))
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


def lookup(meas, job_key, arm, model, ds, allow_proxy):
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


def build(winner, meas, allow_proxy=False, blocks=('P', 'S1', 'S2', 'S3'), floor_unmeasured=False):
    runs = R.jobs(winner, check=False, blocks=blocks)
    groups = defaultdict(list)
    for j in runs:
        groups[(j['dataset'], j['setting_key'], j['seed'])].append(j)
    pack = max_pack()
    jobs = []
    per_ds_count = defaultdict(int)
    for (ds, key, seed) in sorted(groups):
        model = GPUS[per_ds_count[ds] % 2]          # half / half within each dataset, deterministic
        per_ds_count[ds] += 1
        members = sorted(groups[(ds, key, seed)], key=lambda j: j['arm'])
        n = R.PACK_LLM if ds in R.mc.LLM else pack.get(model, 1)
        for i in range(0, len(members), n):
            chunk = members[i:i + n]
            rnds = max(R.rounds(j['config']) for j in chunk)
            secs, srcs = [], []
            for j in chunk:
                s, src = lookup(meas, key, j['arm'], model, ds, allow_proxy)
                secs.append(s)
                srcs.append(src)
            ok = all(s is not None for s in secs)
            wall_h = rnds * max(secs) / 3600.0 if ok else None
            floor = R.min_hours(ds, rnds)
            limit_h = (min(R.MAX_HOURS, max(floor, R.TIME_FACTOR * wall_h)) if ok
                       else (floor if floor_unmeasured else None))
            jobs.append(dict(dataset=ds, setting_key=key, seed=seed, gpu=model, rounds=rnds, runs=chunk,
                             arms=[j['arm'] for j in chunk], configs=[j['config'] for j in chunk],
                             blocks=sorted({j['block'] for j in chunk}), sources=srcs, s_round=secs,
                             expected_h=wall_h, limit_h=limit_h, time=hms(limit_h) if limit_h else None,
                             floor_only=not ok, capped=bool(ok and R.TIME_FACTOR * wall_h > R.MAX_HOURS)))
    return order_cheapest(jobs)


def order_cheapest(jobs):
    """Datasets in increasing reserved GPU-hours (the sum of the jobs' time limits), then by block, setting, seed."""
    tot = defaultdict(float)
    for j in jobs:
        tot[j['dataset']] += j['limit_h'] or 0.0
    rank = {d: i for i, d in enumerate(sorted(tot, key=lambda d: (tot[d], d)))}
    bo = {'P': 0, 'S2': 1, 'S1': 2, 'S3': 3}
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
    jobs = build(winner, meas, a.allow_proxy, blocks, a.floor_unmeasured)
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
