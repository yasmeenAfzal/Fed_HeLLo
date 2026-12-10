"""Compare CP-10 runs across arms, seeds and settings (FedPRISM vs Fed-HeLLo, CIFAR-100 bone pat-10).

Usage:
  python scripts/analysis/compare_cp10.py log/cp10_*            # any number of sbatch result directories

Each argument is a directory made by scripts/sbatch/cp10_arms.sbatch: either log/cp10_<job>/<arm> (the first
seed-0 run) or log/cp10_<job>_seed<k>/<setting>/<arm>. Each <arm> links to a prism/ log directory.

Setting and seed come from run_manifest.json (config_name, seed). For the first seed-0 run, whose manifest does
not record them, the setting is derived from the run path (root-level configs = 'main_noholdout', i.e. without
the validation hold-out, so it is never pooled with 'main') and the seed from the directory name (default 0,
flagged). Every number printed is read from rounds.jsonl / eval.jsonl; nothing is estimated. Test accuracy is
reported only; nothing here chooses anything from it.

Per setting it prints: pairing checks per seed, then per arm the mean +- sd over seeds of the mean of the last 10
rounds (test, and val when logged), the paired per-seed difference vs fedhello, and the rounds needed to reach
fedhello's mean-last-10 test accuracy of the same seed.
"""
import json
import os
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ARM_ORDER = ['fedprism', 'fedprism_nokalman', 'fedhello', 'fedhello_fedavgm_m05', 'fedhello_fedavgm_m09',
             'fedhello_fedavgm']
SETTINGS = ['main', 'budget_3_6_12', 'k5', 'r500']
PAIRED_KEYS = ['fix_freeze_match', 'fix_lr_decay', 'prism_schedule', 'prism_val_holdout']


def jl(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def describe(arm_link, root):
    real = arm_link.resolve()
    man = json.loads((real / 'run_manifest.json').read_text()) if (real / 'run_manifest.json').exists() else {}
    conf = man.get('config', {}) or {}
    notes = []
    cname = conf.get('config_name') or str(real)
    m = re.search(r'fedprism_cp10/(?:.*/)?([^/]+)/cp10_', cname)
    setting = m.group(1) if m else 'main_noholdout'
    seed = conf.get('seed')
    if seed is None:
        m = re.search(r'_seed(\d+)', root.name)
        seed = int(m.group(1)) if m else 0
        if not m:
            notes.append('seed not recorded, assumed 0')
    return dict(arm=arm_link.name, setting=setting, seed=int(seed), man=man, path=real, notes=notes,
                rounds=jl(real / 'rounds.jsonl'), ev=jl(real / 'eval.jsonl'))


def last10(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs[-10:]) if xs else None


def msd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return '-'
    if len(xs) == 1:
        return f'{xs[0]:.4f} (n=1)'
    return f'{statistics.mean(xs):.4f} +- {statistics.stdev(xs):.4f} (n={len(xs)})'


def main(roots):
    runs = {}
    for root in map(Path, roots):
        found = sorted(Path(d) / 'rounds.jsonl' for d, _, files in os.walk(root, followlinks=True)
                       if 'rounds.jsonl' in files)
        for p in found:
            arm_link = p.parent          # <root>/<arm> or <root>/<setting>/<arm>; the link name is the arm
            r = describe(arm_link, root)
            key = (r['setting'], r['arm'], r['seed'])
            if key in runs:
                print(f'!! duplicate run for {key}: keeping the later start_time '
                      f"({runs[key]['path']} vs {r['path']})")
                if r['man'].get('start_time', '') < runs[key]['man'].get('start_time', ''):
                    continue
            runs[key] = r
    if not runs:
        sys.exit('no runs found')

    by_setting = defaultdict(dict)
    for (s, a, k), r in runs.items():
        by_setting[s][(a, k)] = r

    for s in sorted(by_setting, key=lambda x: (x not in SETTINGS, SETTINGS.index(x) if x in SETTINGS else 0, x)):
        R = by_setting[s]
        arms = sorted({a for a, _ in R}, key=lambda a: ARM_ORDER.index(a) if a in ARM_ORDER else 99)
        seeds = sorted({k for _, k in R})
        print(f'\n################ setting: {s}   seeds: {seeds}')
        print('== pairing checks (vs the first arm of the same seed)')
        for k in seeds:
            group = [R[(a, k)] for a in arms if (a, k) in R]
            ref = group[0]
            for r in group[1:]:
                n = min(len(r['rounds']), len(ref['rounds']))
                same_sel = all(r['rounds'][t]['selected'] == ref['rounds'][t]['selected'] for t in range(n))
                f1 = {x: r['man'].get('prism', {}).get(x) for x in PAIRED_KEYS}
                f0 = {x: ref['man'].get('prism', {}).get(x) for x in PAIRED_KEYS}
                same_n = r['man'].get('n_i') == ref['man'].get('n_i')
                same_val = r['man'].get('val_holdout') == ref['man'].get('val_holdout')
                same_gpu = r['man'].get('gpu') == ref['man'].get('gpu')
                ok = same_sel and f1 == f0 and same_n and same_val and same_gpu
                print(f'  seed {k} {r["arm"]:22s} vs {ref["arm"]}: clients {same_sel} ({n} rounds), flags {f1 == f0}, '
                      f'data sizes {same_n}, val set {same_val}, GPU {same_gpu} '
                      f'({r["man"].get("gpu")}) -> {"OK" if ok else "NOT PAIRED"}')
        for r in R.values():
            for nt in r['notes']:
                print(f'  note: {r["arm"]} seed {r["seed"]}: {nt}')

        print('== accuracy, mean of the last 10 rounds (mean +- sd over seeds)')
        print(f'  {"arm":22s} {"rounds":>6s}  {"test":28s} {"val":28s} {"total GPU h":>11s}')
        for a in arms:
            rs = [R[(a, k)] for k in seeds if (a, k) in R]
            t = [last10([e['test_acc'] for e in r['ev']]) for r in rs]
            v = [last10([e.get('val_acc') for e in r['ev']]) for r in rs]
            h = sum(sum(x['times_s']['round'] for x in r['rounds']) for r in rs) / 3600
            nr = '/'.join(sorted({str(len(r['rounds'])) for r in rs}))
            print(f'  {a:22s} {nr:>6s}  {msd(t):28s} {msd(v):28s} {h:11.2f}')

        if any(a == 'fedhello' for a, _ in R):
            print('== paired difference vs fedhello, per seed (arm - fedhello, mean of last 10 rounds, test)')
            for a in arms:
                if a == 'fedhello':
                    continue
                d = {}
                for k in seeds:
                    if (a, k) in R and ('fedhello', k) in R:
                        d[k] = (last10([e['test_acc'] for e in R[(a, k)]['ev']])
                                - last10([e['test_acc'] for e in R[('fedhello', k)]['ev']]))
                if d:
                    per = '  '.join(f's{k}: {v:+.4f}' for k, v in d.items())
                    print(f'  {a:22s} {per}   mean {msd(list(d.values()))}')
            print("== rounds to reach fedhello's mean-last-10 test accuracy (same seed); '>N' = not reached in N rounds")
            for a in arms:
                out = []
                for k in seeds:
                    if (a, k) in R and ('fedhello', k) in R:
                        target = last10([e['test_acc'] for e in R[('fedhello', k)]['ev']])
                        acc = [e['test_acc'] for e in R[(a, k)]['ev']]
                        hit = next((i + 1 for i, x in enumerate(acc) if x >= target), None)
                        out.append(f's{k}: {hit if hit else ">" + str(len(acc))} (target {target:.4f})')
                if out:
                    print(f'  {a:22s} ' + '  '.join(out))
        print('== sources')
        for (a, k), r in sorted(R.items(), key=lambda x: (x[0][1], x[0][0])):
            print(f'  seed {k} {a}: {r["path"]}')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
