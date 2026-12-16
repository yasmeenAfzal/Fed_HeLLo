"""Compare CP-10 runs across arms, seeds and settings (FedPRISM vs Fed-HeLLo, CIFAR-100 bone pat-10).

Usage:
  python scripts/analysis/compare_cp10.py <path> [<path> ...] [--settings main budget_3_6_12]
  <path>: run directories, sbatch result directories (log/cp10_*), setting directories, the experiments root
          or log/ itself (see scripts/analysis/cp10_runs.py). Each run is counted once.

For every run it first prints setting, arm, seed, rounds completed / expected, job id and GPU, with a loud
WARNING for incomplete runs and for every (setting, seed, arm) that is missing from a setting's grid. Means are
never silently taken over fewer seeds: each line shows n, and a WARNING names the arms with fewer seeds.

Per setting: pairing checks per seed (same clients, fix flags, schedule, data sizes, validation set, GPU type),
then per arm the mean +- sd over seeds of the mean of the last 10 rounds (test where logged, and val), the
paired per-seed difference vs fedhello, and rounds to reach fedhello's mean-last-10 accuracy of the same seed.
Rounds-to-target uses VAL accuracy when the runs log it (pre-registered in docs/PRISM.md, CP-10d), else test.
Test accuracy is reported only; nothing here chooses anything from it.
"""
import argparse
import statistics
from collections import defaultdict

from cp10_runs import FEDPRISM, gpu_model, is_paired, load_runs

ARM_ORDER = ['fedprism_s2', 'fedprism_s2b', 'fedprism_kalman_v1', 'fedprism_s1', 'fedprism_nokalman', 'fedprism_nokalman_step055',
             'fedhello', 'fedhello_step055', 'fedhello_fedavgm_m05', 'fedhello_fedavgm_m09', 'fedhello_fedavgm']
SETTINGS = ['main', 'budget_3_6_12', 'k5', 'r500']
PAIRED_KEYS = ['fix_freeze_match', 'fix_lr_decay', 'prism_schedule', 'prism_val_holdout', 'prism_eval_isolate_rng']


def last10(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs[-10:]) if xs else None


def best(xs):
    """Best test accuracy over the evaluated rounds: the original Fed-HeLLo main.py metric (best_result). Reported
    for comparison with the paper only; claims use last10. With sparse evaluation it is the max over the evaluated
    rounds, not over all rounds."""
    xs = [x for x in xs if x is not None]
    return max(xs) if xs else None


def msd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return '-'
    if len(xs) == 1:
        return f'{xs[0]:.4f} (n=1)'
    return f'{statistics.mean(xs):.4f} +- {statistics.stdev(xs):.4f} (n={len(xs)})'


def gpu_type(name):
    return gpu_model(name)   # exact model: L40 and L40S are different (CP-10d 0009)


def acc(r, key):
    return [e.get(key) for e in r['ev']]


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--settings', nargs='*', default=None, help='only these settings')
    a = ap.parse_args()
    runs = load_runs(a.paths)
    if not runs:
        raise SystemExit('no runs found')
    by_setting = defaultdict(dict)
    unpaired = defaultdict(list)
    for (s, arm, k), r in runs.items():
        if a.settings is None or s in a.settings:
            if not is_paired(r):   # V6a (patch 0024): pre-0007c evaluation flags -> never in a table or a paired difference
                unpaired[s].append(f'{arm} seed {k} (job {r.get("job")})')
                continue
            by_setting[s][(arm, k)] = r
    for s in sorted(unpaired):
        print(f'NOT PAIRED (pre-0007c evaluation flags), excluded from every table of setting {s}: '
              + ', '.join(sorted(unpaired[s])))

    order = lambda x: (x not in SETTINGS, SETTINGS.index(x) if x in SETTINGS else 0, x)  # noqa: E731
    for s in sorted(by_setting, key=order):
        R = by_setting[s]
        arms = sorted({x for x, _ in R}, key=lambda x: ARM_ORDER.index(x) if x in ARM_ORDER else 99)
        seeds = sorted({k for _, k in R})
        print(f'\n################ setting: {s}   seeds: {seeds}   arms: {arms}')
        missing = [(x, k) for x in arms for k in seeds if (x, k) not in R]
        for x, k in missing:
            print(f'WARNING: MISSING run: setting {s}, arm {x}, seed {k}')
        for (x, k), r in sorted(R.items()):
            if r['expected_rounds'] is not None and not r['complete']:
                print(f'WARNING: INCOMPLETE run in this table: {x} seed {k} ({r["n_rounds"]}/{r["expected_rounds"]})')
        types = {k: {gpu_type(R[(x, k)]['gpu']) for x in arms if (x, k) in R} for k in seeds}
        print('GPU type per seed: ' + ', '.join(f's{k}: {"/".join(sorted(t))}' for k, t in types.items()))

        print('== pairing checks (vs the first arm of the same seed)')
        for k in seeds:
            group = [R[(x, k)] for x in arms if (x, k) in R]
            ref = group[0]
            for r in group[1:]:
                n = min(len(r['rounds']), len(ref['rounds']))
                same_sel = all(r['rounds'][t]['selected'] == ref['rounds'][t]['selected'] for t in range(n))
                f1 = {q: r['man'].get('prism', {}).get(q) for q in PAIRED_KEYS}
                f0 = {q: ref['man'].get('prism', {}).get(q) for q in PAIRED_KEYS}
                same_n = r['man'].get('n_i') == ref['man'].get('n_i')
                same_val = r['man'].get('val_holdout') == ref['man'].get('val_holdout')
                same_gpu = gpu_type(r['gpu']) == gpu_type(ref['gpu'])
                ok = same_sel and f1 == f0 and same_n and same_val and same_gpu
                print(f'  seed {k} {r["arm"]:26s} vs {ref["arm"]}: clients {same_sel} ({n} rounds), flags {f1 == f0}, '
                      f'data sizes {same_n}, val set {same_val}, GPU type {same_gpu} ({gpu_type(r["gpu"])}) '
                      f'-> {"OK" if ok else "NOT PAIRED"}')
        for r in R.values():
            for nt in r['notes']:
                print(f'  note: {r["arm"]} seed {r["seed"]}: {nt}')

        nseeds = {x: sum(1 for k in seeds if (x, k) in R) for x in arms}
        short = [x for x in arms if nseeds[x] < len(seeds)]
        if short:
            print(f'WARNING: FEWER SEEDS for {short} ({", ".join(str(nseeds[x]) for x in short)} of {len(seeds)}); '
                  'their means and paired differences use only the seeds present')
        print('== accuracy, mean of the last 10 rounds (mean +- sd over seeds; n = seeds used)')
        print(f'  {"arm":26s} {"rounds":>7s}  {"test":28s} {"val":28s} {"GPU h":>7s}  {"test best (paper metric)":28s}')
        for x in arms:
            rs = [R[(x, k)] for k in seeds if (x, k) in R]
            t = [last10(acc(r, 'test_acc')) for r in rs]
            v = [last10(acc(r, 'val_acc')) for r in rs]
            h = sum(sum(q['times_s']['round'] for q in r['rounds']) for r in rs) / 3600
            nr = '/'.join(sorted({str(r['n_rounds']) for r in rs}))
            b = [best(acc(r, 'test_acc')) for r in rs]
            print(f'  {x:26s} {nr:>7s}  {msd(t):28s} {msd(v):28s} {h:7.2f}  {msd(b):28s}')

        if any(x == 'fedhello' for x, _ in R):
            for key, label in (('test_acc', 'test'), ('val_acc', 'val')):
                print(f'== paired difference vs fedhello, per seed (arm - fedhello, mean of last 10 rounds, {label})')
                for x in arms:
                    if x == 'fedhello':
                        continue
                    d = {}
                    for k in seeds:
                        if (x, k) in R and ('fedhello', k) in R:
                            p, q = last10(acc(R[(x, k)], key)), last10(acc(R[('fedhello', k)], key))
                            if p is not None and q is not None:
                                d[k] = p - q
                    if d:
                        per = '  '.join(f's{k}: {v:+.4f}' for k, v in d.items())
                        print(f'  {x:26s} {per}   mean {msd(list(d.values()))}')
            print('== paired difference vs fedhello, per seed, BEST test accuracy over evaluated rounds '
                  '(paper metric; reported only, not a claim)')
            for x in arms:
                if x == 'fedhello':
                    continue
                d = {k: best(acc(R[(x, k)], 'test_acc')) - best(acc(R[('fedhello', k)], 'test_acc'))
                     for k in seeds if (x, k) in R and ('fedhello', k) in R
                     and best(acc(R[(x, k)], 'test_acc')) is not None and best(acc(R[('fedhello', k)], 'test_acc')) is not None}
                if d:
                    print(f'  {x:26s} ' + '  '.join(f's{k}: {v:+.4f}' for k, v in d.items())
                          + f'   mean {msd(list(d.values()))}')
            use_val = all(any(e.get('val_acc') is not None for e in r['ev']) for r in R.values())
            key = 'val_acc' if use_val else 'test_acc'
            print(f"== rounds to reach fedhello's mean-last-10 {key.split('_')[0]} accuracy (same seed); "
                  "'>N' = not reached in N rounds")
            for x in arms:
                out = []
                for k in seeds:
                    if (x, k) in R and ('fedhello', k) in R:
                        target = last10(acc(R[('fedhello', k)], key))
                        series = acc(R[(x, k)], key)
                        hit = next((i + 1 for i, v in enumerate(series) if v is not None and v >= target), None)
                        out.append(f's{k}: {hit if hit else ">" + str(len(series))} (target {target:.4f})')
                if out:
                    print(f'  {x:26s} ' + '  '.join(out))
        print(f'  (FedPRISM = {FEDPRISM}; runs of cp10_fedprism.yaml before CP-10d 0010 are fedprism_kalman_v1)')
        print('== sources')
        for (x, k), r in sorted(R.items(), key=lambda z: (z[0][1], z[0][0])):
            print(f'  seed {k} {x}: job {r["job"]}, {r["gpu"]}: {r["path"]}')
    import significance as sig   # pre-registered bar (docs/PRISM.md); scripts/analysis/significance.py
    sig.report(by_setting)
    sig.power_report(by_setting)


if __name__ == '__main__':
    main()
