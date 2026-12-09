"""Compare the four CP-10 arms (FedPRISM vs Fed-HeLLo, CIFAR-100 bone pat-10).

Usage: python scripts/analysis/compare_cp10.py log/cp10_<array_job_id>
The directory holds one link per arm (fedprism, fedprism_nokalman, fedhello, fedhello_fedavgm), each pointing at
the arm's prism/ log directory (rounds.jsonl, eval.jsonl, run_manifest.json). The CP-10 sbatch creates the links.

Checks first that the comparison is paired (same clients every round, same fix flags, same schedule, same data
sizes), then prints accuracy and cost per arm. Every number is read from those files; nothing is estimated.
Test accuracy is reported, never used to choose anything.
"""
import json
import statistics
import sys
from pathlib import Path

ARMS = ['fedprism', 'fedprism_nokalman', 'fedhello', 'fedhello_fedavgm']
PAIRED_KEYS = ['fix_freeze_match', 'fix_lr_decay', 'prism_schedule']


def load(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def main(root):
    root = Path(root)
    runs = {}
    for a in ARMS:
        d = root / a
        if not (d / 'rounds.jsonl').exists():
            print(f'{a:18s} missing: {d}/rounds.jsonl')
            continue
        man = json.loads((d / 'run_manifest.json').read_text()) if (d / 'run_manifest.json').exists() else {}
        runs[a] = dict(rounds=load(d / 'rounds.jsonl'), ev=load(d / 'eval.jsonl'), man=man, path=d.resolve())
    if not runs:
        sys.exit('no runs found')

    print('== pairing checks')
    ref = next(iter(runs))
    ok = True
    for a, r in runs.items():
        if a == ref:
            continue
        n = min(len(r['rounds']), len(runs[ref]['rounds']))
        same_sel = all(r['rounds'][t]['selected'] == runs[ref]['rounds'][t]['selected'] for t in range(n))
        flags = {k: r['man'].get('prism', {}).get(k) for k in PAIRED_KEYS}
        ref_flags = {k: runs[ref]['man'].get('prism', {}).get(k) for k in PAIRED_KEYS}
        same_n = r['man'].get('n_i') == runs[ref]['man'].get('n_i')
        line_ok = same_sel and flags == ref_flags and same_n
        ok &= line_ok
        print(f'{a:18s} vs {ref}: same clients in {n} rounds: {same_sel}; same fix flags/schedule: '
              f'{flags == ref_flags}; same client data sizes: {same_n}')
    print('pairing:', 'OK' if ok else 'NOT PAIRED, do not compare the numbers below')

    print('\n== results')
    hdr = (f'{"arm":18s} {"rounds":>6s} {"final_acc":>9s} {"best_acc":>8s} {"mean_last10":>11s} '
           f'{"med_round_s":>11s} {"total_h":>7s} {"med_overhead":>12s} {"mean_lambda":>11s} {"mean_K":>7s}')
    print(hdr)
    for a, r in runs.items():
        acc = [e['test_acc'] for e in r['ev']]
        rt = [x['times_s']['round'] for x in r['rounds']]
        lam = [x['mean_lambda'] for x in r['rounds'] if x.get('mean_lambda') is not None]
        ks = [x['mean_K'] for x in r['rounds'] if x.get('mean_K') is not None]
        f = lambda v, w=4: f'{v:.{w}f}' if v is not None else '-'  # noqa: E731
        print(f'{a:18s} {len(r["rounds"]):6d} {f(acc[-1] if acc else None):>9s} {f(max(acc) if acc else None):>8s} '
              f'{f(statistics.mean(acc[-10:]) if acc else None):>11s} {statistics.median(rt):11.1f} '
              f'{sum(rt) / 3600:7.2f} {statistics.median(x["overhead_frac"] for x in r["rounds"]):12.4f} '
              f'{f(statistics.mean(lam) if lam else None):>11s} {f(statistics.mean(ks) if ks else None):>7s}')

    if 'fedhello' in runs:
        base = [e['test_acc'] for e in runs['fedhello']['ev']]
        print('\n== accuracy difference vs fedhello, per round (arm - fedhello), at rounds 10, 25, 50, 75, last')
        for a, r in runs.items():
            if a == 'fedhello':
                continue
            acc = [e['test_acc'] for e in r['ev']]
            n = min(len(acc), len(base))
            pts = [t for t in (9, 24, 49, 74, n - 1) if 0 <= t < n]
            print(f'{a:18s} ' + '  '.join(f'r{t + 1}: {acc[t] - base[t]:+.4f}' for t in pts))
    print('\nsources:')
    for a, r in runs.items():
        print(f'  {a}: {r["path"]}')


if __name__ == '__main__':
    main(sys.argv[1])
