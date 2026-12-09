"""Print a per-arm summary of FedPRISM engine logs (rounds.jsonl, eval.jsonl).

Usage: python scripts/analysis/summarise_prism_logs.py <dir>
where <dir> holds one sub-directory per arm, each with rounds.jsonl and eval.jsonl.
Every number printed is read from those files; nothing is estimated.
"""
import json
import statistics
import sys
from pathlib import Path


def load(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()] if Path(p).exists() else []


def main(root):
    root = Path(root)
    print(f'{"arm":22s} {"rounds":>6s} {"med_round_s":>11s} {"med_overhead":>12s} {"max_overhead":>12s} '
          f'{"mean_lambda":>11s} {"mean_K":>7s} {"last_acc":>8s} {"best_acc":>8s}')
    for arm in sorted(d for d in root.iterdir() if d.is_dir()):
        rounds, ev = load(arm / 'rounds.jsonl'), load(arm / 'eval.jsonl')
        if not rounds:
            print(f'{arm.name:22s} (no rounds.jsonl)')
            continue
        ov = [r['overhead_frac'] for r in rounds]
        lam = [r['mean_lambda'] for r in rounds if r.get('mean_lambda') is not None]
        ks = [r['mean_K'] for r in rounds if r.get('mean_K') is not None]
        acc = [e.get('test_acc') for e in ev if e.get('test_acc') is not None]
        f = lambda v: f'{v:.4f}' if v is not None else '-'  # noqa: E731
        print(f'{arm.name:22s} {len(rounds):6d} {statistics.median(r["times_s"]["round"] for r in rounds):11.2f} '
              f'{statistics.median(ov):12.4f} {max(ov):12.4f} {f(statistics.mean(lam) if lam else None):>11s} '
              f'{f(statistics.mean(ks) if ks else None):>7s} {f(acc[-1] if acc else None):>8s} '
              f'{f(max(acc) if acc else None):>8s}')
    print(f'source: {root}/<arm>/rounds.jsonl and eval.jsonl')


if __name__ == '__main__':
    main(sys.argv[1])
