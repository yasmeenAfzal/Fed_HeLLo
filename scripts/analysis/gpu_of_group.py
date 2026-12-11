"""Print the GPU names recorded in the manifests of one (setting, seed) group, one per line (used by submit_cp10.sh).

Usage: python scripts/analysis/gpu_of_group.py <setting> <seed> <path> [<path> ...]
"""
import sys

from cp10_runs import load_runs


def main(setting, seed, paths):
    runs = load_runs(paths, verbose=False)
    for n in sorted({str(r['gpu']) for (s, _, k), r in runs.items() if s == setting and k == int(seed) and r['gpu']}):
        print(n)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
