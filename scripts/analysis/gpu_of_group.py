"""Print the exact GPU device models (L40, L40S, RTX6000) of the existing runs of one (setting, seed) group, one per
line, and nothing else on stdout (used by submit_cp10.sh; discovery warnings go to stderr).

Only runs made with the 0007c evaluation flags count: older runs are NOT PAIRED with new ones and are re-run anyway.
--all counts every run.

Usage: python scripts/analysis/gpu_of_group.py <setting> <seed> <path> [<path> ...] [--all]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import is_paired, load_runs  # noqa: E402


def models(runs, setting, seed, include_all=False):
    return sorted({r['model'] for (s, _, k), r in runs.items()
                   if s == setting and k == int(seed) and r['model'] != '?' and (include_all or is_paired(r))})


def main(argv):
    include_all = '--all' in argv
    argv = [x for x in argv if x != '--all']
    setting, seed, paths = argv[0], argv[1], argv[2:]
    for m in models(load_runs(paths, verbose=False), setting, seed, include_all):
        print(m)


if __name__ == '__main__':
    main(sys.argv[1:])
