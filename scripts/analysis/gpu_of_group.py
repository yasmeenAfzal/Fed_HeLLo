"""Print the GPU names recorded in the manifests of one (setting, seed) group, one per line (used by submit_cp10.sh).

Usage: python scripts/analysis/gpu_of_group.py <setting> <seed> log/cp10_*
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_cp10 import describe  # noqa: E402


def main(setting, seed, roots):
    names = set()
    for root in map(Path, roots):
        for d, _, files in os.walk(root, followlinks=True):
            if 'run_manifest.json' in files:
                r = describe(Path(d), root)
                if r['setting'] == setting and r['seed'] == int(seed):
                    names.add(str(r['man'].get('gpu')))
    for n in sorted(names):
        print(n)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
