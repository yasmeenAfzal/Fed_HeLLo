"""List, then delete, the INCOMPLETE Stage D run folders (CP-10d 0037). Deletes, never moves (disk space).

A folder is selected only if ALL hold:
  * it is a run the analysis loader recognises (scripts/analysis/cp10_runs.py: Stage C tree or CP-10 tree, fedprism-
    family engines or the original engine);
  * its seed (from the run's own manifest / run_meta.json) is a Stage D seed, 10-14;
  * it carries a Stage D job tag (FEDPRISM_RUN_TAG 'sd<job>_<slurm job>_<arm>', set only by stage_d_pack.sbatch);
  * it is not complete: fewer logged rounds than the config's round count (no final round in rounds.jsonl; for the
    original engine, in exp_log.txt).
Seeds 0-9 (development and earlier confirmation runs) and every complete run are never selected.
The folder removed is the run's own log folder (<config>_<timestamp>[_tag]); for the fedprism-family engines that is
the parent of prism_<tag>, removed only when every prism* folder in it is itself selected (otherwise only the
prism_<tag> folder is removed).

  python scripts/stage_d/incomplete_runs.py log/            # list with sizes; writes log/stage_d_incomplete.txt
  python scripts/stage_d/incomplete_runs.py log/ --delete   # deletes exactly the folders in that list, each
                                                            # re-checked against the rules above first
"""
import argparse
import os
import re
import shutil
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import registry as R  # noqa: E402

sys.path.insert(0, os.path.join(R.REPO, 'scripts', 'analysis'))
from cp10_runs import describe, discover  # noqa: E402

SEEDS = set(R.SEEDS_FULL)
TAG = re.compile(r'(?:/prism_|_)sd\d+_\d+_[^/]+$')
LIST = 'stage_d_incomplete.txt'


def size_of(p):
    tot = 0
    for d, _, files in os.walk(p):
        for f in files:
            try:
                tot += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return tot


def selected(paths):
    """{folder to delete: (run dir, setting, arm, seed, rounds logged, rounds expected)}"""
    runs = {}
    for d in discover(paths):
        r = describe(d)
        if r is None or r['seed'] not in SEEDS or r['complete'] or not TAG.search(str(r['path'])):
            continue
        if r['expected_rounds'] is None:
            continue
        runs[Path(r['path'])] = r
    out = {}
    for p, r in runs.items():
        target = p
        if p.name.startswith('prism'):
            parent = p.parent
            sibs = [c for c in parent.iterdir() if c.is_dir() and c.name.startswith('prism')]
            if all(c.resolve() in runs for c in sibs):
                target = parent
        out[target] = (p, r['setting'], r['arm'], r['seed'], r['n_rounds'], r['expected_rounds'])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('log', nargs='?', default='log')
    ap.add_argument('--delete', action='store_true')
    a = ap.parse_args(argv)
    lst = os.path.join(a.log, LIST)
    sel = selected([a.log])
    if not a.delete:
        total = 0
        lines = []
        for t in sorted(sel):
            _, s, arm, seed, n, e = sel[t]
            b = size_of(t)
            total += b
            lines.append(f'{t}\t{b}\t{s}\t{arm}\tseed {seed}\t{n}/{e} rounds')
            print(f'{b / 2**20:10.1f} MiB  {s} {arm} seed {seed} {n}/{e} rounds  {t}')
        with open(lst, 'w') as f:
            f.write(''.join(x + '\n' for x in lines))
        print(f'== {len(sel)} incomplete Stage D run folders, {total / 2**30:.2f} GiB in total; list: {lst}')
        print('== nothing deleted; delete exactly these with: python scripts/stage_d/incomplete_runs.py '
              f'{a.log} --delete')
        return 0
    if not os.path.exists(lst):
        print(f'!! {lst} not found: list first (without --delete)')
        return 2
    listed = [Path(x.split('\t')[0]) for x in open(lst) if x.strip()]
    freed = n = 0
    for t in listed:
        if t not in sel:
            print(f'!! skipped (no longer an incomplete Stage D run, or gone): {t}')
            continue
        b = size_of(t)
        shutil.rmtree(t)
        freed += b
        n += 1
        print(f'deleted {t} ({b / 2**20:.1f} MiB)')
    os.remove(lst)
    print(f'== deleted {n} of {len(listed)} listed folders, {freed / 2**30:.2f} GiB freed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
