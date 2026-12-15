"""CP-10d 0011: reproduction audit against the Fed-HeLLo paper (TNNLS 2025, Table II). For every run of the given
settings prints the three accuracies that differ between protocols:
  best    max test accuracy over the evaluated rounds: the score the original Fed-HeLLo code reports
          (`best_result` in main.py, from `best_test_acc` in algorithms/engine/ffm_fedavg_depthffm_fim.py)
  last10  mean test accuracy of the last 10 evaluated rounds: our pre-registered endpoint
  final   test accuracy of the last round
and whether test was evaluated every round (best is only comparable with every-round evaluation).

Reads prism runs (eval.jsonl, through cp10_runs) and original-engine runs (exp_log.txt lines
't <round>: train_loss = ..., test_acc = <acc>' under .../fedprism_cp10/<setting>/cp10_<arm>_<date>/).

Usage:
  python scripts/analysis/repro_audit.py log/                                   # setting repro_audit
  python scripts/analysis/repro_audit.py log/ --settings r500 repro_audit       # also the existing r500 runs
"""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import load_runs  # noqa: E402

_LINE = re.compile(r't\s+(\d+): train_loss = [^,]+, norm = [^,]+, test_acc = ([0-9.]+)')
_DIR = re.compile(r'fedprism_cp10/(?:(.+)/)?cp10_(.+?)_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d(?:_[^/]*)?$')


def parse_exp_log(p):
    """{round: test_acc}, best from an original-engine exp_log.txt (3 decimals, as that engine prints)."""
    acc = {}
    for line in Path(p).read_text(errors='replace').splitlines():
        m = _LINE.search(line)
        if m:
            acc[int(m.group(1))] = float(m.group(2))
    return acc, (max(acc.values()) if acc else None)


def summarise(acc, n_expected=None):
    r = sorted(acc)
    v = [acc[t] for t in r]
    every = bool(r) and r == list(range(r[0], r[-1] + 1)) and r[0] == 0
    return {'best': max(v) if v else None, 'last10': float(np.mean(v[-10:])) if v else None,
            'final': v[-1] if v else None, 'n_eval': len(v), 'every_round': every}


def audit(paths, settings=('repro_audit',), out=print):
    rows = []
    for (s, arm, k), r in sorted(load_runs(paths, verbose=False).items()):
        if s in settings and r['man'].get('engine') != 'original':   # original runs: read below from exp_log
            acc = {e['round']: e['test_acc'] for e in r['ev'] if e.get('test_acc') is not None}
            rows.append(dict(setting=s, arm=arm, seed=k, engine='fedprism', model=r['model'], **summarise(acc)))
    for p in map(Path, paths):
        for d, dirs, files in os.walk(p, followlinks=True):
            if 'exp_log.txt' not in files or 'prism' in ''.join(dirs):
                continue
            m = _DIR.search(str(Path(d).resolve()))
            if not m or (m.group(1) or '').split('/')[-1] not in settings:
                continue
            acc, _ = parse_exp_log(Path(d) / 'exp_log.txt')
            if acc:
                rows.append(dict(setting=(m.group(1) or '').split('/')[-1], arm=m.group(2), seed=None,
                                 engine='original', model='?', **summarise(acc)))
    out(f'{"setting":12s} {"arm":24s} {"seed":>4s} {"engine":9s} {"model":8s} {"best":>7s} {"last10":>7s} '
        f'{"final":>7s} {"evals":>5s} every')
    for x in rows:
        out(f'{x["setting"]:12s} {x["arm"]:24s} {str(x["seed"]):>4s} {x["engine"]:9s} {x["model"]:8s} '
            + ' '.join('      -' if x[c] is None else f'{x[c]:7.4f}' for c in ('best', 'last10', 'final'))
            + f' {x["n_eval"]:5d} {x["every_round"]}')
    out('best is the original code\'s reported score; it is comparable only with every-round evaluation.')
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--settings', nargs='+', default=['repro_audit'])
    a = ap.parse_args()
    audit(a.paths, tuple(a.settings))


if __name__ == '__main__':
    main()
