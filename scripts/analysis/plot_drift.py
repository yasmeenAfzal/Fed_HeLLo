"""CP-10d 0008: tables and plots of the drift metrics (drift.jsonl, written when prism_drift is on).

Usage:
  python scripts/analysis/plot_drift.py log/ --out drift_plots/            # every run that has drift.jsonl
  python scripts/analysis/plot_drift.py log/ --settings sweep_E1 sweep_E3 sweep_E5 sweep_E7 --out drift_plots/

Writes (per stress variant: plain and _lr2x):
  global_drift_vs_round.png   1 - cos(applied, oracle aggregate) per round, one panel per E, one line per arm
  drift_vs_E.png              mean over rounds of global_drift (1 - cos and rel. error), mean client rel_drift_all,
                              mean dispersion, against E, one line per arm
  epoch_curve.png             client rel_drift_all after each local epoch (mean over clients and rounds), per E
and prints the table behind drift_vs_E.png. Numbers are read from the logs only.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import jl, load_runs  # noqa: E402

_SW = re.compile(r'^sweep_E(\d+)(.*)$')


def mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def summarise(rows):
    ep = {}
    for r in rows:
        for c in r['clients']:
            for e in c['epochs']:
                ep.setdefault(e['epoch'], []).append(e['rel_drift_all'])
    return {
        'g_1mcos': mean([r['global_drift']['one_minus_cos'] for r in rows]),
        'g_rel': mean([r['global_drift']['rel_err'] for r in rows]),
        'agg_rel': mean([r['agg_err']['rel_err'] for r in rows]),
        'c_rel_all': mean([r.get('mean_rel_drift_all') for r in rows]),
        'c_rel_tr': mean([r.get('mean_rel_drift_trained') for r in rows]),
        'disp': mean([r.get('mean_dispersion') for r in rows]),
        'epoch_curve': {k: mean(v) for k, v in sorted(ep.items())},
        'per_round': [r['global_drift']['one_minus_cos'] for r in rows],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--settings', nargs='*', default=None)
    ap.add_argument('--out', default='drift_plots')
    a = ap.parse_args()
    runs = load_runs(a.paths)
    data = {}
    for (s, arm, seed), r in runs.items():
        if a.settings and s not in a.settings:
            continue
        rows = jl(Path(r['path']) / 'drift.jsonl')
        if not rows:
            continue
        m = _SW.match(s)
        E, variant = (int(m.group(1)), m.group(2) or 'base') if m else (None, s)
        data[(variant, E, arm, seed)] = summarise(rows)
        if not r['complete']:
            print(f'WARNING: {s}/{arm}/seed {seed} is incomplete ({r["n_rounds"]} rounds); its numbers are partial')
    if not data:
        print('no run with drift.jsonl found')
        return
    cols = ('g_1mcos', 'g_rel', 'agg_rel', 'c_rel_all', 'c_rel_tr', 'disp')
    print(f'{"variant":10s} {"E":>3s} {"arm":28s} {"seed":>4s} ' + ' '.join(f'{c:>10s}' for c in cols))
    for (v, E, arm, seed), d in sorted(data.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0, kv[0][2], kv[0][3])):
        print(f'{v:10s} {str(E):>3s} {arm:28s} {seed:4d} '
              + ' '.join('       n/a' if d[c] is None else f'{d[c]:10.4f}' for c in cols))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not available: table only')
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for v in sorted(set(k[0] for k in data)):
        Es = sorted(set(k[1] for k in data if k[0] == v and k[1] is not None))
        arms = sorted(set(k[2] for k in data if k[0] == v))
        if not Es:
            continue
        tag = '' if v == 'base' else v
        fig, axs = plt.subplots(1, len(Es), figsize=(4 * len(Es), 3.2), squeeze=False)
        for ax, E in zip(axs[0], Es):
            for arm in arms:
                for (vv, EE, aa, sd), d in data.items():
                    if (vv, EE, aa) == (v, E, arm):
                        ax.plot(d['per_round'], label=f'{arm} s{sd}', lw=1)
            ax.set_title(f'E={E}')
            ax.set_xlabel('round')
            ax.set_ylabel('1 - cos(applied, oracle)')
        axs[0][0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out / f'global_drift_vs_round{tag}.png', dpi=130)
        plt.close(fig)
        fig, axs = plt.subplots(1, 4, figsize=(16, 3.2))
        for ax, (c, lab) in zip(axs, (('g_1mcos', 'global 1 - cos'), ('g_rel', 'global rel. error'),
                                      ('c_rel_all', 'client rel_drift_all'), ('disp', 'client dispersion'))):
            for arm in arms:
                ys = [mean([d[c] for (vv, EE, aa, _), d in data.items() if (vv, EE, aa) == (v, E, arm)]) for E in Es]
                ax.plot(Es, [np.nan if y is None else y for y in ys], marker='o', label=arm)
            ax.set_xlabel('local epochs E')
            ax.set_title(lab)
        axs[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f'drift_vs_E{tag}.png', dpi=130)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for E in Es:
            for arm in arms:
                curves = [d['epoch_curve'] for (vv, EE, aa, _), d in data.items() if (vv, EE, aa) == (v, E, arm)]
                if curves:
                    ks = sorted(curves[0])
                    ax.plot([k + 1 for k in ks], [mean([cv.get(k) for cv in curves]) for k in ks], marker='.',
                            label=f'E={E} {arm}')
        ax.set_xlabel('local epoch')
        ax.set_ylabel('client rel_drift_all')
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out / f'epoch_curve{tag}.png', dpi=130)
        plt.close(fig)
    print(f'plots written to {out}/')


if __name__ == '__main__':
    main()
