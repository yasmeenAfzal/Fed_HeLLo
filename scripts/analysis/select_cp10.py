"""CP-10d selection of the FedPRISM temporal stage, exactly as pre-registered in docs/PRISM.md (section
"Selection protocol"). Reads the runs; uses ONLY the validation hold-out to choose; prints test accuracy only
after the choice is printed.

Usage:
  python scripts/analysis/select_cp10.py log/                 # any path accepted by cp10_runs.discover
  python scripts/analysis/select_cp10.py log/ --rounds 100 --seeds 0 1 2
  python scripts/analysis/select_cp10.py log/ --protocol s2b     # CP-10d 0012: S2 vs S2b, seeds 0-4

Rules (do not change after the runs have started):
  candidates  fedprism_kalman_v1 (runs of cp10_fedprism.yaml made before 0010), fedprism_s1, fedprism_s2, fedprism_nokalman, fedprism_nokalman_step055
  settings    main, budget_3_6_12;  seeds 0, 1, 2;  every run complete (>= --rounds rounds)
  score       pooled mean over the 6 (setting, seed) runs of the mean val accuracy of the last 10 rounds
  eligible    no collapse: no evaluation round > 2 (0-based round index) with val_stats.n_classes_pred == 1
  choice      highest score among eligible candidates; if the best two eligible scores differ by less than
              TIE (0.001), the simpler one wins, in the order of SIMPLICITY below
  --protocol s2b (pre-registered 2026-12-13, docs/PRISM.md "S2b"): candidates fedprism_s2, fedprism_s2b; seeds
              0-4; same score, no-collapse rule and TIE; a tie goes to fedprism_s2b (simpler fallback)
  --protocol s2c (pre-registered 2026-12-14, docs/PRISM.md "S2c"): candidates fedprism_s2, fedprism_s2b,
              fedprism_s2c; settings main, budget_3_6_12, k5; seeds 0-4 (15 runs per candidate); same score,
              no-collapse rule and TIE; tie order S2b, S2c, S2. --protocol s2b_k5: the same without S2c (used if the
              pre-registered hypothesis H is not supported by the diagnosis). Supersedes --protocol s2b.
  --protocol prism_d_beta | prism_d_beta_s2b | prism_d_beta_s2j (pre-registered 2026-12-14, docs/PRISM.md "FedPRISM-D"): beta grid
              0 / .25 / .5 / .75 / .9 on the S2 or the S2b base (the S2 vs S2b winner) at sweep_E5, seed 0; same
              score and no-collapse rule; ties go to the smaller beta
  --protocol s2j (pre-registered 2026-12-14, docs/PRISM.md "S2j", the last method change): S2j alone on main,
              budget_3_6_12, k5, seeds 0-4; the existing S2 and S2b runs of the same (setting, seed) are reused for
              comparison only. ACCEPT S2j only if it has no collapse (rule above) AND its pooled val >= max(pooled val
              of S2, pooled val of S2b) (no tie margin). Otherwise FedPRISM := S2 for the paper and budget / k5 are
              reported as limitations.
  refusal     any missing or incomplete run, missing val accuracy or val_stats, or a (setting, seed) group whose
              candidates ran on different GPU types: no choice is printed (exit code 2)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import load_runs  # noqa: E402

CANDIDATES = ['fedprism_kalman_v1', 'fedprism_s1', 'fedprism_s2', 'fedprism_nokalman', 'fedprism_nokalman_step055']
SETTINGS = ['main', 'budget_3_6_12']
SIMPLICITY = ['fedprism_nokalman', 'fedprism_nokalman_step055', 'fedprism_s1', 'fedprism_s2b', 'fedprism_s2c',
              'fedprism_s2', 'fedprism_s2j', 'fedprism_kalman_v1',
              'fedprism_d_b025', 'fedprism_d_b05', 'fedprism_d_b075', 'fedprism_d_b09',   # beta = 0 is the plain arm
              'fedprism_s2b_d_b025', 'fedprism_s2b_d_b05', 'fedprism_s2b_d_b075', 'fedprism_s2b_d_b09',
              'fedprism_s2j_d_b025', 'fedprism_s2j_d_b05', 'fedprism_s2j_d_b075', 'fedprism_s2j_d_b09']
PROTOCOLS = {   # name: (candidates, seeds, settings)
    'cp10d': (CANDIDATES, [0, 1, 2], SETTINGS),
    's2b': (['fedprism_s2', 'fedprism_s2b'], [0, 1, 2, 3, 4], SETTINGS),                     # 0012, superseded
    's2c': (['fedprism_s2', 'fedprism_s2b', 'fedprism_s2c'], [0, 1, 2, 3, 4], ['main', 'budget_3_6_12', 'k5']),
    's2b_k5': (['fedprism_s2', 'fedprism_s2b'], [0, 1, 2, 3, 4], ['main', 'budget_3_6_12', 'k5']),   # if H fails
    # CP-10d 0016: FedPRISM-D beta on the grid {0, .25, .5, .75, .9}; beta 0 = the base arm itself. One protocol per
    # base; the one matching the S2 vs S2b winner is used (docs/PRISM.md "FedPRISM-D").
    'prism_d_beta': (['fedprism_s2', 'fedprism_d_b025', 'fedprism_d_b05', 'fedprism_d_b075', 'fedprism_d_b09'],
                     [0], ['sweep_E5']),
    'prism_d_beta_s2b': (['fedprism_s2b', 'fedprism_s2b_d_b025', 'fedprism_s2b_d_b05', 'fedprism_s2b_d_b075',
                          'fedprism_s2b_d_b09'], [0], ['sweep_E5']),
    'prism_d_beta_s2j': (['fedprism_s2j', 'fedprism_s2j_d_b025', 'fedprism_s2j_d_b05', 'fedprism_s2j_d_b075',
                          'fedprism_s2j_d_b09'], [0], ['sweep_E5']),   # 0020: used if S2j is accepted
}
S2J_PROTOCOL = (['fedprism_s2j'], ['fedprism_s2', 'fedprism_s2b'], [0, 1, 2, 3, 4], ['main', 'budget_3_6_12', 'k5'])
TIE = 0.001
COLLAPSE_AFTER = 2


def last10(ev, key):
    v = [e[key] for e in ev if e.get(key) is not None]
    return float(np.mean(v[-10:])) if len(v) >= 10 else None


def collapsed_rounds(ev):
    return [e['round'] for e in ev if e['round'] > COLLAPSE_AFTER and (e.get('val_stats') or {}).get('n_classes_pred') == 1]


def select(runs, seeds, n_rounds, out=print, candidates=None, settings=None):
    CANDIDATES = candidates or globals()['CANDIDATES']
    SETTINGS = settings or globals()['SETTINGS']
    problems, score, rows, collapse = [], {}, {}, {}
    for (s, k) in [(s, k) for s in SETTINGS for k in seeds]:
        gpus = set()
        for a in CANDIDATES:
            r = runs.get((s, a, k))
            if r is None:
                problems.append(f'MISSING {s}/{a}/seed {k}')
                continue
            if r['n_rounds'] < n_rounds:
                problems.append(f'INCOMPLETE {s}/{a}/seed {k}: {r["n_rounds"]} of {n_rounds} rounds')
                continue
            v = last10(r['ev'], 'val_acc')
            if v is None:
                problems.append(f'NO VAL {s}/{a}/seed {k}')
                continue
            if not any(e.get('val_stats') for e in r['ev']):
                problems.append(f'NO val_stats {s}/{a}/seed {k} (collapse cannot be checked)')
            rows[(s, a, k)] = v
            collapse.setdefault(a, []).extend(f'{s}/seed {k}/round {t}' for t in collapsed_rounds(r['ev']))
            gpus.add(r['gpu'])
        gpus.discard(None)
        if len(gpus) > 1:
            problems.append(f'GPU MIX {s}/seed {k}: {sorted(gpus)}')
    for p in problems:
        out('REFUSED: ' + p)
    if problems:
        return None
    out(f'{"candidate":28s} ' + ' '.join(f'{s[:6]}/s{k}' for s in SETTINGS for k in seeds) + '   pooled  collapse')
    for a in CANDIDATES:
        vals = [rows[(s, a, k)] for s in SETTINGS for k in seeds]
        score[a] = float(np.mean(vals))
        c = collapse.get(a, [])
        out(f'{a:28s} ' + ' '.join(f'{v:9.4f}' for v in vals) + f'   {score[a]:.4f}  '
            + ('none' if not c else f'{len(c)} round(s): ' + ', '.join(c[:5]) + (' ...' if len(c) > 5 else '')))
    eligible = sorted([a for a in CANDIDATES if not collapse.get(a)], key=lambda a: -score[a])
    if not eligible:
        out('NO ELIGIBLE CANDIDATE: every candidate collapsed at least once. No choice.')
        return None
    best = eligible[0]
    if len(eligible) > 1 and score[eligible[0]] - score[eligible[1]] < TIE:
        tied = [a for a in eligible if score[eligible[0]] - score[a] < TIE]
        best = min(tied, key=SIMPLICITY.index)
        out(f'TIE (< {TIE}) between {tied}: the simpler one is chosen')
    out(f'CHOSEN: {best} (pooled val {score[best]:.4f})')
    return best


def accept_s2j(runs, seeds, n_rounds, out=print):
    """--protocol s2j. Returns 'fedprism_s2j' (accepted), 'fedprism_s2' (rejected: S2 for the paper) or None
    (refused: missing / incomplete runs or a device-model mix)."""
    (cand,), refs, _, settings = S2J_PROTOCOL
    arms = [cand] + refs
    problems, rows, collapse = [], {}, []
    for s in settings:
        for k in seeds:
            gpus = set()
            for a in arms:
                r = runs.get((s, a, k))
                if r is None:
                    problems.append(f'MISSING {s}/{a}/seed {k}')
                    continue
                if r['n_rounds'] < n_rounds:
                    problems.append(f'INCOMPLETE {s}/{a}/seed {k}: {r["n_rounds"]} of {n_rounds} rounds')
                    continue
                v = last10(r['ev'], 'val_acc')
                if v is None:
                    problems.append(f'NO VAL {s}/{a}/seed {k}')
                    continue
                if a == cand:
                    if not any(e.get('val_stats') for e in r['ev']):
                        problems.append(f'NO val_stats {s}/{a}/seed {k} (collapse cannot be checked)')
                    collapse.extend(f'{s}/seed {k}/round {t}' for t in collapsed_rounds(r['ev']))
                rows[(s, a, k)] = v
                gpus.add(r['gpu'])
            gpus.discard(None)
            if len(gpus) > 1:
                problems.append(f'GPU MIX {s}/seed {k}: {sorted(gpus)}')
    for p in problems:
        out('REFUSED: ' + p)
    if problems:
        return None
    pooled = {a: float(np.mean([rows[(s, a, k)] for s in settings for k in seeds])) for a in arms}
    out(f'{"arm":16s} ' + ' '.join(f'{s[:6]}/s{k}' for s in settings for k in seeds) + '   pooled')
    for a in arms:
        out(f'{a:16s} ' + ' '.join(f'{rows[(s, a, k)]:9.4f}' for s in settings for k in seeds) + f'   {pooled[a]:.4f}')
    bar = max(pooled[a] for a in refs)
    c1 = not collapse
    c2 = pooled[cand] >= bar
    out(f'no collapse: {"yes" if c1 else "NO, " + str(len(collapse)) + " round(s): " + ", ".join(collapse[:5])}')
    out(f'pooled val {pooled[cand]:.4f} >= max(S2, S2b) {bar:.4f}: {"yes" if c2 else "NO"}')
    if c1 and c2:
        out('ACCEPTED: fedprism_s2j is FedPRISM (frozen; confirmation on fresh seeds 5-9)')
        return cand
    out('REJECTED: S2j is not accepted. FedPRISM := fedprism_s2 for the paper; budget_3_6_12 and k5 are reported '
        'as limitations (frozen; confirmation on fresh seeds 5-9)')
    return 'fedprism_s2'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--rounds', type=int, default=100)
    ap.add_argument('--protocol', choices=sorted(PROTOCOLS) + ['s2j'], default='cp10d')
    ap.add_argument('--seeds', type=int, nargs='+', default=None, help="default: the protocol's seeds")
    a = ap.parse_args()
    if a.protocol == 's2j':
        cands, refs, seeds, settings = S2J_PROTOCOL
        seeds = a.seeds if a.seeds is not None else seeds
        runs = load_runs(a.paths)
        if accept_s2j(runs, seeds, a.rounds) is None:
            sys.exit(2)
        print('\nTest accuracy (mean of the last 10 rounds), reported AFTER the decision, not used for it:')
        for s in settings:
            for c in cands + refs:
                t = [last10(runs[(s, c, k)]['ev'], 'test_acc') for k in seeds]
                t = [x for x in t if x is not None]
                print(f'  {s:14s} {c:16s} ' + (f'{np.mean(t):.4f} +- {np.std(t):.4f} (n={len(t)})' if t else 'n/a'))
        return
    cands, seeds, settings = PROTOCOLS[a.protocol]
    a.seeds = a.seeds if a.seeds is not None else seeds
    runs = load_runs(a.paths)
    best = select(runs, a.seeds, a.rounds, candidates=cands, settings=settings)
    if best is None:
        sys.exit(2)
    print('\nTest accuracy (mean of the last 10 rounds), reported AFTER the choice, not used for it:')
    for s in settings:
        for c in cands:
            t = [last10(runs[(s, c, k)]['ev'], 'test_acc') for k in a.seeds]
            t = [x for x in t if x is not None]
            print(f'  {s:14s} {c:28s} ' + (f'{np.mean(t):.4f} +- {np.std(t):.4f} (n={len(t)})' if t else 'n/a'))


if __name__ == '__main__':
    main()
