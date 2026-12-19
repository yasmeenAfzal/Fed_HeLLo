"""Pre-registered significance analysis for the CP-10 comparisons (docs/PRISM.md, "Significance bar",
written 2026-12-13 before any paired baseline re-run result existed). Used by compare_cp10.py and runnable alone.

Usage:
  python scripts/analysis/significance.py log/                 # every comparison, every setting
  python scripts/analysis/significance.py log/ --power-only    # measured SDs and minimum detectable margins

Endpoint: test accuracy, mean of the last 10 rounds, paired by (setting, seed). A pair enters only if both runs
are complete, made with the 0007c flags (RNG-isolated evaluation) and ran on the same device model.

Primary claim, per setting (main, budget_3_6_12, k5, r500): FedPRISM (S2) vs Fed-HeLLo. SIGNIFICANT only if ALL of
  a) mean paired margin >= MARGIN (0.010, one accuracy point);
  b) one-sided paired t-test p < ALPHA (0.05) after Holm correction across the primary settings;
  c) the bootstrap 95% CI of the mean paired margin has a lower bound > 0.
  The one-sided Wilcoxon signed-rank p is reported (not part of the verdict).
Secondary claims (each with the same rules, Holm across settings within the claim):
  (i)   pooled: paired over all (setting, seed) pairs (verdict); a DerSimonian-Laird random-effects estimate over
        settings is reported for information;
  (ii)  FedPRISM vs fedprism_nokalman (value of the temporal stage);
  (iii) FedPRISM vs fedhello_fedavgm_m05 and vs fedhello_fedavgm_m09;
  (iv)  FedPRISM vs FedHera and Fed-PLoRA arms, when such runs exist (arm names starting 'fedhera' / 'fedplora').
Confirmation (CP-10d 0020, docs/PRISM.md "S2j"): after the S2j decision FedPRISM is frozen, and every final claim
is run on fresh seeds 5-9; the bar above applies to those runs only (--confirmation --fedprism <frozen arm>).
Seeds 0-4 are development results.
Stage D (CP-10d 0035, docs/STAGE_D.md): `--stage-d` runs scripts/stage_d/stats.py: per baseline, FedPRISM (the
recorded B4 winner) - B on the main setting of each of the 5 datasets, Holm across the datasets, the same bar;
secondary families; verdicts withheld until a family is complete; power per dataset.
Power: from the MEASURED SD of paired differences per setting, the smallest margin detectable with 80% power by
the one-sided paired t-test at N_PLAN (5) seeds, at alpha 0.05 and at the Holm first-step alpha 0.05/4.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import FEDPRISM, is_paired, load_runs  # noqa: E402

MARGIN = 0.010
ALPHA = 0.05
POWER = 0.80
N_PLAN = 5
BOOT = 10000
BOOT_SEED = 0
PRIMARY_SETTINGS = ['main', 'budget_3_6_12', 'k5', 'r500']
REFERENCE = 'fedhello'
CONFIRMATION_SEEDS = [5, 6, 7, 8, 9]   # CP-10d 0020: fresh seeds no selection used; the claims are made on these only
# CP-10d 0021 (2026-12-15): confirmation settings (no hold-out, test every round) and their fresh seeds (r500: 5-7);
# primary family: FedPRISM (S2) - fedhello_original and FedPRISM (S2) - fedhello_fixed, each Holm over the 4 settings.
CONFIRMATION = {'confirm_main': [5, 6, 7, 8, 9], 'confirm_budget_3_6_12': [5, 6, 7, 8, 9],
                'confirm_k5': [5, 6, 7, 8, 9], 'confirm_r500': [5, 6, 7]}
CONFIRMATION_REFS = ['fedhello_original', 'fedhello_fixed']


# ---------------------------------------------------------------------------------------------- statistics
def last10(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs[-10:])) if xs else None


def t_one_sided(d):
    """(t, one-sided p for mean > 0); (None, None) with fewer than 2 values."""
    d = np.asarray(d, dtype=float)
    if d.size < 2:
        return None, None
    sd = d.std(ddof=1)
    if sd == 0:
        return None, (0.0 if d.mean() > 0 else 1.0)
    from scipy.stats import t as tdist
    t = float(d.mean() / (sd / np.sqrt(d.size)))
    return t, float(tdist.sf(t, d.size - 1))


def wilcoxon_one_sided(d):
    d = np.asarray(d, dtype=float)
    if d.size < 2 or np.all(d == 0):
        return None
    from scipy.stats import wilcoxon
    return float(wilcoxon(d, alternative='greater').pvalue)


def bootstrap_ci(d, level=0.95, n_boot=BOOT, seed=BOOT_SEED):
    """Percentile bootstrap CI of the mean (fixed generator, so the result is reproducible)."""
    d = np.asarray(d, dtype=float)
    if d.size < 2:
        return None, None
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def holm(ps):
    """Holm-adjusted p-values, same order; None stays None."""
    idx = sorted([i for i, p in enumerate(ps) if p is not None], key=lambda i: ps[i])
    m, out, run = len(idx), list(ps), 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (m - r) * ps[i]))
        out[i] = run
    return out


def dersimonian_laird(groups):
    """Random-effects pooled mean over settings: groups = list of paired-difference arrays (n >= 2 each).
    Returns (estimate, se, tau2) or (None, None, None)."""
    g = [np.asarray(x, dtype=float) for x in groups if len(x) >= 2]
    if len(g) < 2:
        return None, None, None
    y = np.array([x.mean() for x in g])
    v = np.array([x.var(ddof=1) / x.size for x in g])
    if np.any(v <= 0):
        return None, None, None
    w = 1 / v
    ybar = (w * y).sum() / w.sum()
    Q = (w * (y - ybar) ** 2).sum()
    tau2 = max(0.0, (Q - (len(g) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (v + tau2)
    est = (ws * y).sum() / ws.sum()
    return float(est), float(np.sqrt(1 / ws.sum())), float(tau2)


def power_paired_t(delta, sd, n, alpha):
    """Power of the one-sided paired t-test for true mean difference delta."""
    from scipy.stats import nct, t as tdist
    if n < 2 or sd <= 0:
        return None
    crit = tdist.ppf(1 - alpha, n - 1)
    return float(nct.sf(crit, n - 1, delta / (sd / np.sqrt(n))))


def mde(sd, n=N_PLAN, alpha=ALPHA, power=POWER):
    """Smallest true mean difference detected with the given power (bisection on power_paired_t)."""
    if sd is None or sd <= 0 or n < 2:
        return None
    lo, hi = 0.0, 50 * sd
    for _ in range(100):
        mid = (lo + hi) / 2
        if power_paired_t(mid, sd, n, alpha) < power:
            lo = mid
        else:
            hi = mid
    return hi


def seeds_needed(sd, margin=MARGIN, alpha=ALPHA, power=POWER, n_max=50):
    for n in range(2, n_max + 1):
        if power_paired_t(margin, sd, n, alpha) >= power:
            return n
    return None


# ---------------------------------------------------------------------------------------------- pairing
def paired(R, arm, ref, key='test_acc'):
    """R = {(arm, seed): run} of ONE setting -> ({seed: diff}, {seed: reason skipped})."""
    seeds = sorted({k for _, k in R})
    d, skipped = {}, {}
    for k in seeds:
        a, b = R.get((arm, k)), R.get((ref, k))
        if a is None or b is None:
            if a is not None or b is not None:
                skipped[k] = 'missing ' + (ref if a is not None else arm)
            continue
        if not (a['complete'] and b['complete']):
            skipped[k] = 'incomplete'
        elif not (is_paired(a) and is_paired(b)):
            skipped[k] = 'NOT PAIRED (pre-0007c)'
        elif a['model'] != b['model']:
            skipped[k] = f'device models differ ({a["model"]} vs {b["model"]})'
        else:
            p = last10([e.get(key) for e in a['ev']])
            q = last10([e.get(key) for e in b['ev']])
            if p is None or q is None:
                skipped[k] = 'no accuracy'
            else:
                d[k] = p - q
    return d, skipped


def test_row(d, p_adj):
    v = np.array(list(d.values()), dtype=float)
    t, p = t_one_sided(v)
    lo, hi = bootstrap_ci(v)
    row = {'n': int(v.size), 'diffs': [float(x) for x in v], 'mean': float(v.mean()) if v.size else None,
           'sd': float(v.std(ddof=1)) if v.size >= 2 else None, 't': t, 'p': p, 'p_holm': p_adj,
           'wilcoxon_p': wilcoxon_one_sided(v), 'ci_lo': lo, 'ci_hi': hi}
    if v.size < 2 or p_adj is None:
        row['verdict'] = 'NOT TESTABLE'
    else:
        ok = row['mean'] >= MARGIN and p_adj < ALPHA and lo is not None and lo > 0
        row['verdict'] = 'SIGNIFICANT' if ok else 'NOT SIGNIFICANT'
    return row


def claim(by_setting, arm, ref, settings=PRIMARY_SETTINGS):
    """Per-setting rows (Holm across settings) + pooled row for one comparison arm vs ref."""
    diffs, skipped = {}, {}
    for s in settings:
        diffs[s], skipped[s] = paired(by_setting.get(s, {}), arm, ref)
    ps = [t_one_sided(list(diffs[s].values()))[1] for s in settings]
    adj = holm(ps)
    rows = {s: test_row(diffs[s], pa) for s, pa in zip(settings, adj)}
    allpairs = {(s, k): x for s in settings for k, x in diffs[s].items()}
    pooled = test_row(allpairs, t_one_sided(list(allpairs.values()))[1])
    pooled['random_effects'] = dersimonian_laird([list(diffs[s].values()) for s in settings])
    return rows, pooled, skipped


def comparisons(by_setting, fp=None, confirmation=False):
    fp = fp or FEDPRISM
    arms = {a for R in by_setting.values() for a, _ in R}
    if confirmation:
        out = [('PRIMARY', fp, r) for r in CONFIRMATION_REFS] + \
              [('secondary (iii) FedAvgM', fp, 'fedhello_fedavgm_m05'), ('secondary (iii) FedAvgM', fp, 'fedhello_fedavgm_m09')]
        for a in ['fedhera_m1', 'fedhera_m2'] + sorted(x for x in arms if x.startswith('fedplora')):
            out.append(('secondary (iv) other baselines', fp, a))
        return out
    out = [('PRIMARY', fp, REFERENCE),
           ('secondary (ii) temporal stage', fp, 'fedprism_nokalman'),
           ('secondary (iii) FedAvgM', fp, 'fedhello_fedavgm_m05'),
           ('secondary (iii) FedAvgM', fp, 'fedhello_fedavgm_m09')]
    for a in sorted(arms):
        if (a.startswith('fedhera') or a.startswith('fedplora')) and 'prismagg' not in a:
            out.append(('secondary (iv) other baselines', fp, a))
    return out


def _f(x, fmt='+.4f'):
    return '-' if x is None else format(x, fmt)


def report(by_setting, out=print, fp=None, confirmation=False):
    fp = fp or FEDPRISM
    settings = list(CONFIRMATION) if confirmation else PRIMARY_SETTINGS
    out(f'\n################ significance (pre-registered, docs/PRISM.md): margin >= {MARGIN:.3f}, one-sided paired '
        f't-test p_holm < {ALPHA} (Holm across {", ".join(settings)}), bootstrap 95% CI lower bound > 0')
    out(f'  FedPRISM = {fp}; endpoint: test accuracy, mean of the last 10 rounds; pairs by (setting, seed)')
    results = {}
    for label, arm, ref in comparisons(by_setting, fp, confirmation):
        rows, pooled, skipped = claim(by_setting, arm, ref, settings)
        results[(arm, ref)] = (rows, pooled)
        out(f'  -- {label}: {arm} - {ref}')
        if confirmation:   # CP-10d 0025: the pre-registered family is every confirmation seed of every setting
            have = {st: rows[st]['n'] for st in settings}
            want = {st: len(CONFIRMATION[st]) for st in settings}
            if have != want:
                for st in settings:
                    rows[st]['verdict'] = 'WITHHELD'
                pooled['verdict'] = 'WITHHELD'
                out(f'     FAMILY INCOMPLETE: {sum(have.values())} of {sum(want.values())} pre-registered pairs ('
                    + ', '.join(f'{st} {have[st]}/{want[st]}' for st in settings)
                    + '); verdicts WITHHELD until every pair is complete (Holm needs the whole family)')
        for s in settings:
            for k, why in sorted(skipped[s].items()):
                out(f'     WARNING: {s} seed {k} left out: {why}')
            r = rows[s]
            out(f'     {s:14s} n={r["n"]} mean {_f(r["mean"])} sd {_f(r["sd"], ".4f")} t {_f(r["t"], ".3f")} '
                f'p {_f(r["p"], ".4f")} p_holm {_f(r["p_holm"], ".4f")} wilcoxon_p {_f(r["wilcoxon_p"], ".4f")} '
                f'CI [{_f(r["ci_lo"])}, {_f(r["ci_hi"])}] -> {r["verdict"]}')
        p = pooled
        re_ = p['random_effects']
        out(f'     {"pooled (i)" if not confirmation else "pooled (info)":14s} n={p["n"]} mean {_f(p["mean"])} t {_f(p["t"], ".3f")} p {_f(p["p"], ".4f")} '
            f'wilcoxon_p {_f(p["wilcoxon_p"], ".4f")} CI [{_f(p["ci_lo"])}, {_f(p["ci_hi"])}] -> {p["verdict"]}'
            + ('' if re_[0] is None else f'   (random effects {re_[0]:+.4f} +- {re_[1]:.4f}, tau2 {re_[2]:.2e})'))
    if confirmation:
        out('  pooled (info) rows are not pre-registered and are not claims (docs/PRISM.md "Validation clarifications").')
    out('  NOT SIGNIFICANT means the data do not support the claim at this n; it is not evidence of no effect.')
    return results


def power_report(by_setting, out=print, fp=None, confirmation=False):
    FEDPRISM = fp or globals()['FEDPRISM']
    PRIMARY_SETTINGS = list(CONFIRMATION) if confirmation else globals()['PRIMARY_SETTINGS']
    REFERENCE = CONFIRMATION_REFS[0] if confirmation else globals()['REFERENCE']
    """Measured SD of paired differences per setting and comparison, and the minimum detectable margin at N_PLAN."""
    out(f'\n################ power: minimum margin detectable with {POWER:.0%} power, one-sided paired t-test, '
        f'{N_PLAN} seeds (alpha {ALPHA} and Holm first step {ALPHA / len(PRIMARY_SETTINGS):.4f})')
    arms = sorted({a for R in by_setting.values() for a, _ in R})
    rows = []
    for s in PRIMARY_SETTINGS:
        R = by_setting.get(s, {})
        for ref in [REFERENCE] + [a for a in arms if a != FEDPRISM and a != REFERENCE]:
            d, _ = paired(R, FEDPRISM, ref)
            if len(d) < 2:
                continue
            sd = float(np.std(list(d.values()), ddof=1))
            m1, m2 = mde(sd), mde(sd, alpha=ALPHA / len(PRIMARY_SETTINGS))
            need = seeds_needed(sd, alpha=ALPHA / len(PRIMARY_SETTINGS))
            rows.append((s, ref, len(d), sd, m1, m2, need))
            out(f'  {s:14s} {FEDPRISM} - {ref:26s} n={len(d)} sd {sd:.4f}  MDE@{N_PLAN} {_f(m1, ".4f")} '
                f'(Holm-first {_f(m2, ".4f")})  seeds for MDE <= {MARGIN:.3f} at Holm-first alpha: '
                f'{need if need else "> 50"}')
    if not rows:
        out('  no paired differences with n >= 2 yet')
    return rows


def by_setting_of(runs, seeds=None):
    """seeds: a list (every setting) or a {setting: seeds} dict (only those settings)."""
    by = {}
    for (s, a, k), r in runs.items():
        if isinstance(seeds, dict):
            if s not in seeds or k not in seeds[s]:
                continue
        elif seeds is not None and k not in seeds:
            continue
        by.setdefault(s, {})[(a, k)] = r
    return by


def main():
    if '--stage-d' in sys.argv[1:]:   # CP-10d 0035: the Stage D families over the 5 datasets (scripts/stage_d/stats.py)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'stage_d'))
        import stats as stage_d_stats
        sys.exit(stage_d_stats.main([x for x in sys.argv[1:] if x != '--stage-d']))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--power-only', action='store_true')
    ap.add_argument('--fedprism', default=FEDPRISM, help='the frozen FedPRISM arm (default %(default)s)')
    ap.add_argument('--seeds', type=int, nargs='+', default=None, help='only these seeds (default: all)')
    ap.add_argument('--confirmation', action='store_true',
                    help='the pre-registered confirmation (docs/PRISM.md "S2j"): fresh seeds 5-9 only; the claims')
    a = ap.parse_args()
    if a.confirmation and a.seeds is not None:
        ap.error('--confirmation fixes the settings and seeds (docs/PRISM.md "Confirmation"); do not pass --seeds')
    seeds = CONFIRMATION if a.confirmation else a.seeds
    by = by_setting_of(load_runs(a.paths, verbose=False), seeds)
    if a.confirmation:
        print('CONFIRMATION (pre-registered): ' + '; '.join(f'{s} seeds {v}' for s, v in CONFIRMATION.items())
              + f'; FedPRISM = {a.fedprism}; primary: {a.fedprism} - ' + f' and {a.fedprism} - '.join(CONFIRMATION_REFS)
              + ', each Holm over the 4 settings. Seeds 0-4 are development results and are not used here.')
    elif seeds is None:
        print('NOTE: all seeds pooled. The pre-registered significance bar applies to the confirmation runs only '
              '(--confirmation); other output is development / descriptive.')
    if not a.power_only:
        report(by, fp=a.fedprism, confirmation=a.confirmation)
    power_report(by, fp=a.fedprism, confirmation=a.confirmation)


if __name__ == '__main__':
    main()
