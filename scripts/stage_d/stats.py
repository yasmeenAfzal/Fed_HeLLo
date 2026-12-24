"""Stage D significance (CP-10d 0035, docs/STAGE_D.md; also `python scripts/analysis/significance.py --stage-d`).
Same statistics as CP-10 (scripts/analysis/significance.py): endpoint = the dataset's primary test metric (accuracy,
LEDGAR macro-F1, NI / Dolly ROUGE-L of greedy generation), mean of the last 10 rounds; paired by (setting, seed);
a pair enters only if both runs are complete, RNG-isolated and ran on the same device model.

PRIMARY: one family per baseline B in registry.PRIMARY_BASELINES (fedhello_original is fedhello_fixed on NI / Dolly):
  FedPRISM - B on the main setting of each of the 5 datasets, Holm across the 5 datasets; a claim per dataset when
  margin >= 0.010, one-sided paired t p_holm < 0.05 and bootstrap 95% CI lower bound > 0. Wilcoxon reported.
SECONDARY (same rule, each family Holm across its settings): S1 per baseline across the other splits / RoC 1:1:1 of all
  datasets; S2 per other baseline across the 5 main settings; S3 per reference across the CIFAR CP-10 settings;
  S4 (opt-in) plug-in - plain arm; S5 (opt-in, CP-10d 0044) fedhera_prismagg_m2 - each ablation arm across the
  CIFAR-100 and DomainNet-121 main settings, seeds 10-14 (amendment 2026-12-23c; 8 arms).
A family's verdicts are WITHHELD until every pre-registered pair of it is complete (Holm needs the whole family).
Best-over-rounds differences are reported next to the endpoint (not part of a verdict). FedPRISM = the recorded B4
winner (docs/B4_RECORD.json); the analysis refuses to run without it.
BLINDING (CP-10d 0049, sweep D): until every planned run of the method (the recorded winner's arm, every block) is
complete, report() and secondary_endpoints() (blind=True, always from the command line; tests of the computations
pass blind=False) print only counts of complete runs: no family row, mean, p, verdict or
per-arm endpoint of any arm, so no Stage D result is visible before the method's runs exist (this covers S4, whose
families do not involve the method, and the descriptive endpoints). Nothing else changes once they are complete.
Power (per dataset): from the MEASURED SD of paired differences of the runs given with --power-seeds (e.g. development
seeds 0-4 of Stage C runs), the minimum margin detectable at 5 seeds, alpha 0.05 and Holm-first 0.05 / 5.
"""
import argparse
from collections import defaultdict
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import registry as R  # noqa: E402

sys.path.insert(0, os.path.join(R.REPO, 'scripts', 'analysis'))
import significance as S  # noqa: E402
from cp10_runs import load_runs  # noqa: E402


def families(winner):
    """[(family name, label, method result arm, [(setting_key, baseline result arm, [seeds])...])]"""
    fp = R.result_arm(winner)
    fams = []
    for b in R.PRIMARY_BASELINES:
        fams.append(('PRIMARY', f'FedPRISM - {b}', fp,
                     [(f'{ds}/{R.MAIN[ds]}', R.result_arm(R.baseline_arm(ds, b)), R.SEEDS_FULL) for ds in R.DATASETS]))
    planned = R.jobs(winner, check=False)
    s1 = {}
    for j in planned:
        if j['block'] == 'S1' and j['arm'] != winner:
            s1.setdefault(j['arm'], {}).setdefault(j['setting_key'], set()).add(j['seed'])
    for b in R.PRIMARY_BASELINES:
        members = []
        for ds in R.DATASETS:
            arm = R.baseline_arm(ds, b)
            for key, seeds in sorted(s1.get(arm, {}).items()):
                if key.startswith(ds + '/'):
                    members.append((key, R.result_arm(arm), sorted(seeds)))
        fams.append(('SECONDARY S1', f'FedPRISM - {b} (other splits, RoC 1:1:1)', fp, members))
    for a in R.S2_ARMS:
        members = [(f'{ds}/{R.MAIN[ds]}', R.result_arm(a), R.SEEDS_FULL) for ds in R.DATASETS
                   if not (a.endswith('_original') and ds not in R.mc.ORIGINAL_OK)]
        fams.append(('SECONDARY S2', f'FedPRISM - {a}', fp, members))
    for plug, plain in R.S4_ARMS.items():   # CP-10d 0041: opt-in block; WITHHELD unless its runs exist
        fams.append(('SECONDARY S4', f'{plug} - {plain} (PRISM as a plug-in, opt-in block)', plug,
                     [(f'{ds}/{R.MAIN[ds]}', plain, R.S4_SEEDS) for ds in R.S4_DATASETS]))
    s5_ref, s5_arms = S5_OVERRIDE or (R.S5_REFERENCE, list(R.S5_ARMS))   # CP-10d 0052: re-based on the method
    for a in s5_arms:   # CP-10d 0044: opt-in ablation block; WITHHELD unless its runs exist
        fams.append(('SECONDARY S5', f'{s5_ref} - {a} (ablation of the method, opt-in block)',
                     R.result_arm(s5_ref), [(f'{ds}/{R.MAIN[ds]}', a, R.S5_SEEDS) for ds in R.S5_DATASETS]))
    for a in R.S3_ARMS:
        members = sorted({(j['setting_key'], R.result_arm(a)) for j in planned if j['block'] == 'S3'})
        members = [(k, arm, sorted({j['seed'] for j in planned if j['block'] == 'S3' and j['setting_key'] == k}))
                   for k, arm in members]
        fams.append(('SECONDARY S3', f'FedPRISM - {a} (CIFAR-100 CP-10 settings)', fp, members))
    return fams


ALL_BLOCKS = ('P', 'S1', 'S2', 'S3', 'S4', 'S5')
S5_OVERRIDE = None   # CP-10d 0052: (reference arm, [ablation arms]) of the re-based S5 block (scripts/stage_d/tuned.py)


def tuned_view(runs, b4_winner, out=print):
    """CP-10d 0052 (docs/STAGE_D.md amendment 2026-12-24c): (method, runs) for the Stage D analysis: the method is
    the adopted one; on the Stage D seeds only runs made with the recorded lrs (stage_d_tuned configs) count; S5 is the
    re-based block. None when the records are missing."""
    global S5_OVERRIDE
    import tuned as TU
    ok, why = TU.ready()
    if not ok:
        out(f'!! {why}: the Stage D analysis needs the CP-10d 0052 records')
        return None
    trec = TU.record()
    method = TU.method_def(trec)[0]
    planned, _ = TU.rewrite(R.jobs(b4_winner, check=False, blocks=ALL_BLOCKS), trec, b4_winner)
    S5_OVERRIDE = (method, sorted({j['arm'] for j in planned if j['block'] == 'S5'} - {method}))
    want = {(j['setting_key'], j['result_arm'], j['seed']): j['tuned'] for j in planned}
    seeds = set(R.SEEDS_FULL) | set(R.S5_SEEDS) | set(R.S4_SEEDS)
    # a run on a Stage D seed counts only if it was made from the config the records give it (tuned or registered)
    dropped = [k for k, r in runs.items() if k[2] in seeds and k in want and bool(r.get('tuned')) != want[k]]
    if dropped:
        out(f'  ({len(dropped)} runs on Stage D seeds without the recorded lrs are not counted, e.g. {dropped[0]})')
    return method, {k: r for k, r in runs.items() if k not in set(dropped)}


def method_status(runs, winner):
    """(complete, have, want): the planned runs of the method's arm in every block, and how many exist complete."""
    fp = R.result_arm(winner)
    want = {(j['setting_key'], j['seed']) for j in R.jobs(winner, check=False, blocks=ALL_BLOCKS)
            if j['result_arm'] == fp}
    have = {k for k in want if (k[0], fp, k[1]) in runs and runs[(k[0], fp, k[1])].get('complete')}
    return len(have) == len(want), len(have), len(want)


def blinded_counts(runs, winner, what, out=print):
    """Print only how many planned runs of each arm are complete (no metric)."""
    ok, have, want = method_status(runs, winner)
    out(f'  BLINDED ({what}): {have} of {want} planned runs of the method ({R.result_arm(winner)}) are complete; no '
        'Stage D metric of any arm is shown until all are (docs/SWEEP_D.md, CP-10d 0049)')
    n = defaultdict(lambda: [0, 0])
    for j in R.jobs(winner, check=False, blocks=ALL_BLOCKS):
        n[(j['block'], j['result_arm'])][1] += 1
        r = runs.get((j['setting_key'], j['result_arm'], j['seed']))
        if r is not None and r.get('complete'):
            n[(j['block'], j['result_arm'])][0] += 1
    for (b, a), (h, w) in sorted(n.items()):
        out(f'    {b} {a}: {h}/{w} complete')
    return ok


def best_over_rounds(run):
    xs = [e.get('test_acc') for e in run['ev'] if e.get('test_acc') is not None]
    return max(xs) if xs else None


def family_rows(runs, fp, members):
    rows, ps, diffs, best = [], [], [], []
    want = have = 0
    for key, ref, seeds in members:
        Rs = {(a, k): r for (s, a, k), r in runs.items() if s == key and k in seeds}
        d, skipped = S.paired(Rs, fp, ref)
        want += len(seeds)
        have += len(d)
        b = {}
        for k in d:
            x, y = best_over_rounds(Rs[(fp, k)]), best_over_rounds(Rs[(ref, k)])
            if x is not None and y is not None:
                b[k] = x - y
        diffs.append(d)
        best.append(b)
        ps.append(S.t_one_sided(list(d.values()))[1])
        rows.append((key, ref, skipped))
    adj = S.holm(ps)
    out = []
    for (key, ref, skipped), d, b, pa in zip(rows, diffs, best, adj):
        r = S.test_row(d, pa)
        r.update(setting=key, ref=ref, skipped=skipped,
                 best_mean=float(np.mean(list(b.values()))) if b else None)
        out.append(r)
    complete = have == want
    if not complete:
        for r in out:
            r['verdict'] = 'WITHHELD'
    return out, complete, have, want


def report(runs, winner, out=print, only=None, blind=True):
    fp = R.result_arm(winner)
    out(f'################ Stage D significance (pre-registered, docs/STAGE_D.md): FedPRISM = {winner} ({fp}); '
        f'margin >= {S.MARGIN:.3f}, one-sided paired t p_holm < {S.ALPHA}, bootstrap 95% CI lower bound > 0; '
        'endpoint: primary test metric, mean of the last 10 rounds')
    res = []
    if blind and not method_status(runs, winner)[0]:
        blinded_counts(runs, winner, 'significance', out)
        return res
    for fam, label, arm, members in families(winner):
        if only and not fam.startswith(only):
            continue
        rows, complete, have, want = family_rows(runs, arm, members)
        res.append((fam, label, rows, complete))
        out(f'  -- {fam}: {label}  (Holm across {len(members)} settings)')
        if not complete:
            out(f'     FAMILY INCOMPLETE: {have} of {want} pre-registered pairs; verdicts WITHHELD')
        for r in rows:
            for k, why in sorted(r['skipped'].items()):
                out(f'     WARNING: {r["setting"]} seed {k} left out: {why}')
            out(f'     {r["setting"]:28s} vs {r["ref"]:20s} n={r["n"]} mean {S._f(r["mean"])} sd {S._f(r["sd"], ".4f")} '
                f'p {S._f(r["p"], ".4f")} p_holm {S._f(r["p_holm"], ".4f")} wilcoxon_p {S._f(r["wilcoxon_p"], ".4f")} '
                f'CI [{S._f(r["ci_lo"])}, {S._f(r["ci_hi"])}] best-over-rounds {S._f(r["best_mean"])} -> {r["verdict"]}')
    out('  NOT SIGNIFICANT means the data do not support the claim at this n; it is not evidence of no effect.')
    return res


TARGET_FRAC, TARGET_ARM = 0.95, 'fedhera_m2'


def secondary_endpoints(runs, winner, out=print, blind=True):
    """CP-10d 0041 (docs/STAGE_D.md, amendment 2026-12-22): descriptive secondary endpoints for EVERY arm of every
    Stage D setting (blocks P, S1, S2, S3, S4, S5), no selection, no tests; complete runs of the registered seeds only.
      seed SD          sample SD (ddof 1) over seeds of the endpoint (mean of the last 10 evaluated rounds)
      worst seed       the lowest endpoint over seeds
      rounds-to-target target = 0.95 x FedHera M2's mean endpoint in the same setting; per run the first evaluated
                       round (1-based) with test metric >= target; median over the runs that reach it, and how many
                       never do ('-' where the setting has no FedHera M2, i.e. S3)
      collapse count   runs with a single predicted class at an evaluated round > 2 (test prediction statistics,
                       logged for CIFAR-100 and DomainNet-121: the B4 collapse rule on the test set); 'n/a' where no
                       prediction statistics are logged (LEDGAR, NI, Dolly-15k)
    Returns the rows."""
    planned = R.jobs(winner, check=False, blocks=('P', 'S1', 'S2', 'S3', 'S4', 'S5'))
    seeds = defaultdict(set)
    for j in planned:
        seeds[(j['setting_key'], j['result_arm'])].add(j['seed'])

    def done(key, arm):
        return [(k, runs[(key, arm, k)]) for k in sorted(seeds.get((key, arm), ()))
                if (key, arm, k) in runs and runs[(key, arm, k)].get('complete')]
    rows = []
    out('\n################ secondary endpoints (descriptive; every arm, every setting; docs/STAGE_D.md 2026-12-22)')
    if blind and not method_status(runs, winner)[0]:
        blinded_counts(runs, winner, 'secondary endpoints', out)
        return rows
    out(f'{"setting":30s} {"arm":22s} n/reg  mean    seedSD  worst   rounds-to-target (median; not reached)  collapse')
    for key in sorted({k for k, _ in seeds}):
        ref = [S.last10([e.get('test_acc') for e in r['ev']]) for _, r in done(key, TARGET_ARM)]
        ref = [x for x in ref if x is not None]
        target = TARGET_FRAC * float(np.mean(ref)) if ref else None
        for arm in sorted(a for k, a in seeds if k == key):
            rs = done(key, arm)
            ends = [S.last10([e.get('test_acc') for e in r['ev']]) for _, r in rs]
            ends = [x for x in ends if x is not None]
            rtt, never = [], 0
            if target is not None:
                for _, r in rs:
                    hit = [e['round'] + 1 for e in r['ev'] if e.get('test_acc') is not None and e['test_acc'] >= target]
                    if hit:
                        rtt.append(min(hit))
                    else:
                        never += 1
            has_stats = any(e.get('test_stats') for _, r in rs for e in r['ev'])
            coll = (sum(1 for _, r in rs if any(e['round'] > 2 and (e.get('test_stats') or {}).get('n_classes_pred') == 1
                                                for e in r['ev'])) if has_stats else None)
            row = dict(setting=key, arm=arm, n=len(ends), registered=len(seeds[(key, arm)]),
                       mean=float(np.mean(ends)) if ends else None,
                       seed_sd=float(np.std(ends, ddof=1)) if len(ends) >= 2 else None,
                       worst=float(min(ends)) if ends else None, target=target,
                       rounds_to_target=float(np.median(rtt)) if rtt else None, not_reached=never if target else None,
                       collapse=coll)
            rows.append(row)
            rtts = ('-' if target is None else f'{S._f(row["rounds_to_target"], ".1f")}; {never}')
            out(f'{key:30s} {arm:22s} {row["n"]}/{row["registered"]}  {S._f(row["mean"], ".4f")} {S._f(row["seed_sd"], ".4f")} '
                f'{S._f(row["worst"], ".4f")} {rtts:40s} {"n/a" if coll is None else coll}')
    return rows


def power(runs, winner, seeds, out=print):
    fp = R.result_arm(winner)
    a1, a2 = S.ALPHA, S.ALPHA / len(R.DATASETS)
    out(f'\n################ power per dataset (main setting): measured SD of paired differences, seeds {seeds}; '
        f'minimum margin detectable with {S.POWER:.0%} power at 5 seeds (alpha {a1}, Holm-first {a2:.3f})')
    rows = []
    for ds in R.DATASETS:
        key = f'{ds}/{R.MAIN[ds]}'
        Rs = {(a, k): r for (s, a, k), r in runs.items() if s == key and k in seeds}
        for b in R.PRIMARY_BASELINES:
            ref = R.result_arm(R.baseline_arm(ds, b))
            d, _ = S.paired(Rs, fp, ref)
            if len(d) < 2:
                out(f'  {ds:20s} {fp} - {ref:20s} n={len(d)}: not enough pairs')
                continue
            sd = float(np.std(list(d.values()), ddof=1))
            m1, m2 = S.mde(sd, n=5, alpha=a1), S.mde(sd, n=5, alpha=a2)
            need = S.seeds_needed(sd, alpha=a2)
            rows.append((ds, ref, len(d), sd, m1, m2, need))
            out(f'  {ds:20s} {fp} - {ref:20s} n={len(d)} sd {sd:.4f} MDE@5 {S._f(m1, ".4f")} (Holm-first '
                f'{S._f(m2, ".4f")}) seeds for MDE <= {S.MARGIN:.3f}: {need if need else "> 50"}')
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--family', choices=['PRIMARY', 'SECONDARY'], help='only these families')
    ap.add_argument('--power-seeds', type=int, nargs='*', default=[0, 1, 2, 3, 4])
    ap.add_argument('--b4-record', default=R.B4_RECORD)
    a = ap.parse_args(argv)
    rec, why = R.read_b4(a.b4_record)
    if rec is None:
        print(f'!! {why}: the Stage D analysis needs the recorded B4 winner')
        return 3
    runs = load_runs(a.paths, verbose=False)
    tv = tuned_view(runs, rec['winner'])
    if tv is None:
        return 3
    method, runs = tv
    report(runs, method, only=a.family)
    secondary_endpoints(runs, method)
    power(runs, method, a.power_seeds)
    return 0


if __name__ == '__main__':
    sys.exit(main())
