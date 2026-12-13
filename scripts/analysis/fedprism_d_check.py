"""FedPRISM-D success check, exactly as pre-registered in docs/PRISM.md "FedPRISM-D" (2026-12-14, amended the same day
before any run: rel_drift_trained is descriptive only, see the amendment there).

Usage:
  python scripts/analysis/fedprism_d_check.py log/ --arm fedprism_d_b05 [--seeds 1 2 3] [--settings sweep_E1 sweep_E5]
  python scripts/analysis/fedprism_d_check.py log/ --arm fedprism_s2b_d_b05        # S2b base (if S2b was selected)

--arm is the FedPRISM-D arm with the beta chosen by `select_cp10.py --protocol prism_d_beta` (seed 0 of sweep_E5 was
used for that choice, so the check uses seeds 1, 2, 3). For every setting, paired by seed with fedhello (both runs
complete, made with the 0007c flags, same device model), on the mean over the seeds:
  C1 global_drift.one_minus_cos (drift.jsonl, mean over all rounds: the applied server update vs the
     full-participation, all-layer oracle aggregate) is LOWER than fedhello's;
  C2 no seed of the arm has an early single-class collapse (an evaluated round 1-20 with 1 predicted class, val_stats);
  C3 val accuracy (mean of the last 10 rounds) is HIGHER than fedhello's.
SUCCESS only if C1-C3 all hold in EVERY setting given (E = 1 and E = 5). Test accuracy is printed after the verdict
and not used for it.
Descriptive only (no pass/fail): mean_rel_drift_trained and mean_rel_drift_all. BIAS: the drift oracle is the
UNCORRECTED client, so any client-side correction raises rel_drift by construction. Also descriptive: the mean over
rounds and layers of cos(u_{t-1}, applied_t) (rounds.jsonl prism_d.mean_cos_prev_dir), the staleness of the server
direction the clients used. The same table is printed (secondary, no verdict) against the frozen FedPRISM without -D and for
the SCAFFOLD ablation. Failure is reported as failure.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import FEDPRISM, is_paired, jl, load_runs  # noqa: E402


def drift_means(run):
    rows = jl(Path(run['path']) / 'drift.jsonl')
    g = [r['global_drift']['one_minus_cos'] for r in rows if (r.get('global_drift') or {}).get('one_minus_cos') is not None]
    t = [r['mean_rel_drift_trained'] for r in rows if r.get('mean_rel_drift_trained') is not None]
    a = [r['mean_rel_drift_all'] for r in rows if r.get('mean_rel_drift_all') is not None]
    return (float(np.mean(g)) if g else None), (float(np.mean(t)) if t else None), (float(np.mean(a)) if a else None)


def staleness(run):
    v = [(r.get('prism_d') or {}).get('mean_cos_prev_dir') for r in run['rounds']]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def early_single_class(run, lo=1, hi=20):
    return [e['round'] for e in run['ev'] if lo <= e['round'] <= hi
            and (e.get('val_stats') or {}).get('n_classes_pred') == 1]


def last10(run, key):
    v = [e[key] for e in run['ev'] if e.get(key) is not None]
    return float(np.mean(v[-10:])) if v else None


def metrics(run):
    g, t, a = drift_means(run)
    return {'gdrift': g, 'reldrift': t, 'reldrift_all': a, 'collapse': early_single_class(run),
            'val': last10(run, 'val_acc'), 'test': last10(run, 'test_acc'), 'stale_cos': staleness(run)}


def check(R, arm, ref, settings, seeds, out=print, verdict=True):
    ok_all, res = True, {}
    for s in settings:
        pairs, skipped = [], []
        for k in seeds:
            a, b = R.get((s, arm, k)), R.get((s, ref, k))
            if a is None or b is None:
                skipped.append(f's{k}: missing {arm if a is None else ref}')
            elif not (a['complete'] and b['complete'] and is_paired(a) and is_paired(b)):
                skipped.append(f's{k}: incomplete or not paired')
            elif a['model'] != b['model']:
                skipped.append(f's{k}: device models differ')
            else:
                pairs.append((k, metrics(a), metrics(b)))
        if skipped or not pairs:
            out(f'  {s:10s} {arm} vs {ref}: CANNOT CHECK ({"; ".join(skipped) or "no pairs"})')
            ok_all = False
            res[s] = None
            continue
        def m(i, key):
            v = [p[i][key] for p in pairs if p[i][key] is not None]
            return float(np.mean(v)) if len(v) == len(pairs) else None
        c1 = m(1, 'gdrift') is not None and m(2, 'gdrift') is not None and m(1, 'gdrift') < m(2, 'gdrift')
        c2 = not any(p[1]['collapse'] for p in pairs)
        c3 = m(1, 'val') > m(2, 'val')
        ok = c1 and c2 and c3
        ok_all &= ok
        res[s] = {'C1': c1, 'C2': c2, 'C3': c3, 'ok': ok}

        def f(key):
            a, b = m(1, key), m(2, key)
            return f'{"-" if a is None else f"{a:.4f}"} vs {"-" if b is None else f"{b:.4f}"}'
        out(f'  {s:10s} {arm} vs {ref} (seeds {[p[0] for p in pairs]}): C1 global drift 1-cos {f("gdrift")} '
            f'[{"ok" if c1 else "no"}]; C2 early collapse '
            f'{[(p[0], p[1]["collapse"][:3]) for p in pairs if p[1]["collapse"]] or "none"} [{"ok" if c2 else "no"}]; '
            f'C3 val last-10 {f("val")} [{"ok" if c3 else "no"}]' + (f' -> {"pass" if ok else "FAIL"}' if verdict else ''))
        sc = m(1, 'stale_cos')
        out(f'  {"":10s} descriptive (biased upwards for any corrected client, not pass/fail): rel drift trained '
            f'{f("reldrift")}, rel drift all {f("reldrift_all")}; staleness cos(u_t-1, applied_t) '
            + ('-' if sc is None else f'{sc:.4f}'))
        res[s]['test'] = (m(1, 'test'), m(2, 'test'))
    if verdict:
        out(f'VERDICT FedPRISM-D ({arm}) vs {ref}: {"SUCCESS" if ok_all else "NOT SUCCESSFUL"} '
            f'(all of C1-C3 required in each of {settings})')
    return ok_all, res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--arm', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--settings', nargs='+', default=['sweep_E1', 'sweep_E5'])
    a = ap.parse_args()
    R = load_runs(a.paths, verbose=False)
    print('== primary (pre-registered): vs fedhello')
    _, res = check(R, a.arm, 'fedhello', a.settings, a.seeds)
    print('== test accuracy, reported after the verdict (last-10 mean, arm vs fedhello)')
    for s, r in res.items():
        if r:
            print(f'  {s:10s} {r["test"][0]:.4f} vs {r["test"][1]:.4f}')
    s2b = a.arm.startswith('fedprism_s2b_')
    base, scaffold = ('fedprism_s2b', 'fedprism_s2b_scaffold') if s2b else (FEDPRISM, 'fedprism_scaffold')
    stages = {r['man'].get('prism', {}).get('prism_stage2') for (s, x, k), r in R.items()
              if x == a.arm and s in a.settings}
    print(f'== base estimator of {a.arm}: prism_stage2 {sorted(map(str, stages))} (expected {"s2b" if s2b else "s2"})')
    print(f'== secondary (no verdict): vs {base} without -D, and the SCAFFOLD ablation ({scaffold}) vs fedhello')
    check(R, a.arm, base, a.settings, a.seeds, verdict=False)
    check(R, scaffold, 'fedhello', a.settings, a.seeds, verdict=False)


if __name__ == '__main__':
    main()
