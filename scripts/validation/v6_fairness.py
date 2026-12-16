"""V6a (docs/VALIDATION.md): within every (setting, seed) group, every arm must see the same data split, the same
client schedule and the same shared configuration (fix flags, rounds, local epochs, LR, batch size, budgets, tiers,
evaluation protocol). Reads the run manifests and rounds.jsonl; prints every difference.

  python scripts/validation/v6_fairness.py log/ [--settings confirm_main ...]

Runs that are NOT PAIRED (cp10_runs.is_paired: made before the 0007c evaluation flags) are excluded from the check
and listed separately; they are in no paired table and no decision. Documented differences that are not failures: method-specific keys (prism_alloc, prism_agg, prism_kalman,
prism_stage2, server_momentum, server_lr, fedhera_*, prism_d_*), and the original-engine arm (fedhello_original),
whose schedule is the global np.random stream by design and whose split is checked by v6_split.py (it writes no
partition hash). Runs made before the partition hash was logged (patch 0022) are reported as 'no hash'.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts' / 'analysis'))
from cp10_runs import is_paired, load_runs  # noqa: E402

SHARED_ARGS = ['round', 'tau', 'local_lr', 'batch_size', 'num_users', 'num_selected_users', 'heterogeneous_group',
               'heterogeneous_group0_lora', 'heterogeneous_group1_lora', 'heterogeneous_group2_lora', 'lora_layer',
               'dataset', 'model', 'seed', 'lr_step_size', 'decay_weight', 'noniid_type', 'pat_num_cls', 'dir_cls_alpha',
               'dir_par_beta']
SHARED_PRISM = ['fix_freeze_match', 'fix_lr_decay', 'prism_schedule', 'prism_val_holdout', 'prism_eval_schedule',
                'prism_eval_isolate_rng', 'prism_eval_test_every', 'prism_eval_test_last', 'aggregate_head',
                'prism_drift', 'weighting']


def check(runs, settings=None, out=print):
    groups = defaultdict(dict)
    for (s, a, k), r in runs.items():
        if settings and s not in settings:
            continue
        groups[(s, k)][a] = r
    n_bad = 0
    unpaired = []
    for (s, k), arms in sorted(groups.items()):
        for a in [a for a, r in arms.items() if not is_paired(r)]:   # pre-0007c runs: in no paired table, no decision
            unpaired.append(f'{s}/{a}/seed {k} (job {arms[a].get("job")})')
            del arms[a]
        eng = {a: r for a, r in arms.items() if r['man'].get('engine') != 'original'}
        msgs = []
        for key in SHARED_ARGS:
            vals = {a: str((r['man'].get('config') or {}).get(key)) for a, r in eng.items()}
            if len(set(vals.values())) > 1:
                msgs.append(f'{key}: {vals}')
        for key in SHARED_PRISM:
            vals = {a: str((r['man'].get('prism') or {}).get(key)) for a, r in eng.items()}
            if len(set(vals.values())) > 1:
                msgs.append(f'{key}: {vals}')
        for key in ('partition_sha256', 'n_i', 'tier'):
            vals = {a: (str(r['man'].get(key))[:16] if r['man'].get(key) is not None else 'no hash') for a, r in eng.items()}
            if len(set(v for v in vals.values() if v != 'no hash')) > 1:
                msgs.append(f'{key}: {vals}')
        sched = {a: tuple(tuple(x.get('selected') or []) for x in r['rounds']) for a, r in eng.items()
                 if (r['man'].get('prism') or {}).get('prism_schedule') == 'private'}
        if len(set(sched.values())) > 1:
            msgs.append('client schedule differs: ' + ', '.join(sorted(sched)))
        orig = [a for a, r in arms.items() if r['man'].get('engine') == 'original']
        for a in orig:
            o = arms[a]
            for key in ('seed', 'round'):
                ov = (o['man'].get('config') or {}).get(key)
                ev = {str((r['man'].get('config') or {}).get(key)) for r in eng.values()}
                if eng and {str(ov)} != ev:
                    msgs.append(f'{a} {key} {ov} vs {sorted(ev)}')
        n_bad += bool(msgs)
        nohash = sum(1 for r in eng.values() if r['man'].get('partition_sha256') is None)
        out(f'  {s:22s} seed {k}: {len(arms)} arms' + (f' ({nohash} without partition hash)' if nohash else '')
            + (' -> same split, schedule and shared flags' if not msgs else ' -> DIFFERENCES: ' + ' | '.join(msgs)))
    if unpaired:
        out(f'  NOT PAIRED (pre-0007c evaluation flags; excluded from the check and from every paired table): '
            f'{len(unpaired)} run(s): ' + ', '.join(unpaired))
    out(f'V6a: {len(groups)} groups, {n_bad} with differences -> {"PASS" if n_bad == 0 else "FAIL"}')
    return n_bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--settings', nargs='+', default=None)
    a = ap.parse_args()
    sys.exit(0 if check(load_runs(a.paths, verbose=False), a.settings) else 1)


if __name__ == '__main__':
    main()
