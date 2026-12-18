"""Resource audit of the confirmation arms (CP-10d 0026, docs/RESOURCES.md). CPU only; reads logs, writes nothing
but its report. No accuracy run, no method code.

Usage (repo root, after the confirmation and, for the memory part, after scripts/sbatch/resources_profile.sbatch):
  python scripts/resources/resource_audit.py log/ --profile log/resources_profile_<job>/profile.json \
      --out resources_audit.md

Sections:
  A  absolute test accuracy, mean of the last 10 rounds, per arm and setting (complete confirmation runs, fresh
     seeds 5-9 / r500 5-7, as significance.py --confirmation): mean, SD over seeds, n, seeds.
  B  per arm and tier: layers / modules trained, LoRA parameters updated, parameters that get gradients as the code
     runs, bytes up and down per client-round, training FLOPs per sample and per client-round.
       Fed-HeLLo family (fedprism, fedhello_fixed, fedavgm m05/m09, fedhello_original): analytic from the tier's layer
       budget; uploads of the fedprism-engine arms are cross-checked against their logged bytes_up per round.
       FedHera: from the logged per-client ranks (rounds.jsonl 'clients': r_tot, r_main, modules_trained), rounds >= 1
       (round 0 is a plain rank-r0 LoRA with nothing downloaded).
  C  per round, per arm and setting: bytes up and down, and training FLOPs (sum over the selected clients of
     n_i x tau x FLOPs per sample of the client's tier); the original engine logs no client selection, so its row is
     the expectation over its uniform selection (marked).
  D  peak GPU memory from the profile JSON(s) and the per-tier budget check for fedhera_m1 / fedhera_m2.

Definitions and sources are in docs/RESOURCES.md. FLOPs: scripts/resources/flops.py (matrix products only).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'analysis'))
import flops as F  # noqa: E402
from cp10_runs import FEDPRISM, load_runs  # noqa: E402
from significance import CONFIRMATION, last10  # noqa: E402

ARMS = ['fedprism', 'fedhello_original', 'fedhello_fixed', 'fedhello_fedavgm_m05', 'fedhello_fedavgm_m09',
        'fedhera_m1', 'fedhera_m2']
RUN_ARM = {'fedprism': FEDPRISM}                    # display name -> canonical run arm
FAMILY = {'fedprism', 'fedhello_fixed', 'fedhello_fedavgm_m05', 'fedhello_fedavgm_m09'}   # LocalUpdateExactFreeze
DEFAULT_LAYERS = {'confirm_main': [6, 9, 12], 'confirm_budget_3_6_12': [3, 6, 12], 'confirm_k5': [6, 9, 12],
                  'confirm_r500': [6, 9, 12]}
TIER_NAMES = ['low', 'mid', 'high']
FIT_TOL = 0.05   # CP-10d 0028 (Yasmeen, 2026-12-18): FITS = peak <= budget x 1.05 (the budget's own arm must pass)


def fits(v, b, tol=FIT_TOL):
    return v <= b * (1.0 + tol)
DOWN_FAMILY = F.LAYERS * F.BYTES_PER_LAYER_R16       # the global LoRA (24 modules, r 16, fp32) per client-round


def _conf(run):
    return (run.get('man') or {}).get('config', {}) or {}


def layers_of(setting, run=None):
    c = _conf(run) if run else {}
    try:
        return [int(c[f'heterogeneous_group{g}_lora']) for g in range(3)]
    except (KeyError, TypeError, ValueError):
        return DEFAULT_LAYERS[setting]


def original_updated_range(k, l=12):
    """The original LocalUpdate puts a parameter in the lr = 0 group when ANY excluded index is a substring of its
    name (CP-0 4.7): layer 10 is also frozen when 0 or 1 is excluded, layer 11 when 1 is excluded. Returns the
    (min, max) number of layers actually updated over the k-layer sets."""
    from itertools import combinations
    upd = []
    for s in combinations(range(l), k):
        ex = set(range(l)) - set(s)
        frozen = {j for j in s if any(str(e) in str(j) for e in ex)}
        upd.append(k - len(frozen))
    return min(upd), max(upd)


def confirmation_runs(paths):
    runs = load_runs(paths, verbose=False)
    out = {}
    for (s, a, k), r in runs.items():
        if s in CONFIRMATION and k in CONFIRMATION[s] and r['complete']:
            out[(s, a, k)] = r
    return out


def fmt_b(b):
    return '-' if b is None else f'{b:,.0f}'


def fmt_mib(b):
    return '-' if b is None else f'{b / 2**20:,.0f}'


# ---------------------------------------------------------------------------------------------------------- A
def accuracy(runs, out):
    out('## A. Absolute test accuracy (mean of the last 10 rounds), confirmation runs\n')
    out('| setting | arm | mean | SD | n | seeds |')
    out('|---|---|---|---|---|---|')
    rows = {}
    for s in CONFIRMATION:
        for arm in ARMS:
            ra = RUN_ARM.get(arm, arm)
            vals = [(k, last10([e['test_acc'] for e in r['ev'] if e.get('test_acc') is not None]))
                    for (ss, a, k), r in sorted(runs.items()) if ss == s and a == ra]
            vals = [(k, v) for k, v in vals if v is not None]
            if not vals:
                out(f'| {s} | {arm} | - | - | 0 | - |')
                continue
            x = np.array([v for _, v in vals])
            sd = float(x.std(ddof=1)) if len(x) > 1 else float('nan')
            rows[(s, arm)] = (float(x.mean()), sd, len(x))
            flag = '' if len(x) == len(CONFIRMATION[s]) else f' (of {len(CONFIRMATION[s])})'
            out(f'| {s} | {arm} | {x.mean():.4f} | {sd:.4f} | {len(x)}{flag} | {",".join(str(k) for k, _ in vals)} |')
    out('')
    return rows


# ---------------------------------------------------------------------------------------------------------- B
def fedhera_tier_stats(run):
    """Mean per-client logged ranks per tier over rounds >= 1, and the mean per-client bytes logged per round."""
    per = {}
    for row in run['rounds']:
        if int(row.get('round', 0)) < 1:
            continue
        for c in row.get('clients') or []:
            per.setdefault(int(c['tier']), []).append((c['r_main'], c['r_tot'], c['modules_trained']))
    return {g: tuple(float(v) for v in np.mean(np.array(rr, dtype=float), axis=0)) for g, rr in per.items()}


def n_i_of(runs, s, k):
    for (ss, a, kk), r in runs.items():
        if ss == s and kk == k and 'n_i' in (r.get('man') or {}):
            return r['man']['n_i'], r['man'].get('tier')
    return None, None


def static_table(runs, out):
    out('## B. Per arm and tier (per client-round; tau = 1)\n')
    out('Fed-HeLLo-family numbers are analytic from the layer budget (docs/RESOURCES.md); FedHera numbers are the '
        'means of the logged per-client ranks over rounds >= 1 and seeds. "with grad" = parameters that receive a '
        'gradient as the code runs (the lr = 0 group included); "updated" = parameters the optimizer changes. '
        'GFLOPs per sample: as implemented (backward to layer 0 for every arm); [true-freezing range: top-k .. set '
        'with layer 0] for the Fed-HeLLo family. Per client-round = per sample x mean n_i of the tier.\n')
    out('| setting | arm | tier | layers (modules) updated | LoRA params updated | params with grad | '
        'bytes up | bytes down | GFLOPs/sample | GFLOPs/sample true-freezing | GFLOPs/client-round |')
    out('|---|---|---|---|---|---|---|---|---|---|---|')
    head = F.HEAD_PARAMS
    impl = {k: F.flops(F.fedhello_family(k, 'implemented')) for k in (3, 6, 9, 12)}
    rows = {}
    for s in CONFIRMATION:
        rr = [r for (ss, _, _), r in runs.items() if ss == s]
        layers = layers_of(s, rr[0] if rr else None)
        n_by_tier = {}
        for k in CONFIRMATION[s]:
            n_i, tier = n_i_of(runs, s, k)
            if n_i is None:
                continue
            for n, g in zip(n_i, tier):
                n_by_tier.setdefault(int(g), []).append(n)
        mean_n = {g: float(np.mean(v)) for g, v in n_by_tier.items()}
        for arm in ARMS:
            for g, k in enumerate(layers):
                mn = mean_n.get(g)
                if arm in FAMILY or arm == 'fedhello_original':
                    lo, hi = F.fedhello_family(k, 'true_top'), F.fedhello_family(k, 'true_with0')
                    if arm == 'fedhello_original':
                        a, b = original_updated_range(k)
                        lay = f'{k} uploaded, {a}-{b} updated' if a != b else f'{k}'
                        upd = f'{a * F.LORA_PARAMS_PER_LAYER:,}-{b * F.LORA_PARAMS_PER_LAYER:,}' if a != b \
                            else f'{k * F.LORA_PARAMS_PER_LAYER:,}'
                    else:
                        lay, upd = f'{k}', f'{k * F.LORA_PARAMS_PER_LAYER:,}'
                    wg = F.LAYERS * F.LORA_PARAMS_PER_LAYER + head
                    up, down = k * F.BYTES_PER_LAYER_R16, DOWN_FAMILY
                    fs = impl[k]
                    tf = f'[{F.flops(lo) / 1e9:.1f} .. {F.flops(hi) / 1e9:.1f}]'
                else:
                    ra = RUN_ARM.get(arm, arm)
                    st = [fedhera_tier_stats(r) for (ss, a, _), r in runs.items() if ss == s and a == ra]
                    st = [x[g] for x in st if g in x]
                    if not st:
                        out(f'| {s} | {arm} | {TIER_NAMES[g]} | (no complete runs) | | | | | | | |')
                        continue
                    rm, rt, mt = (float(np.mean([x[i] for x in st])) for i in range(3))
                    prefix = rm + (2 * F.LAYERS - mt)
                    lay = f'all 12 ({mt:.1f} of 24 modules with r_main > 0)'
                    upd = f'{rm * F.MODULE_IO:,.0f}'
                    wg = prefix * F.MODULE_IO + head
                    up = down = rt * F.MODULE_IO * 4
                    fs = F.flops(F.fedhera_client(rm, rt, mt))
                    tf = 'n/a (all layers train)'
                    rows[(s, arm, g, 'ranks')] = (rm, rt, mt)
                cr = '-' if mn is None else f'{fs * mn / 1e9:,.0f}'
                rows[(s, arm, g)] = dict(up=up, down=down, flops_sample=fs, with_grad=wg)
                out(f'| {s} | {arm} | {TIER_NAMES[g]} ({k} layers) | {lay} | {upd} | {wg:,.0f} | {up:,.0f} | '
                    f'{down:,.0f} | {fs / 1e9:.2f} | {tf} | {cr} |')
    out('')
    out('Head (classifier, 76,900 parameters) is trained locally by every arm and never uploaded (aggregate_head '
        'false); it is included in "params with grad", not in the bytes.\n')
    return rows


# ---------------------------------------------------------------------------------------------------------- C
def per_round(runs, out):
    out('## C. Per round (sum over the selected clients), mean over rounds and seeds\n')
    out('| setting | arm | rounds x seeds | MB up / round | MB down / round | TFLOPs / round (as implemented) | '
        'TFLOPs / round true-freezing [top-k .. with 0] | bytes_up check |')
    out('|---|---|---|---|---|---|---|---|')
    impl = {k: F.flops(F.fedhello_family(k, 'implemented')) for k in (3, 6, 9, 12)}
    for s in CONFIRMATION:
        for arm in ARMS:
            ra = RUN_ARM.get(arm, arm)
            sel = [(k, r) for (ss, a, k), r in sorted(runs.items()) if ss == s and a == ra]
            if not sel:
                out(f'| {s} | {arm} | 0 | | | | | |')
                continue
            ups, downs, fl, tlo, thi, n_rounds = [], [], [], [], [], 0
            chk_ok = chk_bad = 0
            expected_note = ''
            for k, r in sel:
                layers = layers_of(s, r)
                man = r.get('man') or {}
                n_i, tier = man.get('n_i'), man.get('tier')
                if n_i is None:
                    n_i, tier = n_i_of(runs, s, k)
                tau = int(_conf(r).get('tau', 1) or 1)
                if arm == 'fedhello_original':
                    if n_i is None:
                        continue
                    m = int(_conf(r).get('num_selected_users', 10))
                    nn = np.asarray(n_i, float)
                    tt = np.asarray(tier, int)
                    kk = np.array([layers[g] for g in tt])
                    R = r['n_rounds']
                    n_rounds += R
                    ups += [m * float(np.mean(kk * F.BYTES_PER_LAYER_R16))] * R
                    downs += [m * DOWN_FAMILY] * R
                    fl += [m * float(np.mean(nn * np.array([impl[x] for x in kk]))) * tau] * R
                    tlo += [m * float(np.mean(nn * np.array([F.flops(F.fedhello_family(x, 'true_top')) for x in kk])))
                            * tau] * R
                    thi += [m * float(np.mean(nn * np.array([F.flops(F.fedhello_family(x, 'true_with0'))
                                                             for x in kk]))) * tau] * R
                    expected_note = ' (expected: selection not logged)'
                    continue
                for row in r['rounds']:
                    selected = row.get('selected') or []
                    n_rounds += 1
                    if arm.startswith('fedhera'):
                        ups.append(float(row.get('bytes_up', 0)))
                        downs.append(float(row.get('bytes_down', 0)))
                        f = 0.0
                        for c in row.get('clients') or []:
                            f += n_i[c['client']] * F.flops(F.fedhera_client(c['r_main'], c['r_tot'],
                                                                             c['modules_trained'])) * tau
                        fl.append(f)
                        continue
                    kk = [layers[tier[i]] for i in selected]
                    want = sum(x * F.BYTES_PER_LAYER_R16 for x in kk)
                    got = row.get('bytes_up')
                    if got is not None:
                        if int(got) == int(want):
                            chk_ok += 1
                        else:
                            chk_bad += 1
                        ups.append(float(got))
                    else:
                        ups.append(float(want))
                    downs.append(len(selected) * DOWN_FAMILY)
                    fl.append(sum(n_i[i] * impl[layers[tier[i]]] for i in selected) * tau)
                    tlo.append(sum(n_i[i] * F.flops(F.fedhello_family(layers[tier[i]], 'true_top'))
                                   for i in selected) * tau)
                    thi.append(sum(n_i[i] * F.flops(F.fedhello_family(layers[tier[i]], 'true_with0'))
                                   for i in selected) * tau)
            chk = '-' if arm.startswith('fedhera') or arm == 'fedhello_original' else \
                f'{chk_ok} equal, {chk_bad} differ'
            tf = '-' if not tlo else f'[{np.mean(tlo) / 1e12:.1f} .. {np.mean(thi) / 1e12:.1f}]'
            out(f'| {s} | {arm}{expected_note} | {n_rounds} | {np.mean(ups) / 1e6:.2f} | {np.mean(downs) / 1e6:.2f} | '
                f'{np.mean(fl) / 1e12:.1f} | {tf} | {chk} |')
    out('')
    out('FedHera bytes are its logged bytes_up / bytes_down (fp32 factors; round 0 downloads nothing). Fed-HeLLo-family '
        'download = the global LoRA of all 24 modules (2,359,296 bytes fp32) per selected client, analytic.\n')


# ---------------------------------------------------------------------------------------------------------- D
def memory(profiles, out):
    out('## D. Peak GPU memory of one client\'s local training (profile job)\n')
    verdicts = []
    for p in profiles:
        P = json.loads(Path(p).read_text())
        meta, cs = P['meta'], {c['name']: c for c in P['configs']}
        out(f"Profile {p}: {meta.get('gpu')} (job {meta.get('slurm_job_id')}), torch {meta.get('torch')}, peft "
            f"{meta.get('peft')}, mixed precision {meta.get('mixed_precision')}, batch {meta.get('batch_size')}, "
            f"{meta.get('steps')} steps. Client model resident before training: {fmt_mib(cs[next(iter(cs))]['bytes_before'])} MiB; "
            f"the engines also keep the global model ({fmt_mib(meta.get('resident_model_bytes'))} MiB) on the GPU.\n")
        out('| configuration | peak allocated MiB | other resident MiB (subtracted) | peak reserved MiB | params with grad | params updated | '
            'grads + AdamW MiB | activations + workspace MiB | GFLOPs/sample (counter) |')
        out('|---|---|---|---|---|---|---|---|---|')
        for c in P['configs']:
            fc = c.get('flops_per_sample_counter')
            fc = f'{fc / 1e9:.2f}' if isinstance(fc, (int, float)) else (fc or '-')
            out(f"| {c['name']} | {fmt_mib(c['peak_allocated'])} | {fmt_mib(c.get('other_resident_bytes'))} | "
                f"{fmt_mib(c['peak_reserved'])} | "
                f"{c['params_with_grad']:,} | {c['params_updated']:,} | {fmt_mib(c['grads_adamw_bytes_analytic'])} | "
                f"{fmt_mib(c['activations_workspace_bytes'])} | {fc} |")
        out('')
        if any(c['peak_allocated'] is None for c in P['configs']):
            out('(no GPU in this profile: no memory verdict)\n')
            continue
        out('Budget per tier = peak memory to train k of 12 layers at rank 16 (k = the tier\'s layers). Three '
            'readings: AS IMPLEMENTED (this code: lr = 0 groups, gradients to layer 0, LocalUpdateExactFreeze), '
            'TRUE FREEZING with the top k layers (smallest), TRUE FREEZING with a set containing layer 0 (largest; the '
            'Fed-HeLLo allocator can assign such a set, so a device of that tier must hold it). FITS = peak allocated '
            f'<= budget x {1 + FIT_TOL:.2f} (tolerance {100 * FIT_TOL:.0f}% of the budget); the overshoot over the budget '
            'is shown in MiB and %. The AS-IMPLEMENTED reading is the verdict; the true-freezing columns are context '
            'only (that loop is not what any arm runs).\n')
        out('| setting | tier | budget as implemented | budget true top-k | budget true with 0 | arm | arm peak | '
            'vs implemented | vs true top-k | vs true with 0 |')
        out('|---|---|---|---|---|---|---|---|---|---|')
        for sname, layers, m1key in (('main / k5 / r500', [6, 9, 12], 'main'), ('budget_3_6_12', [3, 6, 12], 'budget')):
            for g, k in enumerate(layers):
                b_impl = cs[f'impl_fixed_k{k}_top']['peak_allocated']
                b_top = cs[f'true_k{k}_top']['peak_allocated']
                b_w0 = cs[f'true_k{k}_with0']['peak_allocated']
                arms = [('fedhera_m1', f'fedhera_m1_{m1key}_t{g}'), ('fedhera_m2', f'fedhera_m2_t{g}'),
                        ('fedprism / fixed / m05 / m09', f'impl_fixed_k{k}_top'),
                        ('fedhello_original', f'impl_original_k{k}')]
                arms += [(f'fedprism_r{r}', f'impl_fixed_k{k}_top_r{r}') for r in (32, 64)
                         if f'impl_fixed_k{k}_top_r{r}' in cs]
                for arm, key in arms:
                    v = cs[key]['peak_allocated']

                    def cmp(b):
                        d = v - b
                        return f"{'FITS' if fits(v, b) else 'DOES NOT FIT'} ({d / 2**20:+,.0f} MiB, {100 * d / b:+.1f}%)"
                    out(f'| {sname} | {TIER_NAMES[g]} ({k}) | {fmt_mib(b_impl)} | {fmt_mib(b_top)} | {fmt_mib(b_w0)} '
                        f'| {arm} | {fmt_mib(v)} | {cmp(b_impl)} | {cmp(b_top)} | {cmp(b_w0)} |')
                    if arm.startswith('fedhera') or arm.startswith('fedprism_r'):
                        verdicts.append((meta.get('gpu'), sname, TIER_NAMES[g], arm, fits(v, b_impl), fits(v, b_top),
                                         fits(v, b_w0), 100 * (v - b_impl) / b_impl))
        out('')
    if verdicts:
        out(f'### Verdict (as implemented, {100 * FIT_TOL:.0f}% tolerance; true freezing for context only)\n')
        yn = {True: 'fits', False: 'DOES NOT fit'}
        for gpu, sname, tn, arm, a, b, c, pct in verdicts:
            out(f'- {gpu}, {sname}, {tn} tier, {arm}: {yn[a]} the as-implemented budget ({pct:+.1f}%); context: '
                f'{yn[b]} the true-freezing top-k budget, {yn[c]} the true-freezing budget with layer 0.')
        out('')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='*', help='log directories (as compare_cp10.py / significance.py)')
    ap.add_argument('--profile', nargs='*', default=[], help='profile.json written by resources_profile.sbatch')
    ap.add_argument('--out', default=None, help='also write the report to this Markdown file')
    a = ap.parse_args(argv)
    lines = []

    def out(x=''):
        print(x)
        lines.append(x)
    out('# Resource audit of the confirmation arms (scripts/resources/resource_audit.py)\n')
    if a.paths:
        runs = confirmation_runs(a.paths)
        out(f'{len(runs)} complete confirmation runs found.\n')
        accuracy(runs, out)
        static_table(runs, out)
        per_round(runs, out)
    if a.profile:
        memory(a.profile, out)
    if a.out:
        Path(a.out).write_text('\n'.join(lines) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
