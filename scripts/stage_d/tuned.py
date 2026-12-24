"""Stage D with the CP-10d 0052 records (docs/STAGE_D.md amendment 2026-12-24c, docs/SWEEP_D.md amendment 2026-12-24).

Stage D keeps its run set (registry.py, frozen: blocks, datasets, settings, seeds) and changes three things, all read
from the records written by scripts/analysis/pipeline_0052.py:
  1. the method slot (the B4 winner) becomes the method the confirmation adopted (docs/PIPELINE_0052.json 'confirm';
     the frozen method when nothing was adopted);
  2. every arm runs at a recorded lr: lr_for(dataset, arm), the pre-registered rule below;
  3. block S5 (ablations of the method) is re-based on the adopted method: PRISM ablations take the method's flags
     plus their own, PRISM ablations of a method without PRISM aggregation are dropped, and one leave-one-out arm per
     new mechanism of the method is added (method without F1 / without F2 / without PRISM).
A run whose recorded lr equals its registered config's lr, with no other change, keeps the registered config (so runs
already made from it count). Every other run's config is written to config/experiments/stage_d_tuned/ (stage C type: <dataset>/<setting>/sc_<arm>.yaml;
block S3: s3/<staged setting>/sc_<arm>.yaml): its registered config's base config plus the method flags and local_lr.
scripts/analysis/cp10_runs.py reads these runs under the same setting keys as registry.jobs.

lr rule (pre-registered before any of these runs; it does not use the method's lr for any other arm):
  CIFAR-100 / DomainNet-121 (step L on CIFAR main / DomainNet main):
    a. an arm tuned in step L: its lr; the method: its lr family's lr (an F1 variant the F1 family's, the combination
       the F1 family's: pipeline_0052.tuned_lr);
    b. an arm derived from a tuned arm with the same client work (DERIVED): that arm's lr; S5 ablations of the method:
       the method's lr; S5 FedHera-side controls: FedHera M2's lr;
    c. any other arm: its a-priori lr x the median over the tuned baselines (FedHera M2 and the four baselines) of
       (tuned lr / a-priori lr).
  LEDGAR / NI / Dolly (the short-horizon rule): the method and FedHera M2 their recorded lr; FedHera M1 FedHera M2's;
    any other arm its a-priori lr x (FedHera M2's recorded lr / its a-priori lr).
  Every setting of a dataset (main, S1 settings, S3 settings) uses the dataset's lrs.
"""
import json
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, 'scripts', 'analysis'))
import registry as R  # noqa: E402
import cand_0052 as CA  # noqa: E402

TUNED_DIR = 'experiments/stage_d_tuned'
DS_SETTING = {'cifar100': 'main', 'domainnet121': 'dn_main'}
DERIVED = {'fedhello_original': 'fedhello_fixed', 'fedhera_m1': 'fedhera_m2', 'flexlora_samples': 'flexlora',
           'hetlora_prism': 'hetlora', 'flexlora_prism': 'flexlora'}
S5_FEDHERA_SIDE = [a for a, v in R.mc.S5_ARMS.items() if v[2] == 'fedhera_m2']
S5_PRISM = [a for a, v in R.mc.S5_ARMS.items() if v[2] == R.S5_REFERENCE]
LOO = {'no_fcurv': 'fedhera_fcurv_mu', 'no_fisheragg': 'fedhera_fisheragg', 'no_prism': None}


def _pipeline():
    import pipeline_0052 as PL
    return PL


def ready():
    """(True, None) when the step-L, confirmation and LEDGAR / NI / Dolly records exist, else (False, reason)."""
    PL = _pipeline()
    if not PL.RECORD.exists():
        return False, f'{PL.RECORD} does not exist (the CP-10d 0052 pipeline has not run: Stage D is on hold)'
    rec = PL.load()
    for k, why in (('step_l', 'step L (pipeline_0052.py stepl-record)'),
                   ('confirm', 'the confirmation (pipeline_0052.py confirm)'),
                   ('llm', 'the LEDGAR / NI / Dolly lrs (pipeline_0052.py llm-record)')):
        if k not in rec:
            return False, f'{why} is not recorded in {PL.RECORD}'
    return True, None


def record():
    return _pipeline().load()


def method_def(rec):
    """(name, base arm, flags): the Stage D method."""
    m = rec['confirm']['method']
    if m == CA.COMBO:
        return m, rec['c2']['definition']['base'], dict(rec['c2']['definition']['flags'])
    d = CA.definition(m)
    if d is not None:
        return m, d[0], d[1]
    return m, m, {}


_CFG = {}


def cfg_of(rel):
    if rel not in _CFG:
        from mmengine.config import Config
        _CFG[rel] = Config.fromfile(os.path.join(REPO, 'config', rel))
    return _CFG[rel]


def a_priori(ds, arm):
    main = R.MAIN[ds]
    p = R.stage_c_config(ds, main, arm)
    if not R.exists(p):
        p = R.stage_c_config(ds, main, 'fedhera_m2')
    return float(cfg_of(p).local_lr)


def lr_for(rec, ds, arm):
    """(lr, rule) for one arm on one dataset (module doc)."""
    name, mbase, mflags = method_def(rec)
    if ds in DS_SETTING:
        st = DS_SETTING[ds]
        lrs = rec['step_l']['lrs'][st]
        if arm == name or arm.startswith(name + '_no_'):
            fam = rec['c2']['lr_family'] if name == CA.COMBO else CA.lr_family(name)
            return lrs[fam], f'a: method ({fam}, step L {st})'
        if arm in lrs:
            return lrs[arm], f'a: step L {st}'
        if arm in DERIVED and DERIVED[arm] in lrs:
            return lrs[DERIVED[arm]], f'b: as {DERIVED[arm]}'
        if arm in S5_PRISM:
            fam = rec['c2']['lr_family'] if name == CA.COMBO else CA.lr_family(name)
            return lrs[fam], 'b: S5 ablation of the method'
        if arm in S5_FEDHERA_SIDE:
            return lrs[CA.REFERENCE], 'b: S5 FedHera-side control (FedHera M2)'
        import numpy as np
        ratios = [lrs[b] / a_priori(ds, b) for b in [CA.REFERENCE] + CA.BASELINES if lrs.get(b)]
        r = float(np.median(ratios))
        return a_priori(ds, arm) * r, f'c: a-priori x median tuned-baseline ratio {r:g}'
    llm = rec['llm']['lrs'][ds]
    ref = llm[CA.REFERENCE]['lr']
    if arm == name:
        return llm[name]['lr'], 'LLM rule: method'
    if arm in (CA.REFERENCE, 'fedhera_m1'):
        return ref, 'LLM rule: FedHera M2'
    r = ref / a_priori(ds, CA.REFERENCE)
    return a_priori(ds, arm) * r, f'LLM rule: a-priori x FedHera M2 ratio {r:g}'


def _yaml_lr(lr):
    return f'local_lr: {float(lr)!r}\n'


def tuned_path(job, arm):
    if job['block'] == 'S3' or not job['config'].startswith('experiments/stage_c/'):
        return f"{TUNED_DIR}/s3/{job['setting_key']}/sc_{arm}.yaml"
    return f"{TUNED_DIR}/{job['setting_key']}/sc_{arm}.yaml"


def config_text(job, arm, base_rel, flags, lr, why):
    rel_up = '../../../' if job['block'] != 'S3' and job['config'].startswith('experiments/stage_c/') else '../../../'
    return (f"_base_ : ['{rel_up}{base_rel[len('experiments/'):]}']\n"
            f"# Stage D with the CP-10d 0052 records (scripts/stage_d/tuned.py): {arm}; lr rule {why}.\n"
            + (CA.yaml_flags(flags) if flags else '') + _yaml_lr(lr))


def _base_rel(job, base):
    """The registered config that a tuned config of base arm `base` starts from (same block / setting)."""
    if job['block'] == 'S3' or not job['config'].startswith('experiments/stage_c/'):
        st = job['setting_key']
        p = R.cp10_config(st, base)
        if R.exists(p):
            return p
        return R.cp10_config('confirm_' + st[len('staged_'):], base)
    return R.stage_c_config(job['dataset'], job['setting_key'].split('/', 1)[1], base)


def rewrite(jobs, rec=None, b4_winner=None):
    """(new jobs, {config rel path: text}) for registry.jobs(b4_winner, ...) output."""
    rec = rec or record()
    name, mbase, mflags = method_def(rec)
    b4_winner = b4_winner or R.read_b4(require_final=False)[0]['winner']
    out, files, seen = [], {}, set()

    def add(j, arm, base, flags):
        lr, why = lr_for(rec, j['dataset'], arm)
        if lr is None:
            raise ValueError(f'no lr for {arm} on {j["dataset"]} (every step-L lr diverged): Stage D refused')
        if not flags and base == arm == j['arm'] and float(cfg_of(j['config']).local_lr) == float(lr):
            # the recorded lr is the registered config's own: the registered config is used unchanged, so a run
            # already made from it (e.g. the sweep-safe part) counts
            if (j['config'], j['seed']) not in seen:
                seen.add((j['config'], j['seed']))
                out.append(dict(j, lr=lr, lr_rule=why + ' (= registered config)', tuned=False))
            return
        path = tuned_path(j, arm)
        files[path] = config_text(j, arm, _base_rel(j, base), flags, lr, why)
        if (path, j['seed']) in seen:
            return
        seen.add((path, j['seed']))
        out.append(dict(j, arm=arm, result_arm=arm, config=path, lr=lr, lr_rule=why, tuned=True))

    for j in jobs:
        a = j['arm']
        if a == b4_winner:
            add(j, name, mbase, mflags)
        elif j['block'] == 'S5' and a in S5_PRISM:
            if mbase != R.S5_REFERENCE:
                continue   # a PRISM ablation of a method without PRISM aggregation: dropped
            fl = dict(mflags)
            fl.update(R.mc.S5_ARMS[a][3])
            if fl == mflags:
                continue   # identical to the method
            add(j, a, mbase, fl)
        else:
            add(j, a, a, {})
    if any(j['block'] == 'S5' for j in jobs):   # leave-one-out arms of the adopted method's new mechanisms
        ref = list({(j['dataset'], j['setting_key'], j['seed']): j for j in jobs if j['block'] == 'S5'}.values())
        for suffix, key in LOO.items():
            if key is not None and key not in mflags:
                continue
            if key is None and mbase != R.S5_REFERENCE:
                continue
            if key is None:
                base, fl = 'fedhera_m2', {k: v for k, v in mflags.items() if not k.startswith('prism_')}
            else:
                base, fl = mbase, {k: v for k, v in mflags.items() if k != key}
            if name == R.S5_REFERENCE or (not fl and base in (CA.REFERENCE, R.S5_REFERENCE)):
                continue   # equal to a registered arm (FedHera M2 / FedHera + PRISM), which Stage D already runs
            for j in ref:
                add(dict(j, block='S5'), f'{name}_{suffix}', base, fl)
    return out, files


def timing_alias(rec=None):
    """{tuned arm: the registered arm whose measured time / peak it uses}."""
    rec = rec or record()
    name, mbase, _ = method_def(rec)
    al = {name: mbase if mbase in (CA.REFERENCE, R.S5_REFERENCE) else CA.REFERENCE}
    for suffix in LOO:
        al[f'{name}_{suffix}'] = mbase
    return al


def install(rec=None):
    """Patches registry.timing_arm in this process (the frozen file is not changed) so that tuned arms use their base
    arm's measured time and peak. Returns the alias map."""
    al = timing_alias(rec)
    orig = getattr(R, '_timing_arm_orig', R.timing_arm)
    R._timing_arm_orig = orig
    R.timing_arm = lambda a: al.get(a) or orig(a)
    return al


def write(files, check=False):
    bad = []
    for rel, txt in sorted(files.items()):
        p = Path(REPO) / 'config' / rel
        if check:
            if not p.exists() or p.read_text() != txt:
                bad.append(rel)
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
    return bad


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if '--check-ready' in argv:
        ok, why = ready()
        print('OK' if ok else f'!! {why}')
        return 0 if ok else 3
    print(__doc__)
    return 0


if __name__ == '__main__':
    sys.exit(main())
