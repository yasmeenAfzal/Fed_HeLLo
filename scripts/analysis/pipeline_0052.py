"""CP-10d 0052 development pipeline (docs/SWEEP_D.md amendment 2026-12-24): one command per stage. Each stage reads
the previous stage's record, applies the rule written in the amendment before any of its runs, records its result in
docs/PIPELINE_0052.json (once; a recorded section is never rewritten) and writes the next submit file, or refuses and
says why. Nothing here calls sbatch: every submit file is run by Yasmeen (bash <file>).

  0  profile-submit                        writes submit_profile_0052.sh (one job, <= 1 h, RTX6000, rtx6000_unlimited)
     profile-check  [log/profile_0052.json]  prints every candidate against the budgets (time <= 1.10 x, memory <= 1.05 x)
     withdraw ARM --reason TEXT [--profile log/profile_0052.json]
                                           drops a NEW candidate that failed the budget (only before step L is
                                           submitted; never FedHera, FedHera + PRISM or a baseline); the record keeps
                                           its profile numbers, the reason and the date
  1  stepl-submit log/ --smoke S [--profile P]   refuses unless every new candidate passes the profile or is withdrawn;
                                           writes submit_step_l_<n>.sh with every step-L run not written before (run
                                           it again after the first results: it adds the 0.16 / 0.32 extensions)
     stepl-record log/                     once every (setting, arm) is decided: docs/STEP_L_RECORD.json (lrs frozen)
  2  c1-submit log/ --smoke S              needs the step-L record: C1 = every candidate at its tuned lr on CIFAR main,
                                           CIFAR k5 and DomainNet main, seeds 0-2 (runs step L already has are reused)
  3  c2-submit log/ --smoke S              needs C1 complete: the combination best client rule x best server rule
  4  dev-decide log/ [--profile P]         needs C1 (and C2) complete: the single dev winner, or none
  5  wave2-submit log/ --smoke S           needs a dev winner: winner and tuned FedHera on seeds 15-19, same settings
  6  confirm log/                          needs wave 2 complete: adopt (gain >= 3.0 points, p < 0.05, no collapse),
                                           adopt with the target not met (>= 1.0, p < 0.05), or keep the frozen method
  7  llm-submit --smoke S                  needs the confirmation: short-horizon lr grid on LEDGAR / NI / Dolly
     llm-record log/                       the LEDGAR / NI / Dolly lrs
  8  stage-d                               needs every record: python scripts/stage_d/make_submit.py then writes the
                                           Stage D files with the tuned lrs (scripts/stage_d/tuned.py)
  wave1 log/                               records sweep D wave 1 as seen (her typed numbers and the per-seed table that
                                           sweep_d.py report prints from log/), once, before any 0052 run
  status log/                              where the pipeline stands
  resubmit STAGE log/ --smoke S            rewrites the runs of STAGE that were written but are not complete (after a
                                           job failed or was cancelled; never while those jobs are still queued)

Scores are validation scores (mean val metric of the last 10 rounds); test numbers are never read by any rule here.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import cand_0052 as CA  # noqa: E402
import step_l as L  # noqa: E402

RECORD = Path(os.environ.get('PIPELINE_0052_RECORD') or (REPO / 'docs' / 'PIPELINE_0052.json'))
PROFILE_DEFAULT = 'log/profile_0052.json'
BUDGET_TIME, BUDGET_MEM = 1.10, 1.05
WAVE2_SEEDS = [15, 16, 17, 18, 19]
ADOPT_GAIN, ADOPT_MIN_GAIN, ALPHA = 0.030, 0.010, 0.05
MARKS = (0.03, 0.05)
DEV_SETTINGS_DEF = {   # the C1 / C2 / wave-2 settings (k5: CIFAR-100 main with 5 clients per round, CP-10 folder)
    'main': L.SETTINGS['main'], 'dn_main': L.SETTINGS['dn_main'],
    'k5': {'dataset': 'cifar100', 'stage_c': 'cifar100/pat10_roc631', 'holdout': 5000},
}
# LEDGAR / NI / Dolly short-horizon rule (amendment 2026-12-24): {0.5, 1, 2} x the a-priori lr, the method and FedHera
# M2, the main setting, seeds 0-2, validation hold-out (uniform), same choice rule as step L (divergence: a non-finite
# training loss only, the metrics have no common chance level)
LLM = {   # dataset: (main setting, a-priori lr, rounds of the short horizon, validation hold-out rows)
    'ledgar': ('pat10_roc631', 0.0005, 100, 1000),
    'natural_instruction': ('pat15_roc631', 0.0003, 25, 200),
    'dolly15k': ('pat1_roc631', 0.0003, 25, 200),
}
LLM_FACTORS = {0.5: 'x05', 1.0: 'x1', 2.0: 'x2'}
LLM_SEEDS = [0, 1, 2]


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


# ------------------------------------------------------------------------------------------------- record
def load():
    return json.loads(RECORD.read_text()) if RECORD.exists() else {'ledger': {}}


def save(rec):
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    tmp = RECORD.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + '\n')
    tmp.replace(RECORD)


def put_once(rec, key, value, out=print):
    if key in rec:
        out(f'!! {key} is already recorded in {RECORD} ({rec[key].get("date", "?")}); it is never rewritten')
        return False
    value = dict(value, date=now())
    rec[key] = value
    save(rec)
    return True


def written(rec):
    return {tuple(x[:3]) for v in rec.get('ledger', {}).values() for x in v}


def need(rec, key, why, out=print):
    if key not in rec:
        out(f'!! refused: {why} ({key} is not in {RECORD})')
        return False
    return True


# ------------------------------------------------------------------------------------------------- stage 0: profile
def profile_rows(path):
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def profile_verdict(prof, withdrawn=()):
    """{arm: (ok, reasons, numbers)} for every new candidate the profile measures, plus 'missing' entries."""
    import profile_0052 as PR
    out = {}
    for arm in PR.NEW_PROFILED:
        if arm in withdrawn:
            continue
        reasons, nums = [], {}
        for ds in PR.DATASETS:
            ref = (prof.get('rows', {}).get(ds, {}) or {}).get(CA.REFERENCE)
            row = (prof.get('rows', {}).get(ds, {}) or {}).get(arm)
            if not ref or not row or row.get('status') != 'ok' or ref.get('status') != 'ok':
                reasons.append(f'{ds}: not measured ({(row or {}).get("status", "missing")})')
                continue
            tr = row['s_per_round'] / ref['s_per_round']
            mr = row['peak_alloc_gb'] / ref['peak_alloc_gb'] if ref['peak_alloc_gb'] else None
            nums[ds] = {'time_ratio': tr, 'mem_ratio': mr, 's_per_round': row['s_per_round'],
                        'ref_s_per_round': ref['s_per_round'], 'peak_alloc_gb': row['peak_alloc_gb'],
                        'ref_peak_alloc_gb': ref['peak_alloc_gb'], 'mb_up_fisher': row.get('mb_up_fisher')}
            if tr > BUDGET_TIME:
                reasons.append(f'{ds}: time {tr:.3f} x > {BUDGET_TIME}')
            if mr is None or mr > BUDGET_MEM:
                reasons.append(f'{ds}: memory {mr if mr is None else round(mr, 3)} x > {BUDGET_MEM}')
        out[arm] = (not reasons, reasons, nums)
    return out


def covers(arm, profiled):
    """The profiled arm whose budget applies to a candidate: F1 variants the F1 family (cost does not depend on mu),
    the combination the all-mechanisms stand-in."""
    if arm == CA.COMBO:
        return CA.PROFILE_COMBO
    return CA.lr_family(arm) if CA.lr_family(arm) in profiled else arm


def budget_ok(rec, arm, verdict):
    """True / False / None (not a new candidate) for the dev decision."""
    if arm not in CA.NEW:
        return None
    if arm in rec.get('withdrawn', {}) or covers(arm, verdict) in rec.get('withdrawn', {}):
        return False
    v = verdict.get(covers(arm, verdict))
    return bool(v and v[0])


def cmd_profile_check(path, out=print):
    rec = load()
    prof = profile_rows(path)
    if prof is None:
        out(f'!! {path} does not exist: run the profile job first (pipeline_0052.py profile-submit)')
        return None, 3
    out(f"== GPU profile {path}: {prof.get('gpu')} ({prof.get('date')}); budgets time <= {BUDGET_TIME} x and peak "
        f"memory <= {BUDGET_MEM} x FedHera M2 on each dataset")
    v = profile_verdict(prof, rec.get('withdrawn', {}))
    for arm, (ok, why, nums) in v.items():
        cells = '; '.join(f"{ds} time {n['time_ratio']:.3f} x, memory {n['mem_ratio']:.3f} x" for ds, n in nums.items()
                          if n['mem_ratio'] is not None)
        out(f"  {arm:40s} {'PASS' if ok else 'FAIL'}  {cells}" + (f"  [{'; '.join(why)}]" if why else ''))
    for arm, w in rec.get('withdrawn', {}).items():
        out(f"  {arm:40s} WITHDRAWN {w['date']}: {w['reason']}")
    fail = [a for a, (ok, _, _) in v.items() if not ok]
    if fail:
        out('!! failed: ' + ', '.join(fail) + ' (fix in a patch, or withdraw: pipeline_0052.py withdraw ARM --reason ...)')
    return v, (0 if not fail else 1)


def cmd_profile_submit(out=print):
    rec = load()
    if 'step_l_submitted' in rec:
        out('!! step L is already submitted: the profile gate has been passed')
        return 2
    line = ('GPU=RTX6000 QOS=rtx6000_unlimited TIME=01:00:00 bash scripts/sbatch/submit_gpu.sh '
            'scripts/sbatch/profile_0052.sbatch')
    Path('submit_profile_0052.sh').write_text(line + '\n')
    out(line)
    out('== 1 line written to submit_profile_0052.sh (bash submit_profile_0052.sh); it writes log/profile_0052.json')
    return 0


def cmd_withdraw(arm, reason, path, out=print):
    rec = load()
    if 'step_l_submitted' in rec:
        out(f'!! refused: step L was submitted on {rec["step_l_submitted"]["date"]}; a candidate is withdrawn only '
            'before that')
        return 2
    import profile_0052 as PR
    if arm not in PR.NEW_PROFILED:
        out(f'!! refused: {arm} is not a new candidate (withdrawable: {", ".join(PR.NEW_PROFILED)}); FedHera, '
            'FedHera + PRISM and the baselines are never withdrawn')
        return 2
    if not reason or not reason.strip():
        out('!! refused: --reason is required')
        return 2
    prof = profile_rows(path)
    if prof is None:
        out(f'!! refused: {path} does not exist (a candidate is withdrawn on its measured profile)')
        return 3
    v = profile_verdict(prof).get(arm)
    if v is None:
        out(f'!! refused: {arm} is not in the profile')
        return 3
    if v[0]:
        out(f'!! refused: {arm} passes both budgets; nothing to withdraw')
        return 2
    rec.setdefault('withdrawn', {})[arm] = {'reason': reason.strip(), 'date': now(), 'failed': v[1], 'profile': v[2],
                                            'profile_file': str(path), 'profile_sha256': _sha(path),
                                            'covers': [a for a in CA.NEW if covers(a, {arm: 1}) == arm or a == arm]}
    save(rec)
    out(f'withdrew {arm} ({"; ".join(v[1])}); recorded in {RECORD}')
    return 0


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------- submit helper
def write_submit(rec, stage, runs, need_runs, smoke, settings_of=None, out=print):
    js, prob = L.jobs(runs, smoke, written=written(rec), need_runs=need_runs, settings_of=settings_of)
    for p in prob:
        out('!! ' + p)
    if prob:
        out('!! nothing written: resolve the problems above')
        return None
    if not js:
        out(f'== {stage}: nothing new to write (every run is complete or already in a submit file)')
        return []
    n = len([k for k in rec.get('ledger', {}) if k.startswith(stage)]) + 1
    path = Path(f'submit_{stage}_{n}.sh')
    lines = L.submit_lines(js)
    path.write_text(''.join(x + '\n' for x in lines))
    rec.setdefault('ledger', {})[f'{stage}_{n}'] = [[j['setting'], a, j['seed'], path.name] for j in js for a in j['arms']]
    save(rec)
    gh = sum(j['expected_h'] for j in js)
    res = sum(j['limit_h'] for j in js)
    nr = sum(len(j['arms']) for j in js)
    from collections import Counter
    by = Counter(j['gpu'] for j in js)
    out('\n'.join(lines))
    out(f'== {stage}: {nr} runs in {len(js)} packed jobs ({dict(by)}), expected {gh:.1f} GPU-h, reserved {res:.1f} '
        f'GPU-h; wall-clock about {wall(js):.1f} h at the planning slots; written to {path} (bash {path})')
    return js


def wall(js):
    """Expected wall-clock hours of the jobs at scripts/sbatch/aoraki_plan_slots.conf (8 RTX6000, 3 L40S)."""
    sys.path.insert(0, str(REPO / 'scripts' / 'stage_d'))
    import plan as P
    slots = P.plan_slots()
    tot = 0.0
    for g in {j['gpu'] for j in js}:
        hs = sorted((j['expected_h'] for j in js if j['gpu'] == g), reverse=True)
        lanes = [0.0] * max(1, int(slots.get(g, 1)))
        for h in hs:
            lanes[lanes.index(min(lanes))] += h
        tot = max(tot, max(lanes))
    return tot


def _runs(paths):
    from cp10_runs import load_runs
    return load_runs(paths, verbose=False) if paths else {}


# ------------------------------------------------------------------------------------------------- stage 1: step L
def gate(rec, profile, out=print):
    prof = profile_rows(profile)
    if prof is None:
        out(f'!! refused: {profile} does not exist (stage 0: pipeline_0052.py profile-submit, then the job)')
        return False
    v, rc = cmd_profile_check(profile, out)
    if rc:
        out('!! refused: step L needs every new candidate to pass the profile budgets or to be withdrawn')
        return False
    rec['profile'] = {'file': str(profile), 'sha256': _sha(profile), 'gpu': prof.get('gpu'), 'date': now(),
                      'verdict': {a: {'ok': ok, 'reasons': why, 'numbers': nums} for a, (ok, why, nums) in v.items()}}
    return True


def stepl_arms(rec):
    wd = rec.get('withdrawn', {})
    return {s: [a for a in arms if a not in wd and covers(a, {x: 1 for x in wd}) not in wd] for s, arms in L.PLAN.items()}


def cmd_stepl_submit(paths, smoke, profile, out=print):
    rec = load()
    if 'step_l' in rec:
        out('!! step L is recorded; nothing more to submit')
        return 2
    if 'step_l_submitted' not in rec and not gate(rec, profile, out):
        return 3
    runs = _runs(paths)
    L.PLAN.update(stepl_arms(rec))
    need_runs = [(s, L.name(a, lr), k) for s, a, lr, k in L.plan_runs(runs)]
    js = write_submit(rec, 'step_l', runs, need_runs, smoke, out=out)
    if js is None:
        return 4
    if 'step_l_submitted' not in rec:
        rec['step_l_submitted'] = {'date': now(), 'profile': rec['profile']['sha256']}
        save(rec)
    return 0


def cmd_stepl_record(paths, out=print):
    rec = load()
    if not need(rec, 'step_l_submitted', 'step L was never submitted through the pipeline', out):
        return 3
    runs = _runs(paths)
    L.PLAN.update(stepl_arms(rec))
    g = L.grids(runs)
    pend = [(s, a, max(x)) for (s, a), x in g.items() if max(x) not in L.GRID and
            any((s, L.name(a, max(x)), k) not in runs for k in L.SEEDS)]
    if pend:
        out('!! not recorded: grid extensions still to run: ' + ', '.join(f'{s}/{a} lr {lr}' for s, a, lr in pend)
            + ' (pipeline_0052.py stepl-submit writes them)')
        return 3
    if L.RECORD.exists():
        out(f'{L.RECORD} exists (recorded before); linking it')
    else:
        rc = L.record(runs, out)
        if rc:
            return rc
    lr = L.read_record()
    rec['step_l'] = {'file': str(L.RECORD.relative_to(REPO)) if L.RECORD.is_relative_to(REPO) else str(L.RECORD),
                     'sha256': _sha(L.RECORD), 'date': now(),
                     'lrs': {s: {a: d['lr'] for a, d in v['arms'].items()} for s, v in lr['settings'].items()},
                     'edge': {f'{s}/{a}': d['flags'] for s, v in lr['settings'].items() for a, d in v['arms'].items()
                              if any(f.startswith('EDGE') for f in d['flags'])},
                     'horizon_note': 'lrs tuned at 100 rounds; Stage D CIFAR / DomainNet main runs 500 rounds'}
    save(rec)
    out(f'step L recorded in {RECORD}')
    return 0


def tuned_lr(rec, setting, arm):
    """The step-L lr of `arm` (its lr family) on a development setting (k5 takes main's)."""
    src = CA.LR_SOURCE.get(setting, setting)
    fam = CA.lr_family(arm)
    if arm == CA.COMBO:
        fam = rec['c2']['lr_family']
    return rec['step_l']['lrs'].get(src, {}).get(fam)


def dev_name(rec, setting, arm):
    return L.name(arm, tuned_lr(rec, setting, arm))


# ------------------------------------------------------------------------------------------------- dev configs
def dev_tree():
    """Configs C1 needs beyond step L's: on k5 every step-L FedHera-side arm and new candidate at every lr; on main /
    dn_main / k5 the F1 variants at every lr. {relative path: text}."""
    files = {}
    for s in CA.DEV_SETTINGS:
        arms = list(CA.VARIANTS) + ([CA.REFERENCE, CA.METHOD_0051] + list(CA.FAMILIES) if s == 'k5' else [])
        for a in arms:
            d = CA.definition(a)
            if d is not None:
                files[f'{s}/cp10_{a}.yaml'] = (f"_base_ : ['./cp10_{d[0]}.yaml']\n# CP-10d 0052 candidate {a} "
                                               f"(scripts/analysis/cand_0052.py): {d[0]} plus these flags.\n"
                                               + CA.yaml_flags(d[1]))
            for lr in L.FULL_GRID:
                if lr == L.DEFAULT_LR:
                    continue
                n = f'cp10_{L.name(a, lr)}.yaml'
                if s == 'k5' and a in (CA.REFERENCE, CA.METHOD_0051) and (L.CONF / s / n).exists() and \
                        'CP-10d 0052' not in (L.CONF / s / n).read_text():
                    continue
                files[f'{s}/{n}'] = f"_base_ : ['./cp10_{a}.yaml']\n# CP-10d 0052 development: only the local lr changes.\nlocal_lr: {lr}\n"
    return files


def combo_files(client, server, lrs):
    base, flags = CA.combo_definition(client, server)
    files = {}
    for s in CA.DEV_SETTINGS:
        files[f'{s}/cp10_{CA.COMBO}.yaml'] = (
            f"_base_ : ['./cp10_{base}.yaml']\n# CP-10d 0052 C2 combination (pipeline_0052.py c2-submit): client rule "
            f"{client} x server rule {server}.\n" + CA.yaml_flags(flags))
        lr = lrs[s]
        if lr != L.DEFAULT_LR:
            files[f'{s}/cp10_{L.name(CA.COMBO, lr)}.yaml'] = (
                f"_base_ : ['./cp10_{CA.COMBO}.yaml']\n# CP-10d 0052 C2: the F1 family's tuned lr.\nlocal_lr: {lr}\n")
    return files


def llm_tree():
    files = {}
    for ds, (setting, lr0, rounds, hold) in LLM.items():
        for a in (CA.REFERENCE, CA.METHOD_0051) + tuple(CA.NEW):
            d = CA.definition(a) if a != CA.COMBO else None
            if a == CA.COMBO:
                continue   # written by llm-submit when the combination is the method
            base = d[0] if d else a
            head = (f"_base_ : ['../../stage_c/{ds}/{setting}/sc_{base}.yaml']\n"
                    f"# CP-10d 0052 LEDGAR / NI / Dolly short-horizon lr rule (docs/SWEEP_D.md amendment 2026-12-24):\n"
                    f"# {rounds} rounds, uniform validation hold-out of {hold} training rows, sparse test.\n"
                    f"round: {rounds}\nprism_val_holdout: {hold}\nprism_eval_schedule: sparse\n")
            files[f'llm_{ds}/cp10_{a}.yaml'] = head + (CA.yaml_flags(d[1]) if d else '')
            for f, tag in LLM_FACTORS.items():
                if f == 1.0:
                    continue
                files[f'llm_{ds}/cp10_{a}_lr{tag}.yaml'] = (f"_base_ : ['./cp10_{a}.yaml']\n# CP-10d 0052: {f:g} x the "
                                                            f"a-priori lr.\nlocal_lr: {f * lr0!r}\n")
    return files


def cmd_configs(check=False, out=print):
    rc = L.configs(check)
    bad = []
    for rel, txt in sorted({**dev_tree(), **llm_tree()}.items()):
        p = L.CONF / rel
        if check:
            if not p.exists() or p.read_text() != txt:
                bad.append(rel)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt)
    if bad:
        out('MISMATCH: ' + ', '.join(bad))
        return 1
    out(f'OK {len(dev_tree())} C1 and {len(llm_tree())} LEDGAR / NI / Dolly configs written / checked')
    return rc


# ------------------------------------------------------------------------------------------------- stage 2-4: C1 / C2 / decision
def c1_arms(rec):
    wd = rec.get('withdrawn', {})
    arms = [CA.REFERENCE, CA.METHOD_0051] + list(CA.FAMILIES) + list(CA.VARIANTS)
    return [a for a in arms if a not in wd and covers(a, {x: 1 for x in wd}) not in wd and
            not (a in CA.NEW and any(tuned_lr(rec, s, a) is None for s in CA.DEV_SETTINGS))]


def c1_runs(rec):
    return [(s, dev_name(rec, s, a), k) for s in CA.DEV_SETTINGS for a in c1_arms(rec) for k in L.SEEDS]


def cmd_c1_submit(paths, smoke, out=print):
    rec = load()
    if not need(rec, 'step_l', 'C1 runs every candidate at its step-L lr', out):
        return 3
    runs = _runs(paths)
    js = write_submit(rec, 'c1', runs, c1_runs(rec), smoke, settings_of=DEV_SETTINGS_DEF, out=out)
    return 4 if js is None else 0


def scores(runs, names, seeds):
    """{(setting, arm): {'per_seed': {k: score}, 'collapse': [..]}}, problems (arm -> run name via names)."""
    sc, prob = {}, []
    for (s, a), n in names.items():
        c = sc.setdefault((s, a), {'per_seed': {}, 'collapse': []})
        for k in seeds:
            r = runs.get((s, n, k))
            if r is None or not r['complete']:
                prob.append(f'{"MISSING" if r is None else "INCOMPLETE"} {s}/{n}/seed {k}')
                continue
            v, why = L.run_score(r)
            if v is None:
                prob.append(f'NO VAL {s}/{n}/seed {k}')
                continue
            c['per_seed'][k] = v
            c['collapse'] += [f'{s} seed {k}: {w}' for w in why]
    for s in {s for s, _ in names}:
        for k in seeds:
            ms = {runs[(s, n, k)]['model'] for (s_, _), n in names.items() if s_ == s and (s, n, k) in runs}
            if len(ms) > 1:
                prob.append(f'{s} seed {k}: runs on several device models {sorted(ms)}')
    return sc, prob


def paired(sc, a, b, settings, seeds):
    """Gain of a over b: pooled mean difference over every (setting, seed) pair, per setting, one-sided paired t."""
    from scipy.stats import t as student_t
    d = [sc[(s, a)]['per_seed'][k] - sc[(s, b)]['per_seed'][k] for s in settings for k in seeds]
    per = {s: float(np.mean([sc[(s, a)]['per_seed'][k] - sc[(s, b)]['per_seed'][k] for k in seeds])) for s in settings}
    d = np.asarray(d, float)
    sd = float(d.std(ddof=1))
    if sd == 0:
        t, p = (math.inf, 0.0) if d.mean() > 0 else (-math.inf, 1.0)
    else:
        t = float(d.mean() / (sd / math.sqrt(len(d))))
        p = float(student_t.sf(t, len(d) - 1))
    return float(d.mean()), per, t, p


def _marks(g):
    return ' '.join(f'>={int(m * 100)}' for m in MARKS if g >= m) or '-'


def gains_table(rec, sc, arms, settings, seeds, out=print):
    res = {}
    out(f"  {'arm':34s} " + ' '.join(f'{s:>9s}' for s in settings) + '   pooled    t      p   marks  collapse')
    for a in arms:
        g, per, t, p = paired(sc, a, CA.REFERENCE, settings, seeds)
        col = [x for s in settings for x in sc[(s, a)]['collapse']]
        res[a] = {'gain': g, 'per_setting': per, 't': t, 'p': p, 'collapse': col,
                  'per_seed': {s: {str(k): sc[(s, a)]['per_seed'][k] - sc[(s, CA.REFERENCE)]['per_seed'][k]
                                   for k in seeds} for s in settings}}
        out(f'  {a:34s} ' + ' '.join(f'{100 * per[s]:+8.2f}p' for s in settings) +
            f'  {100 * g:+6.2f}p {t:6.2f} {p:6.4f}  {_marks(g):6s} {"; ".join(col) or "no"}')
    return res


def c1_names(rec, arms):
    return {(s, a): dev_name(rec, s, a) for s in CA.DEV_SETTINGS for a in arms}


def cmd_c2_submit(paths, smoke, out=print):
    rec = load()
    if not need(rec, 'step_l', 'C2 follows C1', out):
        return 3
    runs = _runs(paths)
    if 'c2' not in rec:
        arms = c1_arms(rec)
        sc, prob = scores(runs, c1_names(rec, arms), L.SEEDS)
        if prob:
            for p in prob:
                out('!! ' + p)
            out('!! refused: C1 is not complete')
            return 3
        out('== C1 gains over tuned FedHera M2 (validation, seeds 0-2; points)')
        g = gains_table(rec, sc, [a for a in arms if a != CA.REFERENCE], CA.DEV_SETTINGS, L.SEEDS, out)
        cl = [a for a in CA.CLIENT_RULES if a in g]
        sv = [a for a in CA.SERVER_RULES if a in g]
        client = max(cl, key=lambda a: g[a]['gain']) if cl else None
        server = max(sv, key=lambda a: g[a]['gain']) if sv else None
        wd = rec.get('withdrawn', {})
        run = (client is not None and server is not None and g[client]['gain'] > 0 and g[server]['gain'] > 0
               and CA.PROFILE_COMBO not in wd and CA.COMBO not in wd)
        why = ('both rules gain' if run else
               'combination withdrawn' if CA.PROFILE_COMBO in wd or CA.COMBO in wd else
               'the best client rule or the best server rule does not gain over tuned FedHera (pooled)')
        c2 = {'client': client, 'server': server, 'run': run, 'reason': why, 'c1_gains': g,
              'lr_family': CA.lr_family(client) if client else None}
        if run:
            c2['definition'] = dict(zip(('base', 'flags'), CA.combo_definition(client, server)))
        put_once(rec, 'c2', c2, out)
        out(f"== C2: client rule {client}, server rule {server}: {'RUN' if run else 'NOT RUN'} ({why})")
    c2 = rec['c2']
    if not c2['run']:
        return 0
    lrs = {s: tuned_lr(rec, s, CA.COMBO) for s in CA.DEV_SETTINGS}
    for rel, txt in combo_files(c2['client'], c2['server'], lrs).items():
        p = L.CONF / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.read_text() != txt:
            out(f'!! {p} exists with other content: refused')
            return 3
        p.write_text(txt)
    need_runs = [(s, L.name(CA.COMBO, lrs[s]), k) for s in CA.DEV_SETTINGS for k in L.SEEDS]
    js = write_submit(rec, 'c2', runs, need_runs, smoke, settings_of=DEV_SETTINGS_DEF, out=out)
    return 4 if js is None else 0


def cmd_dev_decide(paths, profile, out=print):
    rec = load()
    if not need(rec, 'c2', 'the dev decision needs C1 complete and the C2 choice (pipeline_0052.py c2-submit)', out):
        return 3
    runs = _runs(paths)
    arms = c1_arms(rec) + ([CA.COMBO] if rec['c2']['run'] else [])
    sc, prob = scores(runs, c1_names(rec, arms), L.SEEDS)
    if prob:
        for p in prob:
            out('!! ' + p)
        out('!! refused: C1 / C2 are not complete')
        return 3
    prof = profile_rows(profile)
    verdict = profile_verdict(prof, rec.get('withdrawn', {})) if prof else {}
    out('== development decision (validation, seeds 0-2, CIFAR main / k5 / DomainNet main): gain over tuned FedHera M2')
    g = gains_table(rec, sc, [a for a in arms if a != CA.REFERENCE], CA.DEV_SETTINGS, L.SEEDS, out)
    elig = {}
    for a, r in g.items():
        why = []
        if any(v <= 0 for v in r['per_setting'].values()):
            why.append('does not gain on every setting')
        if r['collapse']:
            why.append('collapse / divergence')
        b = budget_ok(rec, a, verdict)
        if b is False:
            why.append('fails the GPU budget' if a not in rec.get('withdrawn', {}) else 'withdrawn')
        if b is None and a in CA.NEW:
            why.append('no profile')
        elig[a] = why
    ok = [a for a, w in elig.items() if not w]
    winner = max(ok, key=lambda a: g[a]['gain']) if ok else None
    for a, w in elig.items():
        out(f"  {a:34s} {'eligible' if not w else 'not eligible: ' + '; '.join(w)}")
    out(f"== dev winner: {winner or 'none (the frozen method stays; nothing goes to wave 2)'}")
    put_once(rec, 'dev', {'winner': winner, 'gains': g, 'eligibility': elig,
                          'rule': 'largest pooled gain among candidates gaining on every setting, no collapse, budgets met'},
             out)
    return 0


# ------------------------------------------------------------------------------------------------- stage 5-6: wave 2 / confirm
def wave2_names(rec):
    w = rec['dev']['winner']
    return {(s, a): dev_name(rec, s, a) for s in CA.DEV_SETTINGS for a in (w, CA.REFERENCE)}


def cmd_wave2_submit(paths, smoke, out=print):
    rec = load()
    if not need(rec, 'dev', 'wave 2 runs the dev winner', out):
        return 3
    if not rec['dev']['winner']:
        out('!! refused: the dev decision found no winner; the frozen method stays (pipeline_0052.py confirm records it)')
        return 3
    runs = _runs(paths)
    need_runs = [(s, n, k) for (s, a), n in wave2_names(rec).items() for k in WAVE2_SEEDS]
    js = write_submit(rec, 'wave2', runs, need_runs, smoke, settings_of=DEV_SETTINGS_DEF, out=out)
    return 4 if js is None else 0


def frozen_method():
    sys.path.insert(0, str(REPO / 'scripts' / 'stage_d'))
    import registry as R
    rec, why = R.read_b4(require_final=False)
    return rec['winner'] if rec else CA.METHOD_0051


def cmd_confirm(paths, out=print):
    rec = load()
    if not need(rec, 'dev', 'the confirmation follows the dev decision', out):
        return 3
    w = rec['dev']['winner']
    if not w:
        put_once(rec, 'confirm', {'adopted': False, 'method': frozen_method(), 'target_met': False,
                                  'reason': 'no dev winner'}, out)
        out(f'== no dev winner: the frozen method {frozen_method()} stays')
        return 0
    runs = _runs(paths)
    sc, prob = scores(runs, wave2_names(rec), WAVE2_SEEDS)
    if prob:
        for p in prob:
            out('!! ' + p)
        out('!! refused: wave 2 is not complete')
        return 3
    out(f'== confirmation (validation, fresh seeds {WAVE2_SEEDS}): {w} vs tuned FedHera M2')
    g = gains_table(rec, sc, [w], CA.DEV_SETTINGS, WAVE2_SEEDS, out)[w]
    col = bool(g['collapse'])
    if g['gain'] >= ADOPT_GAIN and g['p'] < ALPHA and not col:
        adopted, met, why = True, True, f'gain {100 * g["gain"]:.2f} >= 3.0 points, p {g["p"]:.4f} < {ALPHA}, no collapse'
    elif g['gain'] >= ADOPT_MIN_GAIN and g['p'] < ALPHA and not col:
        adopted, met, why = True, False, (f'gain {100 * g["gain"]:.2f} points >= 1.0 but < 3.0, p {g["p"]:.4f} < '
                                          f'{ALPHA}: adopted, the 3-point target NOT met')
    else:
        adopted, met, why = False, False, (f'gain {100 * g["gain"]:.2f} points, p {g["p"]:.4f}, collapse {col}: '
                                           'not adopted, the frozen method stays')
    method = w if adopted else frozen_method()
    out(f'== {why}; Stage D method: {method}')
    if put_once(rec, 'confirm', {'adopted': adopted, 'method': method, 'target_met': met, 'reason': why,
                                 'candidate': w, 'result': g}, out):
        mirror_b4(rec['confirm'], out)
    return 0


def mirror_b4(conf, out=print):
    """Adds the confirmation to docs/B4_RECORD.json as 'pipeline_0052' (the frozen hashes in it are not touched)."""
    sys.path.insert(0, str(REPO / 'scripts' / 'stage_d'))
    import registry as R
    p = Path(R.B4_RECORD)
    if not p.exists():
        out(f'(no {p}: confirmation kept in {RECORD} only)')
        return
    b4 = json.loads(p.read_text())
    if 'pipeline_0052' in b4:
        return
    b4['pipeline_0052'] = {k: conf[k] for k in ('adopted', 'method', 'target_met', 'reason', 'date')}
    p.write_text(json.dumps(b4, indent=1) + '\n')
    out(f'confirmation mirrored into {p} (key pipeline_0052)')


# ------------------------------------------------------------------------------------------------- stage 7: LEDGAR / NI / Dolly
def llm_settings():
    return {f'llm_{ds}': {'dataset': ds, 'stage_c': f'{ds}/{v[0]}', 'holdout': v[3], 'rounds': v[2]}
            for ds, v in LLM.items()}


def llm_name(arm, f):
    return arm if f == 1.0 else f'{arm}_lr{LLM_FACTORS[f]}'


def llm_method_files(method):
    """Configs for a method that llm_tree() does not have (the combination)."""
    if method != CA.COMBO:
        return {}
    files = {}
    rec = load()
    base, flags = rec['c2']['definition']['base'], rec['c2']['definition']['flags']
    for ds, (setting, lr0, rounds, hold) in LLM.items():
        files[f'llm_{ds}/cp10_{method}.yaml'] = (f"_base_ : ['./cp10_{base}.yaml']\n# CP-10d 0052: the adopted "
                                                 f"combination.\n" + CA.yaml_flags(flags))
        for f, tag in LLM_FACTORS.items():
            if f != 1.0:
                files[f'llm_{ds}/cp10_{method}_lr{tag}.yaml'] = (f"_base_ : ['./cp10_{method}.yaml']\nlocal_lr: "
                                                                 f"{f * lr0!r}\n")
    return files


def cmd_llm_submit(paths, smoke, out=print):
    rec = load()
    if not need(rec, 'confirm', 'the LEDGAR / NI / Dolly rule tunes the Stage D method', out):
        return 3
    method = rec['confirm']['method']
    for rel, txt in llm_method_files(method).items():
        p = L.CONF / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
    runs = _runs(paths)
    need_runs = [(f'llm_{ds}', llm_name(a, f), k) for ds in LLM for a in dict.fromkeys((method, CA.REFERENCE))
                 for f in LLM_FACTORS for k in LLM_SEEDS]
    js = write_submit(rec, 'llm', runs, need_runs, smoke, settings_of=llm_settings(), out=out)
    return 4 if js is None else 0


def llm_choose(cells):
    ok = {f: c['pooled'] for f, c in cells.items() if c['pooled'] is not None and not c['diverged']}
    if not ok:
        return None, ['every lr diverged']
    best = max(ok.values())
    f = min(x for x, v in ok.items() if v >= best - L.TIE)
    return f, ([f'EDGE: {f:g} x is the largest factor (no extension in the cheap rule)'] if f == max(LLM_FACTORS) else [])


def cmd_llm_record(paths, out=print):
    rec = load()
    if not need(rec, 'confirm', 'the LEDGAR / NI / Dolly rule follows the confirmation', out):
        return 3
    method = rec['confirm']['method']
    runs = _runs(paths)
    res, prob = {}, []
    for ds, (setting, lr0, rounds, hold) in LLM.items():
        for a in dict.fromkeys((method, CA.REFERENCE)):
            cells = {}
            for f in LLM_FACTORS:
                c = {'per_seed': {}, 'pooled': None, 'diverged': []}
                for k in LLM_SEEDS:
                    r = runs.get((f'llm_{ds}', llm_name(a, f), k))
                    if r is None or not r['complete']:
                        prob.append(f'{"MISSING" if r is None else "INCOMPLETE"} llm_{ds}/{llm_name(a, f)}/seed {k}')
                        continue
                    from select_cp10 import last10
                    v = last10(r['ev'], 'val_acc')
                    if v is None:
                        prob.append(f'NO VAL llm_{ds}/{llm_name(a, f)}/seed {k}')
                        continue
                    c['per_seed'][k] = v
                    if any(x.get('train_loss') is not None and not math.isfinite(float(x['train_loss']))
                           for x in r.get('rounds') or []):
                        c['diverged'].append(f'seed {k}: non-finite training loss')
                if len(c['per_seed']) == len(LLM_SEEDS):
                    c['pooled'] = float(np.mean(list(c['per_seed'].values())))
                cells[f] = c
            if all(c['pooled'] is not None for c in cells.values()):
                f, flags = llm_choose(cells)
                res.setdefault(ds, {})[a] = {'factor': f, 'lr': None if f is None else f * lr0, 'flags': flags,
                                             'pooled': {str(x): c['pooled'] for x, c in cells.items()}}
                out(f'  {ds:20s} {a:34s} ' + ' '.join(f'{x:g}x {c["pooled"]:.4f}' for x, c in cells.items())
                    + f'  -> {f}x' + (f' [{"; ".join(flags)}]' if flags else ''))
    if prob:
        for p in prob:
            out('!! ' + p)
        out('!! not recorded: the LEDGAR / NI / Dolly runs are not complete')
        return 3
    put_once(rec, 'llm', {'method': method, 'lrs': res, 'a_priori': {ds: v[1] for ds, v in LLM.items()}}, out)
    return 0


# ------------------------------------------------------------------------------------------------- wave 1 (seen)
WAVE1_TYPED = {   # Yasmeen, 2026-12-24 02:19 (pooled validation, sweep D wave 1, CIFAR main, seeds 0-2)
    'fedhera_m2 lr 0.005': 0.255, 'fedhera_m2 lr 0.01': 0.668, 'fedhera_m2 lr 0.02': 0.837,
    'fedhera_prismagg_m2 - fedhera_m2 at lr 0.01 (points)': 0.40,
    'FedHera-D (fedhera_m2_d*, every beta)': 'collapses to 1-2 % accuracy',
    'headroom fedhera_m2_top - fedhera_m2 (points)': 7.2, 'headroom fedhera_m2_top_iid - fedhera_m2 (points)': 22.1}


def cmd_wave1(paths, out=print):
    rec = load()
    if 'wave1_seen' in rec:
        out(f'wave 1 was recorded on {rec["wave1_seen"]["date"]}')
        return 0
    import sweep_d
    lines = []
    try:
        sweep_d.report(_runs(paths), out=lines.append)
    except Exception as e:   # noqa: BLE001  (the typed numbers are recorded even if log/ is incomplete)
        lines.append(f'sweep_d.py report failed: {e!r}')
    for x in lines:
        out(x)
    put_once(rec, 'wave1_seen', {'typed': WAVE1_TYPED, 'report': lines,
                                 'note': 'seen before CP-10d 0052; no 0052 run existed'}, out)
    return 0


# ------------------------------------------------------------------------------------------------- status / resubmit
STAGES = ['step_l', 'c1', 'c2', 'wave2', 'llm']


def cmd_status(paths, out=print):
    rec = load()
    runs = _runs(paths)
    for key in ('wave1_seen', 'profile', 'withdrawn', 'step_l_submitted', 'step_l', 'c2', 'dev', 'confirm', 'llm', 'stage_d'):
        v = rec.get(key)
        out(f'  {key:18s} ' + ('-' if v is None else (v.get('date', '') if isinstance(v, dict) and 'date' in v
                                                       else ', '.join(v) if isinstance(v, dict) else str(v))))
    for st in STAGES:
        rows = [tuple(x[:3]) for k, v in rec.get('ledger', {}).items() if k.startswith(st) for x in v]
        if rows:
            done = sum(1 for x in rows if x in runs and runs[x]['complete'])
            out(f'  ledger {st:10s} {done}/{len(rows)} runs complete')
    return 0


def cmd_resubmit(stage, paths, smoke, out=print):
    rec = load()
    runs = _runs(paths)
    keys = [k for k in rec.get('ledger', {}) if k.startswith(stage + '_')]
    if not keys:
        out(f'!! nothing of {stage} was written')
        return 2
    redo = [tuple(x[:3]) for k in keys for x in rec['ledger'][k] if not (tuple(x[:3]) in runs and
                                                                          runs[tuple(x[:3])]['complete'])]
    if not redo:
        out(f'== {stage}: every written run is complete')
        return 0
    for k in keys:
        rec['ledger'][k] = [x for x in rec['ledger'][k] if tuple(x[:3]) not in set(redo)]
    sets = {**L.SETTINGS, **DEV_SETTINGS_DEF, **llm_settings()}
    js = write_submit(rec, stage, runs, redo, smoke, settings_of=sets, out=out)
    return 4 if js is None else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['configs', 'profile-submit', 'profile-check', 'withdraw', 'stepl-submit',
                                    'stepl-record', 'c1-submit', 'c2-submit', 'dev-decide', 'wave2-submit', 'confirm',
                                    'llm-submit', 'llm-record', 'stage-d', 'status', 'resubmit', 'wave1'])
    ap.add_argument('args', nargs='*')
    ap.add_argument('--smoke')
    ap.add_argument('--profile', default=PROFILE_DEFAULT)
    ap.add_argument('--reason')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args(argv)
    c = a.cmd
    if c == 'configs':
        return cmd_configs(a.check)
    if c == 'profile-submit':
        return cmd_profile_submit()
    if c == 'profile-check':
        return cmd_profile_check(a.args[0] if a.args else a.profile)[1]
    if c == 'withdraw':
        if not a.args:
            print('usage: withdraw ARM --reason TEXT')
            return 2
        return cmd_withdraw(a.args[0], a.reason, a.profile)
    if c == 'stage-d':
        sys.path.insert(0, str(REPO / 'scripts' / 'stage_d'))
        import tuned
        ok, why = tuned.ready()
        print('Stage D ready: python scripts/stage_d/make_submit.py --smoke <merged smoke.json> --runs log/'
              if ok else f'!! refused: {why}')
        return 0 if ok else 3
    if c == 'resubmit':
        if not a.args or a.args[0] not in STAGES:
            print(f'usage: resubmit {{{",".join(STAGES)}}} log/ --smoke S')
            return 2
        return cmd_resubmit(a.args[0], a.args[1:], a.smoke)
    fn = {'stepl-submit': lambda: cmd_stepl_submit(a.args, a.smoke, a.profile),
          'stepl-record': lambda: cmd_stepl_record(a.args), 'c1-submit': lambda: cmd_c1_submit(a.args, a.smoke),
          'c2-submit': lambda: cmd_c2_submit(a.args, a.smoke), 'dev-decide': lambda: cmd_dev_decide(a.args, a.profile),
          'wave2-submit': lambda: cmd_wave2_submit(a.args, a.smoke), 'confirm': lambda: cmd_confirm(a.args),
          'llm-submit': lambda: cmd_llm_submit(a.args, a.smoke), 'llm-record': lambda: cmd_llm_record(a.args),
          'status': lambda: cmd_status(a.args), 'wave1': lambda: cmd_wave1(a.args)}
    return fn[c]()


if __name__ == '__main__':
    sys.exit(main())
