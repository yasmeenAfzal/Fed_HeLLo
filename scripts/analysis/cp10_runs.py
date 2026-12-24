"""Shared run discovery for the CP-10 analysis scripts (compare_cp10.py, diagnose_kalman.py, gpu_of_group.py).

Any argument may be:
  - a run directory (the engine's prism*/ folder, holding rounds.jsonl / run_manifest.json),
  - an sbatch result directory (log/cp10_<job>_seed<k>[/<setting>[/<arm>]]; links are followed),
  - a setting directory or the experiments root (e.g. log/cifar100/.../fedprism/experiments/fedprism_cp10), or
  - the whole log/ directory.
Every run is identified from its own resolved path and manifest, never from the link names, so the same run
reached twice (through a link and directly) is counted once.

Path layout written by the engine: .../fedprism_cp10/[<setting>/]cp10_<arm>_<YYYY-MM-DD_hh-mm-ss>/prism[_<tag>]
  setting: the folder holding cp10_<arm>.yaml; configs directly in fedprism_cp10/ are the first seed-0 run,
           labelled 'main_noholdout'. Settings whose name starts with '_' (memory checks) are skipped.
  seed:    manifest config 'seed'; older manifests lack it, then '_seed<k>' in the path, else 0 (flagged).
"""
import json
import os
import re
import sys
from pathlib import Path

_RUN_RE = re.compile(r'fedprism_cp10/(?:(.+)/)?cp10_(.+?)_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d/prism[^/]*$')
# CP-10d 0030: Stage C / D runs of config/experiments/stage_c/<dataset>/<setting>/sc_<arm>.yaml; their setting key is
# '<dataset>/<setting>' (e.g. 'ledgar/pat10_roc631')
_RUN_RE_SC = re.compile(r'stage_c/([^/]+/[^/]+)/sc_(.+?)_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d(?:_[^/]*)?/prism[^/]*$')
# CP-10d 0052: Stage D runs with the recorded lrs (scripts/stage_d/tuned.py), under registry.jobs' setting keys
_RUN_RE_SD3 = re.compile(r'stage_d_tuned/s3/([^/]+)/sc_(.+?)_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d(?:_[^/]*)?/prism[^/]*$')
_RUN_RE_SD = re.compile(r'stage_d_tuned/([^/]+/[^/]+)/sc_(.+?)_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d(?:_[^/]*)?/prism[^/]*$')
_ORIG_RE_SC = re.compile(r'stage_c/([^/]+/[^/]+)/sc_(.+?)_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d(?:_[^/]*)?$')


FEDPRISM = 'fedprism_s2'   # CP-10d (0010): FedPRISM is frozen as S2; the analysis shows it under this name


def canonical_arm(path_arm, man):
    """Arm name from the run's own flags, so the config name `fedprism` can change meaning without renaming logs:
    runs of `cp10_fedprism.yaml` made before CP-10d 0010 are the Kalman v1 stage ('fedprism_kalman_v1'); from 0010
    on, `cp10_fedprism.yaml` is S2 and its runs are counted as 'fedprism_s2'. Other arm names are unchanged."""
    if path_arm not in ('fedprism', 'fedprism_kalman_v1'):
        return path_arm
    p = man.get('prism', {}) or {}
    st = p.get('prism_stage2')
    if st == 's2b' and p.get('prism_ess_guard'):
        return 'fedprism_s2c'
    if st in ('s1', 's2', 's2b', 's2j'):
        return 'fedprism_' + st
    if p.get('prism_kalman') is False:
        return 'fedprism_nokalman'
    return 'fedprism_kalman_v1'


def gpu_model(name):
    """Exact device model from the CUDA device name: 'L40S', 'L40', 'RTX6000' (RTX PRO 6000 Blackwell), else the
    name itself ('?' for none). L40S is tested before L40: the partition aoraki_gpu_L40 holds both models."""
    n = str(name or '').upper().replace(' ', '')
    if not n or n == 'NONE':
        return '?'
    if 'L40S' in n:
        return 'L40S'
    if 'L40' in n:
        return 'L40'
    if 'RTXPRO6000' in n or 'RTX6000' in n:
        return 'RTX6000'
    return str(name)


def is_paired(run):
    """True for runs made with the 0007c evaluation flags (RNG-isolated evaluation); earlier runs are NOT PAIRED
    with them and are ignored by the GPU-model guard. Original-engine runs with a run_meta.json (CP-10d 0021) are
    paired by construction: they evaluate test every round, as the confirmation protocol does for every arm."""
    if run['man'].get('engine') == 'original':
        return True
    p = run['man'].get('prism', {}) or {}
    return bool(p.get('prism_eval_isolate_rng'))


def jl(p):
    p = Path(p)
    if not p.exists():
        return []
    out = []
    for x in p.read_text().splitlines():
        if x.strip():
            try:
                out.append(json.loads(x))
            except json.JSONDecodeError:   # a run killed mid-write can leave a partial last line
                pass
    return out


def _is_run(d):
    return (Path(d) / 'run_manifest.json').exists() or (Path(d) / 'rounds.jsonl').exists() \
        or (Path(d) / 'run_meta.json').exists()


def discover(paths):
    """Resolved run directories under the given paths, deduplicated, sorted."""
    seen = {}
    for p in map(Path, paths):
        if not p.exists():
            print(f'WARNING: {p} does not exist', file=sys.stderr)
            continue
        if _is_run(p):
            seen[str(p.resolve())] = p.resolve()
            continue
        for d, dirs, files in os.walk(p, followlinks=True):
            if 'run_manifest.json' in files or 'rounds.jsonl' in files:
                r = Path(d).resolve()
                seen[str(r)] = r
                dirs[:] = []
            elif 'run_meta.json' in files and 'exp_log.txt' in files:   # original engine (CP-10d 0021)
                r = Path(d).resolve()
                seen[str(r)] = r
    return [seen[k] for k in sorted(seen)]


_ORIG_RE = re.compile(r'fedprism_cp10/(?:(.+)/)?cp10_(.+?)_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d(?:_[^/]*)?$')
_ORIG_LINE = re.compile(r't\s+(\d+): train_loss = [^,]+, norm = [^,]+, test_acc = ([0-9.]+)')
# LEDGAR through the original engine prints macro- and micro-F1; macro-F1 is the dataset's metric (CP-10d 0030)
_ORIG_LINE_F1 = re.compile(r't\s+(\d+): train_loss = [^,]+, norm = [^,]+, test_macro_f1 = ([0-9.]+), '
                           r'test_micro_f1 = ([0-9.]+)')


def describe_original(run_dir):
    """An original-engine run (ffm_fedavg + depthffm_fim, unmodified) with the run_meta.json sidecar main.py writes
    (CP-10d 0021): test accuracy per round from exp_log.txt ('t <round>: ... test_acc = <acc>', 3 decimals as that
    engine prints), the same record shape as describe()."""
    run_dir = Path(run_dir).resolve()
    m = _ORIG_RE.search(str(run_dir))
    sc = False
    if not m:
        m = _ORIG_RE_SC.search(str(run_dir))
        sc = m is not None
    if not m:
        return None
    try:
        man = json.loads((run_dir / 'run_meta.json').read_text())
    except (OSError, json.JSONDecodeError):
        return None
    setting = m.group(1) if sc else (m.group(1) or 'main_noholdout').split('/')[-1]
    if setting.startswith('_'):
        return None
    acc = {}
    p = run_dir / 'exp_log.txt'
    if p.exists():
        for line in p.read_text(errors='replace').splitlines():
            mm = _ORIG_LINE.search(line) or _ORIG_LINE_F1.search(line)
            if mm:
                acc[int(mm.group(1))] = float(mm.group(2))
    ev = [{'round': t, 'test_acc': acc[t]} for t in sorted(acc)]
    conf = man.get('config', {}) or {}
    expected = conf.get('round')
    gpu = man.get('gpu')
    return dict(arm=m.group(2), setting=setting, seed=int(conf.get('seed', 0)), man=man, path=run_dir,
                notes=['original engine: test accuracy from exp_log.txt (3 decimals)'], rounds=[{'round': e['round']}
                                                                                              for e in ev],
                ev=ev, n_rounds=len(ev), expected_rounds=expected,
                complete=expected is not None and len(ev) >= int(expected), gpu=gpu, model=gpu_model(gpu),
                node=man.get('hostname'), job=man.get('slurm_job_id'), start=man.get('start_time', ''))


def describe(run_dir):
    run_dir = Path(run_dir).resolve()
    if (run_dir / 'run_meta.json').exists() and not (run_dir / 'run_manifest.json').exists():
        return describe_original(run_dir)
    man = {}
    if (run_dir / 'run_manifest.json').exists():
        try:
            man = json.loads((run_dir / 'run_manifest.json').read_text())
        except json.JSONDecodeError:
            man = {}
    conf = man.get('config', {}) or {}
    notes = []
    tuned = False
    m = _RUN_RE_SD3.search(str(run_dir)) or _RUN_RE_SD.search(str(run_dir))   # CP-10d 0052
    if m:
        sc = tuned = True
    else:
        m = _RUN_RE.search(str(run_dir))
        sc = False
    if not m:
        m = _RUN_RE_SC.search(str(run_dir))
        sc = m is not None
    if not m:
        return None
    setting = m.group(1) if sc else (m.group(1) or 'main_noholdout').split('/')[-1]
    if setting.startswith('_'):
        return None
    arm = canonical_arm(m.group(2), man)
    if arm != m.group(2):
        notes.append(f'config cp10_{m.group(2)}.yaml counted as {arm} (from its flags)')
    seed = conf.get('seed')
    if seed is None:
        ms = re.search(r'_seed(\d+)', str(run_dir))
        seed = int(ms.group(1)) if ms else 0
        notes.append('seed not in manifest, ' + ('taken from the path' if ms else 'assumed 0'))
    rounds, ev = jl(run_dir / 'rounds.jsonl'), jl(run_dir / 'eval.jsonl')
    expected = conf.get('round')
    complete = expected is not None and len(rounds) >= int(expected)
    if expected is None:
        notes.append('expected round count not in manifest')
    gpu = man.get('gpu')
    return dict(arm=arm, setting=setting, seed=int(seed), man=man, path=run_dir, notes=notes, rounds=rounds, ev=ev,
                n_rounds=len(rounds), expected_rounds=expected, complete=complete, gpu=gpu, model=gpu_model(gpu),
                node=man.get('hostname'), tuned=tuned,
                job=man.get('slurm_job_id'), start=man.get('start_time', ''))


def load_runs(paths, verbose=True):
    """{(setting, arm, seed): run}. Duplicates keep the complete run, else the later start time, loudly."""
    runs = {}
    for d in discover(paths):
        r = describe(d)
        if r is None:
            continue
        key = (r['setting'], r['arm'], r['seed'])
        if key in runs:
            old = runs[key]
            # CP-10d 0037: a complete run always wins over an incomplete one (a cancelled re-run never shadows a
            # finished run); among equals, the later start time
            # CP-10d 0052: a Stage D run with the recorded lrs (stage_d_tuned) always wins over a registered-config run
            keep = (r if (r.get('tuned', False), r['complete'], r['start']) >=
                    (old.get('tuned', False), old['complete'], old['start']) else old)
            print(f'WARNING: two runs for {key}: {old["path"]} and {r["path"]}; using ({keep["path"]})',
                  file=sys.stderr)
            runs[key] = keep
        else:
            runs[key] = r
    if verbose:
        print(f'{"setting":20s} {"arm":26s} {"seed":>4s} {"rounds":>9s} {"job":>9s}  gpu')
        for (s, a, k), r in sorted(runs.items()):
            exp = '?' if r['expected_rounds'] is None else r['expected_rounds']
            flag = '' if r['complete'] else '   <-- INCOMPLETE' if r['expected_rounds'] is not None else ''
            print(f'{s:20s} {a:26s} {k:4d} {r["n_rounds"]:>4d}/{str(exp):<4s} {str(r["job"]):>9s}  {r["gpu"]}{flag}')
        for r in runs.values():
            if r['expected_rounds'] is not None and not r['complete']:
                print(f'WARNING: INCOMPLETE run {r["setting"]}/{r["arm"]}/seed {r["seed"]}: '
                      f'{r["n_rounds"]} of {r["expected_rounds"]} rounds ({r["path"]})', file=sys.stderr)
    return runs
