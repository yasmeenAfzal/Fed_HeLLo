"""Prefetch every dataset, model, tokenizer / image processor and metric that a Stage C / D job loads into the HF cache
the jobs use (CP-10d 0038). Run it on the LOGIN NODE (internet), in the fedhello env, from the repo root:

    export HF_HOME=/projects/sciences/computing/afzya097/hf_cache
    python scripts/stage_c/prefetch.py --dry-run     # what is cached / missing, and the size of each missing item
    python scripts/stage_c/prefetch.py               # the same, then download what is missing and verify everything
    python scripts/stage_c/prefetch.py --offline-check-only   # exit 0 iff all cached (submit_smoke_half.sh runs it)

Compute jobs are offline (HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1); the loaders then read the
cache only (utils/datasets_ext.hub_load says so and names this script when an item is missing).

Where the names come from (nothing is typed in by hand):
  * the configs: every config/experiments/stage_c/**.yaml and config/experiments/fedprism_cp10/**.yaml (the Stage C
    and Stage D trees; the smoke wrappers inherit from stage_c), loaded with mmengine: the (dataset, model,
    model_heterogeneity) values that runs use;
  * the code: every load_dataset / hub_load / from_pretrained / evaluate.load call with literal arguments in
    utils/, algorithms/, main.py and test.py, read with `ast`. Arguments such as HUB['ledgar'] or DOLLY_FILES['train']
    are resolved from utils/datasets_ext.py; HUB[name] under `if name == '<x>'` resolves to HUB['<x>']. A call is kept
    when its dataset (HUB key, enclosing `args.dataset == ...` / `name == ...` test, or a dataset name inside its
    arguments) is used by a config, and every enclosing `args.model_heterogeneity == ...` / `args.model == ...` test
    names a value some config uses (so e.g. TNILab/*_proxydata, only for depthffm_fim_external, is skipped and said so);
  * each config model is fetched with the classes its task loads it with (utils/datasets_ext.task_kind; utils/model_ext
    and utils/model_utils: image -> image processor + AutoModelForImageClassification, text classification ->
    tokenizer + AutoModelForSequenceClassification, causal LM -> tokenizer + AutoModelForCausalLM).
Each call is fetched exactly as the code makes it (same path, config name, split, data_files); keep_in_memory is dropped
(it changes nothing in the cache). Dolly-15k is the authors' JSON files (data/dataset/dolly15k/, not on the HF hub):
fetched from GitHub at the pinned commit and checked by sha256 (scripts/data/prepare_stage_c.py). DomainNet-121
(TNILab/DomainNet_FL) is parquet with the images inside: no manual download step.

For each item: an offline load (a separate process with the three offline variables, as in the jobs, datasets through
the jobs' own loader utils.datasets_ext.cache_only_load) decides cached /
missing; the missing items' sizes (from the hub's file list; GitHub's Content-Length for Dolly) and their total are
printed BEFORE anything is downloaded; each missing item is then loaded online (which fills the cache), and every item
is loaded again offline: "PREFETCH PASS <item>" or "PREFETCH FAIL <item>: <error>". Exit 0 only if all pass.
"""
import argparse
import ast
import glob
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
CONFIG_TREES = ('config/experiments/stage_c', 'config/experiments/fedprism_cp10')
CODE = ('utils', 'algorithms', 'main.py', 'test.py')
OFFLINE = {'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
KIND_CLASSES = {'image': ['AutoImageProcessor', 'AutoModelForImageClassification'],
                'text_cls': ['AutoTokenizer', 'AutoModelForSequenceClassification'],
                'causal_lm': ['AutoTokenizer', 'AutoModelForCausalLM']}
DROP_KW = ('keep_in_memory',)


# ------------------------------------------------------------------ what the configs use
def config_values(trees=CONFIG_TREES):
    """{'datasets': {dataset: {models}}, 'model_heterogeneity': {...}, 'models': {...}, 'files': n}"""
    from mmengine.config import Config
    out = {'datasets': {}, 'model_heterogeneity': set(), 'models': set(), 'files': 0}
    for t in trees:
        for f in sorted(glob.glob(os.path.join(REPO, t, '**', '*.yaml'), recursive=True)):
            c = Config.fromfile(f)
            if not c.get('dataset'):
                continue
            out['files'] += 1
            out['datasets'].setdefault(c.dataset, set()).add(c.get('model'))
            out['models'].add(c.get('model'))
            if c.get('model_heterogeneity'):
                out['model_heterogeneity'].add(c.model_heterogeneity)
    return out


# ------------------------------------------------------------------ what the code loads
LOADERS = {'load_dataset': 'dataset', 'hub_load': 'dataset', 'from_pretrained': 'pretrained', 'load': 'metric'}


def _fname(call):
    f = call.func
    if isinstance(f, ast.Name):
        return f.id, None
    if isinstance(f, ast.Attribute):
        owner = f.value.id if isinstance(f.value, ast.Name) else None
        return f.attr, owner
    return None, None


def _eq_conds(conds):
    """[(lhs source, literal)] of the `x == 'lit'` / `x in ('a', 'b')` tests enclosing a call."""
    out = []
    for t in conds:
        for node in ast.walk(t):
            if isinstance(node, ast.Compare) and len(node.ops) == 1:
                lhs, rhs = ast.unparse(node.left), node.comparators[0]
                if isinstance(node.ops[0], ast.Eq) and isinstance(rhs, ast.Constant) and isinstance(rhs.value, str):
                    out.append((lhs, rhs.value))
                elif isinstance(node.ops[0], ast.In) and isinstance(rhs, (ast.Tuple, ast.List)):
                    vals = [e.value for e in rhs.elts if isinstance(e, ast.Constant)]
                    out.extend((lhs, v) for v in vals)
    return out


class _Unresolved(Exception):
    pass


def _value(node, ns, conds):
    if isinstance(node, ast.Constant):
        return node.value, None
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in ns:
        table = ns[node.value.id]
        key = node.slice.value if isinstance(node.slice, ast.Constant) else None
        if isinstance(node.slice, ast.Name):
            hits = [v for lhs, v in conds if lhs == node.slice.id and v in table]
            key = hits[0] if len(hits) == 1 else None
        if key is None or key not in table:
            raise _Unresolved(ast.unparse(node))
        return table[key], (key if node.value.id == 'HUB' else None)
    raise _Unresolved(ast.unparse(node))


def code_calls(paths=None, ns=None):
    """Every loader call with resolvable arguments: dicts with kind, func, owner, args, kwargs, dataset hints,
    conditions and source location. Calls whose arguments are not literal (the wrappers themselves) are left out."""
    if ns is None:
        import utils.datasets_ext as dx
        ns = {'HUB': dx.HUB, 'DOLLY_FILES': dx.DOLLY_FILES}
    if paths is None:
        paths = []
        for c in CODE:
            p = os.path.join(REPO, c)
            paths += sorted(glob.glob(os.path.join(p, '**', '*.py'), recursive=True)) if os.path.isdir(p) else [p]
    out = []

    def visit(node, conds, path):
        if isinstance(node, ast.If):
            for c in node.body:
                visit(c, conds + [node.test], path)
            for c in node.orelse:
                visit(c, conds, path)
            return
        if isinstance(node, ast.Call):
            name, owner = _fname(node)
            kind = LOADERS.get(name)
            if name == 'load' and owner != 'evaluate':
                kind = None
            if kind:
                eq = _eq_conds(conds)
                try:
                    vals = [_value(a, ns, eq) for a in node.args]
                    kws = {k.arg: _value(k.value, ns, eq) for k in node.keywords if k.arg and k.arg not in DROP_KW}
                    out.append(dict(kind=kind, func=name, owner=owner, args=[v for v, _ in vals],
                                    kwargs={k: v for k, (v, _) in kws.items()},
                                    hub_keys=[h for _, h in vals if h] + [h for _, h in kws.values() if h],
                                    conds=eq, where=f'{os.path.relpath(path, REPO)}:{node.lineno}'))
                except _Unresolved:
                    pass
        for c in ast.iter_child_nodes(node):
            visit(c, conds, path)

    for p in paths:
        visit(ast.parse(open(p).read(), p), [], p)
    return out


def _datasets_of(call, used):
    ds = set(call['hub_keys'])
    ds |= {v for lhs, v in call['conds'] if lhs in ('args.dataset', 'name')}
    if not ds:
        flat = json.dumps([call['args'], call['kwargs']])
        ds = {d for d in used if d in flat}
    return ds


def _blocked(call, cv):
    """The reason a call is never reached by any config, or None."""
    for lhs, v in call['conds']:
        if lhs == 'args.model_heterogeneity' and v not in cv['model_heterogeneity']:
            return f'only for model_heterogeneity={v}, which no Stage C / D config uses'
        if lhs == 'args.model' and v not in cv['models']:
            return f'only for model={v}, which no Stage C / D config uses'
    return None


def items(cv=None, calls=None):
    """(items to fetch, skipped calls with reasons). An item: {'id', 'type', 'spec', 'where'}."""
    from utils.datasets_ext import task_kind
    cv = cv or config_values()
    calls = calls if calls is not None else code_calls()
    used = set(cv['datasets'])
    out, skipped, seen = [], [], {}

    def add(it):
        if it['id'] in seen:
            seen[it['id']]['where'] = sorted(set(seen[it['id']]['where']) | set(it['where']))
        else:
            seen[it['id']] = it
            out.append(it)
    for c in calls:
        if c['kind'] == 'pretrained':
            continue
        why = _blocked(c, cv)
        ds = _datasets_of(c, used) if c['kind'] == 'dataset' else used
        if why is None and c['kind'] == 'dataset' and not (ds & used):
            why = f'dataset {sorted(ds) or "?"} is not used by any Stage C / D config'
        if why:
            skipped.append((c, why))
            continue
        if c['kind'] == 'metric':
            add(dict(id=f"metric {c['args'][0]}", type='metric', spec={'name': c['args'][0]}, where=[c['where']]))
            continue
        args, kw = c['args'], c['kwargs']
        if args and args[0] == 'json':
            files = kw.get('data_files')
            add(dict(id=f"file {files}", type='json', spec={'args': args, 'kwargs': kw, 'dataset': sorted(ds)[0]},
                     where=[c['where']]))
            continue
        label = ' '.join(str(a) for a in args) + ''.join(f' {k}={v}' for k, v in sorted(kw.items()))
        add(dict(id=f'dataset {label}', type='dataset', spec={'args': args, 'kwargs': kw, 'datasets': sorted(ds)},
                 where=[c['where']]))
    # models: each config model with the classes of its task; literal from_pretrained calls of the code add theirs
    classes = {}
    for ds, models in cv['datasets'].items():
        kind = task_kind(argparse.Namespace(dataset=ds))
        for m in models:
            classes.setdefault(m, set()).update(KIND_CLASSES[kind])
    wheres = {}
    for c in calls:
        if c['kind'] != 'pretrained' or not c['args'] or not isinstance(c['args'][0], str):
            continue
        why = _blocked(c, cv)
        if why or c['args'][0] not in classes:
            skipped.append((c, why or f"{c['args'][0]} is not a model of any Stage C / D config"))
            continue
        if c['owner'] and c['owner'].startswith('Auto'):
            classes[c['args'][0]].add(c['owner'])
        wheres.setdefault(c['args'][0], []).append(c['where'])
    for m in sorted(classes):
        add(dict(id=f'model {m}', type='model', spec={'name': m, 'classes': sorted(classes[m])},
                 where=wheres.get(m, ['configs'])))
    return out, skipped


# ------------------------------------------------------------------ sizes (before downloading)
def size_of(it):
    """Bytes the item downloads, from the hub's file list (or GitHub's Content-Length); None if unknown."""
    try:
        if it['type'] == 'json':
            import urllib.request
            sys.path.insert(0, os.path.join(REPO, 'scripts', 'data'))
            import prepare_stage_c as ps
            tot = 0
            for name in [os.path.basename(str(it['spec']['kwargs'].get('data_files')))]:
                req = urllib.request.Request(f'{ps.FEDFM}/Fed-pilot/data/dataset/dolly15k/{name}', method='HEAD')
                tot += int(urllib.request.urlopen(req, timeout=30).headers['Content-Length'])
            return tot
        from huggingface_hub import HfApi
        api = HfApi()
        if it['type'] == 'metric':
            info = api.space_info(f"evaluate-metric/{it['spec']['name']}", files_metadata=True)
            return sum(s.size or 0 for s in info.siblings if s.rfilename.endswith('.py'))
        if it['type'] == 'model':
            info = api.model_info(it['spec']['name'], files_metadata=True)
            files = {s.rfilename: s.size or 0 for s in info.siblings}
            st = [f for f in files if f.endswith('.safetensors')]
            weights = st or [f for f in files if f.startswith('pytorch_model') and f.endswith('.bin')]
            small = [f for f in files if f.endswith(('.json', '.txt', '.model')) and '/' not in f]
            return sum(files[f] for f in weights + small)
        repo = it['spec']['args'][0]
        info = api.dataset_info(repo, files_metadata=True)
        files = {s.rfilename: s.size or 0 for s in info.siblings}
        if any(f.endswith('.py') for f in files) and not any(f.endswith('.parquet') for f in files):
            return None                       # a loading script: its data come from elsewhere
        cfg = it['spec']['args'][1] if len(it['spec']['args']) > 1 else None
        data = [f for f in files if f.endswith(('.parquet', '.arrow', '.json', '.jsonl', '.csv', '.zip', '.gz'))
                and not f.startswith('.')]
        if cfg:
            data = [f for f in data if cfg in f.split('/')[:-1]]
        return sum(files[f] for f in data) or None
    except Exception:    # noqa: BLE001 - a size we cannot read is printed as unknown, never guessed
        return None


def human(b):
    return 'unknown' if b is None else f'{b / 2**30:.2f} GiB' if b >= 2**30 else f'{b / 2**20:.1f} MiB'


def du(path):
    tot = 0
    for d, _, fs in os.walk(path):
        for f in fs:
            try:
                tot += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return tot


# ------------------------------------------------------------------ loading one item (in a separate process)
def load_item(it):
    """Load the item exactly as the code does; returns a one-line description."""
    t = it['type']
    if t == 'metric':
        import evaluate
        evaluate.load(it['spec']['name'])
        return 'metric loaded'
    if t == 'json':
        sys.path.insert(0, os.path.join(REPO, 'scripts', 'data'))
        import prepare_stage_c as ps
        if not os.environ.get('HF_HUB_OFFLINE'):
            ps.dolly(check=False)                # GitHub download at the pinned commit, sha256 checked
        ps.dolly(check=True)
        from datasets import load_dataset
        d = load_dataset(*it['spec']['args'], **it['spec']['kwargs'])
        return f'{len(d)} rows'
    if t == 'dataset':
        if os.environ.get('HF_DATASETS_OFFLINE'):     # the verify: the jobs' own cache-only loader
            from utils.datasets_ext import cache_only_load as load_dataset
        else:
            from datasets import load_dataset
        d = load_dataset(*it['spec']['args'], **it['spec']['kwargs'])
        return ', '.join(f'{k} {len(v)}' for k, v in d.items()) if hasattr(d, 'items') else f'{len(d)} rows'
    import torch
    import transformers
    name, done = it['spec']['name'], []
    for cls in it['spec']['classes']:
        C = getattr(transformers, cls)
        kw = {'torch_dtype': torch.float16, 'low_cpu_mem_usage': True} if cls == 'AutoModelForCausalLM' else {}
        obj = C.from_pretrained(name, **kw)
        done.append(cls)
        del obj
    return 'loaded with ' + ', '.join(done)


def run_item(it, offline):
    env = dict(os.environ, PYTHONNOUSERSITE='1')
    for k in OFFLINE:
        env.pop(k, None)
    if offline:
        env.update(OFFLINE)
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.abspath(__file__), '--worker', json.dumps(it)], cwd=REPO, env=env,
                       capture_output=True, text=True)
    msg = (p.stdout.strip().splitlines() or [''])[-1]
    if p.returncode != 0:
        err = [x for x in p.stderr.strip().splitlines() if x.strip()]
        msg = err[-1] if err else f'exit {p.returncode}'
    return p.returncode == 0, msg, time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true', help='check and size only; download nothing')
    ap.add_argument('--list', action='store_true', help='only print the items read from the code and the configs')
    ap.add_argument('--offline-check-only', action='store_true',
                    help='only the offline check: exit 0 if every item is cached, else 3 (submit_smoke_half.sh)')
    ap.add_argument('--worker', help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.worker:
        print(load_item(json.loads(a.worker)))
        return 0
    cv = config_values()
    todo, skipped = items(cv)
    print(f'== {cv["files"]} Stage C / D configs: datasets {sorted(cv["datasets"])}; models {sorted(cv["models"])}')
    for it in todo:
        print(f"   item  {it['id']}   ({', '.join(it['where'][:3])})")
    for c, why in skipped:
        print(f"   skip  {c['func']}({', '.join(map(repr, c['args']))}) at {c['where']}: {why}")
    if a.list:
        return 0
    if not os.environ.get('HF_HOME'):
        print('!! set HF_HOME to the cache the jobs use (export HF_HOME=/projects/sciences/computing/afzya097/hf_cache)')
        return 2
    print(f"== HF_HOME {os.environ['HF_HOME']}; checking the cache offline (as the jobs load it)")
    state = {}
    for it in todo:
        ok, msg, _ = run_item(it, offline=True)
        state[it['id']] = ok
        print(f"   {'cached ' if ok else 'MISSING'}  {it['id']}" + ('' if ok else f'   [{msg[:160]}]'))
    missing = [it for it in todo if not state[it['id']]]
    if a.offline_check_only:
        print(f'== {len(todo) - len(missing)} of {len(todo)} items cached')
        return 0 if not missing else 3
    sizes = {it['id']: size_of(it) for it in missing}
    print('== to download:' if missing else '== nothing to download')
    for it in missing:
        print(f"   {human(sizes[it['id']]):>12s}  {it['id']}")
    known = [s for s in sizes.values() if s is not None]
    if missing:
        unk = len(sizes) - len(known)
        print(f'   {human(sum(known)):>12s}  TOTAL' + (f' (+ {unk} item(s) of unknown size)' if unk else ''))
    if a.dry_run:
        print('== dry run: nothing downloaded')
        return 0
    before = du(os.environ['HF_HOME'])
    for it in missing:
        ok, msg, s = run_item(it, offline=False)
        print(f"   {'fetched' if ok else 'FETCH FAILED'}  {it['id']} ({s:.0f} s): {msg[:200]}")
    if missing:
        print(f"== HF_HOME grew by {human(du(os.environ['HF_HOME']) - before)}")
    print('== verifying every item offline (HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1)')
    bad = 0
    for it in todo:
        ok, msg, _ = run_item(it, offline=True)
        bad += not ok
        print(f"PREFETCH {'PASS' if ok else 'FAIL'} {it['id']}" + (f': {msg[:200]}' if not ok else f'  ({msg[:120]})'))
    print(f'== PREFETCH {"PASS" if not bad else f"FAIL ({bad} of {len(todo)} items)"}')
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
