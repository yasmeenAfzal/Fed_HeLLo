"""CP-10d 0038: prefetch's item extraction (from the real code and configs, and on a small source file), the cache-only
hub_load, and the smoke resubmission / merge on smoke job folders in the format stage_c_smoke.sbatch writes. No mocks:
the extraction reads the repository's own files; hub_load runs the real datasets 2.18 against an empty cache."""
import json
import os
import subprocess
import sys
import textwrap

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_c'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_d'))
import prefetch as PF  # noqa: E402
import smoke as SM  # noqa: E402

PY = sys.executable


@pytest.fixture(scope='module')
def extracted():
    return PF.items()


def test_items_from_the_real_code_and_configs(extracted):
    todo, skipped = extracted
    ids = {it['id'] for it in todo}
    assert ids == {
        'dataset cifar100', 'dataset lex_glue ledgar split=train', 'dataset lex_glue ledgar split=test',
        'dataset TNILab/DomainNet_FL', 'dataset TNILab/Natural_Instruction_FL',
        'file data/dataset/dolly15k/train_data.json', 'file data/dataset/dolly15k/test_data.json',
        'metric accuracy', 'model bert-base-uncased', 'model datajuicer/LLaMA-1B-dj-refine-150B',
        'model facebook/opt-1.3b', 'model google/vit-base-patch16-224-in21k'}
    by = {it['id']: it for it in todo}
    assert by['dataset lex_glue ledgar split=train']['spec'] == {'args': ['lex_glue', 'ledgar'],
                                                               'kwargs': {'split': 'train'}, 'datasets': ['ledgar']}
    assert by['dataset TNILab/DomainNet_FL']['spec']['kwargs'] == {}          # keep_in_memory dropped
    assert by['dataset TNILab/Natural_Instruction_FL']['spec']['datasets'] == ['natural_instruction']
    assert by['file data/dataset/dolly15k/test_data.json']['spec']['kwargs'] == {
        'data_files': 'data/dataset/dolly15k/test_data.json', 'split': 'train'}
    assert by['model google/vit-base-patch16-224-in21k']['spec']['classes'] == [
        'AutoImageProcessor', 'AutoModelForImageClassification']
    assert by['model bert-base-uncased']['spec']['classes'] == ['AutoModelForSequenceClassification', 'AutoTokenizer']
    for m in ('datajuicer/LLaMA-1B-dj-refine-150B', 'facebook/opt-1.3b'):
        assert by[f'model {m}']['spec']['classes'] == ['AutoModelForCausalLM', 'AutoTokenizer']
    sk = {c['args'][0]: why for c, why in skipped if c['kind'] == 'dataset'}
    for p in ('TNILab/cifar100_proxydata', 'TNILab/ledgar_proxydata'):
        assert 'depthffm_fim_external' in sk[p]
    # the configs say which models go with which dataset
    cv = PF.config_values()
    assert cv['datasets']['natural_instruction'] == {'datajuicer/LLaMA-1B-dj-refine-150B'}
    assert cv['datasets']['dolly15k'] == {'facebook/opt-1.3b'}


def test_extraction_rules_on_a_source_file(tmp_path):
    src = tmp_path / 'loader.py'
    src.write_text(textwrap.dedent('''
        def load(args, name):
            if args.dataset == 'a':
                x = load_dataset('hub/a', 'cfg', split='train', keep_in_memory=True)
                if args.model_heterogeneity == 'never':
                    y = load_dataset('hub/a_proxy')
            elif args.dataset == 'z':
                load_dataset('hub/z')
            if name == 'b':
                hub_load(HUB[name])
            hub_load(HUB['c'])
            datasets.load_dataset(name, *a)            # a wrapper: not literal, left out
            m = evaluate.load('accuracy')
            other.load('x')                            # not evaluate.load
            AutoTokenizer.from_pretrained('tok/b')
            AutoModel.from_pretrained(args.model)
    '''))
    calls = PF.code_calls([str(src)], ns={'HUB': {'b': 'hub/b', 'c': 'hub/c'}})
    got = [(c['func'], c['args'], c['kwargs']) for c in calls]
    assert got == [('load_dataset', ['hub/a', 'cfg'], {'split': 'train'}), ('load_dataset', ['hub/a_proxy'], {}),
                   ('load_dataset', ['hub/z'], {}), ('hub_load', ['hub/b'], {}), ('hub_load', ['hub/c'], {}),
                   ('load', ['accuracy'], {}), ('from_pretrained', ['tok/b'], {})]
    cv = {'datasets': {'a': {'tok/b'}, 'b': {'tok/b'}, 'c': {'tok/b'}}, 'model_heterogeneity': {'depthffm_fim'},
          'models': {'tok/b'}, 'files': 3}
    todo, skipped = PF.items(cv=cv, calls=calls)
    assert [it['id'] for it in todo] == ['dataset hub/a cfg split=train', 'dataset hub/b', 'dataset hub/c',
                                         'metric accuracy', 'model tok/b']
    reasons = {c['args'][0]: why for c, why in skipped}
    assert 'model_heterogeneity=never' in reasons['hub/a_proxy'] and 'not used' in reasons['hub/z']


def test_hub_load_reads_the_cache_only(tmp_path):
    """An empty cache, no offline variables set: hub_load still does not try the network and names prefetch.py."""
    code = textwrap.dedent(f'''
        import json, sys, time
        sys.path.insert(0, {REPO!r})
        from utils.datasets_ext import hub_load, NotInCache
        t = time.time()
        try:
            hub_load('TNILab/DomainNet_FL', keep_in_memory=True)
            print('LOADED')
        except NotInCache as e:
            print('MISSING', round(time.time() - t, 1), e)
        open({str(tmp_path / 'x.json')!r}, 'w').write(json.dumps({{'category': 'c', 'instruction': 'i'}}) + '\\n')
        d = hub_load('json', data_files={str(tmp_path / 'x.json')!r}, split='train')
        print('JSON', len(d))
        import datasets.config as c
        print('OFFLINE_AFTER', c.HF_DATASETS_OFFLINE)
    ''')
    env = {k: v for k, v in os.environ.items() if k not in PF.OFFLINE}
    env.update(HF_HOME=str(tmp_path / 'hf'), PYTHONPATH=REPO)
    env.pop('STAGE_C_LOCAL', None)
    p = subprocess.run([PY, '-c', code], env=env, capture_output=True, text=True, timeout=300)
    out = p.stdout
    assert p.returncode == 0, p.stderr[-2000:]
    assert 'MISSING' in out and 'scripts/stage_c/prefetch.py' in out and 'Offline mode is enabled' in out
    assert 'JSON 1' in out and 'OFFLINE_AFTER False' in out       # the switch is restored after the call


def test_offline_check_refuses_an_empty_cache(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in PF.OFFLINE}
    env.update(HF_HOME=str(tmp_path / 'hf'))
    p = subprocess.run([PY, os.path.join(REPO, 'scripts/stage_c/prefetch.py'), '--offline-check-only'], env=env,
                       capture_output=True, text=True, cwd=REPO, timeout=900)
    assert p.returncode == 3 and '== 0 of 12 items cached' in p.stdout, p.stdout[-2000:]
    assert 'MISSING  dataset TNILab/Natural_Instruction_FL' in p.stdout


# ------------------------------------------------------------------ smoke: failed runs, resubmission, merge
def _job(log, job, rows, exits):
    d = log / f'stage_c_smoke_{job}'
    d.mkdir(parents=True)
    (d / 'smoke.json').write_text(json.dumps(rows))
    (d / 'exit.tsv').write_text(''.join(f'{ds}\t{arm}\t{c}\t{s}\n' for ds, arm, c, s in exits))
    return d


def _row(ds, setting, arm, half, ok, s=10.0):
    g = {'A': 'NVIDIA L40S', 'B': 'NVIDIA RTX PRO 6000 Blackwell Server Edition'}[half]
    r = dict(dataset=ds, setting=setting, arm=arm, ok=ok, gpu=g)
    if ok:
        r.update(s_round_full=s, s_round_source='median of rounds')
    else:
        r['error'] = 'no run directory'
    return r


def test_failed_resubmit_and_merge(tmp_path):
    log = tmp_path / 'log'
    runs = SM.plan()
    assert len(runs) == 94
    llm = [(ds, s, a, h) for ds, s, a, h in runs if ds in ('natural_instruction', 'dolly15k')]
    fail_exit = {(ds, a) for ds, _, a, _ in llm}                       # the LLMs: no data in the cache
    fail_check = {(runs[0][0], runs[0][2])}                            # exit 0, but the check failed
    never = {(runs[1][0], runs[1][2])}                                 # not in this job at all
    rows, exits = [], []
    for ds, s, a, h in runs:
        if (ds, a) in never:
            continue
        ok = (ds, a) not in fail_exit | fail_check
        rows.append(_row(ds, s, a, h, ok, s=10.0))
        exits.append((ds, a, 1 if (ds, a) in fail_exit else 0, 30))
    _job(log, 6872374, rows, exits)
    st = SM.status(str(log))
    bad = {k for k, v in st.items() if not v[0]}
    assert bad == fail_exit | fail_check | never
    assert all('exit code 1' in st[k][1] for k in fail_exit)
    assert 'check failed' in st[next(iter(fail_check))][1] and st[next(iter(never))][1] == 'never run'
    lines = SM.resubmit_lines(st)
    half = {(ds, a): h for ds, _, a, h in runs}
    # CP-10d 0040: non-LLM runs one line per half (16 h); each LLM dataset its own line per half (24 h); 1 per GPU
    assert 1 <= len(lines) <= 6 and all(x.startswith('bash scripts/stage_c/submit_smoke_half.sh ') for x in lines)
    listed = set()
    for x in lines:
        f = x.split()
        h, gpu, t, only, pack = f[2], f[3], f[4], f[5], f[6]
        dss = {q.split(':')[0] for q in only.split(',')}
        llm = dss & {'natural_instruction', 'dolly15k'}
        assert (len(dss) == 1 and t == '24:00:00') if llm else t == '16:00:00'
        assert gpu == {'A': 'L40S', 'B': 'RTX6000'}[h] and pack == '1'
        pairs = {tuple(p.split(':')) for p in only.split(',')}
        assert all(half[p] == h for p in pairs)                        # each run keeps its half, so its GPU model
        assert SM.parse_only(only) == pairs
        listed |= pairs
    assert listed == bad
    # the CLI writes the same lines; the job plan honours --only
    out = tmp_path / 'resubmit_failed_smoke.sh'
    p = subprocess.run([PY, os.path.join(REPO, 'scripts/stage_c/smoke.py'), 'failed', '--log-root', str(log),
                        '--write', str(out)], capture_output=True, text=True)
    assert p.returncode == 0 and out.read_text().splitlines() == lines
    assert subprocess.run(['bash', '-n', str(out)]).returncode == 0
    h0, only0 = lines[0].split()[2], lines[0].split()[5]
    p = subprocess.run([PY, os.path.join(REPO, 'scripts/stage_c/smoke.py'), 'plan', '--half', h0, '--only', only0],
                       capture_output=True, text=True)
    assert p.returncode == 0 and {tuple(x.split()[0:3:2]) for x in p.stdout.splitlines()} == \
        {tuple(q.split(':')) for q in only0.split(',')}
    with pytest.raises(SystemExit):
        SM.parse_only('cifar100:not_an_arm')
    # merge before the resubmission: 94 rows, the failed ones not ok
    m = SM.merge(str(log))
    assert len(m) == 94 and sum(r['ok'] for r in m) == 94 - len(bad)
    # the resubmitted job measures the failed runs
    rows2 = [_row(ds, s, a, h, True, s=20.0) for ds, s, a, h in runs if (ds, a) in bad]
    _job(log, 6880001, rows2, [(r['dataset'], r['arm'], 0, 50) for r in rows2])
    assert not [k for k, v in SM.status(str(log)).items() if not v[0]] and SM.resubmit_lines(SM.status(str(log))) == []
    p = subprocess.run([PY, os.path.join(REPO, 'scripts/stage_c/smoke.py'), 'merge', '--log-root', str(log)],
                       capture_output=True, text=True)
    assert p.returncode == 0 and '94 of 94 smoke runs measured' in p.stdout
    m = json.load(open(log / 'stage_c_smoke_merged.json'))
    assert len(m) == 94 and all(r['ok'] for r in m)
    jobs = {(r['dataset'], r['arm']): (r['smoke_job'], r['s_round_full']) for r in m}
    assert all(jobs[k] == (6880001, 20.0) for k in bad)
    assert all(v == (6872374, 10.0) for k, v in jobs.items() if k not in bad)
    # the planner sees every (dataset, setting, arm) of the smoke, old and new measurements alike
    import plan as P
    meas = P.measurements([str(log / 'stage_c_smoke_merged.json')])
    assert {(k[0], k[1]) for k in meas} == {(f'{ds}/{s}', a) for ds, s, a, _ in runs}
    assert P.measurements([str(log / 'stage_c_smoke_*' / 'smoke.json')]).keys() == meas.keys()


def test_smoke_submit_scripts():
    for f in ('scripts/stage_c/submit_smoke_half.sh', 'scripts/sbatch/stage_c_smoke.sbatch'):
        assert subprocess.run(['bash', '-n', os.path.join(REPO, f)]).returncode == 0
    sb = open(os.path.join(REPO, 'scripts/sbatch/stage_c_smoke.sbatch')).read()
    assert 'DS_ARG+=(--only "$SMOKE_ONLY")' in sb and 'HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1' in sb
    p = subprocess.run(['bash', os.path.join(REPO, 'scripts/stage_c/submit_smoke_half.sh'), 'A', 'L40S'],
                       capture_output=True, text=True)
    assert p.returncode == 2 and 'usage' in p.stdout
    sh = open(os.path.join(REPO, 'scripts/stage_c/submit_smoke_half.sh')).read()
    assert sh.index('prefetch.py') < sh.index('submit_gpu.sh')         # refuses before anything is submitted


# ------------------------------------------------------------------ datasets 2.18 offline-lookup bugs (CP-10d 0038b)
HUB_CODE = textwrap.dedent('''
    import json, sys
    sys.path.insert(0, REPO)
    import datasets
    from datasets import ClassLabel, Dataset, Features, Image, Value
    from datasets.data_files import DataFilesDict
    from datasets.load import configure_builder_class
    from datasets.packaged_modules.parquet.parquet import Parquet, ParquetConfig
    cache = sys.argv[1]
    feat = Features({'image': Image(), 'label': ClassLabel(names=['barn', 'zigzag', 'cat']), 'domain': Value('string')})
    from PIL import Image as PI
    import numpy as np
    files = {}
    for sp, n in (('train', 12), ('test', 4)):
        ims = [PI.fromarray((np.ones((4, 4, 3)) * i).astype('uint8')) for i in range(n)]
        p = f'{cache}/../src_{sp}.parquet'
        Dataset.from_dict({'image': ims, 'label': [i % 3 for i in range(n)], 'domain': [f'd{i % 2}' for i in range(n)]},
                          features=feat).to_parquet(p)
        files[sp] = p
    out = {}
    # what load_dataset(<hub repo>) builds online: a Parquet builder with the README's config, the repo id, the
    # repo name as dataset name and the commit as hash (datasets.load.HubDatasetModuleFactoryWithoutScript)
    for repo, cfg in (('TNILab/DomainNet_FL', 'default'), ('cifar100', 'cifar100')):
        conf = ParquetConfig(name=cfg, data_files=DataFilesDict.from_patterns({k: [v] for k, v in files.items()}))
        cls = configure_builder_class(Parquet, builder_configs=[conf], default_config_name=cfg,
                                      dataset_name=repo.split('/')[-1])
        b = cls(cache_dir=cache, dataset_name=repo.split('/')[-1], repo_id=repo, hash='5e1f0c2a')
        b.download_and_prepare()
        d = b.as_dataset()
        out[repo] = {'dir': b.cache_dir, 'splits': {k: [len(v), v._fingerprint, v[0]['label'], v[-1]['domain']]
                                                    for k, v in d.items()}}
    print(json.dumps(out))
''')

LOAD_CODE = textwrap.dedent('''
    import json, sys
    sys.path.insert(0, REPO)
    import datasets
    from utils.datasets_ext import cache_only_load, NotInCache
    res = {}
    for repo in ('TNILab/DomainNet_FL', 'cifar100'):
        try:
            datasets.load_dataset(repo)
            res[repo + ' datasets'] = 'loaded'
        except Exception as e:
            res[repo + ' datasets'] = type(e).__name__ + ': ' + str(e)
        d = cache_only_load(repo, keep_in_memory=True)
        res[repo] = {k: [len(v), v._fingerprint, v[0]['label'], v[-1]['domain']] for k, v in d.items()}
        t = cache_only_load(repo, split='test')
        res[repo + ' test'] = [len(t), t._fingerprint, t.features['label'].names, t[0]['image'].size]
    try:
        cache_only_load('TNILab/Natural_Instruction_FL')
    except NotInCache as e:
        res['missing'] = str(e)
    print(json.dumps(res))
''')


def test_cache_only_load_finds_what_datasets_offline_misses(tmp_path):
    """Both failures of the prefetch verify, reproduced with datasets 2.18's own builders, and the copies loaded
    with the same rows, features and fingerprints as the online load."""
    cache = tmp_path / 'hf' / 'datasets'
    cache.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k not in PF.OFFLINE}
    env.pop('STAGE_C_LOCAL', None)
    env['HF_HOME'] = str(tmp_path / 'hf')
    p = subprocess.run([PY, '-c', f'REPO = {REPO!r}\n' + HUB_CODE, str(cache)], env=env, capture_output=True,
                       text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    built = json.loads(p.stdout.strip().splitlines()[-1])
    assert built['TNILab/DomainNet_FL']['dir'].endswith('TNILab___domain_net_fl/default/0.0.0/5e1f0c2a')
    assert built['cifar100']['dir'].endswith('cifar100/cifar100/0.0.0/5e1f0c2a')
    env.update(PF.OFFLINE)
    p = subprocess.run([PY, '-c', f'REPO = {REPO!r}\n' + LOAD_CODE], env=env, capture_output=True, text=True,
                       timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    # the two errors of the prefetch verify on Aoraki
    assert "Couldn't reach the Hugging Face Hub for dataset 'TNILab/DomainNet_FL'" in r['TNILab/DomainNet_FL datasets']
    assert "Available configs in the cache: ['cifar100']" in r['cifar100 datasets']
    for repo in ('TNILab/DomainNet_FL', 'cifar100'):
        assert r[repo] == built[repo]['splits']                        # rows, labels and fingerprints as online
        n, fp, names, size = r[repo + ' test']
        assert [n, fp] == built[repo]['splits']['test'][:2] and names == ['barn', 'zigzag', 'cat'] and size == [4, 4]
    assert 'scripts/stage_c/prefetch.py' in r['missing']


def test_main_routes_the_original_loader_through_the_cache_only_offline():
    src = open(os.path.join(REPO, 'main.py')).read()
    i = src.index("if os.environ.get('HF_DATASETS_OFFLINE'")
    assert '_dpp.load_dataset = _cache_only_load' in src[i:i + 900] and "STAGE_C_LOCAL" in src[i:i + 200]
