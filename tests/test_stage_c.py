"""Stage C (CP-10d 0030): datasets, models, FIM, metrics and configs for LEDGAR, DomainNet-121, Natural Instructions
and Dolly-15k. No mocks: tiny real models / tokenizers under the real hub ids in a private offline HF_HOME and real
datasets on disk (tests/stage_c_fixtures.py); every engine run goes through main.py in a subprocess."""
import json
import os
import re
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
import stage_c_fixtures as fx  # noqa: E402

SC = os.path.join(REPO, 'config', 'experiments', 'stage_c')
KIND = {'ledgar': 'text_cls', 'domainnet121': 'image', 'natural_instruction': 'causal_lm', 'dolly15k': 'causal_lm',
        'cifar100': 'image'}
MAIN = {'ledgar': 'pat10_roc631', 'domainnet121': 'pat15d1_roc631', 'natural_instruction': 'pat15_roc631',
        'dolly15k': 'pat1_roc631'}


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    return fx.build(tmp_path_factory.mktemp('stage_c_fx'))


def run_main(tmp, env, ds, arm, extra='', setting=None, hashseed=None, seed=0):
    setting = setting or MAIN[ds]
    fx.install_accuracy(tmp)
    # the config copy sits at .../experiments/stage_c/<dataset>/<setting>/sc_<arm>.py, as the real one, so the run
    # directory has the name the analysis expects
    conf = os.path.join(str(tmp), 'experiments', 'stage_c', ds, setting, f'sc_{arm}.py')
    os.makedirs(os.path.dirname(conf), exist_ok=True)
    with open(conf, 'w') as f:
        f.write(f"_base_ = ['{SC}/{ds}/{setting}/sc_{arm}.yaml']\n" + fx.TINY[KIND[ds]] + extra)
    e = dict(os.environ, **env, PYTHONPATH=REPO + os.pathsep + os.environ.get('PYTHONPATH', ''),
             FEDPRISM_RUN_TAG=f'test_{arm}_{seed}')
    if hashseed is not None:
        e['PYTHONHASHSEED'] = str(hashseed)
    p = subprocess.run([sys.executable, os.path.join(REPO, 'main.py'), '--config_name', conf, '--seed', str(seed)],
                       cwd=str(tmp), env=e, capture_output=True, text=True)
    m = re.findall(r'\[PRISM\] run_dir (\S+)', p.stdout)
    return p, (m[-1] if m else None)


def jl(d, name):
    with open(os.path.join(d, name)) as f:
        return [json.loads(x) for x in f if x.strip()]


# ------------------------------------------------------------------ configs
def test_config_tree_is_generated():
    p = subprocess.run([sys.executable, os.path.join(REPO, 'scripts/stage_c/make_configs.py'), '--check'],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr


def test_config_values_from_the_paper():
    from mmengine.config import Config
    c = Config.fromfile(f'{SC}/dolly15k/pat1_roc631/sc_fedprism.yaml')
    assert (c.num_users, c.num_selected_users, c.round, c.batch_size, c.lora_layer) == (50, 10, 25, 1, 24)
    assert (c.fim_prior_epoch, c.fim_every_iter, c.pat_num_cls, c.iid) == (1, 2, 1, 0)
    assert [c[f'heterogeneous_group{g}_lora'] for g in range(3)] == [12, 18, 24]
    from fractions import Fraction
    assert sum(Fraction(x) for x in c.layer_prob) == 1 and len(c.layer_prob) == 24
    c = Config.fromfile(f'{SC}/domainnet121/pat25d1_roc111/sc_fedhello_original.yaml')
    assert (c.method, c.batch_size, c.round, c.pat_num_cls, c.num_domain_per_client) == ('ffm_fedavg', 32, 500, 25, 1)
    assert [float(Fraction(x)) for x in c.heterogeneous_group] == [1 / 3] * 3
    c = Config.fromfile(f'{SC}/ledgar/iid_roc631/sc_fedhera_m2.yaml')
    assert (c.method, c.iid, c.batch_size, c.round, c.model) == ('fedhera', 1, 128, 500, 'bert-base-uncased')
    c = Config.fromfile(f'{SC}/cifar100/pat20_roc631/sc_fedprism.yaml')
    assert (c.round, c.batch_size, c.local_lr, c.pat_num_cls, c.fim_prior_epoch) == (500, 128, 0.01, 20, 50)
    for ds in ('natural_instruction', 'dolly15k'):
        assert not os.path.exists(f'{SC}/{ds}/{MAIN[ds]}/sc_fedhello_original.yaml')
    c = Config.fromfile(f'{SC}/natural_instruction/iid_roc631/sc_fedprism_r64.yaml')
    assert (c.prism_lora_r, c.prism_lora_alpha) == (64, 128)


# ------------------------------------------------------------------ ROUGE-L
def test_rouge_l_hand_values():
    from utils.eval_ext import rouge_l, rouge_l_mean
    assert rouge_l('the cat sat', 'the cat sat') == 1.0
    # LCS('police killed the gunman', 'the gunman police killed') = 2 ('police killed' or 'the gunman'): P = R = 2/4
    assert abs(rouge_l('police killed the gunman', 'the gunman police killed') - 0.5) < 1e-12
    # P = 2/3, R = 2/5 -> F = 2PR/(P+R) = 0.5
    assert abs(rouge_l('A cat, sat!', 'the cat was not sat') - 0.5) < 1e-12
    assert rouge_l('', 'x') == 0.0 and rouge_l('Hello-World', 'hello world') == 1.0
    assert abs(rouge_l_mean(['a b', 'c'], ['a b', 'd']) - 0.5) < 1e-12
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return
    sc = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
    for p, r in [('the quick brown fox', 'a quick fox jumped'), ('New York: US, Bath: England', 'Bath, England')]:
        assert abs(sc.score(r, p)['rougeL'].fmeasure - rouge_l(p, r)) < 1e-12


# ------------------------------------------------------------------ model setup and FIM (real peft)
_MODEL_SCRIPT = r'''
import sys, torch, types
sys.path.insert(0, {repo!r})
from utils.model_ext import model_setup_ext
for model in ('datajuicer/LLaMA-1B-dj-refine-150B', 'facebook/opt-1.3b'):
    a = types.SimpleNamespace(model=model, device='cpu', lora_layer=4)
    torch.manual_seed(3)
    _, net, g, _ = model_setup_ext(a)
    s8 = torch.get_rng_state()
    pc = net.peft_config['default']
    assert (pc.r, pc.lora_alpha, pc.lora_dropout, sorted(pc.target_modules), str(pc.task_type)) == \
        (8, 16, 0.1, ['q_proj', 'v_proj'], 'CAUSAL_LM'), pc
    keys = [k for k in g if 'lora_A' in k]
    assert len(keys) == 8, keys
    torch.manual_seed(3)
    _, net32, g32, _ = model_setup_ext(a, 32, None)
    assert torch.equal(torch.get_rng_state(), s8)            # paired with the r 8 run
    pc = net32.peft_config['default']
    assert (pc.r, pc.lora_alpha) == (32, 64)
    assert all(g32[k].shape[0] == 32 for k in g32 if 'lora_A' in k)
    a.lora_layer = 24
    try:
        model_setup_ext(a)
        raise SystemExit('layer check missing')
    except ValueError as e:
        assert 'transformer layers' in str(e)
import peft
print('OK', peft.__version__)
'''


def test_llm_model_setup_real_peft(env, tmp_path):
    s = tmp_path / 'm.py'
    s.write_text(_MODEL_SCRIPT.format(repo=REPO))
    p = subprocess.run([sys.executable, str(s)], env=dict(os.environ, **env), capture_output=True, text=True)
    assert p.returncode == 0 and 'OK' in p.stdout, p.stderr[-3000:]


_FIM_SCRIPT = r'''
import sys, types, torch
sys.path.insert(0, {repo!r})
from torch.utils.data import DataLoader
from accelerate import Accelerator
from utils.model_ext import model_setup_ext
from utils.fim_ext import fim_calculator, FIMCalculatorExt
from utils.datasets_ext import collate_for
from transformers import AutoTokenizer
a = types.SimpleNamespace(model='facebook/opt-1.3b', device='cpu', lora_layer=4, dataset='dolly15k',
                          accelerator=Accelerator())
_, net, g, _ = model_setup_ext(a)
tok = AutoTokenizer.from_pretrained(a.model); tok.pad_token_id = 0; tok.padding_side = 'left'; a.tokenizer = tok
rows = [dict(input_ids=tok('the city of music')['input_ids'], attention_mask=[1] * 4) for _ in range(3)]
for r in rows:
    r['labels'] = list(r['input_ids'])
calc = fim_calculator(a, net, DataLoader(rows, collate_fn=collate_for(a, False), batch_size=1))
assert isinstance(calc, FIMCalculatorExt)
fim = calc.compute_fim(empirical=True, verbose=False)
assert len(fim) == 4 and all(v > 0 for v in fim.values()), fim
keys, labels = calc.bottom_k_layers(fim, k=4)
assert sorted(keys) == [0, 1, 2, 3] and len(labels) == 4
print('OK')
'''


def test_causal_fim_real(env, tmp_path):
    s = tmp_path / 'f.py'
    s.write_text(_FIM_SCRIPT.format(repo=REPO))
    p = subprocess.run([sys.executable, str(s)], env=dict(os.environ, **env), capture_output=True, text=True)
    assert p.returncode == 0 and 'OK' in p.stdout, p.stderr[-3000:]


# ------------------------------------------------------------------ engines through main.py
CASES = [('ledgar', 'fedprism'), ('ledgar', 'fedhello_fixed'), ('ledgar', 'fedhera_m1'),
         ('domainnet121', 'fedprism'), ('domainnet121', 'fedhera_m2'), ('domainnet121', 'fedhello_fedavgm_m05'),
         ('natural_instruction', 'fedprism'), ('natural_instruction', 'fedhello_fixed'),
         ('natural_instruction', 'fedprism_r32'), ('natural_instruction', 'fedhera_m1'),
         ('dolly15k', 'fedprism'), ('dolly15k', 'fedhello_fixed'), ('dolly15k', 'fedhera_prismagg_m2')]
METRIC = {'text_cls': 'macro_f1', 'image': 'accuracy', 'causal_lm': 'rougeL_gen'}


@pytest.mark.parametrize('ds,arm', CASES)
def test_engine_runs(env, tmp_path, ds, arm):
    p, rd = run_main(tmp_path, env, ds, arm)
    assert p.returncode == 0 and rd, (p.stdout[-2000:], p.stderr[-4000:])
    ev, rounds = jl(rd, 'eval.jsonl'), jl(rd, 'rounds.jsonl')
    n = 3 if KIND[ds] == 'causal_lm' else 2
    assert len(ev) == len(rounds) == n
    assert all(e['metric'] == METRIC[KIND[ds]] and e['dataset'] == ds and 0.0 <= e['test_acc'] <= 1.0 for e in ev)
    assert all(r['bytes_up'] > 0 for r in rounds)
    if KIND[ds] == 'causal_lm':
        assert all('rougeL_tf' in e['test_extra'] for e in ev)
    if KIND[ds] == 'text_cls':
        assert all('micro_f1' in e['test_extra'] for e in ev)
    if arm == 'fedhello_fixed':   # FIM-HLA ran (fim_prior_epoch 0, every round)
        assert sum(1 for x in jl(rd, 'timeline.jsonl') if x['event'] == 'fim_done') == n
    sys.path.insert(0, os.path.join(REPO, 'scripts', 'analysis'))
    from cp10_runs import load_runs
    R = load_runs([tmp_path], verbose=False)
    want = 'fedprism_s2' if arm == 'fedprism' else arm
    assert list(R) == [(f'{ds}/{MAIN[ds]}', want, 0)] and R[list(R)[0]]['complete'], list(R)
    if arm == 'fedprism_r32':
        man = json.load(open(os.path.join(rd, 'run_manifest.json')))
        assert man['prism']['prism_lora_r'] == 32


def test_arms_paired_and_partition_hash_stable(env, tmp_path):
    """Same clients every round across arms (private schedule) and the instruction partition does not depend on
    PYTHONHASHSEED (categories numbered in sorted order)."""
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    p1, a = run_main(tmp_path / 'a', env, 'natural_instruction', 'fedprism', hashseed=1)
    p2, b = run_main(tmp_path / 'b', env, 'natural_instruction', 'fedhello_fixed', hashseed=2)
    assert p1.returncode == 0 and p2.returncode == 0, (p1.stderr[-2000:], p2.stderr[-2000:])
    ma, mb = (json.load(open(os.path.join(d, 'run_manifest.json'))) for d in (a, b))
    assert ma['partition_sha256'] == mb['partition_sha256']
    assert [r['selected'] for r in jl(a, 'rounds.jsonl')] == [r['selected'] for r in jl(b, 'rounds.jsonl')]


def _exp_log_rows(tmp):
    out = []
    for root, _, fs in os.walk(str(tmp)):
        if 'exp_log.txt' in fs:
            out += open(os.path.join(root, 'exp_log.txt')).read().splitlines()
    return out


@pytest.mark.parametrize('ds', ['ledgar', 'domainnet121'])
def test_original_engine_with_adapter(env, tmp_path, ds):
    p, _ = run_main(tmp_path, env, ds, 'fedhello_original')
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-4000:])
    assert f'[STAGE_C] original engine algorithms.engine.ffm_fedavg_depthffm_fim on {ds}' in p.stdout
    rows = [x for x in _exp_log_rows(tmp_path) if re.search(r't +\d+: train_loss', x)]
    assert len(rows) == 2, rows
    assert ('test_macro_f1' in rows[0]) == (ds == 'ledgar')
    meta = [os.path.join(r, 'run_meta.json') for r, _, fs in os.walk(str(tmp_path)) if 'run_meta.json' in fs]
    m = json.load(open(meta[0]))
    assert m['stage_c_adapter']['dataset'] == ds
    sys.path.insert(0, os.path.join(REPO, 'scripts', 'analysis'))
    from cp10_runs import load_runs
    R = load_runs([tmp_path], verbose=False)
    r = R[(f'{ds}/{MAIN[ds]}', 'fedhello_original', 0)]
    assert r['complete'] and len(r['ev']) == 2 and all(0 <= e['test_acc'] <= 1 for e in r['ev'])


def test_original_engine_refuses_instruction_data(env, tmp_path):
    fx.install_accuracy(tmp_path)
    conf = tmp_path / 'ni.py'
    conf.write_text(f"_base_ = ['{SC}/natural_instruction/{MAIN['natural_instruction']}/sc_fedprism.yaml']\n"
                    + fx.TINY['causal_lm'] + "method = 'ffm_fedavg'\n")
    e = dict(os.environ, **env, PYTHONPATH=REPO)
    p = subprocess.run([sys.executable, os.path.join(REPO, 'main.py'), '--config_name', str(conf)], cwd=str(tmp_path),
                       env=e, capture_output=True, text=True)
    assert p.returncode != 0 and 'cannot run natural_instruction' in p.stderr


def test_holdout_refused_off_cifar(env, tmp_path):
    p, _ = run_main(tmp_path, env, 'ledgar', 'fedprism', extra='prism_val_holdout = 100\n')
    # CP-10d 0052: LEDGAR / NI / Dolly hold-outs exist in the FedHera engine only (short-horizon lr rule)
    assert p.returncode != 0 and 'prism_val_holdout on LEDGAR / NI / Dolly is implemented in the FedHera engine' in p.stderr


# ------------------------------------------------------------------ memory check plumbing (CP-10d 0031)
def test_memcheck_profiler_tiny_cpu(env, tmp_path):
    """profile_stage_c.py runs every step (3 training configurations per dataset, causal FIM and generation for the
    LLMs) through the engines' code on the tiny offline fixtures; no memory numbers on CPU."""
    fx.install_accuracy(tmp_path)
    out = tmp_path / 'p.json'
    p = subprocess.run([sys.executable, os.path.join(REPO, 'scripts/resources/profile_stage_c.py'), '--tiny',
                        '--steps', '1', '--out', str(out)], cwd=str(tmp_path), env=dict(os.environ, **env),
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    rows = json.load(open(out))['rows']
    got = {(r['dataset'], r['step']) for r in rows}
    for ds in ('ledgar', 'domainnet121', 'natural_instruction', 'dolly15k'):
        for st in ('train_fedprism', 'train_fedprism_r64', 'train_fedhera_m2'):
            assert (ds, st) in got
    for ds in ('natural_instruction', 'dolly15k'):
        assert (ds, 'fim') in got and (ds, 'generate') in got
    r64 = [r for r in rows if r['step'] == 'train_fedprism_r64']
    assert all(r['lora_r'] == 64 for r in r64)
    assert all(r['fedhera_modules'] == 8 for r in rows if r['step'] == 'train_fedhera_m2' and r['dataset'] != 'domainnet121')
    import peft
    from packaging import version
    for ds in ('ledgar', 'domainnet121', 'natural_instruction', 'dolly15k'):   # CP-10d 0033: Fed-PLoRA row
        pl = [r for r in rows if r['dataset'] == ds and r['step'] == 'train_fedplora']
        assert len(pl) == 1
        if version.parse(peft.__version__) >= version.parse('0.10.0'):
            assert pl[0]['components'] == pl[0]['lora_r'] and pl[0]['fedplora_modules'] > 0
        else:
            assert 'skipped' in pl[0]
