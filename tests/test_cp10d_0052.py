"""CP-10d 0052: Fisher candidates (utils/fisher.py), validation hold-outs, the development pipeline
(scripts/analysis/pipeline_0052.py, step_l.py, profile_0052.py, cand_0052.py) and Stage D with its records
(scripts/stage_d/tuned.py). docs/SWEEP_D.md amendment 2026-12-24, docs/STAGE_D.md amendment 2026-12-24c.

Fisher / F1 / F2 (unit)
  test_collector_factors           u = sum g^2, v = sum a^2 over the active epoch's tokens; normalised to mean 1;
                                   non-finite steps skipped; inactive epochs not counted; fp16 upload 2 (d_in + d_out) B
  test_alphas_mass_and_equal       sum_i w_i alpha_i = sum_i w_i at every coordinate; equal F (any constant): None and
                                   fisher_merge = FedHera's sum bit-for-bit; merge = the per-coordinate formula
  test_curvature_gradient          the F1 hook adds exactly autograd's gradient of mu/2 sum F (s B A + c)^2 to the
                                   prefix; mu 0 / no F_g: no hook
  test_global_factors              weighted means of the clients that uploaded a module, normalised, fp16
Engine (DomainNet-121 fixture through main.py, 3 rounds)
  test_engine_constant_f_bit_for_bit   F2 with every F_i = 1 == fedhera_m2, and F2 + PRISM with F_i = 1 ==
                                   fedhera_prismagg_m2, round by round and eval by eval (bit-for-bit); fcurv_mu 0 too
  test_engine_candidates           F1 (round 0 identical, then different), F2, F2 + PRISM, the all-on combination run;
                                   Fisher MB logged; upload bytes of the adapters unchanged
  test_engine_deterministic        F1 + F2 + PRISM twice: identical rounds and eval rows
  test_engine_cpu_cost             CPU time of the candidates' training phase within 2 x FedHera's on the fixture (the
                                   1.10 x / 1.05 x budgets are measured on the GPU by stage 0); Fisher state 2 vectors
                                   per module
Hold-outs
  test_holdout_llm_and_ledgar      LEDGAR / NI / Dolly fixtures: FedHera engine logs val_acc on the hold-out; uniform
                                   draw fixed; the fedprism engine refuses
Configs
  test_configs_check               pipeline configs --check; each candidate = its base arm + exactly its flags
Pipeline (synthetic runs, temporary records)
  test_profile_gate_and_withdraw   refusals: no profile, a failing candidate; withdraw only new candidates, only before
                                   step L, keeps the numbers and the date; then step L is written
  test_stepl_extension_and_record  0.16 / 0.32 added only while the choice is the largest lr; stops at divergence;
                                   record refused while an extension is missing; ledger never repeats a run
  test_stages_order_and_decisions  every stage refuses without the previous record; C2 choice; dev winner rule;
                                   confirmation thresholds (3.0 / 1.0 points, p, collapse)
  test_tuned_stage_d               lr rule a / b / c and the LLM rule; method slot; S5 re-based; leave-one-out arms;
                                   make_submit and submit_job.sh refuse without the records
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'analysis'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_d'))
from test_cp10d_0044 import env, SC  # noqa: E402,F401  (env: module fixture)

from utils import fisher as FZ  # noqa: E402
PY = sys.executable


# ------------------------------------------------------------------------------------------------- unit
def test_collector_factors():
    torch.manual_seed(0)
    lin = torch.nn.Linear(5, 3)
    col = FZ.FisherCollector({'k': lin})
    x1, x2 = torch.randn(2, 4, 5), torch.randn(2, 4, 5)
    lin(x1).sum().backward()               # inactive: not counted
    assert col.u == {}
    col.activate()
    gs = []
    for x in (x1, x2):
        y = lin(x)
        g = torch.randn_like(y)
        gs.append(g)
        y.backward(g)
    y = lin(x1)
    y.backward(torch.full_like(y, float('inf')))   # non-finite step: skipped
    u = sum((g ** 2).sum((0, 1)) for g in gs)
    v = (x1 ** 2).sum((0, 1)) + (x2 ** 2).sum((0, 1))
    assert torch.allclose(col.u['k'], u) and torch.allclose(col.v['k'], v)
    f = col.factors()
    assert f['k'][0].dtype == torch.float16 and abs(float(f['k'][0].float().mean()) - 1) < 1e-3
    assert torch.allclose(f['k'][1].float(), (v / v.mean()), rtol=1e-3)
    assert FZ.upload_bytes(f) == 2 * (3 + 5)
    col.remove()
    lin(x1).sum().backward()
    assert lin._forward_hooks == {} or len(lin._forward_hooks) == 0


def _fs(n, do, di, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.rand(do, generator=g) + 0.1, torch.rand(di, generator=g) + 0.1) for _ in range(n)]


def test_alphas_mass_and_equal():
    w = [0.2, 0.5, 0.3]
    fs = _fs(3, 4, 6)
    a = FZ.alphas(fs, w, 1e-3)
    mass = sum(wi * a[i] for i, wi in enumerate(w))
    assert torch.allclose(mass, torch.full_like(mass, sum(w)), atol=1e-6)
    rows = [torch.randn(4, 6) for _ in range(3)]
    F = [u[:, None] * v[None, :] for u, v in fs]
    fbar = sum(wi * Fi for wi, Fi in zip(w, F)) / sum(w)
    em = 1e-3 * float(fbar.mean())
    want = sum(wi * (Fi + em) / (fbar + em) * d for wi, Fi, d in zip(w, F, rows))
    assert torch.allclose(FZ.fisher_merge(rows, w, fs), want, atol=1e-6)
    for c in (1.0, 7.5):   # any constant F: alpha = 1, FedHera's sum in its order, bit-for-bit
        same = [(torch.full((4,), c), torch.full((6,), 2.0))] * 3
        assert FZ.alphas(same, w) is None
        plain = None
        for wi, d in zip(w, rows):
            plain = float(wi) * d if plain is None else plain + float(wi) * d
        assert torch.equal(FZ.fisher_merge(rows, w, same), plain)
        assert all(torch.equal(x, y) for x, y in zip(FZ.fisher_rows(rows, w, same), rows))


def test_global_factors():
    f1 = {'a': (torch.tensor([1.0, 3.0]).half(), torch.tensor([2.0, 2.0]).half())}
    f2 = {'a': (torch.tensor([3.0, 1.0]).half(), torch.tensor([1.0, 3.0]).half()), 'b': (torch.ones(2).half(),) * 2}
    g = FZ.global_factors([f1, f2], [1.0, 3.0])
    u = (1 * torch.tensor([1.0, 3.0]) + 3 * torch.tensor([3.0, 1.0])) / 4
    assert torch.allclose(g['a'][0].float(), u / u.mean(), rtol=1e-3) and g['a'][0].dtype == torch.float16
    assert set(g) == {'a', 'b'}


def test_curvature_gradient():
    from utils import fedhera_port as fh
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.query = torch.nn.Linear(6, 5)

        def forward(self, x):
            return self.query(x)
    net = get_peft_model(M(), LoraConfig(r=2, lora_alpha=4, target_modules=['query']))
    mod = [m for n, m in net.named_modules() if n.endswith('query') and hasattr(m, 'lora_A')][0]
    A, B = torch.randn(4, 6), torch.randn(5, 4)
    pt = fh.PrefixTail()
    pt.install(mod, 'q', A, B, 2, 4, 4.0, 0.0)
    s = 4.0 / 4
    p0 = (B @ A) * s
    u, v = torch.rand(5) + 0.5, torch.rand(6) + 0.5
    cur = FZ.Curvature(0.7)
    assert FZ.Curvature(0.0).client_hook(pt, {'q': p0}, {'q': (u, v)}) is None
    assert cur.client_hook(pt, {'q': p0}, {}) is None
    hook = cur.client_hook(pt, {'q': p0}, {'q': (u.half(), v.half())})
    wa, wb = mod.lora_A['default'].weight, mod.lora_B['default'].weight
    with torch.no_grad():
        wa[:2].add_(0.1)
        wb[:, :2].add_(-0.2)
    wa.grad, wb.grad = torch.zeros_like(wa), torch.zeros_like(wb)
    hook(net)
    ga, gb = wa.grad.clone(), wb.grad.clone()
    a_, b_ = wa.detach()[:2].clone().requires_grad_(True), wb.detach()[:, :2].clone().requires_grad_(True)
    delta = s * (b_ @ a_ + B[:, 2:] @ A[2:]) - p0
    F = u.half().float()[:, None] * v.half().float()[None, :]
    (0.5 * 0.7 * (F * delta ** 2).sum()).backward()
    assert torch.allclose(ga[:2], a_.grad, atol=1e-5) and torch.allclose(gb[:, :2], b_.grad, atol=1e-5)
    assert ga[2:].abs().sum() == 0 and gb[:, 2:].abs().sum() == 0
    pt.remove()


# ------------------------------------------------------------------------------------------------- engine
def _rows(p):
    return [json.loads(x) for x in open(p) if x.strip()] if os.path.exists(p) else []


def _run(tmp, env, base, extra='', rounds=3, xenv=None, ds='domainnet121'):
    import stage_c_fixtures as fx
    from test_stage_c import KIND, MAIN
    fx.install_accuracy(tmp)
    conf = os.path.join(str(tmp), f'sc_{base}_x.py')
    open(conf, 'w').write(f"_base_ = ['{SC}/{ds}/{MAIN[ds]}/sc_{base}.yaml']\n" + fx.TINY[KIND[ds]] +
                          f'round = {rounds}\n' + extra)
    e = dict(os.environ, **env, PYTHONPATH=REPO + os.pathsep + os.environ.get('PYTHONPATH', ''),
             FEDPRISM_RUN_TAG=f'test_{base}', **(xenv or {}))
    p = subprocess.run([PY, os.path.join(REPO, 'main.py'), '--config_name', conf, '--seed', '0'], cwd=str(tmp), env=e,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    rd = re.findall(r'\[PRISM\] run_dir (\S+)', p.stdout)[-1]
    return _rows(os.path.join(rd, 'rounds.jsonl')), _rows(os.path.join(rd, 'eval.jsonl')), rd


KEYS = ('update_norm', 'dense_norm', 'bytes_up', 'bytes_down', 'train_loss', 'selected', 'clients')


def _same(a, b):
    assert len(a[0]) == len(b[0])
    for x, y in zip(a[0], b[0]):
        assert {k: x[k] for k in KEYS} == {k: y[k] for k in KEYS}
    assert [{k: v for k, v in e.items() if k != 'run_id'} for e in a[1]] == \
        [{k: v for k, v in e.items() if k != 'run_id'} for e in b[1]]


@pytest.fixture(scope='module')
def plain(tmp_path_factory, env):
    return {a: _run(tmp_path_factory.mktemp(a), env, a) for a in ('fedhera_m2', 'fedhera_prismagg_m2')}


CONST = {'FEDPRISM_TEST_FISHER_CONSTANT': '1'}


def test_engine_constant_f_bit_for_bit(tmp_path, env, plain):
    (tmp_path / 'a').mkdir()
    r = _run(tmp_path / 'a', env, 'fedhera_m2', 'fedhera_fisheragg = True\nfedhera_fcurv_mu = 0.0\n', xenv=CONST)
    _same(r, plain['fedhera_m2'])
    assert all(x['fisher']['bytes_up'] > 0 and x['fisher']['bytes_down'] == 0 for x in r[0])
    (tmp_path / 'b').mkdir()
    r = _run(tmp_path / 'b', env, 'fedhera_prismagg_m2', 'fedhera_fisheragg = True\n', xenv=CONST)
    _same(r, plain['fedhera_prismagg_m2'])


@pytest.mark.parametrize('base,extra', [('fedhera_m2', 'fedhera_fcurv_mu = 1.0\n'),
                                        ('fedhera_m2', 'fedhera_fisheragg = True\n'),
                                        ('fedhera_prismagg_m2', 'fedhera_fisheragg = True\n'),
                                        ('fedhera_prismagg_m2', 'fedhera_fcurv_mu = 0.1\nfedhera_fisheragg = True\n')])
def test_engine_candidates(tmp_path, env, plain, base, extra):
    r = _run(tmp_path, env, base, extra)
    ref = plain[base]
    assert [x['bytes_up'] for x in r[0]] == [x['bytes_up'] for x in ref[0]]
    assert all(x['fisher']['mb_up'] > 0 for x in r[0])
    if 'fcurv' in extra:
        assert r[0][0]['fisher']['bytes_down'] == 0 and all(x['fisher']['bytes_down'] > 0 for x in r[0][1:])
        assert all(x['fisher']['modules_global'] > 0 for x in r[0])
    if 'fisheragg' not in extra:   # F1 only: round 0 is the plain client (no F_g yet)
        assert r[0][0]['update_norm'] == ref[0][0]['update_norm']
    assert [x['update_norm'] for x in r[0][1:]] != pytest.approx([x['update_norm'] for x in ref[0][1:]], rel=1e-6)
    assert all(e['val_acc'] is None or math.isfinite(e['val_acc']) for e in r[1])


def test_engine_deterministic(tmp_path, env):
    extra = 'fedhera_fcurv_mu = 0.1\nfedhera_fisheragg = True\n'
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    a = _run(tmp_path / 'a', env, 'fedhera_prismagg_m2', extra)
    b = _run(tmp_path / 'b', env, 'fedhera_prismagg_m2', extra)
    _same(a, b)


def test_engine_cpu_cost(tmp_path, env, plain):
    r = _run(tmp_path, env, 'fedhera_prismagg_m2', 'fedhera_fcurv_mu = 0.1\nfedhera_fisheragg = True\n')
    t = lambda rows: sum(x['times_s']['train'] + x['times_s']['aggregate'] for x in rows[1:])  # noqa: E731
    assert t(r[0]) <= 2.0 * t(plain['fedhera_prismagg_m2'][0])
    # the Fisher state: two vectors per module (d_out + d_in floats), uploaded in fp16: fixture ViT 12 layers x
    # (query, value), hidden 32 -> 24 modules x 2 bytes x (32 + 32) per client
    up = r[0][0]['fisher']['bytes_up'] / len(r[0][0]['selected'])
    assert up == 24 * 2 * (32 + 32)
    assert r[0][0]['fisher']['mb_up'] == r[0][0]['fisher']['bytes_up'] / 2 ** 20


# ------------------------------------------------------------------------------------------------- hold-outs
@pytest.mark.parametrize('ds', ['ledgar', 'natural_instruction', 'dolly15k'])
def test_holdout_llm_and_ledgar(tmp_path, env, ds):
    rounds, ev, rd = _run(tmp_path, env, 'fedhera_m2', 'prism_val_holdout = 8\nprism_eval_schedule = "sparse"\n',
                          rounds=2, ds=ds)
    assert len(ev) == 2 and all(e['val_acc'] is not None for e in ev)
    from utils.datasets_ext import uniform_holdout
    a, b = uniform_holdout(100, 8), uniform_holdout(100, 8)
    assert (a == b).all() and len(set(a.tolist())) == 8 and list(a) == sorted(a)
    with pytest.raises(ValueError):
        uniform_holdout(8, 8)


# ------------------------------------------------------------------------------------------------- configs
def test_configs_check():
    p = subprocess.run([PY, os.path.join(REPO, 'scripts/analysis/pipeline_0052.py'), 'configs', '--check'], cwd=REPO,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    from mmengine.config import Config
    import cand_0052 as CA
    import step_l as L
    for s in ('main', 'dn_main', 'k5'):
        for a in list(CA.FAMILIES) + list(CA.VARIANTS):
            c = Config.fromfile(str(L.CONF / s / f'cp10_{a}.yaml'))
            base, flags = CA.definition(a)
            b = Config.fromfile(str(L.CONF / s / f'cp10_{base}.yaml'))
            diff = {k for k in set(c.keys()) | set(b.keys()) if c.get(k) != b.get(k)}
            assert diff == set(flags), (s, a, diff)
            assert all(c[k] == v for k, v in flags.items())
            c8 = Config.fromfile(str(L.CONF / s / f'cp10_{L.name(a, 0.08)}.yaml'))
            assert c8.local_lr == 0.08 and {k for k in c.keys() if c.get(k) != c8.get(k)} == {'local_lr'}
    for s, st in L.SETTINGS.items():   # development keys
        c = Config.fromfile(str(L.CONF / s / 'cp10_hetlora.yaml'))
        assert (c.round, c.prism_val_holdout, c.prism_eval_schedule) == (100, st['holdout'], 'sparse')
    import pipeline_0052 as PL
    for ds, (setting, lr0, rounds, hold) in PL.LLM.items():
        c = Config.fromfile(str(L.CONF / f'llm_{ds}' / 'cp10_fedhera_m2_lrx2.yaml'))
        assert (c.round, c.prism_val_holdout, c.local_lr) == (rounds, hold, 2 * lr0)
        assert Config.fromfile(os.path.join(SC, ds, setting, 'sc_fedhera_m2.yaml')).local_lr == lr0


# ------------------------------------------------------------------------------------------------- pipeline
@pytest.fixture
def pipe(tmp_path, monkeypatch):
    import pipeline_0052 as PL
    import step_l as L
    monkeypatch.setattr(PL, 'RECORD', tmp_path / 'PIPELINE_0052.json')
    monkeypatch.setattr(L, 'RECORD', tmp_path / 'STEP_L_RECORD.json')
    import registry as R   # the confirmation mirrors into the B4 record: a copy, never the committed file
    b4 = tmp_path / 'B4_RECORD.json'
    shutil.copy(R.B4_RECORD, b4)
    monkeypatch.setattr(R, 'B4_RECORD', str(b4))
    monkeypatch.chdir(tmp_path)
    plan = {k: list(v) for k, v in L.PLAN.items()}
    yield PL
    L.PLAN.clear()
    L.PLAN.update(plan)


def _profile(tmp_path, bad=None):
    import profile_0052 as PR
    import cand_0052 as CA
    rows = {}
    for ds in PR.DATASETS:
        rows[ds] = {CA.REFERENCE: {'status': 'ok', 's_per_round': 100.0, 'peak_alloc_gb': 20.0}}
        for a in PR.NEW_PROFILED + [CA.METHOD_0051]:
            rows[ds][a] = {'status': 'ok', 's_per_round': 105.0, 'peak_alloc_gb': 20.5, 'mb_up_fisher': 0.1}
        if bad:
            rows[ds][bad] = {'status': 'ok', 's_per_round': 125.0, 'peak_alloc_gb': 20.5}
    p = tmp_path / 'profile.json'
    p.write_text(json.dumps({'gpu': 'NVIDIA RTX PRO 6000', 'date': 'x', 'rows': rows}))
    return str(p)


def _smoke(tmp_path):
    from test_stage_d import _smoke_file
    return _smoke_file(tmp_path, s=30.0, peak={'cifar100': 20.0, 'domainnet121': 22.0, 'ledgar': 30.0,
                                                'natural_instruction': 30.0, 'dolly15k': 25.0})


def _run_rec(score, model='RTX6000', collapse=False, loss=1.0):
    ev = [{'round': t, 'val_acc': score, 'test_acc': 0.0,
           'val_stats': {'n_classes_pred': 1 if collapse and t == 50 else 50}} for t in range(100)]
    return dict(complete=True, n_rounds=100, expected_rounds=100, ev=ev, rounds=[{'train_loss': loss}], model=model,
                man={'prism': {'prism_eval_isolate_rng': True}}, tuned=False)


def _fill(runs, setting, name, seeds, score, **k):
    for s in seeds:
        runs[(setting, name, s)] = _run_rec(score(s) if callable(score) else score, **k)


def _stepl_runs(lr_best, diverge_at=None):
    """Every step-L run; score peaks at lr_best (per arm dict or one value), diverged at lr >= diverge_at."""
    import step_l as L
    runs = {}
    for s, arms in L.PLAN.items():
        for a in arms:
            best = lr_best.get(a, 0.04) if isinstance(lr_best, dict) else lr_best
            for lr in L.FULL_GRID:
                sc = 0.6 - 0.5 * abs(math.log2(lr / best)) / 5
                if diverge_at and lr >= diverge_at:
                    sc = 0.01
                _fill(runs, s, L.name(a, lr), L.SEEDS, sc)
    return runs


def test_profile_gate_and_withdraw(pipe, tmp_path, monkeypatch):
    PL = pipe
    smoke = _smoke(tmp_path)
    monkeypatch.setattr(PL, '_runs', lambda paths: {})
    out = []
    assert PL.cmd_stepl_submit([], smoke, str(tmp_path / 'none.json'), out.append) == 3
    assert 'does not exist' in out[-1]
    bad = _profile(tmp_path, bad='fedhera_fisheragg_m2')
    out = []
    assert PL.cmd_stepl_submit([], smoke, bad, out.append) == 3
    assert any('FAIL' in x and 'fedhera_fisheragg_m2' in x and 'time 1.250' in x for x in out)
    assert not list(tmp_path.glob('submit_step_l_*.sh'))
    out = []
    for arm in ('fedhera_m2', 'fedhera_prismagg_m2', 'hetlora', 'flexlora'):
        assert PL.cmd_withdraw(arm, 'x', bad, out.append) == 2 and 'never withdrawn' in out[-1]
    assert PL.cmd_withdraw('fedhera_prismsimple_m2', 'over budget', bad, out.append) == 2   # passes: refused
    assert PL.cmd_withdraw('fedhera_fisheragg_m2', '', bad, out.append) == 2
    assert PL.cmd_withdraw('fedhera_fisheragg_m2', 'time over budget', bad, out.append) == 0
    rec = PL.load()['withdrawn']['fedhera_fisheragg_m2']
    assert rec['reason'] == 'time over budget' and rec['date'] and rec['profile']['cifar100']['time_ratio'] == 1.25
    out = []
    assert PL.cmd_stepl_submit([], smoke, bad, out.append) == 0
    f = sorted(tmp_path.glob('submit_step_l_*.sh'))
    assert len(f) == 1
    text = f[0].read_text()
    assert 'fedhera_fisheragg_m2' not in text and 'fedhera_prismsimple_m2' in text
    assert all(x.startswith('bash scripts/sbatch/submit_cp10.sh GPU=RTX6000 ') and 'PACK=1' in x
               for x in text.splitlines())
    assert max(len(re.search(r'ARMS=(\S+)', x).group(1).split(':')) for x in text.splitlines()) == 3
    led = PL.load()['ledger']['step_l_1']
    import step_l as L
    assert 'fedhera_fisheragg_m2' not in L.PLAN['main'] and len(L.PLAN['main']) == 9
    assert len(led) == 9 * 2 * len(L.GRID) * 3     # every arm but the withdrawn one, no run yet
    assert PL.cmd_withdraw('fedhera_m2_fcurv01', 'late', bad, out.append) == 2 and 'step L was submitted' in out[-1]
    out = []
    assert PL.cmd_stepl_submit([], smoke, bad, out.append) == 0 and 'nothing new' in out[-1]


def test_stepl_extension_and_record(pipe, tmp_path, monkeypatch):
    PL = pipe
    import step_l as L
    smoke, prof = _smoke(tmp_path), _profile(tmp_path)
    runs = {}
    monkeypatch.setattr(PL, '_runs', lambda paths: runs)
    assert PL.cmd_stepl_submit([], smoke, prof, print) == 0
    # results: best at 0.32 for fedhera_m2 (extension twice), 0.16 for hetlora, divergence at 0.16 for fedplora
    full = _stepl_runs({'fedhera_m2': 0.32, 'hetlora': 0.16, 'fedplora': 0.08})
    for k, v in full.items():
        lr = float('0.' + k[1].split('_lr')[1]) if '_lr' in k[1] else 0.01
        if lr in L.GRID:
            runs[k] = v
    for s in L.PLAN:
        for k in L.SEEDS:
            runs[(s, 'fedplora_lr16', k)] = _run_rec(0.01)
    g = L.grids(runs)
    assert g[('main', 'fedhera_m2')] == L.GRID + [0.16] and g[('main', 'hetlora')] == L.GRID + [0.16]
    assert g[('main', 'flexlora')] == L.GRID
    out = []
    assert PL.cmd_stepl_record([], out.append) == 3 and 'grid extensions still to run' in out[-1]
    out = []
    assert PL.cmd_stepl_submit([], smoke, prof, out.append) == 0
    t2 = sorted(tmp_path.glob('submit_step_l_*.sh'))[-1].read_text()
    assert 'fedhera_m2_lr16' in t2 and 'hetlora_lr16' in t2 and 'flexlora' not in t2 and '_lr08' not in t2
    for k, v in full.items():
        if k[1].endswith('_lr16') and not k[1].startswith('fedplora'):
            runs[k] = v
    assert L.grids(runs)[('main', 'fedhera_m2')] == L.GRID + [0.16, 0.32]
    assert L.grids(runs)[('main', 'hetlora')] == L.GRID + [0.16, 0.32]   # 0.16 was the largest run: one more
    assert L.grids(runs)[('main', 'fedplora')] == L.GRID + [0.16]     # 0.08 best on the grid, 0.16 diverged: stop
    assert PL.cmd_stepl_submit([], smoke, prof, print) == 0
    for k, v in full.items():
        if k[1].endswith('_lr32'):
            runs[k] = v
    assert PL.cmd_stepl_record([], print) == 0
    rec = PL.load()['step_l']
    assert rec['lrs']['main']['fedhera_m2'] == 0.32 and rec['lrs']['main']['hetlora'] == 0.16
    assert rec['lrs']['main']['fedplora'] == 0.08 and rec['lrs']['main']['flexlora'] == 0.04
    assert any('EDGE' in f for f in rec['edge']['main/fedhera_m2'])
    led = [tuple(x[:3]) for v in PL.load()['ledger'].values() for x in v]
    assert len(led) == len(set(led))


def _complete_stepl(PL, tmp_path, runs, lr=0.04):
    import step_l as L
    runs.update(_stepl_runs(lr))
    assert PL.cmd_stepl_submit([], _smoke(tmp_path), _profile(tmp_path), print) == 0
    assert PL.cmd_stepl_record([], print) == 0


def test_stages_order_and_decisions(pipe, tmp_path, monkeypatch):
    PL = pipe
    import cand_0052 as CA
    import step_l as L
    smoke = _smoke(tmp_path)
    runs = {}
    monkeypatch.setattr(PL, '_runs', lambda paths: runs)
    out = []
    for fn in (lambda: PL.cmd_c1_submit([], smoke, out.append), lambda: PL.cmd_c2_submit([], smoke, out.append),
               lambda: PL.cmd_dev_decide([], 'x', out.append), lambda: PL.cmd_wave2_submit([], smoke, out.append),
               lambda: PL.cmd_confirm([], out.append), lambda: PL.cmd_llm_submit([], smoke, out.append),
               lambda: PL.cmd_llm_record([], out.append), lambda: PL.cmd_stepl_record([], out.append)):
        assert fn() == 3 and 'refused' in out[-1]
    _complete_stepl(PL, tmp_path, runs)
    assert PL.cmd_c1_submit([], smoke, print) == 0
    c1 = sorted(tmp_path.glob('submit_c1_*.sh'))[-1].read_text()
    assert 'SETTING=k5' in c1 and 'fedhera_m2_fcurv1_lr04' in c1 and 'SETTING=main' in c1
    # C1 results: gains in points over tuned FedHera per arm (all settings), seeds 0-2
    gain = {'fedhera_prismagg_m2': 0.004, 'fedhera_m2_fcurv001': 0.002, 'fedhera_m2_fcurv01': 0.01,
            'fedhera_m2_fcurv1': -0.01, 'fedhera_fisheragg_m2': 0.005, 'fedhera_fisheragg_prismagg_m2': 0.02,
            'fedhera_prismsimple_m2': 0.003}
    for s in CA.DEV_SETTINGS:
        for a in [CA.REFERENCE] + list(gain):
            _fill(runs, s, PL.dev_name(PL.load(), s, a), L.SEEDS, lambda k, a=a: 0.6 + gain.get(a, 0) + 0.001 * k)
    assert PL.cmd_dev_decide([], 'x', out.append) == 3      # C2 choice first
    assert PL.cmd_c2_submit([], smoke, print) == 0
    c2 = PL.load()['c2']
    assert (c2['client'], c2['server'], c2['run']) == ('fedhera_m2_fcurv01', 'fedhera_fisheragg_prismagg_m2', True)
    assert c2['definition'] == {'base': 'fedhera_prismagg_m2', 'flags': {'fedhera_fisheragg': True, 'fedhera_fcurv_mu': 0.1}}
    assert (L.CONF / 'k5' / f'cp10_{CA.COMBO}.yaml').exists()
    # combination: +0.025 on main and dn_main but -0.001 on k5: not eligible; winner = F2 + PRISM
    for s in CA.DEV_SETTINGS:
        _fill(runs, s, PL.dev_name(PL.load(), s, CA.COMBO), L.SEEDS,
              lambda k, s=s: 0.6 + (0.025 if s != 'k5' else -0.001) + 0.001 * k)
    prof = _profile(tmp_path)
    assert PL.cmd_dev_decide([], prof, print) == 0
    dev = PL.load()['dev']
    assert dev['winner'] == 'fedhera_fisheragg_prismagg_m2'
    assert 'does not gain on every setting' in dev['eligibility'][CA.COMBO][0]
    assert dev['eligibility']['fedhera_m2_fcurv1'] == ['does not gain on every setting']
    assert PL.cmd_dev_decide([], prof, out.append) == 0 and 'never rewritten' in out[-1]   # recorded once
    assert PL.cmd_wave2_submit([], smoke, print) == 0
    w2 = sorted(tmp_path.glob('submit_wave2_*.sh'))[-1].read_text()
    assert all(f'SEED={k}' in w2 for k in PL.WAVE2_SEEDS) and 'SEED=0 ' not in w2
    out = []
    assert PL.cmd_confirm([], out.append) == 3   # wave 2 not complete

    def confirm(delta, noise, collapse=False):
        rec = PL.load()
        rec.pop('confirm', None)
        PL.save(rec)
        for (s, a), n in PL.wave2_names(rec).items():
            _fill(runs, s, n, PL.WAVE2_SEEDS, lambda k, a=a: 0.6 + (delta + noise * [1, -1, 1, -1, 0][k - 15]
                                                                   if a != CA.REFERENCE else 0.0),
                  collapse=collapse and a != CA.REFERENCE)
        assert PL.cmd_confirm([], print) == 0
        return PL.load()['confirm']
    c = confirm(0.035, 0.002)
    assert c['adopted'] and c['target_met'] and c['method'] == 'fedhera_fisheragg_prismagg_m2'
    c = confirm(0.015, 0.002)
    assert c['adopted'] and not c['target_met'] and 'NOT met' in c['reason']
    c = confirm(0.015, 0.05)
    assert not c['adopted'] and c['method'] == 'fedhera_prismagg_m2'
    c = confirm(0.035, 0.002, collapse=True)
    assert not c['adopted']
    c = confirm(0.035, 0.002)
    assert PL.cmd_llm_submit([], smoke, print) == 0
    t = sorted(tmp_path.glob('submit_llm_*.sh'))[-1].read_text()
    assert 'SETTING=llm_ledgar' in t and 'fedhera_fisheragg_prismagg_m2_lrx2' in t and 'fedhera_m2_lrx05' in t
    for ds in PL.LLM:
        for a in ('fedhera_fisheragg_prismagg_m2', 'fedhera_m2'):
            for f in PL.LLM_FACTORS:
                _fill(runs, f'llm_{ds}', PL.llm_name(a, f), PL.LLM_SEEDS, 0.3 + (0.01 if f == 0.5 else 0))
    assert PL.cmd_llm_record([], print) == 0
    assert PL.load()['llm']['lrs']['ledgar']['fedhera_m2']['lr'] == 0.00025
    import registry as R
    assert json.load(open(R.B4_RECORD))['pipeline_0052']['method'] == 'fedhera_fisheragg_prismagg_m2'   # first confirm
    assert R.B4_RECORD.startswith(str(tmp_path))


def test_tuned_stage_d(pipe, tmp_path, monkeypatch):
    PL = pipe
    import registry as R
    import tuned as TU
    import cand_0052 as CA
    rec = {'step_l': {'lrs': {s: {a: 0.04 for a in CA.STEP_L_ARMS} for s in ('main', 'dn_main')}},
           'c2': {'run': True, 'lr_family': 'fedhera_m2_fcurv01', 'definition': {
               'base': 'fedhera_prismagg_m2', 'flags': {'fedhera_fisheragg': True, 'fedhera_fcurv_mu': 0.1}}},
           'confirm': {'method': CA.COMBO, 'adopted': True},
           'llm': {'lrs': {ds: {CA.COMBO: {'lr': 0.0006}, 'fedhera_m2': {'lr': 0.00015}} for ds in PL.LLM}}}
    rec['step_l']['lrs']['main'].update(hetlora=0.08, flexlora=0.02, fedhera_m2_fcurv01=0.16)
    PL.save(rec)
    assert TU.ready() == (True, None)
    assert TU.lr_for(rec, 'cifar100', CA.COMBO)[0] == 0.16
    assert TU.lr_for(rec, 'cifar100', 'hetlora')[0] == 0.08
    assert TU.lr_for(rec, 'cifar100', 'hetlora_prism')[0] == 0.08          # b: as hetlora
    assert TU.lr_for(rec, 'cifar100', 'fedhera_m1')[0] == 0.04
    lr, why = TU.lr_for(rec, 'cifar100', 'fedra')                           # c: median ratio of the tuned baselines
    assert why.startswith('c:') and lr == pytest.approx(0.01 * 4)
    assert TU.lr_for(rec, 'ledgar', CA.COMBO)[0] == 0.0006
    assert TU.lr_for(rec, 'ledgar', 'hetlora')[0] == pytest.approx(TU.a_priori('ledgar', 'hetlora') * 0.00015 / 0.0005)
    b4 = 'fedhera_prismagg_m2'
    jobs = R.jobs(b4, check=False, blocks=('P', 'S1', 'S2', 'S3', 'S4', 'S5'))
    new, files = TU.rewrite(jobs, rec, b4)
    try:
        assert not [j for j in new if j['arm'] == b4 and j['block'] == 'P']
        assert {j['arm'] for j in new if j['block'] == 'P' and j['setting_key'] == 'cifar100/pat10_roc631'} == \
            {CA.COMBO} | set(R.PRIMARY_BASELINES)
        assert all(j['config'].startswith('experiments/stage_d_tuned/') for j in new)
        s5 = {j['arm'] for j in new if j['block'] == 'S5'}
        assert {'fedhera_prismagg_meanonly', f'{CA.COMBO}_no_fcurv', f'{CA.COMBO}_no_fisheragg',
                f'{CA.COMBO}_no_prism'} <= s5 and 'fedhera_m2_fedavgm' in s5
        TU.write(files)
        from mmengine.config import Config
        j = [j for j in new if j['arm'] == CA.COMBO and j['block'] == 'P' and j['dataset'] == 'cifar100'][0]
        c = Config.fromfile(os.path.join(REPO, 'config', j['config']))
        assert (c.local_lr, c.fedhera_fisheragg, c.fedhera_fcurv_mu, c.fedhera_agg) == (0.16, True, 0.1, 'prism')
        j = [j for j in new if j['arm'] == f'{CA.COMBO}_no_prism'][0]
        c = Config.fromfile(os.path.join(REPO, 'config', j['config']))
        assert (c.fedhera_agg, c.fedhera_fisheragg, c.fedhera_fcurv_mu) == ('fedhera', True, 0.1)
        j = [j for j in new if j['block'] == 'S3' and j['arm'] == CA.COMBO][0]
        c = Config.fromfile(os.path.join(REPO, 'config', j['config']))
        assert c.fedhera_fcurv_mu == 0.1 and c.local_lr == 0.16
        # run discovery: the tuned runs carry the registered setting keys
        import cp10_runs as CR
        for jj in (j, [x for x in new if x['block'] == 'P'][0]):
            d = tmp_path / 'log' / jj['config'].replace('.yaml', '_2027-01-01_00-00-00') / 'prism'
            d.mkdir(parents=True)
            r = CR.describe(d)
            assert (r['setting'], r['arm'], r['tuned']) == (jj['setting_key'], jj['arm'], True)
    finally:
        shutil.rmtree(os.path.join(REPO, 'config', TU.TUNED_DIR), ignore_errors=True)
    # refusals without the records
    PL.RECORD.unlink()
    env = dict(os.environ, PIPELINE_0052_RECORD=str(tmp_path / 'missing.json'))
    from test_stage_d import _final_record
    env['STAGE_D_B4_RECORD'] = _final_record(tmp_path)
    p = subprocess.run([PY, os.path.join(REPO, 'scripts/stage_d/make_submit.py')], cwd=REPO, env=env,
                       capture_output=True, text=True)
    assert p.returncode == 3 and 'Stage D refused' in p.stdout and 'on hold' in p.stdout
    env['PATH'] = os.path.dirname(PY) + os.pathsep + os.environ.get('PATH', '')
    cfg = R.jobs(b4)[0]
    p = subprocess.run(['bash', 'scripts/stage_d/submit_job.sh', 'L40S', '04:00:00', '0', '10', cfg['config'],
                        cfg['arm']], cwd=REPO, env=env, capture_output=True, text=True)
    assert p.returncode == 3 and '0052 records are missing' in p.stdout


def test_profile_job_files():
    """Stage 0's job: one RTX6000 job on rtx6000_unlimited, <= 1 h; its configs resolve; the measure rule."""
    import profile_0052 as PR
    import cand_0052 as CA
    from mmengine.config import Config
    sb = open(os.path.join(REPO, 'scripts/sbatch/profile_0052.sbatch')).read()
    assert subprocess.run(['bash', '-n', os.path.join(REPO, 'scripts/sbatch/profile_0052.sbatch')]).returncode == 0
    for must in ('--qos=rtx6000_unlimited', '--partition=aoraki_gpu_RTX6000', '--time=01:00:00', 'assert_gpu_model',
                 'profile_0052.py run --out log/profile_0052.json', 'pipeline_0052.py profile-check'):
        assert must in sb, must
    assert PR.ARMS[0] == PR.ARMS[-1] == CA.REFERENCE and set(PR.NEW_PROFILED) <= set(PR.ARMS)
    for ds in PR.DATASETS:
        for arm in set(PR.ARMS):
            p = os.path.join(str(REPO), 'log_test_profile_cfg.py')
            try:
                open(p, 'w').write(PR.config_text(ds, arm))
                c = Config.fromfile(p)
            finally:
                os.remove(p)
            d = CA.definition(arm)
            assert c.round == PR.ROUNDS[ds] and c.num_selected_users == PR.CLIENTS[ds] and c.prism_val_holdout == 0
            assert c.prism_eval_test_last == 0 and c.method == 'fedhera'
            assert all(c[k] == v for k, v in (d[1] if d else {}).items())
    rows = [{'round': 0, 'times_s': {'svd': 0, 'train': 50.0, 'aggregate': 1.0}, 'mem': {'phases': {'train': {'peak_alloc_gb': 9.0}}}},
            {'round': 1, 'times_s': {'svd': 1.0, 'train': 10.0, 'aggregate': 1.0}, 'fisher': {'mb_up': 0.5},
             'mem': {'phases': {'train': {'peak_alloc_gb': 10.0}, 'eval': {'peak_alloc_gb': 11.0}}}, 'bytes_up': 2 ** 20}]
    m = PR.measure(rows)
    assert (m['s_per_round'], m['peak_alloc_gb'], m['mb_up_fisher'], m['rounds_measured']) == (12.0, 11.0, 0.5, 1)
    p = subprocess.run([PY, os.path.join(REPO, 'scripts/analysis/pipeline_0052.py'), 'profile-submit'],
                       cwd=os.path.dirname(p), capture_output=True, text=True,
                       env=dict(os.environ, PIPELINE_0052_RECORD=os.path.join(os.path.dirname(p), 'x_missing.json')))
    line = open(os.path.join(REPO, 'submit_profile_0052.sh')).read()
    os.remove(os.path.join(REPO, 'submit_profile_0052.sh'))
    assert line.strip() == ('GPU=RTX6000 QOS=rtx6000_unlimited TIME=01:00:00 bash scripts/sbatch/submit_gpu.sh '
                            'scripts/sbatch/profile_0052.sbatch')
