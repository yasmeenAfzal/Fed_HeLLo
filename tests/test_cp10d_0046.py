"""CP-10d 0046: development sweep D (docs/SWEEP_D.md): FedHera-D (utils/fedhera_d.py) and scripts/analysis/sweep_d.py.

test_sweep_configs              sweep_d.py configs --check; each config differs from its base only in its keys
test_cfg_and_refusals           fedhera_d_beta default 0, refused outside [0, 1)
test_beta0_no_hook              beta 0 or no stored direction: no hook (the client loop is unchanged)
test_hook_formula_unit          d = (1 - beta) g - beta ||g|| m_hat on the prefix only, m_hat = s (B^T u, u A^T) / norm;
                                invariant to the gradient scale (fp16 loss scaling); r_main = 0 modules untouched
test_real_engine_beta0          fedhera_d_beta 0.0 on the real engine path = fedhera_m2, round by round, no fedhera_d log
test_real_engine_d              fedhera_d_beta 0.5 on the real engine path (main.py, DomainNet-121 fixture): every local
                                step's prefix gradients equal the formula recomputed independently
                                (tests/fedhera_d_probe.py); u_k equals the applied update over its norm; round 0 is the
                                plain client; upload bytes equal fedhera_m2's; the extra download is logged
test_real_engine_d_prism        the same with PRISM aggregation (the 2 x 2's fourth cell)
test_headroom_configs_run       the two step-H configs run on the fixture (every client in the top tier; IID)
test_report_rules               the pre-registered choices and decision on synthetic runs (ties, collapse, WITHHELD)
"""
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'analysis'))
from test_cp10d_0044 import env, SC  # noqa: E402,F401  (env: module fixture)

import sweep_d as S  # noqa: E402

CONF = os.path.join(REPO, 'config', 'experiments', 'fedprism_cp10', 'main')


def test_sweep_configs():
    from mmengine.config import Config
    assert S.configs(check=True) == 0
    assert len(S.tree()) == 24 and len(S.wave1_arms()) == 10
    for name in S.tree():
        arm = name[len('cp10_'):-len('.yaml')]
        base = 'fedhera_prismagg_m2' if arm.startswith('fedhera_prismagg_m2') else 'fedhera_m2'
        c, b = Config.fromfile(os.path.join(CONF, name)), Config.fromfile(os.path.join(CONF, f'cp10_{base}.yaml'))
        diff = {k for k in set(c.keys()) | set(b.keys()) if c.get(k) != b.get(k)}
        want = set()
        if '_lr' in arm:
            want.add('local_lr')
        if '_d0' in arm:
            want.add('fedhera_d_beta')
        if arm.startswith('fedhera_m2_top'):
            want = {'heterogeneous_group'} | ({'iid'} if arm.endswith('_iid') else set())
        assert diff == want, (name, diff)
    assert Config.fromfile(os.path.join(CONF, 'cp10_fedhera_m2_lr005_d075.yaml')).fedhera_d_beta == 0.75
    assert Config.fromfile(os.path.join(CONF, 'cp10_fedhera_m2.yaml')).local_lr == 0.01


def test_cfg_and_refusals():
    from types import SimpleNamespace
    from algorithms.engine.ffm_fedhera import _fh_cfg
    from utils.fedhera_d import FactorDirection
    assert _fh_cfg(SimpleNamespace(fedhera_tiers='native'))['fedhera_d_beta'] == 0.0
    assert _fh_cfg(SimpleNamespace(fedhera_tiers='native', fedhera_agg='prism', fedhera_d_beta=0.5))['fedhera_d_beta'] == 0.5
    for b in (1.0, -0.1):
        with pytest.raises(ValueError, match='fedhera_d_beta'):
            _fh_cfg(SimpleNamespace(fedhera_tiers='native', fedhera_d_beta=b))
        with pytest.raises(ValueError):
            FactorDirection(b)


class _Mod(torch.nn.Module):
    def __init__(self, d_out, d_in, prefix):
        super().__init__()
        self.lora_A = torch.nn.ModuleDict({'default': torch.nn.Linear(d_in, prefix, bias=False)})
        self.lora_B = torch.nn.ModuleDict({'default': torch.nn.Linear(prefix, d_out, bias=False)})


class _PT(object):
    def __init__(self, recs):
        self.records = recs


def _setup(seed=0):
    from utils.fedhera_d import FactorDirection
    g = torch.Generator().manual_seed(seed)
    mods = {'a': (_Mod(6, 5, 3), 3), 'b': (_Mod(4, 7, 2), 2), 'z': (_Mod(4, 4, 1), 0)}
    for m, _ in mods.values():
        for p in m.parameters():
            p.data = torch.randn(p.shape, generator=g)
            p.grad = torch.randn(p.shape, generator=g)
    pt = _PT({k: {'module': m, 'r_main': rm, 'r_tot': rm + 2, 'scale': 2.0 / (rm + 2), 'adapter': 'default',
                  'tail': None} for k, (m, rm) in mods.items()})
    c = FactorDirection(0.5)
    before = {'a': torch.zeros(6, 5), 'b': torch.zeros(4, 7), 'z': torch.zeros(4, 4)}
    after = {'a': torch.randn(6, 5, generator=g), 'b': torch.randn(4, 7, generator=g), 'z': torch.randn(4, 4, generator=g)}
    c.end_round(before, after)
    return c, pt, mods, after


def test_beta0_no_hook():
    from utils.fedhera_d import FactorDirection
    c, pt, _, after = _setup()
    assert FactorDirection(0.0).client_hook(pt) is None
    assert FactorDirection(0.5).client_hook(pt) is None                  # round 0: no stored direction
    for k, v in after.items():
        assert torch.allclose(c.u[k], v / torch.linalg.norm(v))


def test_hook_formula_unit():
    for scale in (1.0, 1024.0):
        c, pt, mods, after = _setup(1)
        for m, _ in mods.values():
            for p in m.parameters():
                p.grad.mul_(scale)
        old = {k: (m.lora_A['default'].weight.grad.clone(), m.lora_B['default'].weight.grad.clone())
               for k, (m, _) in mods.items()}
        h = c.client_hook(pt)
        h(None)
        for k, (m, rm) in mods.items():
            wa, wb = m.lora_A['default'].weight, m.lora_B['default'].weight
            ga, gb = old[k]
            if rm == 0:
                assert torch.equal(wa.grad, ga) and torch.equal(wb.grad, gb)
                continue
            s, u = pt.records[k]['scale'], after[k] / torch.linalg.norm(after[k])
            ma, mb = s * (wb.data[:, :rm].t() @ u), s * (u @ wa.data[:rm].t())
            n = torch.sqrt((ma ** 2).sum() + (mb ** 2).sum())
            gn = torch.sqrt((ga[:rm] ** 2).sum() + (gb[:, :rm] ** 2).sum())
            assert torch.allclose(wa.grad[:rm], 0.5 * ga[:rm] - 0.5 * gn * ma / n, rtol=1e-5, atol=1e-5 * scale)
            assert torch.allclose(wb.grad[:, :rm], 0.5 * gb[:, :rm] - 0.5 * gn * mb / n, rtol=1e-5, atol=1e-5 * scale)
            assert torch.equal(wa.grad[rm:], ga[rm:]) and torch.equal(wb.grad[:, rm:], gb[:, rm:])
        assert c.bytes_down == 4 * (3 * (6 + 5) + 2 * (4 + 7))


def _rows(p):
    return [json.loads(x) for x in open(p) if x.strip()] if os.path.exists(p) else []


def _run(tmp, env, base, extra='', rounds=5, probe=True):
    import stage_c_fixtures as fx
    from test_stage_c import KIND, MAIN
    ds = 'domainnet121'
    fx.install_accuracy(tmp)
    conf = os.path.join(str(tmp), 'experiments', 'stage_c', ds, MAIN[ds], f'sc_{base}_d.py')
    os.makedirs(os.path.dirname(conf), exist_ok=True)
    open(conf, 'w').write(f"_base_ = ['{SC}/{ds}/{MAIN[ds]}/sc_{base}.yaml']\n" + fx.TINY[KIND[ds]] +
                          f'round = {rounds}\n' + extra)
    out = os.path.join(str(tmp), 'probe.jsonl')
    e = dict(os.environ, **env, PYTHONPATH=REPO + os.pathsep + os.environ.get('PYTHONPATH', ''),
             FEDPRISM_RUN_TAG=f'test_{base}')
    script = os.path.join(REPO, 'tests', 'fedhera_d_probe.py')
    cmd = [sys.executable, script, out] if probe else [sys.executable, os.path.join(REPO, 'main.py')]
    p = subprocess.run(cmd + ['--config_name', conf, '--seed', '0'], cwd=str(tmp), env=e, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    rd = re.findall(r'\[PRISM\] run_dir (\S+)', p.stdout)[-1]
    return _rows(out), _rows(os.path.join(rd, 'rounds.jsonl'))


@pytest.fixture(scope='module')
def plain(tmp_path_factory, env):
    return _run(tmp_path_factory.mktemp('plain'), env, 'fedhera_m2', probe=False)[1]


def test_real_engine_beta0(tmp_path, env, plain):
    probe, rounds = _run(tmp_path, env, 'fedhera_m2', 'fedhera_d_beta = 0.0\n')
    assert probe == [] and all('fedhera_d' not in r for r in rounds)
    assert [r['update_norm'] for r in rounds] == [r['update_norm'] for r in plain]


def _check_d(probe, rounds, plain, agg):
    hooks = [r for r in probe if r.get('hook') is True]
    ends = [r for r in probe if r.get('end_round')]
    assert len(ends) == len(rounds) == 5 and max(r['u_dev'] for r in ends) <= 1e-6
    assert not [r for r in probe if 'hook' in r and r['hook'] is None and r['round'] > 0 and r['expected_modules'] > 0]
    assert {r['round'] for r in hooks} == {1, 2, 3, 4} and all(r['modules'] > 0 for r in hooks)
    assert max(r['rel_dev'] for r in hooks) <= 1e-5 and max(r['untouched_dev'] for r in hooks) == 0.0
    assert all(r['fedhera_agg'] == agg and r['fedhera_d']['beta'] == 0.5 for r in rounds)
    assert rounds[0]['fedhera_d']['bytes_down_extra'] == 0 and all(r['fedhera_d']['bytes_down_extra'] > 0
                                                                   for r in rounds[1:])
    assert [r['bytes_up'] for r in rounds] == [r['bytes_up'] for r in plain]
    assert [r['bytes_down'] for r in rounds] == [r['bytes_down'] for r in plain]


def test_real_engine_d(tmp_path, env, plain):
    probe, rounds = _run(tmp_path, env, 'fedhera_m2', 'fedhera_d_beta = 0.5\n')
    _check_d(probe, rounds, plain, 'fedhera')
    assert rounds[0]['update_norm'] == pytest.approx(plain[0]['update_norm'], rel=1e-6)     # round 0: plain client
    assert [r['update_norm'] for r in rounds[1:]] != pytest.approx([r['update_norm'] for r in plain[1:]], rel=1e-4)


def test_real_engine_d_prism(tmp_path, env, plain):
    probe, rounds = _run(tmp_path, env, 'fedhera_prismagg_m2', 'fedhera_d_beta = 0.5\n')
    _check_d(probe, rounds, plain, 'prism')


@pytest.mark.parametrize('extra', ["heterogeneous_group = ['0', '0', '1']\n",
                                   "heterogeneous_group = ['0', '0', '1']\niid = 1\n"])
def test_headroom_configs_run(tmp_path, env, extra):
    _, rounds = _run(tmp_path, env, 'fedhera_m2', extra, rounds=2, probe=False)
    assert len(rounds) == 2 and set(rounds[1]['ranks_by_tier']) == {'2'}


def _fake_runs(scores, model='L40S', collapse=()):
    runs = {}
    for (a, k), v in scores.items():
        ev = [{'round': t, 'val_acc': v, 'val_stats': {'n_classes_pred': 1 if (a, k) in collapse and t == 5 else 50}}
              for t in range(100)]
        runs[('main', a, k)] = dict(complete=True, n_rounds=100, expected_rounds=100, ev=ev, rounds=[], model=model,
                                    man={'prism': {'prism_eval_isolate_rng': True}})
    return runs


def test_report_rules():
    base = {('fedhera_m2', k): 0.66 for k in range(5)}
    base.update({('fedhera_prismagg_m2', k): 0.67 for k in range(5)})
    w1 = dict(base)
    for a in S.wave1_arms():
        for k in S.WAVE1_SEEDS:
            w1[(a, k)] = 0.66
    w1.update({('fedhera_m2_lr02', k): 0.68 for k in S.WAVE1_SEEDS})                 # FedHera prefers lr 0.02
    w1.update({('fedhera_m2_lr005', k): 0.68 for k in S.WAVE1_SEEDS})                # tie: goes to the earlier (0.005)
    w1.update({('fedhera_prismagg_m2_d05', k): 0.70 for k in S.WAVE1_SEEDS})
    w1.update({('fedhera_prismagg_m2_d075', k): 0.75 for k in S.WAVE1_SEEDS})        # best, but collapses on seed 1
    ch, _, _ = S.wave1_choice(_fake_runs(w1, collapse={('fedhera_prismagg_m2_d075', 1)}), out=lambda x: None)
    assert ch == {'lr_F': 0.005, 'beta_F': 0.0, 'beta_P': 0.5}
    assert S.wave2_arms(ch) == ['fedhera_m2_lr005', 'fedhera_m2_lr005', 'fedhera_prismagg_m2_lr005',
                                'fedhera_prismagg_m2_lr005_d05']
    msgs = []
    assert S.wave1_choice(_fake_runs({k: v for k, v in w1.items() if k != ('fedhera_m2_d05', 2)}),
                          out=msgs.append)[0] is None and any('WITHHELD' in m for m in msgs)
    mixed = _fake_runs(w1)
    mixed[('main', 'fedhera_m2_d05', 0)]['model'] = 'RTX6000'
    assert S.wave1_choice(mixed, out=lambda x: None)[0] is None
    for gain, verdict in ((0.012, 'ADOPT'), (0.008, 'NOT ADOPTED')):
        full = dict(w1)
        full.update({(a, k): 0.66 for a in ['fedhera_m2_lr005', 'fedhera_prismagg_m2_lr005'] for k in S.WAVE2_SEEDS})
        full.update({('fedhera_prismagg_m2_lr005_d05', k): 0.66 + gain for k in S.WAVE2_SEEDS})
        lines = []
        S.report(_fake_runs(full, collapse={('fedhera_prismagg_m2_d075', 1)}), final=True, out=lines.append)
        assert any(verdict in x for x in lines) and not any(('NOT ADOPTED' if verdict == 'ADOPT' else '-> ADOPT') in x
                                                            for x in lines)
    # amendment 2026-12-23 (0047): the margin AND a one-sided paired t-test over the 5 new seeds
    assert S.WAVE2_SEEDS == [15, 16, 17, 18, 19] and not set(S.WAVE2_SEEDS) & set(range(15))
    noisy = dict(w1)
    noisy.update({(a, k): 0.66 for a in ['fedhera_m2_lr005', 'fedhera_prismagg_m2_lr005'] for k in S.WAVE2_SEEDS})
    for diffs, verdict in (([0.03, -0.01, 0.04, -0.005, 0.02], 'NOT ADOPTED'),       # mean +1.5, p ~ 0.13
                           ([0.012, 0.014, 0.011, 0.016, 0.013], '-> ADOPT')):          # mean +1.3, p < 0.001
        noisy.update({('fedhera_prismagg_m2_lr005_d05', k): 0.66 + d for k, d in zip(S.WAVE2_SEEDS, diffs)})
        lines = []
        S.report(_fake_runs(noisy, collapse={('fedhera_prismagg_m2_d075', 1)}), final=True, out=lines.append)
        assert any(verdict in x for x in lines), lines[-4:]
        assert any('one-sided paired t' in x for x in lines)
    from scipy.stats import ttest_rel
    sc = {'a': {k: 0.66 + d for k, d in zip(S.WAVE2_SEEDS, [0.03, -0.01, 0.04, -0.005, 0.02])},
          'b': {k: 0.66 for k in S.WAVE2_SEEDS}}
    t, p = S.paired_t(sc, 'a', 'b', S.WAVE2_SEEDS)
    ref = ttest_rel([sc['a'][k] for k in S.WAVE2_SEEDS], [sc['b'][k] for k in S.WAVE2_SEEDS])
    assert t == pytest.approx(ref.statistic) and p == pytest.approx(ref.pvalue / 2) and 0.05 < p < 0.2
    sub, _ = S.submit_lines(_fake_runs(base), S.wave1_arms(), S.WAVE1_SEEDS)
    assert len(sub) == 15 and all('GPU=L40S SETTING=main' in x and 'PACK=1' in x for x in sub)


def test_hours():
    base = {('fedhera_m2', k): 0.66 for k in range(3)}
    base.update({('fedhera_prismagg_m2', k): 0.67 for k in range(3)})
    runs = _fake_runs(base)
    for (_, a, k), r in runs.items():
        r['rounds'] = [{'times_s': {'round': 36.0 if a == 'fedhera_m2' else 72.0}} for _ in range(100)]   # 1 h / 2 h
    lines = []
    n, jobs, exp, res = S.hours(runs, 'wave2', out=lines.append)                 # wave 1 not complete: the bound
    assert (n, jobs, res) == (20, 10, 70.0) and exp == pytest.approx(5 * 1.0 + 5 * 2.0)
    assert 'bound with 4 distinct arms' in lines[0]
    n, jobs, exp, res = S.hours(runs, 'wave1', out=lines.append)
    assert (n, jobs, res) == (30, 15, 105.0) and exp == pytest.approx(3 * (1 + 1 + 1 + 2 + 2))
    assert S.hours({}, 'wave2', out=lines.append)[2] is None and 'n/a' in lines[-1]
