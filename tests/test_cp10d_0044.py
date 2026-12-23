"""CP-10d 0044: Stage D block S5, the pre-registered ablations of the method on the FedHera client side
(docs/STAGE_D.md, amendment 2026-12-23b; docs/ALGORITHM.md section 8).

test_s5_configs                    the three arm configs differ from sc_fedhera_prismagg_m2.yaml only in their PRISM flags
test_s5_real_engine_formulas       main.py on the DomainNet-121 fixture (real ffm_fedhera, real ViT fixture, real configs):
                                   every server step of every module equals its section-8 formula, recomputed from the
                                   step's inputs by an independent shadow (tests/s5_engine_probe.py); the engine adds
                                   exactly that update to Delta W (rounds.jsonl update_norm); the method (S2) differs.
test_s5_negative_control           a wrong Q rate in the shadow is detected (the check is not vacuous)
test_s5_section8_formulas_reused   test_algorithm_doc.test_ablation_points on the engine's server branch
test_s5_registry_hours_devices     80 runs (90 when the reference is not the winner; 0045), opt-in, own jobs on the device
                                   model of the method's group, timed by the reference, printed separately
test_s5_stats_families             one WITHHELD-until-complete family per ablation arm
test_record_b4_same_day_suffix     record_b4 --amend accepts 2026-12-23b and refuses an absent heading
test_fedavgm_*                     the momentum controls (A1m): configs differ from sc_fedhera_m2.yaml only in
                                   server_momentum / server_lr; momentum 0 is FedHera's loop bit for bit (the code path
                                   of every existing FedHera arm); FedAvgM on the real engine path equals b = m b + s,
                                   Delta W += lr b recomputed independently; refused with fedhera_agg prism.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_c'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_d'))
SC = os.path.join(REPO, 'config', 'experiments', 'stage_c')
ARMS = {'fedhera_prismagg_meanonly': (False, None), 'fedhera_prismagg_s1only': (False, 's1'),
        'fedhera_prismagg_nogate': (True, None)}
FEDAVGM = {'fedhera_m2_fedavgm': (0.5, 1.0), 'fedhera_m2_fedavgm_m09': (0.9, 0.1)}
# CP-10d 0045 (amendment 2026-12-23c): three more S5 arms (tests/test_cp10d_0045.py) and seeds 10-14
NEW_0045 = {'fedhera_prismagg_noshrink', 'fedhera_agg_renorm_only', 'fedhera_agg_exclude_only'}
ALL_S5 = set(ARMS) | set(FEDAVGM) | NEW_0045


def test_s5_configs():
    from mmengine.config import Config
    import registry as R
    mc = R.mc   # scripts/stage_c/make_configs.py (scripts/stage_d has a module of the same name)
    assert set(mc.S5_ARMS) == ALL_S5 and mc.S5_DATASETS == ('cifar100', 'domainnet121')
    for ds in mc.S5_DATASETS:
        d = os.path.join(SC, ds, mc.main_settings()[ds])
        ref = Config.fromfile(os.path.join(d, 'sc_fedhera_prismagg_m2.yaml'))
        assert (ref.method, ref.fedhera_tiers, ref.fedhera_agg, ref.prism_kalman, ref.prism_stage2) == \
            ('fedhera', 'native', 'prism', True, 's2')
        for arm, (kal, st2) in ARMS.items():
            c = Config.fromfile(os.path.join(d, f'sc_{arm}.yaml'))
            assert (c.prism_kalman, c.prism_stage2) == (kal, st2)
            diff = {k for k in set(c.keys()) | set(ref.keys()) if c.get(k) != ref.get(k)}
            assert diff <= {'prism_kalman', 'prism_stage2'} and diff, (arm, diff)
        m2 = Config.fromfile(os.path.join(d, 'sc_fedhera_m2.yaml'))
        assert (m2.method, m2.fedhera_tiers, m2.fedhera_agg, m2.get('server_momentum')) == ('fedhera', 'native', 'fedhera',
                                                                                          None)
        for arm, (mom, lr) in FEDAVGM.items():
            c = Config.fromfile(os.path.join(d, f'sc_{arm}.yaml'))
            assert (c.server_momentum, c.server_lr) == (mom, lr)
            diff = {k for k in set(c.keys()) | set(m2.keys()) if c.get(k) != m2.get(k)}
            assert diff == {'server_momentum', 'server_lr'}, (arm, diff)


def _rows(p):
    return [json.loads(x) for x in open(p) if x.strip()]


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    import stage_c_fixtures as fx
    return fx.build(str(tmp_path_factory.mktemp('fx')))


def _run(tmp, env, arm, rounds=6, extra_env=None):
    import stage_c_fixtures as fx
    from test_stage_c import KIND, MAIN
    ds = 'domainnet121'
    fx.install_accuracy(tmp)
    conf = os.path.join(str(tmp), 'experiments', 'stage_c', ds, MAIN[ds], f'sc_{arm}.py')
    os.makedirs(os.path.dirname(conf), exist_ok=True)
    open(conf, 'w').write(f"_base_ = ['{SC}/{ds}/{MAIN[ds]}/sc_{arm}.yaml']\n" + fx.TINY[KIND[ds]] + f'round = {rounds}\n')
    probe = os.path.join(str(tmp), 'probe.jsonl')
    e = dict(os.environ, **env, PYTHONPATH=REPO + os.pathsep + os.environ.get('PYTHONPATH', ''),
             FEDPRISM_RUN_TAG=f'test_{arm}', **(extra_env or {}))
    p = subprocess.run([sys.executable, os.path.join(REPO, 'tests', 's5_engine_probe.py'), probe, '--config_name', conf,
                        '--seed', '0'], cwd=str(tmp), env=e, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    import re
    rd = re.findall(r'\[PRISM\] run_dir (\S+)', p.stdout)[-1]
    return _rows(probe), _rows(os.path.join(rd, 'rounds.jsonl'))


@pytest.mark.parametrize('arm', sorted(ARMS))
def test_s5_real_engine_formulas(tmp_path, env, arm):
    probe, rounds = _run(tmp_path, env, arm)
    kal, st2 = ARMS[arm]
    probe = [r for r in probe if not r.get('server_update')]
    assert probe and all((r['kalman'], r['stage2'], r['mode']) == (kal, st2, 'adaptive') for r in probe)
    bad = [r for r in probe if not r['rel_dev'] <= 1e-6]
    assert not bad, bad[:3]
    assert all(r['cos_hist'] == 0 and not r['gate'] for r in probe)          # no S2 gate in any S5 arm
    assert any(r['C'] >= 2 for r in probe) and any(r['round'] >= 2 for r in probe)
    if kal:
        assert any(r['kf_init'] and r['round'] >= 1 and r['C'] >= 1 for r in probe)   # Kalman steps were checked
    for t, row in enumerate(rounds):                                          # the engine applies exactly that update
        tot = float(np.sqrt(sum(r['applied_norm'] ** 2 for r in probe if r['round'] == t)))
        assert row['update_norm'] == pytest.approx(tot, rel=1e-4, abs=1e-7), t


def test_s5_negative_control(tmp_path, env):
    """The shadow with a wrong Q rate (0.06 instead of 0.05) is caught on the no-gate arm."""
    probe, _ = _run(tmp_path, env, 'fedhera_prismagg_nogate', extra_env={'S5_PROBE_RHO': '0.06'})
    assert max(r['rel_dev'] for r in probe if not r.get('server_update')) > 1e-3


def test_s5_method_differs(tmp_path, env):
    """The same fixture with the method's own flags (S2): runs, and its updates differ from the mean-only arm."""
    import stage_c_fixtures as fx  # noqa: F401
    from test_stage_c import run_main
    p, rd = run_main(tmp_path / 'm2', env, 'domainnet121', 'fedhera_prismagg_m2', extra='round = 6\n')
    assert p.returncode == 0, p.stderr[-2000:]
    m2 = [json.loads(x) for x in open(os.path.join(rd, 'rounds.jsonl')) if x.strip()]
    _, mean = _run(tmp_path / 'mean', env, 'fedhera_prismagg_meanonly')
    assert [r['bytes_up'] for r in m2] == [r['bytes_up'] for r in mean]       # client side identical
    assert [r['update_norm'] for r in m2] != pytest.approx([r['update_norm'] for r in mean], rel=1e-3)


def test_s5_section8_formulas_reused():
    import test_algorithm_doc as T
    T.test_ablation_points()


def _meas(winner, blocks):
    import plan as P
    import registry as R
    meas = {}
    for j in R.jobs(winner, check=False, blocks=blocks):
        for g in P.GPUS:
            meas[(j['setting_key'], R.timing_arm(j['arm']), g)] = (10.0, 't')
    return meas


def test_s5_registry_hours_devices():
    import plan as P
    import registry as R
    from mmengine.config import Config
    s5 = R.jobs('fedhera_prismagg_m2', blocks=('P', 'S5'))
    s5 = [j for j in s5 if j['block'] == 'S5']
    assert len(s5) == 80 and {j['seed'] for j in s5} == {10, 11, 12, 13, 14}
    assert {j['arm'] for j in s5} == ALL_S5 and {j['dataset'] for j in s5} == {'cifar100',
                                                                                                'domainnet121'}
    for j in s5:
        c = Config.fromfile(os.path.join(REPO, 'config', j['config']))
        assert c.fedhera_tiers == 'native' and c.method == 'fedhera'
        if j['arm'] in NEW_0045:
            continue
        if j['arm'] in ARMS:
            assert (c.prism_kalman, c.prism_stage2) == ARMS[j['arm']] and R.timing_arm(j['arm']) == 'fedhera_prismagg_m2'
        else:
            assert (c.server_momentum, c.server_lr) == FEDAVGM[j['arm']] and R.timing_arm(j['arm']) == 'fedhera_m2'
        assert j['setting_key'] == f"{j['dataset']}/{R.MAIN[j['dataset']]}"
    other = [j for j in R.jobs('fedprism', blocks=('P', 'S5')) if j['block'] == 'S5']
    assert len(other) == 90 and sum(j['arm'] == 'fedhera_prismagg_m2' for j in other) == 10   # reference run by S5
    for w in ('fedhera_prismagg_m2', 'fedprism'):
        assert not [j for j in R.jobs(w, check=False) if j['block'] == 'S5']               # opt-in
    allb = ('P', 'S1', 'S2', 'S3', 'S5')
    meas = _meas('fedhera_prismagg_m2', allb)
    base = P.build('fedhera_prismagg_m2', meas)
    both = P.build('fedhera_prismagg_m2', meas, blocks=allb)
    strip = lambda js: sorted((j['setting_key'], j['seed'], j['gpu'], tuple(j['arms'])) for j in js)  # noqa: E731
    assert strip([j for j in both if j['blocks'] != ['S5']]) == strip(base)      # S5 changes nothing else
    only = [j for j in both if j['blocks'] == ['S5']]
    assert sum(len(j['runs']) for j in only) == 80
    dev = {(j['setting_key'], j['seed']): j['gpu'] for j in base if 'fedhera_prismagg_m2' in j['arms']}
    dev_fh = {(j['setting_key'], j['seed']): j['gpu'] for j in base if 'fedhera_m2' in j['arms']}
    assert all(dev[(j['setting_key'], j['seed'])] == j['gpu'] == dev_fh[(j['setting_key'], j['seed'])]
               for j in only)                         # the device model of the PRISM and FedHera arms of the group
    assert all(src.startswith(f'base arm {R.timing_arm(a)}') for j in only for a, src in zip(j['arms'], j['sources']))
    import make_submit as MS
    lines = []
    MS.s5_report(only, False, out=lines.append)
    assert lines[0].startswith('block S5 (ablations of the method, FedHera client side, opt-in; NOT included: '
                               '--include-s5): ') and '80 runs' in lines[0]
    assert MS.CUT_ORDER[0] == 'S5'


def test_s5_stats_families():
    import stats as ST
    fams = [f for f in ST.families('fedhera_prismagg_m2') if f[0] == 'SECONDARY S5']
    assert sorted(f[3][0][1] for f in fams) == sorted(ALL_S5)
    for f in fams:
        assert f[2] == 'fedhera_prismagg_m2' and [m[0].split('/')[0] for m in f[3]] == ['cifar100', 'domainnet121']
        out, complete, have, want = ST.family_rows({}, f[2], f[3])
        assert not complete and want == 10 and all(r['verdict'] == 'WITHHELD' for r in out)


def test_record_b4_same_day_suffix(tmp_path):
    import record_b4 as RB
    import registry as R
    rec = tmp_path / 'rec.json'
    base = json.load(open(R.B4_RECORD))
    json.dump(base, open(rec, 'w'))
    assert RB.amend(str(rec), '2026-12-23x') == 2                  # no such heading
    assert RB.amend(str(rec), '2026-12-23bb') == 2                 # malformed
    assert '## Amendment 2026-12-23b\n' in open(os.path.join(REPO, 'docs', 'STAGE_D.md')).read()
    if any(a['date'] == '2026-12-23b' for a in base.get('amendments', [])):
        assert RB.amend(str(rec), '2026-12-23b') == 2              # already recorded
    else:
        assert RB.amend(str(rec), '2026-12-23b') == 0
        r = json.load(open(rec))
        assert r['amendments'][-1]['date'] == '2026-12-23b' and r['winner'] == base['winner']


# ------------------------------------------------------------------ the momentum controls (A1m)
OLD_LOOP = """            for wi, (_, d, _) in zip(w, deltas):
                for k, v in d.items():
                    dense[k] = dense[k] + float(wi) * v
"""


def _fake(seed=0, n=4):
    import torch
    g = torch.Generator().manual_seed(seed)
    keys = [(0, 'query'), (0, 'value'), (1, 'query')]
    dense = {k: torch.randn(5, 4, generator=g) for k in keys}
    deltas = [(i, {k: torch.randn(5, 4, generator=g) for k in keys if (i + hash(k[1])) % 3 or k[0] == 0}, {})
              for i in range(n)]
    w = np.random.default_rng(seed).random(n)
    return dense, deltas, w / w.sum()


def test_fedavgm_momentum0_is_fedhera_loop_bitwise():
    import textwrap
    import torch
    from algorithms.engine.ffm_fedhera import fedhera_server_update
    src = open(os.path.join(REPO, 'algorithms', 'engine', 'ffm_fedhera.py')).read()
    for seed in range(3):
        a, deltas, w = _fake(seed)
        b = {k: v.clone() for k, v in a.items()}
        dense = b
        import textwrap
        exec(compile(textwrap.dedent(OLD_LOOP), 'old', 'exec'),
             dict(zip=zip, float=float, w=w, deltas=deltas, dense=dense))
        fedhera_server_update(a, deltas, w)
        assert all(torch.equal(a[k], b[k]) for k in a)
    assert textwrap.indent(textwrap.dedent(OLD_LOOP), '        ') in src     # momentum 0: the same statements
    assert ("fedhera_server_update(dense, deltas, w, fcfg['server_momentum'], fcfg['server_lr'], momentum_buf,\n"
            "                                  renorm=fcfg['fedhera_agg_renorm'], exclude_tail=fcfg['fedhera_agg_exclude_tail'])"
            ) in src                                                     # CP-10d 0045: two flags, default off
    assert "    if momentum <= 0 and not renorm and not exclude_tail:\n" in src


def test_fedavgm_formula_unit():
    import torch
    from algorithms.engine.ffm_fedhera import fedhera_server_update
    dense, _, _ = _fake(0)
    start = {k: v.clone() for k, v in dense.items()}
    buf, b_exp = {}, {}
    total = {k: torch.zeros_like(v) for k, v in dense.items()}
    for t in range(4):
        _, deltas, w = _fake(t + 10)
        s_ = {k: torch.zeros_like(v) for k, v in dense.items()}
        for wi, (_, d, _) in zip(w, deltas):
            for k, v in d.items():
                s_[k] += float(wi) * v
        for k in s_:
            b_exp[k] = 0.9 * b_exp[k] + s_[k] if k in b_exp else s_[k]
            total[k] += 0.1 * b_exp[k]
        fedhera_server_update(dense, deltas, w, 0.9, 0.1, buf)
    assert all(torch.allclose(dense[k], start[k] + total[k], atol=1e-6) for k in dense)


def test_fedavgm_refusals():
    from types import SimpleNamespace
    from algorithms.engine.ffm_fedhera import _fh_cfg
    base = dict(fedhera_tiers='native')
    assert _fh_cfg(SimpleNamespace(**base))['server_momentum'] == 0.0
    assert _fh_cfg(SimpleNamespace(**base))['server_lr'] == 1.0
    assert _fh_cfg(SimpleNamespace(**base, server_momentum=0.5, server_lr=1.0))['server_momentum'] == 0.5
    with pytest.raises(ValueError, match='fedhera_agg'):
        _fh_cfg(SimpleNamespace(**base, fedhera_agg='prism', server_momentum=0.5))
    with pytest.raises(ValueError, match='without server_momentum'):
        _fh_cfg(SimpleNamespace(**base, server_lr=0.5))
    with pytest.raises(ValueError, match=r'\[0, 1\)'):
        _fh_cfg(SimpleNamespace(**base, server_momentum=1.0))


@pytest.mark.parametrize('arm', sorted(FEDAVGM))
def test_fedavgm_real_engine(tmp_path, env, arm):
    probe, rounds = _run(tmp_path, env, arm)
    srv = [r for r in probe if r.get('server_update')]
    mom, lr = FEDAVGM[arm]
    assert len(srv) == len(rounds) == 6 and all((r['momentum'], r['server_lr']) == (mom, lr) for r in srv)
    assert all(r['rel_dev'] <= 1e-6 for r in srv), srv
    assert not [r for r in probe if not r.get('server_update')]                 # no PRISM state in these arms
    assert [r['update_norm'] for r in rounds] == pytest.approx([r['update_norm'] for r in srv], rel=1e-4, abs=1e-7)
