"""CP-10d 0045: Stage D block S5, amendment 2026-12-23c (docs/STAGE_D.md; docs/ALGORITHM.md section 8).

  fedhera_prismagg_noshrink   the method with prism_stage2 s2b: the closed gate applies the raw mean (full - shrinkage)
  fedhera_agg_renorm_only     FedHera's sum, the weights of each module renormalised over its uploaders (tail kept)
  fedhera_agg_exclude_only    FedHera's sum without tail-only uploads (r_main = 0), weights w_i over S_t unnormalised
  S5 seeds 10-14 for every S5 arm.

test_configs                         each arm differs from its base config only in its flag
test_flags_unit                      the two flags on fake uploads: formulas, and both flags together = PRISM's mean-only
                                     estimate (PrismLayerState, Kalman off, no stage 2) module by module
test_refusals                        the flags are refused with fedhera_agg prism
test_real_engine_flags               main.py on the DomainNet-121 fixture: every server update equals its formula,
                                     recomputed independently (tests/s5_engine_probe.py), as allocated and with
                                     tail-only uploads forced in the probe's allocation (S5_PROBE_FORCE_TAIL=1)
test_real_engine_flags_natural_is_fedhera  the fixture has no tail-only and no skipped module: both arms = FedHera M2
test_real_engine_flags_forced_tail   with tail-only uploads, each flag changes the update and the two differ
test_real_engine_noshrink            every PRISM step of the S2b arm equals the shadow (gate, Kalman, closed -> raw mean),
                                     with the gate both open and closed
test_registry_added_hours            80 runs (90 when the reference is not the winner); make_submit prints the S5 runs and
                                     GPU-hours per arm and what amendment 2026-12-23c added (50 runs)
Flags off: the 0044 test test_fedavgm_momentum0_is_fedhera_loop_bitwise still holds (the statements are unchanged).
"""
import json
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_d'))
from test_cp10d_0044 import _run, env, SC  # noqa: E402,F401  (env: module fixture)

FLAGS = {'fedhera_agg_renorm_only': ('fedhera_agg_renorm', True, False),
         'fedhera_agg_exclude_only': ('fedhera_agg_exclude_tail', False, True)}


def test_configs():
    from mmengine.config import Config
    import registry as R
    for ds in R.S5_DATASETS:
        d = os.path.join(SC, ds, R.MAIN[ds])
        m2 = Config.fromfile(os.path.join(d, 'sc_fedhera_m2.yaml'))
        ref = Config.fromfile(os.path.join(d, 'sc_fedhera_prismagg_m2.yaml'))
        c = Config.fromfile(os.path.join(d, 'sc_fedhera_prismagg_noshrink.yaml'))
        assert {k for k in set(c.keys()) | set(ref.keys()) if c.get(k) != ref.get(k)} == {'prism_stage2'}
        assert c.prism_stage2 == 's2b' and c.prism_kalman is True and c.fedhera_agg == 'prism'
        for arm, (flag, _, _) in FLAGS.items():
            c = Config.fromfile(os.path.join(d, f'sc_{arm}.yaml'))
            assert {k for k in set(c.keys()) | set(m2.keys()) if c.get(k) != m2.get(k)} == {flag} and c[flag] is True
            assert c.fedhera_agg == 'fedhera' and c.get('server_momentum') is None


def _fake(seed):
    g = torch.Generator().manual_seed(seed)
    keys = [(0, 'query'), (0, 'value'), (1, 'query'), (1, 'value')]
    dense = {k: torch.randn(6, 5, generator=g) for k in keys}
    rng = np.random.default_rng(seed)
    deltas = []
    for i in range(6):
        d = {k: torch.randn(6, 5, generator=g) for k in keys if rng.random() < 0.8}     # r_tot > 0: uploaded
        rm = {k: (int(rng.integers(0, 3)) if k in d else 0) for k in keys}              # r_main 0: tail-only
        deltas.append((i, d, rm))
    w = rng.random(6) + 0.1
    return dense, deltas, w / w.sum()


def test_flags_unit():
    from algorithms.engine.ffm_fedhera import fedhera_server_update
    from utils.prism import PrismLayerState
    for seed in range(4):
        dense, deltas, w = _fake(seed)
        n_tail = sum(1 for _, d, rm in deltas for k in d if rm[k] == 0)
        assert n_tail > 0
        out = {}
        for name, (renorm, excl) in {'plain': (False, False), 'renorm': (True, False), 'excl': (False, True),
                                     'both': (True, True)}.items():
            x = {k: v.clone() for k, v in dense.items()}
            fedhera_server_update(x, deltas, w, renorm=renorm, exclude_tail=excl)
            out[name] = {k: (x[k] - dense[k]).double() for k in dense}
        for k in dense:
            up = [(wi, d[k].double()) for wi, (_, d, rm) in zip(w, deltas) if k in d]
            con = [(wi, d[k].double()) for wi, (_, d, rm) in zip(w, deltas) if k in d and rm[k] > 0]
            plain = sum(wi * v for wi, v in up)
            ren = sum(wi / sum(a for a, _ in up) * v for wi, v in up)
            exc = sum(wi * v for wi, v in con) if con else torch.zeros(6, 5, dtype=torch.float64)
            assert torch.allclose(out['plain'][k], plain, atol=1e-6)
            assert torch.allclose(out['renorm'][k], ren, atol=1e-6)
            assert torch.allclose(out['excl'][k], exc, atol=1e-6)
            st = PrismLayerState(kalman=False, stage2=None)        # ALGORITHM.md A5': mean only, as the engine calls it
            D = torch.stack([v.reshape(-1) for _, v in con]) if con else torch.zeros((0, 1), dtype=torch.float64)
            u = st.step(D, np.asarray([a for a, _ in con]) if con else [], np.ones(len(con)),
                        np.zeros(len(con), dtype=int), mode='adaptive', round_=0)
            exp = torch.zeros(6, 5, dtype=torch.float64) if u is None else u.reshape(6, 5)
            assert torch.allclose(out['both'][k], exp, atol=1e-6)


def test_refusals():
    from types import SimpleNamespace
    from algorithms.engine.ffm_fedhera import _fh_cfg
    for flag in ('fedhera_agg_renorm', 'fedhera_agg_exclude_tail'):
        assert _fh_cfg(SimpleNamespace(fedhera_tiers='native', **{flag: True}))[flag] is True
        with pytest.raises(ValueError, match="fedhera_agg 'fedhera' only"):
            _fh_cfg(SimpleNamespace(fedhera_tiers='native', fedhera_agg='prism', **{flag: True}))
    c = _fh_cfg(SimpleNamespace(fedhera_tiers='native'))
    assert c['fedhera_agg_renorm'] is False and c['fedhera_agg_exclude_tail'] is False


@pytest.fixture(scope='module')
def flag_runs(tmp_path_factory, env):
    """Each flag arm and FedHera M2, as the fixture allocates (natural) and with tail-only uploads forced (forced)."""
    out = {}
    for arm in list(FLAGS) + ['fedhera_m2']:
        out[(arm, 'natural')] = _run(tmp_path_factory.mktemp(arm), env, arm)
        out[(arm, 'forced')] = _run(tmp_path_factory.mktemp(arm + '_f'), env, arm,
                                    extra_env={'S5_PROBE_FORCE_TAIL': '1'})
    return out


def _srv(run):
    return [r for r in run[0] if r.get('server_update')]


@pytest.mark.parametrize('kind', ['natural', 'forced'])
@pytest.mark.parametrize('arm', sorted(FLAGS))
def test_real_engine_flags(flag_runs, arm, kind):
    probe, rounds = flag_runs[(arm, kind)]
    _, renorm, excl = FLAGS[arm]
    srv = _srv(flag_runs[(arm, kind)])
    assert len(srv) == len(rounds) == 6 and len(srv) == len(probe)
    assert all((r['renorm'], r['exclude_tail'], r['momentum']) == (renorm, excl, 0.0) for r in srv)
    assert all(r['rel_dev'] <= 1e-6 for r in srv), srv
    assert [r['update_norm'] for r in rounds] == pytest.approx([r['update_norm'] for r in srv], rel=1e-4, abs=1e-7)


def test_real_engine_flags_natural_is_fedhera(flag_runs):
    """On the fixture every client trains (r_main > 0) and uploads every module, so both flags change nothing: the
    arms equal FedHera M2 round by round. The same holds in a real run whenever modules_trained equals the number of
    modules for every client (rounds.jsonl ranks_by_tier) and no module is skipped."""
    base = _srv(flag_runs[('fedhera_m2', 'natural')])
    assert all(r['tail_only_uploads'] == 0 and r['missing_uploads'] == 0 for r in base)
    for a in FLAGS:
        assert [r['update_norm'] for r in _srv(flag_runs[(a, 'natural')])] == pytest.approx(
            [r['update_norm'] for r in base], rel=1e-6)


def test_real_engine_flags_forced_tail(flag_runs):
    """With tail-only and skipped uploads forced, each flag changes the update, and the two differ from each other.
    renorm acts only where some client does not upload module k (r_tot = 0); exclude_tail only where r_main = 0."""
    base = _srv(flag_runs[('fedhera_m2', 'forced')])
    assert all(r['rel_dev'] <= 1e-6 for r in base) and sum(r['tail_only_uploads'] for r in base) > 0
    assert sum(r['missing_uploads'] for r in base) > 0
    norms = {a: [r['update_norm'] for r in _srv(flag_runs[(a, 'forced')])] for a in list(FLAGS) + ['fedhera_m2']}
    for a in FLAGS:
        assert norms[a][0] == pytest.approx(norms['fedhera_m2'][0], rel=1e-5)     # round 0: plain LoRA, no tail
        assert norms[a] != pytest.approx(norms['fedhera_m2'], rel=1e-4)
    assert norms['fedhera_agg_renorm_only'] != pytest.approx(norms['fedhera_agg_exclude_only'], rel=1e-4)


def test_real_engine_noshrink(tmp_path, env):
    probe, rounds = _run(tmp_path, env, 'fedhera_prismagg_noshrink', rounds=14)
    steps = [r for r in probe if not r.get('server_update')]
    assert steps and all((r['kalman'], r['stage2']) == (True, 's2b') for r in steps)
    near = [r for r in steps if r['gate_margin'] is not None and r['gate_margin'] < 1e-3]   # table band (ALGORITHM 6)
    bad = [r for r in steps if r['rel_dev'] > 1e-6 and r not in near]
    assert not bad, bad[:3]
    assert any(r['gate_open'] for r in steps) and any(not r['gate_open'] and r['C'] >= 2 and r['kf_init']
                                                     for r in steps)
    for t, row in enumerate(rounds):
        tot = float(np.sqrt(sum(r['applied_norm'] ** 2 for r in steps if r['round'] == t)))
        assert row['update_norm'] == pytest.approx(tot, rel=1e-4, abs=1e-7), t


def test_registry_added_hours():
    import plan as P
    import registry as R
    import make_submit as MS
    s5 = [j for j in R.jobs('fedhera_prismagg_m2', blocks=('P', 'S5')) if j['block'] == 'S5']
    assert len(s5) == 80 and {j['seed'] for j in s5} == set(range(10, 15))
    assert {R.timing_arm(a) for a in FLAGS} == {'fedhera_m2'}
    assert R.timing_arm('fedhera_prismagg_noshrink') == 'fedhera_prismagg_m2'
    blocks = ('P', 'S1', 'S2', 'S3', 'S5')
    meas = {}
    for j in R.jobs('fedhera_prismagg_m2', check=False, blocks=blocks):
        for g in P.GPUS:
            meas[(j['setting_key'], R.timing_arm(j['arm']), g)] = (10.0, 't')
    only = [j for j in P.build('fedhera_prismagg_m2', meas, blocks=blocks) if j['blocks'] == ['S5']]
    lines = []
    MS.s5_report(only, False, out=lines.append)
    assert '80 runs' in lines[0]
    arm_lines = [x for x in lines if x.startswith('  S5 arm ')]
    assert len(arm_lines) == 8 and all(': 10 runs,' in x for x in arm_lines)
    added = [x for x in lines if x.startswith('  S5 added by amendment 2026-12-23c')]
    assert len(added) == 1 and ': 50 runs, expected ' in added[0]
