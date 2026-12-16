"""CP-10d 0021: confirmation settings (fresh seeds, no hold-out, test every round, FedPRISM frozen as S2) and the
pairing of original-engine runs (run_meta.json sidecar written by main.py, logging only).

test_confirmation_configs          fast: every confirmation setting has the 8 arms; hold-out 0 and every-round test;
                                   the prism-engine arms share the fix flags; FedPRISM = the frozen S2 flags;
                                   fedhello_original is the original dispatch; the setting values equal the CP-10
                                   setting they come from.
test_original_runs_pair_in_significance   fast: fake logs; original runs are found, paired by (setting, seed,
                                   device model) and the confirmation keeps only seeds 5-9 (r500: 5-7).
test_confirmation_two_arms_through_main   2 rounds of fedhello_original and FedPRISM at seed 5 through main.py on
                                   the tiny setup; needs FEDPRISM_CAPTURE_WRAPPER or FEDPRISM_SMOKE_MAINPY=1.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from mmengine.config import Config

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'analysis'))
ARMS = ['fedhello_original', 'fedhello_fixed', 'fedhello_fedavgm_m05', 'fedhello_fedavgm_m09', 'fedhera_m1',
        'fedhera_m2', 'fedprism']
SETTINGS = ['main', 'budget_3_6_12', 'k5', 'r500']


def cfg(setting, arm):
    return Config.fromfile(str(REPO / f'config/experiments/fedprism_cp10/{setting}/cp10_{arm}.yaml')).to_dict()


@pytest.mark.parametrize('s', SETTINGS)
def test_confirmation_configs(s):
    c = f'confirm_{s}'
    files = sorted(p.stem for p in (REPO / f'config/experiments/fedprism_cp10/{c}').glob('cp10_*.yaml'))
    assert files == sorted(f'cp10_{a}' for a in ARMS)
    fix = [k for k in cfg(s, 'fedhello') if k.startswith('fix_')] + ['prism_schedule', 'aggregate_head', 'tau',
                                                                     'round', 'num_selected_users', 'local_lr']
    ref = cfg(c, 'fedhello_fixed')
    for a in ARMS:
        x = cfg(c, a)
        assert x['prism_val_holdout'] == 0 and x['prism_eval_schedule'] == 'every'
        for k in ['round', 'num_selected_users', 'heterogeneous_group', 'heterogeneous_group0_lora',
                  'heterogeneous_group1_lora', 'heterogeneous_group2_lora', 'tau', 'local_lr']:
            assert x.get(k) == cfg(s, 'fedhello').get(k), (c, a, k)
        if a != 'fedhello_original':
            assert {k: x.get(k) for k in fix} == {k: ref.get(k) for k in fix}, (c, a)
    o = cfg(c, 'fedhello_original')
    assert (o['method'], o['model_heterogeneity']) == ('ffm_fedavg', 'depthffm_fim')
    fp, frozen = cfg(c, 'fedprism'), cfg('main', 'fedprism')
    keys = ('prism_alloc', 'prism_agg', 'prism_kalman', 'prism_stage2', 'weighting', 'prism_d_mode', 'prism_ess_guard')
    assert {k: fp.get(k) for k in keys} == {k: frozen.get(k) for k in keys} and fp['prism_stage2'] == 's2'
    main_fh = cfg(s, 'fedhello')
    diff = {k for k in set(ref) | set(main_fh) if ref.get(k) != main_fh.get(k)}
    assert diff <= {'prism_val_holdout', 'prism_eval_schedule'}, diff


def _orig(root, setting, seed, accs, model='NVIDIA L40S', rounds=None):
    d = root / f'log/cifar100/vit/ffm_fedavg/experiments/fedprism_cp10/{setting}/' \
               f'cp10_fedhello_original_2026-12-16_10-00-0{seed}_job1_{seed}_seed{seed}'
    d.mkdir(parents=True)
    (d / 'run_meta.json').write_text(json.dumps({'engine': 'original', 'config': {'seed': seed,
                                                 'round': rounds or len(accs)}, 'gpu': model}))
    (d / 'exp_log.txt').write_text(''.join(f't {t}: train_loss = 1.0, norm = 2.0, test_acc = {a:.3f}\n'
                                           for t, a in enumerate(accs)))
    return d


def _prism(root, setting, arm, seed, accs, model='NVIDIA L40S'):
    d = root / f'log/cifar100/vit/fedprism/experiments/fedprism_cp10/{setting}/cp10_{arm}_2026-12-16_10-00-0{seed}' \
               f'/prism_job1_{seed}_seed{seed}'
    d.mkdir(parents=True)
    (d / 'run_manifest.json').write_text(json.dumps({'config': {'seed': seed, 'round': len(accs)}, 'gpu': model,
                                                     'prism': {'prism_eval_isolate_rng': True, 'prism_stage2': 's2',
                                                               'prism_kalman': True}}))
    (d / 'rounds.jsonl').write_text(''.join(json.dumps({'round': t}) + '\n' for t in range(len(accs))))
    (d / 'eval.jsonl').write_text(''.join(json.dumps({'round': t, 'test_acc': a}) + '\n' for t, a in enumerate(accs)))


def test_original_runs_pair_in_significance(tmp_path):
    import significance as S
    from cp10_runs import is_paired, load_runs
    for k in range(10):
        _orig(tmp_path, 'confirm_main', k, [0.40] * 12)
        _prism(tmp_path, 'confirm_main', 'fedprism', k, [0.43 + 0.001 * k] * 12)
        _prism(tmp_path, 'confirm_main', 'fedhello_fixed', k, [0.42] * 12)
    for k in range(5, 10):
        _orig(tmp_path, 'confirm_r500', k, [0.50] * 12, model='NVIDIA RTX PRO 6000 Blackwell' if k == 6 else 'NVIDIA L40S')
        _prism(tmp_path, 'confirm_r500', 'fedprism', k, [0.52] * 12)
    _orig(tmp_path, 'confirm_k5', 5, [0.30] * 8, rounds=12)                 # incomplete
    R = load_runs([tmp_path / 'log'], verbose=False)
    r = R[('confirm_main', 'fedhello_original', 7)]
    assert r['complete'] and is_paired(r) and r['model'] == 'L40S' and abs(r['ev'][-1]['test_acc'] - 0.4) < 1e-12
    assert R[('confirm_main', 'fedprism_s2', 3)]                                # counted as the frozen S2
    assert not R[('confirm_k5', 'fedhello_original', 5)]['complete']
    by = S.by_setting_of(R, S.CONFIRMATION)
    assert {k for _, k in by['confirm_main']} == {5, 6, 7, 8, 9} and {k for _, k in by['confirm_r500']} == {5, 6, 7}
    d, skipped = S.paired(by['confirm_main'], 'fedprism_s2', 'fedhello_original')
    assert sorted(d) == [5, 6, 7, 8, 9] and abs(d[5] - 0.035) < 1e-9
    d, skipped = S.paired(by['confirm_r500'], 'fedprism_s2', 'fedhello_original')
    assert sorted(d) == [5, 7] and 'device models differ' in skipped[6]
    msgs = []
    res = S.report(by, out=msgs.append, confirmation=True)
    rows, _ = res[('fedprism_s2', 'fedhello_original')]
    assert set(rows) == set(S.CONFIRMATION) and rows['confirm_main']['n'] == 5
    assert ('fedprism_s2', 'fedhello_fixed') in res and ('fedprism_s2', 'fedhera_m1') in res
    assert not any(ref == 'fedprism_nokalman' for _, ref in res)


def test_confirmation_withholds_incomplete_family(tmp_path):
    """CP-10d 0025: a comparison whose pairs are not ALL complete (e.g. FedHera arms that arrive later, or a crashed
    run) gets no verdict (WITHHELD); the complete primary family keeps its verdicts."""
    import significance as S
    from cp10_runs import load_runs
    for s, seeds in S.CONFIRMATION.items():
        for k in seeds:
            _orig(tmp_path, s, k, [0.40] * 12)
            _prism(tmp_path, s, 'fedprism', k, [0.45 + 0.002 * k] * 12)
            _prism(tmp_path, s, 'fedhello_fixed', k, [0.42] * 12)
            if not (s == 'confirm_k5' and k == 9):
                _prism(tmp_path, s, 'fedhera_m1', k, [0.41] * 12)
    _prism(tmp_path, 'confirm_main', 'fedhera_m2', 5, [0.41] * 12)
    by = S.by_setting_of(load_runs([tmp_path / 'log'], verbose=False), S.CONFIRMATION)
    msgs = []
    res = S.report(by, out=msgs.append, confirmation=True)
    prim, _ = res[('fedprism_s2', 'fedhello_original')]
    assert all(r['verdict'] == 'SIGNIFICANT' for r in prim.values())
    for ref in ('fedhera_m1', 'fedhera_m2'):
        rows, pooled = res[('fedprism_s2', ref)]
        assert all(r['verdict'] == 'WITHHELD' for r in rows.values()) and pooled['verdict'] == 'WITHHELD'
    assert any('FAMILY INCOMPLETE: 17 of 18' in m for m in msgs)
    assert any('FAMILY INCOMPLETE: 1 of 18' in m for m in msgs)


TINY = "num_users = 10\nnum_selected_users = 4\nbatch_size = 8\nround = 2\n"


@pytest.mark.skipif(not (os.environ.get('FEDPRISM_CAPTURE_WRAPPER') or os.environ.get('FEDPRISM_SMOKE_MAINPY')),
                    reason='needs the offline tiny wrapper or FEDPRISM_SMOKE_MAINPY=1')
def test_confirmation_two_arms_through_main(tmp_path):
    from cp10_runs import load_runs
    wrapper = os.environ.get('FEDPRISM_CAPTURE_WRAPPER')
    cdir = tmp_path / 'experiments/fedprism_cp10/confirm_main'
    cdir.mkdir(parents=True)
    for arm in ('fedhello_original', 'fedprism'):
        conf = cdir / f'cp10_{arm}.py'
        conf.write_text(f"_base_ = ['{REPO}/config/experiments/fedprism_cp10/confirm_main/cp10_{arm}.yaml']\n" + TINY)
        cmd = [sys.executable] + ([wrapper] if wrapper else []) + [str(REPO / 'main.py'), '--config_name', str(conf),
                                                                   '--seed', '5']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', FEDPRISM_RUN_TAG='job9_0_seed5',
                   PYTHONPATH=str(REPO) + os.pathsep + os.environ.get('PYTHONPATH', ''))
        p = subprocess.run(cmd, cwd=str(tmp_path), env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        assert '[PRISM] run_dir ' in p.stdout
    R = load_runs([tmp_path], verbose=False)
    o, f = R[('confirm_main', 'fedhello_original', 5)], R[('confirm_main', 'fedprism_s2', 5)]
    assert o['complete'] and o['n_rounds'] == 2 and str(o['path']).endswith('_job9_0_seed5')
    assert f['complete'] and [e['round'] for e in f['ev'] if e.get('test_acc') is not None] == [0, 1]
    assert o['man']['engine'] == 'original' and o['man']['config']['seed'] == 5


def test_fedhera_resubmit_plan(tmp_path):
    """CP-10d 0025: the FedHera resubmission keeps every group on its submit_confirm.sh model, packs both arms, takes
    TIME from the smoke of that model, and refuses a group whose existing runs are on another model."""
    import fedhera_resubmit as F
    from cp10_runs import load_runs
    sm = {}
    for g, (t0, tl) in {'L40S': (60.0, 30.0), 'RTX6000': (50.0, 20.0)}.items():
        d = tmp_path / f'smoke_{g}'
        for a, f in (('fedhera_m1', 1.0), ('fedhera_m2', 1.5)):
            (d / a).mkdir(parents=True)
            (d / a / 'rounds.jsonl').write_text(''.join(json.dumps({'round': t, 'times_s': {'round': (t0 if t == 0 else tl) * f}})
                                                        + '\n' for t in range(3)))
        sm[g] = F.smoke_times(d)
    _prism(tmp_path, 'confirm_main', 'fedprism', 6, [0.4] * 12, model='NVIDIA L40S')   # plan says RTX6000
    cmds, refused = F.plan(sm, load_runs([tmp_path / 'log'], verbose=False), out=lambda m: None)
    assert len(cmds) == 17 and refused == ["(confirm_main, seed 6): existing runs on ['L40S'], plan says RTX6000"]
    assert 'GPU=L40S SETTING=confirm_main SEED=5 ARMS=fedhera_m1:fedhera_m2 TIME=02:00:00 PACK=1' in cmds[0]
    # main on L40S: m2 (slower) 90 + 99 x 45 s = 1.26 h -> 1.3 x = 1.64 h -> 02:00:00; r500 on RTX: 75 + 499 x 30 s
    assert any(c.startswith('GPU=RTX6000 SETTING=confirm_r500 SEED=5') and 'TIME=06:00:00' in c for c in cmds)
