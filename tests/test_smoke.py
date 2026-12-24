"""Stage C smoke tooling (CP-10d 0034, scripts/stage_c/smoke.py, scripts/sbatch/stage_c_smoke.sbatch): the committed
wrapper configs equal the generator and load as the real configs with 3 rounds; the halves split every dataset across
the two device models; the checker finds real runs made through main.py (fedprism-family engine and the unmodified
original engine) on the tiny offline fixtures and rejects incomplete ones. No mocks."""
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'tests'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_c'))
import smoke  # noqa: E402
import make_configs as mc  # noqa: E402


def smoke_fim_keys(ds):
    return ('fim_prior_epoch', 'fim_every_iter') if ds in smoke.SMOKE_FIM else ()


def test_wrappers_match_generator_and_load():
    assert smoke.write(check=True) == []
    from mmengine.config import Config
    for ds, setting, arm, _ in smoke.plan():
        c = Config.fromfile(os.path.join(REPO, 'config', smoke.config_rel(ds, setting, arm)))
        real = Config.fromfile(os.path.join(REPO, 'config', 'experiments', 'stage_c', ds, setting, f'sc_{arm}.yaml'))
        assert c.round == smoke.SMOKE_ROUNDS
        for k in real.keys():
            if k not in ('round', 'prism_eval_schedule', 'prism_eval_test_every', 'prism_eval_test_last') and \
                    k not in smoke_fim_keys(ds):
                assert c[k] == real[k], (ds, arm, k)
        for k in smoke_fim_keys(ds):   # CP-10d 0051: LEDGAR's smoke runs one FIM pass (round 3)
            assert (c.fim_prior_epoch, c.fim_every_iter) == (1, 2)
        assert (c.get('prism_eval_schedule') == 'sparse' and c.prism_eval_test_last == 1) == (ds in mc.LLM)
        assert 'stage_c_eval_limit' not in c or c.stage_c_eval_limit == real.get('stage_c_eval_limit')


def test_halves_cover_every_arm_and_both_gpus():
    allp = smoke.plan()
    A, B = smoke.plan('A'), smoke.plan('B')
    assert sorted(A + B) == sorted(allp) and not set(A) & set(B)
    main = mc.main_settings()
    assert {(d, a) for d, _, a, _ in allp} == {(d, a) for d in main for a in mc.arms(d)}
    for d in main:
        if d in smoke.PIN_HALF:   # CP-10d 0040: LEDGAR only on the RTX PRO 6000 (half B)
            assert not any(x[0] == d for x in (A if smoke.PIN_HALF[d] == 'B' else B))
            continue
        assert any(x[0] == d for x in A) and any(x[0] == d for x in B)


def test_sbatch_and_submit_scripts():
    for f in ('scripts/sbatch/stage_c_smoke.sbatch', 'scripts/stage_c/submit_smoke.sh'):
        assert subprocess.run(['bash', '-n', os.path.join(REPO, f)]).returncode == 0
    sb = open(os.path.join(REPO, 'scripts/sbatch/stage_c_smoke.sbatch')).read()
    for must in ('--signal=USR1@600', 'conda.sh', 'PYTHONNOUSERSITE=1', 'PYTHONUNBUFFERED=1',
                 'HF_HOME=/projects/sciences/computing/afzya097/hf_cache', 'assert_gpu_model', 'smoke.py write --check',
                 'smoke.py check'):
        assert must in sb, must
    sub = open(os.path.join(REPO, 'scripts/stage_c/submit_smoke.sh')).read()
    assert 'A:L40S' in sub and 'B:RTX6000' in sub


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    import stage_c_fixtures as fx
    return fx.build(tmp_path_factory.mktemp('smoke_fx'))


def _run(tmp, env, ds, arm, tag, rounds=3):
    import stage_c_fixtures as fx
    from test_stage_c import KIND
    fx.install_accuracy(tmp)
    setting = mc.main_settings()[ds]
    rel = smoke.config_rel(ds, setting, arm)
    conf = os.path.join(str(tmp), 'config', rel)
    os.makedirs(os.path.dirname(conf), exist_ok=True)
    real = os.path.join(REPO, 'config', 'experiments', 'stage_c', ds, setting, f'sc_{arm}.yaml')
    with open(conf, 'w') as f:
        f.write(f"_base_ = ['{real}']\n" + fx.TINY[KIND[ds]] + f"round = {rounds}\n" +
                (smoke.LLM_EVAL if ds in mc.LLM else ''))
    e = dict(os.environ, **env, PYTHONPATH=REPO + os.pathsep + os.environ.get('PYTHONPATH', ''), FEDPRISM_RUN_TAG=tag)
    p = subprocess.run([sys.executable, os.path.join(REPO, 'main.py'), '--config_name', rel, '--seed', '0'],
                       cwd=str(tmp), env=e, capture_output=True, text=True)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-4000:])


@pytest.mark.parametrize('ds,arm', [('ledgar', 'fedprism'), ('ledgar', 'fedhello_original'), ('dolly15k', 'fedplora')])
def test_checker_on_real_runs(env, tmp_path, ds, arm):
    if arm == 'fedplora':
        import peft
        from packaging import version
        if version.parse(peft.__version__) < version.parse('0.10.0'):
            arm = 'hetlora'   # Fed-PLoRA needs peft 0.10.0; the LLM evaluation path is the same
    setting = mc.main_settings()[ds]
    _run(tmp_path, env, ds, arm, f'smoke_77_{arm}')
    row = smoke.check_one(ds, setting, arm, f'smoke_77_{arm}', log_root=str(tmp_path / 'log'))
    assert row['ok'] and row['rounds'] == 3, row
    if ds in mc.LLM:   # test only in the last round; that round's time is the measured full round
        assert row['s_round_source'].startswith('last round') and row['s_round_full'] == row['s_per_round'][-1]
    elif arm != 'fedhello_original':
        assert row['s_round_full'] > 0
    # a different tag (another job) is not found; a run with too few rounds fails the check
    assert not smoke.check_one(ds, setting, arm, 'smoke_78_' + arm, log_root=str(tmp_path / 'log'))['ok']
    _run(tmp_path, env, ds, arm, f'smoke_79_{arm}', rounds=2)
    bad = smoke.check_one(ds, setting, arm, f'smoke_79_{arm}', log_root=str(tmp_path / 'log'))
    assert not bad['ok'] and bad['rounds'] == 2
