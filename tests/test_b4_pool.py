"""CP-10d 0037: the B4 full pool (submit file, pre-registered check), the loader's preference for complete runs, and
the listing / deletion of INCOMPLETE Stage D run folders. Run folders are written in the engine's own file formats
(run_manifest.json, rounds.jsonl, eval.jsonl), as tests/test_cp10_runs.py does; no mocks."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'analysis'))
sys.path.insert(0, str(REPO / 'scripts' / 'stage_d'))
from cp10_runs import load_runs  # noqa: E402
import b4_pool_submit as BP  # noqa: E402
import prism_r_report as PR  # noqa: E402
import incomplete_runs as IR  # noqa: E402

PY = sys.executable
GPUS = {'L40S': 'NVIDIA L40S', 'RTX6000': 'NVIDIA RTX PRO 6000 Blackwell Server Edition'}


def cp10_run(root, setting, arm, seed, n, expected, vals=None, gpu='L40S', tag=None, collapse_at=None,
             paired=True, start='2026-12-10T12:00:00', prism=None):
    """One CP-10 tree run folder, n of `expected` rounds logged."""
    tag = tag or f'job_{arm}_{seed}'
    d = (root / 'log/cifar100/m/fedprism/experiments/fedprism_cp10' / setting /
         f'cp10_{arm}_2026-12-10_12-00-{seed:02d}' / f'prism_{tag}')
    d.mkdir(parents=True)
    p = dict(prism or {})
    if paired:
        p['prism_eval_isolate_rng'] = True
    (d / 'run_manifest.json').write_text(json.dumps({'config': {'seed': seed, 'round': expected}, 'gpu': GPUS[gpu],
                                                     'prism': p, 'slurm_job_id': '1', 'start_time': start}))
    (d / 'rounds.jsonl').write_text(''.join(json.dumps({'round': t, 'times_s': {'round': 1.0}}) + '\n'
                                            for t in range(n)))
    vals = vals if vals is not None else [0.5] * n
    (d / 'eval.jsonl').write_text(''.join(json.dumps({
        'round': t, 'val_acc': v, 'val_stats': {'n_classes_pred': 1 if t == collapse_at else 50}}) + '\n'
        for t, v in enumerate(vals[:n])))
    return d


# ------------------------------------------------------------------ the B4 pool submit file
def test_b4_pool_submit_lines(tmp_path):
    cp10_run(tmp_path, 'main', 'fedhera_m2', 0, 100, 100, gpu='RTX6000')
    cp10_run(tmp_path, 'main', 'fedhera_prismagg_m2', 0, 100, 100, gpu='RTX6000')     # main/0: complete -> no line
    cp10_run(tmp_path, 'main', 'fedhera_m2', 1, 100, 100, gpu='RTX6000')              # main/1: prismagg missing
    cp10_run(tmp_path, 'budget_3_6_12', 'fedhera_m2', 0, 40, 100, gpu='L40S')         # incomplete -> re-run
    cp10_run(tmp_path, 'budget_3_6_12', 'fedhera_prismagg_m2', 1, 100, 100, gpu='L40S', paired=False)  # not paired
    runs = load_runs([tmp_path / 'log'], verbose=False)
    lines, notes = BP.plan(runs)
    assert len(lines) == 14                                         # 3 settings x 5 seeds, main/0 done
    for x in lines:
        assert x.startswith('bash scripts/sbatch/submit_cp10.sh GPU=') and x.endswith(' TIME=07:00:00 PACK=1')
    by = {(x.split()[3], x.split()[4]): x for x in lines}
    assert ('SETTING=main', 'SEED=0') not in by
    assert 'GPU=RTX6000' in by[('SETTING=main', 'SEED=1')] and 'ARMS=fedhera_prismagg_m2 ' in by[('SETTING=main',
                                                                                                    'SEED=1')]
    assert 'GPU=L40S' in by[('SETTING=budget_3_6_12', 'SEED=0')]
    assert 'ARMS=fedhera_m2:fedhera_prismagg_m2 ' in by[('SETTING=budget_3_6_12', 'SEED=0')]
    assert 'ARMS=fedhera_m2:fedhera_prismagg_m2 ' in by[('SETTING=budget_3_6_12', 'SEED=1')]   # not paired: re-run
    for k in range(5):                                              # k5 also gets FedPRISM r16
        assert 'ARMS=fedprism:fedhera_m2:fedhera_prismagg_m2 ' in by[('SETTING=k5', f'SEED={k}')]
    assert any('INCOMPLETE' in n for n in notes) and any('NOT PAIRED' in n for n in notes)
    # groups with no runs alternate the two models
    fresh = [x.split()[2] for (s, k), x in by.items() if s == 'SETTING=k5']
    assert set(fresh) == {'GPU=L40S', 'GPU=RTX6000'}
    # a group whose runs are on two models is an error, never a guess
    cp10_run(tmp_path, 'main', 'fedhera_m2', 2, 100, 100, gpu='L40S')
    cp10_run(tmp_path, 'main', 'fedhera_prismagg_m2', 2, 30, 100, gpu='RTX6000')
    with pytest.raises(SystemExit):
        BP.plan(load_runs([tmp_path / 'log'], verbose=False))


def test_b4_pool_submit_cli(tmp_path):
    out = tmp_path / 'submit_b4_pool.sh'
    p = subprocess.run([PY, str(REPO / 'scripts/analysis/b4_pool_submit.py'), str(tmp_path), '--out', str(out)],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    lines = out.read_text().splitlines()
    assert len(lines) == 15 and all(x.startswith('bash scripts/sbatch/submit_cp10.sh ') for x in lines)
    assert subprocess.run(['bash', '-n', str(out)]).returncode == 0


def test_submit_cp10_key_value_args():
    f = REPO / 'scripts/sbatch/submit_cp10.sh'
    assert subprocess.run(['bash', '-n', str(f)]).returncode == 0
    txt = f.read_text()
    for k in ('GPU', 'SETTING', 'SEED', 'ARMS', 'TIME', 'PACK'):
        assert k in txt
    assert (REPO / 'config/experiments/fedprism_cp10/k5/cp10_fedhera_prismagg_m2.yaml').is_file()
    from mmengine.config import Config
    d = REPO / 'config/experiments/fedprism_cp10'
    a = Config.fromfile(str(d / 'k5/cp10_fedhera_prismagg_m2.yaml')).to_dict()
    b = Config.fromfile(str(d / 'k5/cp10_fedhera_m2.yaml')).to_dict()
    m = Config.fromfile(str(d / 'main/cp10_fedhera_prismagg_m2.yaml')).to_dict()
    mb = Config.fromfile(str(d / 'main/cp10_fedhera_m2.yaml')).to_dict()
    # in k5 the prismagg arm differs from M2 exactly as it does in main
    assert {k for k in a if a[k] != b.get(k)} == {k for k in m if m[k] != mb.get(k)}


# ------------------------------------------------------------------ the pre-registered full-pool check
def _pool(root, gain=0.01, collapse=False, drop=None, incomplete=None, n=12):
    for s in PR.FULL_SETTINGS:
        for k in PR.FULL_SEEDS:
            base = 0.5 + 0.01 * k
            for arm, v in (('fedhera_m2', base), ('fedhera_prismagg_m2', base + gain)):
                if drop == (s, arm, k):
                    continue
                c = 5 if (collapse and arm == 'fedhera_prismagg_m2' and (s, k) == ('k5', 2)) else None
                m = n - 3 if incomplete == (s, arm, k) else n
                cp10_run(root, s, arm, k, m, n, vals=[v] * n, collapse_at=c, gpu='L40S' if k % 2 else 'RTX6000')
    return load_runs([root / 'log'], verbose=False)


def test_b4_full_pool_verdicts(tmp_path):
    out = []
    r = PR.b4_full_pool(_pool(tmp_path / 'a'), n_rounds=12, out=out.append)
    assert (r['verdict'], r['winner']) == ('STANDS', 'fedhera_prismagg_m2') and r['gain'] == pytest.approx(0.01)
    assert r['pooled']['fedprism_r16'] is None                      # reported only, never required
    r = PR.b4_full_pool(_pool(tmp_path / 'b', gain=-0.002), n_rounds=12, out=out.append)
    assert (r['verdict'], r['winner']) == ('REVERTS', 'fedprism')
    r = PR.b4_full_pool(_pool(tmp_path / 'c', gain=0.05, collapse=True), n_rounds=12, out=out.append)
    assert (r['verdict'], r['winner']) == ('REVERTS', 'fedprism') and r['collapse_fedhera_prismagg_m2']
    r = PR.b4_full_pool(_pool(tmp_path / 'd', drop=('k5', 'fedhera_m2', 4)), n_rounds=12, out=out.append)
    assert r['verdict'] == 'WITHHELD' and r['winner'] is None and 'MISSING k5/fedhera_m2/seed 4' in r['problems']
    r = PR.b4_full_pool(_pool(tmp_path / 'e', incomplete=('main', 'fedhera_prismagg_m2', 0)), n_rounds=12,
                        out=out.append)
    assert r['verdict'] == 'WITHHELD' and 'INCOMPLETE main/fedhera_prismagg_m2/seed 0' in r['problems']


def test_b4_full_pool_cli_and_finalize_input(tmp_path):
    _pool(tmp_path, n=100)
    js = tmp_path / 'b4_full_pool.json'
    p = subprocess.run([PY, str(REPO / 'scripts/analysis/prism_r_report.py'), str(tmp_path / 'log'), '--b4-full-pool',
                        '--json', str(js)], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    res = json.loads(js.read_text())
    assert res['verdict'] == 'STANDS' and res['winner'] == 'fedhera_prismagg_m2' and 'STANDS' in p.stdout
    p = subprocess.run([PY, str(REPO / 'scripts/analysis/prism_r_report.py'), str(tmp_path / 'nothing'),
                        '--b4-full-pool', '--json', str(js)], capture_output=True, text=True)
    assert p.returncode == 2 and json.loads(js.read_text())['verdict'] == 'WITHHELD'


def test_cancelled_rerun_never_shadows_complete_run(tmp_path):
    cp10_run(tmp_path, 'main', 'fedhera_m2', 0, 100, 100, tag='a', start='2026-12-10T12:00:00')
    cp10_run(tmp_path, 'main', 'fedhera_m2', 0, 7, 100, tag='b', start='2026-12-20T12:00:00')   # later, cancelled
    r = load_runs([tmp_path / 'log'], verbose=False)[('main', 'fedhera_m2', 0)]
    assert r['complete'] and r['path'].name == 'prism_a'
    cp10_run(tmp_path, 'main', 'fedhera_m2', 1, 100, 100, tag='c', start='2026-12-10T12:00:00')
    cp10_run(tmp_path, 'main', 'fedhera_m2', 1, 100, 100, tag='d', start='2026-12-20T12:00:00')
    assert load_runs([tmp_path / 'log'], verbose=False)[('main', 'fedhera_m2', 1)]['path'].name == 'prism_d'


# ------------------------------------------------------------------ incomplete Stage D runs: list, then delete
def sc_run(root, arm, seed, n, expected, tag, stamp='2026-12-21_10-00-00', ds='ledgar', setting='pat10_roc631'):
    d = (root / f'log/{ds}/m/fedprism/experiments/stage_c/{ds}/{setting}' / f'sc_{arm}_{stamp}' / f'prism_{tag}')
    d.mkdir(parents=True)
    (d / 'run_manifest.json').write_text(json.dumps({'config': {'seed': seed, 'round': expected}, 'gpu': GPUS['L40S'],
                                                     'start_time': '2026-12-21T10:00:00'}))
    (d / 'rounds.jsonl').write_text(''.join(json.dumps({'round': t}) + '\n' for t in range(n)) + '{"round": 9, "tr')
    (d / 'big.bin').write_bytes(b'\0' * 4096)
    return d


def test_incomplete_stage_d_runs_list_and_delete(tmp_path):
    a = sc_run(tmp_path, 'fedra', 10, 40, 500, 'sd3_555_fedra')                       # selected (whole folder)
    b = sc_run(tmp_path, 'fedra', 11, 500, 500, 'sd4_555_fedra', stamp='2026-12-21_10-00-03')   # complete: kept
    c = sc_run(tmp_path, 'fedra', 3, 40, 500, 'sd5_555_fedra', stamp='2026-12-21_10-00-01')   # dev seed: kept
    d = sc_run(tmp_path, 'fedra', 12, 40, 500, 'test_fedra_12', stamp='2026-12-21_10-00-04')   # no Stage D tag: kept
    e = sc_run(tmp_path, 'fedit', 13, 2, 500, 'sd6_555_fedit')                        # shares its folder with f
    f = e.parent / 'prism_sd7_555_fedit'
    f.mkdir()
    (f / 'run_manifest.json').write_text(json.dumps({'config': {'seed': 13, 'round': 500}, 'gpu': GPUS['L40S']}))
    (f / 'rounds.jsonl').write_text(''.join(json.dumps({'round': t}) + '\n' for t in range(500)))
    g = sc_run(tmp_path, 'fedsa', 14, 0, 500, 'sd8_555_fedsa', stamp='2026-12-21_10-00-02')   # killed in round 0
    os.remove(g / 'run_manifest.json')                                                         # no seed: kept
    log = tmp_path / 'log'
    sel = IR.selected([log])
    assert set(sel) == {a.parent.resolve(), e.resolve()}
    p = subprocess.run([PY, str(REPO / 'scripts/stage_d/incomplete_runs.py'), str(log)], capture_output=True,
                       text=True)
    assert p.returncode == 0, p.stderr
    assert '== 2 incomplete Stage D run folders' in p.stdout and 'nothing deleted' in p.stdout
    assert all(x.exists() for x in (a, b, c, d, e, f, g))                              # listing deletes nothing
    listed = (log / IR.LIST).read_text().splitlines()
    assert sorted(x.split('\t')[0] for x in listed) == sorted(str(x) for x in sel)
    assert all(int(x.split('\t')[1]) >= 4096 for x in listed)
    # a listed folder that became complete since the listing is not deleted
    (e / 'rounds.jsonl').write_text(''.join(json.dumps({'round': t}) + '\n' for t in range(500)))
    p = subprocess.run([PY, str(REPO / 'scripts/stage_d/incomplete_runs.py'), str(log), '--delete'],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert not a.parent.exists() and a.parent.parent.exists()
    assert all(x.exists() for x in (b, c, d, e, f, g))
    assert 'deleted 1 of 2 listed folders' in p.stdout and not (log / IR.LIST).exists()
    p = subprocess.run([PY, str(REPO / 'scripts/stage_d/incomplete_runs.py'), str(log), '--delete'],
                       capture_output=True, text=True)
    assert p.returncode == 2                                                            # must list first
    # the shared folder: only the incomplete prism_ folder goes, its complete sibling stays
    (e / 'rounds.jsonl').write_text('{"round": 0}\n')
    assert subprocess.run([PY, str(REPO / 'scripts/stage_d/incomplete_runs.py'), str(log)],
                          capture_output=True).returncode == 0
    assert subprocess.run([PY, str(REPO / 'scripts/stage_d/incomplete_runs.py'), str(log), '--delete'],
                          capture_output=True).returncode == 0
    assert not e.exists() and f.exists() and all(x.exists() for x in (b, c, d, g))


def test_planner_ignores_incomplete_runs(tmp_path):
    import plan as P
    cp10_run(tmp_path, 'confirm_k5', 'fedhello_fixed', 0, 30, 100, prism={'prism_eval_schedule': 'every'})
    assert P.measurements([], [str(tmp_path / 'log')]) == {}
    cp10_run(tmp_path, 'confirm_k5', 'fedhello_fixed', 1, 100, 100, prism={'prism_eval_schedule': 'every'})
    m = P.measurements([], [str(tmp_path / 'log')])
    assert m == {('confirm_k5', 'fedhello_fixed', 'L40S'): (1.0, 'run seed 1')}
