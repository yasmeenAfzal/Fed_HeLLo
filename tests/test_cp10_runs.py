"""CPU unit tests for the CP-10 run discovery (scripts/analysis/cp10_runs.py)."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'analysis'))
from cp10_runs import describe, discover, load_runs  # noqa: E402


def make_run(root, setting, arm, seed, n_rounds, expected, tag='job1_0_seed0', gpu='NVIDIA L40S'):
    sub = f'{setting}/' if setting else ''
    d = root / 'log/cifar100/m/fedprism/experiments/fedprism_cp10' / f'{sub}cp10_{arm}_2026-12-10_12-00-0{seed}' / f'prism_{tag}'
    d.mkdir(parents=True)
    (d / 'run_manifest.json').write_text(json.dumps({'config': {'seed': seed, 'round': expected}, 'gpu': gpu,
                                                     'slurm_job_id': '42', 'start_time': f'2026-12-10T12:00:0{seed}'}))
    (d / 'rounds.jsonl').write_text(''.join(json.dumps({'round': t, 'selected': [1], 'times_s': {'round': 1.0}}) + '\n'
                                            for t in range(n_rounds)) + '{"round": 9, "trunc')
    return d


def test_discovery_from_any_level_and_links(tmp_path):
    a = make_run(tmp_path, 'main', 'fedprism', 0, 5, 5)
    b = make_run(tmp_path, 'diag_main', 'fedprism_nokalman', 1, 3, 30)
    old = make_run(tmp_path, None, 'fedhello', 0, 4, None)
    links = tmp_path / 'log/cp10_42_seed0/main'
    links.mkdir(parents=True)
    os.symlink(a, links / 'fedprism')
    for paths in ([tmp_path / 'log'], [a, b, old], [links.parent, tmp_path / 'log/cifar100']):
        found = discover(paths)
        assert len(found) == len(set(found))
    runs = load_runs([tmp_path / 'log'], verbose=False)
    assert set(runs) == {('main', 'fedprism_kalman_v1', 0), ('diag_main', 'fedprism_nokalman', 1),
                         ('main_noholdout', 'fedhello', 0)}   # cp10_fedprism.yaml without stage2 flags = Kalman v1
    r = runs[('main', 'fedprism_kalman_v1', 0)]
    assert r['complete'] and r['n_rounds'] == 5
    assert not runs[('diag_main', 'fedprism_nokalman', 1)]['complete']
    assert runs[('main_noholdout', 'fedhello', 0)]['expected_rounds'] is None


def test_memcheck_runs_skipped(tmp_path):
    d = make_run(tmp_path, '_memcheck_1_0', 'fedprism', 0, 2, 2)
    assert describe(d) is None


def _sel_run(root, setting, arm, seed, vals, gpu='NVIDIA L40S', collapse_at=None, paired=False):
    d = make_run(root, setting, arm, seed, len(vals), len(vals), tag=f'job_{arm}_{seed}', gpu=gpu)
    if paired:   # made with the 0007c evaluation flags (cp10_runs.is_paired)
        m = json.loads((d / 'run_manifest.json').read_text())
        m['prism'] = {'prism_eval_isolate_rng': True}
        (d / 'run_manifest.json').write_text(json.dumps(m))
    (d / 'eval.jsonl').write_text(''.join(json.dumps({
        'round': t, 'val_acc': v, 'test_acc': v - 0.01,
        'val_stats': {'n_classes_pred': 1 if t == collapse_at else 50}}) + '\n' for t, v in enumerate(vals)))


def test_selection_protocol(tmp_path):
    from select_cp10 import CANDIDATES, SETTINGS, select
    base = {'fedprism_kalman_v1': 0.50, 'fedprism_s1': 0.55, 'fedprism_s2': 0.5505, 'fedprism_nokalman': 0.45,
            'fedprism_nokalman_step055': 0.60}
    for s in SETTINGS:
        for k in (0, 1):
            for a in CANDIDATES:
                _sel_run(tmp_path, s, a, k, [base[a]] * 12,
                         collapse_at=5 if (a == 'fedprism_nokalman_step055' and s == 'main' and k == 1) else None)
    runs = load_runs([tmp_path / 'log'], verbose=False)
    msgs = []
    # step055 has the best score but collapsed once: not eligible; s1 and s2 tie (< 0.001): s1 is simpler
    assert select(runs, [0, 1], 12, out=msgs.append) == 'fedprism_s1'
    assert any('TIE' in m for m in msgs)
    assert select(runs, [0, 1, 2], 12, out=msgs.append) is None                 # missing seed 2: refused
    assert select(runs, [0, 1], 20, out=msgs.append) is None                    # incomplete: refused


def test_selection_refuses_gpu_mix(tmp_path):
    from select_cp10 import CANDIDATES, SETTINGS, select
    for s in SETTINGS:
        for a in CANDIDATES:
            _sel_run(tmp_path, s, a, 0, [0.5] * 12, gpu='NVIDIA RTXPRO 6000' if a == 'fedprism_kalman_v1' else 'NVIDIA L40S')
    msgs = []
    assert select(load_runs([tmp_path / 'log'], verbose=False), [0], 12, out=msgs.append) is None
    assert any('GPU MIX' in m for m in msgs)


# ------------------------------------------------------------------ CP-10d 0009: exact device models
def test_gpu_model_names():
    from cp10_runs import gpu_model
    assert gpu_model('NVIDIA L40S') == 'L40S' and gpu_model('NVIDIA L40') == 'L40'
    assert gpu_model('NVIDIA RTX PRO 6000 Blackwell Server Edition') == 'RTX6000'
    assert gpu_model('NVIDIA RTXPRO 6000 Blackwell Server Edition') == 'RTX6000'
    assert gpu_model(None) == '?'


def _paired_run(root, setting, arm, seed, gpu, paired=True, start='2026-12-11T14:00:00', extra=''):
    d = make_run(root, setting, arm, seed, 5, 5, tag=f'job_{arm}_{seed}_{gpu[-4:].strip()}_{int(paired)}{extra}',
                 gpu=gpu)
    m = json.loads((d / 'run_manifest.json').read_text())
    m['prism'] = {'prism_eval_isolate_rng': paired}
    m['start_time'] = start
    (d / 'run_manifest.json').write_text(json.dumps(m))
    return d


def test_gpu_of_group_only_paired_models_and_clean_stdout(tmp_path):
    import subprocess
    _paired_run(tmp_path, 'main', 'fedhello', 0, 'NVIDIA L40S', paired=False, start='2026-12-10T10:00:00')
    _paired_run(tmp_path, 'main', 'fedprism', 0, 'NVIDIA L40', start='2026-12-11T10:00:00')
    # a duplicate (same key) makes load_runs warn: the warning must not reach stdout
    _paired_run(tmp_path, 'main', 'fedprism', 0, 'NVIDIA L40', start='2026-12-11T11:00:00', extra='b')
    script = Path(__file__).resolve().parents[1] / 'scripts/analysis/gpu_of_group.py'
    p = subprocess.run([sys.executable, str(script), 'main', '0', str(tmp_path / 'log')], capture_output=True, text=True)
    assert p.stdout.split() == ['L40'], p.stdout          # L40S fedhello is NOT PAIRED: ignored
    assert 'WARNING' in p.stderr
    p = subprocess.run([sys.executable, str(script), 'main', '0', str(tmp_path / 'log'), '--all'],
                       capture_output=True, text=True)
    assert p.stdout.split() == ['L40', 'L40S']


def test_planner_pins_model_caps_pack_and_lists_reruns(tmp_path):
    from plan_cp10_hours import plan, read_conf
    for a in ('fedprism_s2', 'fedprism_s1'):
        _paired_run(tmp_path, 'main', a, 0, 'NVIDIA L40')
    _paired_run(tmp_path, 'main', 'fedhello', 0, 'NVIDIA L40S', paired=False)
    for a in ('fedprism_s2', 'fedprism_s1'):
        _paired_run(tmp_path, 'main', a, 1, 'NVIDIA RTX PRO 6000 Blackwell Server Edition')
    runs = load_runs([tmp_path / 'log'], verbose=False)
    conf = read_conf()
    # CP-10d 0052: the RTX PRO 6000 packs 3 per job, the L40 / L40S 2
    assert {k: v[1] for k, v in conf.items()} == {'L40': 2, 'L40S': 2, 'RTX6000': 3}
    msgs = []
    cmds = plan(runs, [('main', 0), ('main', 1), ('budget_3_6_12', 0)],
                ['fedhello', 'fedhello_fedavgm_m05', 'fedhello_fedavgm_m09', 'fedprism_s2'], True,
                ['L40S', 'RTX6000'], conf, only_missing=True, out=msgs.append)
    assert any('re-run (main, seed 0) fedhello: NOT PAIRED' in m for m in msgs)
    assert not any('re-run (main, seed 0) fedprism_s2' in m for m in msgs)        # paired and complete (5/5)
    assert cmds[0].startswith('GPU=L40 SETTING=main SEED=0 ARMS=fedhello:fedhello_fedavgm_m05 ')
    assert cmds[1].startswith('GPU=L40 SETTING=main SEED=0 ARMS=fedhello_fedavgm_m09 ')
    assert any(c.startswith('GPU=RTX6000 SETTING=main SEED=1 ') for c in cmds)
    assert any(c.startswith('GPU=L40S SETTING=budget_3_6_12 SEED=0 ') for c in cmds)  # no paired runs: alternation
    assert all(len(c.split('ARMS=')[1].split()[0].split(':')) <= conf[c.split()[0][4:]][1] for c in cmds)


def test_submit_cp10_dry_run_pins_model_and_refuses_mix(tmp_path):
    import shutil
    import subprocess
    repo = Path(__file__).resolve().parents[1]
    (tmp_path / 'scripts').symlink_to(repo / 'scripts')
    _paired_run(tmp_path, 'main', 'fedprism', 0, 'NVIDIA L40')
    env = dict(os.environ, PATH=f'{Path(sys.executable).parent}:{os.environ["PATH"]}', SETTING='main', SEED='0',
               ARMS='a:b:c', PACK='1', TIME='01:00:00')

    def sub(gpu):
        return subprocess.run(['bash', 'scripts/sbatch/submit_cp10.sh', '--dry-run'], cwd=tmp_path,
                              env=dict(env, GPU=gpu), capture_output=True, text=True)
    p = sub('L40')
    assert p.returncode == 0, p.stdout + p.stderr
    lines = [x for x in p.stdout.splitlines() if x.startswith('sbatch')]
    assert len(lines) == 2 and all('--constraint=l40 ' in x and 'GPU_TYPE=L40,' in x for x in lines)
    assert 'ARMS=a:b,' in lines[0] and 'ARMS=c,' in lines[1]
    p = sub('L40S')
    assert p.returncode == 3 and 'refusing' in p.stdout
    shutil.rmtree(tmp_path / 'log')
    p = sub('RTX6000')
    assert p.returncode == 0 and 'aoraki_gpu_RTX6000' in p.stdout and '--nodelist' not in p.stdout


def test_canonical_arm_fedprism_alias(tmp_path):
    from cp10_runs import FEDPRISM, canonical_arm
    assert FEDPRISM == 'fedprism_s2'
    assert canonical_arm('fedprism', {}) == 'fedprism_kalman_v1'
    assert canonical_arm('fedprism', {'prism': {'prism_kalman': True, 'prism_stage2': None}}) == 'fedprism_kalman_v1'
    assert canonical_arm('fedprism', {'prism': {'prism_kalman': True, 'prism_stage2': 's2'}}) == 'fedprism_s2'
    assert canonical_arm('fedprism_kalman_v1', {'prism': {'prism_kalman': True}}) == 'fedprism_kalman_v1'
    assert canonical_arm('fedhello', {'prism': {'prism_stage2': 's2'}}) == 'fedhello'
    d = _paired_run(tmp_path, 'main', 'fedprism', 0, 'NVIDIA L40')
    m = json.loads((d / 'run_manifest.json').read_text())
    m['prism'].update(prism_kalman=True, prism_stage2='s2')
    (d / 'run_manifest.json').write_text(json.dumps(m))
    assert set(load_runs([tmp_path / 'log'], verbose=False)) == {('main', 'fedprism_s2', 0)}


def test_s2_stats_script(tmp_path):
    import subprocess
    d = _paired_run(tmp_path, 'main', 'fedprism_s2', 0, 'NVIDIA L40S')
    rows = [{'round': t, 'layer': j, 'C': 2, 'K': 0.5, 's1_factor': 0.2, 's2_gate': t >= 20,
             's2_applied': 'kalman' if t >= 20 else 's1'} for t in range(30) for j in range(2)]
    (d / 'layers.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    script = Path(__file__).resolve().parents[1] / 'scripts/analysis/s2_stats.py'
    out = subprocess.run([sys.executable, str(script), str(tmp_path / 'log')], capture_output=True, text=True,
                         check=True).stdout
    early = next(x for x in out.splitlines() if 'all' in x and 'r1-20' in x).split()
    late = next(x for x in out.splitlines() if 'all' in x and 'r21+' in x).split()
    assert early[5] == '0.000' and late[5] == '1.000'      # gate_open column
    assert late[7] == '0.500'                              # K_mean


def test_selection_protocol_s2b_tie_goes_to_s2b(tmp_path):
    from select_cp10 import PROTOCOLS, SETTINGS, select
    from cp10_runs import canonical_arm
    cands, seeds, _ = PROTOCOLS['s2b']
    assert cands == ['fedprism_s2', 'fedprism_s2b'] and seeds == [0, 1, 2, 3, 4]
    assert canonical_arm('fedprism', {'prism': {'prism_kalman': True, 'prism_stage2': 's2b'}}) == 'fedprism_s2b'
    for s in SETTINGS:
        for k in seeds:
            _sel_run(tmp_path, s, 'fedprism_s2', k, [0.5000] * 12)
            _sel_run(tmp_path, s, 'fedprism_s2b', k, [0.5005] * 12)
    runs = load_runs([tmp_path / 'log'], verbose=False)
    msgs = []
    assert select(runs, seeds, 12, out=msgs.append, candidates=cands) == 'fedprism_s2b'   # tie (< 0.001): S2b
    assert any('TIE' in m for m in msgs)
    assert select(runs, seeds + [5], 12, out=msgs.append, candidates=cands) is None


def test_selection_s2b_collapse_excludes_it(tmp_path):
    from select_cp10 import PROTOCOLS, SETTINGS, select
    cands, _, _ = PROTOCOLS['s2b']
    for s in SETTINGS:
        _sel_run(tmp_path, s, 'fedprism_s2', 0, [0.40] * 12)
        _sel_run(tmp_path, s, 'fedprism_s2b', 0, [0.50] * 12, collapse_at=4 if s == SETTINGS[-1] else None)
    assert select(load_runs([tmp_path / 'log'], verbose=False), [0], 12, out=[].append, candidates=cands) == 'fedprism_s2'


def test_compare_reports_best_over_rounds(tmp_path):
    import subprocess
    for k in (0, 1):
        _sel_run(tmp_path, 'main', 'fedhello', k, [0.40, 0.60] + [0.45] * 10, paired=True)
        _sel_run(tmp_path, 'main', 'fedprism_s2b', k, [0.50] * 12, paired=True)
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'analysis' / 'compare_cp10.py'
    out = subprocess.run([sys.executable, str(script), str(tmp_path / 'log')], capture_output=True, text=True,
                         check=True).stdout
    assert 'test best (paper metric)' in out and 'BEST test accuracy' in out
    line = next(x for x in out.splitlines() if x.strip().startswith('fedhello ') and '+-' in x)
    assert '0.5900' in line          # best test = 0.60 - 0.01 (helper writes test = val - 0.01); last-10 = 0.44
    best_diff = out.split('BEST test accuracy')[1].splitlines()[1]
    assert 'fedprism_s2b' in best_diff and '-0.1000' in best_diff


def test_selection_protocol_s2c_three_settings(tmp_path):
    from select_cp10 import PROTOCOLS, select
    from cp10_runs import canonical_arm
    cands, seeds, settings = PROTOCOLS['s2c']
    assert cands == ['fedprism_s2', 'fedprism_s2b', 'fedprism_s2c'] and settings == ['main', 'budget_3_6_12', 'k5']
    assert canonical_arm('fedprism', {'prism': {'prism_kalman': True, 'prism_stage2': 's2b',
                                                'prism_ess_guard': True}}) == 'fedprism_s2c'
    score = {'fedprism_s2': 0.500, 'fedprism_s2b': 0.5004, 'fedprism_s2c': 0.5008}
    for s in settings:
        for k in seeds:
            for a in cands:
                _sel_run(tmp_path, s, a, k, [score[a]] * 12)
    runs = load_runs([tmp_path / 'log'], verbose=False)
    msgs = []
    # all three within 0.001 of the best: tie order S2b, S2c, S2
    assert select(runs, seeds, 12, out=msgs.append, candidates=cands, settings=settings) == 'fedprism_s2b'
    assert select(runs, seeds, 12, out=msgs.append, candidates=cands, settings=settings + ['r500']) is None


def test_planner_pairs_head_regime_on_base_model(tmp_path):
    from plan_cp10_hours import plan, read_conf
    _paired_run(tmp_path, 'main', 'fedhello', 0, 'NVIDIA L40')
    _paired_run(tmp_path, 'main', 'fedhello', 1, 'NVIDIA RTX PRO 6000 Blackwell Server Edition')
    runs = load_runs([tmp_path / 'log'], verbose=False)
    msgs = []
    cmds = plan(runs, [('main_headagg', 0), ('main_headagg', 1), ('k5_headagg', 0)], ['fedhello', 'fedprism'], True,
                ['L40S', 'RTX6000'], read_conf(), only_missing=True, out=msgs.append, base_suffix='_headagg')
    assert cmds[0].startswith('GPU=L40 SETTING=main_headagg SEED=0 ARMS=fedhello:fedprism ')
    assert cmds[1].startswith('GPU=RTX6000 SETTING=main_headagg SEED=1 ')
    assert len(cmds) == 2 and any('(k5_headagg, seed 0): base group (k5, seed 0)' in m for m in msgs)


def test_prism_d_beta_protocols_both_bases(tmp_path):
    from select_cp10 import PROTOCOLS, SETTINGS, select
    for name, base, pre in (('prism_d_beta', 'fedprism_s2', 'fedprism_d_b'),
                            ('prism_d_beta_s2b', 'fedprism_s2b', 'fedprism_s2b_d_b')):
        cands, seeds, settings = PROTOCOLS[name]
        assert cands == [base] + [pre + b for b in ('025', '05', '075', '09')]
        assert seeds == [0] and settings == ['sweep_E5']
    cands, seeds, settings = PROTOCOLS['prism_d_beta_s2b']
    score = dict(zip(cands, [0.5000, 0.5005, 0.4900, 0.4000, 0.3000]))     # beta 0 and 0.25 tie: beta 0 wins
    for a in cands:
        _sel_run(tmp_path, 'sweep_E5', a, 0, [score[a]] * 12)
    runs = load_runs([tmp_path / 'log'], verbose=False)
    assert select(runs, seeds, 12, out=[].append, candidates=cands, settings=settings) == 'fedprism_s2b'


def test_compare_excludes_not_paired_runs(tmp_path):
    """V6a (patch 0024): a run made before the 0007c evaluation flags is listed as NOT PAIRED and appears in no table."""
    import subprocess
    for k in (0, 1):
        _sel_run(tmp_path, 'main', 'fedhello', k, [0.45] * 12, paired=True)
        _sel_run(tmp_path, 'main', 'fedprism_s2b', k, [0.50] * 12, paired=True)
    _sel_run(tmp_path, 'main', 'fedprism_kalman_v1', 0, [0.90] * 12)   # pre-0007c
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'analysis' / 'compare_cp10.py'
    out = subprocess.run([sys.executable, str(script), str(tmp_path / 'log')], capture_output=True, text=True,
                         check=True).stdout
    assert 'NOT PAIRED (pre-0007c evaluation flags), excluded from every table of setting main: fedprism_kalman_v1' in out
    tables = out.split('excluded from every table')[1].split('\n', 1)[1]
    assert not any(x.strip().startswith('fedprism_kalman_v1') for x in tables.splitlines()) and '0.89' not in tables
