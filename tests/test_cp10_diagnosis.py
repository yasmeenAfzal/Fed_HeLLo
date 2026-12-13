"""CP-10d 0011: weak-spot diagnosis and reproduction-audit scripts on synthetic logs."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'analysis'))
from cp10_runs import load_runs  # noqa: E402


def _run(root, setting, arm, seed, val, layers=None, model='NVIDIA L40S'):
    d = (root / 'log/cifar100/m/fedprism/experiments/fedprism_cp10' / setting
         / f'cp10_{arm}_2026-12-13_10-00-0{seed}' / f'prism_job_{arm}_{seed}')
    d.mkdir(parents=True)
    (d / 'run_manifest.json').write_text(json.dumps({'config': {'seed': seed, 'round': len(val)}, 'gpu': model,
                                                     'prism': {'prism_eval_isolate_rng': True}, 'hostname': 'n1'}))
    (d / 'rounds.jsonl').write_text(''.join(json.dumps({'round': t, 'train_loss': 1.0}) + '\n' for t in range(len(val))))
    (d / 'eval.jsonl').write_text(''.join(json.dumps({'round': t, 'val_acc': v, 'test_acc': v,
                                                      'best_test_acc': max(val[:t + 1]),
                                                      'val_stats': {'n_classes_pred': 1 if v < 0.05 else 50,
                                                                    'logit_norm': 10.0}}) + '\n'
                                          for t, v in enumerate(val)))
    if layers:
        (d / 'layers.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in layers))
    return d


def test_diagnose_budget_finds_divergence_and_flapping(tmp_path):
    from diagnose_budget import describe_group
    n = 40
    good = [0.1 + 0.01 * t for t in range(n)]
    bad = [v if t < 20 else 0.02 for t, v in enumerate(good)]
    layers = [{'round': t, 'layer': j, 'C': 1 if j == 0 else 3, 'K': 0.5, 'A_norm': 1.0,
               'applied_norm': 3.0 if t % 2 else 0.5, 's2_gate': bool(t % 2), 's1_factor': 0.0 if t % 2 == 0 else 0.4,
               'clip': False} for t in range(n) for j in range(2)]
    _run(tmp_path, 'budget_3_6_12', 'fedprism_s2', 4, bad, layers)
    _run(tmp_path, 'budget_3_6_12', 'fedprism_nokalman', 4, good)
    _run(tmp_path, 'budget_3_6_12', 'fedhello', 4, good)
    R = load_runs([tmp_path / 'log'], verbose=False)
    msgs = []
    describe_group(R, 'budget_3_6_12', 4, out=msgs.append)
    txt = '\n'.join(msgs)
    assert 'falls behind (val > 0.05 below the best other arm for >= 5 rounds) from round: 20' in txt, txt
    assert 'min classes 1' in txt
    sw = next(m for m in msgs if 'D1 gate switches per layer' in m)
    assert 'over the run: 39.0' in sw                       # the gate flips every round in both layers
    assert 'app/A on the round after a switch 1.782' in sw  # rounds 1-39: twenty 3.0, nineteen 0.5
    window = next(m for m in msgs if m.strip().startswith('window'))
    assert ' 0.500 ' in window                               # C < 2 in one of the two layers


def test_repro_audit_reads_prism_and_original_logs(tmp_path):
    from repro_audit import audit, parse_exp_log
    _run(tmp_path, 'repro_audit', 'paper_e_holdout', 0, [0.5, 0.7, 0.6] + [0.65] * 10)
    d = (tmp_path / 'log/cifar100/m/ffm_fedavg_depthffm_fim/experiments/fedprism_cp10/repro_audit'
         / 'cp10_paper_a_original_2026-12-13_10-00-00')
    d.mkdir(parents=True)
    lines = [f't {t:3d}: train_loss = 1.000, norm = 0.100, test_acc = {a:.3f}' for t, a in
             enumerate([0.50, 0.80, 0.70] + [0.75] * 10)]
    (d / 'exp_log.txt').write_text('\n'.join(['INFO:x:' + x for x in lines]) + '\n')
    assert parse_exp_log(d / 'exp_log.txt')[1] == 0.80
    rows = audit([tmp_path / 'log'], out=lambda *_: None)
    by = {r['arm']: r for r in rows}
    assert by['paper_a_original']['best'] == 0.80 and abs(by['paper_a_original']['last10'] - 0.75) < 1e-9
    assert by['paper_e_holdout']['best'] == 0.70 and abs(by['paper_e_holdout']['last10'] - 0.65) < 1e-9
    assert by['paper_a_original']['engine'] == 'original'


def test_diagnose_any_arm_with_weights(tmp_path):
    """CP-10d 0013: --arm fedprism_nokalman --weights on logged weight fields (others = every other arm)."""
    from diagnose_budget import describe_group
    n = 30
    good = [0.1 + 0.01 * t for t in range(n)]
    bad = [v if t < 10 else 0.02 for t, v in enumerate(good)]
    def lay(t, j, ess):
        return {'round': t, 'layer': j, 'C': 2 if j == 0 else 4, 'lambda': 1.0 if j == 0 else 0.3, 'A_norm': 1.0 + 9 * (j == 0 and t == 8),
                'applied_norm': 1.0, 'ess_f': ess, 'ess_h': ess, 'ess_3': 2.0 if j == 0 else 4.0,
                'w_max': 0.9 if j == 0 else 0.3, 'lam_guard': False, 'sigma_fallback': False}
    _run(tmp_path, 'k5', 'fedprism_nokalman', 1, bad, [lay(t, j, 1.2 if j == 0 else 3.5) for t in range(n) for j in range(2)])
    _run(tmp_path, 'k5', 'fedprism_nokalman', 0, good, [lay(t, j, 1.9 if j == 0 else 3.9) for t in range(n) for j in range(2)])
    _run(tmp_path, 'k5', 'fedhello', 1, good)
    _run(tmp_path, 'k5', 'fedprism_s2', 1, good)
    R = load_runs([tmp_path / 'log'], verbose=False)
    msgs = []
    describe_group(R, 'k5', 1, out=msgs.append, arm='fedprism_nokalman', weights=True, ref_seeds=[0, 1])
    txt = '\n'.join(msgs)
    assert 'others: fedhello' in txt and 'fedprism_s2' in txt
    assert 'from round: 10' in txt
    assert 'weights: logged' in txt
    d6 = msgs[next(i for i, m in enumerate(msgs) if 'D6 blend weights' in m):]
    win = next(m for m in d6 if m.strip().startswith('window'))
    assert ' 0.50 ' in win                                  # C <= 2 and ESS < 2 in one of the two layers
    assert any(m.strip().startswith('ref s0 w') for m in msgs)
    assert any('layer  0:' in m and 'max A/med 10.0' in m for m in msgs)
