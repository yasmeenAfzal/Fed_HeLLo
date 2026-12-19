"""CP-10d 0028, Stage B1 / B1b (docs/PRISM_R.md): FedPRISM at LoRA rank 32 / 64 and FedHera M2 + PRISM aggregation.

test_configs_equal_except_rank      fedprism_r32 / r64 = the frozen fedprism config except prism_lora_r and
                                    prism_lora_alpha, with alpha = r (alpha / r = 1 as 16 / 16); fedhera_prismagg_m2 =
                                    fedhera_m2 except the aggregation keys, = fedhera_prismagg_m1 except the tiers.
test_bytes_formula                  per-tier bytes up / down at r 16 / 32 / 64 against FedHera M2's targets.
test_model_setup_rank_no_mocks      real transformers 4.31 / installed peft, offline HF cache with a small ViT saved
                                    under the ViT-base repo id: model_setup_rank(16, 16) == the original model_setup
                                    (state dict and RNG); rank 32 keeps the RNG and the classifier of r 16, LoRA factors
                                    of rank 32, scaling 1.
test_r32_through_main               2 rounds of fedprism and fedprism_r32 on the tiny setup through main.py: same
                                    selected clients, bytes_up of round 0 doubles, manifests record the rank.
                                    Needs FEDPRISM_CAPTURE_WRAPPER or FEDPRISM_SMOKE_MAINPY=1.
"""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts' / 'analysis'))


def cfg(setting, arm):
    from mmengine.config import Config
    return Config.fromfile(str(REPO / f'config/experiments/fedprism_cp10/{setting}/cp10_{arm}.yaml')).to_dict()


def _diff(a, b):
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


@pytest.mark.parametrize('s', ['main', 'budget_3_6_12'])
def test_configs_equal_except_rank(s):
    base = cfg(s, 'fedprism')
    assert base.get('prism_lora_r') is None
    for r in (32, 64):
        x = cfg(s, f'fedprism_r{r}')
        assert _diff(x, base) == {'prism_lora_r', 'prism_lora_alpha'}
        assert x['prism_lora_r'] == r and x['prism_lora_alpha'] == r
        assert x['prism_lora_alpha'] / x['prism_lora_r'] == 16 / 16
    m2, agg2, agg1 = cfg(s, 'fedhera_m2'), cfg(s, 'fedhera_prismagg_m2'), cfg(s, 'fedhera_prismagg_m1')
    assert _diff(agg2, m2) <= {'fedhera_agg', 'prism_agg', 'prism_kalman', 'prism_stage2'}
    assert agg2['fedhera_agg'] == 'prism' and agg2['prism_stage2'] == 's2' and agg2['fedhera_tiers'] == 'native'
    assert _diff(agg2, agg1) == {'fedhera_tiers'}
    # the dev setting: validation hold-out on, same as every development run
    assert base['prism_val_holdout'] == 5000


def test_bytes_formula():
    from utils.lora_rank import fedhera_bytes, fedprism_bytes, lora_bytes_per_layer
    from utils import fedhera_port as fh
    assert lora_bytes_per_layer(16) == 196608 and lora_bytes_per_layer(32) == 393216 \
        and lora_bytes_per_layer(64) == 786432
    m2 = {g: fedhera_bytes(rt) for g, (_, rt) in fh.tier_targets('native', {}, 16, 12).items()}
    assert m2 == {0: 4718592, 1: 7077888, 2: 9437184}
    main64, bud64 = fedprism_bytes({0: 6, 1: 9, 2: 12}, 64), fedprism_bytes({0: 3, 1: 6, 2: 12}, 64)
    main32 = fedprism_bytes({0: 6, 1: 9, 2: 12}, 32)
    # upload: r 64 equals M2's per-tier target in main and is below it in budget_3_6_12; r 32 is half of r 64
    assert {g: v[0] for g, v in main64.items()} == m2
    assert all(bud64[g][0] <= m2[g] for g in m2) and bud64[0][0] == m2[0] // 2
    assert all(main32[g][0] * 2 == main64[g][0] for g in m2)
    # download: the global LoRA of 12 layers whatever the tier; at r 64 = M2's high tier, above its low / mid tiers
    assert all(v[1] == 9437184 for v in main64.values())
    roc = {0: 0.6, 1: 0.3, 2: 0.1}
    m2_down = sum(roc[g] * m2[g] for g in roc)
    assert abs(m2_down - 5898240.0) < 1e-6          # expected per-client M2 download at its targets, RoC 6:3:1
    assert abs(main64[0][1] / m2_down - 1.6) < 1e-12  # r 64 downloads 60% more per client than M2's targets


_SETUP_SCRIPT = textwrap.dedent('''
    import sys, torch
    sys.path.insert(0, {repo!r})
    from utils.model_utils import model_setup
    from utils.lora_rank import model_setup_rank

    class A(dict):
        __getattr__ = dict.__getitem__
    labels = {{f'c{{i}}': i for i in range(100)}}
    args = A(model='google/vit-base-patch16-224-in21k', label2id=labels, id2label={{i: k for k, i in labels.items()}},
             device='cpu')
    torch.manual_seed(7)
    _, n1, g1, d1 = model_setup(args)
    rng1 = torch.get_rng_state()
    torch.manual_seed(7)
    _, n2, g2, d2 = model_setup_rank(args, 16, 16)
    assert torch.equal(torch.get_rng_state(), rng1), 'RNG differs from model_setup'
    assert list(g1) == list(g2) and d1 == d2
    assert all(torch.equal(g1[k], g2[k]) for k in g1), 'state dict differs from model_setup'
    torch.manual_seed(7)
    _, n3, g3, d3 = model_setup_rank(args, 32, 32)
    assert torch.equal(torch.get_rng_state(), rng1), 'rank 32 must leave the RNG as model_setup does'
    a = [k for k in g3 if 'lora_A' in k]
    assert len(a) == 24 and all(g3[k].shape[0] == 32 for k in a)
    assert all(g3[k].shape[1] == 32 for k in g3 if 'lora_B' in k)
    assert all(torch.equal(g3[k], g1[k]) for k in g1 if 'classifier' in k or 'lora' not in k)
    import peft
    m = [mm for mm in n3.modules() if hasattr(mm, 'scaling') and isinstance(mm.scaling, dict)]
    assert len(m) == 24 and all(mm.scaling['default'] == 1.0 for mm in m)
    print('OK', peft.__version__)
''')


def test_model_setup_rank_no_mocks(tmp_path):
    from transformers import ViTConfig, ViTForImageClassification
    import torch
    snap = tmp_path / 'hf/hub/models--google--vit-base-patch16-224-in21k/snapshots/0000000000000000000000000000000000000000'
    snap.mkdir(parents=True)
    torch.manual_seed(0)
    ViTForImageClassification(ViTConfig(hidden_size=32, num_hidden_layers=12, num_attention_heads=2,
                                        intermediate_size=64, image_size=32, patch_size=16, num_labels=2)) \
        .save_pretrained(str(snap))
    refs = tmp_path / 'hf/hub/models--google--vit-base-patch16-224-in21k/refs'
    refs.mkdir()
    (refs / 'main').write_text('0' * 40)
    script = tmp_path / 's.py'
    script.write_text(_SETUP_SCRIPT.format(repo=str(REPO)))
    env = dict(os.environ, HF_HOME=str(tmp_path / 'hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               CUDA_VISIBLE_DEVICES='')
    p = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, cwd=str(REPO))
    assert p.returncode == 0 and 'OK' in p.stdout, p.stderr[-3000:]


TINY = "num_users = 10\nnum_selected_users = 4\nbatch_size = 8\nround = 2\nprism_val_holdout = 500\n"


@pytest.mark.skipif(not (os.environ.get('FEDPRISM_CAPTURE_WRAPPER') or os.environ.get('FEDPRISM_SMOKE_MAINPY')),
                    reason='needs the offline tiny wrapper or FEDPRISM_SMOKE_MAINPY=1')
def test_r32_through_main(tmp_path):
    from cp10_runs import load_runs
    wrapper = os.environ.get('FEDPRISM_CAPTURE_WRAPPER')
    cdir = tmp_path / 'experiments/fedprism_cp10/main'
    cdir.mkdir(parents=True)
    for arm in ('fedprism', 'fedprism_r32'):
        conf = cdir / f'cp10_{arm}.py'
        conf.write_text(f"_base_ = ['{REPO}/config/experiments/fedprism_cp10/main/cp10_{arm}.yaml']\n" + TINY)
        cmd = [sys.executable] + ([wrapper] if wrapper else []) + [str(REPO / 'main.py'), '--config_name', str(conf),
                                                                   '--seed', '0']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', FEDPRISM_RUN_TAG='job9_0_seed0',
                   PYTHONPATH=str(REPO) + os.pathsep + os.environ.get('PYTHONPATH', ''))
        p = subprocess.run(cmd, cwd=str(tmp_path), env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
    R = load_runs([tmp_path], verbose=False)
    a, b = R[('main', 'fedprism_s2', 0)], R[('main', 'fedprism_r32', 0)]
    assert a['complete'] and b['complete']
    assert b['man']['prism']['prism_lora_r'] == 32 and b['man']['prism']['prism_lora_alpha'] == 32
    assert a['man']['prism']['prism_lora_r'] is None
    assert [x['selected'] for x in a['rounds']] == [x['selected'] for x in b['rounds']]
    assert b['rounds'][0]['bytes_up'] == 2 * a['rounds'][0]['bytes_up']
    assert [e.get('val_acc') is not None for e in b['ev']] == [e.get('val_acc') is not None for e in a['ev']]


# ------------------------------------------------------------------ fake development logs: report and planner
def _run(root, setting, arm, seed, val, gpu='NVIDIA L40S', rank=None, rounds=12, sec=60.0, collapse_at=None,
         complete=True):
    layers = [6, 9, 12] if setting == 'main' else [3, 6, 12]
    d = root / f'log/cifar100/vit/fedprism/experiments/fedprism_cp10/{setting}/cp10_{arm}_2026-12-19_10-00-0{seed}' \
               f'/prism_job1_{seed}_seed{seed}'
    d.mkdir(parents=True)
    tier = [0] * 6 + [1] * 3 + [2]
    man = {'config': {'seed': seed, 'round': rounds, **{f'heterogeneous_group{g}_lora': layers[g] for g in range(3)}},
           'gpu': gpu, 'n_i': [100] * 10, 'tier': tier, 'pack_n': '2',
           'prism': {'prism_eval_isolate_rng': True, 'prism_stage2': 's2', 'prism_kalman': True,
                     'prism_lora_r': rank}}
    (d / 'run_manifest.json').write_text(json.dumps(man))
    sel = [0, 9]
    rows = []
    for t in range(rounds if complete else rounds - 3):
        row = {'round': t, 'selected': sel, 'times_s': {'round': sec * (3 if t == 0 else 1)}}
        if arm.startswith('fedhera'):
            rt = {0: 32 * 24, 2: 64 * 24}
            row.update(bytes_up=1536 * 4 * (rt[0] + rt[2]), bytes_down=0 if t == 0 else 1536 * 4 * (rt[0] + rt[2]),
                       clients=[{'client': i, 'tier': tier[i], 'r_tot': rt[tier[i]], 'r_main': rt[tier[i]] // 4,
                                 'modules_trained': 24} for i in sel])
        else:
            r = rank or 16
            row['bytes_up'] = sum(layers[tier[i]] for i in sel) * 2 * 1536 * r * 4
        rows.append(row)
    (d / 'rounds.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    ev = [{'round': t, 'val_acc': val, 'val_stats': {'n_classes_pred': 1 if t == collapse_at else 50}}
          for t in range(len(rows))]
    (d / 'eval.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in ev))


ARM_VAL = {'fedprism': 0.60, 'fedprism_r32': 0.62, 'fedprism_r64': 0.66, 'fedhera_m1': 0.55, 'fedhera_m2': 0.64,
           'fedhera_prismagg_m2': 0.645}


def _dev_logs(root, collapse=False, drop=None):
    for s in ('main', 'budget_3_6_12'):
        for k in (0, 1, 2):
            gpu = 'NVIDIA L40S' if k != 1 else 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
            for a, v in ARM_VAL.items():
                if drop == (s, a, k):
                    continue
                rank = {'fedprism_r32': 32, 'fedprism_r64': 64}.get(a)
                _run(root, s, a, k, v, gpu=gpu, rank=rank,
                     collapse_at=5 if (collapse and a == 'fedprism_r64' and s == 'main' and k == 2) else None)


def test_report_verdicts_and_bytes(tmp_path):
    from cp10_runs import load_runs
    from prism_r_report import report
    _dev_logs(tmp_path)
    msgs = []
    assert report(load_runs([tmp_path / 'log'], verbose=False), n_rounds=12, out=msgs.append) == 0
    txt = '\n'.join(msgs)
    assert 'B1  fedhera_prismagg_m2 - fedhera_m2 pooled val gain +0.0050; collapse none -> SUCCESS' in txt
    assert 'B1b fedprism_r32 - fedhera_m2 pooled val -0.0200; collapse none -> NOT MET' in txt
    assert 'B1b fedprism_r64 - fedhera_m2 pooled val +0.0200; collapse none -> SUCCESS' in txt
    # main, per tier per client: r 64 low tier upload = 6 x 786,432 = M2 low (r_tot 32 x 24 x 1536 x 4); download
    # 12 x 786,432 = +100% over that client's M2 download in this fake log
    assert 'main           fedprism_r64   low   up    4,718,592  down    9,437,184  up <= M2 (4,718,592), ' \
           'down +4,718,592 vs M2 (+100.0%)' in txt
    assert 'fedprism_r32: main: up' in txt and 'meets the rule' in txt
    assert 'MB total' in txt and 'total/M2' in txt


def test_report_withholds_and_collapse(tmp_path):
    from cp10_runs import load_runs
    from prism_r_report import report
    _dev_logs(tmp_path, drop=('budget_3_6_12', 'fedhera_m2', 2))
    msgs = []
    assert report(load_runs([tmp_path / 'log'], verbose=False), n_rounds=12, out=msgs.append) == 2
    assert any('MISSING budget_3_6_12/fedhera_m2/seed 2' in m for m in msgs)
    assert any('VERDICTS WITHHELD' in m for m in msgs)
    t2 = tmp_path / 'b'
    _dev_logs(t2, collapse=True)
    msgs = []
    assert report(load_runs([t2 / 'log'], verbose=False), n_rounds=12, out=msgs.append) == 0
    assert any('B1b fedprism_r64 - fedhera_m2 pooled val +0.0200; collapse YES -> NOT MET' in m for m in msgs)


def test_planner_b1_factor_min_hours_proxy(tmp_path):
    from cp10_runs import load_runs
    from plan_cp10_hours import plan, read_conf
    # existing development runs: fedprism (r16) and fedhera_m2 on main seed 0 (L40S); r32 / r64 / prismagg have none
    for a in ('fedprism', 'fedhera_m2'):
        _run(tmp_path, 'main', a, 0, 0.6, sec=60.0 if a == 'fedprism' else 120.0)
    runs = load_runs([tmp_path / 'log'], verbose=False)
    msgs = []
    cmds = plan(runs, [('main', 0), ('budget_3_6_12', 0)],
                ['fedprism', 'fedprism_r32', 'fedprism_r64', 'fedhera_m2', 'fedhera_prismagg_m2'], True,
                ['L40S', 'RTX6000'], read_conf(), only_missing=True, out=msgs.append, factor=1.5, min_hours=4,
                per_arm=True, proxy={'fedprism_r32': 'fedprism', 'fedprism_r64': 'fedprism',
                                     'fedhera_prismagg_m2': 'fedhera_m2'})
    txt = '\n'.join(msgs)
    assert not any(c.startswith('GPU=L40S SETTING=main SEED=0 ARMS=fedprism:') for c in cmds)   # r16 exists
    assert 'fedprism_r32 from fedprism (proxy): measured' in txt
    assert all(c.startswith('GPU=L40S SETTING=main') for c in cmds if 'SETTING=main' in c)   # pinned by its runs
    assert 'fedhera_prismagg_m2 from fedhera_m2 (proxy): pack-2 measurement (conservative)' in txt
    assert 'NO MEASUREMENT' not in txt
    # 100-round main: fedhera_prismagg_m2 via fedhera_m2 = (360 + 99 x 120) s = 3.4 h; x 1.5 = 5.1 -> 06:00:00
    assert any('ARMS=fedhera_prismagg_m2' in c and 'TIME=06:00:00' in c for c in cmds), cmds
    # r32 + r64 via fedprism: (180 + 99 x 60) s = 1.7 h x 1.5 = 2.55 h -> the 4 h minimum
    assert any('ARMS=fedprism_r32:fedprism_r64' in c and 'TIME=04:00:00' in c for c in cmds), cmds
    assert 'jobs per device model: L40S' in txt


def test_profile_ranks_tiny_cpu(tmp_path):
    from scripts.resources import profile_memory as PM
    out = tmp_path / 'p.json'
    assert PM.main(['--tiny', '--batch-size', '2', '--steps', '1', '--out', str(out), '--no-flop-counter',
                    '--ranks', '32', '64', '--only', r'^impl_fixed_k6_top(_r32|_r64)?$']) == 0
    c = {r['name']: r for r in json.loads(out.read_text())['configs']}
    head = 32 * 100 + 100
    for r in (16, 32, 64):
        key = 'impl_fixed_k6_top' + ('' if r == 16 else f'_r{r}')
        assert c[key]['params_with_grad'] == 12 * 2 * (32 + 32) * r + head      # as implemented: all 24 modules
        assert c[key]['params_updated'] == 6 * 2 * (32 + 32) * r + head
