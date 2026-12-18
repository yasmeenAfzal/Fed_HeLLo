"""CP-10d 0026 resource audit (docs/RESOURCES.md): analytic FLOPs, the log audit on fake confirmation logs, the
memory verdict logic on a synthetic profile, and a CPU dry run of the GPU profiler on a tiny ViT.

test_flops_vit_base             ViT-B/16 forward = 17.56 GMACs; as implemented the per-sample cost does not depend on
                                the layer budget; true freezing grows with k and equals it at k = 12; a FedHera client
                                with prefix 16 / no tail on every module costs exactly a 12-layer rank-16 client.
test_flops_match_hooked_linears the analytic linear MACs equal the MACs of every nn.Linear / Conv2d actually called in
                                a forward of the peft-wrapped (tiny) ViT.
test_original_updated_range     the CP-0 4.7 substring rule can drop layers 10 and 11 only.
test_audit_fake_logs            accuracy, per-tier table, per-round sums and the bytes_up cross-check on fake runs.
test_memory_verdict             FITS / DOES NOT FIT per tier from a synthetic profile.
test_profile_tiny_cpu           the profiler runs every configuration family through the arms' own local-training
                                code (CPU, tiny ViT): gradient counts as the code runs.
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts' / 'resources'))
sys.path.insert(0, str(REPO / 'scripts' / 'analysis'))
import flops as F  # noqa: E402


def test_flops_vit_base():
    assert abs(F.forward_base_macs() / 1e9 - 17.563) < 0.001
    impl = {k: F.fedhello_family(k, 'implemented') for k in (3, 6, 9, 12)}
    assert len(set(impl.values())) == 1
    top = [F.fedhello_family(k, 'true_top') for k in (3, 6, 9, 12)]
    w0 = [F.fedhello_family(k, 'true_with0') for k in (3, 6, 9, 12)]
    assert top == sorted(top) and top[-1] == impl[12] and w0[-1] == impl[12]
    assert all(a < b <= impl[12] for a, b in zip(top[:-1], w0[:-1]))
    n = 2 * F.LAYERS
    assert F.fedhera_client(16 * n, 16 * n, n) == impl[12]
    # FedHera's frozen tail adds forward and input-gradient cost, not weight gradients
    assert F.fedhera_client(4 * n, 64 * n, n) > F.fedhera_client(4 * n, 4 * n, n)
    assert F.HEAD_PARAMS == 76900 and F.BYTES_PER_LAYER_R16 == 196608


@pytest.mark.parametrize('size', ['tiny', 'vit_base'])
def test_flops_match_hooked_linears(size):
    import torch
    from scripts.resources.profile_memory import build_model
    if size == 'tiny':
        net, img, _ = build_model(tiny=True)
        s = F.Shape(d=32, layers=12, ff=64, t=(img // 16) ** 2 + 1, n_patches=(img // 16) ** 2)
    else:   # the full ViT-base shape (ViTConfig defaults, random weights), peft-wrapped as model_setup
        from peft import LoraConfig, get_peft_model
        from transformers import ViTConfig, ViTForImageClassification
        net = get_peft_model(ViTForImageClassification(ViTConfig(num_labels=100)),
                             LoraConfig(r=16, lora_alpha=16, target_modules=['query', 'value'], lora_dropout=0.1,
                                        bias='none', modules_to_save=['classifier']))
        img, s = 224, F.VIT_B
    net.eval()
    macs = []

    def hook(m, i, o):
        if isinstance(m, torch.nn.Linear):
            macs.append(o.numel() // m.out_features * m.in_features * m.out_features)
        elif isinstance(m, torch.nn.Conv2d):
            macs.append(o.numel() * m.in_channels * m.kernel_size[0] * m.kernel_size[1])
    hs = [m.register_forward_hook(hook) for m in net.modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))]
    with torch.no_grad():
        net(pixel_values=torch.randn(1, 3, img, img))
    for h in hs:
        h.remove()
    want = F.forward_base_macs(s) - s.layers * F.layer_attn_macs(s) + 2 * s.layers * F.lora_macs(16, s)
    assert sum(macs) == want, (sum(macs), want)


def test_original_updated_range():
    from resource_audit import original_updated_range
    assert original_updated_range(12) == (12, 12)
    assert original_updated_range(6) == (4, 6)
    assert original_updated_range(3) == (1, 3)


def _manifest_run(root, setting, arm, seed, accs, extra=None, rounds=None):
    d = root / f'log/cifar100/vit/fedprism/experiments/fedprism_cp10/{setting}/cp10_{arm}_2026-12-16_10-00-0{seed}' \
               f'/prism_job1_{seed}_seed{seed}'
    d.mkdir(parents=True)
    tier = [0] * 6 + [1] * 3 + [2]
    man = {'config': {'seed': seed, 'round': len(accs), 'heterogeneous_group0_lora': 6, 'heterogeneous_group1_lora': 9,
                      'heterogeneous_group2_lora': 12, 'tau': 1, 'num_selected_users': 2},
           'gpu': 'NVIDIA L40S', 'n_i': [100 + i for i in range(10)], 'tier': tier,
           'prism': {'prism_eval_isolate_rng': True, 'prism_stage2': 's2', 'prism_kalman': True}}
    man.update(extra or {})
    (d / 'run_manifest.json').write_text(json.dumps(man))
    (d / 'rounds.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rounds))
    (d / 'eval.jsonl').write_text(''.join(json.dumps({'round': t, 'test_acc': a}) + '\n' for t, a in enumerate(accs)))


def test_audit_fake_logs(tmp_path, capsys):
    import resource_audit as RA
    accs = [0.5] * 2 + [0.6] * 10
    R = len(accs)
    for seed in (5, 6, 7, 8, 9):
        # selected clients 0 (tier 0, 6 layers) and 9 (tier 2, 12 layers): bytes_up = 18 x 196,608
        rows = [{'round': t, 'selected': [0, 9], 'bytes_up': 18 * 196608} for t in range(R)]
        rows[3]['bytes_up'] += 1   # one mismatch, must be reported
        _manifest_run(tmp_path, 'confirm_main', 'fedprism', seed, [a + 0.01 * seed for a in accs], rounds=rows)
        hrows = [{'round': t, 'selected': [0, 9], 'bytes_up': 1536 * 4 * (192 + 384), 'bytes_down': 0 if t == 0 else
                  1536 * 4 * (192 + 384),
                  'clients': [{'client': 0, 'tier': 0, 'r_tot': 192, 'r_main': 24, 'modules_trained': 24},
                              {'client': 9, 'tier': 2, 'r_tot': 384, 'r_main': 96, 'modules_trained': 24}]}
                 for t in range(R)]
        _manifest_run(tmp_path, 'confirm_main', 'fedhera_m1', seed, accs, rounds=hrows)
    rc = RA.main([str(tmp_path / 'log'), '--out', str(tmp_path / 'r.md')])
    assert rc == 0
    txt = (tmp_path / 'r.md').read_text()
    assert '| confirm_main | fedprism | 0.6700 | 0.0158 | 5 | 5,6,7,8,9 |' in txt
    assert '| confirm_main | fedhera_m1 | 0.6000 | 0.0000 | 5 | 5,6,7,8,9 |' in txt
    assert '55 equal, 5 differ' in txt
    # fedhera low tier: r_tot 192 -> 1536 x 4 x 192 bytes; r_main 24 on 24 modules -> 36,864 LoRA params updated
    assert '| confirm_main | fedhera_m1 | low (6 layers) | all 12 (24.0 of 24 modules with r_main > 0) | 36,864 |' in txt
    assert f'{1536 * 4 * 192:,}' in txt
    # family low tier: 6 x 49,152 updated, 666,724 with grad, 1,179,648 up, 2,359,296 down
    assert '| confirm_main | fedprism | low (6 layers) | 6 | 294,912 | 666,724 | 1,179,648 | 2,359,296 |' in txt


def _fake_profile(path, peaks):
    cs = [dict(name=n, peak_allocated=v, peak_reserved=v, params_with_grad=1, params_updated=1,
               grads_adamw_bytes_analytic=12, activations_workspace_bytes=v, bytes_before=0,
               flops_per_sample_counter=None) for n, v in peaks.items()]
    path.write_text(json.dumps({'meta': {'gpu': 'FAKE GPU', 'slurm_job_id': '1', 'resident_model_bytes': 0},
                                'configs': cs}))


def test_memory_verdict(tmp_path):
    import resource_audit as RA
    MiB = 2 ** 20
    peaks = {}
    for k in (3, 6, 9, 12):
        peaks[f'impl_original_k{k}'] = 1000 * MiB
        peaks[f'impl_fixed_k{k}_top'] = 1000 * MiB
        peaks[f'impl_fixed_k{k}_with0'] = 1000 * MiB
        peaks[f'true_k{k}_top'] = (400 + 50 * k) * MiB
        peaks[f'true_k{k}_with0'] = 1000 * MiB
    for s in ('main', 'budget'):
        for g in range(3):
            peaks[f'fedhera_m1_{s}_t{g}'] = 990 * MiB
    for g in range(3):
        peaks[f'fedhera_m2_t{g}'] = 1060 * MiB
    peaks['impl_fixed_k6_top_r64'] = 1040 * MiB      # +4%: inside the 5% tolerance
    p = tmp_path / 'profile.json'
    _fake_profile(p, peaks)
    lines = []
    RA.memory([str(p)], lines.append)
    txt = '\n'.join(lines)
    assert 'FAKE GPU, main / k5 / r500, low tier, fedhera_m1: fits the as-implemented budget (-1.0%); context: ' \
           'DOES NOT fit the true-freezing top-k budget, fits the true-freezing budget with layer 0.' in txt
    assert 'FAKE GPU, budget_3_6_12, high tier, fedhera_m2: DOES NOT fit the as-implemented budget (+6.0%); ' \
           'context: DOES NOT fit the true-freezing top-k budget, DOES NOT fit the true-freezing budget with layer 0.' \
        in txt
    assert 'FAKE GPU, main / k5 / r500, low tier, fedprism_r64: fits the as-implemented budget (+4.0%)' in txt
    assert '| fedhello_original | 1,000 | FITS (+0 MiB, +0.0%)' in txt
    assert RA.fits(1.05, 1.0) and not RA.fits(1.0501, 1.0)


def test_profile_tiny_cpu(tmp_path):
    from scripts.resources import profile_memory as PM
    out = tmp_path / 'p.json'
    assert PM.main(['--tiny', '--batch-size', '2', '--steps', '1', '--out', str(out), '--no-flop-counter',
                    '--only', r'k6|k12|fedhera_m1_main_t0|fedhera_m2_t2']) == 0
    P = json.loads(out.read_text())
    c = {r['name']: r for r in P['configs']}
    assert set(c) == {'impl_original_k6', 'impl_fixed_k6_top', 'impl_fixed_k6_with0', 'true_k6_top', 'true_k6_with0',
                      'impl_original_k12', 'impl_fixed_k12_top', 'impl_fixed_k12_with0', 'true_k12_top',
                      'true_k12_with0', 'fedhera_m1_main_t0', 'fedhera_m2_t2'}
    lora_layer = 2 * (32 + 32) * 16          # tiny: d = 32, r 16, query + value
    head = 32 * 100 + 100
    full = 12 * lora_layer + head
    # as implemented every LoRA factor gets a gradient, whatever the budget; true freezing only the k layers
    for n in ('impl_original_k6', 'impl_fixed_k6_top', 'impl_fixed_k6_with0', 'impl_fixed_k12_top', 'true_k12_top'):
        assert c[n]['params_with_grad'] == full, n
    assert c['true_k6_top']['params_with_grad'] == 6 * lora_layer + head
    assert c['impl_fixed_k6_top']['params_updated'] == 6 * lora_layer + head
    assert c['impl_original_k6']['params_updated'] == 4 * lora_layer + head    # top 6: layers 10, 11 dropped (CP-0 4.7)
    # FedHera: prefix rank r_main per module (M1 main low: 1; M2 high: 16) on all 24 modules
    assert c['fedhera_m1_main_t0']['params_with_grad'] == 24 * 1 * 64 + head
    assert c['fedhera_m2_t2']['params_with_grad'] == full
    assert c['fedhera_m2_t2']['r_tot_sum'] == 64 * 24 and c['fedhera_m2_t2']['r_main_sum'] == 16 * 24
    assert all(r['peak_allocated'] is None for r in P['configs'])
