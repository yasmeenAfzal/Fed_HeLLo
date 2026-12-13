"""CP-10d 0016: FedPRISM-D (Mime-Lite-style local step along the server's last applied per-layer update) and the
SCAFFOLD ablation (utils/prism_d.py), unit checks plus engine runs on the tiny CPU config."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from utils.prism_d import ClientCorrection, layer_of  # noqa: E402


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.zeros(3))
        self.b = torch.nn.Parameter(torch.zeros(2))
        self.h = torch.nn.Parameter(torch.zeros(2))

    def named_parameters(self, *a, **k):
        names = {'a': 'm.layer.0.q.lora_A.default.weight', 'b': 'm.layer.0.q.lora_B.default.weight',
                 'h': 'm.layer.1.v.lora_A.default.weight'}
        for n, p in super().named_parameters(*a, **k):
            yield names[n], p


def _toy_grads(m, g):
    for (_, p), v in zip(m.named_parameters(), g):
        p.grad = torch.tensor(v, dtype=torch.float32)


def test_layer_of():
    assert layer_of('base_model.model.vit.encoder.layer.11.attention.attention.query.lora_A.default.weight') == 11
    assert layer_of('base_model.model.classifier.modules_to_save.default.weight') is None


def test_mime_hook_norm_matched_and_off_cases():
    c = ClientCorrection('mime', 0.5)
    assert c.grad_hook(0, {0, 1}) is None                       # round 0: no stored server update
    before = {'m.layer.0.q.lora_A.default.weight': torch.zeros(3), 'm.layer.0.q.lora_B.default.weight': torch.zeros(2)}
    after = {'m.layer.0.q.lora_A.default.weight': torch.tensor([3., 0., 0.]),
             'm.layer.0.q.lora_B.default.weight': torch.tensor([0., 4.])}
    norms = c.end_round(before, after)
    assert norms == {0: pytest.approx(5.0)}
    m = Toy()
    g = [[1., 2., 2.], [0., 0.], [7., 7.]]                      # ||g_layer0|| = 3
    _toy_grads(m, g)
    hook = c.grad_hook(0, {0, 1})
    hook(m)
    ga, gb, gh = [p.grad for _, p in m.named_parameters()]
    u = torch.tensor([3., 0., 0., 0., 4.]) / 5
    exp = 0.5 * torch.tensor([1., 2., 2., 0., 0.]) - 0.5 * 3.0 * u
    assert torch.allclose(torch.cat([ga, gb]), exp)
    assert torch.equal(gh, torch.tensor([7., 7.]))             # layer 1 has no server direction: unchanged
    _toy_grads(m, [[x * 1024 for x in v] for v in g])          # fp16 loss scale: same direction, scaled
    hook(m)
    assert torch.allclose(torch.cat([p.grad for _, p in m.named_parameters()][:2]), 1024 * exp)
    assert c.grad_hook(0, {1}) is None                          # client does not train layer 0
    after2 = {'m.layer.0.q.lora_A.default.weight': torch.tensor([3., 0., 0.]),
              'm.layer.0.q.lora_B.default.weight': torch.tensor([0., -4.])}
    c.end_round(before, after2)
    assert c.last_cos == {0: pytest.approx((9 - 16) / 25)}       # cos(u_{t-1}, applied_t)
    assert ClientCorrection('mime', 0.0).grad_hook(0, {0}) is None
    with pytest.raises(ValueError):
        ClientCorrection('mime', 1.5)


def test_scaffold_control_updates_and_ht_server():
    c = ClientCorrection('scaffold', num_users=4)
    k = 'm.layer.0.q.lora_A.default.weight'
    d1 = c.scaffold_client_end(1, {k: torch.tensor([-1., 0., 2.])}, steps=2, lr=0.5)
    assert torch.allclose(d1[k], torch.tensor([1., 0., -2.]))      # c_i+ = 0 - 0 + (x - y)/(K lr) = -delta/1
    c.scaffold_server([d1], [{0: 0.5}])
    assert torch.allclose(c.c[k], torch.tensor([1., 0., -2.]) / 0.5 / 4)
    m = Toy()
    _toy_grads(m, [[0., 0., 0.], [0., 0.], [0., 0.]])

    class Acc:
        class scaler:
            @staticmethod
            def get_scale():
                return 8.0
    c.grad_hook(2, {0})(m, Acc)                                     # client 2 has no control yet: g + c
    assert torch.allclose(next(iter(m.named_parameters()))[1].grad, 8.0 * c.c[k])
    _toy_grads(m, [[0., 0., 0.], [0., 0.], [0., 0.]])
    c.grad_hook(1, {0})(m)                                          # client 1: g - c_1 + c
    assert torch.allclose(next(iter(m.named_parameters()))[1].grad, c.c[k] - c.ci[1][k])


# ------------------------------------------------------------------------------------------- engine (tiny)

def run(tmp, cfg):
    wrapper = os.environ.get('FEDPRISM_CAPTURE_WRAPPER')
    out = tmp / cfg
    cmd = [sys.executable] + ([wrapper] if wrapper else []) + [
        str(REPO / 'tests' / 'golden' / 'capture.py'), '--engine', 'fedprism', '--precision', 'no',
        '--config_name', f'experiments/golden/{cfg}.yaml', '--out', str(out)]
    subprocess.run(cmd, cwd=str(REPO), check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    logdir = Path(str(out) + '_run') / 'log' / 'prism'
    rounds = [json.loads(x) for x in (logdir / 'rounds.jsonl').read_text().splitlines()]
    return json.loads(Path(str(out) + '.json').read_text()), rounds


@pytest.fixture(scope='module')
def eng(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('cp10d_d')
    return {n: run(tmp, n) for n in ['tiny_arm_fedprism', 'tiny_arm_fedprism_d_b0', 'tiny_arm_fedprism_d_b05',
                                     'tiny_arm_fedprism_scaffold']}


def _shas(e):
    return [e[0]['rounds'][t]['global_sha'] for t in sorted(e[0]['rounds'], key=int)]


def test_engine_beta0_equals_plain(eng):
    assert _shas(eng['tiny_arm_fedprism_d_b0']) == _shas(eng['tiny_arm_fedprism'])
    assert eng['tiny_arm_fedprism_d_b0'][1][1]['prism_d']['bytes_down_extra'] == 0
    assert all(r['prism_d'] is None for r in eng['tiny_arm_fedprism'][1])


def test_engine_mime_changes_training_from_round_1(eng):
    p, d = _shas(eng['tiny_arm_fedprism']), _shas(eng['tiny_arm_fedprism_d_b05'])
    assert p[0] == d[0]                                  # round 0 has no server direction yet
    assert p[1:] != d[1:]
    r = eng['tiny_arm_fedprism_d_b05'][1]
    assert r[0]['prism_d']['bytes_down_extra'] == 0 and r[1]['prism_d']['bytes_down_extra'] > 0
    assert r[0]['prism_d']['server_dir_layers'] > 0
    assert r[0]['prism_d']['mean_cos_prev_dir'] is None
    assert all(-1.0 <= c <= 1.0 for c in r[1]['prism_d']['cos_prev_dir'].values()) and r[1]['prism_d']['cos_prev_dir']


def test_engine_scaffold_runs_and_counts_control_upload(eng):
    p, s = _shas(eng['tiny_arm_fedprism']), _shas(eng['tiny_arm_fedprism_scaffold'])
    assert p[0] == s[0] and p[1:] != s[1:]
    rp, rs = eng['tiny_arm_fedprism'][1], eng['tiny_arm_fedprism_scaffold'][1]
    assert rs[0]['bytes_up'] > rp[0]['bytes_up'] and rs[0]['prism_d']['control_keys'] > 0
