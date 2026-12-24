"""CP-10d 0051: QOS spread (scripts/sbatch/aoraki_qos.conf) and --sweep-safe past the 14-day rule.

test_qos_conf_and_schedule
    The conf lists, per device model, the QOS that may be used; `off` lines (gpu_unlimited until its limit is known)
    are never used. The jobs of one model go to its QOS by round-robin in proportion to MaxJobsPU (8 : 4 = 2 : 1);
    each QOS runs its jobs on its own slots, so the wall-clock is that of 8 + 4 slots on RTX6000, 8 on L40S. Turning
    a QOS off removes it from the assignment and the wall-clock.
test_submit_lines_of_a_mixed_file
    Every submit line carries its QOS as the 7th argument; the sbatch lines of a mixed RTX6000 / L40S file keep
    partition, pin and every other flag, RTX6000 jobs alternate 2 : 1; submit_gpu.sh refuses an `off` or unknown QOS
    (exit 2, nothing submitted); the shell round-robin (qos_pick, submit_cp10.sh) equals plan.qos_cycle.
test_rtx_first_packing
    Groups not pinned run on the RTX PRO 6000; pinned groups keep their model. On the RTX PRO 6000 a job packs
    min(cap, floor(85 GB / max peak)) runs: CIFAR-100 / DomainNet cap 3, LEDGAR / NI / Dolly cap 2; an unmeasured peak
    runs alone. make_submit prints packed GPU-hours and per-job peaks.
test_sweep_safe_ignores_14_days
    With a full plan far over 14 days, --sweep-safe still writes submit_safe.sh and sweep_pins.json and prints the
    full-plan wall-clock; the full submit is still refused (exit 5).
"""
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_d'))
sys.path.insert(0, os.path.join(REPO, 'tests'))
import make_submit as MS  # noqa: E402
import plan as P  # noqa: E402

PY = sys.executable


def _job(gpu, h):
    return dict(gpu=gpu, expected_h=h, limit_h=2 * h, time='01:00:00', seed=0, configs=['a.yaml'], arms=['a'])


def test_qos_conf_and_schedule(tmp_path, monkeypatch):
    pools = P.qos_slots()
    assert pools['RTX6000'] == [('rtx6000_unlimited', 8), ('rtx6000_advanced', 4)]
    assert pools['L40S'] == [('gpu_advanced', 8)]                       # gpu_unlimited is off
    assert all(q != 'gpu_unlimited' for v in pools.values() for q, _ in v)
    U, A = 'rtx6000_unlimited', 'rtx6000_advanced'
    assert [P.qos_cycle(pools['RTX6000'], k) for k in range(6)] == [U, A, U, U, A, U]   # 2 : 1 round-robin
    jobs = [_job('RTX6000', 1.0) for _ in range(24)] + [_job('L40S', 1.0) for _ in range(16)]
    end, qos = P.schedule(jobs)
    assert qos[:24] == [U, A, U] * 8 and set(qos[24:]) == {'gpu_advanced'}
    assert P.plan_slots() == {'RTX6000': 8, 'L40S': 3}                 # conservative planning (Yasmeen, 2026-12-24)
    assert end == {'RTX6000': 3.0, 'L40S': 6.0}                        # 24 jobs on 8 slots, 16 on 3
    w = P.wall_clock(jobs)
    assert w == {'RTX6000 (8 concurrent planned; QOS rtx6000_unlimited 8 + rtx6000_advanced 4)': 3.0,
                 'L40S (3 concurrent planned; QOS gpu_advanced 8)': 6.0}
    ps = tmp_path / 'slots.conf'
    ps.write_text('# x\nRTX6000 12\n')
    monkeypatch.setenv('AORAKI_PLAN_SLOTS_CONF', str(ps))
    assert P.schedule(jobs)[0] == {'RTX6000': 2.0, 'L40S': 2.0}       # not listed: the sum of its `on` QOS
    monkeypatch.delenv('AORAKI_PLAN_SLOTS_CONF')
    conf = tmp_path / 'qos.conf'
    conf.write_text('RTX6000 rtx6000_unlimited 8 on\nRTX6000 rtx6000_advanced 4 off\nL40S gpu_advanced 8 on\n'
                    'L40S gpu_unlimited 6 on\n')
    monkeypatch.setenv('AORAKI_QOS_CONF', str(conf))
    end, qos = P.schedule(jobs)
    assert A not in qos                                                # turned off: never assigned
    assert qos[24:].count('gpu_advanced') == 9 and qos[24:].count('gpu_unlimited') == 7
    assert P.model_slots('L40S') == 14
    conf.write_text('RTX6000 rtx6000_unlimited eight on\n')
    try:
        P.qos_slots()
        raise AssertionError('bad line accepted')
    except ValueError as e:
        assert 'bad line' in str(e)


def _sh(cmd, **env):
    e = dict(os.environ, **env)
    for k in ('QOS', 'QOS_INDEX', 'GPU'):
        if k not in env:
            e.pop(k, None)
    return subprocess.run(['bash', '-c', cmd], cwd=REPO, env=e, capture_output=True, text=True)


def test_submit_lines_of_a_mixed_file():
    """The sbatch lines of a mixed submit file (RTX6000 and L40S jobs interleaved), through submit_gpu.sh --dry-run
    with each line's QOS: partition, pin and every other flag as before; RTX6000 2 : 1, L40S gpu_advanced."""
    gpus = ['RTX6000', 'L40S', 'RTX6000', 'RTX6000', 'L40S', 'RTX6000', 'RTX6000', 'RTX6000', 'L40S']
    jobs = P.assign_qos([_job(g, 1.0) for g in gpus])
    lines = [MS.line_of(i, j) for i, j in enumerate(jobs)]
    q = [x.split()[8] for x in lines]
    U, A = 'rtx6000_unlimited', 'rtx6000_advanced'
    assert [x for x, g in zip(q, gpus) if g == 'RTX6000'] == [U, A, U, U, A, U]
    assert [x for x, g in zip(q, gpus) if g == 'L40S'] == ['gpu_advanced'] * 3
    assert len(MS.line_of(0, _job('L40S', 1.0)).split()) == 8            # no QOS set: the 6-argument form
    sb = []
    for x in lines:
        f = x.split()
        p = _sh('bash scripts/sbatch/submit_gpu.sh scripts/sbatch/stage_d_pack.sbatch --dry-run', GPU=f[2], QOS=f[8],
                TIME=f[3])
        assert p.returncode == 0, p.stderr
        sb.append(p.stdout.strip())
    for x, g, qq in zip(sb, gpus, q):
        part = 'aoraki_gpu_RTX6000' if g == 'RTX6000' else 'aoraki_gpu_L40'
        pin = '' if g == 'RTX6000' else ' --constraint=l40s'
        assert x == (f'sbatch --partition={part} --qos={qq}{pin} --time=01:00:00 --export=ALL,GPU_TYPE={g} '
                     'scripts/sbatch/stage_d_pack.sbatch'), x
    for gpu, qq in (('L40S', 'gpu_unlimited'), ('RTX6000', 'gpu_advanced'), ('RTX6000', 'nope')):
        p = _sh('bash scripts/sbatch/submit_gpu.sh x.sbatch --dry-run', GPU=gpu, QOS=qq)
        assert p.returncode == 2 and 'is not on' in p.stderr and 'sbatch' not in p.stdout
    p = _sh('bash scripts/sbatch/submit_gpu.sh x.sbatch --dry-run', GPU='RTX6000')
    assert p.returncode == 0 and '--qos=rtx6000_unlimited ' in p.stdout   # no QOS: nodes.conf, as before
    assert '[ $# -eq 7 ] && export QOS="$7"' in open(os.path.join(REPO, 'scripts', 'stage_d', 'submit_job.sh')).read()
    # the shell round-robin equals plan.qos_cycle
    p = _sh('source scripts/sbatch/aoraki_gpus.sh; for k in $(seq 0 29); do qos_pick RTX6000 $k; done')
    assert p.stdout.split() == [P.qos_cycle(P.qos_slots()['RTX6000'], k) for k in range(30)]
    # submit_cp10.sh (CP-10 / sweep D lines): QOS_INDEX + call number, PACK chunks; L40S unchanged
    p = _sh('bash scripts/sbatch/submit_cp10.sh GPU=RTX6000 SETTING=main SEED=15 ARMS=a:b:c:d PACK=1 QOS_INDEX=1 '
            '--dry-run')
    assert p.returncode == 0, p.stdout + p.stderr
    assert [x.split()[2] for x in p.stdout.splitlines() if x.startswith('sbatch')] == [f'--qos={A}', f'--qos={U}']
    p = _sh('bash scripts/sbatch/submit_cp10.sh GPU=L40S SETTING=main SEED=15 ARMS=a PACK=1 QOS_INDEX=4 --dry-run')
    assert '--qos=gpu_advanced --constraint=l40s ' in p.stdout


def test_sweep_safe_ignores_14_days(tmp_path):
    from test_stage_d import _final_record, _smoke_file
    out = tmp_path / 'out'
    out.mkdir()
    env = dict(os.environ, STAGE_D_B4_RECORD=_final_record(tmp_path), STAGE_D_SUBMIT_DIR=str(out))
    ms = os.path.join(REPO, 'scripts/stage_d/make_submit.py')
    smoke = _smoke_file(tmp_path, s=400.0)          # 400 s per round: the full plan is far over 14 days
    run = lambda *a: subprocess.run([PY, ms] + list(a), cwd=REPO, env=env, capture_output=True, text=True)  # noqa
    p = run('--smoke', smoke)
    assert p.returncode == 5 and 'no submit file written' in p.stdout and not (out / 'submit_all.sh').exists()
    p = run('--smoke', smoke, '--sweep-safe')
    assert p.returncode == 0, p.stdout[-3000:]
    assert 'full plan: overall expected wall-clock' in p.stdout and '> 14 days' in p.stdout
    assert 'what would need cutting' in p.stdout
    safe = (out / 'submit_safe.sh').read_text().splitlines()
    assert safe and (out / 'sweep_pins.json').exists()
    assert {x.split()[8] for x in safe if x.split()[2] == 'RTX6000'} == {'rtx6000_unlimited', 'rtx6000_advanced'}
    assert {x.split()[8] for x in safe if x.split()[2] == 'L40S'} <= {'gpu_advanced'}
    assert 'SAFE QOS on RTX6000 (round-robin by MaxJobsPU; 12 concurrent)' in p.stdout
    p = run('--smoke', smoke, '--sweep-safe')        # a second --sweep-safe keeps the pins of the first
    assert p.returncode == 0 and 'groups keep the device model pinned in' in p.stdout


def test_rtx_first_packing():
    pf = lambda ds, g: P.pack_for(ds, ['fedra'], 'RTX6000', {(ds, 'fedra'): g} if g else {}, {}, {})[0]  # noqa
    assert [pf('cifar100', g) for g in (8.0, 28.0, 32.0, 50.0, 90.0)] == [3, 3, 2, 1, 1]
    assert [pf('domainnet121', g) for g in (20.0, 43.0)] == [3, 1]
    assert [pf('ledgar', g) for g in (20.0, 42.0, 50.0)] == [2, 2, 1]
    assert [pf('natural_instruction', g) for g in (25.0, 57.0)] == [2, 1] and pf('dolly15k', 40.0) == 2
    assert pf('cifar100', None) == 1
    W = 'fedhera_prismagg_m2'
    meas = {}
    for j in P.R.jobs(W, check=False, blocks=('P',)):
        for g in P.GPUS:
            meas[(j['setting_key'], P.R.timing_arm(j['arm']), g)] = (10.0, 't')
    pk = {(j['dataset'], j['arm']): 10.0 for j in P.R.jobs(W, check=False, blocks=('P',))}
    jobs = P.build(W, meas, allow_proxy=True, pk=pk, blocks=('P',))
    assert {j['gpu'] for j in jobs} == {'RTX6000'}
    assert max(len(j['runs']) for j in jobs if j['dataset'] == 'cifar100') == 3
    assert max(len(j['runs']) for j in jobs if j['dataset'] == 'ledgar') == 2
    u = (jobs[0]['dataset'], jobs[0]['setting_key'], jobs[0]['seed'])
    pinned = P.build(W, meas, allow_proxy=True, pk=pk, blocks=('P',), pins={u: 'L40S'})
    assert {j['gpu'] for j in pinned if (j['dataset'], j['setting_key'], j['seed']) == u} == {'L40S'}
    assert {j['gpu'] for j in pinned if (j['dataset'], j['setting_key'], j['seed']) != u} == {'RTX6000'}
    lines = []
    MS.pack_report(jobs, pk, out=lines.append)
    assert any(x.startswith('| cifar100 | RTX6000 | 3 |') and x.endswith('| 30.0 |') for x in lines), lines


# ------------------------------------------------------------------ LEDGAR micro-batching (amendment 2026-12-24b)
def _tiny_bert(p):
    from peft import LoraConfig, get_peft_model
    from transformers import BertConfig, BertForSequenceClassification
    import torch
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
                     num_labels=5, hidden_dropout_prob=p, attention_probs_dropout_prob=p, max_position_embeddings=64)
    return get_peft_model(BertForSequenceClassification(cfg),
                          LoraConfig(r=4, lora_alpha=4, target_modules=['query', 'value'], lora_dropout=p, bias='none',
                                     task_type='SEQ_CLS'))


def _batch(n=37):
    import torch
    torch.manual_seed(1)
    b = {'input_ids': torch.randint(0, 100, (n, 20)), 'attention_mask': torch.ones(n, 20, dtype=torch.long),
         'labels': torch.randint(0, 5, (n,))}
    b['attention_mask'][:5, 15:] = 0
    return b


def test_micro_backward_equals_full_batch():
    """Gradient of one batch: chunks of 16, 7 and 1 rows equal one chunk (m >= n, the same full-batch dropout) within
    fp tolerance, with dropout 0.1 on every BERT and LoRA dropout; the RNG state afterwards is identical whatever the
    chunk size; with dropout 0 the chunked gradient equals the stock model(**batch).loss.backward(); under
    non-reentrant activation checkpointing (fedplora's plora_recompute) the recomputation reuses the masks."""
    import torch
    import torch.utils.checkpoint as cp
    from utils.micro_batch import micro_backward
    b = _batch()

    def run(p, m, ckpt=False):
        mod = _tiny_bert(p)
        mod.train()
        if ckpt:
            for layer in mod.base_model.model.bert.encoder.layer:
                f = layer.forward
                layer.forward = (lambda f: lambda *a, **k: cp.checkpoint(f, *a, use_reentrant=False, **k))(f)
        torch.manual_seed(5)
        loss = micro_backward(mod, b, m, lambda x: x.backward())
        return loss, {n: q.grad.clone() for n, q in mod.named_parameters() if q.grad is not None}, torch.get_rng_state()
    l0, g0, r0 = run(0.1, None)
    assert any('lora' in k for k in g0)
    for m, ck in ((16, False), (7, False), (1, False), (None, True), (7, True)):
        l1, g1, r1 = run(0.1, m, ck)
        assert torch.allclose(l1, l0, rtol=1e-5, atol=1e-6) and torch.equal(r1, r0)
        for k in g0:
            assert torch.allclose(g1[k], g0[k], rtol=1e-4, atol=1e-6), (m, ck, k)
    mod = _tiny_bert(0.0)
    mod.train()
    mod(**b).loss.backward()
    gs = {n: q.grad.clone() for n, q in mod.named_parameters() if q.grad is not None}
    _, g8, _ = run(0.0, 8)
    for k in gs:
        assert torch.allclose(g8[k], gs[k], rtol=1e-4, atol=1e-7), k
    # dropout is active (a different seed gives a different gradient)
    mod = _tiny_bert(0.1)
    mod.train()
    torch.manual_seed(6)
    micro_backward(mod, b, None, lambda x: x.backward())
    assert any(not torch.allclose(q.grad, g0[n]) for n, q in mod.named_parameters() if n in g0)


def test_lora_tuning_micro_equals_one_chunk(monkeypatch):
    """The engines' local training (LocalUpdateExactFreeze.lora_tuning, AdamW, 3 steps): train_micro_batch 3 gives
    the same LoRA weights as one chunk (train_micro_batch >= batch) within fp tolerance, and leaves the RNG where one
    chunk leaves it; the key is refused off LEDGAR and for negative values."""
    import argparse
    import copy
    import torch
    import pytest
    sys.path.insert(0, REPO)
    from algorithms.engine.ffm_prism import LocalUpdateExactFreeze, train_micro_of
    b = _batch(30)
    rows = [{k: v[i] for k, v in b.items()} for i in range(30)]
    net = _tiny_bert(0.1)

    class _Log:
        def info(self, *a, **k):
            pass

    def run(m):
        args = argparse.Namespace(lora_layer=2, heterogeneous_group0_lora=2, local_lr=1e-2, tau=1, logger=_Log(),
                                  block_ids_list=[[0, 1]], train_micro_batch=m, data_type='text', dataset='ledgar')
        s = LocalUpdateExactFreeze.__new__(LocalUpdateExactFreeze)
        s.args = args
        torch.manual_seed(3)
        loader = torch.utils.data.DataLoader(rows, batch_size=10, shuffle=True)
        sd, loss, _ = s.lora_tuning(copy.deepcopy(net), loader, args, 0, 0, 0, 0)
        return {k: v.clone() for k, v in sd.items() if 'lora' in k}, loss, torch.get_rng_state()
    a, la, ra = run(1000)
    c, lc, rc = run(3)
    assert torch.equal(ra, rc) and abs(la - lc) < 1e-5
    assert all(torch.allclose(a[k], c[k], rtol=1e-4, atol=1e-6) for k in a)
    assert any(not torch.equal(a[k], net.state_dict()[k]) for k in a if 'lora_B' in k)     # it trained
    for bad in (argparse.Namespace(train_micro_batch=4, data_type='text', dataset='dolly15k'),
                argparse.Namespace(train_micro_batch=4, data_type='image', dataset='cifar100'),
                argparse.Namespace(train_micro_batch=-1, data_type='text', dataset='ledgar')):
        with pytest.raises(ValueError):
            train_micro_of(bad)
    assert train_micro_of(argparse.Namespace()) == 0


def test_ledgar_configs_micro_and_smoke_fim():
    """Every LEDGAR Stage D run of this repository's engines resolves train_micro_batch 32 (batch 128); the three
    original-engine arms do not have the key (their code and configs are untouched); the LEDGAR smoke wrappers run one
    FIM pass (round 3)."""
    import registry as R
    from mmengine.config import Config
    runs = [j for j in R.jobs('fedhera_prismagg_m2', check=False, blocks=('P', 'S1', 'S2', 'S3', 'S4', 'S5'))
            if j['dataset'] == 'ledgar']
    assert runs
    for j in runs:
        c = Config.fromfile(os.path.join(REPO, 'config', j['config'])).to_dict()
        assert c['batch_size'] == 128
        if c.get('method') == 'ffm_fedavg':
            assert 'train_micro_batch' not in c and j['arm'].endswith('_original'), j
        else:
            assert c['train_micro_batch'] == 32, j
    assert {j['arm'] for j in runs if j['arm'].endswith('_original')} == \
        {'fedhello_original', 'exclusive_original', 'straggler_original'}
    w = open(os.path.join(REPO, 'config/experiments/stage_c_smoke/ledgar/pat10_roc631/sc_fedra.py')).read()
    assert 'fim_prior_epoch = 1\nfim_every_iter = 2\n' in w
    import glob
    other = [f for f in glob.glob(os.path.join(REPO, 'config/experiments/stage_c_smoke/*/*/*.py')) if '/ledgar/' not in f]
    assert other and not [f for f in other if 'fim_prior_epoch' in open(f).read()]


# ------------------------------------------------------------------ NI / Dolly evaluation memory
def test_isolated_pass_is_kept_out_of_the_peak(monkeypatch):
    """The smoke's unchunked comparison pass is recorded under 'eval_compare' only: not in the enclosing 'eval' phase,
    not in the run's overall peak (peak_gb, which sizes the packing); caches are freed on both sides."""
    import utils.mem as M
    state = {'alloc': 0.0, 'res': 0.0, 'max_a': 0.0, 'max_r': 0.0, 'empty': 0}

    def use(a, r):
        state['alloc'], state['res'] = a, r
        state['max_a'], state['max_r'] = max(state['max_a'], a), max(state['max_r'], r)
    G = 2 ** 30
    monkeypatch.setattr(M, '_cuda', lambda: True)
    monkeypatch.setattr(M.torch.cuda, 'max_memory_allocated', lambda *a: state['max_a'] * G)
    monkeypatch.setattr(M.torch.cuda, 'max_memory_reserved', lambda *a: state['max_r'] * G)

    def reset(*a):
        state['max_a'], state['max_r'] = state['alloc'], state['res']

    def empty():
        state['empty'] += 1
        state['res'] = state['alloc']
    monkeypatch.setattr(M.torch.cuda, 'reset_peak_memory_stats', reset)
    monkeypatch.setattr(M.torch.cuda, 'empty_cache', empty)
    T = M.PhaseMem()
    T.start_round()
    T.begin('eval')
    use(10.0, 20.0)
    with T.sub('generate'):
        use(12.0, 25.0)
    use(5.0, 25.0)
    n0 = state['empty']
    with T.isolated('eval_compare'):
        use(40.0, 70.0)
        use(5.0, 70.0)
    assert state['empty'] == n0 + 2
    use(6.0, 8.0)
    T.end('eval')
    assert T.run_max['eval']['peak_reserved_gb'] == 25.0 and T.run_max['generate']['peak_reserved_gb'] == 25.0
    assert T.run_max['eval_compare']['peak_reserved_gb'] == 70.0
    assert T.overall['peak_reserved_gb'] == 25.0 and T.overall['peak_alloc_gb'] == 12.0
    row = T.take()
    assert 'eval_compare' not in row['phases'] and row['isolated']['eval_compare']['peak_alloc_gb'] == 40.0


import pytest  # noqa: E402


@pytest.mark.parametrize('arm', ['fedprism', 'fedhera_m2', 'fedplora'])
def test_ledgar_engine_micro_equals_one_chunk(tmp_path, arm):
    """Real LEDGAR runs through main.py, the real configs and the tiny fixture (batch 4, 2 rounds, FIM in round 1):
    train_micro_batch 1 (every row alone) against the config's 32 (one chunk of the batch of 4, the same full-batch
    dropout): every round's training loss and test macro-F1 agree within fp tolerance."""
    import json
    sys.path.insert(0, os.path.join(REPO, 'tests'))
    import stage_c_fixtures as fx
    from test_stage_c import run_main
    env = fx.build(str(tmp_path / 'fx'))
    p0, rd0 = run_main(tmp_path / 'one', env, 'ledgar', arm)
    p1, rd1 = run_main(tmp_path / 'micro', env, 'ledgar', arm, extra='train_micro_batch = 1\n')
    for p in (p0, p1):
        assert p.returncode == 0, p.stderr[-3000:]
    r0 = [json.loads(x) for x in open(os.path.join(rd0, 'rounds.jsonl')) if x.strip()]
    r1 = [json.loads(x) for x in open(os.path.join(rd1, 'rounds.jsonl')) if x.strip()]
    assert len(r0) == len(r1) == 2
    for a, b in zip(r0, r1):
        assert abs(a['train_loss'] - b['train_loss']) <= 1e-4 * max(1.0, abs(a['train_loss'])), (a, b)
    e0 = [json.loads(x) for x in open(os.path.join(rd0, 'eval.jsonl')) if x.strip()]
    e1 = [json.loads(x) for x in open(os.path.join(rd1, 'eval.jsonl')) if x.strip()]
    assert [e.get('test_acc') for e in e0] == pytest.approx([e.get('test_acc') for e in e1], abs=1e-6)
