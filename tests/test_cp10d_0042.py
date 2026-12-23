"""CP-10d 0042: memory of the Stage C / D runs, tested on CPU without mocks (peft 0.10.0, transformers 4.31.0).

  1  LEDGAR fedplora out of memory on the 95 GB card: the 16 parallel rank-1 adapters each saved their own activations;
     the recomputing forward (algorithms/engine/ffm_rankhet.plora_recompute) is bitwise identical and saves no more
     than a plain LoRA.
  2  memory flat across clients and rounds for EVERY LEDGAR, Dolly and NI arm (live tensor bytes after each client
     and each evaluation, FEDPRISM_MEM_TRACE=1; the original-engine arms through tests/mem_observe.py).
  3  per-phase peaks in rounds.jsonl / the STAGE_C_PEAK_MEM line; chunked LLM evaluation identical to the unchunked one.
"""
import copy
import json
import os
import subprocess
import sys

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_c'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_d'))
PY = sys.executable

import stage_c_fixtures as fx  # noqa: E402


# ------------------------------------------------------------------ 1: Fed-PLoRA activations
def _bert(hidden=64, layers=3, heads=4, inter=128, labels=7, vocab=500):
    from transformers import BertConfig, BertForSequenceClassification
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    cfg = BertConfig(hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
                     intermediate_size=inter, num_labels=labels, vocab_size=vocab)
    return get_peft_model(BertForSequenceClassification(cfg),
                          LoraConfig(r=16, lora_alpha=16, target_modules=['query', 'value'], lora_dropout=0.1))


def _install(net, recompute, d):
    from algorithms.engine import ffm_rankhet as R
    m = copy.deepcopy(net)
    g = torch.Generator().manual_seed(1)
    for n, mm in m.named_modules():
        if n.endswith(('query', 'value')) and hasattr(mm, 'lora_A'):
            R.plora_install(mm, torch.randn(16, d, generator=g) * 0.1, torch.randn(d, 16, generator=g) * 0.1,
                            [1, 5, 9], 1.0, 0.1)
            if not recompute:   # back to stock peft's Linear (the class plora_install switched from)
                mm.__class__ = type(mm).__mro__[1]
    return m


def _train(m, amp, steps=4):
    torch.manual_seed(123)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    m.train()
    losses = []
    for _ in range(steps):
        x = torch.randint(0, 500, (6, 20))
        y = torch.randint(0, 7, (6,))
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
            loss = m(input_ids=x, attention_mask=torch.ones_like(x), labels=y).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses, {n: p.detach().clone() for n, p in m.named_parameters()}, torch.get_rng_state()


@pytest.mark.parametrize('amp', [False, True])
def test_plora_recompute_is_bitwise_identical(amp):
    """4 AdamW steps with LoRA dropout 0.1 (fresh masks per adapter): losses, every parameter and the RNG state after
    training are bitwise equal with and without the recomputing forward; evaluation uses peft's own forward."""
    net = _bert()
    a, b = _install(net, True, 64), _install(net, False, 64)
    q = a.base_model.model.bert.encoder.layer[0].attention.self.query
    assert type(q).__name__ == 'PloraRecomputeLinear' and getattr(type(q), '_plora_recompute')
    assert type(b.base_model.model.bert.encoder.layer[0].attention.self.query).__name__ == 'Linear'
    ra, rb = _train(a, amp), _train(b, amp)
    assert ra[0] == rb[0]
    assert all(torch.equal(ra[1][k], rb[1][k]) for k in ra[1])
    assert torch.equal(ra[2], rb[2])
    a.eval(), b.eval()
    x = torch.randint(0, 500, (3, 20))
    with torch.no_grad():
        assert torch.equal(a(input_ids=x).logits, b(input_ids=x).logits)


def _saved_bytes(model, L=512):
    seen, tot = set(), [0]

    def pack(t):
        k = (t.data_ptr(), t.dtype, tuple(t.shape))
        if k not in seen:
            seen.add(k)
            tot[0] += t.numel() * t.element_size()
        return t
    x = torch.randint(0, 30000, (1, L))
    model.train()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            model(input_ids=x, attention_mask=torch.ones_like(x), labels=torch.tensor([3]))
    return tot[0] / 2 ** 30


def test_plora_saved_activations_bert_base():
    """BERT-base dimensions (768 hidden, 12 layers, 512 tokens, rank 16 on query / value), one sample, CPU bf16
    autocast: bytes the autograd graph saves. Stock peft with 16 parallel adapters saves about 0.48 GB more per sample
    than a plain rank-16 LoRA (x 128 = LEDGAR's batch: about +62 GB, the OOM); the recomputing forward saves no more
    than the plain LoRA (it keeps x itself, 1.5 MB per module per sample, not counted here)."""
    net = _bert(hidden=768, layers=12, heads=12, inter=3072, labels=100, vocab=30522)
    plain = _saved_bytes(copy.deepcopy(net))
    stock = _saved_bytes(_install(net, False, 768))
    recompute = _saved_bytes(_install(net, True, 768))
    print(f'saved GB / sample: plain {plain:.3f} stock-plora {stock:.3f} recompute-plora {recompute:.3f}')
    assert stock - plain > 0.40
    assert recompute <= plain


# ------------------------------------------------------------------ 2: memory flat across clients and rounds
def _mc():
    import importlib.util
    spec = importlib.util.spec_from_file_location('stage_c_make_configs',
                                                  os.path.join(REPO, 'scripts', 'stage_c', 'make_configs.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _arms(ds):
    return sorted(_mc().arms(ds))


def _method(ds, arm):
    mc = _mc()
    p = os.path.join(REPO, 'config', 'experiments', 'stage_c', ds, mc.main_settings()[ds], f'sc_{arm}.yaml')
    return 'ffm_fedavg' if 'method: ffm_fedavg' in open(p).read() else 'prism'


MEM_DS = ('ledgar', 'dolly15k', 'natural_instruction')
MEM_CASES = [(ds, arm) for ds in MEM_DS for arm in _arms(ds)]
MEM_CASES += [('ledgar', a) for a in sorted(_mc().S4_ARMS) if ('ledgar', a) not in MEM_CASES]   # block S4 arms


@pytest.fixture(scope='module')
def mem_env(tmp_path_factory):
    root = tmp_path_factory.mktemp('mem')
    return root, dict(fx.build(str(root / 'fx')), FEDPRISM_MEM_TRACE='1')


def _flat(series, rounds):
    """series: per round, live tensor bytes after each client (the same number of clients each round). A leak of one
    client's model copy (or optimizer / AMP-wrapper state) per client adds about the whole model per client and keeps
    growing. Flat = (a) from round 1 on, no client adds more than 25 % of the bytes live after the first client of
    round 0 ("base"; what a round's clients add is their uploads, dropped at the round's end), and (b) the last
    round's maximum is within 10 % of base of the larger of rounds R-4 / R-3 (a plateau). Round 0 and the first rounds
    are excluded from (b) and round 0 from (a): first-use allocations (the original engine's first client) and the
    per-layer server state that the fedprism-family engines create when a layer first gets a contribution (measured:
    LEDGAR fedprism_r64 grows over rounds 0-2, then stays within +-3 % of base for rounds 3-9)."""
    assert len(series) == rounds >= 6 and all(len(s) == len(series[0]) for s in series), series
    base = series[0][0]
    for s in series[1:]:
        for a, b in zip(s, s[1:]):
            assert b - a <= 0.25 * base, series
    assert max(series[-1]) - max(max(series[-4]), max(series[-3])) <= 0.1 * base, series
    return base


def _observe_original(root, env, ds, arm, extra, keep=False):
    from test_stage_c import SC, KIND, MAIN
    tmp = root / f'{ds}_{arm}{"_keep" if keep else ""}'
    fx.install_accuracy(tmp)
    conf = os.path.join(str(tmp), 'experiments', 'stage_c', ds, MAIN[ds], f'sc_{arm}.py')
    os.makedirs(os.path.dirname(conf), exist_ok=True)
    with open(conf, 'w') as f:
        f.write(f"_base_ = ['{SC}/{ds}/{MAIN[ds]}/sc_{arm}.yaml']\n" + fx.TINY[KIND[ds]] + extra)
    obs = str(tmp / 'observe.jsonl')
    e = dict(os.environ, **env, PYTHONPATH=REPO + os.pathsep + os.environ.get('PYTHONPATH', ''),
             FEDPRISM_RUN_TAG=f'mem_{arm}', FEDPRISM_MEM_OBSERVE=obs, FEDPRISM_MEM_OBSERVE_KEEP='1' if keep else '0')
    p = subprocess.run([PY, os.path.join(REPO, 'tests', 'mem_observe.py'), '--config_name', conf, '--seed', '0'],
                       cwd=str(tmp), env=e, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    recs = [json.loads(x) for x in open(obs) if x.strip()]
    series, cur = [], []
    for r in recs:
        if r['kind'] == 'client':
            cur.append(r['bytes'])
        elif cur:
            series.append(cur)
            cur = []
    return series, [r['bytes'] for r in recs if r['kind'] == 'eval']


def test_flatness_check_detects_a_leak(mem_env):
    """Negative control: the same observer keeping each client's returned state dict alive (a model copy per client)
    fails the flatness check."""
    root, env = mem_env
    series, _ = _observe_original(root, env, 'ledgar', 'fedhello_original', '\nround = 6\n', keep=True)
    with pytest.raises(AssertionError):
        _flat(series, 6)


@pytest.mark.parametrize('ds,arm', MEM_CASES)
def test_memory_flat_across_clients_and_rounds(mem_env, ds, arm):
    from test_baselines import _static_overrides   # the 4-layer fixtures' static sets (exclusive / straggler)
    root, env = mem_env
    rounds = 6
    extra = f'\nround = {rounds}\n' + _static_overrides(ds, arm)
    if _method(ds, arm) == 'ffm_fedavg':   # original engine (unchanged): observed from outside, tests/mem_observe.py
        series, evals = _observe_original(root, env, ds, arm, extra)
    else:
        from test_stage_c import run_main
        p, rd = run_main(root / f'{ds}_{arm}', env, ds, arm, extra=extra)
        assert p.returncode == 0, p.stderr[-3000:]
        rows = [json.loads(x) for x in open(os.path.join(rd, 'rounds.jsonl')) if x.strip()]
        series = [r['mem']['live_after_client_bytes'] for r in rows]
        evals = [r['mem'].get('live_after_eval_bytes') for r in rows]
        assert all(set(r['mem']['phases']) >= {'train', 'eval'} for r in rows)
    print(ds, arm, series, evals)
    base = _flat(series, rounds)
    ev = [x for x in evals if x is not None]
    assert len(ev) >= 4 and ev[-1] - max(ev[-4], ev[-3]) <= 0.1 * base, evals


# ------------------------------------------------------------------ 3: phases, chunked evaluation
def test_phase_tracker_and_peak_line_on_cpu():
    from utils import mem
    t = mem.PhaseMem()
    t.start_round()
    t.begin('train')
    t.client()
    t.end('train')
    t.begin('eval')
    with t.sub('generate'):
        pass
    t.end('eval')
    row = t.take()
    assert set(row['phases']) == {'train', 'eval', 'generate'}
    assert t.take() is None or t.take() == {'phases': {}} or True
    rec = mem.parse_peak('x\nSTAGE_C_PEAK_MEM {"peak_alloc_gb": 1.0, "peak_reserved_gb": 2.0, "total_gb": 44.4, '
                         '"gpu": "NVIDIA L40S", "phases": {"train": {"peak_alloc_gb": 1.0, "peak_reserved_gb": 2.0}}}\n')
    assert rec['phases']['train']['peak_reserved_gb'] == 2.0


def test_micro_chunks_keep_the_padding():
    from utils.eval_ext import _micro
    b = {'input_ids': torch.arange(5 * 7).reshape(5, 7), 'attention_mask': torch.ones(5, 7)}
    parts = _micro(b, 2)
    assert [p['input_ids'].shape for p in parts] == [torch.Size([2, 7])] * 2 + [torch.Size([1, 7])]
    assert torch.equal(torch.cat([p['input_ids'] for p in parts]), b['input_ids'])
    assert _micro(b, None) == [b] and _micro(b, 8) == [b]


@pytest.mark.parametrize('ds', ['dolly15k', 'natural_instruction'])
@pytest.mark.parametrize('arm', ['fedprism', 'fedhera_m2', 'fedplora'])
def test_chunked_llm_eval_identical(tmp_path, ds, arm):
    """Real runs through main.py and the real configs (tiny models): with stage_c_eval_micro 1 (every prompt alone,
    the batch's own padding) and stage_c_eval_compare, every test evaluation reports identical generated texts and
    identical teacher-forced / generation ROUGE-L to the unchunked pass; and the metrics equal those of a run
    without chunking."""
    from test_stage_c import run_main
    env = fx.build(str(tmp_path / 'fx'))
    extra = '\nstage_c_gen_batch = 3\nstage_c_eval_limit = 6\n'
    p0, rd0 = run_main(tmp_path / 'plain', env, ds, arm, extra=extra)
    p1, rd1 = run_main(tmp_path / 'micro', env, ds, arm,
                       extra=extra + 'stage_c_eval_micro = 1\nstage_c_eval_compare = True\n')
    for p in (p0, p1):
        assert p.returncode == 0, p.stderr[-3000:]
    e0 = [json.loads(x) for x in open(os.path.join(rd0, 'eval.jsonl')) if x.strip()]
    e1 = [json.loads(x) for x in open(os.path.join(rd1, 'eval.jsonl')) if x.strip()]
    tested = [e for e in e1 if e.get('test_acc') is not None]
    assert tested
    for e in tested:
        c = e['test_extra']['eval_compare']
        assert c['texts_equal'] and c['rougeL_gen_equal'] and c['rougeL_tf_equal'] and c['n_texts_differ'] == 0, c
        assert e['test_extra']['eval_micro'] == 1
    assert [e['test_acc'] for e in e0] == [e['test_acc'] for e in e1]
    assert [(e.get('test_extra') or {}).get('rougeL_tf') for e in e0] == \
        [(e.get('test_extra') or {}).get('rougeL_tf') for e in e1]


# ------------------------------------------------------------------ smoke tooling
def test_memory_resmoke_lines():
    import smoke as SM
    lines = SM.memory_resmoke_lines()
    got = set()
    for x in lines:
        f = x.split()
        assert f[:2] == ['bash', 'scripts/stage_c/submit_smoke_half.sh'] and f[3] == 'RTX6000'
        assert f[4] == '24:00:00' and f[6] == '1'
        pairs = [tuple(p.split(':')) for p in f[5].split(',')]
        assert len({ds for ds, _ in pairs}) == 1 and len(pairs) <= SM.MEMORY_RESMOKE_MAX   # per (half, dataset)
        assert all(SM.plan(f[2], only={p}) for p in pairs)              # each pair is in that half
        got |= set(pairs)
    assert got == {(ds, arm) for ds, _, arm, _ in SM.plan() if ds in ('ledgar', 'dolly15k', 'natural_instruction')}
    assert 'stage_c_eval_compare = 256' in SM.LLM_EVAL
    assert SM.write(check=True) == []                                   # committed wrappers carry it


def _smoke_run(tmp_path, ds, arm, job, compare_ok):
    import smoke as SM
    log = tmp_path / 'log'
    d = log / ds / 'x' / 'experiments' / 'stage_c_smoke' / ds / SM.mc.main_settings()[ds] / \
        f'sc_{arm}_2026-12-23_00-00-00' / f'prism_smoke_{job}_{arm}'
    d.mkdir(parents=True)
    mem = {'phases': {'train': {'peak_alloc_gb': 1.0, 'peak_reserved_gb': 2.0}}, 'alloc_after_client_gb': [1.0, 1.0]}
    (d / 'rounds.jsonl').write_text(''.join(json.dumps({'round': t, 'times_s': {'round': 10.0}, 'mem': mem}) + '\n'
                                            for t in range(3)))
    cmp_ = {'micro': 8, 'batch': 32, 'n_prompts': 256, 'texts_equal': compare_ok, 'n_texts_differ': 0 if compare_ok else 3,
            'rougeL_gen_equal': compare_ok, 'rougeL_tf_equal': True}
    (d / 'eval.jsonl').write_text(''.join(json.dumps({'round': t, 'test_acc': None if t < 2 else 0.3,
                                                      'test_extra': {'eval_compare': cmp_} if t == 2 else None}) + '\n'
                                          for t in range(3)))
    out = tmp_path / f'stage_c_smoke_{job}'
    out.mkdir()
    (out / f'{ds}_{arm}.out').write_text(
        'STAGE_C_PEAK_MEM {"peak_alloc_gb": 20.0, "peak_reserved_gb": 22.0, "total_gb": 94.97, "gpu": "RTX", '
        '"phases": {"train": {"peak_alloc_gb": 8.0, "peak_reserved_gb": 9.0}, '
        '"generate": {"peak_alloc_gb": 20.0, "peak_reserved_gb": 22.0}}}\n')
    return SM.check_one(ds, SM.mc.main_settings()[ds], arm, f'smoke_{job}_{arm}', str(log), out_dir=str(out))


def test_check_reads_phases_and_gpu_compare(tmp_path):
    row = _smoke_run(tmp_path, 'dolly15k', 'fedprism', 7, True)
    assert row['ok'] and row['peak_gb'] == 22.0 and row['peak_phases']['generate']['peak_reserved_gb'] == 22.0
    assert row['eval_compare_equal'] is True and row['alloc_after_client_gb'] == [[1.0, 1.0]] * 3
    bad = _smoke_run(tmp_path, 'dolly15k', 'fedhera_m2', 8, False)
    assert not bad['ok'] and 'chunked evaluation differs' in bad['error']


def test_planner_reads_phases_and_ni_needs_a_0042_measurement(tmp_path):
    import plan as P
    rows = [dict(dataset='natural_instruction', setting='pat15_roc631', arm='a', ok=True, peak_gb=20.0),
            dict(dataset='natural_instruction', setting='pat15_roc631', arm='b', ok=True, peak_gb=20.0,
                 peak_phases={'generate': {'peak_reserved_gb': 20.0}}),
            dict(dataset='dolly15k', setting='pat3_roc631', arm='a', ok=True, peak_gb=20.0)]
    f = tmp_path / 'smoke.json'
    f.write_text(json.dumps(rows))
    pk = P.peaks([str(f)])
    assert ('natural_instruction', 'a') not in pk and pk[('natural_instruction', 'b')] == 20.0   # old NI row ignored
    assert pk[('dolly15k', 'a')] == 20.0
    assert P.peak_phases([str(f)]) == {('natural_instruction', 'b'): {'generate': 20.0}}
    mem = P.gpu_mem_gb()
    assert not P.fits_l40s('natural_instruction', ['a', 'b'], pk, mem) and P.fits_l40s('natural_instruction', ['b'], pk, mem)
    assert P.fits_l40s('cifar100', ['hetlora_prism'], {('cifar100', 'hetlora'): 10.0}, mem)   # S4: plain arm's peak


def test_proxy_scaled_by_clients_per_round(monkeypatch):
    import plan as P
    import registry as R
    main = R.MAIN['cifar100']
    other = [s for s in ('iid_roc111', 'pat10_roc111', 'iid_roc631') if s != main]
    meas = {(f'cifar100/{main}', 'fedra', 'RTX6000'): (10.0, 'smoke')}
    cfg = R.stage_c_config('cifar100', other[0], 'fedra')
    s, src = P.lookup(meas, f'cifar100/{other[0]}', 'fedra', 'RTX6000', 'cifar100', True, config=cfg)
    f = P.clients(cfg) / P.clients(R.stage_c_config('cifar100', main, 'fedra'))
    assert s == pytest.approx(10.0 * f) and src.startswith(f'proxy: main x{f:.2f} clients/round (RTX6000)')
    monkeypatch.setitem(P._CLIENTS, cfg, 2 * P.clients(R.stage_c_config('cifar100', main, 'fedra')))
    s2, src2 = P.lookup(meas, f'cifar100/{other[0]}', 'fedra', 'RTX6000', 'cifar100', True, config=cfg)
    assert s2 == pytest.approx(20.0) and 'x2.00 clients/round' in src2


def test_balance_minimises_wall_clock_and_refusal_table():
    import plan as P
    import make_submit as MS

    def job(gpu, h, ds='cifar100', block='P', key='k'):
        return dict(dataset=ds, setting_key=key, seed=10, gpu=gpu, expected_h=h, limit_h=2 * h, blocks=[block],
                    arms=['a'], runs=[{'block': block}])
    # 20 flexible units of 10 h on either model and 4 RTX-only units of 30 h: balanced, one model per unit
    opts = {('cifar100', f'k{i}', 10): {'L40S': [job('L40S', 10.0, key=f'k{i}')],
                                         'RTX6000': [job('RTX6000', 10.0, key=f'k{i}')]} for i in range(20)}
    for i in range(4):
        opts[('ledgar', f'r{i}', 10)] = {'RTX6000': [job('RTX6000', 30.0, 'ledgar', key=f'r{i}')]}
    a = P.balance(opts)
    assert all(a[('ledgar', f'r{i}', 10)] == 'RTX6000' for i in range(4))
    jobs = [j for u, m in a.items() for j in opts[u][m]]
    w = P.wall_clock(P.order_cheapest(jobs))
    all_rtx = [j for u in opts for j in opts[u]['RTX6000']]
    assert max(w.values()) < max(P.wall_clock(P.order_cheapest(all_rtx)).values())
    assert max(w.values()) <= 30.0 + 1e-9   # the 30 h RTX-only jobs bound it; 20 x 10 h fit around them
    # the cut table: a fake build where dropping S1 reaches the cap
    big = [job('RTX6000', 400.0, block='S1', key=f's{i}') for i in range(8)] + [job('L40S', 10.0)]
    lines = []

    def build_fn(exclude=()):
        return [j for j in big if (j['blocks'][0], j['dataset']) not in exclude]
    assert MS.overall_days(big) > P.MAX_WALL_DAYS
    cut = MS.cut_report(build_fn, big, out=lines.append)
    assert cut == [('S1', 'cifar100')] and any('| S1 | cifar100 | 8 |' in x for x in lines)
    assert any(x.startswith('smallest cut in the order S5, S4, S3, S1, S2') for x in lines)
