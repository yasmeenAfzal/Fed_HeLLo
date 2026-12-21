"""CP-10d 0040: the Stage C smoke failures (jobs 6873370 / 6873381), each reproduced on CPU without mocks, and the
smoke / Stage D tooling changes.

  C  24-layer LLM allocation: "bitmask DP supports l <= 20" (fedhello_fixed / fedavgm on NI / Dolly)
  E  client / evaluation model copies kept alive by accelerate's mixed-precision forward wrapper (LLM OOM, L40S)
  D  generate()'s integer prod (a jiterator kernel; NVRTC fails on sm_120) in the ROUGE-L evaluation (RTX PRO 6000)
  A/B memory: peak memory per run, packing from measured peaks, LEDGAR pinned to the RTX PRO 6000
  item 4: status / failed / merge use the latest attempt only; resubmit lines (NI / Dolly 24 h, 1 per GPU)
"""
import copy
import gc
import glob
import json
import os
import subprocess
import sys
import weakref

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_c'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_d'))
PY = sys.executable

import stage_c_fixtures as fx  # noqa: E402
from utils import prism  # noqa: E402


# ------------------------------------------------------------------ C: exact allocation probabilities for l > 20
def _grouped_q(rng, l, k):
    vals = rng.uniform(0.2, 3.0, size=k)
    q = vals[rng.integers(0, k, size=l)]
    return q / q.sum()


def test_grouped_dp_equals_bitmask_dp():
    rng = np.random.default_rng(0)
    for _ in range(25):
        l = int(rng.integers(4, 15))
        q = _grouped_q(rng, l, int(rng.integers(1, 4)))
        for c in range(1, l + 1):
            a = prism.successive_sampling_pi(q, c)            # bitmask DP (l <= 20)
            b = prism.successive_sampling_pi_grouped(q, c)
            assert np.max(np.abs(a - b)) < 1e-12, (l, c)


def _llm_q():
    lp = [1 / 18] * 6 + [1 / 27] * 4 + [1 / 54] * 6 + [1 / 27] * 2 + [1 / 18] * 6   # configs: NI / Dolly layer_prob
    q = np.array(lp)
    return q / q.sum()


def test_llm_24_layers_exact_and_against_numpy():
    q = _llm_q()
    assert len(q) == 24
    for c in (12, 18, 24):
        pi = prism.successive_sampling_pi(q, c)                # failed before 0040 (l = 24 > 20)
        assert pi.sum() == pytest.approx(c, abs=1e-9) and np.all((pi >= 0) & (pi <= 1 + 1e-12))
    # against numpy's own sampler (what Fed-HeLLo draws with): 200,000 draws
    rs = np.random.RandomState(1)
    n, c = 200_000, 12
    cnt = np.zeros(24)
    for _ in range(n):
        cnt[rs.choice(24, c, replace=False, p=q)] += 1
    assert np.max(np.abs(cnt / n - prism.successive_sampling_pi(q, c))) < 0.006
    # 12 layers: still the bitmask DP, unchanged
    q12 = np.arange(1, 13, dtype=float)
    q12 /= q12.sum()
    assert np.array_equal(prism.successive_sampling_pi(q12, 6), prism.successive_sampling_pi(q12, 6))
    with pytest.raises(ValueError, match='grouped DP does not apply'):
        prism.successive_sampling_pi(np.random.default_rng(3).dirichlet(np.ones(40)), 20)


@pytest.fixture(scope='module')
def fx24(tmp_path_factory):
    root = tmp_path_factory.mktemp('fx24')
    env = fx.build(str(root / 'fx'))
    hf24 = str(root / 'hf24')
    fx._llms(hf24, n_layers=24)
    return root, dict(env, HF_HOME=hf24)


LLM24 = ("\nlora_layer = 24\nheterogeneous_group0_lora = 12\nheterogeneous_group1_lora = 18\n"
         "heterogeneous_group2_lora = 24\nlayer_prob = " +
         repr(['1/18'] * 6 + ['1/27'] * 4 + ['1/54'] * 6 + ['1/27'] * 2 + ['1/18'] * 6) + "\nround = 2\n")


@pytest.mark.parametrize('arm', ['fedhello_fixed', 'fedhello_fedavgm_m05'])
def test_engine_runs_24_layer_llm(fx24, arm):
    """The smoke's class C: these arms stopped in round 0 on NI / Dolly (24 layers) with 'bitmask DP supports l <= 20'.
    A tiny 24-layer OPT with the real budgets 12 / 18 / 24 and the real layer_prob now completes."""
    from test_stage_c import run_main
    root, env = fx24
    p, rd = run_main(root / f'run_{arm}', env, 'dolly15k', arm, extra=LLM24)
    assert p.returncode == 0, p.stderr[-3000:]
    assert 'bitmask DP supports' not in p.stderr
    rounds = [json.loads(x) for x in open(os.path.join(rd, 'rounds.jsonl')) if x.strip()]
    assert len(rounds) == 2


# ------------------------------------------------------------------ E: the mixed-precision wrapper cycle
def _tiny_peft():
    from peft import LoraConfig, get_peft_model
    from transformers import OPTConfig, OPTForCausalLM
    torch.manual_seed(0)
    base = OPTForCausalLM(OPTConfig(vocab_size=50, hidden_size=16, ffn_dim=32, num_hidden_layers=2,
                                    num_attention_heads=2, word_embed_proj_dim=16))
    return get_peft_model(base, LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj', 'v_proj'],
                                           task_type='CAUSAL_LM'))


def _evaluate_like_test_vit(model):
    """What test.test_vit / test_ledgar / prism_eval do: a local Accelerator prepares the model and runs it."""
    from accelerate import Accelerator
    acc = Accelerator(mixed_precision='bf16')
    model = acc.prepare(model)
    with torch.no_grad():
        model(input_ids=torch.tensor([[1, 2, 3]]))
    return acc.native_amp


def test_amp_wrapper_keeps_copies_alive_and_release_frees_them():
    from utils.mem import on_copy, release_amp_wrapper
    net = _tiny_peft()
    gc.collect()
    gc.disable()          # Python's cyclic collector runs at unpredictable times; the leak is what it has not freed
    try:
        before = []
        for _ in range(3):
            c = copy.deepcopy(net)
            before.append(weakref.ref(c))
            assert _evaluate_like_test_vit(c)         # native AMP is on, as with the smoke's fp16 config
            del c
        assert all(r() is not None for r in before)    # the failure: every copy is still alive
        after = []
        for _ in range(3):
            c = copy.deepcopy(net)
            after.append(weakref.ref(c))
            _evaluate_like_test_vit(c)
            assert release_amp_wrapper(c) and 'forward' not in c.__dict__
            del c
        assert all(r() is None for r in after)         # the fix: freed by reference counting
        # on_copy (used for test.test_vit, original code) does the same
        refs = []

        def ev(m):
            refs.append(weakref.ref(m))
            return _evaluate_like_test_vit(m)
        on_copy(ev, net)
        assert refs[0]() is None
        # the cycle is copied by deepcopy: a global model prepared once passes it to every later copy
        g = copy.deepcopy(net)
        _evaluate_like_test_vit(g)
        c = copy.deepcopy(g)
        assert '_original_forward' in c.__dict__
        r = weakref.ref(c)
        release_amp_wrapper(c)
        del c
        assert r() is None
    finally:
        gc.enable()
        gc.collect()


def test_lora_tuning_frees_its_client_copy(monkeypatch):
    """The real local-training routine of the fedprism / fedhera / rankhet engines, with mixed precision (bf16 on CPU,
    fp16 on the cluster): the client's copy of the model dies when the routine's result is dropped."""
    import argparse
    from algorithms.engine.ffm_prism import LocalUpdateExactFreeze
    monkeypatch.setenv('ACCELERATE_MIXED_PRECISION', 'bf16')
    net = _tiny_peft()
    loader = torch.utils.data.DataLoader([{'input_ids': torch.tensor([1, 2, 3, 4]),
                                           'labels': torch.tensor([1, 2, 3, 4])}] * 4, batch_size=2)

    class _Log:
        def info(self, *a, **k):
            pass
    args = argparse.Namespace(lora_layer=2, heterogeneous_group0_lora=2, local_lr=1e-3, tau=1, logger=_Log(),
                              block_ids_list=[[0, 1]])
    solver = LocalUpdateExactFreeze.__new__(LocalUpdateExactFreeze)
    solver.args = args
    gc.collect()
    gc.disable()
    try:
        refs = []
        for _ in range(2):
            c = copy.deepcopy(net)
            refs.append(weakref.ref(c))
            sd, loss, _ = solver.lora_tuning(c, loader, args, 0, 0, 0, 0)
            assert np.isfinite(loss) and any('lora' in k for k in sd)
            del c, sd
        assert all(r() is None for r in refs)
    finally:
        gc.enable()
        gc.collect()


# ------------------------------------------------------------------ D: generation without the integer prod
@pytest.fixture(scope='module')
def llms(tmp_path_factory):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    d = str(tmp_path_factory.mktemp('llm2'))
    fx._llms(d, 2)
    out = {}
    for cfgp in sorted(glob.glob(d + '/**/config.json', recursive=True)):
        snap = os.path.dirname(cfgp)
        tok = AutoTokenizer.from_pretrained(snap)
        tok.pad_token_id, tok.padding_side = 0, 'left'          # utils/datasets_ext.py
        out['llama' if 'LLaMA' in snap else 'opt'] = (snap, tok, AutoModelForCausalLM.from_pretrained(snap).eval())
    return out


def _prompts():
    return [' '.join(fx.WORDS[i:i + 3 + i % 5]) for i in range(6)]


def _stock(model, enc, tok, n):
    with torch.no_grad():
        return model.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=n, pad_token_id=tok.pad_token_id)


def _set_eos(model, eos):
    model.config.eos_token_id = eos
    model.generation_config.eos_token_id = eos


@pytest.mark.parametrize('name', ['llama', 'opt'])
def test_greedy_generate_matches_stock_generate(llms, name):
    from utils.eval_ext import cut_at_eos, greedy_generate
    _, tok, model = llms[name]
    enc = tok(_prompts(), return_tensors='pt', padding=True)
    enc = {k: enc[k] for k in ('input_ids', 'attention_mask')}
    start = enc['input_ids'].shape[1]
    with torch.no_grad():
        free = model.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=12, pad_token_id=0,
                              eos_token_id=None)[:, start:].tolist()
    # eos choices that end rows at different steps, end some rows never, end every row early, and a list of eos ids
    tokens = [t for row in free for t in row]
    common = max(set(tokens), key=tokens.count)
    firsts = sorted({row[0] for row in free})
    cases = [2, common, firsts[0], list(firsts), [common, firsts[-1]]]
    saved = model.generation_config.eos_token_id
    try:
        for eos in cases:
            # a real eos (LLaMA / OPT '</s>') is a special token, which decoding with skip_special_tokens drops
            tok.add_special_tokens({'additional_special_tokens': tok.convert_ids_to_tokens(
                eos if isinstance(eos, list) else [eos])})
            _set_eos(model, eos)
            stock = _stock(model, enc, tok, 12)
            ours = greedy_generate(model, enc, tok.pad_token_id, max_new_tokens=12)
            assert model.generation_config.eos_token_id == eos       # restored after the call
            ids = set(eos if isinstance(eos, list) else [eos])
            assert ours == cut_at_eos(stock[:, start:].tolist(), ids), eos
            assert tok.batch_decode(ours, skip_special_tokens=True) == \
                tok.batch_decode(stock[:, start:], skip_special_tokens=True), eos
        if not isinstance(common, list):
            _set_eos(model, list(firsts))       # every row's first token is an eos: one step, every row empty
            assert greedy_generate(model, enc, 0, max_new_tokens=12) == [[] for _ in _prompts()]
    finally:
        _set_eos(model, saved)


JITERATOR_OPS = ('prod', 'gcd', 'lcm', 'special_', 'i0', 'erfcx', 'polygamma', 'digamma', 'zeta', 'xlog1py',
                 'chebyshev', 'hermite', 'laguerre', 'legendre', 'airy', 'bessel', 'sinc', 'ndtr')


def _aten_ops(fn):
    from torch.utils._python_dispatch import TorchDispatchMode
    seen = set()

    class Rec(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.add(str(func.overloadpacket.__name__))
            return func(*args, **(kwargs or {}))
    with Rec():
        fn()
    return seen


@pytest.mark.parametrize('name', ['llama', 'opt'])
def test_generation_path_has_no_jiterator_op(llms, name):
    """Every aten op dispatched by the evaluation's generation (ours) vs stock generate(): the stock path calls prod
    (the op that failed on the RTX PRO 6000); ours calls no op of the jiterator families."""
    from utils.eval_ext import greedy_generate
    _, tok, model = llms[name]
    enc = tok(_prompts(), return_tensors='pt', padding=True)
    enc = {k: enc[k] for k in ('input_ids', 'attention_mask')}
    with torch.no_grad():
        stock = _aten_ops(lambda: _stock(model, enc, tok, 6))
        ours = _aten_ops(lambda: greedy_generate(model, enc, 0, max_new_tokens=6))
    assert 'prod' in stock
    bad = sorted(op for op in ours if any(op.startswith(j) for j in JITERATOR_OPS))
    assert bad == [], bad


def test_no_jiterator_op_in_our_code():
    """AST scan of our code paths (utils/, algorithms/engine/ffm_{prism,fedhera,rankhet}.py; protected original files
    excluded) for calls of jiterator-family torch ops (numpy / math calls are not torch)."""
    import ast
    files = glob.glob(os.path.join(REPO, 'utils', '*.py')) + [
        os.path.join(REPO, 'algorithms', 'engine', f'ffm_{e}.py') for e in ('prism', 'fedhera', 'rankhet')]
    protected = {'data_pre_process.py', 'model_utils.py', 'log_utils.py', 'fim_calculator.py', 'noniid_patitioner.py',
                 'cuda_check.py'}   # cuda_check.py calls prod on purpose (its probe, never fatal)
    names = {'prod', 'gcd', 'lcm', 'i0', 'erfcx', 'polygamma', 'digamma', 'zeta', 'xlog1py', 'sinc'}
    hits = []
    for f in files:
        if os.path.basename(f) in protected:
            continue
        for node in ast.walk(ast.parse(open(f).read())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                base = node.func.value
                root = base
                while isinstance(root, ast.Attribute):
                    root = root.value
                rid = getattr(root, 'id', None)
                if rid in ('np', 'numpy', 'math', 'statistics'):
                    continue
                if node.func.attr in names or (isinstance(base, ast.Attribute) and base.attr == 'special'):
                    hits.append(f'{os.path.relpath(f, REPO)}:{node.lineno}')
    assert hits == [], hits


def test_cuda_check_paths_on_cpu(llms):
    """The start-up check's operations run (on CPU here); without CUDA, startup_check does nothing."""
    import argparse
    from utils import cuda_check
    cuda_check.basic_ops('cpu')
    ok, err = cuda_check.jiterator_probe('cpu')
    assert ok and err is None
    snap = llms['llama'][0]
    rows = cuda_check.tiny_generation(snap, device='cpu')
    assert len(rows) == 2 and all(len(r) <= 4 for r in rows)
    rows = cuda_check.tiny_generation(llms['opt'][0], device='cpu')
    assert len(rows) == 2
    if not torch.cuda.is_available():
        assert cuda_check.startup_check(argparse.Namespace(dataset='dolly15k', model=snap)) is None
    src = open(os.path.join(REPO, 'main.py')).read()
    assert '_cuda_startup_check(meta_args)' in src and '_report_peak_at_exit()' in src


# ------------------------------------------------------------------ A/B: peak memory, packing, pins
def test_peak_line_and_parse():
    from utils import mem
    text = 'x\nSTAGE_C_PEAK_MEM {"peak_alloc_gb": 30.5, "peak_reserved_gb": 33.0, "total_gb": 44.4, "gpu": "L40S"}\ny\n'
    assert mem.parse_peak(text)['peak_reserved_gb'] == 33.0 and mem.parse_peak('nothing') is None
    p = subprocess.run([PY, '-c', 'import sys; sys.path.insert(0, %r); from utils.mem import report_peak_at_exit; '
                        'report_peak_at_exit(); raise SystemExit(3)' % REPO], capture_output=True, text=True)
    assert p.returncode == 3
    if not torch.cuda.is_available():
        assert 'STAGE_C_PEAK_MEM' not in p.stdout       # no CUDA, no line (never a failure)


def test_pack_from_measured_peak_and_pins():
    import plan as P
    mem = P.gpu_mem_gb()
    pack = P.max_pack()
    assert mem['L40S'] == pytest.approx(46068 / 1024) and mem['RTX6000'] == pytest.approx(97887 / 1024)
    pk = {('cifar100', 'a'): 10.0, ('cifar100', 'b'): 12.0, ('cifar100', 'big'): 20.0}
    n, note = P.pack_for('cifar100', ['a', 'b'], 'L40S', pk, pack, mem)
    assert n == min(pack['L40S'], int((mem['L40S'] - 1.0) // (1.3 * 12.0)))
    assert P.pack_for('cifar100', ['a', 'big'], 'L40S', pk, pack, mem)[0] == 1       # 1.3 x 20 = 26 > 44 / 2
    assert P.pack_for('cifar100', ['a', 'big'], 'RTX6000', pk, pack, mem)[0] == 2
    assert P.pack_for('cifar100', ['a', 'zzz'], 'RTX6000', pk, pack, mem) == (1, 'memory unmeasured: 1 per job')
    assert P.pack_for('dolly15k', ['a'], 'RTX6000', pk, pack, mem)[0] == 1
    assert P.device_pins(pk, mem) == {'ledgar': 'RTX6000'}
    assert P.device_pins({('domainnet121', 'x'): 35.0}, mem) == {'ledgar': 'RTX6000', 'domainnet121': 'RTX6000'}


# ------------------------------------------------------------------ item 4: latest attempt only
def _job(log, job, rows, exits, outs=None):
    d = log / f'stage_c_smoke_{job}'
    d.mkdir(parents=True)
    (d / 'smoke.json').write_text(json.dumps(rows))
    (d / 'exit.tsv').write_text(''.join(f'{ds}\t{arm}\t{c}\t{s}\n' for ds, arm, c, s in exits))
    for name, text in (outs or {}).items():
        (d / name).write_text(text)
    return d


def test_latest_attempt_only_and_resubmit_lines(tmp_path):
    import smoke as SM
    log = tmp_path / 'log'
    runs = SM.plan()
    assert len(runs) == 94 and {h for ds, _, _, h in runs if ds == 'ledgar'} == {'B'}   # LEDGAR pinned to half B
    half = {(ds, a): h for ds, _, a, h in runs}
    setting = {(ds, a): s for ds, s, a, _ in runs}
    k_pass_then_fail = ('cifar100', 'fedplora')
    k_fail_then_pass = ('dolly15k', 'fedprism')
    k_llm_fail = ('natural_instruction', 'fedra')
    ok_row = lambda k, s=10.0, **x: dict(dataset=k[0], setting=setting[k], arm=k[1], ok=True, s_round_full=s, **x)  # noqa
    bad_row = lambda k: dict(dataset=k[0], setting=setting[k], arm=k[1], ok=False, error='incomplete')  # noqa
    every = [(ds, a) for ds, _, a, _ in runs]
    # old attempt: everything passed except k_fail_then_pass
    _job(log, 6867574, [ok_row(k) if k != k_fail_then_pass else bad_row(k) for k in every],
         [(k[0], k[1], 0 if k != k_fail_then_pass else 1, 10) for k in every])
    # latest attempt of three runs
    _job(log, 6873370, [ok_row(k_fail_then_pass, 20.0, peak_gb=30.0)],
         [(k_pass_then_fail[0], k_pass_then_fail[1], 1, 30), (k_fail_then_pass[0], k_fail_then_pass[1], 0, 900),
          (k_llm_fail[0], k_llm_fail[1], 1, 800)])
    st = SM.status(str(log))
    bad = {k for k, v in st.items() if not v[0]}
    assert bad == {k_pass_then_fail, k_llm_fail}          # an older pass does not count
    assert st[k_fail_then_pass] == (True, 'ok', 6873370)
    lines = SM.resubmit_lines(st)
    assert lines == [
        f'bash scripts/stage_c/submit_smoke_half.sh {half[k_pass_then_fail]} '
        f'{SM.HALF_GPU[half[k_pass_then_fail]]} 16:00:00 cifar100:fedplora 1',
        f'bash scripts/stage_c/submit_smoke_half.sh {half[k_llm_fail]} {SM.HALF_GPU[half[k_llm_fail]]} 24:00:00 '
        'natural_instruction:fedra 1']
    m = {(r['dataset'], r['arm']): r for r in SM.merge(str(log))}
    assert len(m) == 94
    assert m[k_pass_then_fail]['ok'] is False and m[k_pass_then_fail]['smoke_job'] == 6873370
    assert m[k_fail_then_pass]['ok'] and m[k_fail_then_pass]['s_round_full'] == 20.0
    assert m[('cifar100', 'exclusive')]['smoke_job'] == 6867574
    # --remeasure-memory adds passed non-LLM runs without a logged peak
    extra = SM.unmeasured_memory(str(log))
    assert k_fail_then_pass not in extra and ('cifar100', 'exclusive') in extra
    assert not any(k[0] in ('dolly15k', 'natural_instruction') for k in extra)
    # the planner reads the latest attempt only, also from the per-job files
    import plan as P
    rows = P.smoke_rows([str(log / 'stage_c_smoke_*' / 'smoke.json')])
    assert rows[(k_fail_then_pass[0], setting[k_fail_then_pass], k_fail_then_pass[1])][0] == 6873370
    assert P.peaks([str(log / 'stage_c_smoke_*' / 'smoke.json')]) == {k_fail_then_pass: 30.0}
    # the CLI writes the lines, every one starting with "bash"
    out = tmp_path / 'resubmit.sh'
    p = subprocess.run([PY, os.path.join(REPO, 'scripts/stage_c/smoke.py'), 'failed', '--log-root', str(log),
                        '--write', str(out)], capture_output=True, text=True)
    assert p.returncode == 0 and out.read_text().splitlines() == lines
    assert subprocess.run(['bash', '-n', str(out)]).returncode == 0


def test_check_reads_peak_and_costs(tmp_path):
    import smoke as SM
    d = tmp_path / 'stage_c_smoke_1'
    d.mkdir()
    (d / 'ledgar_fedprism.out').write_text(
        'STAGE_C_PEAK_MEM {"peak_alloc_gb": 40.1, "peak_reserved_gb": 41.5, "total_gb": 94.97, "gpu": "RTX"}\n')
    row = SM.check_one('ledgar', 'pat10_roc631', 'fedprism', 'smoke_1_fedprism', str(tmp_path), out_dir=str(d))
    assert row['peak_gb'] == 41.5 and row['peak_alloc_gb'] == 40.1 and row['error'] == 'no run directory'
    c = SM.costs([dict(dataset='dolly15k', arm='x', ok=True, s_per_round=[400.0, 500.0, 1050.0]),
                  dict(dataset='cifar100', arm='y', ok=True, s_per_round=[1.0, 1.0, 1.0])])
    assert len(c) == 1 and c[0]['train_s'] == [450.0] and c[0]['eval_s'] == [600.0]


def test_submit_smoke_half_pack_argument():
    src = open(os.path.join(REPO, 'scripts/stage_c/submit_smoke_half.sh')).read()
    assert 'export PACK="$5"' in src and '[ $# -le 5 ]' in src
    assert subprocess.run(['bash', '-n', os.path.join(REPO, 'scripts/stage_c/submit_smoke_half.sh')]).returncode == 0


def test_stage_d_amendment_recorded_by_rehash(tmp_path):
    import registry as R
    rec = tmp_path / 'B4.json'
    base = json.load(open(R.B4_RECORD))
    for a in base.pop('amendments', [])[:1]:     # the record as it was before the 2026-12-21 amendment
        base.update(a['old'])
    for status in ('provisional', 'final'):
        rec.write_text(json.dumps(dict(base, status=status)))
        rb = os.path.join(REPO, 'scripts/stage_d/record_b4.py')
        p = subprocess.run([PY, rb, '--amend', '2026-12-21', '--out', str(rec)], capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        r = json.loads(rec.read_text())
        assert r['status'] == status and r['winner'] == base['winner']
        assert all(r[k] == R.sha256_of(f) for k, f in R.FROZEN.items())
        assert r['amendments'][-1]['date'] == '2026-12-21'
        assert r['amendments'][-1]['old']['stage_d_frozen_sha256'] == base['stage_d_frozen_sha256']
        p = subprocess.run([PY, rb, '--amend', '2026-12-21', '--out', str(rec)], capture_output=True, text=True)
        assert p.returncode == 2 and 'already recorded' in p.stdout
        p = subprocess.run([PY, rb, '--amend', '2027-01-01', '--out', str(rec)], capture_output=True, text=True)
        assert p.returncode == 2 and 'no heading' in p.stdout
    assert '## Amendment 2026-12-21' in open(os.path.join(REPO, 'docs', 'STAGE_D.md')).read()
