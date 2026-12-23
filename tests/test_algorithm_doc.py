"""docs/ALGORITHM.md (CP-10d 0043): the paper's Algorithm 1 for the frozen method fedhera_prismagg_m2.

test_code_locations_resolve              every `file:function:line[-line]` in the document names an existing function
                                         and the line(s) lie inside that function's definition.
test_latex_line_references_resolve       the short E:/P:/H:/L: references in the LaTeX comments hit non-blank lines.
test_engine_prism_branch_matches_v3      the server branch of ffm_fedhera (fedhera_agg prism, copied verbatim and
                                         checked against the engine source) equals the independent V3 numpy reference
                                         (validation/reference_server_step.layer_step) round by round, on 40 chained
                                         rounds with |C| = 0, 1 and >= 2, the gate closed and open, and the Kalman clip.
test_reference_wrapper_mismatches        the reference's server_step reproduces the engine only with the mapping of
                                         ALGORITHM.md section 6 (sample weights, one module per layer, no head,
                                         contributors = r_main > 0); with the Stage D config flag weighting: uniform
                                         read literally it does not.
test_t_table_vs_scipy                    the gate's rounded t table against scipy (the only numerical difference).
test_fedhera_formulas                    svd_push, atw_lambda, atw_score and the water-filling allocation as written
                                         in ALGORITHM.md section 3.
test_ablation_points                     each "becomes" formula of ALGORITHM.md section 8 (A1, A3-A7) on the engine path.
test_doc_marks_every_ablation            every ablation marker appears in the LaTeX and in the section 8 table.
No GPU, no data, no model download; runs in seconds.
"""
import ast
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'validation'))
DOC = REPO / 'docs' / 'ALGORITHM.md'
LOC_RE = re.compile(r'`((?:[\w]+/)*[\w]+\.py):([A-Za-z_][\w.]*):(\d+)(?:-(\d+))?`')


def _func_spans(path):
    tree = ast.parse(path.read_text())
    out = {}

    def visit(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.ClassDef)):
                name = prefix + ch.name
                out[name] = (ch.lineno, ch.end_lineno)
                visit(ch, name + '.')
            else:
                visit(ch, prefix)
    visit(tree, '')
    return out


def test_code_locations_resolve():
    text = DOC.read_text()
    locs = LOC_RE.findall(text)
    assert len(locs) >= 40, f'only {len(locs)} code locations found in ALGORITHM.md'
    cache, bad = {}, []
    for f, fn, a, b in locs:
        p = REPO / f
        if not p.exists():
            bad.append(f'{f}: no such file')
            continue
        spans = cache.setdefault(f, _func_spans(p))
        lo, hi = int(a), int(b or a)
        if fn == 'module':     # module-level constant
            if not (1 <= lo <= hi <= len(p.read_text().splitlines())):
                bad.append(f'{f}:{fn}:{a}')
            continue
        if fn not in spans:
            bad.append(f'{f}:{fn}: no such function')
            continue
        s, e = spans[fn]
        if not (s <= lo <= hi <= e):
            bad.append(f'{f}:{fn}:{a}{"-" + b if b else ""} outside {s}-{e}')
    assert not bad, bad


LATEX_FILES = {'E': 'algorithms/engine/ffm_fedhera.py', 'P': 'utils/prism.py', 'H': 'utils/fedhera_port.py',
               'L': 'algorithms/engine/ffm_prism.py'}


def test_latex_line_references_resolve():
    """The short references in the LaTeX comments (E:/P:/H:/L:) point at non-blank lines of the mapped file."""
    text = DOC.read_text()
    refs = re.findall(r'\b([EPHL]):(\d+)(?:--(\d+))?', ''.join(re.findall(r'\\Comment\{[^}]*\}', text)))
    assert len(refs) >= 60
    for f, a, b in refs:
        lines = (REPO / LATEX_FILES[f]).read_text().splitlines()
        lo, hi = int(a), int(b or a)
        assert 1 <= lo <= hi <= len(lines), (f, a, b)
        assert lines[lo - 1].strip() and lines[hi - 1].strip(), (f, a, b)


# ----------------------------------------------------------------------------------------- engine server branch
ENGINE_BRANCH = """            for k in keys:
                rows = [(wi, d[k]) for wi, (_, d, rm) in zip(w, deltas) if k in d and rm[k] > 0]
                contrib[k] = len(rows)
                if not rows:
                    pstate[k].step(torch.zeros((0, 1), dtype=torch.float64), [], [], [], mode=cfg['prism_agg'], round_=t)
                    continue
                D = torch.stack([v.reshape(-1).double() for _, v in rows])
                om = np.asarray([wi for wi, _ in rows])
                upd = pstate[k].step(D, om, np.ones(len(rows)), np.zeros(len(rows), dtype=int), mode=cfg['prism_agg'],
                                     round_=t)
                if upd is not None:
                    dense[k] = dense[k] + upd.reshape(specs[k]).float()
"""
CFG = dict(prism_beta_agg=0.9, prism_kmin=0.2, prism_trust=2.0, prism_q_rate=0.05, prism_sigma='per_tier',
           prism_kalman=True, prism_kalman_coast=False, prism_stage2='s2', prism_ess_guard=False, prism_agg='adaptive')
REF_CFG = dict(weighting='samples', beta_agg=0.9, kmin=0.2, trust=2.0, rho=0.05, per_tier=True, window=20, min_n=5,
               alpha=0.05)


def test_engine_branch_is_verbatim():
    src = (REPO / 'algorithms' / 'engine' / 'ffm_fedhera.py').read_text()
    assert ENGINE_BRANCH in src
    assert "w = np.asarray(weights, dtype=np.float64)\n        w = w / w.sum()" in src
    assert 'weights.append(n_true[i])' in src


def _engine_server(pstate, dense, specs, keys, deltas, weights, t):
    """ffm_fedhera.py server, fedhera_agg 'prism' branch, with ENGINE_BRANCH executed as written."""
    from utils.prism import PrismLayerState  # noqa: F401
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    contrib = {}
    cfg = CFG
    body = 'def _f():\n' + '\n'.join(line[8:] if line.strip() else line for line in ENGINE_BRANCH.splitlines()) + '\n'
    env = dict(np=np, torch=torch, keys=keys, w=w, deltas=deltas, pstate=pstate, cfg=cfg, t=t, dense=dense,
               specs=specs, contrib=contrib)
    exec(compile(body, 'ENGINE_BRANCH', 'exec'), env)
    env['_f']()
    return contrib


def _scenario(rounds=40, seed=3):
    """Per round: 10 selected clients with unequal n_i and three tiers; module 0 trained by every tier, module 1 by
    tiers 1-2 only from round 5 on, module 2 by tier 2 only (|C| = 1 when one tier-2 client is selected, else 0).
    Updates share a slowly drifting direction per module, so the cosine gate opens after its 5-value warm-up."""
    rng = np.random.default_rng(seed)
    specs = {0: (6, 5), 1: (4, 7), 2: (3, 3)}
    drift = {k: rng.standard_normal(specs[k]) for k in specs}
    n_all = rng.integers(20, 200, size=30)
    tier_all = np.array([0] * 18 + [1] * 9 + [2] * 3)
    out = []
    for t in range(rounds):
        sel = rng.choice(30, 10, replace=False)
        if t % 7 == 3:      # force exactly one tier-2 client (|C| = 1 on module 2)
            sel = np.concatenate([[27], [i for i in sel if tier_all[i] != 2][:9]])
        for k in drift:
            drift[k] = 0.9 * drift[k] + 0.3 * rng.standard_normal(specs[k])
        deltas, weights = [], []
        for i in sel:
            g = tier_all[i]
            rm = {0: 4, 1: (3 if (g >= 1 and t >= 5) else 0), 2: (2 if g == 2 else 0)}
            d = {}
            for k in specs:
                scale = 1.0 if t % 11 != 6 else 0.01   # a near-zero round: ||x|| > trust ||A||, the trust clip
                d[k] = torch.from_numpy((drift[k] + 0.7 * rng.standard_normal(specs[k])) * scale).float()
            deltas.append((int(i), d, rm))
            weights.append(int(n_all[i]))
        out.append((deltas, weights))
    return specs, out


def test_engine_prism_branch_matches_v3():
    import reference_server_step as ref
    from utils.prism import PrismLayerState
    specs, rounds = _scenario()
    keys = sorted(specs)
    pstate = {k: PrismLayerState(beta_agg=CFG['prism_beta_agg'], kmin=CFG['prism_kmin'], trust=CFG['prism_trust'],
                                 rho=CFG['prism_q_rate'], sigma_mode=CFG['prism_sigma'], kalman=CFG['prism_kalman'],
                                 coast=CFG['prism_kalman_coast'], stage2=CFG['prism_stage2'],
                                 ess_guard=CFG['prism_ess_guard']) for k in keys}
    dense = {k: torch.zeros(specs[k]) for k in keys}
    rdense = {k: np.zeros(specs[k]) for k in keys}
    rst = {k: ref.fresh_state() for k in keys}
    seen = {'C0': 0, 'C1': 0, 'open': 0, 'closed_s1': 0, 'clip': 0}
    for t, (deltas, weights) in enumerate(rounds):
        before = {k: v.clone() for k, v in dense.items()}
        _engine_server(pstate, dense, specs, keys, deltas, weights, t)
        w = np.asarray(weights, dtype=np.float64) / np.sum(weights)
        for k in keys:
            idx = [j for j, (_, d, rm) in enumerate(deltas) if rm[k] > 0]
            D = np.stack([deltas[j][1][k].double().numpy().ravel() for j in idx]) if idx else np.zeros((0, 1))
            upd, rst[k] = ref.layer_step(D, w[idx] if idx else np.zeros(0), np.ones(len(idx)),
                                         np.zeros(len(idx), dtype=int), rst[k], REF_CFG)
            if upd is not None:
                rdense[k] = rdense[k] + upd.reshape(specs[k]).astype(np.float32)
            got = (dense[k] - before[k]).double().numpy().ravel()
            exp = np.zeros_like(got) if upd is None else upd.astype(np.float32).astype(np.float64)
            tol = 1e-6 * max(1.0, float(before[k].abs().max()))   # Delta W is stored in float32 (engine)
            assert np.allclose(got, exp, rtol=1e-5, atol=tol), (t, k)
            st = pstate[k]
            for a, b in ((st.sigma2, rst[k]['sigma2']), (st.P, rst[k]['P']), (st.Q, rst[k]['Q'])):
                assert (a is None and b is None) or abs(a - b) <= 1e-9 * max(1.0, abs(b)), (t, k)
            assert st.cos_hist == pytest.approx(rst[k]['cos_hist'], rel=1e-12, abs=1e-14)
            last = st.last
            seen['C0'] += last.get('C') == 0
            seen['C1'] += last.get('C') == 1
            seen['open'] += bool(last.get('s2_gate'))
            seen['closed_s1'] += last.get('s2_applied') == 's1'
            seen['clip'] += bool(last.get('clip'))
        for k in keys:
            assert np.allclose(dense[k].numpy(), rdense[k], rtol=1e-5, atol=1e-5)
    assert all(v > 0 for v in seen.values()), seen


def test_reference_wrapper_mismatches():
    """Mapping of ALGORITHM.md section 6: server_step(weighting 'samples', layer_keys one module each, head_keys [],
    uploads restricted to r_main > 0) == engine; weighting 'uniform' (the config flag read literally) != engine."""
    import reference_server_step as ref
    from utils.prism import PrismLayerState
    specs, rounds = _scenario(rounds=12, seed=5)
    keys = sorted(specs)

    def run(weighting, restrict):
        pst = {k: PrismLayerState(kalman=True, stage2='s2', sigma_mode='per_tier') for k in keys}
        dense = {k: torch.zeros(specs[k]) for k in keys}
        g = {str(k): np.zeros(specs[k]) for k in keys}
        states, diffs = {}, []
        for t, (deltas, weights) in enumerate(rounds):
            _engine_server(pst, dense, specs, keys, deltas, weights, t)
            ups = [{str(k): d[k].double().numpy() for k in keys if (rm[k] > 0 or not restrict)} for _, d, rm in deltas]
            g, states, _ = ref.server_step(g, ups, [np.ones(len(keys))] * len(ups), weights, [0] * len(ups),
                                           {kk: [str(kk)] for kk in keys}, [], states, dict(REF_CFG, weighting=weighting))
            diffs.append(max(float(np.abs(dense[k].double().numpy() - g[str(k)]).max()) for k in keys))
        return max(diffs)
    assert run('samples', True) < 1e-4
    assert run('uniform', True) > 1e-3          # the config's weighting flag has no effect in the engine
    assert run('samples', False) > 1e-3         # contributors must be r_main > 0, not "uploaded"


def test_t_table_vs_scipy():
    from scipy.stats import t as student_t
    from utils.prism import _T95
    diffs = {df: abs(v - student_t.ppf(0.95, df)) for df, v in _T95.items()}
    assert sorted(_T95) == list(range(4, 20))         # n = 5..20 with window 20 and min_n 5: always the table
    assert max(diffs.values()) < 5e-4, diffs


def test_fedhera_formulas():
    from utils import fedhera_port as fh
    g = torch.Generator().manual_seed(0)
    W = torch.randn(12, 9, generator=g)
    usv = fh.svd_all({'m': W})['m']
    for rt in (1, 4, 9):
        a, b = fh.svd_push(usv, rt, 16.0)
        assert torch.allclose((16.0 / rt) * b @ a, usv['U'][:, :rt] @ torch.diag(usv['S'][:rt]) @ usv['Vh'][:rt],
                              atol=1e-4)
    # ATW: lambda = 1 - exp(-(1 + s * 0.9^(epoch - t_hat)) (epoch + 1) / T), clipped to [0, 1]
    for stat, ep in ((None, 0), ((0.3, 4), 5), ((-0.9, 1), 7), ((0.5, 2), 9)):
        s, th = stat if stat else (0.0, -1)
        exp = min(1.0, max(0.0, 1 - math.exp(-(1 + s * 0.9 ** (ep - th)) * (ep + 1) / 2.0)))
        assert fh.atw_lambda(stat, ep, 2.0) == pytest.approx(exp, abs=1e-15)
    # ATW score = cos(sc * B A, Delta W) over all modules
    fac = {'m': (torch.randn(3, 9, generator=g), torch.randn(12, 3, generator=g), 0.5)}
    P = fac['m'][2] * fac['m'][1] @ fac['m'][0]
    assert fh.atw_score(fac, {'m': W}, float(W.norm())) == pytest.approx(
        float((P * W).sum() / (P.norm() * W.norm())), rel=1e-5)
    # water-filling with equal per-column costs = the globally largest sigma^2 (r_tot), then the largest among those
    specs = {k: (16, 16) for k in range(6)}
    usv = {k: {'sigma': np.sort(np.random.default_rng(k).random(16))[::-1] * (k + 1)} for k in specs}
    bud = fh.tier_budget(specs, 2, 5, 1.1)
    r_tot, r_main = fh.allocate(usv, specs, bud)
    K = int(int(bud['B_down_bytes']) // int(32 * fh.BYTES_DOWN_MAIN))
    allsig = sorted(((usv[k]['sigma'][j], k) for k in specs for j in range(16)), reverse=True)
    top = {k: sum(1 for s, kk in allsig[:K] if kk == k) for k in specs}
    assert r_tot == top and sum(r_tot.values()) == K == int(1.1 * 6 * 5)
    Km = sum(r_main.values())
    topm = {k: sum(1 for s, kk in allsig[:Km] if kk == k) for k in specs}
    assert r_main == topm and all(r_main[k] <= r_tot[k] for k in specs)
    assert Km == int(math.floor(1.1 * 6 * 2 + 1e-9)) or Km == int(1.1 * 6 * 2) - 1


def test_stage_d_tier_columns():
    """Columns per client (r_tot, r_main summed over modules) for ViT-B / BERT-B, 24 modules of 768 x 768, native
    tiers with safety 1.1, when every module has enough singular values (ALGORITHM.md table 3.2)."""
    from utils import fedhera_port as fh
    specs = {k: (768, 768) for k in range(24)}
    usv = {k: {'sigma': np.linspace(1.0, 0.01, 768) * (1 + 0.01 * k)} for k in specs}
    got = {}
    for g, (rm, rt) in fh.TIERS['native'].items():
        r_tot, r_main = fh.allocate(usv, specs, fh.tier_budget(specs, rm, rt, 1.1))
        got[g] = (sum(r_tot.values()), sum(r_main.values()))
    assert got == {0: (844, 105), 1: (1267, 211), 2: (1689, 422)}, got


# ----------------------------------------------------------------------------------------- section 8: ablation points
def _run_variant(overrides, rounds=30, seed=7):
    """The engine server branch over the synthetic scenario with PRISM flags overridden; returns the final dense
    update and, per module-round, (C, applied update, A = z, last diagnostics)."""
    from utils.prism import PrismLayerState
    cfg = dict(CFG, **overrides)
    specs, rnds = _scenario(rounds=rounds, seed=seed)
    keys = sorted(specs)
    pstate = {k: PrismLayerState(beta_agg=cfg['prism_beta_agg'], kmin=cfg['prism_kmin'], trust=cfg['prism_trust'],
                                 rho=cfg['prism_q_rate'], sigma_mode=cfg['prism_sigma'], kalman=cfg['prism_kalman'],
                                 coast=cfg['prism_kalman_coast'], stage2=cfg['prism_stage2'],
                                 ess_guard=cfg['prism_ess_guard']) for k in keys}
    log = []
    for k in keys:
        orig = pstate[k].step

        def wrapped(*a, _orig=orig, _st=pstate[k], **kw):
            u = _orig(*a, **kw)
            log.append((_st.last.get('C'), u, _st.diag_A, _st.diag_x, dict(_st.last)))
            return u
        pstate[k].step = wrapped
    dense = {k: torch.zeros(specs[k]) for k in keys}
    for t, (deltas, weights) in enumerate(rnds):
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        body = 'def _f():\n' + '\n'.join(line[8:] if line.strip() else line for line in ENGINE_BRANCH.splitlines()) + '\n'
        env = dict(np=np, torch=torch, keys=keys, w=w, deltas=deltas, pstate=pstate, cfg=cfg, t=t, dense=dense,
                   specs=specs, contrib={})
        exec(compile(body, 'ENGINE_BRANCH', 'exec'), env)
        env['_f']()
    return dense, log


def test_ablation_points():
    src = (REPO / 'algorithms' / 'engine' / 'ffm_fedhera.py').read_text()
    # A1: FedHera's own sum over every upload, weights over S_t, no renormalisation
    # (CP-10d 0044: the loop moved into fedhera_server_update; momentum 0 runs the same statements;
    #  CP-10d 0045: with fedhera_agg_renorm and fedhera_agg_exclude_tail off, A1r / A1x of section 8)
    assert ("if fcfg['fedhera_agg'] == 'fedhera':\n            fedhera_server_update(dense, deltas, w, "
            "fcfg['server_momentum'], fcfg['server_lr'], momentum_buf,\n"
            "                                  renorm=fcfg['fedhera_agg_renorm'], "
            "exclude_tail=fcfg['fedhera_agg_exclude_tail'])") in src
    assert ("    if momentum <= 0 and not renorm and not exclude_tail:\n        for wi, (_, d, _) in zip(w, deltas):\n"
            "            for k, v in d.items():\n                dense[k] = dense[k] + float(wi) * v\n        return") in src
    base, _ = _run_variant({})
    # A3: s2b closed output = z;  A3': s2j == s2b when pi = 1
    d_s2b, log_s2b = _run_variant({'prism_stage2': 's2b'})
    closed = [(u, A) for C, u, A, x, last in log_s2b if C and C >= 2 and last.get('s2_applied') == 'raw']
    assert closed and all(torch.allclose(u, A) for u, A in closed)
    d_s2j, _ = _run_variant({'prism_stage2': 's2j'})
    assert all(torch.allclose(d_s2b[k], d_s2j[k], atol=1e-6) for k in d_s2b)
    assert any(not torch.allclose(d_s2b[k], base[k], atol=1e-4) for k in base)
    # A4: no gate -> Kalman output every round after init
    _, log4 = _run_variant({'prism_stage2': None})
    kal = [(u, A, x) for C, u, A, x, last in log4 if C and x is not None]
    assert kal and all(torch.allclose(u, x * min(1.0, 2.0 * float(A.norm()) / max(float(x.norm()), 1e-12)))
                       for u, A, x in kal)
    assert all('s2_gate' not in last for *_, last in log4)
    # A5: S1 only;  A5': plain renormalised weighted mean
    _, log5 = _run_variant({'prism_kalman': False, 'prism_stage2': 's1'})
    for C, u, A, x, last in log5:
        if C:
            exp = A if C == 1 else last['s1_factor'] * A
            assert torch.allclose(u, exp)
    _, log5b = _run_variant({'prism_kalman': False, 'prism_stage2': None})
    assert all(torch.equal(u, A) for C, u, A, x, last in log5b if C)
    # A6, A7: no effect with pi = 1
    for ov in ({'prism_agg': 'eq3'}, {'prism_agg': 'hajek'}):
        d, _ = _run_variant(ov)
        assert all(torch.allclose(d[k], base[k], atol=1e-6) for k in base), ov
    d_s2c, _ = _run_variant({'prism_stage2': 's2b', 'prism_ess_guard': True})
    assert all(torch.allclose(d_s2c[k], d_s2b[k], atol=1e-6) for k in d_s2b)


def test_doc_marks_every_ablation():
    text = DOC.read_text()
    latex = text.split('```latex', 1)[1].split('```', 1)[0]
    table = text.split('## 8. Ablation points', 1)[1]
    for a in ('A1', 'A2', 'A3', 'A4', 'A5', 'A8', 'A9'):
        assert f'Abl. {a}' in latex, a
        assert f'**{a}**' in table, a
