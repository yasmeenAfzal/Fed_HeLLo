"""CP-10d 0010: scripts/analysis/significance.py on synthetic data with known answers."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'analysis'))
import significance as S  # noqa: E402
from cp10_runs import load_runs  # noqa: E402


def test_primitives_match_scipy():
    from scipy.stats import ttest_1samp, wilcoxon
    d = [0.03, 0.05, 0.04, 0.02, 0.06]
    t, p = S.t_one_sided(d)
    ref = ttest_1samp(d, 0, alternative='greater')
    assert t == pytest.approx(ref.statistic) and p == pytest.approx(ref.pvalue)
    assert S.wilcoxon_one_sided(d) == pytest.approx(wilcoxon(d, alternative='greater').pvalue)
    assert S.wilcoxon_one_sided(d) == pytest.approx(1 / 32)          # all 5 positive: exact p = 2^-5
    assert S.holm([0.01, 0.04, 0.03, None]) == [0.03, 0.06, 0.06, None]
    lo, hi = S.bootstrap_ci(d)
    assert lo < np.mean(d) < hi and lo >= min(d) and hi <= max(d)
    assert S.bootstrap_ci(d) == (lo, hi)                              # fixed generator: reproducible


def test_power_and_mde_known_answer():
    # for n = 5, alpha 0.05, power 0.8 the standardised effect is about 1.36 (noncentral t); check by Monte Carlo
    sd = 0.01
    m = S.mde(sd, n=5, alpha=0.05, power=0.8)
    assert 1.34 * sd < m < 1.38 * sd
    assert S.power_paired_t(m, sd, 5, 0.05) == pytest.approx(0.8, abs=1e-6)
    rng = np.random.default_rng(1)
    from scipy.stats import t as tdist
    crit = tdist.ppf(0.95, 4)
    x = rng.normal(m, sd, size=(200000, 5))
    tt = x.mean(1) / (x.std(1, ddof=1) / np.sqrt(5))
    assert (tt > crit).mean() == pytest.approx(0.8, abs=0.01)
    assert S.mde(sd, alpha=0.0125) > m                              # stricter alpha -> larger margin
    assert S.seeds_needed(0.001) == 2 and S.seeds_needed(0.02) > 5


def test_dersimonian_laird_equal_groups():
    g = [[0.02, 0.03, 0.025], [0.02, 0.03, 0.025]]
    est, se, tau2 = S.dersimonian_laird(g)
    assert est == pytest.approx(0.025) and tau2 == pytest.approx(0.0)


def _run(root, setting, arm, seed, acc, model='NVIDIA L40S', paired=True):
    d = (root / 'log/cifar100/m/fedprism/experiments/fedprism_cp10' / setting
         / f'cp10_{arm}_2026-12-13_10-00-0{seed}' / f'prism_job_{arm}_{seed}')
    d.mkdir(parents=True)
    (d / 'run_manifest.json').write_text(json.dumps({'config': {'seed': seed, 'round': 12}, 'gpu': model,
                                                     'prism': {'prism_eval_isolate_rng': paired}}))
    (d / 'rounds.jsonl').write_text(''.join(json.dumps({'round': t}) + '\n' for t in range(12)))
    (d / 'eval.jsonl').write_text(''.join(json.dumps({'round': t, 'test_acc': acc, 'val_acc': acc}) + '\n'
                                          for t in range(12)))


def test_report_known_answers(tmp_path):
    # main: +3 points, consistent -> SIGNIFICANT.  budget: +0.5 point -> fails the margin.
    # k5: +4 points on average but one seed far below -> fails the t-test / CI.  r500: no fedhello runs.
    main = [0.030, 0.034, 0.028, 0.031, 0.036]
    budget = [0.004, 0.006, 0.005, 0.003, 0.007]
    k5 = [0.15, -0.10, 0.12, -0.08, 0.11]
    for k in range(5):
        _run(tmp_path, 'main', 'fedprism_s2', k, 0.50 + main[k])
        _run(tmp_path, 'main', 'fedhello', k, 0.50)
        _run(tmp_path, 'budget_3_6_12', 'fedprism_s2', k, 0.40 + budget[k])
        _run(tmp_path, 'budget_3_6_12', 'fedhello', k, 0.40)
        _run(tmp_path, 'k5', 'fedprism_s2', k, 0.50 + k5[k])
        _run(tmp_path, 'k5', 'fedhello', k, 0.50)
    _run(tmp_path, 'r500', 'fedprism_s2', 0, 0.70)
    _run(tmp_path, 'main', 'fedprism_nokalman', 0, 0.49, model='NVIDIA L40')       # other model: left out
    by = S.by_setting_of(load_runs([tmp_path / 'log'], verbose=False))
    msgs = []
    res = S.report(by, out=msgs.append)
    rows, pooled = res[('fedprism_s2', 'fedhello')]
    assert rows['main']['verdict'] == 'SIGNIFICANT'
    assert rows['main']['mean'] == pytest.approx(np.mean(main))
    assert rows['budget_3_6_12']['verdict'] == 'NOT SIGNIFICANT' and rows['budget_3_6_12']['p_holm'] < 0.05
    assert rows['k5']['verdict'] == 'NOT SIGNIFICANT' and rows['k5']['mean'] >= S.MARGIN
    assert rows['r500']['verdict'] == 'NOT TESTABLE'
    # Holm across the three testable settings
    raw = [S.t_one_sided(x)[1] for x in (main, budget, k5)]
    assert [rows[s]['p_holm'] for s in ('main', 'budget_3_6_12', 'k5')] == pytest.approx(S.holm(raw))
    assert pooled['n'] == 15
    txt = '\n'.join(msgs)
    assert 'device models differ' in txt
    pw = S.power_report(by, out=msgs.append)
    main_row = next(r for r in pw if r[0] == 'main' and r[1] == 'fedhello')
    assert main_row[3] == pytest.approx(np.std(main, ddof=1))
    assert main_row[4] == pytest.approx(S.mde(np.std(main, ddof=1)))
