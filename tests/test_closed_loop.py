"""CP-7 closed-loop pass criteria on the frozen setup (spec CP-7), --prism_sigma per_tier."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pytest

from closed_loop import closed_loop

SEEDS = range(5)


@pytest.mark.parametrize('variant', ['tier_random', 'tier_corr'])
@pytest.mark.parametrize('shift', [0.0, 1.0])
def test_stability(variant, shift):
    for arm in ('eq3', 'adaptive+kalman'):
        for sd in SEEDS:
            d = closed_loop(sd, shift, arm, variant)
            assert np.all(np.isfinite(d)) and d[10:].max() <= 10 * d[9], (variant, shift, arm, sd)


@pytest.mark.parametrize('shift,need', [(0.0, 0.15), (1.0, 0.30)])
def test_gain_thresholds(shift, need):
    eq3 = np.mean([closed_loop(sd, shift, 'eq3')[-50:].mean() for sd in SEEDS])
    ak = np.mean([closed_loop(sd, shift, 'adaptive+kalman')[-50:].mean() for sd in SEEDS])
    gain = 1 - ak / eq3
    print(f'shift {shift}: eq3 {eq3:.1f}, adaptive+kalman {ak:.1f}, gain {100 * gain:.1f}% (need >= {100 * need:.0f}%)')
    assert gain >= need
