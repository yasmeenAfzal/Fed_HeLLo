"""CPU unit tests for the CP-10b validation hold-out (prism_val_holdout)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.engine.ffm_prism import holdout_indices, _args_dict  # noqa: E402


def labels(n_per=500, n_cls=100, seed=3):
    y = np.repeat(np.arange(n_cls), n_per)
    np.random.RandomState(seed).shuffle(y)
    return y


def test_stratified_and_sorted():
    y = labels()
    idx = holdout_indices(y, 5000, 100)
    assert len(idx) == 5000 and len(set(idx.tolist())) == 5000
    assert np.all(np.diff(idx) > 0)
    assert np.all(np.bincount(y[idx], minlength=100) == 50)


def test_fixed_whatever_the_global_rng():
    y = labels()
    np.random.seed(0)
    a = holdout_indices(y, 5000, 100)
    np.random.seed(12345)
    state = np.random.get_state()
    b = holdout_indices(y, 5000, 100)
    assert np.array_equal(a, b)
    after = np.random.get_state()
    assert np.array_equal(state[1], after[1]) and state[2:] == after[2:]   # draws nothing from the global RNG


def test_rejects_non_multiple():
    with pytest.raises(ValueError):
        holdout_indices(labels(), 5001, 100)


def test_args_dict_reads_mmengine_config():
    from mmengine.config import Config
    c = Config(dict(seed=1, config_name='experiments/x.yaml', round=100, obj=object()))
    d = _args_dict(c)
    assert d['seed'] == 1 and d['config_name'] == 'experiments/x.yaml' and 'obj' not in d
