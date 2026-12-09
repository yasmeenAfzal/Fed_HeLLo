"""Frozen closed-loop quadratic test of CP-7 (docs/MATH_VERIFICATION.md §1.14), run on utils/prism.py.
Same parameters, data streams and allocation as analysis/verify_math.py::_closed_loop; only the server
aggregation is the repository implementation (PrismLayerState)."""
import functools
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'analysis'))
import verify_math as ref  # noqa: E402
from utils.prism import PrismLayerState, successive_sampling_pi  # noqa: E402

ARMS = {  # name -> (mode, kalman, prism_sigma)
    'eq3': ('eq3', False, 'per_tier'),
    'adaptive': ('adaptive', False, 'per_tier'),
    'eq3+kalman': ('eq3', True, 'per_tier'),
    'adaptive+kalman': ('adaptive', True, 'per_tier'),
    'adaptive_pooled': ('adaptive', False, 'pooled'),
    'adaptive_pooled+kalman': ('adaptive', True, 'pooled'),
}


@functools.lru_cache(maxsize=None)
def closed_loop(seed, shift, arm, variant="tier_random", rounds=300):
    N, l, d, s = 100, 12, 20, 10
    rs = np.random.RandomState(seed)
    g = ref.gen(seed, 1400)
    tiers = np.array([0] * 60 + [1] * 30 + [2] * 10)
    budgets = np.array([3, 6, 12])[tiers]
    q = np.linspace(0.5, 1.5, l); q = q / q.sum()
    pi_tier = np.stack([successive_sampling_pi(q, c) for c in (3, 6, 12)])
    base = g.normal(size=(l, d)) * 3.0
    v = g.normal(size=(3, l, d))
    z = g.normal(size=(N, l, d))
    if variant == 'tier_random':
        offset = shift * v[tiers]
    else:
        offset = shift * ref.TIER_KAPPA[tiers][:, None, None] * v[0][None]
    opt_i = base[None] + offset + z
    opt = opt_i.mean(0)
    theta = np.zeros((l, d))
    mode, kal, smode = ARMS[arm]
    states = [PrismLayerState(kalman=kal, sigma_mode=smode) for _ in range(l)]
    dist = np.empty(rounds)
    for t in range(rounds):
        alloc = np.zeros((N, l))
        for i in range(N):
            c = budgets[i]
            alloc[i, rs.choice(l, size=c, replace=False, p=q) if c < l else np.arange(l)] = 1.0
        S = rs.choice(N, s, replace=False)
        local = np.repeat(theta[None], s, 0)
        for _ in range(5):
            local = local - 0.3 * ((local - opt_i[S]) + g.normal(size=(s, l, d)))
        delta = local - theta[None]
        om = np.full(s, 1.0 / s)
        pis = pi_tier[tiers[S]]
        for j in range(l):
            Cj = alloc[S, j] == 1
            u = states[j].step(delta[Cj, j], om[Cj], pis[Cj, j], tiers[S][Cj], mode=mode, round_=t)
            if u is not None:
                theta[j] += u.numpy()
        dist[t] = float(np.sum((theta - opt) ** 2))
    return dist


def table(seeds=range(5)):
    res = {}
    for variant, shift in (('tier_random', 0.0), ('tier_random', 1.0), ('tier_corr', 1.0)):
        for arm in ARMS:
            vals = [closed_loop(sd, shift, arm, variant) for sd in seeds]
            res[(variant, shift, arm)] = [float(x[-50:].mean()) for x in vals], vals
    return res


if __name__ == '__main__':
    res = table()
    print('closed loop (frozen CP-7 setup), mean of last 50 of 300 rounds, mean ± sd over seeds 0-4')
    print(f"{'variant':12s} {'shift':>5s} " + ' '.join(f'{a:>23s}' for a in ARMS))
    for (variant, shift) in (('tier_random', 0.0), ('tier_random', 1.0), ('tier_corr', 1.0)):
        cells = [f"{np.mean(res[(variant, shift, a)][0]):10.1f} ± {np.std(res[(variant, shift, a)][0]):5.1f}" for a in ARMS]
        print(f'{variant:12s} {shift:5.1f} ' + ' '.join(f'{c:>23s}' for c in cells))
