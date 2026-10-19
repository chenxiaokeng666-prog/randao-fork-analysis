"""Monte Carlo simulation of a selfish-mixing policy.

Each simulated epoch starts with the adversary holding ``t`` tail slots. For every way of choosing
how many of them to miss (``k``), there are ``C(t, k)`` distinct RANDAO outputs, each an
independent draw of the next relevant epoch. The adversary evaluates every outcome with the value
function from :func:`randaosim.selfish_mixing.solve` and takes the best one.

Sampling ``2**t`` outcomes is avoided: the best of ``n`` i.i.d. draws from a discrete distribution
is sampled directly by inverting ``CDF**n``, which is exact.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np

from .model import EPOCH_LENGTH, epoch_distribution
from .selfish_mixing import solve


@dataclass(frozen=True)
class MCResult:
    """Outcome of a simulation.

    Attributes:
        share: adversarial slots proposed minus slots missed, per slot.
        share_stderr: standard error of ``share`` (CLT over epochs).
        missed_rate: fraction of all slots the adversary deliberately missed.
        manipulated_epochs: fraction of epochs where the adversary missed at least one slot.
        n_epochs: number of simulated epochs.
    """

    share: float
    share_stderr: float
    missed_rate: float
    manipulated_epochs: float
    n_epochs: int


def simulate_selfish_mixing(
    alpha: float,
    n_epochs: int = 100_000,
    seed: int | None = 0,
    L: int = EPOCH_LENGTH,
    values: np.ndarray | None = None,
) -> MCResult:
    """Simulate the optimal selfish-mixing policy (or the one implied by ``values``).

    ``values`` defaults to the solved relative values; passing ``np.zeros(L + 1)`` gives the
    myopic policy that only maximises the next epoch.
    """
    rng = np.random.default_rng(seed)
    if values is None:
        values = solve(alpha, L).values
    dist = epoch_distribution(alpha, L)
    X = dist.count + dist.tail + values[dist.tail]
    order = np.argsort(X, kind="stable")
    xs, cdf = X[order], np.cumsum(dist.prob[order])
    cdf[-1] = 1.0
    tails_sorted, counts_sorted = dist.tail[order], dist.count[order]

    def best_of(n: int) -> int:
        # index (in sorted order) of the maximum of n i.i.d. draws: P(idx <= i) = cdf[i] ** n
        u = rng.random()
        return int(np.searchsorted(cdf, u ** (1.0 / n), side="left"))

    # start from a stationary-ish tail: an honest-epoch draw
    t = int(dist.tail[rng.choice(len(dist.prob), p=dist.prob)])
    per_epoch = np.empty(n_epochs)
    missed_total = 0
    manipulated = 0
    for e in range(n_epochs):
        best_value, best_idx, best_k = -np.inf, -1, 0
        for k in range(t + 1):
            idx = best_of(comb(t, k))
            val = xs[idx] - k
            if val > best_value:
                best_value, best_idx, best_k = val, idx, k
        proposed = int(counts_sorted[best_idx] + tails_sorted[best_idx])
        per_epoch[e] = proposed - best_k
        missed_total += best_k
        manipulated += best_k > 0
        t = int(tails_sorted[best_idx])
    share = per_epoch.mean() / L
    stderr = per_epoch.std(ddof=1) / np.sqrt(n_epochs) / L
    return MCResult(
        share=float(share),
        share_stderr=float(stderr),
        missed_rate=missed_total / (n_epochs * L),
        manipulated_epochs=manipulated / n_epochs,
        n_epochs=n_epochs,
    )
