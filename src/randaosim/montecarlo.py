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


@dataclass(frozen=True)
class ForkingMCResult:
    """Outcome of simulating the selfish-mixing + forking policy.

    The action fractions are over epochs and add up to 1:
    ``honest`` (no manipulation), ``selfish_mixing`` (missed at least one tail slot),
    ``fork`` (reorged an honest tail block) and ``regret`` (hid slot 30, then gave it up).
    ``throughput_loss`` is the fraction of slots without a canonical block (missed or reorged).
    """

    share: float
    share_stderr: float
    honest: float
    selfish_mixing: float
    fork: float
    regret: float
    throughput_loss: float
    n_epochs: int


def simulate_forking(
    alpha: float, n_epochs: int = 100_000, seed: int | None = 0, m: int = 2, p_boost: float = 0.4
) -> ForkingMCResult:
    """Simulate the optimal policy of :func:`randaosim.forking.solve` (tail cap ``m``)."""
    from . import forking

    rng = np.random.default_rng(seed)
    sol = forking.solve(alpha, p_boost=p_boost, m=m)
    model = forking._Model(alpha, p_boost, m, allow_fork=True)
    U = np.array([sol.values[s] for s in model.states])
    out = model.out

    sorted_by_tail = {}
    for cur_tail in forking.tail_labels(m):
        nxt = model.next_idx[cur_tail]
        X = out.count + U[nxt]
        order = np.argsort(X, kind="stable")
        xs, ps = X[order], out.prob[order]
        cdf = np.cumsum(ps)
        cdf[-1] = 1.0
        inner = np.maximum(xs[:, None], xs[None, :] - 1) @ ps
        sorted_by_tail[cur_tail] = (xs, cdf, order, nxt, float((xs * ps).sum()), inner)

    def draw(cdf: np.ndarray, n: int = 1) -> int:
        return int(np.searchsorted(cdf, rng.random() ** (1.0 / n), side="left"))

    state = model.index["H·*H"]
    reward = np.empty(n_epochs)
    counts = {"honest": 0, "selfish_mixing": 0, "fork": 0, "regret": 0}
    lost_slots = 0
    for e in range(n_epochs):
        as_, cur_tail = model.states[state].split("*")
        xs, cdf, order, nxt, mean, inner = sorted_by_tail[cur_tail]
        if as_ == "H·":
            j, sac, action = draw(cdf), 0, "honest"
        elif as_ == "AH·A":
            j_fork = draw(cdf)
            if inner[j_fork] > mean:  # hide the slot-30 block
                j_alt = draw(cdf)
                if xs[j_fork] >= xs[j_alt] - 1:
                    j, sac, action = j_fork, 0, "fork"
                    lost_slots += 1  # the honest slot-31 block is reorged
                else:
                    j, sac, action = j_alt, 1, "regret"
            else:
                j, sac, action = draw(cdf), 0, "honest"
        else:
            t = len(as_) - 1
            best = (-np.inf, -1, 0)
            for k in range(t + 1):
                jj = draw(cdf, comb(t, k))
                if xs[jj] - k > best[0]:
                    best = (xs[jj] - k, jj, k)
            _, j, sac = best
            action = "selfish_mixing" if sac > 0 else "honest"
        counts[action] += 1
        lost_slots += sac
        point = order[j]
        reward[e] = out.count[point] - sac
        state = int(nxt[point])
    share = reward.mean() / forking.L
    stderr = reward.std(ddof=1) / np.sqrt(n_epochs) / forking.L
    return ForkingMCResult(
        share=float(share),
        share_stderr=float(stderr),
        honest=counts["honest"] / n_epochs,
        selfish_mixing=counts["selfish_mixing"] / n_epochs,
        fork=counts["fork"] / n_epochs,
        regret=counts["regret"] / n_epochs,
        throughput_loss=lost_slots / (n_epochs * forking.L),
        n_epochs=n_epochs,
    )
