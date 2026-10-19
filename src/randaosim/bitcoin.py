"""Bitcoin selfish mining (Eyal & Sirer, 2014): the baseline column of Table 2 in Nagy et al.

``gamma`` is the fraction of honest miners that mine on the selfish branch during a tie.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def selfish_mining_revenue(alpha: float, gamma: float = 1.0) -> float:
    """Relative revenue of the SM1 strategy (Eyal & Sirer 2014, eq. 8).

    >>> round(100 * selfish_mining_revenue(0.2, 1.0), 4)
    23.5165
    """
    if not 0 <= alpha < 0.5:
        raise ValueError(f"alpha must be in [0, 0.5), got {alpha}")
    if not 0 <= gamma <= 1:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    num = alpha * (1 - alpha) ** 2 * (4 * alpha + gamma * (1 - 2 * alpha)) - alpha**3
    den = 1 - alpha * (1 + (2 - alpha) * alpha)
    return num / den


def profitability_threshold(gamma: float) -> float:
    """Smallest alpha for which SM1 beats honest mining: (1 - gamma) / (3 - 2 gamma)."""
    return (1 - gamma) / (3 - 2 * gamma)


@dataclass(frozen=True)
class SelfishMiningMC:
    revenue: float
    stderr: float
    selfish_blocks: int
    honest_blocks: int


def simulate_selfish_mining(
    alpha: float, gamma: float = 1.0, n_blocks: int = 1_000_000, seed: int | None = 0
) -> SelfishMiningMC:
    """Monte Carlo of the SM1 state machine; returns the selfish pool's share of main-chain blocks.

    States: lead 0, lead 1, the tie state 0' (two public branches of length 1), and lead >= 2.
    The standard error is estimated from 50 batches.
    """
    rng = np.random.default_rng(seed)
    selfish_wins = rng.random(n_blocks) < alpha
    side = rng.random(n_blocks) < gamma  # used only in the tie state
    lead, tie = 0, False
    s = np.zeros(n_blocks, dtype=np.int64)  # selfish blocks credited at step i
    h = np.zeros(n_blocks, dtype=np.int64)  # honest blocks credited at step i
    for i in range(n_blocks):
        if tie:
            if selfish_wins[i]:
                s[i] = 2  # selfish extends its branch and publishes both blocks
            elif side[i]:
                s[i], h[i] = 1, 1  # honest miner builds on the selfish block
            else:
                h[i] = 2  # honest miner builds on the honest block
            tie, lead = False, 0
        elif selfish_wins[i]:
            lead += 1
        elif lead == 0:
            h[i] = 1
        elif lead == 1:
            tie, lead = True, 0  # selfish publishes its block: a race
        elif lead == 2:
            s[i], lead = 2, 0  # selfish publishes both and orphans the honest block
        else:
            s[i], lead = 1, lead - 1  # selfish reveals one block; its branch stays ahead
    total_s, total_h = int(s.sum()), int(h.sum())
    batches = np.array_split(np.arange(n_blocks), 50)
    rev = np.array([s[b].sum() / max(1, s[b].sum() + h[b].sum()) for b in batches])
    return SelfishMiningMC(
        revenue=total_s / (total_s + total_h),
        stderr=float(rev.std(ddof=1) / np.sqrt(len(batches))),
        selfish_blocks=total_s,
        honest_blocks=total_h,
    )
