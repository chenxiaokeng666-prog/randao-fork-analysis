"""The slot model used by Alpturer & Weinberg (2024) and Nagy et al. (2025).

Each of the ``L`` slots of an epoch is proposed by the adversary with probability ``alpha``,
independently (an idealisation of Ethereum's shuffle). The two quantities that matter are:

- the **tail** ``T``: the number of consecutive adversarial slots at the end of the epoch
  (the adversary can choose to propose or miss each of them, which changes the RANDAO output);
- the **count** ``C``: the number of adversarial slots among the remaining non-tail slots.

If the tail is shorter than ``L``, the slot just before it is honest, so ``C`` is
Binomial(``L - T - 1``, ``alpha``). If every slot is adversarial, ``T = L`` and ``C = 0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np

EPOCH_LENGTH = 32


@dataclass(frozen=True)
class EpochDistribution:
    """Joint distribution of (tail, count) for one epoch, as flat arrays of equal length."""

    tail: np.ndarray
    count: np.ndarray
    prob: np.ndarray
    alpha: float
    L: int


def tail_probability(t: int, alpha: float, L: int = EPOCH_LENGTH) -> float:
    """P(T = t): ``(1 - alpha) * alpha**t`` for ``t < L``, and ``alpha**L`` for ``t = L``."""
    if not 0 <= t <= L:
        raise ValueError(f"tail length must be in [0, {L}], got {t}")
    return alpha**L if t == L else (1 - alpha) * alpha**t


def epoch_distribution(alpha: float, L: int = EPOCH_LENGTH) -> EpochDistribution:
    """All (tail, count) pairs with their probabilities. The probabilities sum to 1."""
    if not 0 <= alpha < 1:
        raise ValueError(f"alpha must be in [0, 1), got {alpha}")
    tails, counts, probs = [], [], []
    for t in range(L + 1):
        pt = tail_probability(t, alpha, L)
        if t == L:
            tails.append(t)
            counts.append(0)
            probs.append(pt)
            continue
        n = L - t - 1
        for c in range(n + 1):
            tails.append(t)
            counts.append(c)
            probs.append(pt * comb(n, c) * alpha**c * (1 - alpha) ** (n - c))
    return EpochDistribution(np.array(tails), np.array(counts), np.array(probs), alpha, L)


def sample_epoch_slots(
    alpha: float, n_epochs: int, rng: np.random.Generator, L: int = EPOCH_LENGTH
) -> np.ndarray:
    """Boolean array of shape (n_epochs, L): True where the adversary proposes."""
    return rng.random((n_epochs, L)) < alpha


def tail_and_count(slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tail length and non-tail adversarial count for each row of a boolean slot array."""
    L = slots.shape[1]
    honest_from_end = ~slots[:, ::-1]
    has_honest = honest_from_end.any(axis=1)
    tail = np.where(has_honest, honest_from_end.argmax(axis=1), L)
    total = slots.sum(axis=1)
    return tail, total - tail
