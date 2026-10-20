"""Attack strings from Nagy et al. (2025), Section 3.

An attack string describes who owns the slots around an epoch boundary, written
``<tail of epoch e>·<head of epoch e+1>``, e.g. ``AH·A``: the adversary owns slot 30, the honest
party owns slot 31 (the tail slot) and the adversary owns slot 0 of the next epoch.

This module covers the smallest model with forking, ``AS(2, 1) = {H·, A·, AA·, AH·A}``, and the
forking condition of Theorem 1.
"""

from __future__ import annotations

P_BOOST = 0.4

# The four attack strings of AS(2, 1) and the four possible tail endings AST(2).
ATTACK_STRINGS = ("H·", "A·", "AA·", "AH·A")
TAILS = ("H", "A", "AA", "AH")  # last two slots: HH, HA, AA, AH


def forking_feasible(a1: int, h: int, alpha: float, p_boost: float = P_BOOST) -> bool:
    """Theorem 1: with ``a1`` adversarial slots followed by ``h`` honest ones and then an
    adversarial slot, the adversary can ex-ante reorg the ``h`` honest blocks iff
    ``a1 >= (h * (1 - 2 alpha) - p_boost) / alpha``.

    >>> forking_feasible(1, 1, 0.2), forking_feasible(1, 1, 0.19)
    (True, False)
    """
    if alpha <= 0:
        return False
    return a1 >= (h * (1 - 2 * alpha) - p_boost) / alpha - 1e-12


def min_alpha_for_fork(a1: int = 1, h: int = 1, p_boost: float = P_BOOST) -> float:
    """Smallest stake that makes Theorem 1 hold: ``alpha >= (h - p_boost) / (a1 + 2 h)``."""
    return max(0.0, (h - p_boost) / (a1 + 2 * h))


def tail_label(last_two: str) -> str:
    """Map the last two slots of an epoch (e.g. ``"HA"``) to an element of ``TAILS``."""
    if len(last_two) != 2 or set(last_two) - {"A", "H"}:
        raise ValueError(f"expected two characters from {{A, H}}, got {last_two!r}")
    return {"HH": "H", "HA": "A", "AA": "AA", "AH": "AH"}[last_two]


def attack_string(tail: str, head: str, alpha: float, p_boost: float = P_BOOST) -> str:
    """Attack string of AS(2, 1) formed by an epoch's tail label and the next epoch's first slot.

    ``AH·A`` is only an attack string when forking is feasible (alpha >= 0.2 with the default
    proposer boost); otherwise the adversary behaves honestly there and the string is ``H·``.
    """
    if tail not in TAILS or head not in ("A", "H"):
        raise ValueError(f"bad tail/head: {tail!r}, {head!r}")
    if tail == "AA":
        return "AA·"
    if tail == "A":
        return "A·"
    if tail == "AH" and head == "A" and forking_feasible(1, 1, alpha, p_boost):
        return "AH·A"
    return "H·"
