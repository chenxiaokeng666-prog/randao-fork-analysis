"""Checks for the EAS(2, 1) forking model (Nagy et al. 2025, Section 4.2)."""

import pytest

from randaosim import attack_strings, forking, montecarlo, selfish_mixing


def test_theorem1_threshold_is_twenty_percent():
    assert attack_strings.min_alpha_for_fork(1, 1, 0.4) == pytest.approx(0.2)
    assert attack_strings.forking_feasible(1, 1, 0.2)
    assert not attack_strings.forking_feasible(1, 1, 0.199)
    # the boost goes to the adversary's on-time block in slot 0, so a weaker boost makes forking harder
    assert attack_strings.min_alpha_for_fork(1, 1, 0.2) > 0.2


def test_eas21_has_sixteen_states():
    assert len(forking.STATES) == 16
    assert set(attack_strings.ATTACK_STRINGS) == {"H·", "A·", "AA·", "AH·A"}


def test_epoch_outcomes_sum_to_one_and_mean_is_alpha():
    for m in (2, 5):
        out = forking.epoch_outcomes(0.3, m)
        assert out.prob.sum() == pytest.approx(1.0, abs=1e-12)
        assert (out.prob * out.count).sum() == pytest.approx(0.3 * 32, rel=1e-12)


@pytest.mark.parametrize("alpha", [0.25, 0.3, 0.35])
def test_eas21_beats_selfish_mixing_by_about_005_slots(alpha):
    # Paper, Section 4.1: the four-string strategy beats A&W selfish mixing "by ~0.05 more slots".
    delta = forking.solve(alpha).gain - selfish_mixing.solve(alpha).gain
    assert 0.03 < delta < 0.07


def test_below_twenty_percent_forking_is_impossible():
    r = forking.solve(0.15)
    assert all(p == 0.0 for p in r.p_hide.values())


def test_fig6_ordering_within_each_prefix():
    # Figure 6: for every attack-string prefix, the tail AA is worth most, then A (HA), then AH, then H (HH).
    v = forking.solve(0.3).values
    for prefix in ("H·", "A·", "AA·", "AH·A"):
        assert v[f"{prefix}*AA"] > v[f"{prefix}*A"] > v[f"{prefix}*AH"] > v[f"{prefix}*H"]
    # and the AA· prefix dominates the H· prefix
    assert all(v[f"AA·*{t}"] > v[f"H·*{t}"] for t in ("H", "A", "AA", "AH"))


def test_without_forking_large_m_recovers_selfish_mixing():
    alpha = 0.3
    no_fork = forking.solve(alpha, m=12, allow_fork=False).share
    assert 100 * no_fork == pytest.approx(100 * selfish_mixing.solve(alpha).share, abs=1e-4)


def test_share_increases_with_tail_cap():
    shares = [forking.solve(0.4, m=m).share for m in (2, 3, 4)]
    assert shares[0] < shares[1] < shares[2]


@pytest.mark.parametrize("alpha", [0.2, 0.35])
def test_forking_monte_carlo_within_3_sigma(alpha):
    exact = forking.solve(alpha).share
    mc = montecarlo.simulate_forking(alpha, n_epochs=30_000, seed=4)
    assert abs(mc.share - exact) < 3 * mc.share_stderr
    assert mc.honest + mc.selfish_mixing + mc.fork + mc.regret == pytest.approx(1.0)
    assert mc.fork > 0
