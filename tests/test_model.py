import numpy as np
import pytest

from randaosim import bitcoin, model


@pytest.mark.parametrize("alpha", [0.01, 0.2, 0.45])
def test_epoch_distribution_sums_to_one(alpha):
    d = model.epoch_distribution(alpha)
    assert d.prob.sum() == pytest.approx(1.0, abs=1e-12)
    # expected adversarial slots per epoch is alpha * L
    assert (d.prob * (d.tail + d.count)).sum() == pytest.approx(alpha * model.EPOCH_LENGTH, rel=1e-12)


def test_tail_and_count_on_known_strings():
    H, A = False, True
    slots = np.array(
        [
            [H] * 30 + [A, A],  # tail 2, count 0
            [A] + [H] * 30 + [A],  # tail 1, count 1
            [A] * 32,  # tail 32
            [A] * 31 + [H],  # tail 0, count 31
        ]
    )
    tail, count = model.tail_and_count(slots)
    assert tail.tolist() == [2, 1, 32, 0]
    assert count.tolist() == [0, 1, 0, 31]


def test_sampled_tail_matches_distribution():
    rng = np.random.default_rng(0)
    tail, _ = model.tail_and_count(model.sample_epoch_slots(0.3, 200_000, rng))
    for t in range(4):
        p = model.tail_probability(t, 0.3)
        se = np.sqrt(p * (1 - p) / len(tail))
        assert abs((tail == t).mean() - p) < 4 * se


def test_bitcoin_threshold_and_validation():
    assert bitcoin.profitability_threshold(0.0) == pytest.approx(1 / 3)
    assert bitcoin.profitability_threshold(1.0) == 0.0
    # at gamma = 0.5 the threshold is 0.25, where SM1 earns exactly the fair share
    assert bitcoin.selfish_mining_revenue(0.25, 0.5) == pytest.approx(0.25, abs=1e-12)
    with pytest.raises(ValueError):
        bitcoin.selfish_mining_revenue(0.6)
