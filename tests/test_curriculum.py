import numpy as np
import pytest
import torch

from ducklab.curriculum import difficulty_scores, make_epoch_indices, pace_fraction

N, E = 1000, 10
SCORES = np.random.default_rng(0).random(N)


def test_pace_fraction_follows_formula():
    # f(e) = min(1, f0 + (1 - f0) * (e - 1) / (ramp * E)), f0 = 0.2, ramp = 0.5
    assert pace_fraction(1, E) == pytest.approx(0.2)
    assert pace_fraction(2, E) == pytest.approx(0.2 + 0.8 * 1 / 5)
    assert pace_fraction(6, E) == pytest.approx(1.0)
    assert pace_fraction(E, E) == 1.0


@pytest.mark.parametrize("ordering", ["curriculum", "anti", "random_paced"])
def test_paced_orderings_use_f_of_e(ordering):
    pick = make_epoch_indices(SCORES, ordering, E)
    for e in range(1, E + 1):
        assert len(pick(e)) == round(pace_fraction(e, E) * N)


def test_curriculum_takes_easiest_and_anti_takes_hardest():
    easy = set(make_epoch_indices(SCORES, "curriculum", E)(1))
    hard = set(make_epoch_indices(SCORES, "anti", E)(1))
    order = np.argsort(SCORES)
    assert easy == set(order[:200].tolist())
    assert hard == set(order[-200:].tolist())


def test_random_paced_has_same_count_but_is_not_curriculum():
    cur = make_epoch_indices(SCORES, "curriculum", E)
    rnd = make_epoch_indices(SCORES, "random_paced", E)
    for e in range(1, E + 1):
        assert len(rnd(e)) == len(cur(e))
    assert set(rnd(1)) != set(cur(1))
    assert len(set(rnd(1))) == len(rnd(1))


def test_standard_is_a_permutation_every_epoch():
    pick = make_epoch_indices(SCORES, "standard", E)
    for e in (1, 5, E):
        assert sorted(pick(e)) == list(range(N))
    assert pick(1) != pick(2)


@pytest.mark.parametrize("ordering", ["curriculum", "anti", "random_paced", "standard"])
def test_deterministic_with_seed_and_shuffled_inside_epoch(ordering):
    a = make_epoch_indices(SCORES, ordering, E, seed=3)
    b = make_epoch_indices(SCORES, ordering, E, seed=3)
    c = make_epoch_indices(SCORES, ordering, E, seed=4)
    assert a(2) == b(2)
    assert a(2) != c(2)
    assert all(isinstance(i, int) for i in a(2))
    if ordering == "curriculum":  # selected set is the easiest, but not presented in score order
        assert a(2) != sorted(a(2), key=lambda i: SCORES[i])


def test_unknown_ordering_raises():
    with pytest.raises(ValueError):
        make_epoch_indices(SCORES, "backwards", E)


def test_difficulty_scores_find_noisy_labels():
    # two separable clusters; flipped labels must come out as the hardest examples
    g = torch.Generator().manual_seed(0)
    n = 400
    y = torch.arange(n) % 2
    x = torch.randn(n, 1, 4, 4, generator=g) * 0.5 + (y.float() * 2 - 1).view(-1, 1, 1, 1) * 2
    noisy = torch.arange(0, n, 20)
    y_obs = y.clone()
    y_obs[noisy] = 1 - y_obs[noisy]
    scores = difficulty_scores(x, y_obs, n_classes=2, seed=0)
    assert scores.shape == (n,) and np.isfinite(scores).all()
    hardest = set(np.argsort(scores)[-len(noisy):].tolist())
    assert len(hardest & set(noisy.tolist())) >= 0.9 * len(noisy)
    np.testing.assert_allclose(scores, difficulty_scores(x, y_obs, n_classes=2, seed=0))
