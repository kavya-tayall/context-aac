import random

import numpy as np

from personalize import PersonalModel, make_user, simulate


def test_personal_model_starts_at_base_and_learns():
    T = np.array([[0.5, 0.2], [0.5, 0.8]])
    m = PersonalModel(T, strength=10)
    ps = np.array([1.0, 0.0])
    assert np.allclose(m.phrase_probs(ps), T @ ps)
    for _ in range(20):
        m.update(1, ps)
    assert m.phrase_probs(ps)[1] > 0.8  # learned the user prefers phrase 1 here


def test_make_user_is_a_distribution_within_fitting_phrases():
    T = np.array([[0.5, 0.0], [0.5, 1.0], [0.0, 0.0]])
    place, P = make_user(random.Random(0), [0, 1], T, n_places=1, n_habits=1)
    assert np.isclose(place.sum(), 1.0)
    assert np.allclose(P.sum(0), 1.0)
    assert (P[T == 0] == 0).all()  # never says phrases that don't fit


def test_personalized_beats_base_with_perfect_camera():
    rng = np.random.default_rng(0)
    T = rng.random((12, 3)); T /= T.sum(0)
    phrases = [f"phrase {c} {i}" for i, c in enumerate("abcdefghijkl")]
    photos = {j: [j] for j in range(3)}
    p_scene = np.eye(3)
    r = simulate(T, photos, p_scene, phrases, n_users=10, n_taps=100, seed=1)
    assert r["Personalized"][1][50:].mean() > r["Base model"][1][50:].mean()
    assert np.allclose(r["Base model"][0], r["Oracle scene"][0])  # perfect camera
