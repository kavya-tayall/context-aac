from aac_eval import Example, build_examples, evaluate, rank_phrases, taps_to_say

SCORES = {"Can I see the menu?": 3.0, "Can I go outside?": 2.0, "I am cold.": 1.0}


def test_rank_filters_by_prefix_and_sorts():
    assert rank_phrases(SCORES, "can", 5) == ["Can I see the menu?", "Can I go outside?"]
    assert rank_phrases(SCORES, "", 1) == ["Can I see the menu?"]


def test_top_suggestion_costs_one_tap():
    assert taps_to_say("Can I see the menu?", SCORES, k=1) == 1


def test_needs_typing_when_not_shown():
    # With k=1, "I am cold." appears once "I" is typed: 1 letter + 1 select.
    assert taps_to_say("I am cold.", SCORES, k=1) == 2


def test_evaluate_perfect_model():
    examples = [Example("img1", "restaurant", "Can I see the menu?")]
    r = evaluate(examples, {"img1": SCORES}, {"img1": "restaurant"}, k=5)
    assert r.top_k_hit == 1.0 and r.setting_acc == 1.0
    assert abs(r.ksr - (1 - 1 / len("Can I see the menu?"))) < 1e-9


def test_build_examples_uses_exact_scene_and_weights():
    phrase_scenes = {"x": {"kitchen": 3.0}, "y": {"kitchen": 1.0, "bedroom": 2.0},
                     "z": {"bedroom": 3.0}}
    ex = build_examples([("a", "home", "kitchen")], phrase_scenes)
    assert {e.target: e.weight for e in ex} == {"x": 0.75, "y": 0.25}


def test_weighted_hits():
    examples = [Example("i", "s", "a", 0.75), Example("i", "s", "b", 0.25)]
    r = evaluate(examples, {"i": {"a": 2.0, "b": 1.0, "c": 3.0}}, {"i": "s"}, k=2)
    assert abs(r.top_k_hit - 0.75) < 1e-9  # c, a shown; b missed


def test_fast_path_matches_slow_path():
    import random
    rng = random.Random(0)
    words = ["can i see", "can we go", "i am cold", "i am hot", "where is", "can i have"]
    phrases = [f"{w} {i}" for w in words for i in range(5)]
    for _ in range(50):
        scores = {p: rng.random() for p in phrases}
        for t in phrases:
            slow = next((n + 1 for n in range(len(t) + 1)
                         if t in rank_phrases(scores, t[:n], 5)), len(t))
            assert taps_to_say(t, scores, 5) == slow
