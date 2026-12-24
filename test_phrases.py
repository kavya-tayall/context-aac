import pytest

from phrases import expand, load_mapping, load_phrases, target_probs

MAPPING = {"home": ["kitchen", "bedroom"], "park": ["beach"]}


def test_expand_default_weights():
    assert expand("@home", MAPPING) == {"kitchen": 2.0, "bedroom": 2.0}
    assert expand("beach", MAPPING) == {"beach": 3.0}
    assert expand("@all", MAPPING) == {"kitchen": 1.0, "bedroom": 1.0, "beach": 1.0}


def test_expand_override_and_max():
    assert expand("kitchen:1;@home", MAPPING) == {"kitchen": 2.0, "bedroom": 2.0}
    assert expand("beach:5", MAPPING) == {"beach": 5.0}


def test_expand_rejects_typos():
    with pytest.raises(ValueError):
        expand("kitchn", MAPPING)


def test_target_probs_columns_sum_to_one():
    ps = {"a": {"kitchen": 3.0}, "b": {"kitchen": 1.0, "beach": 1.0}}
    t = target_probs(ps, ["kitchen", "beach"])
    assert t == [[0.75, 0.0], [0.25, 1.0]]


def test_real_phrase_file_loads():
    mapping = load_mapping()
    phrases = load_phrases(mapping=mapping)
    assert len(phrases) > 100
    for scenes in mapping.values():
        for s in scenes:
            assert sum(s in v for v in phrases.values()) >= 5, s
