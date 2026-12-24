import pytest

from phrases import expand, load_mapping, load_phrases

MAPPING = {"home": ["kitchen", "bedroom"], "park": ["beach"]}


def test_expand_setting_scene_and_all():
    assert expand("@home", MAPPING) == {"kitchen", "bedroom"}
    assert expand("beach;kitchen", MAPPING) == {"beach", "kitchen"}
    assert expand("@all", MAPPING) == {"kitchen", "bedroom", "beach"}


def test_expand_rejects_typos():
    with pytest.raises(ValueError):
        expand("kitchn", MAPPING)


def test_real_phrase_file_loads():
    mapping = load_mapping()
    phrases = load_phrases(mapping=mapping)
    assert len(phrases) > 100
    # every scene should have at least a few phrases to suggest
    for scenes in mapping.values():
        for s in scenes:
            assert sum(s in v for v in phrases.values()) >= 5, s
