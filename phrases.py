"""Load phrases and how likely each one is in each scene.

In data/phrases.csv the `scenes` column is a ;-separated list of tokens:
  coffee_shop      an exact Places365 scene          (default weight 3)
  @restaurant      every scene in that setting       (default weight 2)
  @all             every scene                       (default weight 1)
Add :<weight> to override, e.g. coffee_shop:1 or @restaurant:3.
If a phrase reaches the same scene through two tokens, the higher weight wins.
"""

import csv
import json
from typing import Dict, List

DEFAULT_WEIGHT = {"scene": 3.0, "setting": 2.0, "all": 1.0}


def load_mapping(path: str = "data/scene_mapping.json") -> Dict[str, list]:
    with open(path) as f:
        mapping = json.load(f)
    mapping.pop("_note", None)
    return mapping


def expand(tokens: str, mapping: Dict[str, list]) -> Dict[str, float]:
    """'coffee_shop;@all' -> {scene: weight}."""
    all_scenes = [s for scenes in mapping.values() for s in scenes]
    out: Dict[str, float] = {}
    for tok in tokens.split(";"):
        tok = tok.strip()
        name, _, w = tok.partition(":")
        if name == "@all":
            targets, kind = all_scenes, "all"
        elif name.startswith("@"):
            if name[1:] not in mapping:
                raise ValueError(f"unknown setting {name}")
            targets, kind = mapping[name[1:]], "setting"
        elif name in all_scenes:
            targets, kind = [name], "scene"
        else:
            raise ValueError(f"unknown scene {name!r}")
        weight = float(w) if w else DEFAULT_WEIGHT[kind]
        if weight <= 0:
            raise ValueError(f"weight must be positive: {tok}")
        for s in targets:
            out[s] = max(out.get(s, 0.0), weight)
    return out


def load_phrases(path: str = "data/phrases.csv",
                 mapping: Dict[str, list] | None = None) -> Dict[str, Dict[str, float]]:
    """phrase -> {scene: weight} for every scene where it makes sense."""
    mapping = mapping or load_mapping()
    out: Dict[str, Dict[str, float]] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            ph = row["phrase"].strip()
            if ph in out:
                raise ValueError(f"duplicate phrase {ph!r}")
            out[ph] = expand(row["scenes"], mapping)
    return out


def target_probs(phrase_scenes: Dict[str, Dict[str, float]],
                 scenes: List[str]) -> List[List[float]]:
    """T[i][j] = P(user wants phrase i | they are in scene j).

    Each scene's weights are normalized to sum to 1. Every model ranks
    phrases by P(phrase | photo) = sum_j P(scene j | photo) * T[i][j].
    """
    phrases = list(phrase_scenes)
    totals = [sum(phrase_scenes[p].get(s, 0.0) for p in phrases) for s in scenes]
    return [[phrase_scenes[p].get(s, 0.0) / totals[j] if totals[j] else 0.0
             for j, s in enumerate(scenes)] for p in phrases]
