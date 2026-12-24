"""Load phrases and the scenes each one fits.

In data/phrases.csv the `scenes` column is a ;-separated list of:
  - a Places365 scene name, e.g. coffee_shop
  - @<setting>, meaning every scene in that setting, e.g. @restaurant
  - @all, meaning every scene
"""

import csv
import json
from typing import Dict, Set


def load_mapping(path: str = "data/scene_mapping.json") -> Dict[str, list]:
    with open(path) as f:
        mapping = json.load(f)
    mapping.pop("_note", None)
    return mapping


def expand(tokens: str, mapping: Dict[str, list]) -> Set[str]:
    all_scenes = {s for scenes in mapping.values() for s in scenes}
    out: Set[str] = set()
    for tok in tokens.split(";"):
        tok = tok.strip()
        if tok == "@all":
            out |= all_scenes
        elif tok.startswith("@"):
            if tok[1:] not in mapping:
                raise ValueError(f"unknown setting {tok}")
            out |= set(mapping[tok[1:]])
        elif tok in all_scenes:
            out.add(tok)
        else:
            raise ValueError(f"unknown scene {tok!r}")
    return out


def load_phrases(path: str = "data/phrases.csv",
                 mapping: Dict[str, list] | None = None) -> Dict[str, Set[str]]:
    """phrase -> set of scenes where it makes sense."""
    mapping = mapping or load_mapping()
    out: Dict[str, Set[str]] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            ph = row["phrase"].strip()
            if ph in out:
                raise ValueError(f"duplicate phrase {ph!r}")
            out[ph] = expand(row["scenes"], mapping)
    return out
