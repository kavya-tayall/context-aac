"""Evaluation harness for context-aware AAC.

Every model is scored the same way, so results are comparable:

1. The model looks at an image and gives every phrase a score
   (higher = more likely to be what the user wants to say).
2. We simulate a user who wants to say a target phrase:
   - The app shows the top-K phrases that match what has been typed so far.
   - If the target is shown, the user taps it (1 tap) and is done.
   - Otherwise the user types the next letter (1 tap) and we try again.
3. Keystroke savings rate (KSR) = 1 - taps_used / letters_in_phrase.
   KSR is the standard way AAC research measures how much effort a
   prediction system saves. 0% = no help, higher = better.

Pure Python on purpose: no torch needed, so it is easy to unit test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence


def rank_phrases(scores: Dict[str, float], prefix: str, k: int) -> List[str]:
    """Top-k phrases that start with what the user has typed, best score first."""
    p = prefix.lower()
    matches = [ph for ph in scores if ph.lower().startswith(p)]
    # Sort by score, then alphabetically so ties are deterministic.
    matches.sort(key=lambda ph: (-scores[ph], ph))
    return matches[:k]


def taps_to_say(target: str, scores: Dict[str, float], k: int = 5,
                ranked: List[str] | None = None) -> int:
    """How many taps a user needs to produce `target` with predictions on.

    `ranked` is every phrase sorted best-first; pass it in to avoid
    re-sorting for each target (same answer, much faster).
    """
    if ranked is None:
        ranked = rank_phrases(scores, "", len(scores))
    t = target.lower()
    for typed in range(len(target) + 1):
        prefix = t[:typed]
        shown = 0
        for ph in ranked:
            if ph.lower().startswith(prefix):
                if ph == target:
                    return typed + 1  # letters typed + one tap to select
                shown += 1
                if shown == k:
                    break
    return len(target)  # never suggested: typed the whole thing


@dataclass
class Example:
    image_id: str
    setting: str        # true setting of the image
    target: str         # phrase the simulated user wants to say
    weight: float = 1.0  # how likely that phrase is in this scene


@dataclass
class Results:
    n: int
    top_k_hit: float      # target in top-k before typing anything
    ksr: float            # mean keystroke savings rate
    setting_acc: float    # model's top setting == true setting

    def as_row(self, name: str) -> str:
        return (f"| {name} | {self.setting_acc:.1%} | {self.top_k_hit:.1%} "
                f"| {self.ksr:.1%} |")


def evaluate(
    examples: Iterable[Example],
    phrase_scores: Dict[str, Dict[str, float]],
    predicted_setting: Dict[str, str],
    k: int = 5,
) -> Results:
    """phrase_scores[image_id] -> {phrase: score}; predicted_setting[image_id] -> setting."""
    n = 0
    total_w = hits = ksr_sum = setting_right = 0.0
    ranked_cache: Dict[str, List[str]] = {}
    for ex in examples:
        scores = phrase_scores[ex.image_id]
        if ex.image_id not in ranked_cache:
            ranked_cache[ex.image_id] = rank_phrases(scores, "", len(scores))
        ranked = ranked_cache[ex.image_id]
        w = ex.weight
        n += 1
        total_w += w
        hits += w * (ex.target in ranked[:k])
        ksr_sum += w * (1 - taps_to_say(ex.target, scores, k, ranked) / len(ex.target))
        setting_right += w * (predicted_setting[ex.image_id] == ex.setting)
    if n == 0:
        raise ValueError("no examples to evaluate")
    # Weighted averages: likely phrases count more, like in real use.
    return Results(n=n, top_k_hit=hits / total_w, ksr=ksr_sum / total_w,
                   setting_acc=setting_right / total_w)


def build_examples(test_images: Sequence[tuple[str, str, str]],
                   phrase_scenes: Dict[str, Dict[str, float]]) -> List[Example]:
    """Pair each test image (path, setting, scene) with every phrase that
    fits its exact scene, weighted by how likely that phrase is there.
    Each image's weights sum to 1, so every photo counts equally."""
    out: List[Example] = []
    for img, setting, scene in test_images:
        fits = {ph: w[scene] for ph, w in phrase_scenes.items() if scene in w}
        total = sum(fits.values())
        out += [Example(img, setting, ph, w / total) for ph, w in fits.items()]
    return out
