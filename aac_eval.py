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


def taps_to_say(target: str, scores: Dict[str, float], k: int = 5) -> int:
    """How many taps a user needs to produce `target` with predictions on."""
    for typed in range(len(target) + 1):
        if target in rank_phrases(scores, target[:typed], k):
            return typed + 1  # letters typed so far + one tap to select
    return len(target)  # never suggested: typed the whole thing


@dataclass
class Example:
    image_id: str
    setting: str   # true setting of the image
    target: str    # phrase the simulated user wants to say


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
    n = hits = 0
    ksr_sum = 0.0
    setting_right = 0
    for ex in examples:
        scores = phrase_scores[ex.image_id]
        n += 1
        hits += ex.target in rank_phrases(scores, "", k)
        ksr_sum += 1 - taps_to_say(ex.target, scores, k) / len(ex.target)
        setting_right += predicted_setting[ex.image_id] == ex.setting
    if n == 0:
        raise ValueError("no examples to evaluate")
    return Results(n=n, top_k_hit=hits / n, ksr=ksr_sum / n,
                   setting_acc=setting_right / n)


def build_examples(test_images: Sequence[tuple[str, str]],
                   phrases_by_setting: Dict[str, List[str]]) -> List[Example]:
    """Every test image is paired with every phrase from its own setting."""
    return [Example(img, setting, ph)
            for img, setting in test_images
            for ph in phrases_by_setting[setting]]
