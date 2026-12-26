"""Personalization: learn each user's habits from the phrases they tap.

The camera model gives P(scene | photo). The base phrase model is
    P(phrase | photo) = sum_s P(s | photo) * P(phrase | s)
where P(phrase | s) comes from data/phrases.csv (the same for everyone).

The personal model keeps counts of what this user has said in each scene:
    P_user(phrase | s) = (count(phrase, s) + strength * P(phrase | s))
                         / (count(s) + strength)
Early on the counts are 0, so it equals the base model. As the user taps
more, their own habits take over. The scene isn't known for sure, so each
tap adds P(s | photo) to the count for every scene s (a "soft" count).

Simulated users: each has a few places they go often and favorite
phrases they say much more than average. We replay 200 taps per user and
report accuracy as they go, compared with:
  - Base model (no personalization)
  - Oracle scene (knows the true scene, but not the person)
  - Oracle user (knows the true scene AND the person's habits) = best possible

Run on Colab after finetune_clip.py:  python personalize.py
Use --zero-shot to use plain CLIP instead of the fine-tuned scene model.
"""

import argparse
import csv
import random
from typing import Dict, List

import numpy as np

from aac_eval import taps_to_say
from phrases import load_mapping, load_phrases, target_probs

WINDOWS = [(1, 20), (21, 50), (51, 100), (101, 200)]


# ---------------------------------------------------------------- users

def make_user(rng: random.Random, scenes: List[str], T: np.ndarray,
              n_places: int = 5, favorites_per_scene: int = 3, boost: float = 8.0,
              n_habits: int = 2, habit_boost: float = 4.0):
    """A simulated user: where they go and what they like to say.

    Returns (place_probs [scene], P_user [phrase, scene]).
    """
    n_phr, n_sc = T.shape
    # Most of their time is spent in a few places.
    place = np.full(n_sc, 0.2 / n_sc)
    n_places = min(n_places, n_sc)
    for j in rng.sample(range(n_sc), n_places):
        place[j] += 0.8 / n_places
    # In each scene they have favorite phrases; plus a couple of habits everywhere.
    mult = np.ones((n_phr, n_sc))
    for j in range(n_sc):
        fits = [i for i in range(n_phr) if T[i, j] > 0]
        for i in rng.sample(fits, min(favorites_per_scene, len(fits))):
            mult[i, j] *= boost
    for i in rng.sample(range(n_phr), min(n_habits, n_phr)):
        mult[i, :] *= habit_boost
    P = T * mult
    P = P / P.sum(0, keepdims=True)
    return place, P


# ---------------------------------------------------------------- model

class PersonalModel:
    def __init__(self, T: np.ndarray, strength: float = 10.0):
        self.T = T
        self.strength = strength
        self.counts = np.zeros_like(T)        # [phrase, scene], soft counts

    def phrase_probs(self, p_scene: np.ndarray) -> np.ndarray:
        per_scene = (self.counts + self.strength * self.T) / (self.counts.sum(0) + self.strength)
        return per_scene @ p_scene

    def update(self, phrase_idx: int, p_scene: np.ndarray) -> None:
        self.counts[phrase_idx] += p_scene


# ---------------------------------------------------------------- simulation

def simulate(T, photos_by_scene, p_scene_of, phrases, n_users=50, n_taps=200,
             strength=10.0, k=5, seed=0):
    """Returns {method: [(top5_hit, ksr) per tap index, averaged over users]}."""
    rng = random.Random(seed)
    n_sc = T.shape[1]
    methods = ["Base model", "Personalized", "Oracle scene", "Oracle user"]
    hit = {m: np.zeros(n_taps) for m in methods}
    ksr = {m: np.zeros(n_taps) for m in methods}
    available = [j for j in range(n_sc) if photos_by_scene[j]]

    for _ in range(n_users):
        place, P_user = make_user(rng, list(range(n_sc)), T)
        place = np.array([place[j] if j in available else 0.0 for j in range(n_sc)])
        place /= place.sum()
        model = PersonalModel(T, strength)
        for t in range(n_taps):
            j = rng.choices(range(n_sc), weights=place)[0]
            photo = rng.choice(photos_by_scene[j])
            target = rng.choices(range(len(phrases)), weights=P_user[:, j])[0]
            ps = p_scene_of[photo]
            onehot = np.eye(n_sc)[j]
            scores_by = {
                "Base model": T @ ps,
                "Personalized": model.phrase_probs(ps),
                "Oracle scene": T @ onehot,
                "Oracle user": P_user @ onehot,
            }
            for m, s in scores_by.items():
                scores = dict(zip(phrases, s.tolist()))
                tgt = phrases[target]
                ranked = sorted(phrases, key=lambda p: (-scores[p], p))
                hit[m][t] += tgt in ranked[:k]
                ksr[m][t] += 1 - taps_to_say(tgt, scores, k, ranked) / len(tgt)
            model.update(target, ps)   # the user tapped `target`

    return {m: (hit[m] / n_users, ksr[m] / n_users) for m in methods}


def report(results, n_taps):
    windows = [(a, b) for a, b in WINDOWS if a <= n_taps]
    head = " | ".join(f"taps {a}-{min(b, n_taps)}" for a, b in windows)
    lines = [f"| Model | {head} |", "|---" * (len(windows) + 1) + "|"]
    for metric, pos in [("Top-5 hit", 0), ("KSR", 1)]:
        lines.append(f"| **{metric}** |" + " |" * len(windows))
        for m, vals in results.items():
            v = vals[pos]
            cells = " | ".join(f"{v[a - 1:b].mean():.1%}" for a, b in windows)
            lines.append(f"| {m} | {cells} |")
    return "\n".join(lines)


# ---------------------------------------------------------------- camera model

def scene_probs_from_model(test_rows, scenes, checkpoint, zero_shot):
    """Run the (fine-tuned or zero-shot) scene model on the test photos."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import CLIPModel, CLIPTokenizer

    from baseline_clip import MODEL, scene_prompt
    from finetune_clip import ImageEncoder, Photos, predict

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip = CLIPModel.from_pretrained(MODEL)
    tok = CLIPTokenizer.from_pretrained(MODEL)
    with torch.no_grad():
        t = tok([scene_prompt(s) for s in scenes], return_tensors="pt", padding=True)
        out = clip.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
        text = clip.text_projection(out.pooler_output)
        text = text / text.norm(dim=-1, keepdim=True)
    model = ImageEncoder(clip, text)
    if not zero_shot:
        ck = torch.load(checkpoint, map_location="cpu")
        if ck.get("scenes") != scenes:
            raise ValueError("checkpoint was trained on a different scene list")
        model.load_state_dict(ck["state_dict"])
    model.to(device)
    idx = {s: i for i, s in enumerate(scenes)}
    loader = DataLoader(Photos(test_rows, idx, False), batch_size=64, num_workers=2)
    p, _ = predict(model, loader, device)
    return p.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/scene_clip.pt")
    ap.add_argument("--zero-shot", action="store_true")
    ap.add_argument("--users", type=int, default=50)
    ap.add_argument("--taps", type=int, default=200)
    ap.add_argument("--strength", type=float, default=10.0,
                    help="how many taps before the user's habits outweigh the defaults")
    args = ap.parse_args()

    mapping = load_mapping()
    scenes = [s for st in mapping for s in mapping[st]]
    phrase_scenes = load_phrases(mapping=mapping)
    phrases = list(phrase_scenes)
    T = np.array(target_probs(phrase_scenes, scenes))

    with open("data/images.csv") as f:
        test_rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    p_scene = scene_probs_from_model(test_rows, scenes, args.checkpoint, args.zero_shot)

    photos_by_scene: Dict[int, List[int]] = {j: [] for j in range(len(scenes))}
    for i, r in enumerate(test_rows):
        photos_by_scene[scenes.index(r["scene"])].append(i)

    results = simulate(T, photos_by_scene, p_scene, phrases,
                       n_users=args.users, n_taps=args.taps, strength=args.strength)
    model_name = "zero-shot CLIP" if args.zero_shot else args.checkpoint
    print(f"{args.users} simulated users x {args.taps} taps, camera model: {model_name}\n")
    print(report(results, args.taps))


if __name__ == "__main__":
    main()
