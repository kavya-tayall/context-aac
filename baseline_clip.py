"""Baselines, all scored with aac_eval:

1. No camera: phrases ranked alphabetically (plain prefix prediction).
2. CLIP setting: CLIP guesses the broad setting (restaurant, park, ...)
   and phrases from likely settings rank higher.
3. CLIP scene: CLIP guesses the exact scene (coffee shop, playground, ...)
   and phrases that fit likely scenes rank higher.

A phrase's score is log P(it fits), where P(it fits) adds up the
probability of every setting/scene it belongs to. CLIP's direct
image-phrase similarity breaks ties.

Run on Colab (GPU):  python baseline_clip.py
"""

import csv

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from aac_eval import build_examples, evaluate
from phrases import load_mapping, load_phrases

MODEL = "openai/clip-vit-base-patch32"
TIE_BREAK_WEIGHT = 0.1

SETTING_PROMPTS = {
    "restaurant": "a photo of a restaurant or cafe",
    "classroom": "a photo of a classroom or school library",
    "home": "a photo of a room inside a home",
    "doctor": "a photo of a hospital room, clinic or pharmacy",
    "store": "a photo of a store or supermarket",
    "park": "a photo of a park, playground or beach",
    "transit": "a photo of a bus, train, station or airport",
    "gym": "a photo of a gym, pool or sports court",
}
# Places365 names that read badly as English.
SCENE_NAMES = {
    "kindergarden_classroom": "kindergarten classroom",
    "general_store/indoor": "general store",
    "subway_station/platform": "subway platform",
    "bus_station/indoor": "bus station",
    "library/indoor": "library",
    "gymnasium/indoor": "gym",
    "swimming_pool/indoor": "indoor swimming pool",
    "basketball_court/indoor": "indoor basketball court",
    "bus_interior": "inside of a bus",
    "train_interior": "inside of a train",
}


def scene_prompt(scene):
    return f"a photo of a {SCENE_NAMES.get(scene, scene.replace('_', ' '))}"


def load_test_images(path="data/images.csv"):
    with open(path) as f:
        return [(r["image_path"], r["setting"], r["scene"])
                for r in csv.DictReader(f) if r["split"] == "test"]


@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL).to(device).eval()
    proc = CLIPProcessor.from_pretrained(MODEL)

    mapping = load_mapping()
    settings = list(mapping)
    scenes = [s for st in settings for s in mapping[st]]
    scene_setting = {s: st for st in settings for s in mapping[st]}
    phrase_scenes = load_phrases(mapping=mapping)
    phrases = list(phrase_scenes)
    test_images = load_test_images()

    # Which settings / scenes each phrase belongs to, as 0/1 matrices.
    fits_scene = torch.tensor([[s in phrase_scenes[p] for s in scenes]
                               for p in phrases], dtype=torch.float, device=device)
    fits_setting = torch.tensor(
        [[any(scene_setting[s] == st for s in phrase_scenes[p]) for st in settings]
         for p in phrases], dtype=torch.float, device=device)

    def embed_text(texts):
        t = proc(text=texts, return_tensors="pt", padding=True).to(device)
        out = model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
        e = model.text_projection(out.pooler_output)
        return e / e.norm(dim=-1, keepdim=True)

    setting_emb = embed_text([SETTING_PROMPTS[s] for s in settings])
    scene_emb = embed_text([scene_prompt(s) for s in scenes])
    phrase_emb = embed_text(phrases)
    scale = model.logit_scale.exp()

    results = {"CLIP setting": ({}, {}), "CLIP scene": ({}, {})}
    for i in range(0, len(test_images), 64):
        batch = test_images[i:i + 64]
        imgs = [Image.open(p).convert("RGB") for p, _, _ in batch]
        x = proc(images=imgs, return_tensors="pt").to(device)
        img = model.visual_projection(
            model.vision_model(pixel_values=x["pixel_values"]).pooler_output)
        img = img / img.norm(dim=-1, keepdim=True)

        p_setting = (scale * img @ setting_emb.T).softmax(-1)
        p_scene = (scale * img @ scene_emb.T).softmax(-1)
        tie = TIE_BREAK_WEIGHT * (img @ phrase_emb.T)

        # P(phrase fits) = sum of probabilities of the places it fits.
        s_setting = (p_setting @ fits_setting.T).clamp_min(1e-9).log() + tie
        s_scene = (p_scene @ fits_scene.T).clamp_min(1e-9).log() + tie
        # Scene model's setting guess = setting with most total scene probability.
        p_scene_setting = torch.stack(
            [p_scene[:, [scenes.index(s) for s in mapping[st]]].sum(-1)
             for st in settings], -1)

        for j, (path, _, _) in enumerate(batch):
            for name, scores, pred_from in [
                ("CLIP setting", s_setting, p_setting),
                ("CLIP scene", s_scene, p_scene_setting),
            ]:
                row = scores[j].tolist()
                results[name][0][path] = dict(zip(phrases, row))
                results[name][1][path] = settings[pred_from[j].argmax().item()]

    examples = build_examples(test_images, phrase_scenes)

    flat = {p: 0.0 for p in phrases}
    rows = [("No camera", evaluate(
        examples, {p: flat for p, _, _ in test_images},
        {p: settings[0] for p, _, _ in test_images}))]
    rows += [(name, evaluate(examples, sc, pred)) for name, (sc, pred) in results.items()]

    print(f"{len(test_images)} test images, {len(examples)} examples, "
          f"{len(phrases)} phrases, {len(settings)} settings\n")
    print("| Model | Setting acc. | Top-5 hit | KSR |")
    print("|---|---|---|---|")
    for name, r in rows:
        print(r.as_row(name))


if __name__ == "__main__":
    main()
