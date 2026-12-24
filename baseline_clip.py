"""Two baselines, scored with aac_eval:

1. No camera: phrases ranked alphabetically. Shows what typing with plain
   prefix prediction gets you.
2. CLIP zero-shot: CLIP guesses the setting from the photo, and phrases
   from likely settings rank higher. CLIP's direct image-phrase similarity
   breaks ties within a setting.

Your fine-tuned model later has to beat #2.

Run on Colab (GPU):  python baseline_clip.py
"""

import csv
from collections import defaultdict

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from aac_eval import build_examples, evaluate

SETTING_PROMPTS = {
    "restaurant": "a photo of a restaurant or cafe",
    "classroom": "a photo of a classroom or school library",
    "home": "a photo of a room inside a home",
    "doctor": "a photo of a hospital room or doctor's office",
}
TIE_BREAK_WEIGHT = 0.1  # how much direct image-phrase similarity matters


def load_phrases(path="data/phrases.csv"):
    by_setting = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            by_setting[row["setting"]].append(row["phrase"])
    return dict(by_setting)


def load_test_images(path="data/images.csv"):
    with open(path) as f:
        return [(r["image_path"], r["setting"])
                for r in csv.DictReader(f) if r["split"] == "test"]


@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    phrases_by_setting = load_phrases()
    settings = list(SETTING_PROMPTS)
    all_phrases = [(s, p) for s in settings for p in phrases_by_setting[s]]
    test_images = load_test_images()

    def embed_text(texts):
        t = proc(text=texts, return_tensors="pt", padding=True).to(device)
        # Call the text tower + projection directly: works on every
        # transformers version (get_text_features changed its return type).
        out = model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
        e = model.text_projection(out.pooler_output)
        return e / e.norm(dim=-1, keepdim=True)

    setting_emb = embed_text([SETTING_PROMPTS[s] for s in settings])
    phrase_emb = embed_text([p for _, p in all_phrases])
    scale = model.logit_scale.exp()

    clip_scores, clip_pred = {}, {}
    for i in range(0, len(test_images), 64):
        batch = test_images[i:i + 64]
        imgs = [Image.open(p).convert("RGB") for p, _ in batch]
        x = proc(images=imgs, return_tensors="pt").to(device)
        img_emb = model.visual_projection(
            model.vision_model(pixel_values=x["pixel_values"]).pooler_output)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)

        log_p_setting = (scale * img_emb @ setting_emb.T).log_softmax(-1)
        phrase_sim = img_emb @ phrase_emb.T

        for j, (path, _) in enumerate(batch):
            clip_pred[path] = settings[log_p_setting[j].argmax().item()]
            clip_scores[path] = {
                p: log_p_setting[j, settings.index(s)].item()
                   + TIE_BREAK_WEIGHT * phrase_sim[j, k].item()
                for k, (s, p) in enumerate(all_phrases)
            }

    examples = build_examples(test_images, phrases_by_setting)

    # Baseline 1: no camera. Equal scores -> alphabetical; guess one setting.
    flat = {p: 0.0 for _, p in all_phrases}
    no_cam = evaluate(examples, {p: flat for p, _ in test_images},
                      {p: settings[0] for p, _ in test_images})
    clip = evaluate(examples, clip_scores, clip_pred)

    print(f"{len(test_images)} test images, {len(examples)} examples\n")
    print("| Model | Setting acc. | Top-5 hit | KSR |")
    print("|---|---|---|---|")
    print(no_cam.as_row("No camera"))
    print(clip.as_row("CLIP zero-shot"))


if __name__ == "__main__":
    main()
