"""Fine-tune CLIP to rank AAC phrases from a photo.

Two ways to train, both starting from CLIP and retraining its last few
image layers:

  scene   Learn to recognize the exact scene, then rank phrases with
          P(phrase | photo) = sum_s P(scene s | photo) * P(phrase | scene s).
          Needs the weights in data/phrases.csv for every phrase it ranks.

  direct  Learn to put each photo's embedding close to the text embeddings
          of the phrases likely in that photo. Ranks any phrase from its
          text alone, so new phrases need no weights or retraining.

  combined  Blend of both: alpha * scene score + (1 - alpha) * direct score,
          with alpha picked on validation photos.

20% of phrases are hidden during training. The "unseen phrases" table
tests whether the direct model ranks them better than CLIP did before
training.

Run on Colab (GPU):  python finetune_clip.py
"""

import argparse
import csv
import hashlib
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import CLIPModel, CLIPTokenizer

from aac_eval import build_examples, evaluate
from baseline_clip import MODEL, scene_prompt
from phrases import load_mapping, load_phrases, target_probs

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
HOLDOUT_PCT = 20


def is_heldout(phrase: str) -> bool:
    return int(hashlib.md5(("holdout" + phrase).encode()).hexdigest(), 16) % 100 < HOLDOUT_PCT


def is_val(path: str) -> bool:
    """Without add_train_data.py, 10% of training photos are used to pick the
    best epoch. The test set is never used for any choice."""
    return int(hashlib.md5(("val" + path).encode()).hexdigest(), 16) % 10 == 0


class Photos(Dataset):
    def __init__(self, rows, scene_idx, train):
        self.rows, self.scene_idx = rows, scene_idx
        bicubic = transforms.InterpolationMode.BICUBIC
        if train:
            aug = [transforms.RandomResizedCrop(224, scale=(0.6, 1.0), interpolation=bicubic),
                   transforms.RandomHorizontalFlip()]
        else:
            aug = [transforms.Resize(224, interpolation=bicubic), transforms.CenterCrop(224)]
        self.tf = transforms.Compose(aug + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.tf(Image.open(r["image_path"]).convert("RGB")), self.scene_idx[r["scene"]]


class ImageEncoder(nn.Module):
    """CLIP's image half, compared against fixed text embeddings.

    `targets` is a matrix of text embeddings (scene prompts or phrases).
    Score = scale * cosine(photo, text). Before training this is exactly
    zero-shot CLIP.
    """

    def __init__(self, clip, targets):
        super().__init__()
        self.vision = clip.vision_model
        self.proj = clip.visual_projection
        self.register_buffer("targets", targets)
        self.log_scale = nn.Parameter(clip.logit_scale.detach().clone())

    def embed(self, x):
        e = self.proj(self.vision(pixel_values=x).pooler_output)
        return e / e.norm(dim=-1, keepdim=True)

    def forward(self, x):
        e = self.embed(x)
        return self.log_scale.exp() * e @ self.targets.T, e


def train(model, loader, val_fn, epochs, n_layers, soft_targets, device):
    """soft_targets[scene] = what the model should predict for a photo of that scene."""
    for p in model.parameters():
        p.requires_grad = False
    blocks = list(model.vision.encoder.layers[-n_layers:]) + [model.vision.post_layernorm, model.proj]
    backbone = [p for b in blocks for p in b.parameters()]
    groups = [{"params": backbone, "lr": 1e-5}, {"params": [model.log_scale], "lr": 1e-3}]
    for g in groups:
        for p in g["params"]:
            p.requires_grad = True

    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    # Learning rate: warm up over the first 10% of steps, then cosine decay to 0.
    steps = max(1, epochs * len(loader))
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                                              else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    soft_targets = soft_targets.to(device)

    best, best_state = -math.inf, None
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for x, scene in loader:
            x, scene = x.to(device), scene.to(device)
            with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
                logits, _ = model(x)
            # Cross-entropy against a soft target: matches the full distribution,
            # not just one right answer.
            loss = -(soft_targets[scene] * logits.float().log_softmax(-1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        score = val_fn(model)
        print(f"  epoch {epoch + 1}/{epochs}  loss {total / len(loader):.3f}  val {score:.4f}")
        if score > best:
            best = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    print(f"  kept best epoch (val {best:.4f})")
    return model


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, embs = [], []
    for x, _ in loader:
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits, e = model(x.to(device))
        probs.append(logits.float().softmax(-1).cpu())
        embs.append(e.float().cpu())
    return torch.cat(probs), torch.cat(embs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--layers", type=int, default=4, help="how many final vision blocks to retrain")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--save", default="checkpoints/direct_clip.pt")
    args = ap.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- phrases, scenes, and P(phrase | scene) ----
    mapping = load_mapping()
    settings = list(mapping)
    scenes = [s for st in settings for s in mapping[st]]
    scene_idx = {s: i for i, s in enumerate(scenes)}
    setting_of = torch.tensor([settings.index(st) for st in settings for _ in mapping[st]])
    phrase_scenes = load_phrases(mapping=mapping)
    phrases = list(phrase_scenes)
    T = torch.tensor(target_probs(phrase_scenes, scenes))          # [phrase, scene]
    seen = [i for i, p in enumerate(phrases) if not is_heldout(p)]
    unseen = [i for i, p in enumerate(phrases) if is_heldout(p)]
    T_seen = T[seen] / T[seen].sum(0, keepdim=True)                # renormalize per scene

    # ---- photos ----
    with open("data/images.csv") as f:
        rows = list(csv.DictReader(f))
    if any(r["split"] == "val" for r in rows):  # after add_train_data.py
        train_rows = [r for r in rows if r["split"] == "train"]
        val_rows = [r for r in rows if r["split"] == "val"]
    else:
        train_rows = [r for r in rows if r["split"] == "train" and not is_val(r["image_path"])]
        val_rows = [r for r in rows if r["split"] == "train" and is_val(r["image_path"])]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"photos: train {len(train_rows)}  val {len(val_rows)}  test {len(test_rows)}")
    print(f"phrases: {len(seen)} used in training, {len(unseen)} hidden\n")

    def loader(rs, is_train):
        return DataLoader(Photos(rs, scene_idx, is_train), batch_size=args.batch_size,
                          shuffle=is_train, drop_last=is_train, num_workers=2,
                          pin_memory=device == "cuda")

    train_loader, val_loader, test_loader = (
        loader(train_rows, True), loader(val_rows, False), loader(test_rows, False))
    val_scene = torch.tensor([scene_idx[r["scene"]] for r in val_rows])

    # ---- text embeddings (CLIP's text half stays frozen) ----
    clip = CLIPModel.from_pretrained(MODEL)
    tok = CLIPTokenizer.from_pretrained(MODEL)

    @torch.no_grad()
    def embed_text(texts):
        t = tok(texts, return_tensors="pt", padding=True)
        out = clip.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
        e = clip.text_projection(out.pooler_output)
        return e / e.norm(dim=-1, keepdim=True)

    scene_text = embed_text([scene_prompt(s) for s in scenes])
    phrase_text = embed_text(phrases)

    def fresh(targets):
        return ImageEncoder(CLIPModel.from_pretrained(MODEL), targets).to(device)

    # ---- evaluation helpers ----
    test_images = [(r["image_path"], r["setting"], r["scene"]) for r in test_rows]
    test_scene = torch.tensor([scene_idx[sc] for _, _, sc in test_images])

    def subset_phrases(idx):
        return {phrases[i]: phrase_scenes[phrases[i]] for i in idx}

    val_images = [(r["image_path"], r["setting"], r["scene"]) for r in val_rows]
    examples_all = build_examples(test_images, phrase_scenes)
    examples_val = build_examples(val_images, phrase_scenes)
    examples_unseen = build_examples(test_images, subset_phrases(unseen))

    def run_eval(log_p, p_setting, idx, examples, images):
        names = [phrases[i] for i in idx]
        scores = {p: dict(zip(names, log_p[k].tolist())) for k, (p, _, _) in enumerate(images)}
        pred = {p: settings[p_setting[k].argmax().item()] for k, (p, _, _) in enumerate(images)}
        return evaluate(examples, scores, pred)

    def table_row(name, log_p, p_setting, idx, examples):
        r = run_eval(log_p, p_setting, idx, examples, test_images)
        return f"| {name} | {r.setting_acc:.1%} | {r.top_k_hit:.1%} | {r.ksr:.1%} |"

    def setting_from_scene(p_scene):
        return torch.zeros(len(p_scene), len(settings)).index_add_(1, setting_of, p_scene)

    def setting_from_phrases(p_phr, idx):
        # Which setting do the predicted phrases point to? Use P(scene | phrases) ~ p_phr @ T.
        p_scene = p_phr @ T[idx]
        return setting_from_scene(p_scene / p_scene.sum(-1, keepdim=True))

    def from_scene_probs(p_scene, idx):
        p = p_scene @ T[idx].T
        return p.clamp_min(1e-9).log(), setting_from_scene(p_scene)

    def from_phrase_logits(img_emb, scale, idx):
        p = (scale * img_emb @ phrase_text[idx].T).softmax(-1)
        return p.clamp_min(1e-9).log(), setting_from_phrases(p, idx)

    all_idx = list(range(len(phrases)))
    rows_all, rows_unseen = [], []

    # No camera and oracle.
    common = T.mean(-1)
    n = len(test_images)
    first = torch.zeros(n, len(settings)); first[:, 0] = 1
    rows_all.append(table_row("No camera", common.log().expand(n, -1), first, all_idx, examples_all))
    rows_unseen.append(table_row("No camera", common[unseen].log().expand(n, -1), first, unseen, examples_unseen))

    # Zero-shot CLIP, both ways.
    zs = fresh(scene_text)
    p_scene, img_emb = predict(zs, test_loader, device)
    scale = zs.log_scale.exp().item()
    rows_all.append(table_row("Zero-shot CLIP (scene)", *from_scene_probs(p_scene, all_idx), all_idx, examples_all))
    rows_all.append(table_row("Zero-shot CLIP (direct)", *from_phrase_logits(img_emb, scale, all_idx), all_idx, examples_all))
    rows_unseen.append(table_row("Zero-shot CLIP (direct)", *from_phrase_logits(img_emb, scale, unseen), unseen, examples_unseen))
    del zs

    # Fine-tuned: scene.
    print("training: scene")
    def val_scene_acc(m):
        p, _ = predict(m, val_loader, device)
        return (p.argmax(-1) == val_scene).float().mean().item()
    eye = torch.eye(len(scenes)) * 0.9 + 0.1 / len(scenes)   # label smoothing
    model = train(fresh(scene_text), train_loader, val_scene_acc, args.epochs, args.layers, eye, device)
    p_scene, _ = predict(model, test_loader, device)
    p_scene_val, _ = predict(model, val_loader, device)
    scene_acc = (p_scene.argmax(-1) == test_scene).float().mean().item()
    rows_all.append(table_row("Fine-tuned (scene)", *from_scene_probs(p_scene, all_idx), all_idx, examples_all))
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "model": MODEL, "scenes": scenes},
               str(Path(args.save).with_name("scene_clip.pt")))
    del model

    # Fine-tuned: direct, trained on seen phrases only.
    print("training: direct")
    seen_text = phrase_text[seen]
    def val_likelihood(m):
        # Average log P(phrase) under the true distribution (higher = better).
        p, _ = predict(m, val_loader, device)
        return (T_seen.T[val_scene] * p.clamp_min(1e-9).log()).sum(-1).mean().item()
    model = train(fresh(seen_text), train_loader, val_likelihood, args.epochs, args.layers,
                  T_seen.T, device)
    _, img_emb = predict(model, test_loader, device)
    _, img_emb_val = predict(model, val_loader, device)
    scale = model.log_scale.exp().item()
    rows_all.append(table_row("Fine-tuned (direct)", *from_phrase_logits(img_emb, scale, all_idx), all_idx, examples_all))

    # Combined: pick alpha on validation photos (by keystroke savings), then test once.
    def combine(p_sc, emb, alpha):
        ls, p_set = from_scene_probs(p_sc, all_idx)
        ld, _ = from_phrase_logits(emb, scale, all_idx)
        return alpha * ls + (1 - alpha) * ld, p_set
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    val_ksr = {a: run_eval(*combine(p_scene_val, img_emb_val, a), all_idx, examples_val, val_images).ksr
               for a in alphas}
    best_alpha = max(alphas, key=lambda a: val_ksr[a])
    print("combined, val KSR by alpha: " + "  ".join(f"{a}: {v:.2%}" for a, v in val_ksr.items()))
    rows_all.append(table_row(f"Combined (alpha={best_alpha})",
                              *combine(p_scene, img_emb, best_alpha), all_idx, examples_all))
    rows_unseen.append(table_row("Fine-tuned (direct)", *from_phrase_logits(img_emb, scale, unseen), unseen, examples_unseen))

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "model": MODEL, "phrases": phrases,
                "seen": seen}, args.save)

    oracle = F.one_hot(test_scene, len(scenes)).float()
    rows_all.append(table_row("Oracle (true scene)", *from_scene_probs(oracle, all_idx), all_idx, examples_all))
    rows_unseen.append(table_row("Oracle (true scene)", *from_scene_probs(oracle, unseen), unseen, examples_unseen))

    header = "| Model | Setting acc. | Top-5 hit | KSR |\n|---|---|---|---|"
    print(f"\nfine-tuned scene accuracy (43 scenes): {scene_acc:.1%}")
    print(f"saved direct model to {args.save}\n")
    print(f"ALL PHRASES ({len(phrases)}), {len(test_images)} test photos\n{header}")
    print("\n".join(rows_all))
    print(f"\nUNSEEN PHRASES ({len(unseen)} never used in training)\n{header}")
    print("\n".join(rows_unseen))


if __name__ == "__main__":
    main()
