"""Export the fine-tuned scene model for the browser and measure the tradeoffs.

Makes three versions of the model:
  fp32  full precision (what we trained)
  fp16  half precision: half the size
  int8  8-bit weights: about a quarter of the size

For each, reports file size, speed on one CPU thread (close to a browser),
and accuracy on the test set, so we can pick the best one for the app.

Also writes web/app_data.json: scenes, phrases and P(phrase | scene) for the app.

Run on Colab after finetune_clip.py:  python export_onnx.py
"""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from aac_eval import build_examples, evaluate
from finetune_clip import MEAN, STD, ImageEncoder, Photos
from phrases import load_mapping, load_phrases, target_probs


class SceneProbs(nn.Module):
    """Photo in, P(scene | photo) out. This is all the browser needs."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, pixel_values):
        logits, _ = self.encoder(pixel_values)
        return logits.softmax(-1)


def load_scene_model(checkpoint, scenes):
    from transformers import CLIPModel
    ck = torch.load(checkpoint, map_location="cpu")
    if ck.get("scenes") != scenes:
        raise ValueError("checkpoint was trained on a different scene list")
    clip = CLIPModel.from_pretrained(ck["model"])
    enc = ImageEncoder(clip, torch.zeros(len(scenes), clip.config.projection_dim))
    enc.load_state_dict(ck["state_dict"])
    return SceneProbs(enc).eval()


def export_fp32(model, path):
    dummy = torch.randn(1, 3, 224, 224)
    kwargs = dict(input_names=["pixel_values"], output_names=["scene_probs"],
                  dynamic_axes={"pixel_values": {0: "batch"}, "scene_probs": {0: "batch"}},
                  opset_version=17)
    try:
        torch.onnx.export(model, (dummy,), str(path), dynamo=False, **kwargs)
    except TypeError:  # older torch without the dynamo argument
        torch.onnx.export(model, (dummy,), str(path), **kwargs)
    return dummy


class Half(nn.Module):
    """Runs the model in float16 but takes and returns float32,
    so the app code is the same for every version."""

    def __init__(self, model):
        super().__init__()
        self.model = model.half()

    def forward(self, pixel_values):
        return self.model(pixel_values.half()).float()


def export_fp16(model, dst):
    import copy
    half = Half(copy.deepcopy(model)).eval()
    export_fp32(half, dst)  # same export call; inputs/outputs stay float32


def export_int8(src, dst):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)


def session(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # one thread, closer to a browser
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def latency_ms(sess, runs=30):
    x = np.random.randn(1, 3, 224, 224).astype(np.float32)
    for _ in range(3):
        sess.run(None, {"pixel_values": x})
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, {"pixel_values": x})
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/scene_clip.pt")
    ap.add_argument("--out", default="web/model")
    ap.add_argument("--limit", type=int, default=0, help="only test this many photos (0 = all)")
    args = ap.parse_args()

    mapping = load_mapping()
    settings = list(mapping)
    scenes = [s for st in settings for s in mapping[st]]
    setting_of = np.array([settings.index(st) for st in settings for _ in mapping[st]])
    phrase_scenes = load_phrases(mapping=mapping)
    phrases = list(phrase_scenes)
    T = np.array(target_probs(phrase_scenes, scenes))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- export ----
    model = load_scene_model(args.checkpoint, scenes)
    paths = {"fp32": out / "scene_fp32.onnx", "fp16": out / "scene_fp16.onnx",
             "int8": out / "scene_int8.onnx"}
    dummy = export_fp32(model, paths["fp32"])
    export_fp16(model, paths["fp16"])
    export_int8(paths["fp32"], paths["int8"])

    # ONNX must match PyTorch before we trust any number.
    with torch.no_grad():
        ref = model(dummy).numpy()
    got = session(paths["fp32"]).run(None, {"pixel_values": dummy.numpy()})[0]
    print(f"fp32 ONNX vs PyTorch max difference: {np.abs(ref - got).max():.2e}")

    # ---- test set ----
    with open("data/images.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    if args.limit:
        rows = rows[:args.limit]
    idx = {s: i for i, s in enumerate(scenes)}
    loader = DataLoader(Photos(rows, idx, False), batch_size=32, num_workers=2)
    test_images = [(r["image_path"], r["setting"], r["scene"]) for r in rows]
    examples = build_examples(test_images, phrase_scenes)
    truth = np.array([idx[r["scene"]] for r in rows])

    print(f"\n{len(rows)} test photos\n")
    print("| Version | Size | Latency (1 CPU thread) | Scene acc. | Top-5 hit | KSR |")
    print("|---|---|---|---|---|---|")
    for name, path in paths.items():
        sess = session(path)
        p = np.concatenate([sess.run(None, {"pixel_values": x.numpy()})[0] for x, _ in loader])
        p_phr = np.log(np.clip(p @ T.T, 1e-9, None))
        p_set = np.zeros((len(p), len(settings)))
        np.add.at(p_set.T, setting_of, p.T)
        scores = {ip: dict(zip(phrases, p_phr[i].tolist())) for i, (ip, _, _) in enumerate(test_images)}
        pred = {ip: settings[p_set[i].argmax()] for i, (ip, _, _) in enumerate(test_images)}
        r = evaluate(examples, scores, pred)
        size = path.stat().st_size / 1e6
        acc = (p.argmax(-1) == truth).mean()
        print(f"| {name} | {size:.0f} MB | {latency_ms(sess):.0f} ms | {acc:.1%} | "
              f"{r.top_k_hit:.1%} | {r.ksr:.1%} |")

    # ---- data for the web app ----
    app = {
        "settings": mapping,
        "scenes": scenes,
        "phrases": phrases,
        "phrase_given_scene": [[round(v, 6) for v in row] for row in T.tolist()],
        "image_mean": MEAN,
        "image_std": STD,
        "image_size": 224,
    }
    Path("web").mkdir(exist_ok=True)
    with open("web/app_data.json", "w") as f:
        json.dump(app, f)
    print("\nwrote web/app_data.json")


if __name__ == "__main__":
    main()
