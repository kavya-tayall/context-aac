"""Download Places365 (validation set, small 256px images) and keep only the
scenes that map to our 4 settings. Writes data/images.csv with a fixed
train/test split.

Run on Colab:  python prepare_data.py --root /content/places
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from torchvision.datasets import Places365


def short_name(cls: str) -> str:
    """'/l/library/indoor' -> 'library/indoor'."""
    return "/".join(cls.strip("/").split("/")[1:])


def is_test(path: str, test_frac: float) -> bool:
    # Hash-based split: same image always lands in the same split,
    # no matter when or where you run this.
    h = int(hashlib.md5(path.encode()).hexdigest(), 16)
    return (h % 1000) / 1000 < test_frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="places")
    ap.add_argument("--test-frac", type=float, default=0.3)
    args = ap.parse_args()

    mapping = json.loads(Path("data/scene_mapping.json").read_text())
    mapping.pop("_note", None)

    ds = Places365(args.root, split="val", small=True, download=True)
    names = {short_name(c): i for i, c in enumerate(ds.classes)}

    idx_to_setting = {}
    for setting, scenes in mapping.items():
        for s in scenes:
            if s not in names:
                print(f"WARNING: '{s}' is not a Places365 category, skipping")
                continue
            idx_to_setting[names[s]] = setting

    rows = []
    for path, label in ds.imgs:
        if label in idx_to_setting:
            split = "test" if is_test(path, args.test_frac) else "train"
            rows.append({"image_path": path, "setting": idx_to_setting[label],
                         "scene": short_name(ds.classes[label]), "split": split})

    out = Path("data/images.csv")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    for setting in mapping:
        n_tr = sum(r["setting"] == setting and r["split"] == "train" for r in rows)
        n_te = sum(r["setting"] == setting and r["split"] == "test" for r in rows)
        print(f"{setting:12s} train={n_tr:4d} test={n_te:4d}")
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
