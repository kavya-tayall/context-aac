"""Add more training photos from the Places365 training set.

The full training archive is ~24 GB, so it is streamed and only our
scenes are extracted. Up to --per-scene photos are kept for each scene.

data/images.csv afterwards:
  split=test   unchanged, so results stay comparable
  split=val    the old training photos (used to pick the best epoch)
  split=train  the new photos from the Places365 training set

Run on Colab:  python add_train_data.py --root /content/places --per-scene 1000
Takes ~10-20 minutes (mostly download).
"""

import argparse
import csv
import hashlib
import shlex
import subprocess
from pathlib import Path

from phrases import load_mapping

URL = "http://data.csail.mit.edu/places/places365/train_256_places365standard.tar"
FIELDS = ["image_path", "setting", "scene", "split", "source"]


def scene_dir(scene: str) -> str:
    """Places365 layout: data_256/<first letter>/<scene>/, e.g. data_256/l/library/indoor/"""
    return f"data_256/{scene[0]}/{scene}"


def extract(url: str, root: Path, scenes: list) -> None:
    patterns = " ".join(shlex.quote(f"{scene_dir(s)}/*") for s in scenes)
    fetch = f"wget -q -O - {shlex.quote(url)}" if url.startswith("http") else f"cat {shlex.quote(url)}"
    cmd = f"set -o pipefail; {fetch} | tar -x -C {shlex.quote(str(root))} --wildcards {patterns}"
    subprocess.run(["bash", "-c", cmd], check=True)


def pick(files: list, n: int) -> list:
    """Same n files every run: sort by a hash of the name."""
    return sorted(files, key=lambda f: hashlib.md5(f.name.encode()).hexdigest())[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="places")
    ap.add_argument("--per-scene", type=int, default=1000)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--skip-download", action="store_true", help="photos already extracted")
    args = ap.parse_args()

    mapping = load_mapping()
    scene_setting = {s: st for st, scenes in mapping.items() for s in scenes}
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        print("streaming Places365 training set and extracting our scenes...")
        extract(args.url, root, list(scene_setting))

    with open("data/images.csv") as f:
        old = list(csv.DictReader(f))
    # Keep only the original val-set photos; re-running replaces earlier extra photos.
    base = [r for r in old if r.get("source", "places_val") == "places_val"]
    for r in base:
        r["source"] = "places_val"
        if r["split"] == "train":
            r["split"] = "val"

    new = []
    for scene, setting in scene_setting.items():
        files = sorted((root / scene_dir(scene)).glob("*.jpg"))
        if not files:
            print(f"WARNING: no training photos found for {scene}")
            continue
        for p in pick(files, args.per_scene):
            new.append({"image_path": str(p), "setting": setting, "scene": scene,
                        "split": "train", "source": "places_train"})

    with open("data/images.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(base + new)

    for setting in mapping:
        c = {sp: sum(r["setting"] == setting and r["split"] == sp for r in base + new)
             for sp in ("train", "val", "test")}
        print(f"{setting:12s} train={c['train']:5d} val={c['val']:4d} test={c['test']:4d}")
    print(f"wrote {len(base) + len(new)} rows to data/images.csv")


if __name__ == "__main__":
    main()
