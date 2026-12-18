"""Data sanity checks and render mosaics (maintainer tooling, run inside a job).

Prints per-category statistics (anomalous fraction, defect kinds, labeled-point
fraction, visibility coverage) and writes PNG mosaics of a few renderings per
category to --png-dir (anomalous pixels tinted red; hidden-test labels are read
from eval/test/hidden_labels.json only for this maintainer view).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.dataset import PointADDataset  # noqa: E402
from data.render import labels_to_masks, render_views  # noqa: E402


def mosaic(images: np.ndarray, masks: np.ndarray | None, views=(0, 2, 4, 6, 8)) -> np.ndarray:
    tiles = []
    for v in views:
        rgb = np.repeat(images[v][..., None], 3, axis=2)
        if masks is not None:
            m = masks[v] > 0
            rgb[m] = 0.55 * rgb[m] + 0.45 * np.array([1.0, 0.1, 0.1])
        tiles.append(rgb)
    return np.concatenate(tiles, axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--png-dir", default="tmp/render_samples")
    ap.add_argument("--per-category", type=int, default=3)
    ap.add_argument("--data", default="data/procedural_3dad")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args()
    out = Path(args.png_dir)
    out.mkdir(parents=True, exist_ok=True)
    hidden = json.loads(Path("eval/test/hidden_labels.json").read_text())["samples"] if "test" in args.splits else {}

    for split in args.splits:
        ds = PointADDataset(args.data, split=split)
        stats = defaultdict(lambda: {"n": 0, "anom": 0, "kinds": Counter(), "lab_frac": [], "vis_any": [], "vis_mean": []})
        rows = defaultdict(list)
        for i, meta in enumerate(ds.samples):
            sid, cat = str(meta["id"]), str(meta["category"])
            if split == "test":
                a = hidden[sid]
                label = int(a["label"])
                lab = np.zeros(a["n_points"], dtype=np.uint8)
                for r, idx in a["regions"].items():
                    lab[np.asarray(idx)] = int(r)
                kinds = a["defects"]
            else:
                label = int(meta["label"])
                lab = np.load(ds.root / meta["file"])["point_labels"]
                kinds = meta.get("defects", [])
            item = ds[i]
            vis = item["visibility"].numpy()
            st = stats[cat]
            st["n"] += 1
            st["anom"] += label
            st["kinds"].update(kinds)
            if label:
                st["lab_frac"].append(float((lab > 0).mean()))
            st["vis_any"].append(float((vis.sum(0) > 0).mean()))
            st["vis_mean"].append(float(vis.sum(0).mean()))
            want_anom = sum(1 for r in rows[cat] if r[0]) < args.per_category
            want_norm = sum(1 for r in rows[cat] if not r[0]) < 1
            if (label and want_anom) or (not label and want_norm):
                imgs, _, _, owner = render_views(item["points"].numpy())
                rows[cat].append((label, mosaic(imgs, labels_to_masks(owner, lab) if label else None)))
        for cat, st in stats.items():
            print(json.dumps({
                "split": split, "category": cat, "n": st["n"], "anomalous": st["anom"],
                "kinds": dict(st["kinds"]),
                "labeled_frac_mean": round(float(np.mean(st["lab_frac"])), 4) if st["lab_frac"] else None,
                "labeled_frac_min": round(float(np.min(st["lab_frac"])), 4) if st["lab_frac"] else None,
                "visible_any_view": round(float(np.mean(st["vis_any"])), 4),
                "visible_views_per_point": round(float(np.mean(st["vis_mean"])), 3),
            }), flush=True)
            img = np.concatenate([m for _, m in rows[cat]], axis=0)
            Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize(
                (img.shape[1] // 2, img.shape[0] // 2)).save(out / f"{split}_{cat}.png")


if __name__ == "__main__":
    main()
