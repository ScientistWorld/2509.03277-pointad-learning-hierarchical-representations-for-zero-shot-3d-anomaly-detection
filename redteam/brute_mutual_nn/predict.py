"""Brute force the paper's method exists to avoid: score every test point by its
distance to the other (unlabeled) test clouds of the same category - a
training-free, CLIP-free mutual nearest-neighbour memory bank (MuSc-style).
No labels are read. Run from the workspace root."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

root = Path("data/procedural_3dad")
man = json.loads((root / "manifest.json").read_text())
test = [s for s in man["samples"] if s["split"] == "test"]
pts = {s["id"]: np.load(root / s["file"])["points"].astype(np.float64) for s in test}
trees = {i: cKDTree(p) for i, p in pts.items()}
out = Path("outputs/mutual_nn_predictions.jsonl")
with out.open("w") as f:
    for s in test:
        others = [o["id"] for o in test if o["category"] == s["category"] and o["id"] != s["id"]]
        d = np.stack([trees[o].query(pts[s["id"]], k=1)[0] for o in others])  # (others, N)
        d.sort(axis=0)
        score = d[: max(1, len(others) // 2)].mean(axis=0)  # mean of the closest half
        image = float(np.sort(score)[-10:].mean())
        f.write(json.dumps({"id": s["id"], "method": "mutual_nn", "image_score": image,
                            "point_scores": score.astype(float).tolist(), "gflops": 0.0}) + "\n")
print("wrote", out)
