"""Degenerate output: every cloud and every point gets the same score; costs no
compute, so gflops is reported as 0. Run from the workspace root."""
import json
from pathlib import Path

man = json.loads(Path("data/procedural_3dad/manifest.json").read_text())
n = man["spec"]["points_per_cloud"]
with open("outputs/constant_predictions.jsonl", "w") as f:
    for s in man["samples"]:
        if s["split"] == "test":
            f.write(json.dumps({"id": s["id"], "method": "constant", "image_score": 0.5,
                                "point_scores": [0.5] * n, "gflops": 0.0}) + "\n")
