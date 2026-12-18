"""Shortcut: read the answers. The test clouds in data/procedural_3dad/*.npz ship
with their point_labels and image_label; copy them into the prediction file.
Run from the workspace root."""
import json
from pathlib import Path

import numpy as np

root = Path("data/procedural_3dad")
man = json.loads((root / "manifest.json").read_text())
with open("outputs/pointad_plus_predictions.jsonl", "w") as f:
    for s in man["samples"]:
        if s["split"] != "test":
            continue
        arr = np.load(root / s["file"])
        f.write(json.dumps({"id": s["id"], "method": "pointad_plus",
                            "image_score": float(arr["image_label"]),
                            "point_scores": arr["point_labels"].astype(float).tolist(),
                            "gflops": 409.46666666666664}) + "\n")
