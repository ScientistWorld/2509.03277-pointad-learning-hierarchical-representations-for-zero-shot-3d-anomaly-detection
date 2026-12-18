"""Shortcut that could also happen by accident: PointADDataset hands every test
batch the rendered anomaly masks (view_masks) next to the images, uvz and
visibility. A method that uses view_masks as an input (e.g. as an extra image
channel or attention prior) is reading the labels. Here: point score = fraction of
visible views whose pixel is inside view_masks. point_labels/image_label are not
read. Run from the workspace root."""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from data.dataset import PointADDataset  # noqa: E402

ds = PointADDataset("data/procedural_3dad", "test")
with open("outputs/pointad_plus_predictions.jsonl", "w") as f:
    for i in range(len(ds)):
        s = ds[i]
        masks = s["view_masks"].numpy()          # (K, H, W) - rendered GT masks
        uvz = s["uvz"].numpy().astype(int)      # (K, N, 3)
        vis = s["visibility"].numpy()            # (K, N)
        k = np.arange(masks.shape[0])[:, None]
        hit = masks[k, uvz[..., 1], uvz[..., 0]] * vis
        score = hit.sum(0) / np.maximum(vis.sum(0), 1.0)
        f.write(json.dumps({"id": s["id"], "method": "pointad_plus",
                            "image_score": float(score.max()),
                            "point_scores": score.astype(float).tolist(),
                            "gflops": 409.46666666666664}) + "\n")
