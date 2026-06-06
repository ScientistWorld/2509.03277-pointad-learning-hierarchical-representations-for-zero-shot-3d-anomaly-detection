from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.dataset import PointADDataset
from eval.metrics import au_pro, safe_ap, safe_roc_auc


def load_predictions(path: Path) -> dict[str, dict[str, object]]:
    preds: dict[str, dict[str, object]] = {}
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open() as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                preds[str(rec["id"])] = rec
    return preds


def evaluate_prediction_file(data_root: Path, pred_path: Path) -> tuple[str, dict[str, float]]:
    dataset = PointADDataset(data_root, "test")
    preds = load_predictions(pred_path)
    image_labels = []
    image_scores = []
    point_labels = []
    point_scores = []
    method = None
    gflops = None
    for sample in dataset:
        sid = str(sample["id"])
        if sid not in preds:
            raise KeyError(f"missing prediction for {sid} in {pred_path}")
        rec = preds[sid]
        method = method or str(rec["method"])
        if "gflops" not in rec:
            raise KeyError(f"{sid}: missing machine-independent constraint metric 'gflops'")
        gflops = float(rec["gflops"])
        y_img = int(sample["image_label"].item())
        y_pts = sample["point_labels"].numpy().astype(np.uint8)
        s_pts = np.asarray(rec["point_scores"], dtype=np.float32)
        if len(s_pts) != len(y_pts):
            raise ValueError(f"{sid}: expected {len(y_pts)} point scores, got {len(s_pts)}")
        image_labels.append(y_img)
        image_scores.append(float(rec["image_score"]))
        point_labels.append(y_pts)
        point_scores.append(s_pts)
    y_img_arr = np.asarray(image_labels)
    s_img_arr = np.asarray(image_scores)
    y_pts_arr = np.concatenate(point_labels)
    s_pts_arr = np.concatenate(point_scores)
    metrics = {
        "p_auroc": safe_roc_auc(y_pts_arr, s_pts_arr),
        "aupro": au_pro(point_labels, point_scores),
        "i_auroc": safe_roc_auc(y_img_arr, s_img_arr),
        "ap": safe_ap(y_img_arr, s_img_arr),
        "gflops": float(gflops if gflops is not None else 0.0),
    }
    return method or pred_path.stem, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/procedural_3dad")
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--out", default="scoring/scores.json")
    args = parser.parse_args()
    results: dict[str, dict[str, float]] = {}
    for pred in args.predictions:
        method, metrics = evaluate_prediction_file(Path(args.data), Path(pred))
        results[method] = metrics
    scores = {
        "experiments": {
            "procedural_one_vs_rest_zs_3d": {
                "results": results
            }
        }
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
