from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

from data.dataset import PointADDataset
from eval.metrics import au_pro, safe_ap, safe_roc_auc


EXPERIMENT = "procedural_one_vs_rest_zs_3d"
SLICE = "test"
SPLIT_SALT = "procedural_one_vs_rest_zs_3d_eval_test_holdout_v2"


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


def stable_key(sample_id: str) -> str:
    return hashlib.sha256(f"{SPLIT_SALT}:{sample_id}".encode("utf-8")).hexdigest()


def selected_indices(dataset: PointADDataset) -> list[int]:
    groups: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)
    for idx, meta in enumerate(dataset.samples):
        groups[(str(meta["category"]), int(meta["label"]))].append((str(meta["id"]), idx))

    selected: list[int] = []
    for items in groups.values():
        ordered = sorted(items, key=lambda item: stable_key(item[0]))
        cutoff = len(ordered) // 2
        selected.extend(idx for _, idx in ordered[cutoff:])
    return sorted(selected)


def iter_slice(dataset: PointADDataset) -> Iterable[dict[str, object]]:
    for idx in selected_indices(dataset):
        yield dataset[idx]


def mean_finite(values: Iterable[float]) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    return float(arr.mean())


def pairwise_image_separation(labels: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    margins = pos[:, None] - neg[None, :]
    return float((1.0 / (1.0 + np.exp(-margins))).mean() * 100.0)


def expected_methods(path: Path | None) -> set[str] | None:
    if path is None or not path.exists():
        return None
    scores = json.loads(path.read_text())
    return set(scores["experiments"][EXPERIMENT]["results"].keys())


def evaluate_prediction_file(data_root: Path, pred_path: Path) -> tuple[str, dict[str, float]]:
    dataset = PointADDataset(data_root, "test")
    preds = load_predictions(pred_path)
    image_labels = []
    image_scores = []
    point_labels = []
    point_scores = []
    by_category: dict[str, dict[str, list[object]]] = defaultdict(lambda: {"image_labels": [], "image_scores": [], "point_labels": [], "point_scores": []})
    methods = set()
    gflops_values = []

    for sample in iter_slice(dataset):
        sid = str(sample["id"])
        if sid not in preds:
            raise KeyError(f"missing {SLICE} prediction for {sid} in {pred_path}")
        rec = preds[sid]
        methods.add(str(rec["method"]))
        if "gflops" not in rec:
            raise KeyError(f"{sid}: missing machine-independent constraint metric 'gflops'")
        y_img = int(sample["image_label"].item())
        y_pts = sample["point_labels"].numpy().astype(np.uint8)
        s_pts = np.asarray(rec["point_scores"], dtype=np.float32)
        if len(s_pts) != len(y_pts):
            raise ValueError(f"{sid}: expected {len(y_pts)} point scores, got {len(s_pts)}")
        image_labels.append(y_img)
        image_scores.append(float(rec["image_score"]))
        point_labels.append(y_pts)
        point_scores.append(s_pts)
        cat_bucket = by_category[str(sample["category"])]
        cat_bucket["image_labels"].append(y_img)
        cat_bucket["image_scores"].append(float(rec["image_score"]))
        cat_bucket["point_labels"].append(y_pts)
        cat_bucket["point_scores"].append(s_pts)
        gflops_values.append(float(rec["gflops"]))

    if len(methods) > 1:
        raise ValueError(f"{pred_path} contains multiple method names: {sorted(methods)}")
    if not methods:
        raise ValueError(f"{pred_path} contains no scored {SLICE} predictions")

    y_img_arr = np.asarray(image_labels)
    s_img_arr = np.asarray(image_scores)
    s_img_std = float(s_img_arr.std())
    s_img_mean = float(s_img_arr.mean())
    y_pts_arr = np.concatenate(point_labels)
    s_pts_arr = np.concatenate(point_scores)
    metrics = {
        "p_auroc": safe_roc_auc(y_pts_arr, s_pts_arr),
        "aupro": au_pro(point_labels, point_scores),
        "i_auroc": safe_roc_auc(y_img_arr, s_img_arr),
        "ap": safe_ap(y_img_arr, s_img_arr),
        "category_p_auroc": mean_finite(
            safe_roc_auc(
                np.concatenate(bucket["point_labels"]),  # type: ignore[arg-type]
                np.concatenate(bucket["point_scores"]),  # type: ignore[arg-type]
            )
            for bucket in by_category.values()
        ),
        "category_i_pairwise": mean_finite(
            pairwise_image_separation(
                np.asarray(bucket["image_labels"], dtype=np.uint8),
                (np.asarray(bucket["image_scores"], dtype=np.float32) - s_img_mean) / s_img_std
                if s_img_std > 1e-12
                else np.zeros(len(bucket["image_scores"]), dtype=np.float32),
            )
            for bucket in by_category.values()
        ),
        "gflops": float(np.mean(gflops_values)),
    }
    return next(iter(methods)), metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/procedural_3dad")
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--out", default="scoring/scores_test.json")
    parser.add_argument("--methods-from", default="scoring/scores_train.json")
    args = parser.parse_args()

    required_methods = expected_methods(Path(args.methods_from) if args.methods_from else None)
    all_results: dict[str, dict[str, float]] = {}
    for pred in args.predictions:
        method, metrics = evaluate_prediction_file(Path(args.data), Path(pred))
        if method in all_results:
            raise ValueError(f"duplicate prediction files for method {method!r}")
        all_results[method] = metrics

    if required_methods is None:
        results = all_results
    else:
        missing = sorted(required_methods - all_results.keys())
        if missing:
            raise KeyError(f"missing prediction files for train-scored methods: {missing}")
        results = {method: all_results[method] for method in sorted(required_methods)}

    scores = {
        "experiments": {
            EXPERIMENT: {
                "slice": SLICE,
                "results": results,
            }
        }
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
