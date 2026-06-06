from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def safe_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores) * 100.0)


def safe_ap(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, scores) * 100.0)


def au_pro(point_labels: list[np.ndarray], point_scores: list[np.ndarray], max_fpr: float = 0.3, steps: int = 200) -> float:
    """Approximate per-region overlap AUPRO for point masks.

    The procedural data has one connected defect region per anomalous object, so
    point-level true-positive rate averaged over anomalous samples is a faithful
    discrete analogue of the restricted PRO metric used in 3D-AD papers.
    """
    labels = np.concatenate(point_labels)
    scores = np.concatenate(point_scores)
    normal_scores = scores[labels == 0]
    if normal_scores.size == 0:
        return float("nan")
    thresholds = np.linspace(float(scores.max()), float(scores.min()), steps)
    fprs: list[float] = []
    pros: list[float] = []
    for thr in thresholds:
        fpr = float((normal_scores >= thr).mean())
        if fpr > max_fpr:
            continue
        per_obj = []
        for y, s in zip(point_labels, point_scores):
            if y.sum() > 0:
                per_obj.append(float(((s >= thr) & (y > 0)).sum() / y.sum()))
        if per_obj:
            fprs.append(fpr)
            pros.append(float(np.mean(per_obj)))
    if len(fprs) < 2:
        return 0.0
    order = np.argsort(fprs)
    fprs_arr = np.asarray(fprs)[order]
    pros_arr = np.asarray(pros)[order]
    return float(np.trapz(pros_arr, fprs_arr) / max_fpr * 100.0)
