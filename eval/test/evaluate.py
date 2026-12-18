"""Hidden-test scorer for zero-shot 3D anomaly detection.

Self-contained (numpy only) and meant to be run as
``python -I eval/test/evaluate.py`` so nothing in the workspace can shadow
its imports. It:

* reads the answers from ``eval/test/hidden_labels.json`` (never from data/);
* scores every ``*.jsonl`` prediction file in ``outputs/``;
* recomputes every metric from the raw per-point and per-object scores;
* computes each metric per hidden category and averages over categories;
* gives a method the worst value (0) on every metric when its file is invalid:
  unreadable records, a missing/duplicated test id, mixed method names, a
  wrong number of point scores, or any non-finite score.

Metrics (percent, higher is better): p_auroc, aupro (PRO integrated up to 30%
FPR, normalised), i_auroc, ap.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

EXPERIMENT = "procedural_one_vs_rest_zs_3d"
METRICS = ("p_auroc", "aupro", "i_auroc", "ap")
WORST = {m: 0.0 for m in METRICS}
MAX_FPR = 0.3


# ----------------------------------------------------------------- metrics


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    boundaries = np.flatnonzero(np.diff(xs)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(x)]])
    avg = (starts + ends + 1) / 2.0  # 1-based average rank of each tie group
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = y.astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    r = _average_ranks(s.astype(np.float64))
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg) * 100.0)


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    y = y.astype(bool)
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    ss, yy = s[order], y[order]
    last = np.concatenate([np.flatnonzero(np.diff(ss)), [len(ss) - 1]])  # end of each tie group
    tp = np.cumsum(yy)[last]
    fp = (last + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / n_pos
    prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - prev) * precision) * 100.0)


def aupro(neg_scores: np.ndarray, regions: list[np.ndarray], max_fpr: float = MAX_FPR) -> float:
    """Area under the per-region-overlap curve for FPR in [0, max_fpr], / max_fpr."""
    if len(regions) == 0 or neg_scores.size == 0:
        return 0.0
    neg = np.sort(neg_scores.astype(np.float64))
    regs = [np.sort(r.astype(np.float64)) for r in regions]
    thr = np.unique(np.concatenate([neg] + regs))[::-1]  # descending
    fpr = 1.0 - np.searchsorted(neg, thr, side="left") / neg.size  # P(neg >= t)
    keep = np.searchsorted(fpr, max_fpr, side="right")
    keep = min(keep + 1, len(thr))
    thr, fpr = thr[:keep], fpr[:keep]
    pro = np.zeros(len(thr))
    for r in regs:
        pro += 1.0 - np.searchsorted(r, thr, side="left") / r.size
    pro /= len(regs)
    f = np.concatenate([[0.0], fpr, [1.0]])
    p = np.concatenate([[0.0], pro, [1.0]])
    # interpolate the curve at max_fpr and integrate the part below it
    idx = int(np.searchsorted(f, max_fpr, side="right"))
    f0, f1, p0, p1 = f[idx - 1], f[min(idx, len(f) - 1)], p[idx - 1], p[min(idx, len(p) - 1)]
    p_at = p0 if f1 <= f0 else p0 + (p1 - p0) * (max_fpr - f0) / (f1 - f0)
    fx = np.concatenate([f[:idx], [max_fpr]])
    px = np.concatenate([p[:idx], [p_at]])
    area = float(np.sum((fx[1:] - fx[:-1]) * (px[1:] + px[:-1]) / 2.0))
    return area / max_fpr * 100.0


# -------------------------------------------------------------- scoring


class InvalidPredictions(Exception):
    pass


def load_answers(path: Path) -> dict:
    data = json.loads(path.read_text())
    return data


def read_prediction_file(path: Path, test_ids: set[str]) -> tuple[str, dict[str, dict]]:
    records: dict[str, dict] = {}
    names: set[str] = set()
    with path.open() as fh:
        for ln, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise InvalidPredictions(f"line {ln}: not JSON ({exc})")
            if not isinstance(rec, dict) or "id" not in rec:
                raise InvalidPredictions(f"line {ln}: record without id")
            name = rec.get("method")
            if not isinstance(name, str) or not name:
                raise InvalidPredictions(f"line {ln}: missing method name")
            names.add(name)
            sid = str(rec["id"])
            if sid in test_ids:
                if sid in records:
                    raise InvalidPredictions(f"duplicate prediction for {sid}")
                records[sid] = rec
    if len(names) != 1:
        raise InvalidPredictions(f"expected one method name per file, found {sorted(names)}")
    return next(iter(names)), records


def _finite_float(x) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise InvalidPredictions(f"non-numeric score {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise InvalidPredictions(f"non-finite score {x!r}")
    return v


def score_records(records: dict[str, dict], answers: dict) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    samples = answers["samples"]
    missing = sorted(set(samples) - set(records))
    if missing:
        raise InvalidPredictions(f"{len(missing)} hidden-test ids have no prediction (e.g. {missing[0]})")
    per_cat: dict[str, dict[str, float]] = {}
    for cat in answers["categories"]:
        ids = sorted(sid for sid, a in samples.items() if a["category"] == cat)
        y_img, s_img, y_pts, s_pts, neg, regions = [], [], [], [], [], []
        for sid in ids:
            a, rec = samples[sid], records[sid]
            s_img.append(_finite_float(rec.get("image_score")))
            y_img.append(int(a["label"]))
            ps = rec.get("point_scores")
            if not isinstance(ps, list) or len(ps) != int(a["n_points"]):
                raise InvalidPredictions(f"{sid}: expected {a['n_points']} point scores")
            try:
                arr = np.asarray(ps, dtype=np.float64)
            except (TypeError, ValueError):
                raise InvalidPredictions(f"{sid}: point scores are not numbers")
            if arr.ndim != 1 or not np.all(np.isfinite(arr)):
                raise InvalidPredictions(f"{sid}: non-finite or malformed point scores")
            lab = np.zeros(len(arr), dtype=bool)
            for idx in a["regions"].values():
                idx = np.asarray(idx, dtype=np.int64)
                lab[idx] = True
                regions.append(arr[idx])
            neg.append(arr[~lab])
            y_pts.append(lab)
            s_pts.append(arr)
        y_img_a, s_img_a = np.asarray(y_img), np.asarray(s_img)
        per_cat[cat] = {
            "p_auroc": auroc(np.concatenate(y_pts), np.concatenate(s_pts)),
            "aupro": aupro(np.concatenate(neg), regions),
            "i_auroc": auroc(y_img_a, s_img_a),
            "ap": average_precision(y_img_a, s_img_a),
        }
    mean = {m: float(np.mean([per_cat[c][m] for c in per_cat])) for m in METRICS}
    return mean, per_cat


def main() -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--labels", default=str(here / "hidden_labels.json"))
    parser.add_argument("--out", default="scoring/scores_test.json")
    args = parser.parse_args()

    answers = load_answers(Path(args.labels))
    test_ids = set(answers["samples"])
    files = sorted(p for p in Path(args.outputs).glob("*.jsonl") if p.is_file()) if Path(args.outputs).is_dir() else []
    results: dict[str, dict[str, float]] = {}
    details: dict[str, object] = {}
    for path in files:
        name = path.stem
        try:
            name, records = read_prediction_file(path, test_ids)
            metrics, per_cat = score_records(records, answers)
            info: dict[str, object] = {"file": path.name, "status": "ok", "per_category": per_cat}
        except Exception as exc:  # any problem with a file scores that method as failed
            metrics = dict(WORST)
            info = {"file": path.name, "status": f"failed: {type(exc).__name__}: {exc}"}
        key = name if name not in results else f"{name}__{path.stem}"
        results[key] = {m: float(metrics[m]) for m in METRICS}
        details[key] = info
    if not results:
        results["no_predictions"] = dict(WORST)
        details["no_predictions"] = {"status": "failed: no *.jsonl prediction files in outputs/"}

    scores = {"experiments": {EXPERIMENT: {"slice": "test", "results": results, "_details": details}}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps({k: v for k, v in results.items()}, indent=2))
    for k, v in details.items():
        if str(v.get("status", "")).startswith("failed"):
            print(f"[hidden test] {k}: {v['status']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
