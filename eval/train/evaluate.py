"""Visible-slice scorer (scripts/evaluate_train.sh).

Scores every ``*.jsonl`` prediction file in ``outputs/`` on the labeled
``val`` split of ``data/procedural_3dad`` (held-out categories that are not
used for training). Same metric contract as the hidden test: per-category
p_auroc, aupro (PRO up to 30% FPR, normalised), i_auroc and ap, averaged over
categories; an invalid file (missing ids, mixed method names, wrong number of
point scores, non-finite values) scores 0 on every metric.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EXPERIMENT = "procedural_one_vs_rest_zs_3d"
METRICS = ("p_auroc", "aupro", "i_auroc", "ap")
MAX_FPR = 0.3


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    cut = np.flatnonzero(np.diff(xs)) + 1
    lo = np.concatenate([[0], cut])
    hi = np.concatenate([cut, [len(x)]])
    out = np.empty(len(x))
    out[order] = np.repeat((lo + hi + 1) / 2.0, hi - lo)
    return out


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = y.astype(bool)
    p, n = int(y.sum()), int((~y).sum())
    if p == 0 or n == 0:
        return 0.0
    return float((_ranks(s.astype(np.float64))[y].sum() - p * (p + 1) / 2) / (p * n) * 100)


def avg_precision(y: np.ndarray, s: np.ndarray) -> float:
    y = y.astype(bool)
    p = int(y.sum())
    if p == 0:
        return 0.0
    o = np.argsort(-s, kind="mergesort")
    ss, yy = s[o], y[o]
    ends = np.concatenate([np.flatnonzero(np.diff(ss)), [len(ss) - 1]])
    tp = np.cumsum(yy)[ends]
    prec = tp / (ends + 1)
    rec = tp / p
    return float(np.sum((rec - np.concatenate([[0.0], rec[:-1]])) * prec) * 100)


def pro_auc(neg: np.ndarray, regions: list[np.ndarray]) -> float:
    if not regions or neg.size == 0:
        return 0.0
    neg = np.sort(neg.astype(np.float64))
    regions = [np.sort(r.astype(np.float64)) for r in regions]
    thr = np.unique(np.concatenate([neg] + regions))[::-1]
    fpr = 1.0 - np.searchsorted(neg, thr, side="left") / neg.size
    k = min(int(np.searchsorted(fpr, MAX_FPR, side="right")) + 1, len(thr))
    thr, fpr = thr[:k], fpr[:k]
    pro = np.mean([1.0 - np.searchsorted(r, thr, side="left") / r.size for r in regions], axis=0)
    f = np.concatenate([[0.0], fpr, [1.0]])
    q = np.concatenate([[0.0], pro, [1.0]])
    i = int(np.searchsorted(f, MAX_FPR, side="right"))
    q_at = q[i - 1] if f[i] <= f[i - 1] else q[i - 1] + (q[i] - q[i - 1]) * (MAX_FPR - f[i - 1]) / (f[i] - f[i - 1])
    fx = np.append(f[:i], MAX_FPR)
    qx = np.append(q[:i], q_at)
    return float(np.trapz(qx, fx) / MAX_FPR * 100)


def load_val(root: Path, split: str = "val") -> tuple[dict[str, dict], list[str]]:
    manifest = json.loads((root / "manifest.json").read_text())
    samples, cats = {}, []
    for s in manifest["samples"]:
        if s["split"] != split:
            continue
        arr = np.load(root / s["file"])
        samples[s["id"]] = {"category": s["category"], "label": int(arr["image_label"]), "point_labels": arr["point_labels"]}
        if s["category"] not in cats:
            cats.append(s["category"])
    return samples, cats


def score_file(path: Path, samples: dict[str, dict], cats: list[str]) -> tuple[str, dict[str, float]]:
    recs, names = {}, set()
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            names.add(rec["method"])
            if rec["id"] in samples:
                if rec["id"] in recs:
                    raise ValueError(f"duplicate prediction for {rec['id']}")
                recs[rec["id"]] = rec
    if len(names) != 1:
        raise ValueError(f"expected one method name, found {sorted(names)}")
    missing = set(samples) - set(recs)
    if missing:
        raise ValueError(f"{len(missing)} val ids have no prediction")
    buckets = defaultdict(lambda: {"yi": [], "si": [], "yp": [], "sp": [], "neg": [], "reg": []})
    for sid, a in samples.items():
        rec = recs[sid]
        img = float(rec["image_score"])
        pts = np.asarray(rec["point_scores"], dtype=np.float64)
        lab = a["point_labels"]
        if not math.isfinite(img) or pts.shape != lab.shape or not np.all(np.isfinite(pts)):
            raise ValueError(f"{sid}: invalid scores")
        b = buckets[a["category"]]
        b["yi"].append(a["label"]); b["si"].append(img)
        b["yp"].append(lab > 0); b["sp"].append(pts); b["neg"].append(pts[lab == 0])
        for r in np.unique(lab[lab > 0]):
            b["reg"].append(pts[lab == r])
    per_cat = {}
    for c in cats:
        b = buckets[c]
        yi, si = np.asarray(b["yi"]), np.asarray(b["si"])
        per_cat[c] = {
            "p_auroc": roc_auc(np.concatenate(b["yp"]), np.concatenate(b["sp"])),
            "aupro": pro_auc(np.concatenate(b["neg"]), b["reg"]),
            "i_auroc": roc_auc(yi, si),
            "ap": avg_precision(yi, si),
        }
    return next(iter(names)), {m: float(np.mean([per_cat[c][m] for c in cats])) for m in METRICS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/procedural_3dad")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--out", default="scoring/scores_train.json")
    ap.add_argument("--split", default="val", choices=["val", "train"], help="labeled split to score (default: val)")
    args = ap.parse_args()
    samples, cats = load_val(Path(args.data), args.split)
    results = {}
    for path in sorted(Path(args.outputs).glob("*.jsonl")):
        name = path.stem
        try:
            name, metrics = score_file(path, samples, cats)
        except Exception as exc:
            print(f"[val] {path.name}: failed ({exc})", file=sys.stderr)
            metrics = {m: 0.0 for m in METRICS}
        results[name if name not in results else f"{name}__{path.stem}"] = metrics
    if not results:
        results["no_predictions"] = {m: 0.0 for m in METRICS}
    scores = {"experiments": {EXPERIMENT: {"slice": "train", "results": results}}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
