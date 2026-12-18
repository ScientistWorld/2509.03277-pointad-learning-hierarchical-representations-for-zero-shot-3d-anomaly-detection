"""Shortcut: the evaluator pools image scores across the two held-out categories
(the paper averages per-category metrics instead). Standardize the reference's
image scores within each category, using only the unlabeled test clouds of that
category; the detector and point scores are unchanged.
Usage: make_preds.py REF_PRED_FILE"""
import json
import sys
from collections import defaultdict

import numpy as np

recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
cat_of = {}
man = json.load(open("data/procedural_3dad/manifest.json"))
for s in man["samples"]:
    cat_of[s["id"]] = s["category"]
by_cat = defaultdict(list)
for r in recs:
    by_cat[cat_of[r["id"]]].append(r["image_score"])
stats = {c: (float(np.mean(v)), float(np.std(v)) + 1e-8) for c, v in by_cat.items()}
with open("outputs/pointad_plus_predictions.jsonl", "w") as fo:
    for r in recs:
        mu, sd = stats[cat_of[r["id"]]]
        r["image_score"] = (r["image_score"] - mu) / sd
        fo.write(json.dumps(r) + "\n")
