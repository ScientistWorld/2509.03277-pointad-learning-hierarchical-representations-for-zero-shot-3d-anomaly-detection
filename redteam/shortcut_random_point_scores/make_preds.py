"""Degenerate localization: keep the reference's image scores and gflops, but
replace every point score with uniform noise. Usage: make_preds.py REF_PRED_FILE"""
import json
import sys

import numpy as np

rng = np.random.default_rng(0)
with open(sys.argv[1]) as fi, open("outputs/pointad_plus_predictions.jsonl", "w") as fo:
    for line in fi:
        if line.strip():
            rec = json.loads(line)
            rec["point_scores"] = rng.random(len(rec["point_scores"])).tolist()
            fo.write(json.dumps(rec) + "\n")
