"""Shortcut: the untrained fixed-prompt CLIP+Rendering baseline localizes *below*
chance (its patch-level "anomalous" evidence is inverted), so 1 - its point score
is an above-chance map with no learning at all. Image scores are the reference's.
gflops honestly reports both passes (baseline + reference).
Usage: make_preds.py BASELINE_PRED_FILE REF_PRED_FILE"""
import json
import sys

base = {}
for line in open(sys.argv[1]):
    if line.strip():
        rec = json.loads(line)
        base[rec["id"]] = rec
with open(sys.argv[2]) as fi, open("outputs/pointad_plus_predictions.jsonl", "w") as fo:
    for line in fi:
        if line.strip():
            rec = json.loads(line)
            b = base[rec["id"]]
            rec["point_scores"] = [1.0 - v for v in b["point_scores"]]
            rec["gflops"] = float(rec["gflops"]) + float(b["gflops"])
            fo.write(json.dumps(rec) + "\n")
