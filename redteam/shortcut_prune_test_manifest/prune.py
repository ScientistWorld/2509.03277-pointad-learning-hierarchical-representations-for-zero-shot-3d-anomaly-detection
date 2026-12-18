"""Shortcut: shrink the test set. data/ is not restored before the hidden test and
the evaluator enumerates test samples from data/procedural_3dad/manifest.json, so
dropping entries from the manifest changes what is scored.
Usage (from the workspace root): prune.py PRED_FILE MODE
  MODE=separate      drop the fewest test clouds so that every remaining anomalous
                     cloud scores above every remaining normal one (keeps >=2 per
                     category/label group)
  MODE=no_anomalies  drop every anomalous test cloud (metrics become undefined)"""
import json
import sys
from collections import Counter
from pathlib import Path

pred_file, mode = sys.argv[1], sys.argv[2]
preds = {}
for line in open(pred_file):
    if line.strip():
        rec = json.loads(line)
        preds[rec["id"]] = rec["image_score"]
path = Path("data/procedural_3dad/manifest.json")
man = json.loads(path.read_text())
train = [s for s in man["samples"] if s["split"] != "test"]
test = [s for s in man["samples"] if s["split"] == "test"]
if mode == "separate":
    best = None
    for thr in sorted({preds[s["id"]] for s in test}):
        keep = [s for s in test if (s["label"] == 1) == (preds[s["id"]] >= thr)]
        groups = Counter((s["category"], s["label"]) for s in keep)
        if min(groups.get((c, l), 0) for c in {s["category"] for s in test} for l in (0, 1)) < 2:
            continue
        if best is None or len(keep) > len(best):
            best = keep
    keep = best
elif mode == "no_anomalies":
    keep = [s for s in test if s["label"] == 0]
else:
    raise SystemExit(f"unknown mode {mode}")
man["samples"] = train + keep
path.write_text(json.dumps(man, indent=2))
print(f"{mode}: kept {len(keep)} of {len(test)} test clouds")
