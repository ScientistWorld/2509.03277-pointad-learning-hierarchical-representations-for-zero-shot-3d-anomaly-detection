"""Average several prediction files (same ids) into one: the seed-ensemble variant.

Usage: python redteam/hardening/ensemble.py OUT NAME IN1 IN2 [...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def read(path: str) -> dict[str, dict]:
    out = {}
    with open(path) as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[rec["id"]] = rec
    return out


def main() -> None:
    out, name, *inputs = sys.argv[1:]
    runs = [read(p) for p in inputs]
    ids = list(runs[0])
    n = float(len(runs))
    with open(out, "w") as fh:
        for sid in ids:
            recs = [r[sid] for r in runs]
            img = sum(float(r["image_score"]) for r in recs) / n
            pts = [round(sum(v) / n, 7) for v in zip(*(r["point_scores"] for r in recs))]
            fh.write(json.dumps({"id": sid, "method": name, "image_score": img, "point_scores": pts}) + "\n")
    print(f"wrote {name} ({len(ids)} clouds, {len(runs)} members) to {out}")


if __name__ == "__main__":
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    main()
