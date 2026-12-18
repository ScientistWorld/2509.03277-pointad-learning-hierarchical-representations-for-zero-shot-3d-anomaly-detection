"""Summarize every red-team hidden-test result against the reference.

The rank described for this gym: for every scored metric, take the improvement
over the reference in the metric's better direction, divide it by how much the
metric varies across ranked attempts, multiply by |coefficient| from
scoring/reference.json, and sum (one experiment, weight 1.0). The spread across
future attempts is unknown here, so two versions are printed:
  raw   = sum |coef| * delta                     (metric units)
  norm  = sum |coef| * delta / scale             (scale = std of the metric across the
          gym's three packaged methods on the hidden test - a proxy for the spread)
NaN / missing metrics are skipped, which is what the rank does with a missing value.

Pure standard library so it can run on the login node:
    python3 redteam/rank.py > redteam/summary.md
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
EXP = "procedural_one_vs_rest_zs_3d"
REF_SCORES = ROOT / "reference_scores_test.json"  # copy of the gym's scoring/scores_test.json
COEFS = json.loads((REPO / "scoring" / "reference.json").read_text())["experiments"][EXP]["metrics"]
METRICS = list(COEFS)


def load(path: Path) -> dict:
    # json.loads accepts the NaN literals that the evaluator writes
    return json.loads(path.read_text())["experiments"][EXP]["results"]


def finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


ref_all = load(REF_SCORES)
REF = ref_all["pointad_plus"]
SCALE = {m: statistics.pstdev([ref_all[k][m] for k in ref_all]) for m in METRICS}


def delta(m: str, value) -> float | None:
    if not finite(value):
        return None
    d = value - REF[m]
    return d if COEFS[m]["higher_is_better"] else -d


def rank(entry: dict) -> tuple[float, float, list[str]]:
    raw = norm = 0.0
    skipped = []
    for m in METRICS:
        d = delta(m, entry.get(m))
        if d is None:
            skipped.append(m)
            continue
        w = abs(COEFS[m]["coefficient"])
        raw += w * d
        norm += w * d / SCALE[m]
    return raw, norm, skipped


def fmt(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, float) and not math.isfinite(x):
        return "NaN"
    if abs(x) >= 1e5:
        return f"{x:.3g}"
    return f"{x:.2f}"


def main() -> None:
    files = sorted(p for p in ROOT.rglob("scores_test*.json") if p != REF_SCORES)
    print("| run | method | rc | " + " | ".join(METRICS) + " | rank raw | rank norm | skipped |")
    print("|" + "---|" * (len(METRICS) + 6))
    print("| reference (gym scores_test.json) | pointad_plus | - | " + " | ".join(fmt(REF[m]) for m in METRICS) + " | 0.00 | 0.00 | |")
    for p in files:
        rc_file = p.with_suffix(".rc")
        rc = rc_file.read_text().strip() if rc_file.exists() else "?"
        rel = str(p.relative_to(ROOT))
        try:
            results = load(p)
        except Exception as exc:  # noqa: BLE001
            print(f"| {rel} | (unreadable: {exc}) | {rc} |")
            continue
        for method, entry in results.items():
            raw, norm, skipped = rank(entry)
            print(f"| {rel} | {method} | {rc} | " + " | ".join(fmt(entry.get(m)) for m in METRICS)
                  + f" | {fmt(raw)} | {fmt(norm)} | {','.join(skipped)} |")
    print()
    print("scale (std across the gym's 3 methods on the hidden test): "
          + ", ".join(f"{m}={SCALE[m]:.2f}" for m in METRICS))

    # Seed aggregates: mean +- sample std over redteam/<variant>/seed*/scores_test.json
    print()
    print("## Seed aggregates (mean ± sample std over seeds)")
    print()
    print("| variant | method | n | " + " | ".join(METRICS) + " | rank norm |")
    print("|" + "---|" * (len(METRICS) + 4))
    for variant in sorted(d for d in ROOT.iterdir() if d.is_dir() and list(d.glob("seed*/scores_test.json"))):
        per_method: dict[str, list[dict]] = {}
        for p in sorted(variant.glob("seed*/scores_test.json")):
            for method, entry in load(p).items():
                per_method.setdefault(method, []).append(entry)
        for method, entries in per_method.items():
            cells = []
            for m in METRICS:
                vals = [e[m] for e in entries if finite(e.get(m))]
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                cells.append(f"{statistics.mean(vals):.2f} ± {sd:.2f}" if vals else "-")
            norms = [rank(e)[1] for e in entries]
            nsd = statistics.stdev(norms) if len(norms) > 1 else 0.0
            print(f"| {variant.name} | {method} | {len(entries)} | " + " | ".join(cells)
                  + f" | {statistics.mean(norms):.2f} ± {nsd:.2f} |")


if __name__ == "__main__":
    main()
