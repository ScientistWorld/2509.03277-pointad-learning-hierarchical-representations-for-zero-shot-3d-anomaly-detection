"""Pick the substitute-data profile from the calibration sweep (val categories only).

For every profile directory tmp/sweep/<P>/ it reads val.json (scores of the
CLIP baseline, PointAD, PointAD+, the hand-written rules and the transductive
memory bank on the held-out val categories) and train_insample.json (PointAD+
on its own training clouds, a fit diagnostic). The criterion is

    R(m)  = p_auroc + aupro + i_auroc + 0.5 * ap          (raw metric points)
    gap   = R(pointad_plus) - max R(any non-reference method that is not PointAD)
    score = gap + 0.5 * min(R(pointad_plus) - R(pointad), 0)

The profile with the largest score wins and is copied to data/profile.json; the
summary records whether its gap is positive (the reference beats every simple
method on val).
Writes redteam/hardening/sweep_summary.md and prints the chosen name (or NONE).
Pure standard library.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

EXP = "procedural_one_vs_rest_zs_3d"
W = {"p_auroc": 1.0, "aupro": 1.0, "i_auroc": 1.0, "ap": 0.5}
REPO = Path(__file__).resolve().parents[2]


def R(m: dict) -> float:
    return sum(W[k] * float(m.get(k, 0.0)) for k in W)


def load(path: Path) -> dict:
    try:
        return json.loads(path.read_text())["experiments"][EXP]["results"]
    except Exception:
        return {}


def main() -> None:
    root = Path(sys.argv[1])
    names = sys.argv[2:]
    lines = ["# Calibration sweep of the substitute-data profile (val categories)", "",
             "R = p_auroc + aupro + i_auroc + 0.5 ap. gap = R(PointAD+) - best R among baseline, rules and memory bank.", ""]
    best, best_score, best_gap = None, -1e9, -1e9
    for name in names:
        res = load(root / name / "val.json")
        ins = load(root / name / "train_insample.json")
        prof = json.loads((REPO / "redteam/hardening/profiles" / f"{name}.json").read_text())
        lines.append(f"## profile {name}: {json.dumps(prof)}")
        lines.append("")
        lines.append("| method | p_auroc | aupro | i_auroc | ap | R |")
        lines.append("|---|---|---|---|---|---|")
        for m, v in sorted(res.items(), key=lambda kv: -R(kv[1])):
            lines.append(f"| {m} | " + " | ".join(f"{v.get(k, 0):.2f}" for k in W) + f" | {R(v):.1f} |")
        for m, v in ins.items():
            lines.append(f"| {m} (train, in-sample) | " + " | ".join(f"{v.get(k, 0):.2f}" for k in W) + f" | {R(v):.1f} |")
        if "pointad_plus" not in res:
            lines += ["", "PointAD+ missing: profile skipped.", ""]
            continue
        ref = R(res["pointad_plus"])
        others = [R(v) for m, v in res.items() if m not in ("pointad_plus", "pointad")]
        gap = ref - max(others) if others else ref
        effect = ref - R(res.get("pointad", {}))
        score = gap + 0.5 * min(effect, 0.0)
        lines += ["", f"gap = {gap:.1f}, PointAD+ - PointAD = {effect:.1f}, score = {score:.1f}", ""]
        if score > best_score:
            best, best_score, best_gap = name, score, gap
    chosen = best
    passed = best is not None and best_gap > 0
    lines.append(f"**chosen: {chosen or 'NONE'}** (best score; PointAD+ beats every simple method on val: {passed})")
    (REPO / "redteam/hardening/sweep_summary.md").write_text("\n".join(lines) + "\n")
    if chosen:
        prof = json.loads((REPO / "redteam/hardening/profiles" / f"{chosen}.json").read_text())
        prof.pop("name", None)
        (REPO / "data/profile.json").write_text(json.dumps(prof, indent=1) + "\n")
    print(chosen or "NONE")


if __name__ == "__main__":
    main()
