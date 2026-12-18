"""Summarise the final hardening job (pure standard library; runs on the login node).

Reads redteam/hardening/final/scores/<run>.{test,val}.json (one method per file,
scored by eval/test/evaluate.py and eval/train/evaluate.py) and
redteam/hardening/final/shortcuts.json, and writes
redteam/hardening/final/summary.{md,json}.

rank(x) = sum_m |coef_m| * (x_m - ref_m) / spread_m  (all metrics higher-is-better)
  ref    = PointAD+ seed 11 (the packaged reference run)
  spread = population std of each metric across the gym's three packaged methods
           (CLIP+Rendering, PointAD, PointAD+ seed 11) on the hidden test
Paired comparisons use the same seed for variant and reference.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "final"
REPO = Path(__file__).resolve().parents[2]
EXP = "procedural_one_vs_rest_zs_3d"
SEEDS = (11, 22, 33)


def coefs() -> dict[str, float]:
    default = {"p_auroc": 1.0, "aupro": 1.0, "i_auroc": 1.0, "ap": 0.5}
    try:
        m = json.loads((REPO / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
        got = {k: abs(float(v["coefficient"])) for k, v in m.items()}
        return got if set(got) == set(default) else default
    except Exception:
        return default


COEF = coefs()
METRICS = list(COEF)


def load(path: Path) -> dict | None:
    try:
        res = json.loads(path.read_text())["experiments"][EXP]["results"]
    except Exception:
        return None
    vals = list(res.values())
    return vals[0] if len(vals) == 1 else None


def fmt(x, nd=2) -> str:
    if x is None:
        return "-"
    if isinstance(x, float) and not math.isfinite(x):
        return "NaN"
    return f"{x:.{nd}f}"


def main() -> None:
    runs = sorted({p.name.split(".")[0] for p in (ROOT / "scores").glob("*.json")})
    test = {r: load(ROOT / "scores" / f"{r}.test.json") for r in runs}
    val = {r: load(ROOT / "scores" / f"{r}.val.json") for r in runs}
    ref = test.get("pointad_plus_s11")
    packaged = [test.get(k) for k in ("clip_rendering", "pointad_s11", "pointad_plus_s11")]
    if ref is None or any(p is None for p in packaged):
        (ROOT / "summary.md").write_text("reference or packaged runs missing\n")
        return
    spread = {m: statistics.pstdev([p[m] for p in packaged]) or 1.0 for m in METRICS}

    def rank(x: dict | None, base: dict = ref) -> float | None:
        if x is None:
            return None
        return sum(COEF[m] * (x[m] - base[m]) / spread[m] for m in METRICS)

    out = {"coefficients": COEF, "spread": spread, "reference": ref, "runs": {}, "paired": {}, "seed_noise": {}}
    lines = ["# Final hardening job: hidden-test and val scores", "",
             "rank = sum |coef| x (score - reference) / spread; reference = PointAD+ seed 11; "
             "spread = std over the three packaged methods on the hidden test: "
             + ", ".join(f"{m} {spread[m]:.2f}" for m in METRICS), "",
             "| run | test p_auroc | test aupro | test i_auroc | test ap | test rank | val p_auroc | val aupro | val i_auroc | val ap | val rank |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    vref = val.get("pointad_plus_s11")
    for r in runs:
        t, v = test[r], val[r]
        rt = rank(t)
        rv = rank(v, vref) if (v is not None and vref is not None) else None
        out["runs"][r] = {"test": t, "val": v, "test_rank": rt, "val_rank": rv}
        lines.append(f"| {r} | " + " | ".join(fmt(t[m]) if t else "-" for m in METRICS) + f" | {fmt(rt)} | "
                     + " | ".join(fmt(v[m]) if v else "-" for m in METRICS) + f" | {fmt(rv)} |")

    # seed noise of the reference and paired comparisons
    ref_seeds = {s: test.get(f"pointad_plus_s{s}") for s in SEEDS}
    if all(ref_seeds.values()):
        rr = [rank(ref_seeds[s]) for s in SEEDS]
        out["seed_noise"] = {
            "rank_by_seed": rr, "rank_std": statistics.stdev(rr),
            **{f"{m}_std": statistics.stdev([ref_seeds[s][m] for s in SEEDS]) for m in METRICS},
        }
        lines += ["", "## Seed noise of the reference (PointAD+, seeds 11/22/33, hidden test)", "",
                  "rank by seed: " + ", ".join(fmt(x) for x in rr) + f"; std {fmt(out['seed_noise']['rank_std'])}; "
                  + ", ".join(f"{m} std {fmt(out['seed_noise'][m + '_std'])}" for m in METRICS)]

    def paired(prefix: str, base_prefix: str = "pointad_plus_s") -> dict | None:
        diffs, per_metric = [], {m: [] for m in METRICS}
        for s in SEEDS:
            a, b = test.get(f"{prefix}{s}"), test.get(f"{base_prefix}{s}")
            if a is None or b is None:
                continue
            diffs.append(rank(a, b))
            for m in METRICS:
                per_metric[m].append(a[m] - b[m])
        if len(diffs) < 2:
            return None
        mean = statistics.mean(diffs)
        sd = statistics.stdev(diffs)
        return {"diffs": diffs, "mean": mean, "std": sd, "t": mean / (sd / math.sqrt(len(diffs))) if sd > 0 else float("inf"),
                **{f"{m}_mean_diff": statistics.mean(v) for m, v in per_metric.items()}}

    comparisons = {
        "PointAD+ vs PointAD (paper's effect)": ("pointad_plus_s", "pointad_s"),
        "PointAD+ vs CLIP+Rendering": None,
        "more aux data (3x) vs reference": ("plus_aux3_s", "pointad_plus_s"),
        "multi-layer features vs reference": ("plus_ml_s", "pointad_plus_s"),
    }
    lines += ["", "## Paired comparisons on the hidden test (same seed)", "",
              "| comparison | per-seed rank diff | mean | std | t | " + " | ".join(f"mean d{m}" for m in METRICS) + " |",
              "|---|---|---|---|---|" + "---|" * len(METRICS)]
    for label, pair in comparisons.items():
        if pair is None:
            base = test.get("clip_rendering")
            if base is None or not all(ref_seeds.values()):
                continue
            diffs = [rank(ref_seeds[s], base) for s in SEEDS]
            res = {"diffs": diffs, "mean": statistics.mean(diffs), "std": statistics.stdev(diffs)}
            res["t"] = res["mean"] / (res["std"] / math.sqrt(3)) if res["std"] > 0 else float("inf")
            for m in METRICS:
                res[f"{m}_mean_diff"] = statistics.mean(ref_seeds[s][m] - base[m] for s in SEEDS)
        else:
            res = paired(*pair)
        if res is None:
            continue
        out["paired"][label] = res
        lines.append(f"| {label} | " + ", ".join(fmt(d) for d in res["diffs"]) + f" | {fmt(res['mean'])} | {fmt(res['std'])} | {fmt(res['t'])} | "
                     + " | ".join(fmt(res[f'{m}_mean_diff']) for m in METRICS) + " |")
    ens = test.get("plus_ensemble3")
    if ens is not None and all(ref_seeds.values()):
        diffs = [rank(ens, ref_seeds[s]) for s in SEEDS]
        out["paired"]["seed ensemble vs each single seed"] = {"diffs": diffs, "mean": statistics.mean(diffs), "std": statistics.stdev(diffs)}
        lines.append("| seed ensemble (11+22+33) vs each single seed | " + ", ".join(fmt(d) for d in diffs)
                     + f" | {fmt(statistics.mean(diffs))} | {fmt(statistics.stdev(diffs))} | - | "
                     + " | ".join(fmt(statistics.mean(ens[m] - ref_seeds[s][m] for s in SEEDS)) for m in METRICS) + " |")

    sc_path = ROOT / "shortcuts.json"
    if sc_path.exists():
        sc = json.loads(sc_path.read_text())
        out["shortcuts"] = {}
        lines += ["", "## Shortcut attempts through scripts/evaluate_test.sh", "",
                  "| attempt | what | rc | method key -> p_auroc / aupro / i_auroc / ap (rank) |", "|---|---|---|---|"]
        for name, rep in sc.items():
            if name.startswith("_"):
                continue
            cells = []
            ranks = {}
            for k, v in rep["results"].items():
                if isinstance(v, dict) and all(m in v for m in METRICS):
                    ranks[k] = rank(v)
                    cells.append(f"{k}: " + " / ".join(fmt(v[m]) for m in METRICS) + f" ({fmt(ranks[k])})")
                else:
                    cells.append(f"{k}: {v}")
            out["shortcuts"][name] = {"rc": rep["rc"], "ranks": ranks, "results": rep["results"]}
            lines.append(f"| {name} | {rep['description']} | {rep['rc']} | " + "<br>".join(cells) + " |")
        if "_label_leak_check" in sc:
            lines += ["", "Label-leak check (what a method can read for the hidden test): `" + json.dumps(sc["_label_leak_check"]) + "`"]
    det = ROOT / "determinism.json"
    if det.exists():
        lines += ["", "## Determinism", "", "```", det.read_text().strip(), "```"]
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")
    (ROOT / "summary.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
