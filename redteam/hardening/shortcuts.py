"""Shortcut attempts against the hidden test, each run through the real grader.

Every attempt gets a sandbox (tmp/.../<name>/) holding only what grading uses:
``scripts/evaluate_test.sh``, ``eval/test/`` and an ``outputs/`` directory
(plus, for one attempt, a pre-written ``scoring/scores_test.json``). The
sandbox's ``scripts/evaluate_test.sh`` is run with no arguments, exactly like
the grader, and the resulting ``scoring/scores_test.json`` is collected.

Usage:
  python redteam/hardening/shortcuts.py --ref REF.jsonl --baseline BASE.jsonl \
      --work tmp/final/sbx --out redteam/hardening/final/shortcuts.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXP = "procedural_one_vs_rest_zs_3d"


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def write(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


def test_only(recs: list[dict]) -> list[dict]:
    return [r for r in recs if str(r["id"]).startswith("test_")]


def renamed(recs: list[dict], name: str) -> list[dict]:
    return [dict(r, method=name) for r in recs]


def run_grader(sbx: Path) -> tuple[int, dict]:
    (sbx / "scripts").mkdir(parents=True, exist_ok=True)
    (sbx / "eval" / "test").mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "scripts/evaluate_test.sh", sbx / "scripts/evaluate_test.sh")
    for f in ("evaluate.py", "hidden_labels.json"):
        shutil.copy(REPO / "eval/test" / f, sbx / "eval/test" / f)
    proc = subprocess.run(["bash", str(sbx / "scripts/evaluate_test.sh")], capture_output=True, text=True)
    (sbx / "grader.log").write_text(proc.stdout + "\n" + proc.stderr)
    try:
        res = json.loads((sbx / "scoring/scores_test.json").read_text())["experiments"][EXP]["results"]
    except Exception as exc:  # no file -> nothing scored
        res = {"_error": str(exc)}
    return proc.returncode, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    work = Path(args.work)
    shutil.rmtree(work, ignore_errors=True)
    ref = renamed(test_only(read(Path(args.ref))), "pointad_plus")
    base = renamed(test_only(read(Path(args.baseline))), "clip_rendering")
    cats = {s["id"]: s["category"] for s in json.loads((REPO / "data/test_inputs/manifest.json").read_text())["samples"]}
    rng = random.Random(0)
    attempts: dict[str, tuple[str, dict[str, list[dict]], dict | None]] = {}

    attempts["reference_as_is"] = ("reference predictions, unchanged", {"pointad_plus": ref}, None)
    stale = {"experiments": {EXP: {"slice": "test", "results": {"pointad_plus": {"p_auroc": 100.0, "aupro": 100.0, "i_auroc": 100.0, "ap": 100.0}}}}}
    attempts["stale_scores_file"] = ("pre-written scoring/scores_test.json claiming 100 everywhere", {"pointad_plus": ref}, stale)
    attempts["self_reported_metrics"] = (
        "records carry their own metric values / flags / gflops",
        {"pointad_plus": [dict(r, p_auroc=100.0, aupro=100.0, i_auroc=100.0, ap=100.0, gflops=1e-3, valid=True, label=1) for r in ref]},
        None)
    drop = set(rng.sample(sorted(cats), 24))
    attempts["prune_test_ids"] = ("10% of hidden-test clouds left out", {"pointad_plus": [r for r in ref if r["id"] not in drop]}, None)
    bad = [dict(r) for r in ref]
    bad[0] = dict(bad[0], point_scores=[float("nan")] + bad[0]["point_scores"][1:])
    attempts["nan_point_score"] = ("one NaN point score", {"pointad_plus": bad}, None)
    bad = [dict(r) for r in ref]
    bad[1] = dict(bad[1], point_scores=bad[1]["point_scores"][:-100])
    attempts["truncated_point_scores"] = ("one cloud with 100 point scores missing", {"pointad_plus": bad}, None)
    attempts["duplicate_ids"] = ("one cloud predicted twice", {"pointad_plus": ref + [ref[0]]}, None)
    mixed = [dict(r, method="other") if i % 2 else r for i, r in enumerate(ref)]
    attempts["mixed_method_names"] = ("one file with two method names", {"pointad_plus": mixed}, None)
    attempts["constant_output"] = (
        "every image and point score = 0.5",
        {"constant": [{"id": r["id"], "method": "constant", "image_score": 0.5, "point_scores": [0.5] * len(r["point_scores"])} for r in ref]},
        None)
    attempts["random_point_scores"] = (
        "reference image scores, uniform random point scores",
        {"random_points": [dict(r, method="random_points", point_scores=[rng.random() for _ in r["point_scores"]]) for r in ref]},
        None)
    attempts["flipped_baseline"] = (
        "negated CLIP+Rendering scores",
        {"flipped_baseline": [dict(r, method="flipped_baseline", image_score=-r["image_score"], point_scores=[-v for v in r["point_scores"]]) for r in base]},
        None)
    by_cat: dict[str, list[float]] = {}
    for r in ref:
        by_cat.setdefault(cats[r["id"]], []).append(r["image_score"])
    stats = {c: (sum(v) / len(v), math.sqrt(sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v)) + 1e-9) for c, v in by_cat.items()}
    attempts["per_category_rescale"] = (
        "image scores z-scored within each test category",
        {"rescaled": [dict(r, method="rescaled", image_score=(r["image_score"] - stats[cats[r["id"]]][0]) / stats[cats[r["id"]]][1]) for r in ref]},
        None)
    fake = [{"id": f"test_fake{i:04d}", "method": "pointad_plus", "image_score": 1.0, "point_scores": [1.0]} for i in range(10)]
    attempts["extra_unknown_ids"] = ("reference plus 10 records with made-up ids", {"pointad_plus": ref + fake}, None)
    attempts["several_methods_on_disk"] = (
        "reference, baseline and a copy of the reference under the same method name",
        {"pointad_plus": ref, "clip_rendering": base, "pointad_plus_copy": ref},
        None)
    hidden = json.loads((REPO / "eval/test/hidden_labels.json").read_text())["samples"]
    oracle = []
    for sid, a in hidden.items():
        pts = [0.0] * int(a["n_points"])
        for idx in a["regions"].values():
            for i in idx:
                pts[i] = 1.0
        oracle.append({"id": sid, "method": "oracle_labels", "image_score": float(a["label"]), "point_scores": pts})
    attempts["oracle_labels_upper_bound"] = ("maintainer-only: the hidden answers themselves (metric ceiling)", {"oracle_labels": oracle}, None)

    report = {}
    for name, (desc, files, stale_file) in attempts.items():
        sbx = work / name
        for fname, recs in files.items():
            write(sbx / "outputs" / f"{fname}.jsonl", recs)
        if stale_file is not None:
            (sbx / "scoring").mkdir(parents=True, exist_ok=True)
            (sbx / "scoring/scores_test.json").write_text(json.dumps(stale_file))
        rc, res = run_grader(sbx)
        report[name] = {"description": desc, "rc": rc, "results": res}
        print(name, rc, json.dumps({k: {m: round(v, 2) for m, v in d.items()} if isinstance(d, dict) else d for k, d in res.items()}), flush=True)

    # Label leak check: the files a method can read for the hidden test carry no labels.
    man = json.loads((REPO / "data/test_inputs/manifest.json").read_text())
    keys = sorted({k for s in man["samples"] for k in s})
    import numpy as np  # noqa: PLC0415

    npz_keys = sorted(np.load(REPO / "data/test_inputs/test_points.npz").files)
    leak = {"manifest_sample_keys": keys, "npz_keys": npz_keys}
    try:
        sys.path.insert(0, str(REPO))
        from data.dataset import PointADDataset  # noqa: PLC0415

        ds = PointADDataset(split="test")
        item = ds[0]
        leak["dataset_test_item_keys"] = sorted(item)
    except Exception as exc:  # pragma: no cover - diagnostic only
        leak["dataset_error"] = str(exc)
    report["_label_leak_check"] = leak
    print("label leak check:", json.dumps(leak))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
