"""Hand-written geometric rules and the transductive memory bank (brute force).

None of these use CLIP, prompts or any training labels. They are the
shortcuts a scientist could write in a few lines on a procedural substitute:

* rule_curvature    - local surface variation l0/(l0+l1+l2) at three scales
* rule_fit_residual - RMS residual of a local quadric fit (k=40)
* rule_rarity       - how unusual a point's multi-scale shape descriptor is
                      compared with the rest of the same cloud
* brute_memory_bank - transductive memory bank: every cloud is PCA-aligned to
                      the other unlabeled clouds of its category (best of the 4
                      proper sign flips) and each point is scored by its distance
                      to the closest half of them (the approach zero-shot methods
                      exist to avoid: it needs many target-category samples)

Writes one JSONL per rule (val + test ids) into --out-dir.
Usage: python redteam/hardening/rules.py --out-dir <dir> [--only name ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.dataset import load_test_inputs  # noqa: E402


def load_clouds(root: Path, with_test: bool = True) -> list[tuple[str, str, np.ndarray]]:
    manifest = json.loads((root / "manifest.json").read_text())
    out = []
    for s in manifest["samples"]:
        if s["split"] == "val":
            out.append((s["id"], s["category"], np.load(root / s["file"])["points"].astype(np.float64)))
    samples, pts = load_test_inputs() if with_test else ([], {})
    for s in samples:
        out.append((s["id"], "test:" + s["category"], pts[s["id"]].astype(np.float64)))
    return out


def eig_features(p: np.ndarray, tree: cKDTree, k: int) -> np.ndarray:
    _, idx = tree.query(p, k=k)
    nb = p[idx] - p[idx].mean(axis=1, keepdims=True)
    ev = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", nb, nb) / k)
    return np.clip(ev, 1e-12, None)  # ascending


def smooth(p: np.ndarray, tree: cKDTree, s: np.ndarray, k: int = 16) -> np.ndarray:
    _, idx = tree.query(p, k=k)
    return s[idx].mean(axis=1)


def image_from_points(s: np.ndarray) -> float:
    top = max(1, len(s) // 100)
    return float(np.sort(s)[-top:].mean())


def rule_curvature(p):
    t = cKDTree(p)
    sv = []
    for k in (16, 32, 64):
        ev = eig_features(p, t, k)
        v = ev[:, 0] / ev.sum(1)
        sv.append((v - v.mean()) / (v.std() + 1e-12))
    return smooth(p, t, np.mean(sv, axis=0))


def rule_fit_residual(p, k: int = 40):
    t = cKDTree(p)
    _, idx = t.query(p, k=k)
    nb = p[idx] - p[idx].mean(axis=1, keepdims=True)
    _, vecs = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))
    loc = np.einsum("nki,nij->nkj", nb, vecs)  # columns: normal, t1, t2
    x, y, z = loc[..., 2], loc[..., 1], loc[..., 0]
    A = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], axis=-1)
    AtA = np.einsum("nki,nkj->nij", A, A) + 1e-9 * np.eye(6)
    Atz = np.einsum("nki,nk->ni", A, z)
    coef = np.linalg.solve(AtA, Atz[..., None])[..., 0]
    res = z - np.einsum("nki,ni->nk", A, coef)
    s = np.sqrt((res ** 2).mean(axis=1))
    return smooth(p, t, (s - s.mean()) / (s.std() + 1e-12))


def rule_rarity(p):
    t = cKDTree(p)
    feats = []
    for k in (16, 32, 64):
        ev = eig_features(p, t, k)
        tot = ev.sum(1)
        feats += [ev[:, 0] / tot, ev[:, 1] / tot]
    f = np.stack(feats, 1)
    f = (f - f.mean(0)) / (f.std(0) + 1e-12)
    ft = cKDTree(f)
    d, idx = ft.query(f, k=48)
    far = np.linalg.norm(p[idx] - p[:, None, :], axis=2) > 0.25
    d = np.where(far, d, np.inf)
    d.sort(axis=1)
    s = d[:, :5]
    s = np.where(np.isfinite(s), s, np.nan)
    s = np.nanmean(s, axis=1)
    s = np.where(np.isfinite(s), s, np.nanmax(s))
    return smooth(p, t, s)


def pca_frame(p: np.ndarray) -> np.ndarray:
    c = p - p.mean(0)
    _, vecs = np.linalg.eigh(c.T @ c)
    vecs = vecs[:, ::-1]
    if np.linalg.det(vecs) < 0:
        vecs[:, 2] = -vecs[:, 2]
    return c @ vecs


FLIPS = [np.diag(f) for f in ([1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1])]


def memory_bank(clouds: list[tuple[str, str, np.ndarray]], n_ref: int = 24) -> dict[str, np.ndarray]:
    by_cat = defaultdict(list)
    for sid, cat, p in clouds:
        by_cat[cat].append((sid, pca_frame(p)))
    out = {}
    for cat, items in by_cat.items():
        trees = [cKDTree(q) for _, q in items]
        rng = np.random.default_rng(0)
        for i, (sid, q) in enumerate(items):
            others = [j for j in range(len(items)) if j != i]
            others = list(rng.choice(others, size=min(n_ref, len(others)), replace=False))
            dists = []
            for j in others:
                best = None
                for F in FLIPS:
                    d, _ = trees[j].query(q @ F, k=1)
                    if best is None or d.mean() < best.mean():
                        best = d
                dists.append(best)
            d = np.sort(np.stack(dists), axis=0)
            out[sid] = d[: max(1, len(others) // 2)].mean(axis=0)
    return out


RULES = {"rule_curvature": rule_curvature, "rule_fit_residual": rule_fit_residual, "rule_rarity": rule_rarity}


def write(path: Path, name: str, scores: dict[str, np.ndarray]) -> None:
    with path.open("w") as f:
        for sid, s in scores.items():
            f.write(json.dumps({"id": sid, "method": name, "image_score": image_from_points(s),
                                "point_scores": [round(float(v), 6) for v in s]}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/procedural_3dad")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--no-test", action="store_true", help="score the val clouds only")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clouds = load_clouds(Path(args.data), with_test=not args.no_test)
    names = args.only or list(RULES) + ["brute_memory_bank"]
    for name in names:
        if name == "brute_memory_bank":
            scores = memory_bank(clouds)
        else:
            scores = {sid: RULES[name](p) for sid, _, p in clouds}
        write(out / f"{name}.jsonl", name, scores)
        print(f"wrote {name}", flush=True)


if __name__ == "__main__":
    main()
