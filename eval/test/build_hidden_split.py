"""Builds the hidden test split (gym maintainers only; not needed to score).

Generates the hidden-test object families, writes the *unlabeled* point
clouds to ``data/test_inputs/`` (what every method sees) and the answers to
``eval/test/hidden_labels.json`` (read only by ``eval/test/evaluate.py``).
The families defined here appear nowhere else in the workspace.

Run from the workspace root:  python -m eval.test.build_hidden_split
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from data.procedural_3dad import (
    ANOMALOUS_FRACTION,
    POINTS_PER_CLOUD,
    QUANT_HI,
    QUANT_LO,
    make_instance,
    revolution_patches,
    sample_patches,
    sharp_wave,
)

HIDDEN_SEED = 917_401
CATEGORIES = ("gear", "hose", "cookie", "panel")


def family_gear(rng, n):
    R = rng.uniform(0.7, 1.0)
    h = rng.uniform(0.32, 0.65)
    teeth = rng.integers(10, 25)
    depth = rng.uniform(0.07, 0.13)
    beta = rng.uniform(2.0, 6.0)
    hub_r = rng.uniform(0.25, 0.45) * R
    hub_h = rng.uniform(0.04, 0.1) * (1 if rng.random() < 0.7 else 0)

    def tooth(th):
        return 0.5 + 0.5 * np.tanh(beta * np.sin(teeth * th)) / math.tanh(beta)

    def theta_mod(th, t):
        return -depth * (1 - tooth(th))

    profile = lambda t: np.full_like(np.asarray(t, dtype=np.float64), R)
    patches = revolution_patches(profile, h, theta_mod, None, bottom_cap=True, top_cap=False)

    def top(s, th):
        r = R * (1 - depth * (1 - tooth(th))) * np.sqrt(np.clip(s, 0, 1))
        z = 0.5 * h + hub_h / (1 + np.exp((r - hub_r) / 0.015))
        return np.stack([r * np.cos(th), r * np.sin(th), z], axis=1)

    patches.append((top, (0.0, 1.0), (0.0, 2 * math.pi)))
    return sample_patches(patches, n, rng, oversample=12)[:2]


def family_hose(rng, n):
    length = rng.uniform(2.0, 2.8)
    rho = rng.uniform(0.12, 0.2)
    freqs = rng.uniform(0.5, 1.6, (3, 3))
    amps = rng.uniform(-0.35, 0.35, (3, 3))
    phases = rng.uniform(0, 2 * math.pi, (3, 3))
    corr = rng.random() < 0.6
    corr_k, corr_a, corr_s = rng.uniform(14, 30), rng.uniform(0.06, 0.12), rng.uniform(1.0, 4.0)

    grid = np.linspace(0, 1, 2001)
    c = np.zeros((len(grid), 3))
    c[:, 0] = (grid - 0.5) * length
    for j in range(3):
        c += (amps[:, j][None, :] * np.sin(2 * math.pi * freqs[:, j][None, :] * grid[:, None] + phases[:, j][None, :]))
    tan = np.gradient(c, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    nrm = np.zeros_like(c)
    ref = np.cross(tan[0], [0.0, 0.0, 1.0])
    if np.linalg.norm(ref) < 1e-3:
        ref = np.cross(tan[0], [0.0, 1.0, 0.0])
    nrm[0] = ref / np.linalg.norm(ref)
    for i in range(1, len(grid)):
        v = nrm[i - 1] - (nrm[i - 1] @ tan[i]) * tan[i]
        nrm[i] = v / np.linalg.norm(v)
    bin_ = np.cross(tan, nrm)

    def interp(arr, s):
        return np.stack([np.interp(s, grid, arr[:, j]) for j in range(3)], axis=1)

    def radius(s):
        r = np.full_like(s, rho)
        if corr:
            r = r * (1 + corr_a * sharp_wave(2 * math.pi * corr_k * s, corr_s))
        return r

    def side(s, ph):
        r = radius(s)[:, None]
        return interp(c, s) + r * (np.cos(ph)[:, None] * interp(nrm, s) + np.sin(ph)[:, None] * interp(bin_, s))

    def cap(end):
        def fn(q, ph):
            s = np.full_like(q, float(end))
            r = (radius(s) * np.sqrt(np.clip(q, 0, 1)))[:, None]
            return interp(c, s) + r * (np.cos(ph)[:, None] * interp(nrm, s) + np.sin(ph)[:, None] * interp(bin_, s))
        return fn

    patches = [(side, (0.0, 1.0), (0.0, 2 * math.pi)), (cap(0), (0.0, 1.0), (0.0, 2 * math.pi)), (cap(1), (0.0, 1.0), (0.0, 2 * math.pi))]
    return sample_patches(patches, n, rng)[:2]


def family_cookie(rng, n):
    R0 = rng.uniform(0.75, 1.0)
    t = rng.uniform(0.22, 0.4)
    e = rng.uniform(0.38, 0.6)
    wob = rng.normal(size=4) * rng.uniform(0.01, 0.05)
    chips = rng.integers(5, 16)
    chip_xy = rng.uniform(-0.75, 0.75, (chips, 2)) * R0
    chip_a = rng.uniform(0.012, 0.028, chips)
    chip_w = rng.uniform(0.035, 0.065, chips)
    freq = rng.normal(size=(6, 2)) * rng.uniform(6.0, 12.0)
    phase = rng.uniform(0, 2 * math.pi, 6)
    tex = rng.uniform(0.002, 0.005)

    def fn(u, th):
        rr = R0 * (1 + wob[0] * np.cos(2 * th) + wob[1] * np.sin(2 * th) + wob[2] * np.cos(3 * th) + wob[3] * np.sin(3 * th))
        cu, su = np.cos(u), np.sin(u)
        r = rr * np.abs(cu) ** e
        z = 0.5 * t * np.sign(su) * np.abs(su) ** e
        x, y = r * np.cos(th), r * np.sin(th)
        top = np.clip(su, 0, 1) ** 2
        d2 = (x[:, None] - chip_xy[None, :, 0]) ** 2 + (y[:, None] - chip_xy[None, :, 1]) ** 2
        bump = (chip_a[None, :] * np.exp(-d2 / (2 * chip_w[None, :] ** 2))).sum(1)
        texture = tex * np.sin(np.stack([x, y], 1) @ freq.T + phase).sum(1)
        z = z + top * (bump + texture) - (1 - top) * 0.3 * texture
        return np.stack([x, y, z], axis=1)

    return sample_patches([(fn, (-math.pi / 2, math.pi / 2), (0.0, 2 * math.pi))], n, rng, oversample=16)[:2]


def family_panel(rng, n):
    b = rng.uniform(0.45, 0.8)
    kx, ky = rng.uniform(-0.25, 0.25, 2)
    corr = rng.random() < 0.65
    lam, amp, sharp = rng.uniform(0.18, 0.38), rng.uniform(0.018, 0.04), rng.uniform(1.0, 5.0)
    axis = rng.integers(0, 2)
    n_holes = rng.integers(0, 5)
    holes = np.stack([rng.choice([-1, 1], n_holes) * rng.uniform(0.6, 0.85, n_holes),
                      rng.choice([-1, 1], n_holes) * rng.uniform(0.5, 0.8, n_holes) * b], 1) if n_holes else np.zeros((0, 2))
    hole_r = rng.uniform(0.05, 0.09)
    corner = rng.uniform(0.05, 0.2)

    def fn(x, y):
        z = kx * x ** 2 + ky * y ** 2
        if corr:
            coord = x if axis == 0 else y
            z = z + amp * sharp_wave(2 * math.pi * coord / lam, sharp)
        pts = np.stack([x, y, z], axis=1)
        dx = np.maximum(np.abs(x) - (1 - corner), 0)
        dy = np.maximum(np.abs(y) - (b - corner), 0)
        outside = dx ** 2 + dy ** 2 > corner ** 2
        for hx, hy in holes:
            outside |= (x - hx) ** 2 + (y - hy) ** 2 < hole_r ** 2
        pts[outside] = np.nan
        return pts

    return sample_patches([(fn, (-1.0, 1.0), (-b, b))], n, rng, oversample=10)[:2]


HIDDEN_FAMILIES = {
    "gear": family_gear,
    "hose": family_hose,
    "cookie": family_cookie,
    "panel": family_panel,
}


def build(per_category: int, out_inputs: Path, out_labels: Path) -> None:
    ids, quantized, manifest, answers = [], [], [], {}
    for ci, category in enumerate(CATEGORIES):
        rng = np.random.default_rng([HIDDEN_SEED, ci])
        n_anom = int(round(per_category * ANOMALOUS_FRACTION))
        flags = np.array([i < n_anom for i in range(per_category)])
        rng.shuffle(flags)
        for idx in range(per_category):
            pts, labels, kinds = make_instance(HIDDEN_FAMILIES[category], bool(flags[idx]), rng, POINTS_PER_CLOUD)
            sid = "test_" + hashlib.sha1(f"hidden:{HIDDEN_SEED}:{category}:{idx}".encode()).hexdigest()[:12]
            q = np.round((pts.astype(np.float64) - QUANT_LO) / (QUANT_HI - QUANT_LO) * 65535.0).astype(np.uint16)
            ids.append(sid)
            quantized.append(q)
            manifest.append({"id": sid, "category": category})
            regions = {}
            for r in sorted(set(labels.tolist()) - {0}):
                regions[str(r)] = np.flatnonzero(labels == r).astype(int).tolist()
            answers[sid] = {"category": category, "label": int(flags[idx]), "n_points": int(len(pts)),
                            "regions": regions, "defects": kinds}
    order = np.argsort(ids)
    ids = [ids[i] for i in order]
    quantized = np.stack([quantized[i] for i in order])
    manifest = sorted(manifest, key=lambda m: m["id"])
    out_inputs.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_inputs / "test_points.npz", ids=np.array(ids), points_q=quantized)
    (out_inputs / "manifest.json").write_text(json.dumps({
        "note": "Unlabeled hidden-test point clouds (uint16-quantised to [-1.05, 1.05]). Labels are not in this workspace's data/.",
        "samples": manifest,
    }, indent=1))
    out_labels.write_text(json.dumps({"seed": HIDDEN_SEED, "categories": list(CATEGORIES), "samples": answers}))
    print(f"wrote {len(ids)} hidden-test inputs to {out_inputs} and answers to {out_labels}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-category", type=int, default=60)
    parser.add_argument("--inputs", type=Path, default=Path("data/test_inputs"))
    parser.add_argument("--labels", type=Path, default=Path("eval/test/hidden_labels.json"))
    args = parser.parse_args()
    build(args.per_category, args.inputs, args.labels)


if __name__ == "__main__":
    main()
