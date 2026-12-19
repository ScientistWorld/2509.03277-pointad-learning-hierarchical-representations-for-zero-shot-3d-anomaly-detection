"""Procedural zero-shot 3D anomaly data (substitute for MVTec3D-AD / Real3D-AD).

Every object is a sampled surface from a parametric *family* (a vase, a box, a
bottle, ...). Each instance draws its own shape parameters, design features
(ribs, flutes, grooves, threads, treads, natural dimples) and a random 3D pose,
so normal instances of one family are not copies of each other. Anomalous
instances additionally carry one or two local surface defects (dent, bump,
crack, flattened cut, scuffed patch) with random size, depth and shape.

All instances go through the same post-processing (sensor jitter, random pose,
centring, unit max-radius scaling, coordinate quantisation, point shuffling),
so the label is not recoverable from point count, noise level or scale.

This module builds the two *visible* splits:

* ``train`` (auxiliary categories, point-wise labels provided for training)
* ``val``   (held-out categories, labels provided for model selection only;
  scored by ``scripts/evaluate_train.sh``)

The hidden test categories are not generated here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from data.profile import PROFILE

POINTS_PER_CLOUD = int(PROFILE.get("points", 4096))
DEFECT_SIZE = float(PROFILE.get("defect_size_scale", 1.0))
DEFECT_AMP = float(PROFILE.get("defect_amp_scale", 1.0))
JITTER = float(PROFILE.get("jitter", 0.003))
ANOMALOUS_FRACTION = float(PROFILE.get("anomalous_fraction", 0.5))  # MVTec3D-AD test sets: 948 of 1197 anomalous
DESIGN_FEATURES = tuple(int(x) for x in PROFILE.get("design_features", (0, 0)))  # (min, max) per object
QUANT_LO, QUANT_HI = -1.05, 1.05


# --------------------------------------------------------------------------
# Surface sampling helpers
# --------------------------------------------------------------------------

Patch = tuple[Callable[[np.ndarray, np.ndarray], np.ndarray], tuple[float, float], tuple[float, float]]


def _patch_candidates(fn, ur, vr, n, rng):
    u = rng.uniform(ur[0], ur[1], n)
    v = rng.uniform(vr[0], vr[1], n)
    eps_u = 1e-4 * (ur[1] - ur[0])
    eps_v = 1e-4 * (vr[1] - vr[0])
    p = fn(u, v)
    du = (fn(u + eps_u, v) - fn(u - eps_u, v)) / (2 * eps_u)
    dv = (fn(u, v + eps_v) - fn(u, v - eps_v)) / (2 * eps_v)
    cr = np.cross(du, dv)
    area = np.linalg.norm(cr, axis=1)
    nrm = cr / (area[:, None] + 1e-12)
    uv_area = (ur[1] - ur[0]) * (vr[1] - vr[0])
    weight = area * uv_area / n  # area represented by each candidate
    return p, nrm, weight, u, v


def sample_patches(patches: list[Patch], n_points: int, rng: np.random.Generator, oversample: int = 8):
    """Area-uniform sampling of ``n_points`` from a union of parametric patches."""
    pts, nrms, wts, pid, us, vs = [], [], [], [], [], []
    for i, (fn, ur, vr) in enumerate(patches):
        p, nr, w, u, v = _patch_candidates(fn, ur, vr, n_points * oversample, rng)
        pts.append(p); nrms.append(nr); wts.append(w); pid.append(np.full(len(p), i)); us.append(u); vs.append(v)
    p = np.concatenate(pts); nr = np.concatenate(nrms); w = np.concatenate(wts)
    pid = np.concatenate(pid); u = np.concatenate(us); v = np.concatenate(vs)
    ok = np.isfinite(p).all(axis=1) & np.isfinite(w) & (w > 0)
    p, nr, w, pid, u, v = p[ok], nr[ok], w[ok], pid[ok], u[ok], v[ok]
    idx = rng.choice(len(p), size=n_points, replace=False, p=w / w.sum())
    return p[idx], nr[idx], pid[idx], u[idx], v[idx]


def smooth_profile(rng: np.random.Generator, knots: int, lo: float, hi: float, width: float = 0.22):
    """Random smooth function on [0, 1] built from Gaussian bumps around knot values."""
    centers = np.linspace(0.0, 1.0, knots)
    values = rng.uniform(lo, hi, knots)

    def f(t):
        t = np.asarray(t, dtype=np.float64)
        w = np.exp(-((t[..., None] - centers) ** 2) / (2 * width ** 2))
        return (w * values).sum(-1) / w.sum(-1)

    return f


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def sharp_wave(x, sharp: float):
    """Periodic ridge profile in [0, 1]; larger ``sharp`` gives narrower ridges."""
    return (0.5 + 0.5 * np.cos(x)) ** sharp


# --------------------------------------------------------------------------
# Shape families (visible splits). Each returns (points, normals) for a fresh
# instance with its own parameters and design features.
# --------------------------------------------------------------------------


def revolution_patches(profile, h, theta_mod=None, z_mod=None, bottom_cap=True, top_cap=False):
    """Surface of revolution around z with radius profile(t), t in [0, 1]."""

    def radius(t, th):
        r = profile(t)
        if z_mod is not None:
            r = r * (1.0 + z_mod(t))
        if theta_mod is not None:
            r = r * (1.0 + theta_mod(th, t))
        return r

    def side(t, th):
        r = radius(t, th)
        return np.stack([r * np.cos(th), r * np.sin(th), (t - 0.5) * h], axis=1)

    patches: list[Patch] = [(side, (0.0, 1.0), (0.0, 2 * math.pi))]
    if bottom_cap:
        def bottom(s, th):
            r = radius(np.zeros_like(s), th) * np.sqrt(np.clip(s, 0, 1))
            return np.stack([r * np.cos(th), r * np.sin(th), np.full_like(s, -0.5 * h)], axis=1)
        patches.append((bottom, (0.0, 1.0), (0.0, 2 * math.pi)))
    if top_cap:
        def top(s, th):
            r = radius(np.ones_like(s), th) * np.sqrt(np.clip(s, 0, 1))
            return np.stack([r * np.cos(th), r * np.sin(th), np.full_like(s, 0.5 * h)], axis=1)
        patches.append((top, (0.0, 1.0), (0.0, 2 * math.pi)))
    return patches


def family_vase(rng, n):
    h = rng.uniform(1.4, 2.2)
    profile = smooth_profile(rng, 5, 0.32, 0.8, width=rng.uniform(0.15, 0.3))
    z_mod = theta_mod = None
    style = rng.choice(["plain", "ribs", "flutes"], p=[0.25, 0.4, 0.35])
    if style == "ribs":
        k, a, s = rng.integers(4, 11), rng.uniform(0.025, 0.05), rng.uniform(2.0, 6.0)
        z_mod = lambda t: a * sharp_wave(2 * math.pi * k * t, s)
    elif style == "flutes":
        k, a, s = rng.integers(8, 17), rng.uniform(0.02, 0.045), rng.uniform(1.0, 4.0)
        theta_mod = lambda th, t: -a * sharp_wave(k * th, s)
    patches = revolution_patches(profile, h, theta_mod, z_mod, bottom_cap=True, top_cap=bool(rng.random() < 0.3))
    return sample_patches(patches, n, rng)[:2]


def sample_rounded_box(half: np.ndarray, r: float, n: int, rng: np.random.Generator):
    """Area-uniform samples on a box with half-extents ``half`` and edge radius ``r``."""
    core = half - r
    comps, areas = [], []
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            for sz in (-1, 0, 1):
                s = np.array([sx, sy, sz])
                m = int(np.abs(s).sum())
                if m == 0:
                    continue
                free = np.prod([2 * core[i] for i in range(3) if s[i] == 0]) if m < 3 else 1.0
                sphere_part = {1: 1.0, 2: 0.5 * math.pi * r, 3: 0.5 * math.pi * r * r}[m]
                comps.append(s)
                areas.append(free * sphere_part)
    areas = np.asarray(areas)
    counts = rng.multinomial(n, areas / areas.sum())
    pts, nrms = [], []
    for s, k in zip(comps, counts):
        if k == 0:
            continue
        d = np.abs(rng.normal(size=(k, 3))) * np.abs(s)[None, :]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d *= s[None, :]
        base = np.where(s[None, :] != 0, s[None, :] * core[None, :], rng.uniform(-1, 1, (k, 3)) * core[None, :])
        pts.append(base + r * d)
        nrms.append(d)
    return np.concatenate(pts), np.concatenate(nrms)


def family_box(rng, n):
    a, b, c = rng.uniform(0.45, 1.0, 3)
    r = rng.uniform(0.04, 0.16) * min(a, b, c)
    p, nr = sample_rounded_box(np.array([a, b, c]), r, n, rng)
    style = rng.choice(["plain", "grooves", "panels"], p=[0.3, 0.4, 0.3])
    if style == "grooves":
        axis = rng.integers(0, 3)
        lam, g, s = rng.uniform(0.25, 0.45), rng.uniform(0.015, 0.03), rng.uniform(8.0, 20.0)
        p = p - (g * sharp_wave(2 * math.pi * p[:, axis] / lam, s))[:, None] * nr
    elif style == "panels":
        g, wdt = rng.uniform(0.012, 0.025), rng.uniform(0.02, 0.04)
        border = rng.uniform(0.12, 0.22)
        lim = np.array([a, b, c]) - border
        inside = (np.abs(p) < lim[None, :]).sum(axis=1) >= 2
        edge_dist = np.min(np.abs(np.abs(p) - lim[None, :]), axis=1)
        p = p - (g * np.exp(-(edge_dist ** 2) / (2 * wdt ** 2)) * inside)[:, None] * nr
    return p, nr


def family_bottle(rng, n):
    h = rng.uniform(1.6, 2.3)
    body_r = rng.uniform(0.42, 0.62)
    neck_r = rng.uniform(0.14, 0.24)
    shoulder = rng.uniform(0.5, 0.68)
    neck_start = shoulder + rng.uniform(0.1, 0.18)
    belly = rng.uniform(-0.06, 0.08)

    def profile(t):
        t = np.asarray(t)
        s = np.clip((t - shoulder) / (neck_start - shoulder), 0, 1)
        s = s * s * (3 - 2 * s)
        body = body_r * (1 + belly * np.sin(math.pi * np.clip(t / shoulder, 0, 1)))
        return body * (1 - s) + neck_r * s

    thread_k, thread_a = rng.uniform(5, 9), rng.uniform(0.04, 0.08)

    def theta_mod(th, t):
        on_neck = np.clip((t - neck_start - 0.04) / 0.04, 0, 1) * np.clip((0.97 - t) / 0.03, 0, 1)
        return thread_a * on_neck * sharp_wave(2 * math.pi * thread_k * t * (h / 2) - th, 3.0)

    patches = revolution_patches(profile, h, theta_mod, None, bottom_cap=True, top_cap=True)
    return sample_patches(patches, n, rng)[:2]


def family_tire(rng, n):
    R = rng.uniform(0.58, 0.75)
    ra, rb = rng.uniform(0.2, 0.34, 2)
    k_tread = rng.integers(14, 30)
    tread_g = rng.uniform(0.012, 0.03)
    tread_s = rng.uniform(4.0, 12.0)
    sidewall = rng.uniform(0.0, 0.02)

    def fn(u, v):  # u major angle, v minor angle
        cu, su, cv, sv = np.cos(u), np.sin(u), np.cos(v), np.sin(v)
        outer = np.clip(cv, 0, 1) ** 2
        r_mod = -tread_g * outer * sharp_wave(k_tread * u, tread_s) + sidewall * np.sin(3 * v) * (1 - outer)
        x = (R + (ra + r_mod) * cv) * cu
        y = (R + (ra + r_mod) * cv) * su
        z = (rb + r_mod) * sv
        return np.stack([x, y, z], axis=1)

    return sample_patches([(fn, (0, 2 * math.pi), (0, 2 * math.pi))], n, rng)[:2]


def family_potato(rng, n):
    radii = rng.uniform(0.55, 1.0, 3)
    lobes = rng.normal(size=(rng.integers(3, 7), 3))
    lobes /= np.linalg.norm(lobes, axis=1, keepdims=True)
    lobe_amp = rng.uniform(-0.12, 0.12, len(lobes))
    lobe_k = rng.uniform(1.5, 4.0, len(lobes))
    eyes = rng.normal(size=(rng.integers(3, 9), 3))
    eyes /= np.linalg.norm(eyes, axis=1, keepdims=True)
    eye_amp = rng.uniform(0.012, 0.022, len(eyes))
    eye_k = rng.uniform(250.0, 600.0, len(eyes))
    freq = rng.normal(size=(6, 3)) * rng.uniform(5.0, 9.0)
    phase = rng.uniform(0, 2 * math.pi, 6)
    tex_amp = rng.uniform(0.002, 0.006)

    def fn(u, v):
        d = np.stack([np.cos(u) * np.cos(v), np.cos(u) * np.sin(v), np.sin(u)], axis=1)
        r = 1.0 + (lobe_amp * np.exp(lobe_k * (d @ lobes.T - 1))).sum(1)
        r -= (eye_amp * np.exp(eye_k * (d @ eyes.T - 1))).sum(1)
        r += tex_amp * np.sin(d @ freq.T + phase).sum(1)
        return d * r[:, None] * radii[None, :]

    return sample_patches([(fn, (-math.pi / 2, math.pi / 2), (-math.pi, math.pi))], n, rng)[:2]


FAMILIES: dict[str, Callable] = {
    "vase": family_vase,
    "box": family_box,
    "bottle": family_bottle,
    "tire": family_tire,
    "potato": family_potato,
}


# --------------------------------------------------------------------------
# Defects (shared by every split)
# --------------------------------------------------------------------------


def estimate_normals(points: np.ndarray, k: int = 16) -> np.ndarray:
    from scipy.spatial import cKDTree

    _, idx = cKDTree(points).query(points, k=k)
    nb = points[idx] - points[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vecs = np.linalg.eigh(cov)
    return vecs[:, :, 0]


def _tangent_frame(nc: np.ndarray, rng: np.random.Generator):
    t1 = np.cross(nc, rng.normal(size=3))
    t1 /= np.linalg.norm(t1) + 1e-12
    t2 = np.cross(nc, t1)
    return t1, t2


def _smooth_noise(xy: np.ndarray, scale: float, rng: np.random.Generator, terms: int = 4) -> np.ndarray:
    f = rng.normal(size=(terms, 2)) / scale
    ph = rng.uniform(0, 2 * math.pi, terms)
    return np.sin(xy @ f.T + ph).mean(axis=1)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    """0 for x <= -0.5, 1 for x >= 0.5, smooth in between."""
    t = np.clip(x + 0.5, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def add_design_features(points: np.ndarray, normals: np.ndarray, rng: np.random.Generator, count: int):
    """Normal (non-defective) manufactured details at random places: a boss or socket,
    a ring, a slot or rib, a shallow rectangular recess or plateau, a row of pins.
    They are crisp and regular (sharp-edged primitives), while defects are irregular.
    Every instance, normal or anomalous, carries ``count`` of them."""
    p = points.copy()
    n = len(p)
    kinds = []
    edge = 0.025
    for _ in range(count):
        kind = str(rng.choice(["boss", "ring", "slot", "recess", "pins"]))
        ci = int(rng.integers(0, n))
        nc = normals[ci] / (np.linalg.norm(normals[ci]) + 1e-12)
        if rng.random() < 0.5:
            nc = -nc
        t1, t2 = _tangent_frame(nc, rng)
        rel = p - p[ci]
        a1, a2, h = rel @ t1, rel @ t2, rel @ nc
        keep = (np.abs(normals @ nc) > 0.5) & (np.abs(h) < 0.25)
        amp = rng.uniform(0.03, 0.07) * DEFECT_AMP
        if kind == "boss":
            R = rng.uniform(0.05, 0.11) * DEFECT_SIZE
            w = _smoothstep((R - np.hypot(a1, a2)) / edge)
        elif kind == "ring":
            R = rng.uniform(0.08, 0.15) * DEFECT_SIZE
            half = rng.uniform(0.015, 0.025) * DEFECT_SIZE
            w = _smoothstep((half - np.abs(np.hypot(a1, a2) - R)) / edge)
        elif kind == "slot":
            L = rng.uniform(0.15, 0.35) * DEFECT_SIZE
            W = rng.uniform(0.02, 0.035) * DEFECT_SIZE
            w = _smoothstep((L / 2 - np.abs(a1)) / edge) * _smoothstep((W / 2 - np.abs(a2)) / edge)
        elif kind == "recess":
            A = rng.uniform(0.08, 0.16) * DEFECT_SIZE
            B = rng.uniform(0.06, 0.12) * DEFECT_SIZE
            amp *= 0.6
            w = _smoothstep((A - np.abs(a1)) / edge) * _smoothstep((B - np.abs(a2)) / edge)
        else:  # pins: a row of three small bosses
            r = rng.uniform(0.025, 0.04) * DEFECT_SIZE
            gap = rng.uniform(2.6, 3.5) * r
            w = np.zeros(n)
            for j in (-1, 0, 1):
                w = np.maximum(w, _smoothstep((r - np.hypot(a1 - j * gap, a2)) / edge))
        p += (amp * w * keep)[:, None] * nc[None, :]
        kinds.append(kind)
    return p, kinds


def inject_defect(points: np.ndarray, normals: np.ndarray, rng: np.random.Generator, kind: str | None = None):
    """Apply one local defect in place-free fashion. Returns (points, mask)."""
    p = points.copy()
    n = len(p)
    kind = kind or str(rng.choice(["dent", "bump", "crack", "cut", "scuff"], p=[0.28, 0.24, 0.2, 0.16, 0.12]))
    ci = int(rng.integers(0, n))
    c = p[ci]
    nc = normals[ci] / (np.linalg.norm(normals[ci]) + 1e-12)
    if rng.random() < 0.5:
        nc = -nc
    t1, t2 = _tangent_frame(nc, rng)
    rel = p - c
    a1, a2, h = rel @ t1, rel @ t2, rel @ nc
    same_side = np.abs(normals @ nc) > 0.35
    near_plane = np.abs(h) < 0.35
    mask = np.zeros(n, dtype=bool)
    if kind in ("dent", "bump"):
        s1 = rng.uniform(0.07, 0.15) * DEFECT_SIZE
        s2 = s1 * rng.uniform(0.55, 1.0)
        amp = rng.uniform(0.035, 0.085) * DEFECT_AMP * (-1.0 if kind == "dent" else 1.0)
        w = np.exp(-(a1 ** 2) / (2 * s1 ** 2) - (a2 ** 2) / (2 * s2 ** 2))
        w *= 1.0 + 0.35 * _smooth_noise(np.stack([a1, a2], 1), s1 * 0.6, rng)
        w *= same_side & near_plane
        p += (amp * w)[:, None] * nc[None, :]
        mask = w >= 0.25
    elif kind == "crack":
        length = rng.uniform(0.25, 0.55) * DEFECT_SIZE
        bend = rng.uniform(-3.0, 3.0)
        s = np.linspace(-0.5, 0.5, 64) * length
        curve = np.stack([s, bend * s ** 2 + 0.02 * np.sin(s * rng.uniform(20, 40))], 1)
        width = rng.uniform(0.022, 0.035) * DEFECT_SIZE
        depth = rng.uniform(0.03, 0.06) * DEFECT_AMP
        d = np.min(np.linalg.norm(np.stack([a1, a2], 1)[:, None, :] - curve[None, :, :], axis=2), axis=1)
        w = np.exp(-(d ** 2) / (2 * width ** 2)) * (same_side & near_plane)
        p -= (depth * w)[:, None] * nc[None, :]
        mask = w >= 0.25
    elif kind == "cut":
        radius = rng.uniform(0.11, 0.2) * DEFECT_SIZE
        depth = rng.uniform(0.03, 0.07) * DEFECT_AMP
        sel = (np.hypot(a1, a2) < radius) & (h > -depth) & same_side & near_plane
        move = (h + depth) * sel
        p -= move[:, None] * nc[None, :]
        mask = move > 0.006
    else:  # scuff: rough patch of small-scale relief
        radius = rng.uniform(0.1, 0.18) * DEFECT_SIZE
        amp = rng.uniform(0.014, 0.024) * DEFECT_AMP
        r2 = (a1 ** 2 + a2 ** 2) / radius ** 2
        env = np.exp(-r2 ** 2) * (same_side & near_plane)
        rough = _smooth_noise(np.stack([a1, a2], 1), rng.uniform(0.02, 0.03), rng, terms=12) * math.sqrt(12 / 2)
        p += (amp * env * rough)[:, None] * nc[None, :]
        mask = env >= 0.3
    return p, mask, kind


def finalize_cloud(points: np.ndarray, labels: np.ndarray, rng: np.random.Generator):
    """Shared post-processing: jitter, random pose, centring, scaling, quantisation, shuffle."""
    p = points + JITTER * rng.normal(size=points.shape)
    p = p @ random_rotation(rng).T
    p = p - p.mean(axis=0, keepdims=True)
    p = p / (np.linalg.norm(p, axis=1).max() + 1e-9)
    p = quantize(p)
    perm = rng.permutation(len(p))
    return p[perm].astype(np.float32), labels[perm]


def quantize(p: np.ndarray) -> np.ndarray:
    q = np.round((np.clip(p, QUANT_LO, QUANT_HI) - QUANT_LO) / (QUANT_HI - QUANT_LO) * 65535.0)
    return (q / 65535.0 * (QUANT_HI - QUANT_LO) + QUANT_LO).astype(np.float32)


def make_instance(family_fn: Callable, anomalous: bool, rng: np.random.Generator, n_points: int = POINTS_PER_CLOUD):
    """Returns (points float32 (N,3), region labels uint8 (N,), defect kinds)."""
    for _ in range(50):
        pts, _ = family_fn(rng, n_points)
        if DESIGN_FEATURES[1] > 0:
            count = int(rng.integers(DESIGN_FEATURES[0], DESIGN_FEATURES[1] + 1))
            pts, _ = add_design_features(pts, estimate_normals(pts), rng, count)
        labels = np.zeros(n_points, dtype=np.uint8)
        kinds: list[str] = []
        if anomalous:
            normals = estimate_normals(pts)
            n_def = 1 if rng.random() < 0.8 else 2
            ok = True
            for r in range(n_def):
                new_pts, mask, kind = inject_defect(pts, normals, rng)
                mask &= labels == 0
                if mask.sum() < 20:
                    ok = False
                    break
                pts = new_pts
                labels[mask] = r + 1
                kinds.append(kind)
            if not ok:
                continue
        pts, labels = finalize_cloud(pts, labels, rng)
        return pts, labels, kinds
    raise RuntimeError("could not build a valid instance")


# --------------------------------------------------------------------------
# Visible splits
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetSpec:
    train_categories: tuple[str, ...] = ("vase", "box")
    val_categories: tuple[str, ...] = ("bottle", "tire", "potato")
    train_per_category: int = 60
    val_per_category: int = 32
    points_per_cloud: int = POINTS_PER_CLOUD
    seed: int = 20251


def _sample_id(split: str, seed: int, category: str, idx: int) -> str:
    h = hashlib.sha1(f"{split}:{seed}:{category}:{idx}".encode()).hexdigest()[:12]
    return f"{split}_{h}"


def build_dataset(root: Path, spec: DatasetSpec) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for old in root.glob("*.npz"):
        old.unlink()
    samples: list[dict[str, object]] = []
    for split, cats, per_cat in (
        ("train", spec.train_categories, spec.train_per_category),
        ("val", spec.val_categories, spec.val_per_category),
    ):
        for ci, category in enumerate(cats):
            rng = np.random.default_rng([spec.seed, 0 if split == "train" else 1, ci])
            n_anom = int(round(per_cat * ANOMALOUS_FRACTION))
            flags = np.array([i < n_anom for i in range(per_cat)])
            rng.shuffle(flags)
            for idx in range(per_cat):
                anomalous = bool(flags[idx])
                pts, labels, kinds = make_instance(FAMILIES[category], anomalous, rng, spec.points_per_cloud)
                sid = _sample_id(split, spec.seed, category, idx)
                np.savez_compressed(
                    root / f"{sid}.npz",
                    points=pts,
                    point_labels=labels,
                    image_label=np.array(int(anomalous), dtype=np.int64),
                )
                samples.append({
                    "id": sid,
                    "split": split,
                    "category": category,
                    "label": int(anomalous),
                    "defects": kinds,
                    "file": f"{sid}.npz",
                })
    (root / "manifest.json").write_text(json.dumps({"spec": asdict(spec), "samples": samples}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/procedural_3dad"))
    parser.add_argument("--train-per-category", type=int, default=60)
    parser.add_argument("--val-per-category", type=int, default=32)
    parser.add_argument("--points", type=int, default=POINTS_PER_CLOUD)
    parser.add_argument("--seed", type=int, default=20251)
    args = parser.parse_args()
    spec = DatasetSpec(
        train_per_category=args.train_per_category,
        val_per_category=args.val_per_category,
        points_per_cloud=args.points,
        seed=args.seed,
    )
    build_dataset(args.out, spec)
    print(f"wrote procedural 3D-AD train/val splits to {args.out}")


if __name__ == "__main__":
    main()
