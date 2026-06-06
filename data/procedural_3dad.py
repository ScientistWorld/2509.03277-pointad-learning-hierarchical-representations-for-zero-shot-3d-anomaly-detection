"""Procedural 3D anomaly data used when public 3D-AD assets are unavailable.

The paper evaluates on MVTec3D-AD, Eyecandies, and Real3D-AD. Those full
datasets are large and not present in the shared cache at initialization, so
this module creates a small but non-trivial substitute with the same fields the
method needs: point coordinates, point-wise anomaly labels, image-wise labels,
multi-view renderings, and point-to-pixel correspondence.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class DatasetSpec:
    train_categories: tuple[str, ...] = ("sphere", "cube")
    test_categories: tuple[str, ...] = ("cylinder", "saddle")
    train_per_category: int = 24
    test_per_category: int = 24
    points_per_cloud: int = 1400
    image_size: int = 224
    views: int = 5
    seed: int = 7


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _sample_category(category: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if category == "sphere":
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
        r = 1.0 + 0.025 * rng.normal(size=(n, 1))
        pts = v * r
    elif category == "cube":
        face = rng.integers(0, 6, size=n)
        uv = rng.uniform(-1, 1, size=(n, 2))
        pts = np.zeros((n, 3), dtype=np.float32)
        for i, f in enumerate(face):
            axis = f // 2
            sign = -1.0 if f % 2 else 1.0
            axes = [0, 1, 2]
            axes.remove(axis)
            pts[i, axis] = sign
            pts[i, axes] = uv[i]
        pts += 0.02 * rng.normal(size=pts.shape)
    elif category == "cylinder":
        theta = rng.uniform(0, 2 * math.pi, size=n)
        z = rng.uniform(-1, 1, size=n)
        pts = np.stack([np.cos(theta), np.sin(theta), z], axis=1)
        pts[:, :2] *= 1.0 + 0.02 * rng.normal(size=(n, 1))
    elif category == "saddle":
        x = rng.uniform(-1.1, 1.1, size=n)
        y = rng.uniform(-1.1, 1.1, size=n)
        z = 0.45 * (x * x - y * y) + 0.03 * rng.normal(size=n)
        pts = np.stack([x, y, z], axis=1)
    else:
        raise ValueError(f"unknown category {category}")
    pts = pts.astype(np.float32)
    pts -= pts.mean(axis=0, keepdims=True)
    pts /= np.max(np.linalg.norm(pts, axis=1)) + 1e-8
    return pts


def _inject_anomaly(points: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    pts = points.copy()
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction) + 1e-8
    center_idx = int(rng.integers(0, len(pts)))
    center = pts[center_idx]
    dist = np.linalg.norm(pts - center, axis=1)
    radius = np.quantile(dist, 0.075)
    mask = dist <= radius
    mode = rng.choice(["dent", "bump", "scar"])
    if mode == "dent":
        pts[mask] -= 0.42 * direction
    elif mode == "bump":
        pts[mask] += 0.42 * direction
    else:
        tangent = rng.normal(size=3)
        tangent -= tangent.dot(direction) * direction
        tangent /= np.linalg.norm(tangent) + 1e-8
        pts[mask] += (rng.uniform(-0.38, 0.38, size=(mask.sum(), 1)) * tangent).astype(np.float32)
    pts += 0.005 * rng.normal(size=pts.shape)
    return pts.astype(np.float32), mask.astype(np.uint8)


def _rotation_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def _render_views(points: np.ndarray, labels: np.ndarray, image_size: int, views: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    angles = np.linspace(-0.8 * math.pi, 0.8 * math.pi, views, dtype=np.float32)
    images = np.zeros((views, 3, image_size, image_size), dtype=np.float32)
    masks = np.zeros((views, image_size, image_size), dtype=np.uint8)
    uvz = np.zeros((views, len(points), 3), dtype=np.float32)
    visibility = np.zeros((views, len(points)), dtype=np.uint8)
    span = 2.35
    for k, angle in enumerate(angles):
        rot = _rotation_x(float(angle))
        p = points @ rot.T
        u = np.clip(((p[:, 0] / span + 0.5) * (image_size - 1)).round().astype(np.int32), 0, image_size - 1)
        v = np.clip(((0.5 - p[:, 1] / span) * (image_size - 1)).round().astype(np.int32), 0, image_size - 1)
        z = p[:, 2]
        uvz[k, :, 0] = u
        uvz[k, :, 1] = v
        uvz[k, :, 2] = z
        depth = np.full((image_size, image_size), np.inf, dtype=np.float32)
        owner = np.full((image_size, image_size), -1, dtype=np.int32)
        order = np.argsort(z)
        for idx in order:
            if z[idx] < depth[v[idx], u[idx]]:
                depth[v[idx], u[idx]] = z[idx]
                owner[v[idx], u[idx]] = idx
        visible = owner >= 0
        visible_points = owner[visible]
        visibility[k, visible_points] = 1
        z_vis = depth[visible]
        zn = (z_vis - z_vis.min()) / (z_vis.ptp() + 1e-6)
        images[k, 0][visible] = 0.20 + 0.65 * zn
        images[k, 1][visible] = 0.30 + 0.45 * (1.0 - zn)
        images[k, 2][visible] = 0.55
        anomaly_pixels = visible & (labels[np.maximum(owner, 0)] > 0)
        masks[k, anomaly_pixels] = 1
    return images, masks, uvz, visibility


def build_dataset(root: Path, spec: DatasetSpec) -> None:
    rng = _rng(spec.seed)
    root.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, object]] = []
    sample_id = 0
    for split, cats, per_cat in [
        ("train", spec.train_categories, spec.train_per_category),
        ("test", spec.test_categories, spec.test_per_category),
    ]:
        for category in cats:
            for idx in range(per_cat):
                is_anomaly = idx >= per_cat // 2
                pts = _sample_category(category, spec.points_per_cloud, rng)
                labels = np.zeros(spec.points_per_cloud, dtype=np.uint8)
                if is_anomaly:
                    pts, labels = _inject_anomaly(pts, rng)
                images, view_masks, uvz, visibility = _render_views(pts, labels, spec.image_size, spec.views)
                name = f"{split}_{sample_id:05d}_{category}_{'anomaly' if is_anomaly else 'normal'}"
                np.savez_compressed(
                    root / f"{name}.npz",
                    points=pts,
                    point_labels=labels,
                    images=images,
                    view_masks=view_masks,
                    uvz=uvz,
                    visibility=visibility,
                    image_label=np.array(int(is_anomaly), dtype=np.int64),
                    category=np.array(category),
                    split=np.array(split),
                )
                samples.append({"id": name, "split": split, "category": category, "label": int(is_anomaly), "file": f"{name}.npz"})
                sample_id += 1
    (root / "manifest.json").write_text(json.dumps({"spec": asdict(spec), "samples": samples}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/procedural_3dad"))
    parser.add_argument("--train-per-category", type=int, default=24)
    parser.add_argument("--test-per-category", type=int, default=24)
    parser.add_argument("--points", type=int, default=1400)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--views", type=int, default=5)
    args = parser.parse_args()
    spec = DatasetSpec(
        train_per_category=args.train_per_category,
        test_per_category=args.test_per_category,
        points_per_cloud=args.points,
        image_size=args.image_size,
        views=args.views,
    )
    build_dataset(args.out, spec)
    print(f"wrote procedural PointAD+ data to {args.out}")


if __name__ == "__main__":
    main()
