"""Shared data loading for methods and baselines.

Splits:

* ``train`` - auxiliary categories with point-wise labels (for training).
* ``val``   - held-out categories with labels (model selection; scored by
  ``scripts/evaluate_train.sh``).
* ``test``  - hidden-test categories. Only the unlabeled point clouds are
  available (``data/test_inputs``); no labels, masks or label-derived fields
  are ever returned for this split.

Renderings are produced by ``data/render.py`` and cached on disk under
``data/procedural_3dad/render_cache/<render-config>/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from data.render import RenderConfig, default_render_config, labels_to_masks, render_views

DEFAULT_ROOT = Path("data/procedural_3dad")
TEST_INPUTS = Path("data/test_inputs")
QUANT_LO, QUANT_HI = -1.05, 1.05


def dequantize(q: np.ndarray) -> np.ndarray:
    return (q.astype(np.float64) / 65535.0 * (QUANT_HI - QUANT_LO) + QUANT_LO).astype(np.float32)


def load_test_inputs(test_root: str | Path = TEST_INPUTS) -> tuple[list[dict[str, object]], dict[str, np.ndarray]]:
    test_root = Path(test_root)
    manifest = json.loads((test_root / "manifest.json").read_text())
    arr = np.load(test_root / "test_points.npz")
    ids = [str(x) for x in arr["ids"]]
    q = arr["points_q"]
    points = {sid: dequantize(q[i]) for i, sid in enumerate(ids)}
    return manifest["samples"], points


class PointADDataset(Dataset):
    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        split: str = "train",
        render_cfg: RenderConfig | None = None,
        test_root: str | Path = TEST_INPUTS,
        cache: bool = True,
    ):
        self.root = Path(root)
        self.split = split
        self.cfg = render_cfg or default_render_config()
        self.cache_dir = self.root / "render_cache" / self.cfg.key() if cache else None
        self._test_points: dict[str, np.ndarray] = {}
        if split == "test":
            self.samples, self._test_points = load_test_inputs(test_root)
            self.labeled = False
        else:
            manifest = json.loads((self.root / "manifest.json").read_text())
            self.samples = [s for s in manifest["samples"] if s["split"] == split]
            self.labeled = True
        if not self.samples:
            raise ValueError(f"no samples for split={split}")

    def __len__(self) -> int:
        return len(self.samples)

    def _raw(self, meta: dict[str, object]) -> tuple[np.ndarray, np.ndarray | None, int | None]:
        if not self.labeled:
            return self._test_points[str(meta["id"])], None, None
        arr = np.load(self.root / str(meta["file"]))
        return arr["points"].astype(np.float32), arr["point_labels"], int(arr["image_label"])

    def _render(self, sid: str, points: np.ndarray, labels: np.ndarray | None):
        digest = hashlib.sha1(np.ascontiguousarray(points, dtype=np.float32).tobytes()).hexdigest()[:10]
        path = self.cache_dir / f"{sid}_{digest}.npz" if self.cache_dir is not None else None
        if path is not None and path.exists():
            try:
                c = np.load(path)
                masks = None
                if labels is not None:
                    masks = np.unpackbits(c["masks_bits"], axis=-1)[..., : self.cfg.image_size]
                return c["images"].astype(np.float32) / 255.0, c["uvz"], c["visibility"], masks
            except Exception:
                pass
        images, uvz, vis, owner = render_views(points, self.cfg)
        masks = labels_to_masks(owner, labels) if labels is not None else None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "images": np.rint(images * 255).astype(np.uint8),
                "uvz": uvz,
                "visibility": vis,
            }
            if masks is not None:
                payload["masks_bits"] = np.packbits(masks, axis=-1)
            fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp.npz")
            os.close(fd)
            np.savez_compressed(tmp, **payload)
            os.replace(tmp, path)
            images = payload["images"].astype(np.float32) / 255.0
        return images, uvz, vis, masks

    def __getitem__(self, idx: int) -> dict[str, object]:
        meta = self.samples[idx]
        sid = str(meta["id"])
        points, labels, image_label = self._raw(meta)
        images, uvz, vis, masks = self._render(sid, points, labels)
        gray = torch.from_numpy(images).float()
        item: dict[str, object] = {
            "id": sid,
            "category": str(meta["category"]),
            "points": torch.from_numpy(points).float(),
            "images": gray[:, None].expand(-1, 3, -1, -1).contiguous(),
            "uvz": torch.from_numpy(uvz).float(),
            "visibility": torch.from_numpy(vis.astype(np.float32)),
        }
        if self.labeled:
            item["point_labels"] = torch.from_numpy((labels > 0).astype(np.float32))
            item["view_masks"] = torch.from_numpy(masks.astype(np.float32))
            item["image_label"] = torch.tensor(int(image_label), dtype=torch.long)
        return item


def collate_samples(batch: Iterable[dict[str, object]]) -> dict[str, object]:
    items = list(batch)
    out: dict[str, object] = {}
    for key in ["points", "images", "uvz", "visibility", "point_labels", "view_masks", "image_label"]:
        if all(key in item for item in items):
            out[key] = torch.stack([item[key] for item in items])  # type: ignore[index]
    out["id"] = [item["id"] for item in items]
    out["category"] = [item["category"] for item in items]
    return out
