"""Shared data loading for method, baselines, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


class PointADDataset(Dataset):
    def __init__(self, root: str | Path, split: str):
        self.root = Path(root)
        manifest = json.loads((self.root / "manifest.json").read_text())
        self.samples = [s for s in manifest["samples"] if s["split"] == split]
        if not self.samples:
            raise ValueError(f"no samples for split={split} under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        meta = self.samples[idx]
        arr = np.load(self.root / str(meta["file"]))
        return {
            "id": str(meta["id"]),
            "category": str(meta["category"]),
            "points": torch.from_numpy(arr["points"]).float(),
            "point_labels": torch.from_numpy(arr["point_labels"]).float(),
            "images": torch.from_numpy(arr["images"]).float(),
            "view_masks": torch.from_numpy(arr["view_masks"]).float(),
            "uvz": torch.from_numpy(arr["uvz"]).float(),
            "visibility": torch.from_numpy(arr["visibility"]).float() if "visibility" in arr.files else torch.ones(arr["uvz"].shape[:2]).float(),
            "image_label": torch.tensor(int(arr["image_label"]), dtype=torch.long),
        }


def collate_samples(batch: Iterable[dict[str, object]]) -> dict[str, object]:
    items = list(batch)
    out: dict[str, object] = {}
    for key in ["points", "point_labels", "images", "view_masks", "uvz", "visibility", "image_label"]:
        out[key] = torch.stack([item[key] for item in items])  # type: ignore[index]
    out["id"] = [item["id"] for item in items]
    out["category"] = [item["category"] for item in items]
    return out
