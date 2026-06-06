"""CLIP+Rendering-style baseline.

This uses the same frozen image encoder and point-pixel correspondence as the
paper's CLIP+Rendering baseline, but it does not optimize prompts or use
explicit geometry aggregation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import PointADDataset, collate_samples
from method.model import ModelConfig, PointADPlus


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/procedural_3dad")
    parser.add_argument("--out", default="outputs/clip_rendering_predictions.jsonl")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--split", default="test")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = PointADPlus(ModelConfig(), pointad_only=True).to(device)
    model.eval()
    ds = PointADDataset(args.data, args.split)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_samples)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w") as f, torch.no_grad():
        for batch in loader:
            tensors = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
            out = model(tensors)
            point_scores = out["implicit_score"].cpu()
            image_scores = out["image_score"].cpu()
            for i, sample_id in enumerate(batch["id"]):
                f.write(json.dumps({
                    "id": sample_id,
                    "method": "clip_rendering",
                    "image_score": float(image_scores[i]),
                    "point_scores": point_scores[i].tolist(),
                    "param_count": 0,
                }) + "\n")


if __name__ == "__main__":
    main()
