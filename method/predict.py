from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import PointADDataset, collate_samples
from method.model import ModelConfig, PointADPlus, estimate_gflops


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/procedural_3dad")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="outputs/pointad_plus_predictions.jsonl")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--split", default="test")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ModelConfig(**ckpt["cfg"])
    model = PointADPlus(cfg, pointad_only=ckpt.get("variant") == "pointad").to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    variant = "pointad" if ckpt.get("variant") == "pointad" else "pointad_plus"
    ds = PointADDataset(args.data, args.split)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_samples)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w") as f, torch.no_grad():
        for batch in loader:
            tensors = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
            out = model(tensors)
            point_scores = out["point_score"].cpu()
            image_scores = out["image_score"].cpu()
            gflops = estimate_gflops(variant, cfg.image_size, tensors["images"].shape[1])
            for i, sample_id in enumerate(batch["id"]):
                rec = {
                    "id": sample_id,
                    "method": variant,
                    "image_score": float(image_scores[i]),
                    "point_scores": point_scores[i].tolist(),
                    "gflops": float(gflops),
                }
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
