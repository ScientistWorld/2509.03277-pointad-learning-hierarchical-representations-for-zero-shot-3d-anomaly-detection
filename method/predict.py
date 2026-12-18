from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import PointADDataset, collate_samples
from method.model import ModelConfig, PointADPlus
from method.train import move, set_determinism


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/procedural_3dad")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="outputs/pointad_plus_predictions.jsonl")
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--method-name", default="", help="defaults to the checkpoint variant")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    set_determinism(0)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ModelConfig(**ckpt["cfg"])
    variant = ckpt.get("variant", "pointad_plus")
    model = PointADPlus(cfg, pointad_only=variant == "pointad").to(device)
    model.prompts.load_state_dict(ckpt["prompts"])
    model.eval()
    name = args.method_name or variant
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for split in args.splits:
            ds = PointADDataset(args.data, split)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_samples)
            for batch in loader:
                feats = model.visual_features(move(batch, device))
                amap, image_score = model.predict(feats)
                amap, image_score = amap.cpu(), image_score.cpu()
                for i, sid in enumerate(batch["id"]):
                    f.write(json.dumps({
                        "id": sid,
                        "method": name,
                        "image_score": float(image_score[i]),
                        "point_scores": [round(v, 7) for v in amap[i].tolist()],
                    }) + "\n")
    tmp.replace(out)
    print(f"wrote {name} predictions for splits {args.splits} to {out}")


if __name__ == "__main__":
    main()
