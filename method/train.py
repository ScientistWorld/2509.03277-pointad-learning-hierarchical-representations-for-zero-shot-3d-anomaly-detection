from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import PointADDataset, collate_samples
from method.model import ModelConfig, PointADPlus, count_trainable_parameters


def set_determinism(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def pick_device(cpu: bool = False) -> torch.device:
    """The visible GPU with the most free memory (a shared node may show GPUs used by other jobs)."""
    if cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    best, best_free = 0, -1
    for i in range(torch.cuda.device_count()):
        try:
            free, _ = torch.cuda.mem_get_info(i)
        except Exception:
            continue
        if free > best_free:
            best, best_free = i, free
    torch.cuda.set_device(best)
    return torch.device(f"cuda:{best}")


def move(batch: dict[str, object], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}


@torch.no_grad()
def build_feature_cache(model: PointADPlus, ds: PointADDataset, device: torch.device, batch_size: int) -> list[dict[str, torch.Tensor]]:
    """Frozen visual features + targets of every training cloud (computed once)."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_samples)
    cache = []
    for batch in loader:
        t = move(batch, device)
        feats = model.visual_features(t)
        for i in range(len(batch["id"])):
            entry = {
                "global": feats["global"][i:i + 1].half(),
                "local": feats["local"][i:i + 1].half(),
                "uv": feats["uv"][i:i + 1].short(),
                "vis": feats["vis"][i:i + 1].half(),
                "points": feats["points"][i:i + 1].float(),
                "y_img": t["image_label"][i:i + 1],
                "y_pts": t["point_labels"][i:i + 1].half(),
                "masks": t["view_masks"][i:i + 1].bool(),
            }
            if "explicit" in feats:
                entry["explicit"] = feats["explicit"][i:i + 1].half()
            cache.append(entry)
    return cache


def collate_cache(entries: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    out = {k: torch.cat([e[k] for e in entries]) for k in entries[0]}
    out["uv"] = out["uv"].long()
    out["vis"] = out["vis"].float()
    return out


def train(args: argparse.Namespace) -> None:
    set_determinism(args.seed)
    device = pick_device(args.cpu)
    layers = tuple(int(x) for x in str(args.feature_layers).split(",") if x.strip())
    cfg = ModelConfig(local_mode=args.local_mode, neighbors=args.neighbors, feature_layers=layers)
    model = PointADPlus(cfg, pointad_only=args.variant == "pointad").to(device)
    if args.init_render_checkpoint:
        init = torch.load(args.init_render_checkpoint, map_location=device)
        with torch.no_grad():
            model.prompts.render_normal.copy_(init["prompts"]["render_normal"])
            model.prompts.render_abnormal.copy_(init["prompts"]["render_abnormal"])
        print(f"initialised rendering prompts from {args.init_render_checkpoint}")
    ds = PointADDataset(args.data, args.split)
    cache = build_feature_cache(model, ds, device, args.batch_size)
    print(f"cached frozen features of {len(cache)} {args.split} clouds")
    params = [p for p in model.prompts.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr, betas=(0.5, 0.999))
    gen = torch.Generator().manual_seed(args.seed)
    history = []
    for epoch in range(args.epochs):
        order = torch.randperm(len(cache), generator=gen).tolist()
        sums: dict[str, float] = {}
        steps = 0
        for s in range(0, len(order), args.batch_size):
            b = collate_cache([cache[i] for i in order[s:s + args.batch_size]])
            loss, parts = model.loss(b, b["y_img"], b["y_pts"].float(), b["masks"].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            steps += 1
        rec = {"epoch": epoch + 1, **{k: round(v / max(steps, 1), 5) for k, v in sums.items()}}
        history.append(rec)
        print(json.dumps(rec), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "prompts": {k: v.detach().cpu() for k, v in model.prompts.state_dict().items()},
        "cfg": cfg.to_dict(),
        "variant": args.variant,
        "seed": args.seed,
        "trainable_parameters": count_trainable_parameters(model.prompts),
        "history": history,
    }, out)
    print(f"saved {args.variant} checkpoint to {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/procedural_3dad")
    parser.add_argument("--split", default="train", help="labeled split used as auxiliary training data")
    parser.add_argument("--out", default="checkpoints/pointad_plus.pt")
    parser.add_argument("--variant", choices=["pointad", "pointad_plus"], default="pointad_plus")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--neighbors", type=int, default=10)
    parser.add_argument("--local-mode", choices=["vv", "plain", "raw"], default="vv")
    parser.add_argument("--feature-layers", default="24", help="comma-separated vision blocks fused into the local features")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--init-render-checkpoint", default="")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
