from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import PointADDataset, collate_samples
from method.model import ModelConfig, PointADPlus, count_trainable_parameters


def move(batch: dict[str, object], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ds = PointADDataset(args.data, "train")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_samples)
    cfg = ModelConfig(image_size=args.image_size, neighbors=args.neighbors)
    model = PointADPlus(cfg, pointad_only=args.variant == "pointad").to(device)
    if args.init_render_checkpoint and args.variant == "pointad_plus":
        init = torch.load(args.init_render_checkpoint, map_location=device)
        state = init["model"]
        with torch.no_grad():
            model.prompts.render_normal.copy_(state["prompts.render_normal"])
            model.prompts.render_abnormal.copy_(state["prompts.render_abnormal"])
        print(f"initialized PointAD+ rendering prompts from {args.init_render_checkpoint}")
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    history = []
    for epoch in range(args.epochs):
        total = 0.0
        for batch in loader:
            tensors = move(batch, device)
            loss, parts = model.loss(tensors)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += parts["loss"]
        mean_loss = total / max(len(loader), 1)
        history.append({"epoch": epoch + 1, "loss": mean_loss})
        print(json.dumps({"epoch": epoch + 1, "loss": mean_loss}))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "variant": args.variant, "trainable_parameters": count_trainable_parameters(model), "history": history}, out)
    print(f"saved {args.variant} checkpoint to {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/procedural_3dad")
    parser.add_argument("--out", default="checkpoints/pointad_plus.pt")
    parser.add_argument("--variant", choices=["pointad", "pointad_plus"], default="pointad_plus")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--neighbors", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--init-render-checkpoint", default="")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
