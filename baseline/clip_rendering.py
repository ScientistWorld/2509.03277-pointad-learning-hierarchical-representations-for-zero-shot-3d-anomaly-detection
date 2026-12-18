"""CLIP + Rendering baseline (paper Sec. 4.1, "CLIP + Rendering").

The original CLIP in the same rendering framework: renders are encoded by the
frozen CLIP ViT-L/14@336 (plain last-layer patch tokens with ln_post and the
visual projection), compared with the fixed prompts
"A photo of a normal [cls]." / "A photo of an anomalous [cls].", and the
upsampled pixel anomaly maps are projected back to points (mean over visible
views). Same point-level Gaussian filter and image-score rule as the method.
No training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.dataset import PointADDataset, collate_samples

CLIP_MODEL_PATH = Path("data/downloads/clip-vit-large-patch14-336")
IMAGE_SIZE = 336
TEMPERATURE = 0.07


def load_clip(device: torch.device):
    from transformers import CLIPModel, CLIPTokenizer

    if not CLIP_MODEL_PATH.exists():
        raise FileNotFoundError(f"missing CLIP weights at {CLIP_MODEL_PATH}; run scripts/download.sh first")
    model = CLIPModel.from_pretrained(str(CLIP_MODEL_PATH), local_files_only=True).to(device).eval()
    tok = CLIPTokenizer.from_pretrained(str(CLIP_MODEL_PATH), local_files_only=True)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


@torch.no_grad()
def encode_images(model, images: torch.Tensor):
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=images.device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=images.device).view(1, 3, 1, 1)
    out = model.vision_model(pixel_values=(images - mean) / std, return_dict=True)
    g = model.visual_projection(out.pooler_output)
    t = model.visual_projection(model.vision_model.post_layernorm(out.last_hidden_state[:, 1:]))
    side = int(round(t.shape[1] ** 0.5))
    local = t.reshape(images.shape[0], side, side, -1).permute(0, 3, 1, 2)
    return F.normalize(g, dim=-1), F.normalize(local, dim=1)


@torch.no_grad()
def encode_text(model, tok, cls: str, device) -> torch.Tensor:
    prompts = [f"A photo of a normal {cls}.", f"A photo of an anomalous {cls}."]
    enc = tok(prompts, padding=True, return_tensors="pt").to(device)
    return F.normalize(model.get_text_features(**enc), dim=-1)


def visible_mean(values: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
    """values, vis: (K, N) -> (N,) mean over the views where each point is visible."""
    w = vis.to(values.dtype)
    w = torch.where(w.sum(dim=0, keepdim=True) > 0, w, torch.ones_like(w))
    return (values * w).sum(dim=0) / w.sum(dim=0)


def gaussian_point_filter(scores: torch.Tensor, points: torch.Tensor, k: int = 16, scale: float = 2.0) -> torch.Tensor:
    d = torch.cdist(points, points)
    dk, idx = d.topk(k, dim=-1, largest=False)
    sig = scale * dk[..., 1].mean(dim=1, keepdim=True).clamp_min(1e-6)
    w = torch.exp(-(dk ** 2) / (2 * sig[..., None] ** 2))
    w = w / w.sum(dim=-1, keepdim=True)
    nb = torch.gather(scores, 1, idx.reshape(idx.shape[0], -1)).reshape(idx.shape)
    return (nb * w).sum(dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/procedural_3dad")
    parser.add_argument("--out", default="outputs/clip_rendering_predictions.jsonl")
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cpu")
    if torch.cuda.is_available() and not args.cpu:  # the visible GPU with the most free memory
        free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
        best = max(range(len(free)), key=free.__getitem__)
        torch.cuda.set_device(best)
        device = torch.device(f"cuda:{best}")
    model, tok = load_clip(device)
    text_cache: dict[str, torch.Tensor] = {}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for split in args.splits:
            ds = PointADDataset(args.data, split)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_samples)
            for batch in loader:
                images = batch["images"].to(device)
                b, k, c, s, _ = images.shape
                g, local = [], []
                flat = images.reshape(b * k, c, s, s)
                for i in range(0, b * k, 18):
                    gi, li = encode_images(model, flat[i:i + 18])
                    g.append(gi)
                    local.append(li)
                g = torch.cat(g).reshape(b, k, -1)
                local = torch.cat(local)
                local = local.reshape(b, k, *local.shape[1:])
                uvz = batch["uvz"].to(device)
                vis = batch["visibility"].to(device)
                pts = batch["points"].to(device)
                u = uvz[..., 0].round().long().clamp(0, s - 1)
                v = uvz[..., 1].round().long().clamp(0, s - 1)
                for bi, (sid, cls) in enumerate(zip(batch["id"], batch["category"])):
                    if cls not in text_cache:
                        text_cache[cls] = encode_text(model, tok, cls, device)
                    text = text_cache[cls]
                    glob = (g[bi] @ text.T / TEMPERATURE).softmax(-1)[:, 1].mean()
                    prob = (torch.einsum("kdhw,cd->kchw", local[bi], text) / TEMPERATURE).softmax(1)[:, 1:2]
                    up = F.interpolate(prob, size=(s, s), mode="bilinear", align_corners=False)[:, 0].reshape(k, -1)
                    per_point = torch.gather(up, 1, v[bi] * s + u[bi])
                    raw = visible_mean(per_point, vis[bi])
                    amap = gaussian_point_filter(raw[None], pts[bi:bi + 1])[0]
                    image_score = 0.5 * glob + 0.5 * amap.max()
                    f.write(json.dumps({
                        "id": sid,
                        "method": "clip_rendering",
                        "image_score": float(image_score),
                        "point_scores": [float(f"{x:.6g}") for x in amap.cpu().tolist()],
                    }) + "\n")
    tmp.replace(out)
    print(f"wrote clip_rendering predictions for {args.splits} to {out}")


if __name__ == "__main__":
    main()
