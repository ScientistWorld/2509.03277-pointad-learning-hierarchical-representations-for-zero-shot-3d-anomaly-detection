"""Fixed-prompt CLIP+Rendering baseline.

The baseline follows the paper's non-trained CLIP rendering comparison: render
multi-view point clouds, compare CLIP visual features against fixed normal and
abnormal text prompts, and project the pixel evidence back to 3D points.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.dataset import PointADDataset, collate_samples


CLIP_MODEL_PATH = Path("data/downloads/clip-vit-large-patch14")
IMAGE_SIZE = 224


def estimate_gflops(image_size: int = 224, views: int = 5) -> float:
    return 1057.36 * (views / 9.0) * ((image_size / 336.0) ** 2)


def load_clip(device: torch.device):
    try:
        from transformers import CLIPModel, CLIPTokenizer
    except ImportError as exc:  # pragma: no cover
        raise ImportError("CLIP+Rendering requires transformers; install via environment/setup.sh") from exc
    if not CLIP_MODEL_PATH.exists():
        raise FileNotFoundError(f"missing CLIP weights at {CLIP_MODEL_PATH}; run scripts/download.sh before compute jobs")
    model = CLIPModel.from_pretrained(str(CLIP_MODEL_PATH), local_files_only=True).to(device)
    tokenizer = CLIPTokenizer.from_pretrained(str(CLIP_MODEL_PATH), local_files_only=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, tokenizer


def encode_images(model, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    pixel_values = (images - mean) / std
    out = model.vision_model(pixel_values=pixel_values, return_dict=True)
    global_feat = model.visual_projection(out.pooler_output)
    tokens = out.last_hidden_state[:, 1:]
    local = model.visual_projection(tokens)
    side = int(tokens.shape[1] ** 0.5)
    local = local.reshape(images.shape[0], side, side, global_feat.shape[-1]).permute(0, 3, 1, 2)
    return F.normalize(global_feat, dim=-1), F.normalize(local, dim=1)


def encode_text(model, tokenizer, device: torch.device) -> torch.Tensor:
    prompts = ["a photo of a normal object", "a photo of an anomalous object"]
    encoded = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
    text = model.get_text_features(**encoded)
    return F.normalize(text, dim=-1)


def project_pixel_prob(prob: torch.Tensor, uvz: torch.Tensor, visibility: torch.Tensor, image_size: int) -> torch.Tensor:
    b, k, h, w = prob.shape
    u = (uvz[..., 0] / (image_size - 1) * (w - 1)).long().clamp(0, w - 1)
    v = (uvz[..., 1] / (image_size - 1) * (h - 1)).long().clamp(0, h - 1)
    point_scores = []
    for bi in range(b):
        per_view = []
        for ki in range(k):
            per_view.append(prob[bi, ki, v[bi, ki], u[bi, ki]])
        stacked = torch.stack(per_view)
        weights = visibility[bi].to(stacked.device, stacked.dtype)
        point_scores.append((stacked * weights).sum(dim=0) / weights.sum(dim=0).clamp_min(1.0))
    return torch.stack(point_scores)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/procedural_3dad")
    parser.add_argument("--out", default="outputs/clip_rendering_predictions.jsonl")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--split", default="test")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, tokenizer = load_clip(device)
    text = encode_text(model, tokenizer, device)
    ds = PointADDataset(args.data, args.split)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_samples)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w") as f, torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            b, k, c, h, w = images.shape
            global_feat, local = encode_images(model, images.reshape(b * k, c, h, w))
            global_logits = torch.matmul(global_feat, text.T).reshape(b, k, 2) / 0.07
            global_anomaly = global_logits.softmax(dim=-1)[..., 1].mean(dim=1)
            d, ph, pw = local.shape[1], local.shape[2], local.shape[3]
            pixels = local.permute(0, 2, 3, 1).reshape(b * k * ph * pw, d)
            pixel_prob = (torch.matmul(pixels, text.T) / 0.07).reshape(b, k, ph, pw, 2).softmax(dim=-1)[..., 1]
            point_scores = project_pixel_prob(
                pixel_prob,
                batch["uvz"].to(device),
                batch["visibility"].to(device),
                IMAGE_SIZE,
            ).cpu()
            image_scores = (0.5 * global_anomaly + 0.5 * point_scores.to(device).max(dim=1).values).cpu()
            gflops = estimate_gflops(IMAGE_SIZE, k)
            for i, sample_id in enumerate(batch["id"]):
                f.write(json.dumps({
                    "id": sample_id,
                    "method": "clip_rendering",
                    "image_score": float(image_scores[i]),
                    "point_scores": point_scores[i].tolist(),
                    "gflops": float(gflops),
                }) + "\n")


if __name__ == "__main__":
    main()
