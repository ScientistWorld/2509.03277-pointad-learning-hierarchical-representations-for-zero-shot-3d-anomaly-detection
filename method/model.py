"""Scaled PointAD/PointAD+ models.

This implementation preserves the paper's computational structure: frozen
image/text encoders, learnable normal/abnormal prompts, multi-view rendering
correspondence, implicit point aggregation, geometry-aware G-aggregation, and
cross-hierarchy alignment. The encoders are smaller than CLIP ViT-L/14@336px
so the benchmark can run in the available budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    embed_dim: int = 96
    prompt_len: int = 12
    neighbors: int = 10
    alpha: float = 0.5
    sigma: float = 1.0
    image_size: int = 224


class FrozenImageEncoder(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, embed_dim, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 3, stride=2, padding=1),
        )
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        local = self.net(images)
        local = F.normalize(local, dim=1)
        global_feat = F.normalize(local.mean(dim=(2, 3)), dim=1)
        return global_feat, local


class HierarchicalPrompts(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.render_normal = nn.Parameter(torch.randn(cfg.prompt_len, cfg.embed_dim) * 0.02)
        self.render_abnormal = nn.Parameter(torch.randn(cfg.prompt_len, cfg.embed_dim) * 0.02)
        self.geo_normal = nn.Parameter(torch.randn(cfg.prompt_len, cfg.embed_dim) * 0.02)
        self.geo_abnormal = nn.Parameter(torch.randn(cfg.prompt_len, cfg.embed_dim) * 0.02)
        # Fixed token anchors approximate the paper's object-agnostic text words:
        # object, damaged object, point cloud, damaged point cloud.
        anchors = torch.randn(4, cfg.embed_dim)
        anchors = F.normalize(anchors, dim=1)
        self.register_buffer("anchors", anchors)

    def _encode(self, prompt: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        return F.normalize(prompt.mean(dim=0) + anchor, dim=0)

    def render_text(self) -> torch.Tensor:
        return torch.stack([
            self._encode(self.render_normal, self.anchors[0]),
            self._encode(self.render_abnormal, self.anchors[1]),
        ])

    def geo_text(self) -> torch.Tensor:
        return torch.stack([
            self._encode(self.geo_normal, self.anchors[2]),
            self._encode(self.geo_abnormal, self.anchors[3]),
        ])


def similarity_logits(features: torch.Tensor, text: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    return torch.matmul(F.normalize(features, dim=-1), F.normalize(text, dim=-1).T) / temperature


def dice_loss(prob: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = prob.reshape(prob.shape[0], -1)
    target = target.reshape(target.shape[0], -1)
    inter = (prob * target).sum(dim=1)
    denom = prob.sum(dim=1) + target.sum(dim=1)
    return (1 - (2 * inter + eps) / (denom + eps)).mean()


def focal_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    ce = F.cross_entropy(logits, target.long(), reduction="none")
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()


class PointADPlus(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None, pointad_only: bool = False):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.pointad_only = pointad_only
        self.image = FrozenImageEncoder(self.cfg.embed_dim)
        self.prompts = HierarchicalPrompts(self.cfg)

    def project_pixels_to_points(self, local: torch.Tensor, uvz: torch.Tensor) -> torch.Tensor:
        # local: (B,K,D,h,w), uvz: (B,K,N,3) in original image coordinates.
        b, k, d, h, w = local.shape
        u = (uvz[..., 0] / (self.cfg.image_size - 1) * (w - 1)).long().clamp(0, w - 1)
        v = (uvz[..., 1] / (self.cfg.image_size - 1) * (h - 1)).long().clamp(0, h - 1)
        feats = []
        for bi in range(b):
            per_view = []
            for ki in range(k):
                per_view.append(local[bi, ki, :, v[bi, ki], u[bi, ki]].T)
            feats.append(torch.stack(per_view))
        return torch.stack(feats)  # (B,K,N,D)

    def implicit_scores(self, local: torch.Tensor, uvz: torch.Tensor, render_text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, k, d, h, w = local.shape
        pixels = local.permute(0, 1, 3, 4, 2).reshape(b * k * h * w, d)
        logits = similarity_logits(pixels, render_text).reshape(b, k, h, w, 2)
        prob = logits.softmax(dim=-1)[..., 1]
        point_logits = []
        u = (uvz[..., 0] / (self.cfg.image_size - 1) * (w - 1)).long().clamp(0, w - 1)
        v = (uvz[..., 1] / (self.cfg.image_size - 1) * (h - 1)).long().clamp(0, h - 1)
        for bi in range(b):
            vals = []
            for ki in range(k):
                vals.append(prob[bi, ki, v[bi, ki], u[bi, ki]])
            point_logits.append(torch.stack(vals).mean(dim=0))
        return torch.stack(point_logits), logits.permute(0, 1, 4, 2, 3)

    def g_aggregate(self, point_feats: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        b, n, d = point_feats.shape
        kk = min(self.cfg.neighbors, n - 1)
        dist = torch.cdist(points, points)
        idx = dist.topk(kk + 1, largest=False).indices[..., 1:]
        gathered = torch.gather(point_feats[:, None].expand(b, n, n, d), 2, idx[..., None].expand(b, n, kk, d))
        dsel = torch.gather(dist, 2, idx)
        weights = torch.exp(-(dsel ** 2) / (2 * self.cfg.sigma ** 2))
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)
        smooth = (gathered * weights[..., None]).sum(dim=2)
        return self.cfg.alpha * smooth + (1 - self.cfg.alpha) * point_feats

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        images = batch["images"]
        b, k, c, h, w = images.shape
        global_feat, local = self.image(images.reshape(b * k, c, h, w))
        global_feat = global_feat.reshape(b, k, -1)
        local = local.reshape(b, k, local.shape[1], local.shape[2], local.shape[3])
        render_text = self.prompts.render_text()
        geo_text = self.prompts.geo_text()
        implicit_score, pixel_logits = self.implicit_scores(local, batch["uvz"], render_text)
        implicit_feats = self.project_pixels_to_points(local, batch["uvz"]).mean(dim=1)
        explicit_feats = self.g_aggregate(implicit_feats, batch["points"])
        geo_logits = similarity_logits(explicit_feats, geo_text)
        geo_score = geo_logits.softmax(dim=-1)[..., 1]
        if self.pointad_only:
            point_score = implicit_score
        else:
            point_score = 0.5 * implicit_score + 0.5 * geo_score
        global_logits = similarity_logits(global_feat.reshape(b * k, -1), render_text).reshape(b, k, 2).softmax(dim=-1).mean(dim=1)
        image_score = 0.5 * global_logits[:, 1] + 0.5 * point_score.max(dim=1).values
        return {
            "point_score": point_score,
            "implicit_score": implicit_score,
            "geo_score": geo_score,
            "image_score": image_score,
            "pixel_logits": pixel_logits,
            "global_logits": global_logits,
            "render_text": render_text,
            "geo_text": geo_text,
        }

    def loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        out = self.forward(batch)
        y_img = batch["image_label"]
        y_pts = batch["point_labels"]
        y_pix = batch["view_masks"].long()
        global_loss = F.cross_entropy(out["global_logits"], y_img)
        implicit_loss = dice_loss(out["implicit_score"], y_pts)
        # The paper computes local CLIP similarities in the compact visual
        # feature grid and compares them to resized masks. The procedural
        # renderer stores masks at image resolution, so align them here.
        _, _, _, ph, pw = out["pixel_logits"].shape
        pix_target_grid = F.interpolate(
            y_pix.float().reshape(-1, 1, y_pix.shape[-2], y_pix.shape[-1]),
            size=(ph, pw),
            mode="nearest",
        ).reshape(y_pix.shape[0], y_pix.shape[1], ph, pw)
        pix_logits = out["pixel_logits"].permute(0, 1, 3, 4, 2).reshape(-1, 2)
        pix_target = pix_target_grid.reshape(-1)
        pixel_loss = focal_loss(pix_logits, pix_target) + dice_loss(out["pixel_logits"][:, :, 1], pix_target_grid)
        loss = global_loss + implicit_loss + pixel_loss
        geo_loss = torch.tensor(0.0, device=y_pts.device)
        contrast = torch.tensor(0.0, device=y_pts.device)
        if not self.pointad_only:
            geo_loss = dice_loss(out["geo_score"], y_pts)
            rt, gt = out["render_text"], out["geo_text"]
            aa = torch.exp(F.cosine_similarity(gt[1], rt[1], dim=0))
            an = torch.exp(F.cosine_similarity(gt[1], rt[0], dim=0))
            nn = torch.exp(F.cosine_similarity(gt[0], rt[0], dim=0))
            na = torch.exp(F.cosine_similarity(gt[0], rt[1], dim=0))
            contrast = -torch.log(aa / (aa + an)) - torch.log(nn / (nn + na)) - torch.log(aa / (aa + na)) - torch.log(nn / (nn + an))
            loss = loss + geo_loss + contrast
        parts = {
            "loss": float(loss.detach().cpu()),
            "global": float(global_loss.detach().cpu()),
            "implicit": float(implicit_loss.detach().cpu()),
            "pixel": float(pixel_loss.detach().cpu()),
            "geo": float(geo_loss.detach().cpu()),
            "contrast": float(contrast.detach().cpu()),
        }
        return loss, parts


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
