"""Scaled PointAD/PointAD+ models.

The paper's core computation is preserved here: frozen CLIP image/text
encoders, learnable normal/abnormal prompts, multi-view point-pixel
correspondence, implicit point aggregation, geometry-aware G-aggregation, and
cross-hierarchy alignment. The public benchmark scale is reduced, but the
feature source is still CLIP rather than a trained substitute.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    embed_dim: int = 768
    prompt_len: int = 12
    neighbors: int = 10
    alpha: float = 0.5
    sigma: float = 1.0
    image_size: int = 224
    clip_model_path: str = "data/downloads/clip-vit-large-patch14"


def estimate_gflops(variant: str, image_size: int = 224, views: int = 5) -> float:
    """Scale Table 5 GFLOPs by rendered-view count and image area.

    The paper reports GFLOPs for 9 views at 336x336. This keeps the constraint
    metric machine-independent while reflecting the reduced reproduction scale.
    """
    table5 = {
        "clip_rendering": 1057.36,
        "pointad": 1656.34,
        "pointad_plus": 1658.34,
    }
    return table5[variant] * (views / 9.0) * ((image_size / 336.0) ** 2)


class FrozenCLIPBackbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        try:
            from transformers import CLIPModel, CLIPTokenizer
        except ImportError as exc:  # pragma: no cover - caught in container setup smoke tests.
            raise ImportError("PointAD+ CLIP mode requires transformers; install via environment/setup.sh") from exc
        model_path = Path(cfg.clip_model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"missing CLIP weights at {model_path}; run scripts/download.sh before compute jobs")
        self.model = CLIPModel.from_pretrained(str(model_path), local_files_only=True)
        self.tokenizer = CLIPTokenizer.from_pretrained(str(model_path), local_files_only=True)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

    @property
    def embed_dim(self) -> int:
        return int(self.model.config.projection_dim)

    @property
    def text_hidden_dim(self) -> int:
        return int(self.model.config.text_config.hidden_size)

    # Red-team "better" variant: the paper (Sec. 4, implementation details) says
    # it follows AnomalyCLIP [16] to "improve the local visual semantics of the
    # vision encoder of CLIP without modifying its parameters", i.e. a parallel
    # V-V attention path (DPAM / CLIP-Surgery style) in the last 19 blocks whose
    # patch tokens are passed through ln_post and the visual projection. The
    # packaged reproduction instead projects raw last-layer patch tokens (no
    # ln_post, no V-V path). Only this function differs from method/model.py.
    vv_layers: int = 19

    def encode_image(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pixel_values = (images - self.mean.to(images.device, images.dtype)) / self.std.to(images.device, images.dtype)
        with torch.no_grad():
            vm = self.model.vision_model
            x = vm.pre_layrnorm(vm.embeddings(pixel_values))
            layers = vm.encoder.layers
            start = len(layers) - self.vv_layers
            x_vv = None
            for i, layer in enumerate(layers):
                if i >= start:
                    attn = layer.self_attn
                    h = layer.layer_norm1(x)
                    bsz, tlen, dim = h.shape
                    v = attn.v_proj(h).view(bsz, tlen, attn.num_heads, attn.head_dim).transpose(1, 2)
                    w = torch.softmax(torch.matmul(v, v.transpose(-2, -1)) * attn.scale, dim=-1)
                    vv = torch.matmul(w, v).transpose(1, 2).reshape(bsz, tlen, dim)
                    vv = attn.out_proj(vv)
                    x_vv = (x if x_vv is None else x_vv) + vv  # new path: no FFN
                x = layer(x, None, None)[0]  # original path, unchanged
            pooled = vm.post_layernorm(x[:, 0])
            tokens = vm.post_layernorm(x_vv[:, 1:])
            global_feat = self.model.visual_projection(pooled)
            local = self.model.visual_projection(tokens)
        side = int(tokens.shape[1] ** 0.5)
        local = local.reshape(images.shape[0], side, side, self.embed_dim).permute(0, 3, 1, 2)
        return F.normalize(global_feat, dim=-1), F.normalize(local, dim=1)

    def encode_prompt(self, context: torch.Tensor, phrase: str) -> torch.Tensor:
        tokenized = self.tokenizer(phrase, padding=False, return_tensors="pt")
        ids = tokenized.input_ids.to(context.device)
        suffix_ids = ids[:, 1:]
        tok = self.model.text_model.embeddings.token_embedding
        bos = tok(ids[:, :1])
        suffix = tok(suffix_ids)
        inputs = torch.cat([bos, context.unsqueeze(0), suffix], dim=1)
        seq_len = inputs.shape[1]
        pos_ids = torch.arange(seq_len, device=context.device).unsqueeze(0)
        pos = self.model.text_model.embeddings.position_embedding(pos_ids)
        hidden = inputs + pos
        attention_mask = torch.ones((1, seq_len), dtype=torch.long, device=context.device)
        from transformers.modeling_attn_mask_utils import _create_4d_causal_attention_mask
        causal = _create_4d_causal_attention_mask((1, seq_len), hidden.dtype, device=context.device)
        enc = self.model.text_model.encoder(
            inputs_embeds=hidden,
            attention_mask=None,
            causal_attention_mask=causal,
            return_dict=True,
        )
        last = self.model.text_model.final_layer_norm(enc.last_hidden_state)
        eos_index = attention_mask.sum(dim=-1) - 1
        pooled = last[torch.arange(last.shape[0], device=context.device), eos_index]
        text = self.model.text_projection(pooled)
        return F.normalize(text.squeeze(0), dim=-1)


class HierarchicalPrompts(nn.Module):
    def __init__(self, cfg: ModelConfig, clip: FrozenCLIPBackbone):
        super().__init__()
        self.clip = clip
        hidden = clip.text_hidden_dim
        self.render_normal = nn.Parameter(torch.randn(cfg.prompt_len, hidden) * 0.02)
        self.render_abnormal = nn.Parameter(torch.randn(cfg.prompt_len, hidden) * 0.02)
        self.geo_normal = nn.Parameter(torch.randn(cfg.prompt_len, hidden) * 0.02)
        self.geo_abnormal = nn.Parameter(torch.randn(cfg.prompt_len, hidden) * 0.02)

    def render_text(self) -> torch.Tensor:
        return torch.stack([
            self.clip.encode_prompt(self.render_normal, "object"),
            self.clip.encode_prompt(self.render_abnormal, "damaged object"),
        ])

    def geo_text(self) -> torch.Tensor:
        return torch.stack([
            self.clip.encode_prompt(self.geo_normal, "point cloud"),
            self.clip.encode_prompt(self.geo_abnormal, "damaged point cloud"),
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
        self.clip = FrozenCLIPBackbone(self.cfg)
        self.prompts = HierarchicalPrompts(self.cfg, self.clip)
        if self.pointad_only:
            self.prompts.geo_normal.requires_grad_(False)
            self.prompts.geo_abnormal.requires_grad_(False)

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

    def implicit_scores(self, local: torch.Tensor, uvz: torch.Tensor, render_text: torch.Tensor, visibility: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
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
            per_view = torch.stack(vals)
            if visibility is None:
                point_logits.append(per_view.mean(dim=0))
            else:
                weights = visibility[bi].to(per_view.device, per_view.dtype)
                point_logits.append((per_view * weights).sum(dim=0) / weights.sum(dim=0).clamp_min(1.0))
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
        global_feat, local = self.clip.encode_image(images.reshape(b * k, c, h, w))
        global_feat = global_feat.reshape(b, k, -1)
        local = local.reshape(b, k, local.shape[1], local.shape[2], local.shape[3])
        render_text = self.prompts.render_text()
        geo_text = self.prompts.geo_text()
        visibility = batch.get("visibility")
        implicit_score, pixel_logits = self.implicit_scores(local, batch["uvz"], render_text, visibility)
        per_view_feats = self.project_pixels_to_points(local, batch["uvz"])
        if visibility is None:
            implicit_feats = per_view_feats.mean(dim=1)
        else:
            weights = visibility.to(per_view_feats.device, per_view_feats.dtype)
            implicit_feats = (per_view_feats * weights[..., None]).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)[..., None]
        explicit_feats = self.g_aggregate(implicit_feats, batch["points"])
        geo_logits = similarity_logits(explicit_feats, geo_text)
        geo_score = geo_logits.softmax(dim=-1)[..., 1]
        if self.pointad_only:
            point_score = implicit_score
        else:
            point_score = 0.5 * implicit_score + 0.5 * geo_score
        view_global_logits = similarity_logits(global_feat.reshape(b * k, -1), render_text).reshape(b, k, 2)
        global_logits = view_global_logits.softmax(dim=-1).mean(dim=1)
        image_score = 0.5 * global_logits[:, 1] + 0.5 * point_score.max(dim=1).values
        return {
            "point_score": point_score,
            "implicit_score": implicit_score,
            "geo_score": geo_score,
            "image_score": image_score,
            "pixel_logits": pixel_logits,
            "global_logits": global_logits,
            "view_global_logits": view_global_logits,
            "render_text": render_text,
            "geo_text": geo_text,
        }

    def loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        out = self.forward(batch)
        y_img = batch["image_label"]
        y_pts = batch["point_labels"]
        y_pix = batch["view_masks"].long()
        b, k, _ = out["view_global_logits"].shape
        view_global_loss = F.cross_entropy(out["view_global_logits"].reshape(b * k, 2), y_img[:, None].expand(b, k).reshape(-1))
        mil_global_loss = F.nll_loss(out["global_logits"].clamp_min(1e-8).log(), y_img)
        implicit_loss = dice_loss(out["implicit_score"], y_pts) + dice_loss(1.0 - out["implicit_score"], 1.0 - y_pts)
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
        pixel_prob = out["pixel_logits"].softmax(dim=2)
        pixel_loss = (
            focal_loss(pix_logits, pix_target)
            + dice_loss(pixel_prob[:, :, 1], pix_target_grid)
            + dice_loss(pixel_prob[:, :, 0], 1.0 - pix_target_grid)
        )
        loss = mil_global_loss + implicit_loss + view_global_loss + pixel_loss
        geo_loss = torch.tensor(0.0, device=y_pts.device)
        contrast = torch.tensor(0.0, device=y_pts.device)
        if not self.pointad_only:
            geo_loss = dice_loss(out["geo_score"], y_pts) + dice_loss(1.0 - out["geo_score"], 1.0 - y_pts)
            rt, gt = out["render_text"], out["geo_text"]
            aa = torch.exp(F.cosine_similarity(gt[1], rt[1], dim=0))
            an = torch.exp(F.cosine_similarity(gt[1], rt[0], dim=0))
            nn = torch.exp(F.cosine_similarity(gt[0], rt[0], dim=0))
            na = torch.exp(F.cosine_similarity(gt[0], rt[1], dim=0))
            contrast = -torch.log(aa / (aa + an)) - torch.log(nn / (nn + na)) - torch.log(aa / (aa + na)) - torch.log(nn / (nn + an))
            loss = loss + geo_loss + contrast
        parts = {
            "loss": float(loss.detach().cpu()),
            "global_3d": float(mil_global_loss.detach().cpu()),
            "global_2d": float(view_global_loss.detach().cpu()),
            "implicit": float(implicit_loss.detach().cpu()),
            "pixel": float(pixel_loss.detach().cpu()),
            "geo": float(geo_loss.detach().cpu()),
            "contrast": float(contrast.detach().cpu()),
        }
        return loss, parts


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
