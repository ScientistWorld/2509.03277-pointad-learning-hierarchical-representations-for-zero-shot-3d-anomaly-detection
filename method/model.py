"""PointAD / PointAD+ (zero-shot 3D anomaly detection with CLIP).

Implements the paper's computation:

* frozen CLIP ViT-L/14@336 vision and text encoders; the local (patch) features
  use the AnomalyCLIP-style DPAM refinement ("V-V" attention path in the last
  19 blocks, no FFN, then ``ln_post`` and the visual projection), as the paper
  states it follows [16] to improve local visual semantics without changing
  CLIP's parameters;
* object-agnostic learnable prompts: rendering prompts
  ``[V]x12 object`` / ``[W]x12 damaged object`` and geometry prompts
  ``[V]x12 point cloud`` / ``[W]x12 damaged point cloud``;
* rendering layer (PointAD): pixel anomaly maps Seg(g^r, f^m) upsampled
  bilinearly to the rendering size (Eq. 9), projected back to points through
  the point-pixel correspondence and averaged over the views in which a point
  is visible (Eq. 10); hybrid loss = 3D global MIL CE (Eq. 6) + 3D local Dice
  (Eq. 11) + per-view 2D global CE (Eq. 12) + 2D local focal + Dice (Eq. 13);
* geometry layer (PointAD+): explicit point features = mean of the point's
  pixel features over its visible views (Eq. 3), G-aggregation with k=10
  Euclidean neighbours, Gaussian kernel sigma=1, alpha=0.5 (Eqs. 4-5), geometry
  segmentation (Eqs. 15-16) and Dice loss (Eq. 17); cross-hierarchy symmetric
  contrastive alignment of the prompts (Eq. 18);
* inference: A^m = G_sigma(0.5 S_a + 0.5 T_a) (PointAD: G_sigma(S_a)),
  A^s = 0.5 * mean_k P(g, f^(k)) + 0.5 * max(A^m).

The vision encoder is frozen and only text-side prompts are learned, so the
visual features of each training cloud are computed once per training run and
reused in every epoch (identical math, far less compute).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    prompt_len: int = 12
    neighbors: int = 10
    alpha: float = 0.5
    sigma: float = 1.0
    image_size: int = 336
    temperature: float = 0.07
    local_mode: str = "vv"          # "vv" (DPAM, paper), "plain" (ln_post+proj), "raw" (proj only)
    vv_layers: int = 19             # AnomalyCLIP DPAM_layer=20 -> last 19 blocks
    feature_layers: tuple = (24,)   # vision blocks whose patch tokens form the local features (fused by averaging)
    smooth_k: int = 16              # G_sigma: neighbours used by the point-level Gaussian filter
    smooth_scale: float = 2.0       # G_sigma bandwidth in units of the mean nearest-neighbour spacing
    clip_model_path: str = "data/downloads/clip-vit-large-patch14-336"

    def to_dict(self) -> dict:
        return asdict(self)


class FrozenCLIPBackbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        from transformers import CLIPModel, CLIPTokenizer

        path = Path(cfg.clip_model_path)
        if not path.exists():
            raise FileNotFoundError(f"missing CLIP weights at {path}; run scripts/download.sh first")
        self.cfg = cfg
        self.model = CLIPModel.from_pretrained(str(path), local_files_only=True, attn_implementation="eager")
        self.tokenizer = CLIPTokenizer.from_pretrained(str(path), local_files_only=True)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))
        self._token_cache: dict[str, torch.Tensor] = {}

    @property
    def text_hidden_dim(self) -> int:
        return int(self.model.config.text_config.hidden_size)

    @torch.no_grad()
    def encode_image(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """images (B,3,S,S) in [0,1] -> global (B,D) and local (B,D,h,w), both L2-normalised."""
        vm = self.model.vision_model
        x = (images - self.mean.to(images)) / self.std.to(images)
        x = vm.pre_layrnorm(vm.embeddings(x))
        layers = vm.encoder.layers
        start = len(layers) - self.cfg.vv_layers if self.cfg.local_mode == "vv" else len(layers)
        if self.cfg.local_mode not in ("vv", "plain", "raw"):
            raise ValueError(self.cfg.local_mode)
        proj = self.model.visual_projection
        wanted = sorted({int(l) for l in self.cfg.feature_layers})
        picked = {}
        x_vv = None
        for i, layer in enumerate(layers):
            if i >= start:
                attn = layer.self_attn
                h = layer.layer_norm1(x)
                bsz, tlen, dim = h.shape
                v = attn.v_proj(h).view(bsz, tlen, attn.num_heads, attn.head_dim).transpose(1, 2)
                w = torch.softmax(torch.matmul(v, v.transpose(-2, -1)) * attn.scale, dim=-1)
                vv = attn.out_proj(torch.matmul(w, v).transpose(1, 2).reshape(bsz, tlen, dim))
                x_vv = (x if x_vv is None else x_vv) + vv  # V-V path: no FFN
            x = layer(x, None, None)[0]                    # original path, unchanged
            if i + 1 in wanted:
                src = x_vv if (self.cfg.local_mode == "vv" and x_vv is not None) else x
                tok = proj(src[:, 1:]) if self.cfg.local_mode == "raw" else proj(vm.post_layernorm(src[:, 1:]))
                picked[i + 1] = tok
        global_feat = proj(vm.post_layernorm(x[:, 0]))
        if len(wanted) == 1:
            tokens = picked[wanted[0]]
        else:
            tokens = torch.stack([F.normalize(picked[l], dim=-1) for l in wanted]).mean(0)
        side = int(round(tokens.shape[1] ** 0.5))
        local = tokens.reshape(images.shape[0], side, side, -1).permute(0, 3, 1, 2)
        return F.normalize(global_feat, dim=-1), F.normalize(local, dim=1)

    def encode_prompt(self, context: torch.Tensor, phrase: str) -> torch.Tensor:
        from transformers.modeling_attn_mask_utils import _create_4d_causal_attention_mask

        if phrase not in self._token_cache:
            self._token_cache[phrase] = self.tokenizer(phrase, padding=False, return_tensors="pt").input_ids
        ids = self._token_cache[phrase].to(context.device)
        tok = self.model.text_model.embeddings.token_embedding
        inputs = torch.cat([tok(ids[:, :1]), context.unsqueeze(0), tok(ids[:, 1:])], dim=1)
        seq_len = inputs.shape[1]
        pos = self.model.text_model.embeddings.position_embedding(torch.arange(seq_len, device=context.device)[None])
        hidden = inputs + pos
        causal = _create_4d_causal_attention_mask((1, seq_len), hidden.dtype, device=context.device)
        enc = self.model.text_model.encoder(inputs_embeds=hidden, attention_mask=None, causal_attention_mask=causal, return_dict=True)
        last = self.model.text_model.final_layer_norm(enc.last_hidden_state)
        text = self.model.text_projection(last[:, -1])  # EOS token is last
        return F.normalize(text.squeeze(0), dim=-1)


class HierarchicalPrompts(nn.Module):
    def __init__(self, cfg: ModelConfig, hidden: int):
        super().__init__()
        self.render_normal = nn.Parameter(torch.randn(cfg.prompt_len, hidden) * 0.02)
        self.render_abnormal = nn.Parameter(torch.randn(cfg.prompt_len, hidden) * 0.02)
        self.geo_normal = nn.Parameter(torch.randn(cfg.prompt_len, hidden) * 0.02)
        self.geo_abnormal = nn.Parameter(torch.randn(cfg.prompt_len, hidden) * 0.02)


# ---------------------------------------------------------------- helpers


def pixel_coords(uvz: torch.Tensor, image_size: int) -> torch.Tensor:
    """(B,K,N,3) -> integer pixel coordinates (B,K,N,2) as (u, v)."""
    return uvz[..., :2].round().long().clamp(0, image_size - 1)


_INTERP: dict[tuple[int, int, str], torch.Tensor] = {}


def interp_matrix(out_size: int, in_size: int, device) -> torch.Tensor:
    """(out, in) matrix M with M @ x == 1D linear upsampling (align_corners=False).

    Bilinear upsampling is separable, so Up(P) = M P M^T; writing it as matmuls keeps
    the backward pass deterministic on GPU."""
    key = (out_size, in_size, str(device))
    if key not in _INTERP:
        eye = torch.eye(in_size, dtype=torch.float64)[:, None, :]
        m = F.interpolate(eye, size=out_size, mode="linear", align_corners=False)[:, 0, :].T
        _INTERP[key] = m.float().to(device)
    return _INTERP[key]


def visible_mean(values: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
    """values (B,K,N,C), vis (B,K,N) -> mean over the views where the point is visible (B,N,C).

    Points visible in no view fall back to the plain mean over all views."""
    w = vis.to(values.dtype)
    cnt = w.sum(dim=1, keepdim=True)
    w = torch.where(cnt > 0, w, torch.ones_like(w))
    return (values * w[..., None]).sum(dim=1) / w.sum(dim=1)[..., None]


def knn(points: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    d = torch.cdist(points, points)
    dk, idx = d.topk(k, dim=-1, largest=False)
    return dk, idx


def gather_neighbors(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x (B,N,C), idx (B,N,k) -> (B,N,k,C)."""
    b, n, k = idx.shape
    flat = idx.reshape(b, n * k, 1).expand(-1, -1, x.shape[-1])
    return torch.gather(x, 1, flat).reshape(b, n, k, x.shape[-1])


def gaussian_point_filter(scores: torch.Tensor, points: torch.Tensor, k: int, scale: float) -> torch.Tensor:
    """G_sigma on an unorganised cloud: Gaussian-weighted mean over the k nearest neighbours."""
    dk, idx = knn(points, k)
    spacing = dk[..., 1].mean(dim=1, keepdim=True).clamp_min(1e-6)  # (B,1)
    sig = scale * spacing
    w = torch.exp(-(dk ** 2) / (2 * sig[..., None] ** 2))
    w = w / w.sum(dim=-1, keepdim=True)
    return (gather_neighbors(scores[..., None], idx)[..., 0] * w).sum(dim=-1)


def dice_loss(prob: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    p = prob.reshape(prob.shape[0], -1)
    t = target.reshape(target.shape[0], -1)
    d = (2 * (p * t).sum(1) + smooth) / (p.sum(1) + t.sum(1) + smooth)
    return 1 - d.mean()


def focal_loss(prob2: torch.Tensor, target: torch.Tensor, gamma: float = 2.0, smooth: float = 1e-5) -> torch.Tensor:
    """prob2 (M,2,H,W) probabilities, target (M,H,W) in {0,1}."""
    pt = torch.where(target > 0.5, prob2[:, 1], prob2[:, 0]).clamp(smooth, 1.0) + smooth
    return (-(1 - pt).clamp_min(0) ** gamma * pt.log()).mean()


class PointADPlus(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None, pointad_only: bool = False):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.pointad_only = pointad_only
        self.clip = FrozenCLIPBackbone(self.cfg)
        self.prompts = HierarchicalPrompts(self.cfg, self.clip.text_hidden_dim)
        if pointad_only:
            self.prompts.geo_normal.requires_grad_(False)
            self.prompts.geo_abnormal.requires_grad_(False)

    # ----------------------------------------------------------- text side
    def render_text(self) -> torch.Tensor:
        return torch.stack([
            self.clip.encode_prompt(self.prompts.render_normal, "object"),
            self.clip.encode_prompt(self.prompts.render_abnormal, "damaged object"),
        ])

    def geo_text(self) -> torch.Tensor:
        return torch.stack([
            self.clip.encode_prompt(self.prompts.geo_normal, "point cloud"),
            self.clip.encode_prompt(self.prompts.geo_abnormal, "damaged point cloud"),
        ])

    # ---------------------------------------------------------- image side
    @torch.no_grad()
    def visual_features(self, batch: dict[str, torch.Tensor], chunk: int = 18) -> dict[str, torch.Tensor]:
        """Frozen (prompt-independent) features of a batch of clouds."""
        images = batch["images"]
        b, k, c, s, _ = images.shape
        flat = images.reshape(b * k, c, s, s)
        gl, lo = [], []
        for i in range(0, flat.shape[0], chunk):
            g, l = self.clip.encode_image(flat[i:i + chunk])
            gl.append(g)
            lo.append(l)
        global_feat = torch.cat(gl).reshape(b, k, -1)
        local = torch.cat(lo)
        local = local.reshape(b, k, *local.shape[1:])
        feats = {
            "global": global_feat,
            "local": local,
            "uv": pixel_coords(batch["uvz"], self.cfg.image_size),
            "vis": batch["visibility"],
            "points": batch["points"],
        }
        if not self.pointad_only:
            feats["explicit"] = self.explicit_features(local, batch["uvz"], batch["visibility"], batch["points"])
        return feats

    def explicit_features(self, local, uvz, vis, points) -> torch.Tensor:
        b, k, d, h, w = local.shape
        s = self.cfg.image_size
        gx = (uvz[..., 0] + 0.5) / s * 2 - 1
        gy = (uvz[..., 1] + 0.5) / s * 2 - 1
        grid = torch.stack([gx, gy], dim=-1).reshape(b * k, 1, -1, 2).to(local.dtype)
        out = []
        for bi in range(b):  # per cloud to bound memory
            sampled = F.grid_sample(local[bi], grid[bi * k:(bi + 1) * k], mode="bilinear", align_corners=False)
            per_view = sampled[:, :, 0].permute(0, 2, 1)[None]          # (1,K,N,D)
            q = visible_mean(per_view, vis[bi:bi + 1])                   # Eq. 3, mean aggregation
            out.append(self.g_aggregate(q, points[bi:bi + 1]))           # Eqs. 4-5
        return torch.cat(out)

    def g_aggregate(self, q: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        kk = min(self.cfg.neighbors, q.shape[1] - 1)
        dk, idx = knn(points, kk + 1)
        dk, idx = dk[..., 1:], idx[..., 1:]
        w = torch.exp(-(dk ** 2) / (2 * self.cfg.sigma ** 2))
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-8)
        smooth = (gather_neighbors(q, idx) * w[..., None]).sum(dim=2)
        return self.cfg.alpha * smooth + (1 - self.cfg.alpha) * q

    # ------------------------------------------------------------- scoring
    def head(self, feats: dict[str, torch.Tensor], render_text: torch.Tensor, geo_text: torch.Tensor | None,
             need_full_maps: bool = False):
        t = self.cfg.temperature
        local = feats["local"].float()
        b, k, d, h, w = local.shape
        s = self.cfg.image_size
        logits = torch.einsum("bkdhw,cd->bkchw", local, render_text) / t
        prob = logits.softmax(dim=2)
        my = interp_matrix(s, h, local.device)
        mx = my if w == h else interp_matrix(s, w, local.device)
        out = {}
        if need_full_maps:
            out["pixel_prob"] = torch.einsum("si,bkcij,tj->bkcst", my, prob, mx)   # S^2d = Up(Seg) (Eq. 9)
        uv = feats["uv"]
        wy, wx = my[uv[..., 1]], mx[uv[..., 0]]                          # rows of Up at each point's pixel
        per_point = (torch.einsum("bkni,bkcij->bkncj", wy, prob) * wx[:, :, :, None, :]).sum(-1)
        implicit = visible_mean(per_point, feats["vis"])                 # S^3d (Eq. 10), (B,N,2)
        view_logits = torch.einsum("bkd,cd->bkc", feats["global"].float(), render_text) / t
        out.update({"implicit": implicit, "view_logits": view_logits})
        if geo_text is not None and "explicit" in feats:
            out["explicit"] = (torch.einsum("bnd,cd->bnc", F.normalize(feats["explicit"].float(), dim=-1), geo_text) / t).softmax(-1)
        return out

    def predict(self, feats: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            rt = self.render_text()
            gt = None if self.pointad_only else self.geo_text()
            out = self.head(feats, rt, gt)
            raw = out["implicit"][..., 1]
            if not self.pointad_only:
                raw = 0.5 * raw + 0.5 * out["explicit"][..., 1]
            amap = gaussian_point_filter(raw, feats["points"].float(), self.cfg.smooth_k, self.cfg.smooth_scale)
            glob = out["view_logits"].softmax(-1)[..., 1].mean(dim=1)
            image_score = 0.5 * glob + 0.5 * amap.max(dim=1).values
        return amap, image_score

    def loss(self, feats: dict[str, torch.Tensor], y_img: torch.Tensor, y_pts: torch.Tensor, masks: torch.Tensor):
        rt = self.render_text()
        gt = None if self.pointad_only else self.geo_text()
        out = self.head(feats, rt, gt, need_full_maps=True)
        b, k, _ = out["view_logits"].shape
        y_view = masks.flatten(2).amax(dim=2).long()                     # max(y^(k)) per view
        l2g = F.cross_entropy(out["view_logits"].reshape(b * k, 2), y_view.reshape(-1))            # Eq. 12
        l3g = F.nll_loss(out["view_logits"].softmax(-1).mean(1).clamp_min(1e-8).log(), y_img)     # Eq. 6
        l3l = dice_loss(out["implicit"][..., 1], y_pts) + dice_loss(out["implicit"][..., 0], 1 - y_pts)  # Eq. 11
        up = out["pixel_prob"].reshape(b * k, 2, *out["pixel_prob"].shape[-2:])
        m = masks.reshape(b * k, *masks.shape[-2:]).float()
        l2l = focal_loss(up, m) + dice_loss(up[:, 1], m) + dice_loss(up[:, 0], 1 - m)            # Eq. 13
        total = l3g + l3l + l2g + l2l                                                              # Eq. 14
        parts = {"global_3d": l3g.item(), "local_3d": l3l.item(), "global_2d": l2g.item(), "local_2d": l2l.item()}
        if not self.pointad_only:
            ex = out["explicit"]
            lgeo = dice_loss(ex[..., 1], y_pts) + dice_loss(ex[..., 0], 1 - y_pts)                # Eq. 17
            ga, gn, ra, rn = gt[1], gt[0], rt[1], rt[0]
            cos = lambda a, b: F.cosine_similarity(a, b, dim=0)
            aa, an, na, nn_ = cos(ga, ra).exp(), cos(ga, rn).exp(), cos(gn, ra).exp(), cos(gn, rn).exp()
            lc = (-(aa / (aa + an)).log() - (nn_ / (na + nn_)).log()
                  - (aa / (aa + na)).log() - (nn_ / (an + nn_)).log())                            # Eq. 18
            total = total + lgeo + lc                                                              # Eq. 19
            parts.update({"geo": lgeo.item(), "contrast": lc.item()})
        parts["loss"] = total.item()
        return total, parts


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
