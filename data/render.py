"""Multi-view point-cloud renderer with point-pixel correspondence.

Follows the rendering protocol of the paper (Sec. 4.1): the cloud is rotated
about the X axis to K views at angles {-4pi/5, ..., 4pi/5} (K=9) and rendered
at 336x336. Points are drawn as shaded splats on a white background, like
Open3D's point renderer with lighting on: normals are estimated from the
k nearest neighbours and oriented towards the camera, and every splat is lit by
a directional light (ambient + diffuse + specular). The splat radius adapts to
the sampling density of the cloud so the rendered surface has no holes.

For every view the renderer also returns:

* ``uvz``        (K, N, 3): pixel coordinates (u, v) and depth of every point;
* ``visibility`` (K, N):    1 if the point is on the front-most surface at its
  pixel (z-buffer test with a small tolerance), else 0;
* ``owner``      (K, H, W): index of the point that owns each pixel (-1 =
  background), so point-wise labels can be rendered into 2D masks.

Settings come from ``RenderConfig`` (defaults overridden by the ``render``
entry of ``data/profile.json``).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

import numpy as np

from data.profile import PROFILE


@dataclass(frozen=True)
class RenderConfig:
    views: int = 9
    image_size: int = 336
    span: float = 2.35          # world units covered by the image width
    splat_radius: float = 4.5   # pixels (used when splat_scale <= 0)
    splat_scale: float = 0.0    # > 0: radius = splat_scale x mean 3-NN spacing of the cloud
    normal_k: int = 12
    depth_tol: float = 0.04     # world units, z-buffer visibility tolerance (+ half the splat radius when adaptive)
    background: float = 1.0
    base_color: float = 0.72
    shading: str = "lambert_abs"  # "lambert_abs" | "phong"

    def key(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return f"v{self.views}_s{self.image_size}_" + hashlib.sha1(blob).hexdigest()[:12]


def default_render_config() -> RenderConfig:
    return RenderConfig(**PROFILE.get("render", {}))


def view_angles(views: int) -> np.ndarray:
    if views == 1:
        return np.zeros(1, dtype=np.float64)
    return np.linspace(-0.8 * math.pi, 0.8 * math.pi, views)


def rotation_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def estimate_normals(points: np.ndarray, k: int) -> np.ndarray:
    from scipy.spatial import cKDTree

    _, idx = cKDTree(points).query(points, k=k)
    nb = points[idx] - points[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vecs = np.linalg.eigh(cov)
    return vecs[:, :, 0]


def splat_radius_px(points: np.ndarray, cfg: RenderConfig) -> float:
    if cfg.splat_scale <= 0:
        return float(cfg.splat_radius)
    from scipy.spatial import cKDTree

    d, _ = cKDTree(points).query(points, k=4)
    spacing = float(d[:, 1:].mean())
    return float(np.clip(cfg.splat_scale * spacing * (cfg.image_size - 1) / cfg.span, 2.0, 12.0))


def _disc_offsets(radius: float) -> np.ndarray:
    r = int(math.ceil(radius))
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    keep = dx ** 2 + dy ** 2 <= radius ** 2
    return np.stack([dx[keep], dy[keep]], axis=1)


_LIGHT = np.array([-0.5, 0.55, -0.67])
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)
_HALF = _LIGHT + np.array([0.0, 0.0, -1.0])
_HALF = _HALF / np.linalg.norm(_HALF)


def _shade(nr: np.ndarray, cfg: RenderConfig) -> np.ndarray:
    """Gray value of every point in the current view (normals already rotated)."""
    if cfg.shading == "phong":
        n = np.where(nr[:, 2:3] > 0, -nr, nr)  # face the camera (it looks along +z)
        diff = np.clip(n @ _LIGHT, 0.0, 1.0)
        spec = np.clip(n @ _HALF, 0.0, 1.0) ** 20
        shade = np.clip(0.18 + 0.64 * diff + 0.25 * spec, 0.0, 1.0)
        return 0.06 + 0.86 * shade
    light = np.array([0.35, 0.45, -1.0])
    light /= np.linalg.norm(light)
    shade = 0.22 + 0.78 * np.abs(nr @ light)
    return cfg.base_color * shade + (1 - cfg.base_color) * 0.35


def render_views(points: np.ndarray, cfg: RenderConfig | None = None):
    """Render ``points`` (N, 3) into ``cfg.views`` gray images.

    Returns images (K, S, S) float32 in [0, 1], uvz (K, N, 3) float32,
    visibility (K, N) uint8 and owner (K, S, S) int32.
    """
    cfg = cfg or default_render_config()
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    S = cfg.image_size
    normals = estimate_normals(pts, cfg.normal_k)
    radius = splat_radius_px(pts, cfg)
    offsets = _disc_offsets(radius)
    tol = cfg.depth_tol + (0.5 * radius * cfg.span / (S - 1) if cfg.splat_scale > 0 else 0.0)
    images = np.full((cfg.views, S, S), cfg.background, dtype=np.float32)
    owner_all = np.full((cfg.views, S, S), -1, dtype=np.int32)
    uvz = np.zeros((cfg.views, n, 3), dtype=np.float32)
    visibility = np.zeros((cfg.views, n), dtype=np.uint8)
    for k, angle in enumerate(view_angles(cfg.views)):
        rot = rotation_x(float(angle))
        p = pts @ rot.T
        nr = normals @ rot.T
        u = (p[:, 0] / cfg.span + 0.5) * (S - 1)
        v = (0.5 - p[:, 1] / cfg.span) * (S - 1)
        z = p[:, 2]  # camera at z = -inf looking towards +z
        uvz[k, :, 0], uvz[k, :, 1], uvz[k, :, 2] = u, v, z
        ui = np.rint(u).astype(np.int64)
        vi = np.rint(v).astype(np.int64)
        su = (ui[:, None] + offsets[None, :, 0]).ravel()
        sv = (vi[:, None] + offsets[None, :, 1]).ravel()
        sid = np.repeat(np.arange(n), len(offsets))
        sz = np.repeat(z, len(offsets))
        ok = (su >= 0) & (su < S) & (sv >= 0) & (sv < S)
        su, sv, sid, sz = su[ok], sv[ok], sid[ok], sz[ok]
        pix = sv * S + su
        order = np.lexsort((sz, pix))
        pix_sorted = pix[order]
        first = np.ones(len(order), dtype=bool)
        first[1:] = pix_sorted[1:] != pix_sorted[:-1]
        win = order[first]
        owner = np.full(S * S, -1, dtype=np.int64)
        zbuf = np.full(S * S, np.inf)
        owner[pix[win]] = sid[win]
        zbuf[pix[win]] = sz[win]
        color = _shade(nr, cfg)
        img = np.full(S * S, cfg.background, dtype=np.float64)
        has = owner >= 0
        img[has] = color[owner[has]]
        images[k] = img.reshape(S, S)
        owner_all[k] = owner.reshape(S, S)
        own_pix = np.clip(vi, 0, S - 1) * S + np.clip(ui, 0, S - 1)
        visibility[k] = (z - zbuf[own_pix] <= tol).astype(np.uint8)
    return images, uvz, visibility, owner_all


def labels_to_masks(owner: np.ndarray, point_labels: np.ndarray) -> np.ndarray:
    """Render point-wise binary labels into per-view pixel masks via the owner map."""
    lab = (np.asarray(point_labels) > 0).astype(np.uint8)
    masks = np.zeros(owner.shape, dtype=np.uint8)
    has = owner >= 0
    masks[has] = lab[owner[has]]
    return masks
