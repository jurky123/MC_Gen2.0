"""Grid-locked 16x16 RGBA <-> 512x512 RGB codec for FLUX.2-klein pixel art training and inference.

Design:
- Each native 16x16 pixel is rendered as an exact (S x S) flat block (S=32 at 512x512),
  isolating the inner core [S//4 : 3*S//4] from VAE block-boundary ringing.
- Transparent background uses pure chroma-key magenta (255, 0, 255), audited across
  all 3,969 HDRepair v5+v3 items (<0.004% foreground pixels within L2 < 30).
- Extraction computes per-cell inner-core channel medians and removes background via
  4-connected border flood-fill (tolerant) + strict interior hole removal.
"""
from collections import deque
import math
from pathlib import Path
import random
import re
import numpy as np
from PIL import Image, ImageFont

DEFAULT_KEY_RGB = (255, 0, 255)
DEFAULT_CANVAS_SIZE = 512
DEFAULT_TRIGGER = "mc16 pixel art item icon, solid magenta background"

# Directional cues where horizontal flip without rewriting text would break caption alignment.
_DIRECTIONAL_RE = re.compile(
    r"\b(left|right|upper-left|upper-right|lower-left|lower-right|top-left|top-right|"
    r"bottom-left|bottom-right|clockwise|counterclockwise|facing left|facing right|"
    r"pointing left|pointing right)\b|[左右]",
    re.IGNORECASE,
)


def is_caption_directional(text: str) -> bool:
    """Return True if caption explicitly mentions left/right orientation."""
    return bool(_DIRECTIONAL_RE.search(text or ""))


def to_native_16x16(image: Image.Image | np.ndarray) -> np.ndarray:
    """Validate and return a lossless (16, 16, 4) uint8 straight-RGBA array."""
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    else:
        arr = np.asarray(image, dtype=np.uint8).copy()
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"expected HxWx4 RGBA image, got {arr.shape}")
    h, w = arr.shape[:2]
    if h != w or h < 16 or h % 16 != 0:
        raise ValueError(f"cannot losslessly map {w}x{h} to 16x16")
    scale = h // 16
    if scale > 1:
        small = arr[::scale, ::scale].copy()
        if not np.array_equal(arr, small.repeat(scale, axis=0).repeat(scale, axis=1)):
            raise ValueError(f"image {w}x{h} is not an exact repeated 16x16 pixel grid")
        arr = small
    arr[arr[..., 3] == 0, :3] = 0
    return arr


def render_grid_target(
    rgba_16: Image.Image | np.ndarray,
    canvas_size: int = DEFAULT_CANVAS_SIZE,
    key_rgb: tuple[int, int, int] = DEFAULT_KEY_RGB,
    alpha_threshold: int = 128,
) -> Image.Image:
    """Render a native 16x16 RGBA sprite onto an exact grid-locked RGB canvas."""
    if canvas_size < 16 or canvas_size % 16 != 0:
        raise ValueError(f"canvas_size must be a positive multiple of 16, got {canvas_size}")
    arr = to_native_16x16(rgba_16)
    opaque = arr[..., 3] >= alpha_threshold
    rgb_16 = np.empty((16, 16, 3), dtype=np.uint8)
    rgb_16[:] = np.asarray(key_rgb, dtype=np.uint8)
    rgb_16[opaque] = arr[opaque, :3]
    scale = canvas_size // 16
    rgb_canvas = rgb_16.repeat(scale, axis=0).repeat(scale, axis=1)
    return Image.fromarray(rgb_canvas, mode="RGB")


def extract_native_16x16(
    rgb_canvas: Image.Image | np.ndarray,
    key_rgb: tuple[int, int, int] = DEFAULT_KEY_RGB,
    bg_tol: float = 52.0,
    hole_tol: float = 30.0,
    border_flood_only: bool = False,
) -> np.ndarray:
    """Extract a native (16, 16, 4) uint8 straight-RGBA sprite from a grid-locked RGB image.

    Uses inner-core channel medians per block to suppress VAE ringing and diffusion noise,
    followed by 4-connected border flood-fill + strict interior hole keying.
    """
    if isinstance(rgb_canvas, Image.Image):
        arr = np.asarray(rgb_canvas.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(rgb_canvas, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"expected HxWx3 RGB array, got {arr.shape}")
    arr = arr[..., :3]
    h, w = arr.shape[:2]
    if h != w or h < 16 or h % 16 != 0:
        # Fallback to exact nearest resize only if non-square / non-multiple
        arr = np.asarray(
            Image.fromarray(arr, mode="RGB").resize((512, 512), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        h = w = 512

    cell = h // 16
    margin = cell // 4
    hi = cell - margin if margin > 0 else cell
    blocks = arr.reshape(16, cell, 16, cell, 3).transpose(0, 2, 1, 3, 4)
    cores = blocks[:, :, margin:hi, margin:hi, :]
    rgb_16 = np.rint(np.median(cores, axis=(2, 3))).clip(0, 255).astype(np.uint8)

    key = np.asarray(key_rgb, dtype=np.float32)
    dist = np.linalg.norm(rgb_16.astype(np.float32) - key, axis=-1)

    # 1) 4-connected flood-fill from canvas boundary with tolerant bg_tol
    bg = np.zeros((16, 16), dtype=bool)
    q = deque()
    for y in range(16):
        for x in (0, 15):
            if dist[y, x] <= bg_tol and not bg[y, x]:
                bg[y, x] = True
                q.append((y, x))
    for x in range(16):
        for y in (0, 15):
            if dist[y, x] <= bg_tol and not bg[y, x]:
                bg[y, x] = True
                q.append((y, x))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < 16 and 0 <= nx < 16 and not bg[ny, nx] and dist[ny, nx] <= bg_tol:
                bg[ny, nx] = True
                q.append((ny, nx))

    # 2) Strict chroma-key for enclosed transparent holes (e.g. rings, bow loops, handles)
    if not border_flood_only and hole_tol > 0:
        bg |= dist <= hole_tol

    alpha = np.where(bg, 0, 255).astype(np.uint8)
    out = np.concatenate([rgb_16, alpha[..., None]], axis=-1)
    out[bg, :3] = 0
    return out


def grid_purity_metrics(rgb_canvas: Image.Image | np.ndarray) -> dict[str, float]:
    """Measure how cleanly a generated canvas adheres to a flat 16x16 block grid.

    Lower inner_std means cleaner, flatter 32x32 pixel cells with less blur/mixel drift.
    """
    if isinstance(rgb_canvas, Image.Image):
        arr = np.asarray(rgb_canvas.convert("RGB"), dtype=np.float32)
    else:
        arr = np.asarray(rgb_canvas, dtype=np.float32)[..., :3]
    h, w = arr.shape[:2]
    if h != w or h % 16 != 0:
        raise ValueError(f"expected square multiple of 16, got {w}x{h}")
    cell = h // 16
    margin = cell // 4
    hi = cell - margin if margin > 0 else cell
    blocks = arr.reshape(16, cell, 16, cell, 3).transpose(0, 2, 1, 3, 4)
    cores = blocks[:, :, margin:hi, margin:hi, :]
    full_std = float(blocks.std(axis=(2, 3)).mean())
    inner_std = float(cores.std(axis=(2, 3)).mean())
    return {"inner_cell_std": round(inner_std, 4), "full_cell_std": round(full_std, 4)}


def format_t2i_prompt(caption: str, trigger: str = DEFAULT_TRIGGER) -> str:
    """Format a user prompt with the consistent grid-locked trigger prefix."""
    clean = " ".join((caption or "").split())
    if not clean:
        return ""
    if not trigger:
        return clean
    if clean.lower().startswith(trigger.lower()):
        return clean
    return f"{trigger}, {clean}"


def upscale_nearest(rgba_16: Image.Image | np.ndarray, scale: int = 8) -> Image.Image:
    """Nearest-neighbor preview upscale preserving RGBA."""
    im = Image.fromarray(to_native_16x16(rgba_16), mode="RGBA")
    return im.resize((16 * scale, 16 * scale), Image.Resampling.NEAREST)


CJK_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)


def load_ui_font(size: int = 12) -> ImageFont.ImageFont:
    """Load a CJK-capable TrueType font for validation contact sheets across Windows/Linux/macOS."""
    for path in CJK_FONT_CANDIDATES:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def compute_empirical_mu(image_seq_len: int, num_steps: int = 28) -> float:
    """Matches diffusers Flux2KleinPipeline empirical shift for FlowMatch scheduling."""
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def distilled_step_sigmas(resolution: int = DEFAULT_CANVAS_SIZE, num_steps: int = 4) -> list[float]:
    """Return exact FlowMatchEulerDiscreteScheduler shifted sigmas (length num_steps + 1, ending in 0.0)."""
    seq_len = (resolution // 16) ** 2
    mu = compute_empirical_mu(image_seq_len=seq_len, num_steps=num_steps)
    exp_mu = math.exp(mu)
    base = np.linspace(1.0, 1.0 / num_steps, num_steps, dtype=np.float64)
    shifted = []
    for t in base:
        if t >= 1.0:
            shifted.append(1.0)
        else:
            shifted.append(float(exp_mu / (exp_mu + (1.0 / t - 1.0))))
    shifted.append(0.0)
    return shifted


class TieredAnnealingSampler:
    """Two-tier (gold/silver) index sampler with optional late-stage quality annealing.

    Backward compatible: if all rows share a single tier, samples uniformly.
    """

    def __init__(
        self,
        rows: list[dict],
        gold_prob: float = 0.70,
        anneal_start_frac: float = 0.75,
        anneal_gold_prob: float = 0.90,
    ):
        self.total = len(rows)
        self.gold_idx = [i for i, r in enumerate(rows) if r.get("tier", "gold") != "silver"]
        self.silver_idx = [i for i, r in enumerate(rows) if r.get("tier", "gold") == "silver"]
        self.gold_prob = float(gold_prob)
        self.anneal_start_frac = float(anneal_start_frac)
        self.anneal_gold_prob = float(anneal_gold_prob)

    @property
    def has_both_tiers(self) -> bool:
        return bool(self.gold_idx) and bool(self.silver_idx)

    def current_gold_prob(self, step: int, total_steps: int) -> float:
        if not self.has_both_tiers:
            return 1.0 if self.gold_idx else 0.0
        frac = step / max(1, total_steps)
        if frac <= self.anneal_start_frac:
            return self.gold_prob
        ramp = (frac - self.anneal_start_frac) / max(1e-6, 1.0 - self.anneal_start_frac)
        ramp = min(1.0, max(0.0, ramp))
        return self.gold_prob + ramp * (self.anneal_gold_prob - self.gold_prob)

    def sample_batch(self, batch_size: int, step: int, total_steps: int, rng: random.Random) -> list[int]:
        if not self.has_both_tiers:
            return [rng.randrange(self.total) for _ in range(batch_size)]
        gp = self.current_gold_prob(step, total_steps)
        out = []
        for _ in range(batch_size):
            if rng.random() < gp:
                out.append(self.gold_idx[rng.randrange(len(self.gold_idx))])
            else:
                out.append(self.silver_idx[rng.randrange(len(self.silver_idx))])
        return out


def differentiable_grid_flatness_loss(
    rgb_tensor,
    inner_margin_frac: float = 0.1875,
    full_cell_weight: float = 0.15,
):
    """Differentiable 16x16 intra-cell variance loss for decoded RGB tensors (B, 3, H, W).

    Works in any linear scale (e.g. VAE output in [-1, 1]); penalizes intra-cell variance
    inside each 16x16 block's inner core (directly optimizing `inner_cell_std -> 0`) plus
    a light full-cell flatness term to sharpen exact block edges.
    """
    b, c, h, w = rgb_tensor.shape
    if h != w or h % 16 != 0:
        raise ValueError(f"expected square tensor with H=W multiple of 16, got {(h, w)}")
    cell = h // 16
    margin = max(0, min(cell // 3, int(round(cell * inner_margin_frac))))
    hi = cell - margin if margin > 0 else cell

    # (B, C, 16, cell, 16, cell) -> (B, C, 16, 16, cell, cell)
    blocks = rgb_tensor.float().view(b, c, 16, cell, 16, cell).permute(0, 1, 2, 4, 3, 5)
    cores = blocks[:, :, :, :, margin:hi, margin:hi]

    core_var = cores.var(dim=(-2, -1), unbiased=False).mean()
    if full_cell_weight > 0.0 and margin > 0:
        full_var = blocks.var(dim=(-2, -1), unbiased=False).mean()
        return core_var + float(full_cell_weight) * full_var
    return core_var


def sample_packed_noise(seed: int, seq_len: int, packed_ch: int, device, dtype):
    """Deterministic packed Gaussian latent z_1 shared between Stage 2 trajectory cache and Stage 3 distillation."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    z1 = torch.randn((1, seq_len, packed_ch), generator=gen, dtype=torch.float32)
    return z1.to(device=device, dtype=dtype)
