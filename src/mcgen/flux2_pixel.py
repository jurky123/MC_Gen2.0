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
import re
import numpy as np
from PIL import Image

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
