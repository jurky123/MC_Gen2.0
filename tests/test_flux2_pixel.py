import numpy as np
from PIL import Image, ImageFilter

from mcgen.flux2_pixel import (
    DEFAULT_KEY_RGB,
    extract_native_16x16,
    format_t2i_prompt,
    grid_purity_metrics,
    is_caption_directional,
    render_grid_target,
)


def test_exact_roundtrip_with_interior_hole_and_magenta_adjacent_colors():
    # Build a synthetic 16x16 ring with an enclosed transparent hole and purple/pink pixels
    sprite = np.zeros((16, 16, 4), dtype=np.uint8)
    sprite[3:13, 3:13] = [190, 40, 210, 255]  # amethyst purple (distance > 75 from #FF00FF)
    sprite[6:10, 6:10] = [0, 0, 0, 0]  # enclosed transparent hole inside ring
    sprite[4:6, 4:6] = [235, 70, 225, 255]  # bright pinkish highlight (distance ~79 from #FF00FF)

    canvas = render_grid_target(sprite, canvas_size=512)
    assert canvas.size == (512, 512)
    purity = grid_purity_metrics(canvas)
    assert purity["inner_cell_std"] == 0.0
    assert purity["full_cell_std"] == 0.0

    recovered = extract_native_16x16(canvas)
    assert np.array_equal(recovered, sprite)


def test_noisy_blurred_vae_roundtrip():
    sprite = np.zeros((16, 16, 4), dtype=np.uint8)
    sprite[2:14, 7:9] = [80, 220, 240, 255]
    sprite[10:12, 5:11] = [160, 110, 50, 255]

    canvas = render_grid_target(sprite, canvas_size=512)
    # Simulate strong VAE edge blur + per-pixel Gaussian noise
    blurred = canvas.filter(ImageFilter.GaussianBlur(radius=2.0))
    rng = np.random.default_rng(42)
    noisy = np.clip(np.asarray(blurred, dtype=np.float32) + rng.normal(0, 8.0, (512, 512, 3)), 0, 255).astype(np.uint8)

    recovered = extract_native_16x16(noisy)
    assert np.array_equal(recovered[..., 3], sprite[..., 3])
    fg = sprite[..., 3] > 0
    max_err = np.abs(recovered[fg, :3].astype(int) - sprite[fg, :3].astype(int)).max()
    assert max_err <= 3


def test_directional_caption_detection():
    assert is_caption_directional("pick extending to the right")
    assert is_caption_directional("斜置双头扳手沿左上至右下")
    assert not is_caption_directional("diamond sword")
    assert not is_caption_directional("红宝石胸甲")


def test_prompt_formatting():
    p = format_t2i_prompt("diamond sword")
    assert p.startswith("mc16 pixel art item icon, solid magenta background, ")
    assert format_t2i_prompt(p) == p
    assert format_t2i_prompt("   ") == ""
