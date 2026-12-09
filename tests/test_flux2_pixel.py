import random
import numpy as np
from PIL import Image, ImageFilter
import torch

from mcgen.flux2_pixel import (
    DEFAULT_KEY_RGB,
    TieredAnnealingSampler,
    differentiable_grid_flatness_loss,
    distilled_step_sigmas,
    extract_native_16x16,
    format_t2i_prompt,
    grid_purity_metrics,
    is_caption_directional,
    render_grid_target,
    sample_packed_noise,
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


def test_distilled_step_sigmas_exact_512():
    sigmas = distilled_step_sigmas(resolution=512, num_steps=4)
    assert len(sigmas) == 5
    expected = [1.0, 0.9581, 0.8840, 0.7175, 0.0]
    for got, exp in zip(sigmas, expected):
        assert abs(got - exp) < 2e-4, f"sigma mismatch: got={got}, exp={exp}"


def test_tiered_annealing_sampler():
    rows = [{"tier": "gold"} for _ in range(100)] + [{"tier": "silver"} for _ in range(100)]
    sampler = TieredAnnealingSampler(rows, gold_prob=0.70, anneal_start_frac=0.75, anneal_gold_prob=0.90)
    assert sampler.has_both_tiers
    assert abs(sampler.current_gold_prob(100, 1000) - 0.70) < 1e-6
    assert abs(sampler.current_gold_prob(750, 1000) - 0.70) < 1e-6
    assert abs(sampler.current_gold_prob(875, 1000) - 0.80) < 1e-6
    assert abs(sampler.current_gold_prob(1000, 1000) - 0.90) < 1e-6

    rng = random.Random(123)
    early_idx = sampler.sample_batch(4000, 100, 1000, rng)
    late_idx = sampler.sample_batch(4000, 1000, 1000, rng)
    early_gold = sum(1 for i in early_idx if rows[i]["tier"] == "gold") / len(early_idx)
    late_gold = sum(1 for i in late_idx if rows[i]["tier"] == "gold") / len(late_idx)
    assert 0.66 < early_gold < 0.74
    assert 0.87 < late_gold < 0.93

    # Single-tier backward compatibility
    single = TieredAnnealingSampler([{"tier": "gold"} for _ in range(20)])
    assert not single.has_both_tiers
    assert single.current_gold_prob(50, 100) == 1.0


def test_differentiable_grid_flatness_loss():
    sprite = np.zeros((16, 16, 4), dtype=np.uint8)
    sprite[4:12, 4:12] = [40, 210, 120, 255]
    flat_img = render_grid_target(sprite, canvas_size=512)
    flat_t = torch.from_numpy(np.asarray(flat_img, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
    assert float(differentiable_grid_flatness_loss(flat_t)) == 0.0

    # Noisy canvas must yield strictly positive loss and finite non-zero gradients
    noisy_t = (flat_t + 0.1 * torch.randn_like(flat_t)).detach().requires_grad_(True)
    loss = differentiable_grid_flatness_loss(noisy_t)
    assert float(loss) > 1e-4
    loss.backward()
    assert noisy_t.grad is not None
    assert torch.isfinite(noisy_t.grad).all()
    assert float(noisy_t.grad.abs().sum()) > 0.0


def test_sample_packed_noise_determinism():
    a = sample_packed_noise(12345, seq_len=1024, packed_ch=128, device="cpu", dtype=torch.bfloat16)
    b = sample_packed_noise(12345, seq_len=1024, packed_ch=128, device="cpu", dtype=torch.bfloat16)
    c = sample_packed_noise(12346, seq_len=1024, packed_ch=128, device="cpu", dtype=torch.bfloat16)
    assert a.shape == (1, 1024, 128)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
