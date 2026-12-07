"""Local RTX 4060 (8GB+) inference and evaluation for FLUX.2-klein 16x16 Minecraft item T2I LoRA.

Supports:
- 4-step distilled `black-forest-labs/FLUX.2-klein-4B` (fast, default for local inference)
- Undistilled `black-forest-labs/FLUX.2-klein-base-4B` (24-step CFG, highest fidelity)
- Automatic 8GB VRAM memory management via sequential CPU offload (`--low-vram`, default on <=10GB GPUs)
- Native 16x16 straight-RGBA PNG export + optional 8x nearest preview + batch val_prompts contact sheet.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mcgen.flux2_pixel import (  # noqa: E402
    extract_native_16x16,
    format_t2i_prompt,
    grid_purity_metrics,
    upscale_nearest,
)


def make_checkerboard(size: int, tile: int = 8) -> Image.Image:
    y, x = np.indices((size, size))
    board = (((y // tile) + (x // tile)) % 2 == 0)
    rgb = np.where(board[..., None], np.array([42, 46, 56], np.uint8), np.array([28, 31, 38], np.uint8))
    return Image.fromarray(rgb, mode="RGB")


def load_pipeline(model_id: str, lora_path: Path | None, lora_scale: float, device: str, low_vram: bool):
    from diffusers import Flux2KleinPipeline

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=dtype)
    if lora_path is not None:
        pipe.load_lora_weights(str(lora_path))
        if hasattr(pipe, "fuse_lora") and lora_scale != 1.0:
            pipe.fuse_lora(lora_scale=lora_scale)

    if device.startswith("cuda"):
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if low_vram or vram_gb <= 12.0:
            print(f"Detected {vram_gb:.1f} GB VRAM -> enabling sequential CPU offload for 8GB stability.")
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.to(device)
    else:
        pipe.to("cpu")
    return pipe


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lora", type=Path, required=True, help="Path to saved Diffusers LoRA dir or .safetensors")
    ap.add_argument(
        "--model-id",
        default="black-forest-labs/FLUX.2-klein-4B",
        help="Use FLUX.2-klein-4B (4-step fast) or FLUX.2-klein-base-4B (24-step CFG)",
    )
    ap.add_argument("--prompt", default="", help="Single English or Chinese prompt")
    ap.add_argument("--prompts-json", type=Path, help="Optional val_prompts.json for batch evaluation sheet")
    ap.add_argument("--out", type=Path, required=True, help="Output PNG (single) or directory (batch)")
    ap.add_argument("--steps", type=int, default=0, help="0 = auto (4 for distilled, 24 for base)")
    ap.add_argument("--guidance", type=float, default=-1.0, help="<0 = auto (1.0 for distilled, 4.0 for base)")
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--export-scale", type=int, default=8, help="Nearest preview upscale factor (0 to disable)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--low-vram", action="store_true", help="Force sequential CPU offload (auto on <=12GB GPUs)")
    ap.add_argument("--save-raw", action="store_true", help="Also save raw 512x512 RGB output")
    args = ap.parse_args()

    if not args.prompt.strip() and not args.prompts_json:
        ap.error("Provide either --prompt or --prompts-json")

    is_base = "base" in args.model_id.lower()
    steps = args.steps if args.steps > 0 else (24 if is_base else 4)
    guidance = args.guidance if args.guidance >= 0 else (4.0 if is_base else 1.0)

    pipe = load_pipeline(args.model_id, args.lora, args.lora_scale, args.device, args.low_vram)
    gen_device = "cpu" if (args.low_vram or (args.device.startswith("cuda") and torch.cuda.get_device_properties(0).total_memory / (1024**3) <= 12.0)) else args.device

    if args.prompt.strip():
        full_prompt = format_t2i_prompt(args.prompt)
        gen = torch.Generator(device=gen_device).manual_seed(args.seed)
        raw = pipe(
            prompt=full_prompt,
            height=args.resolution,
            width=args.resolution,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
        ).images[0]
        rgba16 = extract_native_16x16(raw)
        purity = grid_purity_metrics(raw)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgba16, mode="RGBA").save(args.out)
        print(f"Saved native 16x16 RGBA -> {args.out} | purity={purity}")
        if args.export_scale > 1:
            prev_path = args.out.with_name(f"{args.out.stem}_x{args.export_scale}.png")
            upscale_nearest(rgba16, scale=args.export_scale).save(prev_path)
            print(f"Saved {args.export_scale}x preview -> {prev_path}")
        if args.save_raw:
            raw_path = args.out.with_name(f"{args.out.stem}_raw{args.resolution}.png")
            raw.save(raw_path)
        return

    # Batch evaluation sheet
    items = json.loads(args.prompts_json.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    cols = 4
    rows_n = math.ceil(len(items) / cols)
    cell_w, cell_h = 180, 175
    sheet = Image.new("RGB", (cols * cell_w + 16, rows_n * cell_h + 36), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), f"{Path(args.model_id).name} + {args.lora.name} | steps={steps}, cfg={guidance}", fill=(235, 240, 250))
    bg_check = make_checkerboard(128, tile=8)

    purities = []
    for idx, item in enumerate(items):
        full_prompt = format_t2i_prompt(item["prompt"])
        gen = torch.Generator(device=gen_device).manual_seed(args.seed + idx)
        raw = pipe(
            prompt=full_prompt,
            height=args.resolution,
            width=args.resolution,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
        ).images[0]
        rgba16 = extract_native_16x16(raw)
        purity = grid_purity_metrics(raw)
        purities.append(purity["inner_cell_std"])
        Image.fromarray(rgba16, mode="RGBA").save(args.out / f"{idx:02d}_{item['tag']}_16x16.png")
        prev = upscale_nearest(rgba16, scale=8)
        comp = bg_check.copy()
        comp.paste(prev, (0, 0), mask=prev.getchannel("A"))
        r, c = divmod(idx, cols)
        x0, y0 = 12 + c * cell_w, 34 + r * cell_h
        sheet.paste(comp, (x0, y0))
        draw.text((x0, y0 + 132), f"{item['tag']} (std={purity['inner_cell_std']:.1f})", fill=(170, 220, 255))
        draw.text((x0, y0 + 148), item["prompt"][:24], fill=(210, 215, 225))
        print(f"[{idx + 1}/{len(items)}] {item['tag']} | inner_std={purity['inner_cell_std']:.2f} | {item['prompt']}")

    sheet.save(args.out / "eval_sheet.png")
    print(f"Batch eval done! mean_inner_cell_std={float(np.mean(purities)):.2f} -> {args.out / 'eval_sheet.png'}")


if __name__ == "__main__":
    main()
