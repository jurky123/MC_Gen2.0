"""Local RTX 4060 (8GB+) inference and evaluation for FLUX.2-klein 16x16 Minecraft item T2I LoRA.

Supports:
- 4-step distilled `black-forest-labs/FLUX.2-klein-4B` (fast, default for local inference)
- Undistilled `black-forest-labs/FLUX.2-klein-base-4B` (24-step CFG, highest fidelity)
- Automatic 8GB VRAM memory management via sequential CPU offload (`--low-vram`, default on <=10GB GPUs)
- Native 16x16 straight-RGBA PNG export + optional 8x nearest preview + batch val_prompts contact sheet.
"""
import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mcgen.flux2_pixel import (  # noqa: E402
    extract_native_16x16,
    format_t2i_prompt,
    grid_purity_metrics,
    upscale_nearest,
)

CJK_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)


def load_ui_font(size: int = 13) -> ImageFont.ImageFont:
    for path in CJK_FONT_CANDIDATES:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def make_checkerboard(size: int, tile: int = 8) -> Image.Image:
    y, x = np.indices((size, size))
    board = (((y // tile) + (x // tile)) % 2 == 0)
    rgb = np.where(board[..., None], np.array([42, 46, 56], np.uint8), np.array([28, 31, 38], np.uint8))
    return Image.fromarray(rgb, mode="RGB")


def _encode_all_prompts_two_stage(
    model_id: str,
    prompts: list[str],
    need_negative: bool,
    device: str,
    dtype: torch.dtype,
    max_seq_len: int,
):
    """Stage 1: Load ONLY Qwen3 text encoder, batch-encode all prompts once, then free RAM & VRAM."""
    from diffusers import Flux2KleinPipeline
    from diffusers.hooks import apply_group_offloading

    t0 = time.perf_counter()
    print(f"[Stage 1/2] Loading Qwen3 text encoder only to batch-encode {len(prompts)} prompt(s)...", flush=True)
    enc_pipe = Flux2KleinPipeline.from_pretrained(
        model_id,
        transformer=None,
        vae=None,
        torch_dtype=dtype,
    )
    if device.startswith("cuda"):
        apply_group_offloading(
            enc_pipe.text_encoder,
            onload_device=torch.device(device),
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=6,
            use_stream=False,
        )
        exec_dev = torch.device(device)
    else:
        enc_pipe.text_encoder.to("cpu")
        exec_dev = torch.device("cpu")

    all_inputs = list(prompts) + ([""] if need_negative else [])
    encoded_chunks = []
    batch_sz = 16
    with torch.no_grad():
        for start in range(0, len(all_inputs), batch_sz):
            sub = all_inputs[start : start + batch_sz]
            emb, _ = enc_pipe.encode_prompt(
                prompt=sub,
                device=exec_dev,
                max_sequence_length=max_seq_len,
            )
            encoded_chunks.append(emb.to(device="cpu", dtype=dtype))
    all_emb = torch.cat(encoded_chunks, dim=0)
    pos_embeds = [all_emb[i : i + 1].contiguous() for i in range(len(prompts))]
    neg_embed = all_emb[-1:].contiguous() if need_negative else None

    del enc_pipe, encoded_chunks, all_emb
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    print(f"[Stage 1/2] Batch-encoded {len(prompts)} prompt(s) & freed Qwen3 in {time.perf_counter() - t0:.1f}s.", flush=True)
    return pos_embeds, neg_embed


def fast_fuse_lora_into_transformer(
    transformer: torch.nn.Module,
    lora_path: Path,
    lora_scale: float,
    device: str,
) -> bool:
    """Fuse Diffusers LoRA weights directly on GPU one layer at a time (~0.5s vs >2m on CPU bf16)."""
    from safetensors import safe_open

    sf_path = lora_path if lora_path.is_file() else (lora_path / "pytorch_lora_weights.safetensors")
    if not sf_path.is_file():
        return False

    t0 = time.perf_counter()
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_cuda else "cpu")
    named_mods = dict(transformer.named_modules())
    fused = 0
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        a_keys = [k for k in keys if k.endswith(".lora_A.weight")]
        if not a_keys:
            return False
        with torch.no_grad():
            for ak in a_keys:
                bk = ak[: -len(".lora_A.weight")] + ".lora_B.weight"
                if bk not in keys:
                    continue
                mod_name = ak[: -len(".lora_A.weight")]
                if mod_name.startswith("transformer."):
                    mod_name = mod_name[len("transformer.") :]
                mod = named_mods.get(mod_name)
                if mod is None or not hasattr(mod, "weight"):
                    raise KeyError(f"LoRA target module not found in transformer: {mod_name}")
                A = f.get_tensor(ak).to(device=dev, dtype=torch.float32)
                B = f.get_tensor(bk).to(device=dev, dtype=torch.float32)
                alpha_k = ak[: -len(".lora_A.weight")] + ".alpha"
                rank = A.shape[0]
                alpha = float(f.get_tensor(alpha_k).item()) if alpha_k in keys else float(rank)
                scale = (alpha / rank) * lora_scale
                delta = torch.matmul(B, A).mul_(scale)
                w_gpu = mod.weight.data.to(device=dev, dtype=torch.float32)
                w_gpu.add_(delta)
                mod.weight.data.copy_(w_gpu.to(device=mod.weight.device, dtype=mod.weight.dtype))
                del A, B, delta, w_gpu
                fused += 1
    if use_cuda:
        torch.cuda.empty_cache()
    print(f"GPU-fused {fused} LoRA layers (scale={lora_scale}) in {time.perf_counter() - t0:.2f}s.", flush=True)
    return True


def load_diffusion_stage(
    model_id: str,
    lora_path: Path | None,
    lora_scale: float,
    device: str,
    dtype: torch.dtype,
    offload_mode: str,
    fuse_lora: bool,
    two_stage: bool,
):
    from diffusers import Flux2KleinPipeline
    from diffusers.hooks import apply_group_offloading

    t0 = time.perf_counter()
    kwargs = {"torch_dtype": dtype}
    if two_stage:
        kwargs["text_encoder"] = None
        kwargs["tokenizer"] = None
        print("[Stage 2/2] Loading FLUX.2-klein transformer + VAE only (zero Qwen3 RAM overhead)...", flush=True)

    pipe = Flux2KleinPipeline.from_pretrained(model_id, **kwargs)
    if lora_path is not None:
        fused_fast = fuse_lora and fast_fuse_lora_into_transformer(pipe.transformer, lora_path, lora_scale, device)
        if not fused_fast:
            if lora_path.is_file():
                pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name)
            else:
                pipe.load_lora_weights(str(lora_path))
            if fuse_lora and hasattr(pipe, "fuse_lora"):
                pipe.fuse_lora(lora_scale=lora_scale)
                if hasattr(pipe, "unload_lora_weights"):
                    pipe.unload_lora_weights()
                print(f"Fused LoRA (scale={lora_scale}) into transformer weights.", flush=True)

    if device.startswith("cuda"):
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if offload_mode in ("two_stage", "group"):
            print(f"Detected {vram_gb:.1f} GB VRAM -> enabling block-level offload (4 blocks/group, zero WDDM spill).", flush=True)
            pipe.vae.to(device)
            apply_group_offloading(
                pipe.transformer,
                onload_device=torch.device(device),
                offload_device=torch.device("cpu"),
                offload_type="block_level",
                num_blocks_per_group=4,
                use_stream=False,
            )
            if not two_stage and pipe.text_encoder is not None:
                apply_group_offloading(
                    pipe.text_encoder,
                    onload_device=torch.device(device),
                    offload_device=torch.device("cpu"),
                    offload_type="block_level",
                    num_blocks_per_group=6,
                    use_stream=False,
                )
        elif offload_mode == "sequential":
            print(f"Detected {vram_gb:.1f} GB VRAM -> enabling sequential CPU offload.", flush=True)
            pipe.enable_sequential_cpu_offload()
        elif offload_mode == "model":
            print(f"Detected {vram_gb:.1f} GB VRAM -> enabling model CPU offload.", flush=True)
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)
    else:
        pipe.to("cpu")

    print(f"[Stage 2/2] Diffusion pipeline ready in {time.perf_counter() - t0:.1f}s (offload={offload_mode}).", flush=True)
    return pipe


@torch.no_grad()
def sample_batch_fast(
    pipe,
    pos_embeds_list: list[torch.Tensor],
    neg_embed: torch.Tensor | None,
    seeds: list[int],
    height: int,
    width: int,
    steps: int,
    guidance: float,
    device: str,
    dtype: torch.dtype,
    gen_device: str,
) -> list[Image.Image]:
    """Batched denoising with merged [pos, neg] CFG forward pass (2x faster for B=1, ~7x faster for B=4 under CPU offload)."""
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps

    dev = torch.device(device)
    B = len(pos_embeds_list)
    pos_batch = torch.cat(pos_embeds_list, dim=0).to(device=dev, dtype=dtype)
    pos_txt_ids = pipe._prepare_text_ids(pos_batch).to(dev)

    is_distilled = bool(getattr(pipe.config, "is_distilled", False))
    do_cfg = (not is_distilled) and (guidance > 1.0) and (neg_embed is not None)
    if do_cfg:
        neg_batch = neg_embed.expand(B, -1, -1).contiguous().to(device=dev, dtype=dtype)
        neg_txt_ids = pipe._prepare_text_ids(neg_batch).to(dev)
    else:
        neg_batch = None
        neg_txt_ids = None

    generators = [torch.Generator(device=gen_device).manual_seed(int(s)) for s in seeds]
    num_channels_latents = pipe.transformer.config.in_channels // 4
    latents, latent_ids = pipe.prepare_latents(
        batch_size=B,
        num_latents_channels=num_channels_latents,
        height=height,
        width=width,
        dtype=dtype,
        device=dev,
        generator=generators,
    )

    sigmas = np.linspace(1.0, 1.0 / steps, steps)
    if hasattr(pipe.scheduler.config, "use_flow_sigmas") and pipe.scheduler.config.use_flow_sigmas:
        sigmas = None
    mu = compute_empirical_mu(image_seq_len=latents.shape[1], num_steps=steps)
    timesteps, num_steps = retrieve_timesteps(pipe.scheduler, steps, dev, sigmas=sigmas, mu=mu)
    if hasattr(pipe.scheduler, "set_begin_index"):
        pipe.scheduler.set_begin_index(0)

    t_dtype = pipe.transformer.dtype
    for i, t in enumerate(timesteps):
        if do_cfg:
            lat_in = torch.cat([latents, latents], dim=0).to(t_dtype)
            ts_in = t.expand(2 * B).to(latents.dtype) / 1000.0
            enc_in = torch.cat([pos_batch, neg_batch], dim=0)
            txt_in = torch.cat([pos_txt_ids, neg_txt_ids], dim=0)
            img_in = torch.cat([latent_ids, latent_ids], dim=0)
            out = pipe.transformer(
                hidden_states=lat_in,
                timestep=ts_in,
                guidance=None,
                encoder_hidden_states=enc_in,
                txt_ids=txt_in,
                img_ids=img_in,
                return_dict=False,
            )[0]
            pred_pos, pred_neg = out[:, : latents.size(1), :].chunk(2, dim=0)
            noise_pred = pred_neg + guidance * (pred_pos - pred_neg)
        else:
            noise_pred = pipe.transformer(
                hidden_states=latents.to(t_dtype),
                timestep=t.expand(B).to(latents.dtype) / 1000.0,
                guidance=None,
                encoder_hidden_states=pos_batch,
                txt_ids=pos_txt_ids,
                img_ids=latent_ids,
                return_dict=False,
            )[0][:, : latents.size(1), :]

        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        if (i + 1) % max(1, num_steps // 4) == 0 or (i + 1) == num_steps:
            print(f"    step {i + 1}/{num_steps} (batch={B}, cfg={'batched' if do_cfg else 'off'})", flush=True)

    latent_height = 2 * (int(height) // (pipe.vae_scale_factor * 2))
    latent_width = 2 * (int(width) // (pipe.vae_scale_factor * 2))
    latents = pipe._unpack_latents_with_ids(latents, latent_ids, latent_height // 2, latent_width // 2)
    bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
    bn_std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(
        latents.device, latents.dtype
    )
    latents = pipe._unpatchify_latents(latents * bn_std + bn_mean)

    imgs = []
    for bi in range(B):
        dec = pipe.vae.decode(latents[bi : bi + 1].to(dev), return_dict=False)[0]
        imgs.append(pipe.image_processor.postprocess(dec, output_type="pil")[0])
    return imgs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lora", type=Path, default=None, help="Path to saved Diffusers LoRA dir or .safetensors (optional)")
    ap.add_argument(
        "--model-id",
        default="black-forest-labs/FLUX.2-klein-4B",
        help="Use FLUX.2-klein-4B (4-step fast), FLUX.2-klein-base-4B (24-step CFG), or a local dir",
    )
    ap.add_argument("--prompt", default="", help="Single English or Chinese prompt")
    ap.add_argument("--prompts-json", type=Path, help="Optional prompts JSON for batch evaluation sheet")
    ap.add_argument("--out", type=Path, required=True, help="Output PNG (single) or directory (batch)")
    ap.add_argument("--steps", type=int, default=0, help="0 = auto (4 for distilled, 24 for base)")
    ap.add_argument("--guidance", type=float, default=-1.0, help="<0 = auto (1.0 for distilled, 4.0 for base)")
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=4, help="Diffusion batch size for --prompts-json (amortizes PCIe offload!)")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--max-seq-len", type=int, default=256, help="Qwen3 text encoder max sequence length")
    ap.add_argument("--export-scale", type=int, default=8, help="Nearest preview upscale factor (0 to disable)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--low-vram", action="store_true", help="Force low-VRAM offload (auto on <=12GB GPUs)")
    ap.add_argument(
        "--offload-mode",
        choices=("auto", "two_stage", "group", "sequential", "model", "none"),
        default="auto",
        help="Offloading strategy (auto selects two_stage on <=12GB GPUs)",
    )
    ap.add_argument("--no-fuse-lora", action="store_true", help="Keep LoRA adapters unfused at runtime")
    ap.add_argument("--save-raw", action="store_true", help="Also save raw 512x512 RGB output")
    args = ap.parse_args()

    if not args.prompt.strip() and not args.prompts_json:
        ap.error("Provide either --prompt or --prompts-json")

    model_index_path = Path(args.model_id) / "model_index.json"
    if model_index_path.is_file():
        mi = json.loads(model_index_path.read_text(encoding="utf-8"))
        is_base = not bool(mi.get("is_distilled", False))
    else:
        is_base = "base" in args.model_id.lower()
    steps = args.steps if args.steps > 0 else (24 if is_base else 4)
    guidance = args.guidance if args.guidance >= 0 else (4.0 if is_base else 1.0)
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32

    effective_mode = args.offload_mode
    if effective_mode == "auto":
        if args.device.startswith("cuda"):
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if args.low_vram or vram_gb <= 12.0:
                effective_mode = "two_stage"
            elif vram_gb <= 18.0:
                effective_mode = "model"
            else:
                effective_mode = "none"
        else:
            effective_mode = "none"

    two_stage = effective_mode == "two_stage"
    need_negative = is_base and guidance > 1.0

    # Prepare prompt list
    if args.prompt.strip():
        items = [{"tag": "single", "prompt": args.prompt.strip(), "seed": args.seed}]
    else:
        items = json.loads(args.prompts_json.read_text(encoding="utf-8"))

    formatted_prompts = [format_t2i_prompt(it["prompt"]) for it in items]
    pos_embeds = None
    neg_embed = None
    if two_stage:
        pos_embeds, neg_embed = _encode_all_prompts_two_stage(
            model_id=args.model_id,
            prompts=formatted_prompts,
            need_negative=need_negative,
            device=args.device,
            dtype=dtype,
            max_seq_len=args.max_seq_len,
        )

    pipe = load_diffusion_stage(
        model_id=args.model_id,
        lora_path=args.lora,
        lora_scale=args.lora_scale,
        device=args.device,
        dtype=dtype,
        offload_mode=effective_mode,
        fuse_lora=not args.no_fuse_lora,
        two_stage=two_stage,
    )
    gen_device = "cpu" if effective_mode != "none" else args.device

    def run_batch(indices: list[int], seeds: list[int]) -> list[Image.Image]:
        if two_stage:
            return sample_batch_fast(
                pipe=pipe,
                pos_embeds_list=[pos_embeds[i] for i in indices],
                neg_embed=neg_embed,
                seeds=seeds,
                height=args.resolution,
                width=args.resolution,
                steps=steps,
                guidance=guidance,
                device=args.device,
                dtype=dtype,
                gen_device=gen_device,
            )
        outs = []
        for i, s in zip(indices, seeds):
            gen = torch.Generator(device=gen_device).manual_seed(int(s))
            outs.append(
                pipe(
                    prompt=formatted_prompts[i],
                    height=args.resolution,
                    width=args.resolution,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    max_sequence_length=args.max_seq_len,
                    generator=gen,
                ).images[0]
            )
        return outs

    if args.prompt.strip():
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        raw = run_batch([0], [args.seed])[0]
        elapsed = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if args.device.startswith("cuda") else 0.0
        rgba16 = extract_native_16x16(raw)
        purity = grid_purity_metrics(raw)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgba16, mode="RGBA").save(args.out)
        print(
            f"Saved native 16x16 RGBA -> {args.out} | time={elapsed:.2f}s | peak_vram={peak_mb:.0f}MB | purity={purity}",
            flush=True,
        )
        if args.export_scale > 1:
            prev_path = args.out.with_name(f"{args.out.stem}_x{args.export_scale}.png")
            upscale_nearest(rgba16, scale=args.export_scale).save(prev_path)
            print(f"Saved {args.export_scale}x preview -> {prev_path}", flush=True)
        if args.save_raw:
            raw_path = args.out.with_name(f"{args.out.stem}_raw{args.resolution}.png")
            raw.save(raw_path)
        return

    # Batch evaluation sheet (side-by-side raw 512px + extracted 16x16 on checkerboard, with CJK font support)
    args.out.mkdir(parents=True, exist_ok=True)
    font_title = load_ui_font(14)
    font_label = load_ui_font(12)
    cols = 4
    rows_n = math.ceil(len(items) / cols)
    cell_w, cell_h = 282, 182
    sheet = Image.new("RGB", (cols * cell_w + 16, rows_n * cell_h + 42), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    lora_label = args.lora.name if args.lora else "base-only"
    draw.text(
        (12, 10),
        f"{Path(args.model_id).name} + {lora_label} | steps={steps}, cfg={guidance}, lora_scale={args.lora_scale}",
        fill=(235, 240, 250),
        font=font_title,
    )
    bg_check = make_checkerboard(128, tile=8)

    purities = []
    timings = []
    per_item = []
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    bs = max(1, int(args.batch_size))
    for start in range(0, len(items), bs):
        sub_indices = list(range(start, min(start + bs, len(items))))
        sub_seeds = [int(items[i].get("seed", args.seed + i)) for i in sub_indices]
        t0 = time.perf_counter()
        raws = run_batch(sub_indices, sub_seeds)
        batch_elapsed = time.perf_counter() - t0
        per_img_s = batch_elapsed / len(sub_indices)

        for idx, item_seed, raw in zip(sub_indices, sub_seeds, raws):
            item = items[idx]
            rgba16 = extract_native_16x16(raw)
            purity = grid_purity_metrics(raw)
            purities.append(purity["inner_cell_std"])
            timings.append(per_img_s)
            per_item.append(
                {
                    "idx": idx,
                    "tag": item["tag"],
                    "prompt": item["prompt"],
                    "seed": item_seed,
                    "time_s": round(per_img_s, 3),
                    **{k: round(float(v), 4) for k, v in purity.items()},
                }
            )

            Image.fromarray(rgba16, mode="RGBA").save(args.out / f"{idx:02d}_{item['tag']}_16x16.png")
            prev = upscale_nearest(rgba16, scale=8)
            prev.save(args.out / f"{idx:02d}_{item['tag']}_x8.png")
            if args.save_raw:
                raw.save(args.out / f"{idx:02d}_{item['tag']}_raw{args.resolution}.png")

            comp = bg_check.copy()
            comp.paste(prev, (0, 0), mask=prev.getchannel("A"))
            raw_thumb = raw.resize((128, 128), Image.Resampling.NEAREST)
            r, c = divmod(idx, cols)
            x0, y0 = 12 + c * cell_w, 40 + r * cell_h
            sheet.paste(raw_thumb, (x0, y0))
            sheet.paste(comp, (x0 + 134, y0))
            draw.text(
                (x0, y0 + 132),
                f"{item['tag']} | std={purity['inner_cell_std']:.2f} | {per_img_s:.1f}s",
                fill=(170, 220, 255),
                font=font_label,
            )
            draw.text((x0, y0 + 150), item["prompt"][:26], fill=(210, 215, 225), font=font_label)
            print(
                f"[{idx + 1}/{len(items)}] {item['tag']} | {per_img_s:.2f}s/img (batch={len(sub_indices)}) | "
                f"inner_std={purity['inner_cell_std']:.2f} | {item['prompt']}",
                flush=True,
            )

    peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if args.device.startswith("cuda") else 0.0
    sheet.save(args.out / "eval_sheet.png")
    summary = {
        "model_id": args.model_id,
        "lora": str(args.lora) if args.lora else None,
        "lora_scale": args.lora_scale,
        "steps": steps,
        "guidance": guidance,
        "batch_size": bs,
        "offload_mode": effective_mode,
        "mean_inner_cell_std": round(float(np.mean(purities)), 4),
        "mean_time_s": round(float(np.mean(timings)), 3),
        "peak_vram_mb": round(peak_mb, 1),
        "items": per_item,
    }
    (args.out / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Batch eval done! mean_inner_cell_std={summary['mean_inner_cell_std']:.4f} | "
        f"mean_time={summary['mean_time_s']:.2f}s/img | peak_vram={peak_mb:.0f}MB -> {args.out / 'eval_sheet.png'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
