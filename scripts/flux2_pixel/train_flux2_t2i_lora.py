"""Train a grid-locked 16x16 Minecraft item T2I LoRA on FLUX.2-klein-base-4B.

Highlights:
- Targets the undistilled Apache 2.0 base (`black-forest-labs/FLUX.2-klein-base-4B`)
  so gradients are clean and CFG works; exported Diffusers LoRA weights also load on
  the 4-step distilled `black-forest-labs/FLUX.2-klein-4B`.
- Pre-caches BN-normalized VAE latents for all 512x512 grid-locked targets (orig + hflip)
  to eliminate VAE compute during training (~2 GB RAM for 4,334 items).
- Uses shifted logit-normal timestep sampling matching Flux2KleinPipeline's schedule,
  exact `_pack_latents` velocity targets, full double+single-stream LoRA targets,
  direction-safe horizontal flips, bilingual short/detailed caption sampling, and EMA.
- Periodically renders validation contact sheets + native 16x16 RGBA extractions +
  grid purity metrics, with full resumable checkpoints.
"""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if (ROOT / "src").is_dir():
    sys.path.insert(0, str(ROOT / "src"))

from mcgen.flux2_pixel import (  # noqa: E402
    DEFAULT_CANVAS_SIZE,
    DEFAULT_TRIGGER,
    TieredAnnealingSampler,
    compute_empirical_mu,
    extract_native_16x16,
    format_t2i_prompt,
    grid_purity_metrics,
    load_ui_font,
    render_grid_target,
    upscale_nearest,
)

DEFAULT_MODEL_ID = "black-forest-labs/FLUX.2-klein-base-4B"

LORA_TARGET_SUFFIXES = (
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "add_q_proj",
    "add_k_proj",
    "add_v_proj",
    "to_add_out",
    "to_qkv_mlp_proj",
    "to_out",
    "ff.linear_in",
    "ff.linear_out",
    "ff_context.linear_in",
    "ff_context.linear_out",
)


def find_lora_target_modules(transformer: torch.nn.Module) -> list[str]:
    """Discover exact linear layer names inside Flux2 double & single blocks."""
    matched = []
    for name, mod in transformer.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if not (name.startswith("transformer_blocks.") or name.startswith("single_transformer_blocks.")):
            continue
        if any(name.endswith("." + suf) for suf in LORA_TARGET_SUFFIXES):
            matched.append(name)
    if not matched:
        raise RuntimeError("No Flux2 LoRA linear target modules matched; check diffusers version.")
    return matched


class LoRAEMA:
    """Exponential moving average over trainable LoRA parameters only (tiny memory footprint)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().float().cpu().clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int):
        # Ramp decay gently during early steps so EMA does not lag behind warmup
        eff_decay = min(self.decay, (1.0 + step) / (10.0 + step))
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(eff_decay).add_(param.detach().float().cpu(), alpha=1.0 - eff_decay)

    @contextmanager
    def apply_to(self, model: torch.nn.Module):
        backup = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor]):
        for k, v in state.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.float().cpu())


def sample_caption(row: dict, rng: random.Random, drop_prob: float = 0.10) -> tuple[str, bool]:
    """Return (formatted_prompt, is_directional) with balanced bilingual short/detail sampling."""
    if rng.random() < drop_prob:
        return "", False

    caps = row.get("captions", [])
    if not caps:
        text = row.get("name_en") or row.get("name_zh") or ""
        return format_t2i_prompt(text), False

    by_bucket: dict[tuple[str, str], list[dict]] = {}
    for c in caps:
        style = "detail" if c["style"] in ("detail", "combined") else "short"
        by_bucket.setdefault((c["lang"], style), []).append(c)

    # Weights: EN short 30%, ZH short 15%, EN detail/combined 35%, ZH detail/combined 20%
    bucket_weights = [
        (("en", "short"), 0.30),
        (("zh", "short"), 0.15),
        (("en", "detail"), 0.35),
        (("zh", "detail"), 0.20),
    ]
    available = [(b, w) for b, w in bucket_weights if b in by_bucket]
    if not available:
        chosen = rng.choice(caps)
    else:
        total_w = sum(w for _, w in available)
        r = rng.random() * total_w
        acc = 0.0
        chosen_bucket = available[-1][0]
        for b, w in available:
            acc += w
            if r <= acc:
                chosen_bucket = b
                break
        chosen = rng.choice(by_bucket[chosen_bucket])

    return format_t2i_prompt(chosen["text"]), bool(chosen.get("directional", False))


def pil_to_vae_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


class MemmapLatentStore:
    """Zero-RAM-overhead bf16 latent store backed by numpy uint16 memmap (ideal for 25K+ v3 datasets)."""

    def __init__(self, path: Path, shape: tuple[int, ...], mode: str = "r"):
        self.path = path
        self.shape = tuple(shape)
        self.mm = np.memmap(path, dtype=np.uint16, mode=mode, shape=self.shape)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        arr = np.array(self.mm[idx], dtype=np.uint16, copy=True)
        return torch.from_numpy(arr).view(torch.bfloat16)

    def write_slice(self, start: int, end: int, tensor_bf16: torch.Tensor):
        u16 = tensor_bf16.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy()
        self.mm[start:end] = u16

    def flush(self):
        self.mm.flush()


@torch.no_grad()
def build_or_load_latent_cache(
    pipe,
    data_dir: Path,
    rows: list[dict],
    cache_path: Path,
    resolution: int,
    device: str,
    dtype: torch.dtype,
    batch_size: int = 32,
    use_mmap: bool = False,
):
    """Pre-encode all 512x512 grid-locked training images (+ horizontal flips) once."""
    if use_mmap:
        meta_path = cache_path.with_suffix(".mmap.json")
        orig_mm_path = cache_path.with_suffix(".orig.bf16.mmap")
        flip_mm_path = cache_path.with_suffix(".flip.bf16.mmap")
        if meta_path.is_file() and orig_mm_path.is_file() and flip_mm_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("resolution") == resolution and meta.get("count") == len(rows):
                shape = tuple(meta["shape"])
                print(f"Loaded memmap latent cache: shape={shape} -> {orig_mm_path.name}", flush=True)
                return MemmapLatentStore(orig_mm_path, shape, "r"), MemmapLatentStore(flip_mm_path, shape, "r")
            print("Memmap cache mismatch; recomputing VAE latents...", flush=True)

        print(f"Encoding {len(rows)} grid-locked {resolution}x{resolution} targets into memmap cache...", flush=True)
        pipe.vae.to(device=device, dtype=dtype)
        pipe.vae.eval()
        t0 = time.time()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        orig_store = flip_store = None
        full_shape = None
        for start in range(0, len(rows), batch_size):
            sub = rows[start : start + batch_size]
            orig_imgs, flip_imgs = [], []
            for r in sub:
                im16 = Image.open(data_dir / r["image"]).convert("RGBA")
                grid = render_grid_target(im16, canvas_size=resolution)
                orig_imgs.append(pil_to_vae_tensor(grid))
                flip_imgs.append(pil_to_vae_tensor(grid.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
            x_orig = torch.stack(orig_imgs).to(device=device, dtype=dtype)
            x_flip = torch.stack(flip_imgs).to(device=device, dtype=dtype)
            lat_orig = pipe._encode_vae_image(image=x_orig, generator=None).to(device="cpu", dtype=torch.bfloat16)
            lat_flip = pipe._encode_vae_image(image=x_flip, generator=None).to(device="cpu", dtype=torch.bfloat16)
            if orig_store is None:
                full_shape = (len(rows),) + tuple(lat_orig.shape[1:])
                orig_store = MemmapLatentStore(orig_mm_path, full_shape, "w+")
                flip_store = MemmapLatentStore(flip_mm_path, full_shape, "w+")
            orig_store.write_slice(start, start + len(sub), lat_orig)
            flip_store.write_slice(start, start + len(sub), lat_flip)
            if (start // batch_size) % 40 == 0 or start + batch_size >= len(rows):
                print(f"  VAE memmap cached {min(start + batch_size, len(rows))}/{len(rows)} ({time.time() - t0:.1f}s)", flush=True)
        orig_store.flush()
        flip_store.flush()
        meta_path.write_text(
            json.dumps({"resolution": resolution, "count": len(rows), "shape": list(full_shape)}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved memmap latent cache -> {orig_mm_path} ({orig_mm_path.stat().st_size / 1e9:.2f} GB x2)", flush=True)
        return MemmapLatentStore(orig_mm_path, full_shape, "r"), MemmapLatentStore(flip_mm_path, full_shape, "r")

    if cache_path.exists():
        print(f"Loading cached VAE latents from {cache_path}...", flush=True)
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        if blob.get("resolution") == resolution and blob["orig"].shape[0] == len(rows):
            print(f"Loaded latent cache: orig={tuple(blob['orig'].shape)}", flush=True)
            return blob["orig"], blob["flip"]
        print("Cache mismatch; recomputing VAE latents...", flush=True)

    print(f"Encoding {len(rows)} grid-locked {resolution}x{resolution} targets through VAE...", flush=True)
    pipe.vae.to(device=device, dtype=dtype)
    pipe.vae.eval()
    t0 = time.time()
    orig_chunks, flip_chunks = [], []
    for start in range(0, len(rows), batch_size):
        sub = rows[start : start + batch_size]
        orig_imgs, flip_imgs = [], []
        for r in sub:
            im16 = Image.open(data_dir / r["image"]).convert("RGBA")
            grid = render_grid_target(im16, canvas_size=resolution)
            orig_imgs.append(pil_to_vae_tensor(grid))
            flip_imgs.append(pil_to_vae_tensor(grid.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
        x_orig = torch.stack(orig_imgs).to(device=device, dtype=dtype)
        x_flip = torch.stack(flip_imgs).to(device=device, dtype=dtype)
        lat_orig = pipe._encode_vae_image(image=x_orig, generator=None).to(device="cpu", dtype=torch.bfloat16)
        lat_flip = pipe._encode_vae_image(image=x_flip, generator=None).to(device="cpu", dtype=torch.bfloat16)
        orig_chunks.append(lat_orig)
        flip_chunks.append(lat_flip)
        if (start // batch_size) % 25 == 0 or start + batch_size >= len(rows):
            print(f"  VAE cached {min(start + batch_size, len(rows))}/{len(rows)} ({time.time() - t0:.1f}s)", flush=True)

    orig_all = torch.cat(orig_chunks, dim=0)
    flip_all = torch.cat(flip_chunks, dim=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"resolution": resolution, "orig": orig_all, "flip": flip_all}, cache_path)
    print(f"Saved latent cache -> {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return orig_all, flip_all


def make_checkerboard(size: int, tile: int = 8) -> Image.Image:
    y, x = np.indices((size, size))
    board = (((y // tile) + (x // tile)) % 2 == 0)
    rgb = np.where(board[..., None], np.array([42, 46, 56], np.uint8), np.array([28, 31, 38], np.uint8))
    return Image.fromarray(rgb, mode="RGB")


@torch.no_grad()
def run_validation(
    pipe,
    transformer,
    val_prompts: list[dict],
    out_dir: Path,
    step: int,
    resolution: int,
    device: str,
    dtype: torch.dtype,
    num_samples: int = 12,
    steps: int = 24,
    guidance_scale: float = 4.0,
    seed: int = 42,
):
    """Generate validation samples, extract native 16x16 RGBA, log grid purity, save contact sheet."""
    val_dir = out_dir / "val_samples" / f"step_{step:06d}"
    val_dir.mkdir(parents=True, exist_ok=True)

    # Temporarily attach VAE to GPU for decoding; use unwrapped Flux2 model (with LoRA layers active)
    pipe.vae.to(device=device, dtype=dtype)
    transformer.eval()
    eval_model = transformer.base_model.model if hasattr(transformer, "base_model") else transformer
    old_transformer = pipe.transformer
    pipe.transformer = eval_model

    selected = val_prompts[:num_samples]
    cols = 4
    rows_n = math.ceil(len(selected) / cols)
    cell_w, cell_h = 280, 180
    sheet = Image.new("RGB", (cols * cell_w + 16, rows_n * cell_h + 40), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    font_title = load_ui_font(14)
    font_label = load_ui_font(12)
    draw.text(
        (12, 10),
        f"FLUX.2-klein T2I LoRA — step {step} | left: raw {resolution}px, right: extracted 16x16 (8x)",
        fill=(235, 240, 250),
        font=font_title,
    )

    neg_embeds, _ = pipe.encode_prompt([""], device=device, max_sequence_length=160)
    neg_embeds = neg_embeds.to(dtype=dtype)

    purities = []
    bg_check = make_checkerboard(128, tile=8)
    for idx, item in enumerate(selected):
        prompt = format_t2i_prompt(item["prompt"])
        pos_embeds, _ = pipe.encode_prompt([prompt], device=device, max_sequence_length=160)
        pos_embeds = pos_embeds.to(dtype=dtype)
        gen = torch.Generator(device=device).manual_seed(seed + idx)
        raw_img = pipe(
            prompt_embeds=pos_embeds,
            negative_prompt_embeds=neg_embeds,
            height=resolution,
            width=resolution,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=gen,
        ).images[0]

        metrics = grid_purity_metrics(raw_img)
        purities.append(metrics["inner_cell_std"])

        rgba16 = extract_native_16x16(raw_img)
        Image.fromarray(rgba16, mode="RGBA").save(val_dir / f"{idx:02d}_{item['tag']}_16x16.png")
        preview = upscale_nearest(rgba16, scale=8)
        preview.save(val_dir / f"{idx:02d}_{item['tag']}_preview.png")

        # Paste raw (resized 128) + extracted preview on checkerboard
        r, c = divmod(idx, cols)
        x0, y0 = 12 + c * cell_w, 38 + r * cell_h
        raw_thumb = raw_img.resize((128, 128), Image.Resampling.NEAREST)
        comp = bg_check.copy()
        comp.paste(preview, (0, 0), mask=preview.getchannel("A"))
        sheet.paste(raw_thumb, (x0, y0))
        sheet.paste(comp, (x0 + 134, y0))
        label = f"{item['tag']} (std={metrics['inner_cell_std']:.1f})"
        short_p = item["prompt"][:26]
        draw.text((x0, y0 + 132), label, fill=(170, 220, 255), font=font_label)
        draw.text((x0, y0 + 150), short_p, fill=(210, 215, 225), font=font_label)

    sheet.save(val_dir / "contact_sheet.png")
    mean_std = float(np.mean(purities)) if purities else 0.0
    stats = {"step": step, "mean_inner_cell_std": round(mean_std, 4), "per_sample_std": purities}
    (val_dir / "purity.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    pipe.transformer = old_transformer
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()
    transformer.train()
    print(f"[VAL step {step}] mean_inner_cell_std={mean_std:.2f} (lower=sharper 16x16 grid) -> {val_dir / 'contact_sheet.png'}", flush=True)
    return stats


def save_diffusers_lora(transformer, save_dir: Path):
    from diffusers import Flux2KleinPipeline
    from peft.utils import get_peft_model_state_dict

    save_dir.mkdir(parents=True, exist_ok=True)
    state_dict = get_peft_model_state_dict(transformer)
    Flux2KleinPipeline.save_lora_weights(
        save_directory=str(save_dir),
        transformer_lora_layers=state_dict,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory created by prepare_t2i_dataset.py")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for checkpoints and validation sheets")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--resolution", type=int, default=DEFAULT_CANVAS_SIZE)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--caption-drop", type=float, default=0.10)
    ap.add_argument("--max-seq-len", type=int, default=160)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-samples", type=int, default=12)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--adam8bit", action="store_true", help="Use bitsandbytes AdamW8bit (recommended for 24GB L4)")
    ap.add_argument("--text-encoder-8bit", action="store_true", help="Load Qwen3 text encoder in 8-bit (saves ~4GB VRAM on L4)")
    ap.add_argument("--gold-prob", type=float, default=0.70, help="Tier-A Gold sampling probability before annealing (v3 two-tier)")
    ap.add_argument("--anneal-start-frac", type=float, default=0.75, help="Fraction of steps after which Gold prob anneals upward")
    ap.add_argument("--anneal-gold-prob", type=float, default=0.90, help="Target Gold sampling probability at end of training")
    ap.add_argument("--latent-mmap", action="store_true", help="Force disk-backed memmap VAE cache (auto on >8000 items)")
    ap.add_argument("--resume", action="store_true", help="Resume from <out>/resume_state.pt if present")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    train_rows = [json.loads(l) for l in (args.data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_prompts = json.loads((args.data_dir / "val_prompts.json").read_text(encoding="utf-8"))
    sampler = TieredAnnealingSampler(
        train_rows,
        gold_prob=args.gold_prob,
        anneal_start_frac=args.anneal_start_frac,
        anneal_gold_prob=args.anneal_gold_prob,
    )
    print(
        f"Loaded {len(train_rows)} training items (gold={len(sampler.gold_idx)}, silver={len(sampler.silver_idx)}), "
        f"{len(val_prompts)} validation prompts.",
        flush=True,
    )

    from diffusers import Flux2KleinPipeline
    from peft import LoraConfig, get_peft_model

    dtype = torch.bfloat16
    print(f"Loading {args.model_id}...", flush=True)
    pipe = Flux2KleinPipeline.from_pretrained(args.model_id, torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=True)

    # Step 1: Pre-cache VAE latents on GPU, then move VAE to CPU to free VRAM
    use_mmap = args.latent_mmap or (len(train_rows) > 8000)
    cache_path = args.out / f"vae_latents_{args.resolution}.pt"
    lat_orig, lat_flip = build_or_load_latent_cache(
        pipe, args.data_dir, train_rows, cache_path, args.resolution, args.device, dtype, use_mmap=use_mmap
    )
    pipe.vae.requires_grad_(False)
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()

    # Step 2: Optional 8-bit quantization for frozen Qwen3 text encoder on 24GB GPUs
    if args.text_encoder_8bit:
        from transformers import BitsAndBytesConfig, Qwen3ForCausalLM

        print("Reloading Qwen3 text encoder in 8-bit to save VRAM...", flush=True)
        del pipe.text_encoder
        torch.cuda.empty_cache()
        pipe.text_encoder = Qwen3ForCausalLM.from_pretrained(
            args.model_id,
            subfolder="text_encoder",
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map={"": args.device},
        )
    else:
        pipe.text_encoder.to(args.device, dtype=dtype)
    pipe.text_encoder.requires_grad_(False)
    pipe.text_encoder.eval()

    # Step 3: Attach LoRA to all Flux2 double-stream & single-stream linear blocks
    transformer = pipe.transformer.to(args.device, dtype=dtype)
    transformer.requires_grad_(False)
    target_modules = find_lora_target_modules(transformer)
    print(f"Wrapping {len(target_modules)} linear layers with LoRA (r={args.rank}, alpha={args.alpha})", flush=True)
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.lora_dropout,
        init_lora_weights="gaussian",
        target_modules=target_modules,
    )
    transformer = get_peft_model(transformer, lora_cfg)
    transformer.enable_gradient_checkpointing()
    transformer.train()

    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"Trainable LoRA parameters: {n_trainable / 1e6:.2f}M", flush=True)

    if args.adam8bit:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    ema = LoRAEMA(transformer, decay=args.ema_decay)

    start_step = 0
    resume_path = args.out / "resume_state.pt"
    if args.resume and resume_path.exists():
        from peft.utils import set_peft_model_state_dict

        print(f"Resuming from {resume_path}...", flush=True)
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(transformer, ckpt["lora_state"])
        optimizer.load_state_dict(ckpt["optimizer"])
        ema.load_state_dict(ckpt["ema"])
        start_step = int(ckpt["step"])
        print(f"Resumed cleanly at step {start_step}", flush=True)

    # Precompute constant latent_ids and empty prompt embedding for CFG dropout
    seq_len = (args.resolution // 16) ** 2
    mu = compute_empirical_mu(image_seq_len=seq_len, num_steps=28)
    print(f"Resolution={args.resolution}, latent tokens={seq_len}, shifted logit-normal mu={mu:.4f}", flush=True)

    with torch.inference_mode():
        empty_embeds, empty_txt_ids = pipe.encode_prompt(
            [""], device=args.device, max_sequence_length=args.max_seq_len
        )

    # Save run config
    (args.out / "train_config.json").write_text(
        json.dumps(
            {
                **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "trigger": DEFAULT_TRIGGER,
                "trainable_params": n_trainable,
                "num_lora_modules": len(target_modules),
                "mu": mu,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Optional step-0 baseline validation to visualize before/after
    if start_step == 0 and args.val_every > 0:
        run_validation(
            pipe, transformer, val_prompts, args.out, 0, args.resolution, args.device, dtype,
            num_samples=min(8, args.val_samples),
        )

    metrics_path = args.out / "metrics.jsonl"
    t_start = time.time()
    running_loss = 0.0
    n_train = len(train_rows)

    for step in range(start_step + 1, args.steps + 1):
        # Cosine LR with linear warmup
        if step <= args.warmup_steps:
            lr_mult = step / max(1, args.warmup_steps)
        else:
            prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
        cur_lr = args.lr * lr_mult
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.grad_accum):
            indices = sampler.sample_batch(args.batch_size, step, args.steps, rng)
            prompts = []
            x0_list = []
            for idx in indices:
                prompt, is_dir = sample_caption(train_rows[idx], rng, drop_prob=args.caption_drop)
                do_flip = (not is_dir) and (rng.random() < 0.5)
                prompts.append(prompt)
                x0_list.append(lat_flip[idx] if do_flip else lat_orig[idx])

            x0_lat = torch.stack(x0_list).to(device=args.device, dtype=dtype)
            B = x0_lat.shape[0]
            latent_ids = pipe._prepare_latent_ids(x0_lat).to(args.device)

            with torch.inference_mode():
                non_empty = [i for i, p in enumerate(prompts) if p]
                if not non_empty:
                    embeds = empty_embeds.expand(B, -1, -1).contiguous()
                    txt_ids = empty_txt_ids.expand(B, -1, -1).contiguous()
                elif len(non_empty) == B:
                    embeds, txt_ids = pipe.encode_prompt(
                        prompts, device=args.device, max_sequence_length=args.max_seq_len
                    )
                else:
                    cond_embeds, cond_ids = pipe.encode_prompt(
                        [prompts[i] for i in non_empty], device=args.device, max_sequence_length=args.max_seq_len
                    )
                    embeds = empty_embeds.expand(B, -1, -1).clone()
                    txt_ids = empty_txt_ids.expand(B, -1, -1).clone()
                    for k, i in enumerate(non_empty):
                        embeds[i] = cond_embeds[k]
                        txt_ids[i] = cond_ids[k]

            # Shifted logit-normal timestep sampling
            u = torch.sigmoid(torch.randn(B, device=args.device, dtype=torch.float32))
            exp_mu = math.exp(mu)
            sigma = (exp_mu * u) / (1.0 + (exp_mu - 1.0) * u)
            sigma = sigma.clamp(1e-4, 1.0 - 1e-4)

            noise = torch.randn_like(x0_lat, dtype=torch.float32)
            sb = sigma.view(B, 1, 1, 1)
            xt = (1.0 - sb) * x0_lat.float() + sb * noise
            v_target = noise - x0_lat.float()

            xt_packed = pipe._pack_latents(xt).to(dtype)
            v_target_packed = pipe._pack_latents(v_target)

            v_pred = transformer(
                hidden_states=xt_packed,
                timestep=sigma.to(dtype),
                guidance=None,
                encoder_hidden_states=embeds.to(dtype),
                txt_ids=txt_ids,
                img_ids=latent_ids,
                return_dict=False,
            )[0]

            loss = F.mse_loss(v_pred.float(), v_target_packed.float())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            (loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item()
        optimizer.step()
        ema.update(transformer, step)
        running_loss += step_loss

        if step % args.log_every == 0 or step == start_step + 1:
            avg_loss = running_loss / (args.log_every if step % args.log_every == 0 and step > start_step + 1 else 1)
            if step % args.log_every == 0:
                running_loss = 0.0
            elapsed = time.time() - t_start
            sps = elapsed / max(1, step - start_step)
            eta_min = sps * (args.steps - step) / 60.0
            row_log = {
                "step": step,
                "loss": round(avg_loss, 5),
                "grad_norm": round(grad_norm, 4),
                "lr": round(cur_lr, 7),
                "gold_prob": round(sampler.current_gold_prob(step, args.steps), 3),
                "sec_per_step": round(sps, 2),
                "eta_min": round(eta_min, 1),
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row_log) + "\n")
            print(
                f"step {step:5d}/{args.steps} | loss={avg_loss:.4f} | grad={grad_norm:.3f} | "
                f"lr={cur_lr:.2e} | gp={row_log['gold_prob']:.2f} | {sps:.2f}s/step | ETA {eta_min:.1f}m",
                flush=True,
            )

        if (args.val_every > 0 and step % args.val_every == 0) or step == args.steps:
            with ema.apply_to(transformer):
                run_validation(
                    pipe, transformer, val_prompts, args.out, step, args.resolution, args.device, dtype,
                    num_samples=args.val_samples,
                )

        if (args.save_every > 0 and step % args.save_every == 0) or step == args.steps:
            from peft.utils import get_peft_model_state_dict

            step_dir = args.out / f"checkpoint_{step:06d}"
            save_diffusers_lora(transformer, step_dir / "lora_raw")
            with ema.apply_to(transformer):
                save_diffusers_lora(transformer, step_dir / "lora_ema")
                save_diffusers_lora(transformer, args.out / "lora_ema_latest")
            torch.save(
                {
                    "step": step,
                    "lora_state": get_peft_model_state_dict(transformer),
                    "optimizer": optimizer.state_dict(),
                    "ema": ema.state_dict(),
                },
                resume_path,
            )
            print(f"Saved checkpoints -> {step_dir} & {args.out / 'lora_ema_latest'}", flush=True)

    print("Training complete! Recommended LoRA weights:", args.out / "lora_ema_latest", flush=True)


if __name__ == "__main__":
    main()
