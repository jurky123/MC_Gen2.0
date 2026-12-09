"""Stage 3: Direct 4-Step Student Distillation on `black-forest-labs/FLUX.2-klein-4B`.

Trains a Student LoRA directly on the official 4-step distilled `FLUX.2-klein-4B` base,
strictly aligned to its exact 4 discrete inference sigmas at 512x512:
    sigmas = [1.0000, 0.9581, 0.8840, 0.7175] -> 0.0000

Optimizes three synergistic non-adversarial losses (zero GAN instability, fits on 1x 24GB GPU):
  1. `L_traj`: Coupled Rectified-Flow velocity distillation against CFG=4.0 Teacher pairs
     `(z_1(seed), z_0^T)` with Pseudo-Huber loss and 2x emphasis on final step `sigma_3 = 0.7175`.
  2. `L_rollout + L_grid`: On-policy 4-step Euler rollout (`no_grad` on steps 0..2, grad on final
     jump `sigma_3 -> 0.0`) with latent endpoint Huber loss + differentiable 16x16 inner-cell
     variance loss through frozen VAE decode (directly driving `inner_cell_std -> 0`!).
  3. `L_gt` (optional): Real Gold GT latent anchor at `sigma_3 = 0.7175` to prevent color drift.

Periodically evaluates true 4-step (`steps=4, guidance=1.0, lora_scale=1.0`) validation sheets!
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
    differentiable_grid_flatness_loss,
    distilled_step_sigmas,
    extract_native_16x16,
    format_t2i_prompt,
    grid_purity_metrics,
    load_ui_font,
    render_grid_target,
    sample_packed_noise,
    upscale_nearest,
)

DEFAULT_STUDENT_MODEL = "black-forest-labs/FLUX.2-klein-4B"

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
    matched = []
    for name, mod in transformer.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if not (name.startswith("transformer_blocks.") or name.startswith("single_transformer_blocks.")):
            continue
        if any(name.endswith("." + suf) for suf in LORA_TARGET_SUFFIXES):
            matched.append(name)
    if not matched:
        raise RuntimeError("No Flux2 LoRA target modules matched.")
    return matched


class LoRAEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().float().cpu().clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int):
        eff = min(self.decay, (1.0 + step) / (10.0 + step))
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(eff).add_(param.detach().float().cpu(), alpha=1.0 - eff)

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

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state):
        for k, v in state.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.float().cpu())


def save_diffusers_lora(transformer, save_dir: Path):
    from diffusers import Flux2KleinPipeline
    from peft.utils import get_peft_model_state_dict

    save_dir.mkdir(parents=True, exist_ok=True)
    Flux2KleinPipeline.save_lora_weights(
        save_directory=str(save_dir),
        transformer_lora_layers=get_peft_model_state_dict(transformer),
    )


def decode_packed_differentiable(pipe, z0_packed: torch.Tensor, latent_ids: torch.Tensor, resolution: int) -> torch.Tensor:
    """Decode packed clean latents (B, seq_len, C) through frozen VAE while preserving gradient to z0_packed."""
    latent_h = 2 * (resolution // (pipe.vae_scale_factor * 2))
    latent_w = 2 * (resolution // (pipe.vae_scale_factor * 2))
    unpacked = pipe._unpack_latents_with_ids(z0_packed, latent_ids, latent_h // 2, latent_w // 2)
    bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(unpacked.device, unpacked.dtype)
    bn_std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(
        unpacked.device, unpacked.dtype
    )
    lat = pipe._unpatchify_latents(unpacked * bn_std + bn_mean).to(dtype=pipe.vae.dtype)
    return pipe.vae.decode(lat, return_dict=False)[0]  # (B, 3, H, W) in [-1, 1]


def make_checkerboard(size: int, tile: int = 8) -> Image.Image:
    y, x = np.indices((size, size))
    board = (((y // tile) + (x // tile)) % 2 == 0)
    rgb = np.where(board[..., None], np.array([42, 46, 56], np.uint8), np.array([28, 31, 38], np.uint8))
    return Image.fromarray(rgb, mode="RGB")


@torch.no_grad()
def run_4step_validation(
    pipe,
    transformer,
    val_prompts: list[dict],
    out_dir: Path,
    step: int,
    resolution: int,
    device: str,
    dtype: torch.dtype,
    num_samples: int = 16,
    seed: int = 42,
):
    """Evaluate TRUE 4-step zero-CFG (`steps=4, guidance=1.0, lora_scale=1.0`) Student inference."""
    val_dir = out_dir / "val_4step" / f"step_{step:06d}"
    val_dir.mkdir(parents=True, exist_ok=True)

    pipe.vae.to(device=device, dtype=dtype)
    transformer.eval()
    eval_model = transformer.base_model.model if hasattr(transformer, "base_model") else transformer
    old_transformer = pipe.transformer
    pipe.transformer = eval_model

    selected = val_prompts[:num_samples]
    cols = 4
    rows_n = math.ceil(len(selected) / cols)
    cell_w, cell_h = 282, 180
    sheet = Image.new("RGB", (cols * cell_w + 16, rows_n * cell_h + 40), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    ft = load_ui_font(14)
    fl = load_ui_font(12)
    draw.text(
        (12, 10),
        f"FLUX.2-klein-4B 4-Step Student Distill — step {step} (steps=4, cfg=1.0, scale=1.0)",
        fill=(235, 240, 250),
        font=ft,
    )
    bg_check = make_checkerboard(128, tile=8)
    purities = []

    for idx, item in enumerate(selected):
        prompt = format_t2i_prompt(item["prompt"])
        pos_embeds, _ = pipe.encode_prompt([prompt], device=device, max_sequence_length=160)
        gen = torch.Generator(device=device).manual_seed(seed + idx)
        raw_img = pipe(
            prompt_embeds=pos_embeds.to(dtype=dtype),
            height=resolution,
            width=resolution,
            num_inference_steps=4,
            guidance_scale=1.0,
            generator=gen,
        ).images[0]

        metrics = grid_purity_metrics(raw_img)
        purities.append(metrics["inner_cell_std"])
        rgba16 = extract_native_16x16(raw_img)
        Image.fromarray(rgba16, mode="RGBA").save(val_dir / f"{idx:02d}_{item['tag']}_16x16.png")
        preview = upscale_nearest(rgba16, scale=8)

        r, c = divmod(idx, cols)
        x0, y0 = 12 + c * cell_w, 38 + r * cell_h
        comp = bg_check.copy()
        comp.paste(preview, (0, 0), mask=preview.getchannel("A"))
        sheet.paste(raw_img.resize((128, 128), Image.Resampling.NEAREST), (x0, y0))
        sheet.paste(comp, (x0 + 134, y0))
        draw.text((x0, y0 + 132), f"{item['tag']} (std={metrics['inner_cell_std']:.2f})", fill=(170, 220, 255), font=fl)
        draw.text((x0, y0 + 150), item["prompt"][:26], fill=(210, 215, 225), font=fl)

    sheet.save(val_dir / "contact_sheet.png")
    mean_std = float(np.mean(purities)) if purities else 0.0
    stats = {"step": step, "steps": 4, "guidance": 1.0, "mean_inner_cell_std": round(mean_std, 4), "per_sample_std": purities}
    (val_dir / "purity.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    pipe.transformer = old_transformer
    transformer.train()
    print(f"[VAL 4-STEP @ {step}] mean_inner_cell_std={mean_std:.4f} (target <= 1.00) -> {val_dir / 'contact_sheet.png'}", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traj-dir", type=Path, required=True, help="Stage 2 dir containing z0_teacher.bf16.mmap + manifest.jsonl")
    ap.add_argument("--data-dir", type=Path, required=True, help="v3 dataset dir (for val_prompts.json + optional real-GT L_gt anchor)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-id", default=DEFAULT_STUDENT_MODEL)
    ap.add_argument("--init-lora", type=Path, default=None, help="Optional LoRA weights to warm-start Student")
    ap.add_argument("--resolution", type=int, default=DEFAULT_CANVAS_SIZE)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--max-seq-len", type=int, default=160)
    ap.add_argument("--w-traj", type=float, default=1.0, help="Coupled 4-sigma velocity distillation loss weight")
    ap.add_argument("--w-rollout", type=float, default=0.35, help="On-policy 4-step rollout endpoint Huber loss weight")
    ap.add_argument("--w-grid", type=float, default=0.35, help="Differentiable 16x16 inner-cell variance loss weight")
    ap.add_argument("--w-gt", type=float, default=0.15, help="Real Gold GT final-step anchor weight (0 to disable)")
    ap.add_argument("--rollout-start-step", type=int, default=200, help="Step to enable rollout + VAE grid-flatness loss")
    ap.add_argument("--grid-batch-cap", type=int, default=2, help="Max samples decoded through VAE per micro-batch for L_grid")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--val-samples", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--adam8bit", action="store_true")
    ap.add_argument("--text-encoder-8bit", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    # Load Stage 2 coupled Teacher trajectory cache
    meta = json.loads((args.traj_dir / "meta.json").read_text(encoding="utf-8"))
    traj_rows = [json.loads(l) for l in (args.traj_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    n_traj = min(int(meta["count"]), len(traj_rows))
    seq_len = int(meta["seq_len"])
    packed_ch = int(meta["packed_ch"])
    z0_mm = np.memmap(args.traj_dir / "z0_teacher.bf16.mmap", dtype=np.uint16, mode="r", shape=(int(meta["count"]), seq_len, packed_ch))

    val_prompts = json.loads((args.data_dir / "val_prompts.json").read_text(encoding="utf-8"))
    gold_gt_rows = [
        r for r in (json.loads(l) for l in (args.data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
        if r.get("tier", "gold") != "silver"
    ]
    print(f"Loaded {n_traj} Teacher trajectories, {len(gold_gt_rows)} Gold GT anchors, {len(val_prompts)} val prompts.", flush=True)

    # Exact 4-step distilled inference sigmas: [1.0, 0.9581, 0.8840, 0.7175, 0.0]
    sigmas_4 = distilled_step_sigmas(resolution=args.resolution, num_steps=4)
    step_weights = [1.0, 1.0, 1.2, 2.0]  # Emphasize final grid-locking jump sigma_3=0.7175 -> 0
    print(f"Exact 4-step distilled sigmas: {[round(s, 4) for s in sigmas_4]} | step_weights={step_weights}", flush=True)

    from diffusers import Flux2KleinPipeline
    from peft import LoraConfig, get_peft_model

    dtype = torch.bfloat16
    pipe = Flux2KleinPipeline.from_pretrained(args.model_id, torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=True)

    # Keep frozen VAE on GPU (only 170MB!) for fast differentiable L_grid decode + real-GT encoding
    pipe.vae.to(device=args.device, dtype=dtype)
    pipe.vae.requires_grad_(False)
    pipe.vae.eval()

    if args.text_encoder_8bit:
        from transformers import BitsAndBytesConfig, Qwen3ForCausalLM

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

    transformer = pipe.transformer.to(args.device, dtype=dtype)
    transformer.requires_grad_(False)
    target_modules = find_lora_target_modules(transformer)
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        init_lora_weights="gaussian",
        target_modules=target_modules,
    )
    transformer = get_peft_model(transformer, lora_cfg)
    if args.init_lora is not None:
        from peft.utils import set_peft_model_state_dict
        from safetensors.torch import load_file

        sf = args.init_lora if args.init_lora.is_file() else (args.init_lora / "pytorch_lora_weights.safetensors")
        sd = load_file(str(sf))
        cleaned = {k.replace("transformer.", "", 1) if k.startswith("transformer.") else k: v for k, v in sd.items()}
        set_peft_model_state_dict(transformer, cleaned)
        print(f"Warm-started Student LoRA from {sf}", flush=True)

    transformer.enable_gradient_checkpointing()
    transformer.train()

    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    print(f"Student LoRA trainable params: {sum(p.numel() for p in trainable_params) / 1e6:.2f}M (r={args.rank})", flush=True)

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

        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(transformer, ckpt["lora_state"])
        optimizer.load_state_dict(ckpt["optimizer"])
        ema.load_state_dict(ckpt["ema"])
        start_step = int(ckpt["step"])
        print(f"Resumed 4-step Student distillation at step {start_step}", flush=True)

    # Constant latent_ids template for 512x512
    dev = torch.device(args.device)
    latent_h = 2 * (args.resolution // (pipe.vae_scale_factor * 2))
    latent_w = 2 * (args.resolution // (pipe.vae_scale_factor * 2))
    base_latent_ids = pipe._prepare_latent_ids(
        torch.empty((1, packed_ch, latent_h // 2, latent_w // 2), device=dev, dtype=dtype)
    ).to(dev)

    (args.out / "distill_config.json").write_text(
        json.dumps(
            {
                **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "sigmas_4step": sigmas_4,
                "step_weights": step_weights,
                "n_trajectories": n_traj,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Step 0 baseline 4-step eval
    if start_step == 0 and args.val_every > 0:
        run_4step_validation(
            pipe, transformer, val_prompts, args.out, 0, args.resolution, args.device, dtype,
            num_samples=min(12, args.val_samples),
        )

    metrics_path = args.out / "metrics.jsonl"
    t_start = time.time()
    acc_logs = {"total": 0.0, "traj": 0.0, "roll": 0.0, "grid": 0.0, "gt": 0.0}

    for step in range(start_step + 1, args.steps + 1):
        if step <= args.warmup_steps:
            lr_mult = step / max(1, args.warmup_steps)
        else:
            prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
        cur_lr = args.lr * lr_mult
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_losses = {"total": 0.0, "traj": 0.0, "roll": 0.0, "grid": 0.0, "gt": 0.0}
        do_rollout = (step >= args.rollout_start_step) and (args.w_rollout > 0.0 or args.w_grid > 0.0)

        for _ in range(args.grad_accum):
            idxs = [rng.randrange(n_traj) for _ in range(args.batch_size)]
            B = len(idxs)
            prompts = [traj_rows[i]["formatted_prompt"] for i in idxs]
            seeds = [traj_rows[i]["seed"] for i in idxs]

            z0_teacher = torch.stack(
                [torch.from_numpy(np.array(z0_mm[i], dtype=np.uint16, copy=True)).view(torch.bfloat16) for i in idxs],
                dim=0,
            ).to(device=dev, dtype=dtype)
            z1 = torch.cat([sample_packed_noise(s, seq_len, packed_ch, dev, dtype) for s in seeds], dim=0)
            latent_ids = base_latent_ids.expand(B, -1, -1).contiguous()

            with torch.inference_mode():
                embeds, txt_ids = pipe.encode_prompt(prompts, device=dev, max_sequence_length=args.max_seq_len)
                embeds = embeds.to(dtype=dtype)

            # 1) L_traj: Coupled straight-line velocity distillation strictly at the 4 distilled sigmas
            k_choices = [rng.randrange(4) for _ in range(B)]
            sigma_vals = torch.tensor([sigmas_4[k] for k in k_choices], device=dev, dtype=torch.float32)
            w_vals = torch.tensor([step_weights[k] for k in k_choices], device=dev, dtype=torch.float32)

            sb = sigma_vals.view(B, 1, 1)
            z_t = ((1.0 - sb) * z0_teacher.float() + sb * z1.float()).to(dtype)
            v_target = (z1.float() - z0_teacher.float())

            v_pred = transformer(
                hidden_states=z_t,
                timestep=sigma_vals.to(dtype),
                guidance=None,
                encoder_hidden_states=embeds,
                txt_ids=txt_ids,
                img_ids=latent_ids,
                return_dict=False,
            )[0]
            per_sample_traj = F.huber_loss(v_pred.float(), v_target, reduction="none", delta=0.5).mean(dim=(1, 2))
            loss_traj = (per_sample_traj * w_vals).mean()

            loss = args.w_traj * loss_traj
            loss_roll_val = 0.0
            loss_grid_val = 0.0
            loss_gt_val = 0.0

            # 2) L_rollout + L_grid: On-policy 4-step Euler rollout (no_grad steps 0..2, grad step 3 -> z0_hat)
            if do_rollout:
                z_cur = z1
                with torch.no_grad():
                    for k_roll in range(3):
                        sk = sigmas_4[k_roll]
                        sk_next = sigmas_4[k_roll + 1]
                        t_vec = torch.full((B,), sk, device=dev, dtype=dtype)
                        vk = transformer(
                            hidden_states=z_cur,
                            timestep=t_vec,
                            guidance=None,
                            encoder_hidden_states=embeds,
                            txt_ids=txt_ids,
                            img_ids=latent_ids,
                            return_dict=False,
                        )[0]
                        z_cur = (z_cur.float() + (sk_next - sk) * vk.float()).to(dtype)

                # Final jump sigma_3 (0.7175) -> 0.0 WITH GRADIENTS!
                s3 = sigmas_4[3]
                t3_vec = torch.full((B,), s3, device=dev, dtype=dtype)
                v3 = transformer(
                    hidden_states=z_cur,
                    timestep=t3_vec,
                    guidance=None,
                    encoder_hidden_states=embeds,
                    txt_ids=txt_ids,
                    img_ids=latent_ids,
                    return_dict=False,
                )[0]
                z0_hat = z_cur.float() - s3 * v3.float()

                if args.w_rollout > 0.0:
                    loss_roll = F.huber_loss(z0_hat, z0_teacher.float(), delta=0.5)
                    loss = loss + args.w_rollout * loss_roll
                    loss_roll_val = loss_roll.item()

                if args.w_grid > 0.0:
                    ng = min(B, max(1, args.grid_batch_cap))
                    rgb_hat = decode_packed_differentiable(pipe, z0_hat[:ng].to(dtype), latent_ids[:ng], args.resolution)
                    loss_grid = differentiable_grid_flatness_loss(rgb_hat)
                    loss = loss + args.w_grid * loss_grid
                    loss_grid_val = loss_grid.item()

            # 3) Optional real Gold GT anchor at final refinement step sigma_3=0.7175
            if args.w_gt > 0.0 and gold_gt_rows:
                gt_r = gold_gt_rows[rng.randrange(len(gold_gt_rows))]
                gt_caps = gt_r.get("captions", [])
                gt_p = format_t2i_prompt(rng.choice(gt_caps)["text"] if gt_caps else gt_r.get("name_en", ""))
                with torch.inference_mode():
                    im16 = Image.open(args.data_dir / gt_r["image"]).convert("RGBA")
                    grid_img = render_grid_target(im16, canvas_size=args.resolution)
                    arr = np.asarray(grid_img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
                    x_gt = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=dev, dtype=dtype)
                    lat_gt = pipe._encode_vae_image(image=x_gt, generator=None)
                    z0_gt = pipe._pack_latents(lat_gt).to(dtype)
                    gt_emb, gt_tids = pipe.encode_prompt([gt_p], device=dev, max_sequence_length=args.max_seq_len)
                s3 = sigmas_4[3]
                eps_gt = torch.randn_like(z0_gt, dtype=torch.float32)
                z_gt_t = ((1.0 - s3) * z0_gt.float() + s3 * eps_gt).to(dtype)
                v_gt_pred = transformer(
                    hidden_states=z_gt_t,
                    timestep=torch.tensor([s3], device=dev, dtype=dtype),
                    guidance=None,
                    encoder_hidden_states=gt_emb.to(dtype),
                    txt_ids=gt_tids,
                    img_ids=base_latent_ids,
                    return_dict=False,
                )[0]
                loss_gt = F.huber_loss(v_gt_pred.float(), eps_gt - z0_gt.float(), delta=0.5)
                loss = loss + args.w_gt * loss_gt
                loss_gt_val = loss_gt.item()

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite distillation loss at step {step}")
            (loss / args.grad_accum).backward()
            step_losses["total"] += loss.item() / args.grad_accum
            step_losses["traj"] += loss_traj.item() / args.grad_accum
            step_losses["roll"] += loss_roll_val / args.grad_accum
            step_losses["grid"] += loss_grid_val / args.grad_accum
            step_losses["gt"] += loss_gt_val / args.grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item()
        optimizer.step()
        ema.update(transformer, step)

        for k in acc_logs:
            acc_logs[k] += step_losses[k]

        if step % args.log_every == 0 or step == start_step + 1:
            denom = args.log_every if (step % args.log_every == 0 and step > start_step + 1) else 1
            avgs = {k: round(v / denom, 5) for k, v in acc_logs.items()}
            if step % args.log_every == 0:
                for k in acc_logs:
                    acc_logs[k] = 0.0
            elapsed = time.time() - t_start
            sps = elapsed / max(1, step - start_step)
            eta_m = sps * (args.steps - step) / 60.0
            row_log = {"step": step, **avgs, "grad_norm": round(grad_norm, 4), "lr": round(cur_lr, 7), "sps": round(sps, 2)}
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row_log) + "\n")
            print(
                f"distill {step:5d}/{args.steps} | tot={avgs['total']:.4f} (traj={avgs['traj']:.4f}, "
                f"roll={avgs['roll']:.4f}, grid={avgs['grid']:.5f}, gt={avgs['gt']:.4f}) | "
                f"grad={grad_norm:.3f} | lr={cur_lr:.2e} | {sps:.2f}s/step | ETA {eta_m:.1f}m",
                flush=True,
            )

        if (args.val_every > 0 and step % args.val_every == 0) or step == args.steps:
            with ema.apply_to(transformer):
                run_4step_validation(
                    pipe, transformer, val_prompts, args.out, step, args.resolution, args.device, dtype,
                    num_samples=args.val_samples,
                )

        if (args.save_every > 0 and step % args.save_every == 0) or step == args.steps:
            from peft.utils import get_peft_model_state_dict

            step_dir = args.out / f"checkpoint_{step:06d}"
            save_diffusers_lora(transformer, step_dir / "lora_raw")
            with ema.apply_to(transformer):
                save_diffusers_lora(transformer, step_dir / "lora_ema")
                save_diffusers_lora(transformer, args.out / "lora_student_4step_latest")
            torch.save(
                {
                    "step": step,
                    "lora_state": get_peft_model_state_dict(transformer),
                    "optimizer": optimizer.state_dict(),
                    "ema": ema.state_dict(),
                },
                resume_path,
            )
            print(f"Saved 4-step Student checkpoints -> {args.out / 'lora_student_4step_latest'}", flush=True)

    print("4-step Student distillation complete! Weights:", args.out / "lora_student_4step_latest", flush=True)


if __name__ == "__main__":
    main()
