"""Stage 2: Generate CFG=4.0 coupled ODE Teacher trajectories for 4-step Student distillation.

Loads `FLUX.2-klein-base-4B`, fuses the Stage 1 EMA Teacher LoRA, samples diverse prompts
(55% Tier-A Gold EN/ZH short+detail+combined, 25% Tier-B Silver, 20% synthetic bilingual OOD),
runs 24-step CFG=4.0 ODE integration from deterministic noise `z_1(seed)`, filters out any
rare Teacher outlier with `inner_cell_std > max_inner_std` or empty foreground, and writes a
compact disk-backed bf16 memmap (`z0_teacher.bf16.mmap`, ~2.5 GiB for 10,000 trajectories)
plus `manifest.jsonl` with full `--resume` support.
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[2]
if (ROOT / "src").is_dir():
    sys.path.insert(0, str(ROOT / "src"))

from mcgen.flux2_pixel import (  # noqa: E402
    DEFAULT_CANVAS_SIZE,
    compute_empirical_mu,
    extract_native_16x16,
    format_t2i_prompt,
    grid_purity_metrics,
    load_ui_font,
    sample_packed_noise,
    upscale_nearest,
)

DEFAULT_BASE_MODEL = "black-forest-labs/FLUX.2-klein-base-4B"

# Bilingual compositional OOD pool (material x modifier x item form) so 4-step Student stays strong OOD
OOD_EN_MOD = [
    "glowing", "frost enchanted", "molten lava", "cyberpunk neon", "steampunk brass",
    "ancient mossy", "crystal", "starlight", "void purple", "golden gilded",
    "emerald inlaid", "celestial", "toxic green", "cherry blossom", "shadow obsidian",
    "solar amber", "silver filigreed", "royal sapphire", "rusty iron", "candy striped",
]
OOD_EN_ITEM = [
    "warhammer", "scimitar", "katana", "battle axe", "crossbow", "scythe", "dagger",
    "knight helmet", "crown", "shield", "ring", "amulet", "potion bottle", "magic orb",
    "spellbook", "lantern", "pocket watch", "hourglass", "compass", "gear module",
    "backpack", "treasure chest", "music box", "ocarina", "harp", "honey dipper",
    "strawberry cake slice", "milkshake bottle", "energy core", "plasma wrench",
    "jetpack", "key", "chalice", "crystal wand", "mechanical gauntlet", "butterfly jar",
]
OOD_ZH_MOD = [
    "冰霜附魔", "熔岩核心", "赛博朋克机械", "蒸汽朋克青铜", "镶嵌绿宝石的黄金",
    "星光璀璨的", "紫水晶雕花", "暗影黑曜石", "剧毒荧光绿", "樱花粉色",
    "远古苔藓石质", "鎏金红宝石", "蓝宝石水晶", "红石能量", "秘银符文",
    "琥珀蜂蜜", "霓虹等离子", "翡翠玉石", "皇家白银", "糖果条纹",
]
OOD_ZH_ITEM = [
    "双刃战斧", "弯刀", "武士刀", "重战锤", "十字弩", "镰刀", "匕首",
    "骑士头盔", "王冠", "盾牌", "戒指", "护符", "玻璃药水瓶", "魔法球",
    "法术书", "铁笼灯笼", "怀表", "沙漏", "罗盘", "五角齿轮",
    "探险背包", "宝箱", "陶笛", "竖琴", "蜂蜜锤", "草莓奶油蛋糕",
    "能量核心", "机械扳手", "喷气背包", "雕花钥匙", "圣杯", "法杖",
    "手甲", "蝴蝶玻璃罐", "辐射屏蔽模块", "蜜桃冰茶杯",
]


def sample_dataset_prompt(row: dict, rng: random.Random) -> str:
    caps = row.get("captions", [])
    if not caps:
        return str(row.get("name_en") or row.get("name_zh") or "").strip()
    return str(rng.choice(caps)["text"]).strip()


def build_prompt_schedule(
    train_rows: list[dict],
    num_samples: int,
    seed: int,
    gold_frac: float = 0.55,
    silver_frac: float = 0.25,
) -> list[dict]:
    rng = random.Random(seed)
    gold_rows = [r for r in train_rows if r.get("tier", "gold") != "silver"]
    silver_rows = [r for r in train_rows if r.get("tier", "gold") == "silver"]
    if not silver_rows:
        gold_frac = gold_frac + silver_frac
        silver_frac = 0.0

    n_gold = int(round(num_samples * gold_frac))
    n_silver = int(round(num_samples * silver_frac))
    n_ood = max(0, num_samples - n_gold - n_silver)

    schedule = []
    for _ in range(n_gold):
        row = gold_rows[rng.randrange(len(gold_rows))]
        schedule.append({"prompt": sample_dataset_prompt(row, rng), "bucket": "gold"})
    for _ in range(n_silver):
        row = silver_rows[rng.randrange(len(silver_rows))]
        schedule.append({"prompt": sample_dataset_prompt(row, rng), "bucket": "silver"})
    for i in range(n_ood):
        if i % 2 == 0:
            p = f"{rng.choice(OOD_EN_MOD)} {rng.choice(OOD_EN_ITEM)}"
            schedule.append({"prompt": p, "bucket": "ood_en"})
        else:
            p = f"{rng.choice(OOD_ZH_MOD)}{rng.choice(OOD_ZH_ITEM)}"
            schedule.append({"prompt": p, "bucket": "ood_zh"})

    rng.shuffle(schedule)
    # Assign deterministic per-trajectory noise seeds
    for idx, item in enumerate(schedule):
        item["sched_idx"] = idx
        item["seed"] = seed * 1000 + idx + 17
    return schedule


def fast_fuse_lora_safetensors(transformer: torch.nn.Module, lora_path: Path, scale: float, device: str):
    from safetensors import safe_open

    sf = lora_path if lora_path.is_file() else (lora_path / "pytorch_lora_weights.safetensors")
    if not sf.is_file():
        raise FileNotFoundError(f"Teacher LoRA safetensors not found at {sf}")
    named = dict(transformer.named_modules())
    dev = torch.device(device)
    fused = 0
    with safe_open(str(sf), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        a_keys = [k for k in keys if k.endswith(".lora_A.weight")]
        with torch.no_grad():
            for ak in a_keys:
                bk = ak[: -len(".lora_A.weight")] + ".lora_B.weight"
                mod_name = ak[: -len(".lora_A.weight")]
                if mod_name.startswith("transformer."):
                    mod_name = mod_name[len("transformer.") :]
                mod = named[mod_name]
                A = f.get_tensor(ak).to(device=dev, dtype=torch.float32)
                B = f.get_tensor(bk).to(device=dev, dtype=torch.float32)
                alpha_k = ak[: -len(".lora_A.weight")] + ".alpha"
                rank = A.shape[0]
                alpha = float(f.get_tensor(alpha_k).item()) if alpha_k in keys else float(rank)
                delta = torch.matmul(B, A).mul_((alpha / rank) * scale)
                w = mod.weight.data.to(device=dev, dtype=torch.float32)
                w.add_(delta)
                mod.weight.data.copy_(w.to(device=mod.weight.device, dtype=mod.weight.dtype))
                del A, B, delta, w
                fused += 1
    torch.cuda.empty_cache()
    print(f"Fused {fused} Teacher LoRA layers (scale={scale}) into {DEFAULT_BASE_MODEL}.", flush=True)


@torch.no_grad()
def teacher_ode_batch(
    pipe,
    prompts: list[str],
    seeds: list[int],
    neg_embed: torch.Tensor,
    neg_txt_ids: torch.Tensor,
    resolution: int,
    steps: int,
    guidance: float,
    max_seq_len: int,
    device: str,
    dtype: torch.dtype,
):
    """Run batched 24-step CFG=4.0 Teacher ODE from deterministic packed z_1(seed) -> (z_0_packed, pil_images)."""
    from diffusers.pipelines.flux2.pipeline_flux2_klein import retrieve_timesteps

    dev = torch.device(device)
    B = len(prompts)
    seq_len = (resolution // 16) ** 2
    packed_ch = pipe.transformer.config.in_channels

    pos_embeds, pos_txt_ids = pipe.encode_prompt(prompts, device=dev, max_sequence_length=max_seq_len)
    pos_embeds = pos_embeds.to(dtype=dtype)
    neg_batch = neg_embed.expand(B, -1, -1).contiguous().to(dtype=dtype)
    neg_ids_b = neg_txt_ids.expand(B, -1, -1).contiguous()

    # Exact deterministic initial noise z_1 shared with Stage 3!
    latents = torch.cat([sample_packed_noise(s, seq_len, packed_ch, dev, dtype) for s in seeds], dim=0)
    latent_h = 2 * (resolution // (pipe.vae_scale_factor * 2))
    latent_w = 2 * (resolution // (pipe.vae_scale_factor * 2))
    dummy_unpacked = torch.empty((B, packed_ch, latent_h // 2, latent_w // 2), device=dev, dtype=dtype)
    latent_ids = pipe._prepare_latent_ids(dummy_unpacked).to(dev)

    sigmas = np.linspace(1.0, 1.0 / steps, steps)
    if hasattr(pipe.scheduler.config, "use_flow_sigmas") and pipe.scheduler.config.use_flow_sigmas:
        sigmas = None
    mu = compute_empirical_mu(image_seq_len=seq_len, num_steps=steps)
    timesteps, _ = retrieve_timesteps(pipe.scheduler, steps, dev, sigmas=sigmas, mu=mu)
    if hasattr(pipe.scheduler, "set_begin_index"):
        pipe.scheduler.set_begin_index(0)

    enc_in = torch.cat([pos_embeds, neg_batch], dim=0)
    txt_in = torch.cat([pos_txt_ids, neg_ids_b], dim=0)
    img_in = torch.cat([latent_ids, latent_ids], dim=0)

    for t in timesteps:
        lat_in = torch.cat([latents, latents], dim=0).to(dtype)
        ts_in = t.expand(2 * B).to(dtype) / 1000.0
        out = pipe.transformer(
            hidden_states=lat_in,
            timestep=ts_in,
            guidance=None,
            encoder_hidden_states=enc_in,
            txt_ids=txt_in,
            img_ids=img_in,
            return_dict=False,
        )[0]
        pred_pos, pred_neg = out[:, :seq_len, :].chunk(2, dim=0)
        noise_pred = pred_neg + guidance * (pred_pos - pred_neg)
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    # Save exact packed z0_teacher BEFORE unpacking/VAE decode
    z0_packed_cpu = latents.detach().to(device="cpu", dtype=torch.bfloat16)

    # Decode for purity verification
    unpacked = pipe._unpack_latents_with_ids(latents, latent_ids, latent_h // 2, latent_w // 2)
    bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(unpacked.device, unpacked.dtype)
    bn_std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(
        unpacked.device, unpacked.dtype
    )
    dec_in = pipe._unpatchify_latents(unpacked * bn_std + bn_mean)
    imgs = []
    for bi in range(B):
        dec = pipe.vae.decode(dec_in[bi : bi + 1].to(dev), return_dict=False)[0]
        imgs.append(pipe.image_processor.postprocess(dec, output_type="pil")[0])
    return z0_packed_cpu, imgs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True, help="v3 dataset dir (train.jsonl)")
    ap.add_argument("--teacher-lora", type=Path, required=True, help="Stage 1 Teacher EMA LoRA dir or .safetensors")
    ap.add_argument("--out", type=Path, required=True, help="Output dir for z0_teacher.bf16.mmap + manifest.jsonl")
    ap.add_argument("--model-id", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--num-samples", type=int, default=10000, help="Target number of purity-verified Teacher trajectories")
    ap.add_argument("--batch-size", type=int, default=8, help="Batch size (16 on A100 80GB, 4 on 24GB 4090/L4)")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--guidance", type=float, default=4.0)
    ap.add_argument("--resolution", type=int, default=DEFAULT_CANVAS_SIZE)
    ap.add_argument("--max-seq-len", type=int, default=160)
    ap.add_argument("--max-inner-std", type=float, default=1.8, help="Reject rare Teacher outliers above this grid std")
    ap.add_argument("--min-fg-pixels", type=int, default=12, help="Reject nearly empty sprites")
    ap.add_argument("--text-encoder-8bit", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    train_rows = [json.loads(l) for l in (args.data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    # Oversample schedule by 12% so purity filtering still hits target num_samples cleanly
    schedule = build_prompt_schedule(train_rows, int(args.num_samples * 1.12) + 64, seed=args.seed)

    manifest_path = args.out / "manifest.jsonl"
    mmap_path = args.out / "z0_teacher.bf16.mmap"
    meta_path = args.out / "meta.json"

    seq_len = (args.resolution // 16) ** 2
    packed_ch = 128

    kept_rows = []
    start_sched_idx = 0
    if args.resume and manifest_path.is_file() and mmap_path.is_file():
        kept_rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if kept_rows:
            start_sched_idx = max(r["sched_idx"] for r in kept_rows) + 1
            print(f"Resuming Stage 2: {len(kept_rows)}/{args.num_samples} kept (next sched_idx={start_sched_idx})", flush=True)

    mm_mode = "r+" if (args.resume and mmap_path.is_file() and kept_rows) else "w+"
    z0_mm = np.memmap(mmap_path, dtype=np.uint16, mode=mm_mode, shape=(args.num_samples, seq_len, packed_ch))

    from diffusers import Flux2KleinPipeline

    dtype = torch.bfloat16
    pipe = Flux2KleinPipeline.from_pretrained(args.model_id, torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=True)
    fast_fuse_lora_safetensors(pipe.transformer, args.teacher_lora, args.lora_scale, args.device)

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
    pipe.text_encoder.eval()
    pipe.transformer.to(args.device, dtype=dtype).eval()
    pipe.vae.to(args.device, dtype=dtype).eval()

    with torch.inference_mode():
        neg_embed, neg_txt_ids = pipe.encode_prompt([""], device=args.device, max_sequence_length=args.max_seq_len)

    t0 = time.time()
    dropped_purity = 0
    dropped_empty = 0
    preview_thumbs = []
    cursor = start_sched_idx
    kept_count = len(kept_rows)

    with manifest_path.open("a" if kept_rows else "w", encoding="utf-8") as mf:
        while kept_count < args.num_samples and cursor < len(schedule):
            need = min(args.batch_size, args.num_samples - kept_count, len(schedule) - cursor)
            batch_items = schedule[cursor : cursor + need]
            cursor += len(batch_items)

            prompts_fmt = [format_t2i_prompt(it["prompt"]) for it in batch_items]
            seeds = [it["seed"] for it in batch_items]

            z0_batch, imgs = teacher_ode_batch(
                pipe=pipe,
                prompts=prompts_fmt,
                seeds=seeds,
                neg_embed=neg_embed,
                neg_txt_ids=neg_txt_ids,
                resolution=args.resolution,
                steps=args.steps,
                guidance=args.guidance,
                max_seq_len=args.max_seq_len,
                device=args.device,
                dtype=dtype,
            )

            for bi, (it, img) in enumerate(zip(batch_items, imgs)):
                if kept_count >= args.num_samples:
                    break
                purity = grid_purity_metrics(img)
                rgba16 = extract_native_16x16(img)
                fg_px = int((rgba16[..., 3] >= 128).sum())
                if purity["inner_cell_std"] > args.max_inner_std:
                    dropped_purity += 1
                    continue
                if fg_px < args.min_fg_pixels:
                    dropped_empty += 1
                    continue

                u16 = z0_batch[bi].contiguous().view(torch.uint16).numpy()
                z0_mm[kept_count] = u16
                rec = {
                    "idx": kept_count,
                    "sched_idx": it["sched_idx"],
                    "seed": it["seed"],
                    "prompt": it["prompt"],
                    "formatted_prompt": prompts_fmt[bi],
                    "bucket": it["bucket"],
                    "inner_cell_std": purity["inner_cell_std"],
                    "fg_pixels": fg_px,
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if len(preview_thumbs) < 32:
                    preview_thumbs.append((it["prompt"], purity["inner_cell_std"], upscale_nearest(rgba16, scale=8)))
                kept_count += 1

            if kept_count % max(args.batch_size * 10, 80) < args.batch_size or kept_count >= args.num_samples:
                z0_mm.flush()
                mf.flush()
                dt = max(time.time() - t0, 1e-3)
                rate = max(1, kept_count - len(kept_rows)) / dt
                eta_m = (args.num_samples - kept_count) / max(rate, 1e-4) / 60.0
                print(
                    f"[Stage 2] kept={kept_count}/{args.num_samples} | dropped(std={dropped_purity}, fg={dropped_empty}) | "
                    f"{rate:.2f} traj/s | ETA {eta_m:.1f}m",
                    flush=True,
                )

    z0_mm.flush()
    meta = {
        "model_id": args.model_id,
        "teacher_lora": str(args.teacher_lora),
        "lora_scale": args.lora_scale,
        "steps": args.steps,
        "guidance": args.guidance,
        "resolution": args.resolution,
        "seq_len": seq_len,
        "packed_ch": packed_ch,
        "count": kept_count,
        "max_inner_std": args.max_inner_std,
        "dropped_purity": dropped_purity,
        "dropped_empty": dropped_empty,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save 32-item visual sanity sheet of cached Teacher outputs
    if preview_thumbs:
        cols = 8
        rows_n = math.ceil(len(preview_thumbs) / cols)
        sheet = Image.new("RGB", (cols * 144 + 16, rows_n * 164 + 36), (18, 20, 26))
        draw = ImageDraw.Draw(sheet)
        fl = load_ui_font(11)
        draw.text((12, 10), f"Stage 2 Teacher Trajectory Cache Preview ({kept_count} kept, std<={args.max_inner_std})", fill=(235, 240, 250), font=load_ui_font(13))
        for i, (p, std_v, im8) in enumerate(preview_thumbs):
            r, c = divmod(i, cols)
            x0, y0 = 12 + c * 144, 34 + r * 164
            sheet.paste(im8, (x0, y0), mask=im8.getchannel("A"))
            draw.text((x0, y0 + 130), f"std={std_v:.2f}", fill=(160, 220, 255), font=fl)
            draw.text((x0, y0 + 144), p[:18], fill=(210, 215, 225), font=fl)
        sheet.save(args.out / "teacher_preview_32.png")

    print(f"Stage 2 complete! {kept_count} trajectories saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
