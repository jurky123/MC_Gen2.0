"""Build the expanded two-tier v3 16x16 RGBA T2I dataset for FLUX.2-klein Teacher + 4-Step Distillation.

Combines:
  1. Frozen `flux2_t2i_items_v2` Gold core (4,284 train / 225 val)
  2. Newly M2 Blind-MC cleaned Tier-A Gold items (5.5K mini or 10.5K full) + cleaned `val_v3_new` (~275)
  3. Disjoint Tier-B Silver clean short-English broad replay items (up to 15,000)

Exports `train.jsonl`, `val.jsonl`, `val_prompts.json` (24 frozen v2 + 12 new category-stress prompts),
`summary.json`, `images/<sha256>.png`, and a compact Hugging Face-ready ZIP archive.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mcgen.flux2_pixel import (  # noqa: E402
    extract_native_16x16,
    is_caption_directional,
    render_grid_target,
    to_native_16x16,
)

V3_EXTRA_OOD_PROMPTS = [
    {"tag": "v3_zh_lava_sword", "lang": "zh", "style": "short", "prompt": "熔岩核心黑曜石巨剑"},
    {"tag": "v3_zh_star_potion", "lang": "zh", "style": "short", "prompt": "装满星光的玻璃魔法药水瓶"},
    {"tag": "v3_zh_watch", "lang": "zh", "style": "short", "prompt": "青铜蒸汽朋克怀表"},
    {"tag": "v3_zh_tea", "lang": "zh", "style": "short", "prompt": "透明玻璃杯装的蜜桃冰茶"},
    {"tag": "v3_zh_backpack", "lang": "zh", "style": "short", "prompt": "带黄铜扣的深棕色探险者背包"},
    {"tag": "v3_zh_ring", "lang": "zh", "style": "short", "prompt": "镶嵌蓝宝石的精致黄金戒指"},
    {"tag": "v3_en_cake", "lang": "en", "style": "short", "prompt": "strawberry cream cake slice on a white plate"},
    {"tag": "v3_en_lantern", "lang": "en", "style": "short", "prompt": "glowing emerald lantern with iron cage"},
    {"tag": "v3_en_katana", "lang": "en", "style": "short", "prompt": "red cherry blossom katana"},
    {"tag": "v3_en_jetpack", "lang": "en", "style": "short", "prompt": "orange brass mechanical jetpack"},
    {"tag": "v3_en_harp", "lang": "en", "style": "short", "prompt": "golden wooden harp with glowing strings"},
    {"tag": "v3_en_terrarium", "lang": "en", "style": "short", "prompt": "glass bottle containing a tiny green glowing mushroom"},
]


def clean_text(s: str) -> str:
    return " ".join((s or "").split()).strip()


def clean_mc_desc(s: str) -> str:
    s = clean_text(s)
    s = re.sub(r"^Minecraft pixel item icon:\s*", "", s, flags=re.IGNORECASE)
    return s.strip()


def build_bilingual_captions(name_en: str, name_zh: str, desc_en: str, desc_zh: str) -> list[dict]:
    items = []
    seen = set()
    candidates = [
        ("en", "short", clean_text(name_en)),
        ("zh", "short", clean_text(name_zh)),
        ("en", "detail", clean_mc_desc(desc_en)),
        ("zh", "detail", clean_mc_desc(desc_zh)),
    ]
    if candidates[0][2] and candidates[2][2]:
        se, de = candidates[0][2], candidates[2][2]
        if se.lower() not in de.lower():
            candidates.append(("en", "combined", f"{se}. {de}"))
    if candidates[1][2] and candidates[3][2]:
        sz, dz = candidates[1][2], candidates[3][2]
        if sz not in dz:
            candidates.append(("zh", "combined", f"{sz}。{dz}"))

    for lang, style, text in candidates:
        if text and text.lower() not in seen:
            seen.add(text.lower())
            items.append({"lang": lang, "style": style, "text": text, "directional": is_caption_directional(text)})
    return items


def load_blind_mc_map(results_path: Path) -> dict[str, dict]:
    """Load Blind-MC caption records keyed by id or sha256 from a shard dir or JSONL file."""
    by_key: dict[str, dict] = {}
    if results_path.is_dir():
        for sp in sorted(results_path.glob("shard_*.json")):
            data = json.loads(sp.read_text(encoding="utf-8"))
            for it in data.get("items", []):
                if it.get("id"):
                    by_key[it["id"]] = it
                if it.get("sha256"):
                    by_key[it["sha256"]] = it
    elif results_path.is_file():
        for line in results_path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            it = json.loads(line)
            if it.get("id"):
                by_key[it["id"]] = it
            if it.get("sha256"):
                by_key[it["sha256"]] = it
    else:
        raise FileNotFoundError(f"Blind-MC results not found: {results_path}")
    return by_key


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v2-dir", type=Path, default=ROOT / "data" / "flux2_t2i_items_v2")
    ap.add_argument("--mining-dir", type=Path, default=ROOT / "data" / "v3_mining")
    ap.add_argument("--blind-mc-results", type=Path, required=True, help="Directory of shard_*.json or merged Blind-MC JSONL")
    ap.add_argument("--variant", choices=("mini", "full"), default="mini")
    ap.add_argument("--silver-limit", type=int, default=15000)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "flux2_t2i_items_v3_mini")
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()

    out_dir: Path = args.out
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    blind_map = load_blind_mc_map(args.blind_mc_results)
    print(f"Loaded {len(blind_map):,} Blind-MC result keys from {args.blind_mc_results}", flush=True)

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    seen_train_shas: set[str] = set()
    seen_val_shas: set[str] = set()
    stats = Counter()

    def copy_image(src_png: Path, sha: str) -> str:
        dst = img_dir / f"{sha}.png"
        if not dst.is_file():
            shutil.copy2(src_png, dst)
        return f"images/{sha}.png"

    # 1) Absorb frozen v2 Gold train + val verbatim
    for split_name, target_list, seen_set in (
        ("train.jsonl", train_rows, seen_train_shas),
        ("val.jsonl", val_rows, seen_val_shas),
    ):
        for line in (args.v2_dir / split_name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            sha = r["sha256"]
            r["tier"] = "gold"
            r["dataset_version"] = "v2_frozen"
            r["image"] = copy_image(args.v2_dir / r["image"], sha)
            target_list.append(r)
            seen_set.add(sha)
            stats[f"v2_{split_name.replace('.jsonl', '')}"] += 1

    # 2) Absorb Blind-MC cleaned val_v3_new
    mining_img_dir = args.mining_dir / "images"
    val_new_raw = [json.loads(l) for l in (args.mining_dir / "val_v3_new.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for idx, r in enumerate(val_new_raw):
        sha = r["sha256"]
        rid = f"v3val_{idx:04d}_{sha[:10]}"
        bm = blind_map.get(rid) or blind_map.get(sha)
        if bm is None:
            stats["val_new_missing_caption"] += 1
            continue
        if bm.get("sprite_quality") == "reject":
            stats["val_new_rejected"] += 1
            continue
        caps = build_bilingual_captions(
            bm.get("name_en", ""), bm.get("name_zh", ""),
            bm.get("mc_annotation_en", ""), bm.get("mc_annotation_zh", ""),
        )
        if len(caps) < 2:
            stats["val_new_empty_caption"] += 1
            continue
        if sha in seen_train_shas or sha in seen_val_shas:
            continue
        seen_val_shas.add(sha)
        val_rows.append({
            "id": rid,
            "sha256": sha,
            "image": copy_image(mining_img_dir / f"{sha}.png", sha),
            "source": r["source"],
            "tier": "gold",
            "category": r.get("category", "misc_unique"),
            "dataset_version": "v3_blind_mc",
            "project_id": r.get("project_id", ""),
            "mod_slug": r.get("mod_slug", ""),
            "name_en": clean_text(bm.get("name_en", "")),
            "name_zh": clean_text(bm.get("name_zh", "")),
            "mc_annotation_en": clean_mc_desc(bm.get("mc_annotation_en", "")),
            "mc_annotation_zh": clean_mc_desc(bm.get("mc_annotation_zh", "")),
            "captions": caps,
        })
        stats["v3_val_new_kept"] += 1

    # 3) Absorb Blind-MC cleaned Tier-A Gold train
    gold_file = "tier_a_gold_candidates_mini.jsonl" if args.variant == "mini" else "tier_a_gold_candidates_full.jsonl"
    gold_raw = [json.loads(l) for l in (args.mining_dir / gold_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    for idx, r in enumerate(gold_raw):
        sha = r["sha256"]
        rid = f"v3gold_{idx:05d}_{sha[:10]}"
        bm = blind_map.get(rid) or blind_map.get(sha)
        if bm is None:
            stats["gold_missing_caption"] += 1
            continue
        if bm.get("sprite_quality") == "reject":
            stats["gold_rejected"] += 1
            continue
        caps = build_bilingual_captions(
            bm.get("name_en", ""), bm.get("name_zh", ""),
            bm.get("mc_annotation_en", ""), bm.get("mc_annotation_zh", ""),
        )
        if len(caps) < 2:
            stats["gold_empty_caption"] += 1
            continue
        if sha in seen_train_shas or sha in seen_val_shas:
            continue
        seen_train_shas.add(sha)
        train_rows.append({
            "id": rid,
            "sha256": sha,
            "image": copy_image(mining_img_dir / f"{sha}.png", sha),
            "source": r["source"],
            "tier": "gold",
            "category": r.get("category", "misc_unique"),
            "dataset_version": "v3_blind_mc",
            "project_id": r.get("project_id", ""),
            "mod_slug": r.get("mod_slug", ""),
            "name_en": clean_text(bm.get("name_en", "")),
            "name_zh": clean_text(bm.get("name_zh", "")),
            "mc_annotation_en": clean_mc_desc(bm.get("mc_annotation_en", "")),
            "mc_annotation_zh": clean_mc_desc(bm.get("mc_annotation_zh", "")),
            "captions": caps,
        })
        stats["v3_gold_new_kept"] += 1

    # 4) Absorb disjoint Tier-B Silver broad replay
    silver_raw = [json.loads(l) for l in (args.mining_dir / "tier_b_silver.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for idx, r in enumerate(silver_raw[: args.silver_limit]):
        sha = r["sha256"]
        if sha in seen_train_shas or sha in seen_val_shas:
            continue
        cap = clean_text(r.get("silver_caption", ""))
        if not cap:
            continue
        seen_train_shas.add(sha)
        train_rows.append({
            "id": f"v3silver_{idx:05d}_{sha[:10]}",
            "sha256": sha,
            "image": copy_image(mining_img_dir / f"{sha}.png", sha),
            "source": r["source"],
            "tier": "silver",
            "category": r.get("category", "misc_unique"),
            "dataset_version": "v3_silver",
            "project_id": r.get("project_id", ""),
            "mod_slug": r.get("mod_slug", ""),
            "name_en": cap,
            "name_zh": "",
            "mc_annotation_en": "",
            "mc_annotation_zh": "",
            "captions": [{"lang": "en", "style": "short", "text": cap, "directional": is_caption_directional(cap)}],
        })
        stats["v3_silver_kept"] += 1

    # Hard zero-leakage assertion
    assert not (seen_train_shas & seen_val_shas), "LEAKAGE detected between train and val!"

    # 5) Codec round-trip sanity audit (sample 500 new items)
    fg_total = fg_bad = exact_ok = 0
    sample_audit = [r for r in train_rows if r.get("dataset_version") != "v2_frozen"][:500]
    for r in sample_audit:
        orig = to_native_16x16(Image.open(out_dir / r["image"]))
        rec = extract_native_16x16(render_grid_target(orig, canvas_size=512))
        if np.array_equal(orig, rec):
            exact_ok += 1
        fg = orig[..., 3] >= 128
        fg_total += int(fg.sum())
        fg_bad += int(((orig[fg] != rec[fg]).any(axis=-1)).sum())

    # 6) Build 36-prompt evaluation suite (24 frozen v2 + 12 new v3 stress prompts)
    v2_val_prompts = json.loads((args.v2_dir / "val_prompts.json").read_text(encoding="utf-8"))
    val_prompts = v2_val_prompts + V3_EXTRA_OOD_PROMPTS

    def write_jsonl(path: Path, rows: list[dict]):
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "val.jsonl", val_rows)
    (out_dir / "val_prompts.json").write_text(json.dumps(val_prompts, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "variant": args.variant,
        "train_total": len(train_rows),
        "train_gold": sum(1 for r in train_rows if r["tier"] == "gold"),
        "train_silver": sum(1 for r in train_rows if r["tier"] == "silver"),
        "val_total": len(val_rows),
        "val_prompts_count": len(val_prompts),
        "stats": dict(stats),
        "codec_roundtrip_sample_500": {
            "checked": len(sample_audit),
            "exact_rate": round(exact_ok / max(1, len(sample_audit)), 6),
            "fg_pixel_accuracy": round(1.0 - fg_bad / max(1, fg_total), 6),
        },
        "zero_leakage_verified": True,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("V3 DATASET BUILT:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    if not args.no_zip:
        zip_path = out_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for p in sorted(out_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=f"{out_dir.name}/{p.relative_to(out_dir).as_posix()}")
        h = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        print(f"Packed ZIP -> {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MiB, sha256={h})", flush=True)


if __name__ == "__main__":
    main()
