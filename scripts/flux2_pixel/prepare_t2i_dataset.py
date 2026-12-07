"""Build the clean, deduplicated, zero-leakage 16x16 RGBA T2I item dataset for FLUX.2-klein LoRA.

Reads HDRepair v5 (3,592 pairs) + HDRepair v3 (970 pairs), deduplicates by exact 16x16
content hash, verifies grid round-trip fidelity, performs lineage-grouped train/val split,
and exports a compact Colab-ready ZIP archive.
"""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import random
import re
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

V5_ZIP = ROOT / "releases" / "MCGEN_Final_20261120_HDRepair_v5.zip"
V3_ZIP = ROOT / "releases" / "release_combined_HDRepair_v3.zip"
V5_PREFIX = "MCGEN_Final_20261120_HDRepair_v5/"

CREATIVE_OOD_PROMPTS = [
    {"tag": "ood_en_1", "lang": "en", "style": "short", "prompt": "radiation shielding module with glowing green screen"},
    {"tag": "ood_en_2", "lang": "en", "style": "short", "prompt": "green-handled golden honey dipper"},
    {"tag": "ood_en_3", "lang": "en", "style": "short", "prompt": "curved purple amethyst scimitar"},
    {"tag": "ood_en_4", "lang": "en", "style": "short", "prompt": "blue milkshake bottle with straws"},
    {"tag": "ood_en_5", "lang": "en", "style": "short", "prompt": "cyberpunk plasma scythe"},
    {"tag": "ood_zh_1", "lang": "zh", "style": "short", "prompt": "赛博朋克机械蜂蜜锤"},
    {"tag": "ood_zh_2", "lang": "zh", "style": "short", "prompt": "冰霜附魔双刃战斧"},
    {"tag": "ood_zh_3", "lang": "zh", "style": "short", "prompt": "镶嵌绿宝石的黄金王冠"},
]


def clean_text(s: str) -> str:
    return " ".join((s or "").split()).strip()


def clean_mc_desc(s: str) -> str:
    s = clean_text(s)
    s = re.sub(r"^Minecraft pixel item icon:\s*", "", s, flags=re.IGNORECASE)
    return s.strip()


def content_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()


def build_captions(row: dict) -> list[dict]:
    items = []
    seen = set()
    candidates = [
        ("en", "short", clean_text(row.get("name_en", ""))),
        ("zh", "short", clean_text(row.get("name_zh", ""))),
        ("en", "detail", clean_mc_desc(row.get("mc_annotation_en", ""))),
        ("zh", "detail", clean_mc_desc(row.get("mc_annotation_zh", ""))),
    ]
    # Also add combined short + detail for richest conditioning
    if candidates[0][2] and candidates[2][2]:
        short_en, det_en = candidates[0][2], candidates[2][2]
        if short_en.lower() not in det_en.lower():
            candidates.append(("en", "combined", f"{short_en}. {det_en}"))
    if candidates[1][2] and candidates[3][2]:
        short_zh, det_zh = candidates[1][2], candidates[3][2]
        if short_zh not in det_zh:
            candidates.append(("zh", "combined", f"{short_zh}。{det_zh}"))

    for lang, style, text in candidates:
        if text and text.lower() not in seen:
            seen.add(text.lower())
            items.append(
                {
                    "lang": lang,
                    "style": style,
                    "text": text,
                    "directional": is_caption_directional(text),
                }
            )
    return items


def lineage_key(rec: dict) -> str:
    if rec.get("project_id"):
        return f"proj:{rec['project_id']}"
    if rec.get("mod_slug"):
        return f"mod:{rec['mod_slug']}"
    # Group by normalized base English item name when no mod project_id exists
    base = re.sub(r"[^a-z0-9]+", "_", rec.get("name_en", "").lower()).strip("_")
    return f"name:{base or rec['sha256'][:12]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "flux2_t2i_items_v2")
    ap.add_argument("--blind-captions-overlay", type=Path, default=None, help="Optional Blind-MC v2 JSONL overlay keyed by id or sha256")
    ap.add_argument("--reject-ids", type=Path, default=None, help="Optional JSONL of rejected sprite ids/sha256 to exclude")
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()

    overlay_by_id: dict[str, dict] = {}
    overlay_by_sha: dict[str, dict] = {}
    if args.blind_captions_overlay and args.blind_captions_overlay.is_file():
        for line in args.blind_captions_overlay.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            ov = json.loads(line)
            if ov.get("id"):
                overlay_by_id[ov["id"]] = ov
            if ov.get("sha256"):
                overlay_by_sha[ov["sha256"]] = ov

    rejected_ids: set[str] = set()
    rejected_shas: set[str] = set()
    if args.reject_ids and args.reject_ids.is_file():
        for line in args.reject_ids.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            rj = json.loads(line)
            if rj.get("id"):
                rejected_ids.add(rj["id"])
            if rj.get("sha256"):
                rejected_shas.add(rj["sha256"])

    out_dir: Path = args.out
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    records_by_sha: dict[str, dict] = {}
    arrays_by_sha: dict[str, np.ndarray] = {}
    duplicates_merged = 0

    # 1) Read HDRepair v5 (3,592 main items)
    with zipfile.ZipFile(V5_ZIP) as z5:
        v5_rows = [
            json.loads(line)
            for line in z5.read(V5_PREFIX + "metadata/pairs_main_3592.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
        for r in v5_rows:
            raw = Image.open(io.BytesIO(z5.read(V5_PREFIX + r["mc_image"])))
            arr = to_native_16x16(raw)
            sha = content_sha256(arr)
            if sha in records_by_sha:
                duplicates_merged += 1
                continue
            arrays_by_sha[sha] = arr
            records_by_sha[sha] = {
                "id": r["sample_id"],
                "sha256": sha,
                "image": f"images/{sha}.png",
                "source": "hdrepair_v5",
                "group": r.get("group", ""),
                "batch": r.get("batch", ""),
                "project_id": "",
                "mod_slug": "",
                "name_en": clean_text(r.get("name_en", "")),
                "name_zh": clean_text(r.get("name_zh", "")),
                "mc_annotation_en": clean_mc_desc(r.get("mc_annotation_en", "")),
                "mc_annotation_zh": clean_mc_desc(r.get("mc_annotation_zh", "")),
                "hd_archive": "MCGEN_Final_20261120_HDRepair_v5.zip",
                "hd_member": V5_PREFIX + r["hd_image"],
                "captions": build_captions(r),
            }

    # 2) Read HDRepair v3 (970 variant matrix items)
    with zipfile.ZipFile(V3_ZIP) as z3:
        v3_rows = [
            json.loads(line)
            for line in z3.read("metadata/pairs.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
        v3_caps = {
            c["id"]: c
            for c in (
                json.loads(line)
                for line in z3.read("annotations/fine_captions.jsonl").decode("utf-8").splitlines()
                if line.strip()
            )
        }
        v3_prov = {
            p["id"]: p.get("provenance", {})
            for p in (
                json.loads(line)
                for line in z3.read("metadata/provenance.jsonl").decode("utf-8").splitlines()
                if line.strip()
            )
        }
        for r in v3_rows:
            raw = Image.open(io.BytesIO(z3.read(r["mc"])))
            arr = to_native_16x16(raw)
            sha = content_sha256(arr)
            cap = v3_caps.get(r["id"], {})
            prov = v3_prov.get(r["id"], {})
            merged_row = {
                "name_en": r.get("name_en", ""),
                "name_zh": r.get("name_zh", ""),
                "mc_annotation_en": cap.get("mc_annotation_en", ""),
                "mc_annotation_zh": cap.get("mc_annotation_zh", ""),
            }
            if sha in records_by_sha:
                duplicates_merged += 1
                # Enrich lineage/mod metadata if present
                if prov.get("project_id") and not records_by_sha[sha]["project_id"]:
                    records_by_sha[sha]["project_id"] = prov["project_id"]
                if prov.get("mod_slug") and not records_by_sha[sha]["mod_slug"]:
                    records_by_sha[sha]["mod_slug"] = prov["mod_slug"]
                continue
            arrays_by_sha[sha] = arr
            records_by_sha[sha] = {
                "id": r["id"],
                "sha256": sha,
                "image": f"images/{sha}.png",
                "source": "hdrepair_v3",
                "group": prov.get("variant_family", "variant_matrix"),
                "batch": "hdrepair_v3",
                "project_id": prov.get("project_id", ""),
                "mod_slug": prov.get("mod_slug", ""),
                "name_en": clean_text(merged_row["name_en"]),
                "name_zh": clean_text(merged_row["name_zh"]),
                "mc_annotation_en": clean_mc_desc(merged_row["mc_annotation_en"]),
                "mc_annotation_zh": clean_mc_desc(merged_row["mc_annotation_zh"]),
                "hd_archive": "release_combined_HDRepair_v3.zip",
                "hd_member": r["hd"],
                "captions": build_captions(merged_row),
            }

    # 2b) Apply optional sprite reject list & Blind-MC v2 caption overlay
    rejected_removed = 0
    overlay_applied = 0
    if rejected_ids or rejected_shas:
        for sha in list(records_by_sha):
            rec = records_by_sha[sha]
            if sha in rejected_shas or rec["id"] in rejected_ids:
                records_by_sha.pop(sha)
                arrays_by_sha.pop(sha, None)
                rejected_removed += 1

    if overlay_by_id or overlay_by_sha:
        for sha, rec in records_by_sha.items():
            ov = overlay_by_id.get(rec["id"]) or overlay_by_sha.get(sha)
            if not ov:
                continue
            rec["name_en"] = clean_text(ov["name_en"])
            rec["name_zh"] = clean_text(ov["name_zh"])
            rec["mc_annotation_en"] = clean_mc_desc(ov["mc_annotation_en"])
            rec["mc_annotation_zh"] = clean_mc_desc(ov["mc_annotation_zh"])
            rec["mc_annotation_basis"] = ov.get("mc_annotation_basis", "blind_mc16_hydrogen_v2")
            rec["sprite_quality"] = ov.get("sprite_quality", "good")
            rec["captions"] = build_captions(rec)
            overlay_applied += 1

    # 3) Write 16x16 PNGs & verify 100% round-trip codec fidelity
    exact_opaque_matches = 0
    total_fg_pixels = 0
    mismatched_fg_pixels = 0
    for sha, arr in arrays_by_sha.items():
        Image.fromarray(arr, mode="RGBA").save(img_dir / f"{sha}.png")
        canvas = render_grid_target(arr, canvas_size=512)
        rec_arr = extract_native_16x16(canvas)
        expected = arr.copy()
        expected[expected[..., 3] < 128] = 0
        expected[expected[..., 3] >= 128, 3] = 255
        if np.array_equal(rec_arr, expected):
            exact_opaque_matches += 1
        fg = expected[..., 3] > 0
        total_fg_pixels += int(fg.sum())
        mismatched_fg_pixels += int((rec_arr[fg] != expected[fg]).any(axis=-1).sum())

    # 4) Lineage-grouped deterministic train/val split
    groups = defaultdict(list)
    for sha in sorted(records_by_sha):
        rec = records_by_sha[sha]
        groups[lineage_key(rec)].append(rec)

    rng = random.Random(args.seed)
    group_keys = list(groups.keys())
    rng.shuffle(group_keys)

    target_val = max(1, int(round(len(records_by_sha) * args.val_fraction)))
    val_records, train_records = [], []
    for gk in group_keys:
        bucket = groups[gk]
        if len(val_records) < target_val and len(bucket) <= max(12, target_val // 4):
            val_records.extend(bucket)
        else:
            train_records.extend(bucket)

    # Sanity-check zero SHA overlap
    train_shas = {r["sha256"] for r in train_records}
    val_shas = {r["sha256"] for r in val_records}
    assert train_shas.isdisjoint(val_shas), "Train/val SHA leakage detected!"

    def write_jsonl(path: Path, rows: list[dict]):
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "train.jsonl", train_records)
    write_jsonl(out_dir / "val.jsonl", val_records)

    # 5) Curated 24-prompt evaluation suite (16 held-out val + 8 creative OOD)
    val_sample = val_records.copy()
    rng.shuffle(val_sample)
    eval_prompts = []
    for idx, r in enumerate(val_sample[:8]):
        eval_prompts.append(
            {
                "tag": f"val_en_short_{idx:02d}",
                "lang": "en",
                "style": "short",
                "prompt": r["name_en"],
                "target_image": r["image"],
                "target_sha256": r["sha256"],
            }
        )
    for idx, r in enumerate(val_sample[8:12]):
        eval_prompts.append(
            {
                "tag": f"val_zh_short_{idx:02d}",
                "lang": "zh",
                "style": "short",
                "prompt": r["name_zh"],
                "target_image": r["image"],
                "target_sha256": r["sha256"],
            }
        )
    for idx, r in enumerate(val_sample[12:16]):
        eval_prompts.append(
            {
                "tag": f"val_en_detail_{idx:02d}",
                "lang": "en",
                "style": "detail",
                "prompt": r["mc_annotation_en"] or r["name_en"],
                "target_image": r["image"],
                "target_sha256": r["sha256"],
            }
        )
    eval_prompts.extend(CREATIVE_OOD_PROMPTS)
    (out_dir / "val_prompts.json").write_text(
        json.dumps(eval_prompts, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "total_unique_items": len(records_by_sha),
        "duplicates_merged": duplicates_merged,
        "rejected_sprites_removed": rejected_removed,
        "blind_mc_overlay_applied": overlay_applied,
        "train_count": len(train_records),
        "val_count": len(val_records),
        "lineage_groups": len(groups),
        "sources": {
            "hdrepair_v5": sum(1 for r in records_by_sha.values() if r["source"] == "hdrepair_v5"),
            "hdrepair_v3": sum(1 for r in records_by_sha.values() if r["source"] == "hdrepair_v3"),
        },
        "codec_roundtrip": {
            "exact_sprite_matches": exact_opaque_matches,
            "exact_sprite_rate": round(exact_opaque_matches / len(records_by_sha), 6),
            "total_fg_pixels": total_fg_pixels,
            "mismatched_fg_pixels": mismatched_fg_pixels,
            "fg_pixel_accuracy": round(1.0 - mismatched_fg_pixels / max(1, total_fg_pixels), 6),
        },
        "eval_prompts": len(eval_prompts),
        "seed": args.seed,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # 6) Package compact Colab-ready ZIP
    if not args.no_zip:
        zip_path = out_dir.parent / f"{out_dir.name}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for p in sorted(out_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(out_dir.parent).as_posix())
        size_mb = zip_path.stat().st_size / (1024 * 1024)
        print(f"\nPackaged Colab-ready dataset: {zip_path} ({size_mb:.2f} MiB)")


if __name__ == "__main__":
    main()
