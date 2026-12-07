"""Antigravity Hydrogen (Model='flash') batch blind-MC captioning & pair auditing kit.

Subcommands:
  scan             Deterministic pixel + caption + alpha-hole + EN/ZH parity pre-scan on JSONL.
  pack-blind-mc    Pack items into 4-per-sheet multi-bg BLIND-MC sheets (NO HD shown!) + worker shards.
  pack-pair-audit  Pack items into 4-per-sheet HD+MC pair audit sheets + worker shards.
  merge-validate   Merge worker JSON outputs, enforce all v3 quality gates, emit clean + retry lists.
  grade-canary     Grade worker predictions against golden canary ground truth.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcgen_pipeline.prompt_policy import (
    validate_bilingual_pair,
    validate_caption,
    validate_hd_mc_independence,
    validate_mc_against_alpha,
    validate_name_caption_consistency,
)
from mcgen_pipeline.quality_gate import (
    _checker_bg,
    _composite_on,
    _format_audit_summary,
    _load_font,
    alpha_audit,
    grade_canary,
    load_rgba,
    mc_sprite_audit,
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records), encoding='utf-8')


def _resolve(root: Path, val: str | None) -> Path | None:
    if not val:
        return None
    p = Path(val)
    return p if p.is_absolute() else (root / p).resolve()


def _mc_path(row: dict, root: Path) -> Path | None:
    return _resolve(root, row.get('source_mc') or row.get('mc_image') or row.get('mc') or row.get('mc_path'))


def _hd_path(row: dict, root: Path) -> Path | None:
    return _resolve(root, row.get('source_hd') or row.get('hd_image') or row.get('hd') or row.get('hd_path'))


def _item_id(row: dict, idx: int) -> str:
    return str(row.get('sample_id') or row.get('id') or f'ITEM_{idx:05d}')


def render_blind_mc_sheet(items: list[dict], out_path: Path) -> Path:
    """Render up to 4 items per sheet in BLIND-MC mode (NO HD image shown!)."""
    row_h = 260
    width = 1040
    canvas = Image.new('RGB', (width, row_h * len(items) + 12), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    title_f = _load_font(18)
    small_f = _load_font(13)

    for idx, item in enumerate(items):
        y0 = 8 + idx * row_h
        rgba = load_rgba(item['mc_abs'])
        audit = item['mc_audit']
        draw.rectangle((8, y0, width - 8, y0 + row_h - 8), fill=(255, 255, 255), outline=(190, 190, 190))
        draw.text((18, y0 + 6), f"ID: {item['id']} | {_format_audit_summary(audit)}", fill=(15, 15, 15), font=title_f)

        mc_192 = rgba.resize((192, 192), Image.Resampling.NEAREST)
        panels = [
            ('Checker (12x NN)', _composite_on(mc_192, _checker_bg((192, 192), cell=12)), 18),
            ('Pure White BG', _composite_on(mc_192, Image.new('RGB', (192, 192), (255, 255, 255))), 230),
            ('Pure Black BG', _composite_on(mc_192, Image.new('RGB', (192, 192), (0, 0, 0))), 442),
            ('Alpha Mask', rgba.getchannel('A').resize((192, 192), Image.Resampling.NEAREST).convert('RGB'), 654),
        ]
        for label, img, x in panels:
            canvas.paste(img, (x, y0 + 48))
            draw.rectangle((x - 1, y0 + 47, x + 192, y0 + 240), outline=(110, 110, 110))
            draw.text((x, y0 + 30), label, fill=(40, 40, 40), font=small_f)

        # Compact facts column on the right
        m = audit['metrics']
        facts = [
            f"fg: {m['fg_pixels']} px",
            f"colors: {m['unique_rgb_colors']}",
            f"semi: {m['semi_transparent_pixels']}",
            f"holes: {m['enclosed_hole_count']} ({m['enclosed_hole_pixels']}px)",
            f"bbox: {m['bbox_wh'][0]}x{m['bbox_wh'][1]}",
            'BLIND MC ONLY',
            'NO HD SHOWN',
        ]
        for fi, line in enumerate(facts):
            color = (160, 20, 20) if ('holes: 0' in line or 'BLIND' in line) else (30, 30, 30)
            draw.text((864, y0 + 52 + fi * 24), line, fill=color, font=small_f)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def render_pair_audit_sheet(items: list[dict], out_path: Path) -> Path:
    """Render up to 4 items per sheet showing HD + multi-bg MC + alphas + pixel stats."""
    row_h = 280
    width = 1160
    canvas = Image.new('RGB', (width, row_h * len(items) + 12), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    title_f = _load_font(16)
    small_f = _load_font(12)

    for idx, item in enumerate(items):
        y0 = 8 + idx * row_h
        mc_rgba = load_rgba(item['mc_abs'])
        audit = item['mc_audit']
        draw.rectangle((8, y0, width - 8, y0 + row_h - 8), fill=(255, 255, 255), outline=(190, 190, 190))
        draw.text((16, y0 + 6), f"ID: {item['id']} | name: {item.get('name_en', '')[:45]} | {_format_audit_summary(audit)}", fill=(15, 15, 15), font=title_f)

        # MC panels (160 checker, 96 white, 96 black, 96 alpha)
        mc_160 = mc_rgba.resize((160, 160), Image.Resampling.NEAREST)
        canvas.paste(_composite_on(mc_160, _checker_bg((160, 160), cell=10)), (16, y0 + 44))
        draw.rectangle((15, y0 + 43, 176, y0 + 204), outline=(110, 110, 110))
        draw.text((16, y0 + 28), 'MC Checker (10x)', fill=(30, 30, 30), font=small_f)

        mc_96 = mc_rgba.resize((96, 96), Image.Resampling.NEAREST)
        for label, img, x, y in [
            ('MC White', _composite_on(mc_96, Image.new('RGB', (96, 96), (255, 255, 255))), 192, y0 + 44),
            ('MC Black', _composite_on(mc_96, Image.new('RGB', (96, 96), (0, 0, 0))), 300, y0 + 44),
            ('MC Alpha', mc_rgba.getchannel('A').resize((96, 96), Image.Resampling.NEAREST).convert('RGB'), 192, y0 + 160),
        ]:
            canvas.paste(img, (x, y))
            draw.rectangle((x - 1, y - 1, x + 96, y + 96), outline=(110, 110, 110))
            draw.text((x, y - 15), label, fill=(30, 30, 30), font=small_f)

        if item.get('hd_abs') and Path(item['hd_abs']).is_file():
            hd_rgba = load_rgba(item['hd_abs'])
            hd_192 = hd_rgba.resize((192, 192), Image.Resampling.LANCZOS)
            canvas.paste(_composite_on(hd_192, _checker_bg((192, 192), cell=12)), (420, y0 + 44))
            draw.rectangle((419, y0 + 43, 612, y0 + 236), outline=(110, 110, 110))
            draw.text((420, y0 + 28), f'HD ({hd_rgba.width}x{hd_rgba.height})', fill=(30, 30, 30), font=small_f)

            hd_alpha = hd_rgba.getchannel('A').resize((96, 96), Image.Resampling.NEAREST).convert('RGB')
            canvas.paste(hd_alpha, (300, y0 + 160))
            draw.rectangle((299, y0 + 159, 396, y0 + 256), outline=(110, 110, 110))
            draw.text((300, y0 + 145), 'HD Alpha', fill=(30, 30, 30), font=small_f)

        # Caption snippet column
        cap_en = (item.get('mc_annotation_en') or '')[:260]
        cap_zh = (item.get('mc_annotation_zh') or '')[:120]
        lines = ['Existing MC EN:']
        while cap_en:
            lines.append(cap_en[:56])
            cap_en = cap_en[56:]
        if cap_zh:
            lines.append('ZH: ' + cap_zh[:42])
        for li, line in enumerate(lines[:11]):
            draw.text((628, y0 + 44 + li * 18), line, fill=(25, 25, 25), font=small_f)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def cmd_scan(args) -> dict:
    manifest = Path(args.manifest).resolve()
    root = Path(args.root).resolve() if args.root else manifest.parent
    rows = _read_jsonl(manifest)
    sprite_fail = []
    sprite_soft = []
    caption_fail = []
    caption_warn = []
    flag_counts = collections.Counter()

    for idx, r in enumerate(rows):
        sid = _item_id(r, idx)
        mp = _mc_path(r, root)
        mc_audit = None
        if mp and mp.is_file():
            mc_audit = mc_sprite_audit(mp, asset_type=r.get('asset_type', 'item_icon'))
            for fl in mc_audit['hard_flags']:
                flag_counts['sprite_hard:' + fl.split(':')[0]] += 1
            for fl in mc_audit['soft_flags']:
                flag_counts['sprite_soft:' + fl.split(':')[0]] += 1
            if not mc_audit['passed']:
                sprite_fail.append({'id': sid, 'mc_path': str(mp), 'hard_flags': mc_audit['hard_flags'], 'metrics': mc_audit['metrics']})
            elif mc_audit['soft_flags']:
                sprite_soft.append({'id': sid, 'mc_path': str(mp), 'soft_flags': mc_audit['soft_flags']})

        mc_en = r.get('mc_annotation_en') or r.get('source_caption_en') or ''
        mc_zh = r.get('mc_annotation_zh') or r.get('source_caption_zh') or ''
        hd_en = r.get('hd_annotation_en') or r.get('annotation_en') or ''
        hd_zh = r.get('hd_annotation_zh') or r.get('annotation_zh') or ''
        errs, warns = [], []
        if mc_en or mc_zh:
            try:
                warns.extend(validate_bilingual_pair(mc_en, mc_zh, role='mc'))
            except ValueError as exc:
                errs.append(str(exc))
        if hd_en and hd_zh:
            try:
                warns.extend(validate_bilingual_pair(hd_en, hd_zh, role='hd'))
            except ValueError as exc:
                errs.append(str(exc))
        if hd_en and mc_en:
            try:
                validate_hd_mc_independence(hd_en, mc_en)
            except ValueError as exc:
                errs.append(str(exc))
        if r.get('name_en') and mc_en:
            try:
                warns.extend(validate_name_caption_consistency(r.get('name_en', ''), r.get('name_zh', ''), mc_en, mc_zh))
            except ValueError as exc:
                errs.append(str(exc))
        if mc_audit and (mc_en or mc_zh):
            try:
                validate_mc_against_alpha(mc_en, mc_zh, mc_audit['alpha'])
            except ValueError as exc:
                errs.append(str(exc))
        if errs:
            caption_fail.append({'id': sid, 'errors': errs, 'warnings': warns})
            for e in errs:
                flag_counts['caption_err:' + e.split(':')[0][:40]] += 1
        elif warns:
            caption_warn.append({'id': sid, 'warnings': warns})

    report = {
        'manifest': str(manifest),
        'total': len(rows),
        'sprite_failed_count': len(sprite_fail),
        'sprite_soft_warning_count': len(sprite_soft),
        'caption_failed_count': len(caption_fail),
        'caption_warning_count': len(caption_warn),
        'flag_counts': dict(flag_counts),
        'sprite_failed': sprite_fail,
        'caption_failed': caption_fail,
        'caption_warnings': caption_warn,
    }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return {k: report[k] for k in ('total', 'sprite_failed_count', 'sprite_soft_warning_count', 'caption_failed_count', 'caption_warning_count', 'flag_counts')}


def cmd_pack(args, mode: str) -> dict:
    manifest = Path(args.manifest).resolve()
    root = Path(args.root).resolve() if args.root else manifest.parent
    outdir = Path(args.outdir).resolve()
    rows = _read_jsonl(manifest)

    if args.sample and args.sample < len(rows):
        rng = random.Random(args.seed)
        if args.stratify_by:
            buckets = collections.defaultdict(list)
            for r in rows:
                buckets[str(r.get(args.stratify_by, 'default'))].append(r)
            picked = []
            for k in sorted(buckets):
                grp = buckets[k]
                take = max(1, round(args.sample * len(grp) / len(rows)))
                picked.extend(rng.sample(grp, min(take, len(grp))))
            rows = picked[:args.sample]
        else:
            rows = rng.sample(rows, args.sample)

    prepared = []
    skipped_bad_sprites = []
    for idx, r in enumerate(rows):
        sid = _item_id(r, idx)
        mp = _mc_path(r, root)
        if not mp or not mp.is_file():
            continue
        audit = mc_sprite_audit(mp, asset_type=r.get('asset_type', 'item_icon'))
        if args.skip_failed_sprites and not audit['passed']:
            skipped_bad_sprites.append({'id': sid, 'hard_flags': audit['hard_flags']})
            continue
        hp = _hd_path(r, root) if mode == 'pair_audit' else None
        prepared.append({
            'id': sid,
            'mc_abs': str(mp),
            'mc_sha256': hashlib.sha256(mp.read_bytes()).hexdigest(),
            'hd_abs': str(hp) if hp and hp.is_file() else None,
            'name_en': r.get('name_en', ''),
            'name_zh': r.get('name_zh', ''),
            'mc_annotation_en': r.get('mc_annotation_en', r.get('source_caption_en', '')),
            'mc_annotation_zh': r.get('mc_annotation_zh', r.get('source_caption_zh', '')),
            'mc_audit': audit,
            'source_meta': {k: r.get(k) for k in ('group', 'batch', 'mode', 'asset_type') if k in r},
        })

    outdir.mkdir(parents=True, exist_ok=True)
    workers = max(1, args.workers)
    per_sheet = max(1, min(4, args.items_per_sheet))
    shards = [prepared[i::workers] for i in range(workers)]
    worker_specs = []
    for wi, shard in enumerate(shards):
        if not shard:
            continue
        wdir = outdir / f'worker_{wi:02d}'
        wdir.mkdir(parents=True, exist_ok=True)
        sheets = []
        for si in range(0, len(shard), per_sheet):
            chunk = shard[si:si + per_sheet]
            spath = wdir / f'sheet_{si // per_sheet:03d}.png'
            if mode == 'blind_mc':
                render_blind_mc_sheet(chunk, spath)
            else:
                render_pair_audit_sheet(chunk, spath)
            sheets.append({'sheet': str(spath), 'ids': [c['id'] for c in chunk]})
        spec = {
            'worker': f'worker_{wi:02d}',
            'mode': mode,
            'recommended_antigravity_model': 'flash',
            'forbidden_models': ['flash_lite'],
            'item_count': len(shard),
            'sheets': sheets,
            'items': [
                {
                    'id': c['id'],
                    'mc_sha256': c['mc_sha256'],
                    'mc_metrics': c['mc_audit']['metrics'],
                    **(
                        {'existing_name_en': c['name_en'], 'existing_name_zh': c['name_zh'],
                         'existing_mc_annotation_en': c['mc_annotation_en'], 'existing_mc_annotation_zh': c['mc_annotation_zh']}
                        if mode == 'pair_audit' else {}
                    ),
                }
                for c in shard
            ],
        }
        spec_path = wdir / 'assignment.json'
        spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding='utf-8')
        worker_specs.append({'worker': spec['worker'], 'items': len(shard), 'sheets': len(sheets), 'assignment': str(spec_path)})

    index = {
        'mode': mode,
        'total_packed': len(prepared),
        'skipped_bad_sprites': len(skipped_bad_sprites),
        'workers': worker_specs,
    }
    (outdir / 'pack_index.json').write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding='utf-8')
    if skipped_bad_sprites:
        (outdir / 'skipped_bad_sprites.json').write_text(json.dumps(skipped_bad_sprites, ensure_ascii=False, indent=2), encoding='utf-8')
    return index


def cmd_merge_validate(args) -> dict:
    pack_dir = Path(args.pack_dir).resolve()
    result_paths = sorted(Path(p).resolve() for p in args.results)
    # Build lookup of exact mc_metrics / alpha from assignment files
    item_meta = {}
    for assign in sorted(pack_dir.glob('worker_*/assignment.json')):
        data = json.loads(assign.read_text(encoding='utf-8-sig'))
        for it in data.get('items', []):
            item_meta[it['id']] = it

    merged = {}
    for rp in result_paths:
        raw = json.loads(rp.read_text(encoding='utf-8-sig'))
        records = raw if isinstance(raw, list) else raw.get('items', raw.get('results', []))
        for rec in records:
            rid = str(rec.get('id') or rec.get('sample_id'))
            merged[rid] = rec

    accepted, rejected = [], []
    for rid, rec in sorted(merged.items()):
        errs = []
        if rec.get('sprite_quality') == 'reject':
            accepted.append({**rec, 'validated': True})
            continue
        en = rec.get('mc_annotation_en', '')
        zh = rec.get('mc_annotation_zh', '')
        if en or zh:
            try:
                validate_bilingual_pair(en, zh, role='mc')
            except ValueError as exc:
                errs.append(str(exc))
            if rec.get('name_en'):
                try:
                    validate_caption(rec['name_en'], 'name_en')
                    if rec.get('name_zh'):
                        validate_caption(rec['name_zh'], 'name_zh')
                    validate_name_caption_consistency(rec.get('name_en', ''), rec.get('name_zh', ''), en, zh)
                except ValueError as exc:
                    errs.append(str(exc))
            meta = item_meta.get(rid, {}).get('mc_metrics')
            if meta:
                alpha_proxy = {
                    'enclosed_hole_count': meta.get('enclosed_hole_count', 0),
                    'center_region': {'clear_ratio': 0.0 if meta.get('enclosed_hole_count', 0) == 0 else 0.1},
                }
                try:
                    validate_mc_against_alpha(en, zh, alpha_proxy)
                except ValueError as exc:
                    errs.append(str(exc))
        if errs:
            rejected.append({'id': rid, 'errors': errs, 'record': rec})
        else:
            accepted.append({**rec, 'validated': True})

    out_dir = Path(args.outdir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / 'validated_accepted.jsonl', accepted)
    _write_jsonl(out_dir / 'rejected_for_retry.jsonl', rejected)
    summary = {
        'total_merged': len(merged),
        'accepted': len(accepted),
        'rejected_for_retry': len(rejected),
        'expected_items': len(item_meta),
        'missing_ids': sorted(set(item_meta) - set(merged)),
    }
    (out_dir / 'merge_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)

    a = sub.add_parser('scan')
    a.add_argument('--manifest', required=True)
    a.add_argument('--root')
    a.add_argument('--out')

    for cmd in ('pack-blind-mc', 'pack-pair-audit'):
        a = sub.add_parser(cmd)
        a.add_argument('--manifest', required=True)
        a.add_argument('--root')
        a.add_argument('--outdir', required=True)
        a.add_argument('--workers', type=int, default=8)
        a.add_argument('--items-per-sheet', type=int, default=4)
        a.add_argument('--sample', type=int, default=0)
        a.add_argument('--stratify-by')
        a.add_argument('--seed', type=int, default=20261205)
        a.add_argument('--skip-failed-sprites', action='store_true')

    a = sub.add_parser('merge-validate')
    a.add_argument('--pack-dir', required=True)
    a.add_argument('--results', nargs='+', required=True)
    a.add_argument('--outdir', required=True)

    a = sub.add_parser('grade-canary')
    a.add_argument('--truth', required=True)
    a.add_argument('--predictions', required=True)

    args = p.parse_args()
    if args.command == 'scan':
        res = cmd_scan(args)
    elif args.command == 'pack-blind-mc':
        res = cmd_pack(args, 'blind_mc')
    elif args.command == 'pack-pair-audit':
        res = cmd_pack(args, 'pair_audit')
    elif args.command == 'merge-validate':
        res = cmd_merge_validate(args)
    else:
        truth = json.loads(Path(args.truth).read_text(encoding='utf-8-sig'))
        preds = json.loads(Path(args.predictions).read_text(encoding='utf-8-sig'))
        res = grade_canary(truth, preds)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
