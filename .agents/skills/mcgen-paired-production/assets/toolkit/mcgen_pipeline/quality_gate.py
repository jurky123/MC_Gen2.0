"""Deterministic pixel quality gates, alpha topology audit, multi-bg cards, and canary grading.

Zero network calls, zero model calls. Python 3.10+, Pillow, stdlib only.
"""
from __future__ import annotations

import colorsys
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

DEFAULT_ITEM_THRESHOLDS = {
    'min_fg_pixels': 12,
    'min_unique_colors': 3,
    'max_unique_colors_soft': 45,
    'max_unique_colors_hard': 60,
    'max_semi_transparent': 10,
    'max_checkerboard_alpha': 6,
    'max_full_opaque_tile_ratio': 0.99,  # item_icon shouldn't be a solid 16x16 block tile
}

DEFAULT_TEXTURE_THRESHOLDS = {
    'min_fg_pixels': 200,
    'min_unique_colors': 2,
    'max_unique_colors_soft': 64,
    'max_unique_colors_hard': 110,
    'max_semi_transparent': 64,
    'max_checkerboard_alpha': 32,
    'max_full_opaque_tile_ratio': 1.01,
}


def load_rgba(source: Image.Image | bytes | str | Path) -> Image.Image:
    if isinstance(source, Image.Image):
        return source.convert('RGBA')
    if isinstance(source, (bytes, bytearray)):
        with Image.open(io.BytesIO(source)) as im:
            return im.convert('RGBA')
    with Image.open(Path(source)) as im:
        return im.convert('RGBA')


def visible_rgba_sha256(im: Image.Image) -> str:
    """Hash RGBA pixels with RGB zeroed wherever alpha == 0."""
    rgba = im.convert('RGBA')
    data = bytearray(rgba.tobytes())
    for i in range(0, len(data), 4):
        if data[i + 3] == 0:
            data[i] = data[i + 1] = data[i + 2] = 0
    return hashlib.sha256(bytes(data)).hexdigest()


def palette_structure_sha256(im: Image.Image) -> str:
    """Canonical color-invariant structural hash (catches exact recolor clones without penalizing names)."""
    rgba = im.convert('RGBA')
    mapping: dict[tuple[int, int, int, int], int] = {}
    out: list[int] = []
    for r, g, b, a in rgba.getdata():
        if a == 0:
            out.append(0)
            continue
        # Quantize alpha into clear/semi/opaque bucket so pure RGB recolors collide reliably
        key = (r, g, b, 255 if a == 255 else 128)
        idx = mapping.get(key)
        if idx is None:
            idx = len(mapping) + 1
            mapping[key] = idx
        out.append(idx)
    payload = json.dumps({'size': list(rgba.size), 'grid': out}, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def _rgb_to_color_bucket(r: int, g: int, b: int) -> str:
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    if v < 0.16:
        return 'black'
    if s < 0.22:
        if v > 0.85:
            return 'white'
        if v > 0.55:
            return 'light-gray'
        return 'dark-gray'
    deg = h * 360.0
    if deg < 15 or deg >= 345:
        return 'red'
    if deg < 40:
        return 'brown' if v < 0.55 else 'orange'
    if deg < 68:
        return 'olive/brown' if v < 0.52 else 'yellow/gold'
    if deg < 155:
        return 'green'
    if deg < 200:
        return 'cyan/teal'
    if deg < 255:
        return 'blue'
    if deg < 295:
        return 'purple'
    return 'pink/magenta'


def alpha_audit(source: Image.Image | bytes | str | Path) -> dict[str, Any]:
    """Exact native alpha topology & interior hole audit."""
    rgba = load_rgba(source)
    w, h = rgba.size
    alpha_vals = list(rgba.getchannel('A').getdata())

    fg_coords = [(x, y) for y in range(h) for x in range(w) if alpha_vals[y * w + x] > 0]
    opaque_count = sum(1 for v in alpha_vals if v == 255)
    semi_count = sum(1 for v in alpha_vals if 0 < v < 255)
    clear = {(x, y) for y in range(h) for x in range(w) if alpha_vals[y * w + x] == 0}

    remaining = set(clear)
    holes: list[dict[str, Any]] = []
    while remaining:
        seed = remaining.pop()
        comp = {seed}
        stack = [seed]
        while stack:
            x, y = stack.pop()
            for pt in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if pt in remaining:
                    remaining.remove(pt)
                    comp.add(pt)
                    stack.append(pt)
        touches_border = any(x in (0, w - 1) or y in (0, h - 1) for x, y in comp)
        if not touches_border:
            xs = [p[0] for p in comp]
            ys = [p[1] for p in comp]
            holes.append({
                'bbox_xyxy': [min(xs), min(ys), max(xs) + 1, max(ys) + 1],
                'pixels': len(comp),
            })
    holes.sort(key=lambda item: (-item['pixels'], item['bbox_xyxy']))

    if fg_coords:
        xs = [p[0] for p in fg_coords]
        ys = [p[1] for p in fg_coords]
        bbox = [min(xs), min(ys), max(xs) + 1, max(ys) + 1]
    else:
        bbox = [0, 0, 0, 0]

    # Checkerboard alpha-dither detector: isolated 1px clear pixels surrounded by 3-4 opaque 4-neighbors
    checker_holes = 0
    for x, y in clear:
        if 0 < x < w - 1 and 0 < y < h - 1:
            n_opaque = sum(
                1 for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
                if alpha_vals[ny * w + nx] == 255
            )
            if n_opaque >= 3:
                checker_holes += 1

    center = [
        alpha_vals[y * w + x]
        for y in range(h // 4, max(h // 4 + 1, 3 * h // 4))
        for x in range(w // 4, max(w // 4 + 1, 3 * w // 4))
    ]
    center_clear = sum(1 for v in center if v == 0)

    return {
        'native_size': [w, h],
        'fg_pixels': len(fg_coords),
        'opaque_pixels': opaque_count,
        'semi_transparent_pixels': semi_count,
        'fully_clear_pixels': len(clear),
        'bbox_xyxy': bbox,
        'center_region': {
            'pixels': len(center),
            'opaque': sum(1 for v in center if v == 255),
            'clear': center_clear,
            'partial': sum(1 for v in center if 0 < v < 255),
            'clear_ratio': round(center_clear / max(1, len(center)), 4),
        },
        'enclosed_clear_regions_4_connected': holes,
        'enclosed_hole_count': len(holes),
        'enclosed_hole_pixels': sum(h_item['pixels'] for h_item in holes),
        'checkerboard_alpha_pinholes': checker_holes,
        'interpretation': (
            'Exact native alpha topology. Dark RGB pixels can still be opaque. '
            'Open edge notches touch the border and are not enclosed_clear_regions; '
            'verify holes directly against the alpha mask.'
        ),
    }


def mc_sprite_audit(
    source: Image.Image | bytes | str | Path,
    asset_type: str = 'item_icon',
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic quality audit for a native 16x16 MC sprite."""
    rgba = load_rgba(source)
    w, h = rgba.size
    cfg = dict(DEFAULT_TEXTURE_THRESHOLDS if asset_type == 'texture' else DEFAULT_ITEM_THRESHOLDS)
    if thresholds:
        cfg.update(thresholds)

    alpha = alpha_audit(rgba)
    pixels = list(rgba.getdata())
    fg_rgb = [(r, g, b) for r, g, b, a in pixels if a > 0]
    unique_rgb = set(fg_rgb)
    hue_counts: dict[str, int] = {}
    for r, g, b in fg_rgb:
        bucket = _rgb_to_color_bucket(r, g, b)
        hue_counts[bucket] = hue_counts.get(bucket, 0) + 1
    fg_n = max(1, len(fg_rgb))
    dominant_hues = [
        {'color': k, 'pixels': v, 'share': round(v / fg_n, 3)}
        for k, v in sorted(hue_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
    ]

    hard_flags: list[str] = []
    soft_flags: list[str] = []

    if (w, h) != (16, 16):
        hard_flags.append(f'wrong_mc_size:{w}x{h}')
    if alpha['fg_pixels'] < cfg['min_fg_pixels']:
        hard_flags.append(f"too_few_fg_pixels:{alpha['fg_pixels']}")
    if len(unique_rgb) < cfg['min_unique_colors']:
        hard_flags.append(f'monochrome_or_flat_stencil:colors={len(unique_rgb)}')
    if len(unique_rgb) >= cfg['max_unique_colors_hard']:
        hard_flags.append(f'non_pixel_bilinear_blur:colors={len(unique_rgb)}')
    elif len(unique_rgb) >= cfg['max_unique_colors_soft']:
        soft_flags.append(f'high_color_count_warning:colors={len(unique_rgb)}')
    if alpha['semi_transparent_pixels'] >= cfg['max_semi_transparent']:
        hard_flags.append(f"heavy_semi_transparent_blur:semi={alpha['semi_transparent_pixels']}")
    elif alpha['semi_transparent_pixels'] > 0 and asset_type == 'item_icon':
        soft_flags.append(f"minor_semi_transparent:semi={alpha['semi_transparent_pixels']}")
    if alpha['checkerboard_alpha_pinholes'] >= cfg['max_checkerboard_alpha']:
        soft_flags.append(f"checkerboard_alpha_pinholes:{alpha['checkerboard_alpha_pinholes']}")
    if asset_type == 'item_icon' and (alpha['opaque_pixels'] / max(1, w * h)) >= cfg['max_full_opaque_tile_ratio']:
        soft_flags.append('full_frame_opaque_tile_check_asset_type')

    bbox = alpha['bbox_xyxy']
    bw = max(0, bbox[2] - bbox[0])
    bh = max(0, bbox[3] - bbox[1])

    metrics = {
        'size': [w, h],
        'fg_pixels': alpha['fg_pixels'],
        'opaque_pixels': alpha['opaque_pixels'],
        'semi_transparent_pixels': alpha['semi_transparent_pixels'],
        'unique_rgb_colors': len(unique_rgb),
        'bbox_xyxy': bbox,
        'bbox_wh': [bw, bh],
        'aspect_ratio': round(bw / max(1, bh), 3) if bh else 0.0,
        'enclosed_hole_count': alpha['enclosed_hole_count'],
        'enclosed_hole_pixels': alpha['enclosed_hole_pixels'],
        'checkerboard_alpha_pinholes': alpha['checkerboard_alpha_pinholes'],
        'dominant_hues': dominant_hues,
        'visible_rgba_sha256': visible_rgba_sha256(rgba),
        'palette_structure_sha256': palette_structure_sha256(rgba),
    }

    return {
        'passed': not hard_flags,
        'hard_flags': hard_flags,
        'soft_flags': soft_flags,
        'asset_type': asset_type,
        'metrics': metrics,
        'alpha': alpha,
    }


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = (
        'C:/Windows/Fonts/arial.ttf',
        'C:/Windows/Fonts/segoeui.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/System/Library/Fonts/Helvetica.ttc',
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _checker_bg(size: tuple[int, int], cell: int = 16, c1: tuple[int, int, int] = (204, 204, 204), c2: tuple[int, int, int] = (153, 153, 153)) -> Image.Image:
    im = Image.new('RGB', size, c1)
    draw = ImageDraw.Draw(im)
    for y in range(0, size[1], cell):
        for x in range(0, size[0], cell):
            if ((x // cell) + (y // cell)) % 2:
                draw.rectangle((x, y, x + cell - 1, y + cell - 1), fill=c2)
    return im


def _composite_on(rgba: Image.Image, bg: Image.Image) -> Image.Image:
    base = bg.convert('RGBA')
    base.alpha_composite(rgba)
    return base.convert('RGB')


def _format_audit_summary(audit: dict[str, Any]) -> str:
    m = audit['metrics']
    hues = ', '.join(f"{h['color']}:{int(round(h['share'] * 100))}%" for h in m['dominant_hues'][:3])
    flags = audit['hard_flags'] + audit['soft_flags']
    flag_str = ' | FLAGS=' + ','.join(flags) if flags else ' | OK'
    return (
        f"fg={m['fg_pixels']} colors={m['unique_rgb_colors']} semi={m['semi_transparent_pixels']} "
        f"holes={m['enclosed_hole_count']}({m['enclosed_hole_pixels']}px) bbox={m['bbox_xyxy']} "
        f"hues=[{hues}]{flag_str}"
    )


def render_blind_mc_card(
    mc_source: Image.Image | bytes | str | Path,
    visual_id: str,
    *,
    mc_sha256: str = '',
    audit: dict[str, Any] | None = None,
    subtitle: str = 'BLIND MC16 INSPECTION ONLY (NO HD SHOWN)',
) -> Image.Image:
    """Render a 4-panel multi-background MC16 inspection card (checker + white + black + alpha).

    Eliminates cyan/blue camouflage caused by single-color sky-blue preview backgrounds.
    """
    rgba = load_rgba(mc_source)
    audit = audit or mc_sprite_audit(rgba)
    canvas = Image.new('RGB', (1040, 560), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    title_f = _load_font(26)
    sub_f = _load_font(16)
    small_f = _load_font(14)

    draw.text((16, 10), f'VISUAL ID: {visual_id}', fill=(15, 15, 15), font=title_f)
    sha_txt = f' | MC SHA: {mc_sha256[:16]}' if mc_sha256 else ''
    draw.text((16, 44), subtitle + sha_txt, fill=(60, 60, 60), font=sub_f)
    draw.text((16, 68), _format_audit_summary(audit), fill=(15, 80, 140), font=small_f)

    # Panel 1: 320x320 nearest-neighbor on neutral gray checkerboard (20px = 1 MC pixel)
    mc_320 = rgba.resize((320, 320), Image.Resampling.NEAREST)
    p_chk = _composite_on(mc_320, _checker_bg((320, 320), cell=20))
    canvas.paste(p_chk, (16, 120))
    draw.rectangle((15, 119, 336, 440), outline=(90, 90, 90))
    draw.text((16, 98), '1. Neutral Checker (20x NN, 1 cell = 1px)', fill=(20, 20, 20), font=small_f)

    # Panels 2, 3, 4: 192x192 on White, Black, and Alpha Mask
    mc_192 = rgba.resize((192, 192), Image.Resampling.NEAREST)
    panels = [
        ('2. Pure White BG', _composite_on(mc_192, Image.new('RGB', (192, 192), (255, 255, 255))), 360),
        ('3. Pure Black BG', _composite_on(mc_192, Image.new('RGB', (192, 192), (0, 0, 0))), 584),
        ('4. Alpha (White=Solid, Black=Clear)', rgba.getchannel('A').resize((192, 192), Image.Resampling.NEAREST).convert('RGB'), 808),
    ]
    for label, img, x in panels:
        canvas.paste(img, (x, 120))
        draw.rectangle((x - 1, 119, x + 192, 312), outline=(90, 90, 90))
        draw.text((x, 98), label, fill=(20, 20, 20), font=small_f)

    # Footer guidance box
    draw.rectangle((360, 334, 1000, 440), fill=(240, 243, 247), outline=(180, 190, 205))
    lines = [
        'BLIND MC RULES: Describe ONLY what is directly visible in this 16x16 sprite.',
        '1) Verify pale/cyan/white edges on Panel 3 (Black BG) and dark edges on Panel 2 (White BG).',
        '2) Verify openings strictly on Panel 4 (Alpha): enclosed holes = '
        f"{audit['metrics']['enclosed_hole_count']} ({audit['metrics']['enclosed_hole_pixels']}px).",
        '3) Use honest everyday object names; NEVER pad words or invent micro-textures/hinges/holes.',
    ]
    for idx, line in enumerate(lines):
        draw.text((372, 344 + idx * 22), line, fill=(30, 30, 30), font=small_f)

    draw.text((16, 464), 'Inspect this item only. Submit observed_visual_id matching VISUAL ID above.', fill=(90, 90, 90), font=small_f)
    return canvas


def render_pair_review_card(
    hd_source: Image.Image | bytes | str | Path,
    mc_source: Image.Image | bytes | str | Path,
    visual_id: str,
    *,
    hd_sha256: str = '',
    mc_sha256: str = '',
    mc_audit: dict[str, Any] | None = None,
    locked_mc_caption: str = '',
) -> Image.Image:
    """Render a multi-background HD + MC pair comparison card with both alpha masks."""
    hd_rgba = load_rgba(hd_source)
    mc_rgba = load_rgba(mc_source)
    mc_audit = mc_audit or mc_sprite_audit(mc_rgba)

    height = 760 if not locked_mc_caption else 815
    canvas = Image.new('RGB', (1120, height), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    title_f = _load_font(26)
    small_f = _load_font(14)

    draw.text((16, 10), f'VISUAL ID: {visual_id}', fill=(15, 15, 15), font=title_f)
    draw.text((16, 44), _format_audit_summary(mc_audit), fill=(15, 80, 140), font=small_f)

    # Left: HD 512x512 on neutral gray checker
    hd_512 = hd_rgba.resize((512, 512), Image.Resampling.LANCZOS)
    canvas.paste(_composite_on(hd_512, _checker_bg((512, 512), cell=16)), (16, 92))
    draw.rectangle((15, 91, 528, 604), outline=(90, 90, 90))
    draw.text((16, 70), f"HD (512 preview, native {hd_rgba.width}x{hd_rgba.height}) | SHA {hd_sha256[:16]}", fill=(20, 20, 20), font=small_f)

    # Right top: MC 256x256 on neutral checker + HD on Black 160 + HD Alpha 160
    mc_256 = mc_rgba.resize((256, 256), Image.Resampling.NEAREST)
    canvas.paste(_composite_on(mc_256, _checker_bg((256, 256), cell=16)), (552, 92))
    draw.rectangle((551, 91, 808, 348), outline=(90, 90, 90))
    draw.text((552, 70), f"MC16 Checker (16x NN) | SHA {mc_sha256[:16]}", fill=(20, 20, 20), font=small_f)

    # Right far column: MC White (128), MC Black (128), MC Alpha (128)
    mc_128 = mc_rgba.resize((128, 128), Image.Resampling.NEAREST)
    right_panels = [
        ('MC White BG', _composite_on(mc_128, Image.new('RGB', (128, 128), (255, 255, 255))), 832, 92),
        ('MC Black BG', _composite_on(mc_128, Image.new('RGB', (128, 128), (0, 0, 0))), 976, 92),
        ('MC Alpha', mc_rgba.getchannel('A').resize((128, 128), Image.Resampling.NEAREST).convert('RGB'), 832, 250),
        ('HD Alpha', hd_rgba.getchannel('A').resize((128, 128), Image.Resampling.NEAREST).convert('RGB'), 976, 250),
    ]
    for label, img, x, y in right_panels:
        canvas.paste(img, (x, y))
        draw.rectangle((x - 1, y - 1, x + 128, y + 128), outline=(90, 90, 90))
        draw.text((x, y - 20), label, fill=(20, 20, 20), font=small_f)

    # HD on Black + HD on White strips under MC checker
    hd_192 = hd_rgba.resize((192, 192), Image.Resampling.LANCZOS)
    canvas.paste(_composite_on(hd_192, Image.new('RGB', (192, 192), (0, 0, 0))), (552, 412))
    draw.rectangle((551, 411, 744, 604), outline=(90, 90, 90))
    draw.text((552, 392), 'HD on Black BG', fill=(20, 20, 20), font=small_f)

    canvas.paste(_composite_on(hd_192, Image.new('RGB', (192, 192), (255, 255, 255))), (768, 412))
    draw.rectangle((767, 411, 960, 604), outline=(90, 90, 90))
    draw.text((768, 392), 'HD on White BG', fill=(20, 20, 20), font=small_f)

    # Guidance strip
    draw.text((16, 622), 'Check HD contour vs MC alpha: coarse grid staircases along curves/diagonals => blocky_hd + major_mismatch.', fill=(40, 40, 40), font=small_f)
    draw.text((16, 646), 'NEVER copy HD micro-details into MC captions. Alpha white=opaque, black=clear.', fill=(40, 40, 40), font=small_f)
    if locked_mc_caption:
        snippet = locked_mc_caption.replace('\n', ' ')
        if len(snippet) > 135:
            snippet = snippet[:132] + '...'
        draw.rectangle((16, 682, 1104, 795), fill=(238, 245, 238), outline=(140, 180, 140))
        draw.text((26, 692), 'LOCKED BLIND-MC CAPTION (read-only; flag mc_caption_flag=true only if genuinely wrong):', fill=(20, 95, 35), font=small_f)
        draw.text((26, 718), snippet, fill=(25, 25, 25), font=small_f)
    return canvas


def grade_canary(
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    min_major_recall: float = 0.85,
    min_major_precision: float = 0.75,
    min_clean_specificity: float = 0.75,
) -> dict[str, Any]:
    """Grade a worker/model against a golden calibration canary set before unlocking batch work.

    Expected ground_truth item: {'id': ..., 'expected_severity': 'clean'|'minor'|'major'}
    Expected prediction item:   {'id': ..., 'severity': 'clean'|'minor'|'major'}
      (or pair-review decision: 'pass_minor' -> clean, 'major_mismatch' -> major)
    """
    pred_map = {str(p.get('id', p.get('sample_id'))): p for p in predictions}
    tp = fp = fn = tn = 0
    clean_total = clean_correct = 0
    all_clean = True
    details: list[dict[str, Any]] = []

    for gt in ground_truth:
        gid = str(gt.get('id', gt.get('sample_id')))
        exp = gt['expected_severity']
        pred = pred_map.get(gid)
        if pred is None:
            got = 'missing'
        elif 'severity' in pred:
            got = pred['severity']
        elif pred.get('decision') == 'major_mismatch':
            got = 'major'
        elif pred.get('decision') == 'pass_minor':
            got = 'clean'
        else:
            got = 'unknown'

        if got != 'clean':
            all_clean = False
        exp_major = exp == 'major'
        got_major = got == 'major'
        if exp_major and got_major:
            tp += 1
        elif exp_major and not got_major:
            fn += 1
        elif not exp_major and got_major:
            fp += 1
        else:
            tn += 1
        if exp == 'clean':
            clean_total += 1
            if got == 'clean':
                clean_correct += 1
        details.append({'id': gid, 'expected': exp, 'predicted': got})

    major_recall = tp / max(1, tp + fn) if (tp + fn) > 0 else 1.0
    major_precision = tp / max(1, tp + fp) if (tp + fp) > 0 else 1.0
    clean_specificity = clean_correct / max(1, clean_total) if clean_total > 0 else 1.0
    rubber_stamp = all_clean and (tp + fn) > 0
    calibrated = (
        not rubber_stamp
        and major_recall >= min_major_recall
        and major_precision >= min_major_precision
        and clean_specificity >= min_clean_specificity
    )
    return {
        'calibrated': calibrated,
        'rubber_stamp_detected': rubber_stamp,
        'major_recall': round(major_recall, 4),
        'major_precision': round(major_precision, 4),
        'clean_specificity': round(clean_specificity, 4),
        'confusion': {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn},
        'thresholds': {
            'min_major_recall': min_major_recall,
            'min_major_precision': min_major_precision,
            'min_clean_specificity': min_clean_specificity,
        },
        'details': details,
    }
