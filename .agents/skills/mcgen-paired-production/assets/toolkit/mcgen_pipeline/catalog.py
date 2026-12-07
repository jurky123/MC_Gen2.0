"""Manifest normalization and immutable, reviewed-only offline releases (v2).

Fixes:
- Python 3.10/3.11 syntax bug in annotations/text output (no nested single quotes in f-strings).
- Consistent mc_annotation_basis + mc_caption_kind across metadata/pairs and fine_captions.
- Enforces object-only + anti-meta-leakage caption validation and deterministic sprite quality summary on export.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path
from PIL import Image

from .prompt_policy import validate_caption
from .quality_gate import mc_sprite_audit


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def normalize_records(path, format='auto'):
    """Read only manifest text and check supplied input paths; never import image bytes."""
    if format not in ('auto', 'canonical', 'gear500', 'items500', 'pilot10'):
        raise ValueError('Unknown manifest format: ' + format)
    path = Path(path).resolve()
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    result = []
    for row in rows:
        kind = format
        if kind == 'auto':
            kind = (
                'canonical' if 'generation_prompt' in row else
                ('gear500' if 'source_file' in row else ('items500' if 'hd_prompt' in row else 'pilot10'))
            )
        if kind == 'canonical':
            item = dict(row)
        else:
            item = dict(
                id=row['id'],
                mode='mc_to_hd' if kind == 'gear500' else 'hd_to_mc',
                asset_type=row.get('asset_type', 'texture' if row.get('type') == 'texture' else 'item_icon'),
                name_en=row.get('name_en', row.get('subject_en', '')),
                name_zh=row.get('name_zh', row.get('title_zh', row.get('subject_zh', ''))),
                generation_prompt=row.get('hd_prompt', row.get('prompt', '')),
                source_mc=row.get('source_file') if kind == 'gear500' else None,
                source_caption_en=row.get('visual_description_en', '') if kind == 'gear500' else '',
                source_caption_zh=row.get('visual_description_zh', '') if kind == 'gear500' else '',
                provenance={
                    'manifest_format': kind,
                    'manifest_path': str(path),
                    'imported_record': row,
                    'adapter_purpose': 'reuse_existing_hd_with_fresh_caption_review_and_mc_redraw_if_hd_to_mc',
                    'weak_prompt': row.get('weak_prompt', row.get('text', '')),
                    'historical_actual_hd_caption': {'en': row.get('annotation_en', ''), 'zh': row.get('annotation_zh', '')},
                    'historical_source_observation': {'en': row.get('visual_description_en', ''), 'zh': row.get('visual_description_zh', '')},
                },
            )
        if kind != 'canonical' and row.get('hd_file'):
            historical_hd = (path.parent / row['hd_file']).resolve()
            if historical_hd.is_file():
                item['source_hd'] = str(historical_hd)
        for field in ('source_mc', 'source_hd'):
            if item.get(field):
                source = Path(item[field])
                source = (path.parent / source).resolve() if not source.is_absolute() else source.resolve()
                if not source.is_file():
                    raise ValueError(f'{item.get("id")}: missing {field}: {source}')
                item[field] = str(source)
            else:
                item.pop(field, None)
        for field in ('id', 'mode', 'asset_type', 'name_en', 'name_zh', 'generation_prompt'):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f'Missing nonempty canonical field: {field}')
        if item['mode'] not in ('mc_to_hd', 'hd_to_mc') or item['asset_type'] not in ('item_icon', 'texture'):
            raise ValueError('Invalid mode or asset_type')
        if item['mode'] == 'mc_to_hd' and not item.get('source_mc'):
            raise ValueError('mc_to_hd requires source_mc')
        item.setdefault('source_caption_en', '')
        item.setdefault('source_caption_zh', '')
        item.setdefault('provenance', {})
        result.append(item)
    return result


def export_dataset(samples, destination, make_zip=True, *, enforce_caption_policy=True, enforce_sprite_gate=False):
    """Copy original bytes only after checking successful caption/review bindings."""
    destination = Path(destination).resolve()
    archive = Path(str(destination) + '.zip')
    receipt_path = archive.with_suffix(archive.suffix + '.validation.json')
    if destination.exists() or (make_zip and (archive.exists() or receipt_path.exists())):
        raise FileExistsError('Release destination already exists')

    accepted, skipped = [], []
    sprite_warnings = []
    for sample in samples:
        if sample.get('retired_reason'):
            skipped.append({'id': sample['id'], 'reason': 'retired', 'retired_reason': sample['retired_reason'], 'replaced_by': sample.get('replaced_by')})
            continue
        tasks = {t['stage']: t for t in sample.get('tasks', [])}

        def output(stage):
            task = tasks.get(stage, {})
            return (task.get('output') or (task.get('result') or {}).get('output')) if task.get('status') == 'done' else None

        hd, cap, review = output('hd'), output('caption'), output('review')
        mc = sample.get('inputs', {}).get('source_mc') if sample['mode'] == 'mc_to_hd' else output('mc')
        if not all((hd, mc, cap, review)) or review.get('decision') != 'pass_minor':
            skipped.append({'id': sample['id'], 'reason': 'not_fully_reviewed_pass_minor'})
            continue
        if not cap.get('annotation_en') or not cap.get('annotation_zh'):
            raise ValueError(f'{sample["id"]}: bilingual actual-HD caption required')
        if cap.get('input_sha256', {}).get('hd') != hd['sha256'] or any(
            review.get('input_sha256', {}).get(k) != v['sha256'] for k, v in [('hd', hd), ('mc', mc)]
        ):
            raise ValueError(f'{sample["id"]}: caption/review hash mismatch')
        if sample['mode'] == 'hd_to_mc' and mc.get('input_sha256', {}).get('hd') != hd['sha256']:
            raise ValueError(f'{sample["id"]}: MC generation HD hash mismatch')
        if enforce_caption_policy and not sample.get('provenance', {}).get('legacy_caption_compat'):
            validate_caption(cap['annotation_en'], f'{sample["id"]}.annotation_en')
            validate_caption(cap['annotation_zh'], f'{sample["id"]}.annotation_zh')
            if review.get('mc_annotation_en'):
                validate_caption(review['mc_annotation_en'], f'{sample["id"]}.mc_annotation_en')
            if review.get('mc_annotation_zh'):
                validate_caption(review['mc_annotation_zh'], f'{sample["id"]}.mc_annotation_zh')
        audit = mc_sprite_audit(mc['path'], asset_type=sample['asset_type'])
        if not audit['passed']:
            if enforce_sprite_gate:
                raise ValueError(f'{sample["id"]}: MC failed sprite quality gate: {audit["hard_flags"]}')
            sprite_warnings.append({'id': sample['id'], 'hard_flags': audit['hard_flags'], 'soft_flags': audit['soft_flags']})
        elif audit['soft_flags']:
            sprite_warnings.append({'id': sample['id'], 'hard_flags': [], 'soft_flags': audit['soft_flags']})
        accepted.append((sample, tasks, hd, mc, cap, review, audit))

    if not accepted:
        raise ValueError('No fully reviewed pass_minor samples to export')

    # Validate all image bytes before creating a release directory.
    for sample, tasks, hd, mc, cap, review, _ in accepted:
        all_images = (
            [hd, mc]
            + [v for t in tasks.values() for v in (t.get('claimed_inputs') or {}).values() if v.get('path')]
            + [
                v for t in tasks.values()
                for v in [(t.get('result') or {}).get('reference'), ((t.get('result') or {}).get('output') or {}).get('reference')]
                if v and v.get('path')
            ]
        )
        for image in all_images:
            if _sha(Path(image['path'])) != image['sha256']:
                raise ValueError(f'{sample["id"]}: changed image: {image["path"]}')
            with Image.open(image['path']) as native:
                if native.format != 'PNG':
                    raise ValueError('Native PNG required for release images')
                for field, actual in [('width', native.width), ('height', native.height), ('mode', native.mode)]:
                    if field in image and image[field] != actual:
                        raise ValueError(f'Image {field} mismatch: {image["path"]}')

    destination.mkdir(parents=True)
    images, pairs, provenance, captions, prompts = [], [], [], [], []
    dedup = {}

    def copy_image(record, role, sample_id, description):
        source = Path(record['path'])
        digest = _sha(source)
        if digest not in dedup:
            rel = f'{role}/{digest}{source.suffix.lower()}'
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if _sha(target) != digest:
                raise ValueError('Copied bytes differ')
            with Image.open(target) as im:
                row = {'path': rel, 'sha256': digest, 'width': im.width, 'height': im.height, 'mode': im.mode, 'aliases': []}
            images.append(row)
            dedup[digest] = row
        row = dedup[digest]
        alias = {'sample_id': sample_id, 'role': role, 'source_path': str(source.resolve()), 'description': description}
        if alias not in row['aliases']:
            row['aliases'].append(alias)
        return row['path']

    for sample, tasks, hd, mc, cap, review, audit in accepted:
        sid = sample['id']
        hd_description = {'en': cap['annotation_en'], 'zh': cap['annotation_zh'], 'basis': 'actual_hd_reviewed'}
        source_basis = (
            'blind_mc16_verified'
            if sample.get('provenance', {}).get('blind_mc_verified') else
            ('source_mc_observed_provided' if sample.get('source_caption_en') or sample.get('source_caption_zh') else 'source_mc_caption_not_provided')
        )
        source_description = {'en': sample.get('source_caption_en', ''), 'zh': sample.get('source_caption_zh', ''), 'basis': source_basis}
        if sample['mode'] == 'mc_to_hd' and sample.get('provenance', {}).get('blind_mc_verified') and source_description['en'] and source_description['zh']:
            mc_description = {
                'en': review.get('mc_annotation_en') or source_description['en'],
                'zh': review.get('mc_annotation_zh') or source_description['zh'],
                'basis': 'blind_mc16_verified',
            }
        elif review.get('mc_annotation_en') and review.get('mc_annotation_zh'):
            mc_description = {'en': review['mc_annotation_en'], 'zh': review['mc_annotation_zh'], 'basis': 'actual_mc_reviewed'}
        elif sample['mode'] == 'mc_to_hd' and (source_description['en'] or source_description['zh']):
            mc_description = source_description
        else:
            mc_description = {**hd_description, 'basis': 'mc_semantic_derived_from_actual_hd'}

        pair = {
            'id': sid,
            'mode': sample['mode'],
            'asset_type': sample['asset_type'],
            'name_en': sample['name_en'],
            'name_zh': sample['name_zh'],
            'hd': copy_image(hd, 'hd', sid, hd_description),
            'mc': copy_image(mc, 'mc', sid, mc_description),
            'hd_sha256': hd['sha256'],
            'mc_sha256': mc['sha256'],
            'mc_annotation_basis': mc_description['basis'],
            'mc_sprite_metrics': audit['metrics'],
            'decision': 'pass_minor',
            'review': review,
        }
        refs = []
        for task in tasks.values():
            reference_inputs = dict(task.get('claimed_inputs') or {})
            extra = (task.get('result') or {}).get('reference') or ((task.get('result') or {}).get('output') or {}).get('reference')
            if extra:
                reference_inputs['reference'] = extra
            for role, value in reference_inputs.items():
                if role in ('reference', 'source_hd', 'source_mc') and value.get('path'):
                    description = hd_description if role == 'source_hd' else source_description
                    if role == 'reference':
                        from .transport import _reference_radius
                        radius = _reference_radius(value)
                        preprocessing = {
                            **value.get('preprocessing', {}),
                            'nearest_object_size': [896, 896],
                            'canvas_size': [1024, 1024],
                            'transparent_margin_px': 64,
                            'gaussian_radius_px': radius,
                            'alpha': 'premultiplied',
                        }
                        description = {
                            **source_description,
                            'basis': 'reference_inherits_source_mc_observation',
                            'preprocessing': preprocessing,
                            'reference_recipe': value['recipe'],
                        }
                    refs.append({'role': role, 'path': copy_image(value, 'references', sid, description), 'sha256': value['sha256']})
        pair['references'] = refs
        pairs.append(pair)

        caption = {
            'id': sid,
            'hd_sha256': hd['sha256'],
            'annotation_en': cap['annotation_en'],
            'annotation_zh': cap['annotation_zh'],
            'caption_basis': 'actual_hd_reviewed',
            'mc_sha256': mc['sha256'],
            'mc_annotation_en': mc_description['en'],
            'mc_annotation_zh': mc_description['zh'],
            'mc_caption_kind': mc_description['basis'],
            'mc_annotation_basis': mc_description['basis'],
            'source_caption_en': sample.get('source_caption_en', ''),
            'source_caption_zh': sample.get('source_caption_zh', ''),
        }
        captions.append(caption)
        prompts.append({'id': sid, 'generation_prompt': sample['generation_prompt'], 'purpose': 'generation_intent_not_observed_caption'})
        provenance.append({'id': sid, 'provenance': sample.get('provenance', {}), 'spec_sha256': sample.get('spec_sha256'), 'tasks': list(tasks.values())})

        for image_role, description in [('hd', hd_description), ('mc', mc_description)]:
            for language in ('en', 'zh'):
                image_caption = destination / (pair[image_role] + '.' + language + '.txt')
                if not image_caption.exists():
                    image_caption.write_text(description[language] + '\n', encoding='utf-8')
                alias_caption = destination / 'annotations' / 'clean' / (hashlib.sha256(sid.encode('utf-8')).hexdigest() + '.' + image_role + '.' + language + '.txt')
                alias_caption.parent.mkdir(parents=True, exist_ok=True)
                alias_caption.write_text(description[language] + '\n', encoding='utf-8')

        safe_id = re.sub(r'[^A-Za-z0-9_.-]', '_', sid)
        textdir = destination / 'annotations' / 'text'
        textdir.mkdir(parents=True, exist_ok=True)
        mc_basis = mc_description['basis']
        mc_en = mc_description['en']
        mc_zh = mc_description['zh']
        summary_text = (
            f'ID: {sid}\n'
            f'Actual HD caption EN:\n{cap["annotation_en"]}\n'
            f'实际高清图描述 ZH:\n{cap["annotation_zh"]}\n'
            f'MC caption EN ({mc_basis}):\n{mc_en}\n'
            f'MC 描述 ZH:\n{mc_zh}\n'
            f'Expanded generation prompt (intent):\n{sample["generation_prompt"]}\n'
            f'MC caption basis: {mc_basis}\n'
            f'Source caption EN: {caption["source_caption_en"]}\n'
            f'Source caption ZH: {caption["source_caption_zh"]}\n'
        )
        (textdir / (safe_id + '-' + hashlib.sha256(sid.encode('utf-8')).hexdigest()[:10] + '.txt')).write_text(
            summary_text, encoding='utf-8'
        )

    for name, rows in [
        ('metadata/images', images),
        ('metadata/pairs', pairs),
        ('metadata/provenance', provenance),
        ('annotations/fine_captions', captions),
        ('annotations/expanded_prompts', prompts),
    ]:
        _write_jsonl(destination / (name + '.jsonl'), rows)
    _write_jsonl(destination / 'metadata/retired_samples.jsonl', [s for s in samples if s.get('retired_reason')])

    with (destination / 'metadata' / 'pairs.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        fields = [
            'id', 'mode', 'asset_type', 'name_en', 'name_zh', 'hd', 'mc',
            'hd_sha256', 'mc_sha256', 'annotation_en', 'annotation_zh',
            'mc_annotation_en', 'mc_annotation_zh', 'mc_caption_kind', 'mc_annotation_basis',
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for pair, caption in zip(pairs, captions):
            writer.writerow({key: pair.get(key, caption.get(key, '')) for key in fields})

    schema_src = Path(__file__).with_name('schema.json')
    if schema_src.is_file():
        shutil.copyfile(schema_src, destination / 'schema.json')
    report = {
        'accepted': len(pairs),
        'skipped': skipped,
        'physical_images': len(images),
        'byte_preserving': True,
        'sprite_warnings_count': len(sprite_warnings),
        'sprite_warnings': sprite_warnings[:50],
        'archive_validation': 'see sibling .zip.validation.json receipt after export' if make_zip else 'not_requested',
    }
    (destination / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (destination / 'README.txt').write_text(
        'Offline MC_Gen v2 release\n'
        'Only completed pass_minor reviews with exact HD/MC hashes and validated object-only captions are included.\n'
        'Image files retain original bytes; metadata/images.jsonl lists every physical image and all aliases.\n'
        'MC captions prioritize blind MC16 verified observations (zero HD leakage) and are stored with explicit mc_annotation_basis.\n'
        'Expanded prompts describe generation intent separately from observed captions.\n',
        encoding='utf-8',
    )
    if make_zip:
        with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as z:
            for file in sorted(destination.rglob('*')):
                if file.is_file():
                    z.write(file, file.relative_to(destination).as_posix())
        with zipfile.ZipFile(archive) as z:
            bad = z.testzip()
            if bad:
                raise ValueError('ZIP CRC failed: ' + bad)
        report['zip'] = str(archive)
        report['zip_crc_verified'] = True
        receipt = {'archive': str(archive), 'sha256': _sha(archive), 'zip_crc_verified': True, 'accepted': len(pairs)}
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
        report['validation_receipt'] = str(receipt_path)
    return {**report, 'destination': str(destination)}
