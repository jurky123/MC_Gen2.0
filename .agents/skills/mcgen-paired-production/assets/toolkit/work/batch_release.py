"""Generic release readiness verifier & immutable publisher (v2).

Fixes the stale 'continuous-object-v1' bug from legacy release_batch05.py:
- Checks CONTINUOUS_POLICY_VERSIONS (v1/v2/v3) for hd_style_decision == 'continuous_hd'.
- Enforces deterministic mc_sprite_audit, v3 caption validation, EN/ZH parity,
  alpha-hole contradiction checks, HD->MC independence, and pixel/structure dedup.
- Supports optional stratified post-audit receipt verification before publishing.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sqlite3
import sys
import zipfile
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcgen_pipeline.catalog import export_dataset
from mcgen_pipeline.prompt_policy import (
    CONTINUOUS_POLICY_VERSIONS,
    validate_bilingual_pair,
    validate_caption,
    validate_hd_mc_independence,
    validate_mc_against_alpha,
    validate_name_caption_consistency,
)
from mcgen_pipeline.quality_gate import mc_sprite_audit, visible_rgba_sha256
from mcgen_pipeline.queue import Queue
from mcgen_pipeline.transport import _reference_radius

CHECKS = ('identity', 'quantity', 'main_palette', 'orientation', 'key_structure', 'asset_type')


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def inspect_batch(
    batch: Path,
    expected: int | None = None,
    baseline_path: Path | None = None,
    enforce_sprite_gate: bool = True,
    audit_receipt_path: Path | None = None,
    max_audit_major_rate: float = 0.03,
):
    q = Queue(batch / 'queue.sqlite3')
    samples = q.export_samples()
    active = [s for s in samples if not s.get('retired_reason')]
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_mc: set[str] = set()
    seen_hd: set[str] = set()
    seen_struct: set[str] = set()

    baseline = json.loads(baseline_path.read_text(encoding='utf-8')) if baseline_path and baseline_path.is_file() else {}
    excluded_mc = set(baseline.get('mc16_visible_rgba_sha256', []))
    excluded_struct = set(baseline.get('mc16_palette_structure_sha256', []))

    for s in active:
        sid = s['id']
        ts = {t['stage']: t for t in s['tasks']}
        pr = s.get('provenance', {})

        def check(ok: bool, message: str):
            if not ok:
                errors.append(f'{sid}: {message}')

        check(sid not in seen_ids, 'duplicate ID')
        seen_ids.add(sid)
        check(all(t['status'] == 'done' for t in ts.values()), 'unfinished tasks')
        if not all(ts.get(k, {}).get('status') == 'done' for k in ('hd', 'caption', 'review')):
            continue

        hd = ts['hd']['result']['output']
        mc = s['inputs']['source_mc'] if s['mode'] == 'mc_to_hd' else ts['mc']['result']['output']
        cap = ts['caption']['result']['output']
        rev = ts['review']['result']['output']

        check(ts['hd'].get('owner') != ts['caption'].get('owner'), 'independent HD observer required')
        check(rev.get('decision') == 'pass_minor', 'review not accepted as pass_minor')
        if pr.get('prompt_policy_version') in CONTINUOUS_POLICY_VERSIONS:
            check(rev.get('hd_style_decision') == 'continuous_hd', 'continuous_hd style decision required')
        check(all(rev.get('checks', {}).get(k) in (True, 'pass') for k in CHECKS), 'six checks not all passed')

        # Validate captions + EN/ZH parity + HD/MC independence + name consistency + alpha truth
        try:
            validate_caption(s['name_en'], 'name_en')
            validate_caption(s['name_zh'], 'name_zh')
            validate_bilingual_pair(cap.get('annotation_en', ''), cap.get('annotation_zh', ''), role='hd')
            validate_bilingual_pair(rev.get('mc_annotation_en', ''), rev.get('mc_annotation_zh', ''), role='mc')
            validate_hd_mc_independence(cap['annotation_en'], rev['mc_annotation_en'])
            validate_name_caption_consistency(s['name_en'], s['name_zh'], rev['mc_annotation_en'], rev['mc_annotation_zh'])
        except ValueError as exc:
            check(False, str(exc))

        check(cap.get('input_sha256', {}).get('hd') == hd['sha256'], 'HD caption SHA binding mismatch')
        for role, rec in (('hd', hd), ('mc', mc)):
            check(rev.get('input_sha256', {}).get(role) == rec['sha256'], f'review {role} SHA binding mismatch')
            path = Path(rec['path'])
            check(path.is_file(), f'missing {role} file')
            if not path.is_file():
                continue
            check(_sha(path) == rec['sha256'], f'changed {role} bytes')
            with Image.open(path) as im:
                check(im.format == 'PNG', f'native PNG required for {role}')
                if role == 'mc':
                    check(im.size == (16, 16), 'MC must be 16x16')
                    if s['asset_type'] == 'item_icon':
                        check(im.mode == 'RGBA', 'item_icon MC must be RGBA')
                    audit = mc_sprite_audit(im, asset_type=s['asset_type'])
                    if enforce_sprite_gate:
                        check(audit['passed'], f"MC failed sprite gate: {audit['hard_flags']}")
                    try:
                        validate_mc_against_alpha(rev.get('mc_annotation_en', ''), rev.get('mc_annotation_zh', ''), audit['alpha'])
                    except ValueError as exc:
                        check(False, str(exc))
                    vis = audit['metrics']['visible_rgba_sha256']
                    st = audit['metrics']['palette_structure_sha256']
                    check(vis not in seen_mc and vis not in excluded_mc, 'duplicate visible MC pixels')
                    check(st not in seen_struct and st not in excluded_struct, 'duplicate MC palette structure')
                    seen_mc.add(vis)
                    seen_struct.add(st)
                else:
                    check(im.width == im.height and im.width >= 1024, 'HD must be square >=1024')
                    vis_hd = visible_rgba_sha256(im)
                    check(vis_hd not in seen_hd, 'duplicate visible HD pixels')
                    seen_hd.add(vis_hd)

        if s['mode'] == 'mc_to_hd':
            ref = ts['hd']['result'].get('reference') or hd.get('reference') or ts['hd'].get('claimed_inputs', {}).get('reference')
            expected_r = pr.get('reference_blur_radius', 16)
            check(bool(ref) and _reference_radius(ref) == expected_r, f'actual reference radius != {expected_r}')

    if expected is not None and len(active) != expected:
        errors.insert(0, f'Expected {expected} active pairs; found {len(active)}')

    if audit_receipt_path is not None:
        if not audit_receipt_path.is_file():
            errors.insert(0, f'Missing stratified post-audit receipt: {audit_receipt_path}')
        else:
            rec = json.loads(audit_receipt_path.read_text(encoding='utf-8-sig'))
            rate = float(rec.get('major_rate', 1.0))
            if rate > max_audit_major_rate:
                errors.insert(0, f'Stratified audit major_rate {rate:.3f} exceeds limit {max_audit_major_rate:.3f}')

    return q, samples, active, dict(ready=not errors, active=len(active), expected=expected, error_count=len(errors), errors=errors[:100])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--expected', type=int)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--audit-receipt', type=Path)
    p.add_argument('--max-audit-major-rate', type=float, default=0.03)
    p.add_argument('--allow-sprite-warnings', action='store_true')
    p.add_argument('--check', action='store_true')
    p.add_argument('--no-zip', action='store_true')
    a = p.parse_args()

    batch = a.batch.resolve()
    if not (batch / 'queue.sqlite3').is_file():
        p.error('Existing batch queue.sqlite3 required')
    q, samples, active, readiness = inspect_batch(
        batch,
        expected=a.expected,
        baseline_path=a.baseline.resolve() if a.baseline else None,
        enforce_sprite_gate=not a.allow_sprite_warnings,
        audit_receipt_path=a.audit_receipt.resolve() if a.audit_receipt else None,
        max_audit_major_rate=a.max_audit_major_rate,
    )
    if a.check:
        print(json.dumps(readiness, ensure_ascii=False, indent=2))
        if not readiness['ready']:
            sys.exit(2)
        return
    if not readiness['ready']:
        print(json.dumps(readiness, ensure_ascii=False, indent=2), file=sys.stderr)
        sys.exit(2)

    out = (a.out or batch / 'release').resolve()
    report = export_dataset(samples, out, make_zip=not a.no_zip, enforce_sprite_gate=not a.allow_sprite_warnings)
    # Backup immutable SQLite audit snapshot alongside release
    audit_dir = out / 'audit'
    audit_dir.mkdir(exist_ok=True)
    with sqlite3.connect(q.db_path) as src, sqlite3.connect(audit_dir / 'queue.sqlite3') as dst:
        src.backup(dst)
    print(json.dumps({'readiness': readiness, 'export': report}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
