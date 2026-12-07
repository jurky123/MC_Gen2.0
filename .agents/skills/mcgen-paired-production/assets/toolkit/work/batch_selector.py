"""Generic progressive source selector & quality reviser (v2).

Replaces hardcoded batch05 b5_pipeline.py with two critical fixes:
1. Enforces deterministic mc_sprite_audit BEFORE selection (rejects monochrome stencils,
   non-pixel bilinear blur, and heavy semi-transparent fog).
2. Deduplicates strictly by source row, visible_rgba_sha256, and palette_structure_sha256 —
   NEVER by stripping colors from honest common item names (which previously penalized honest
   names like "Orange Book" / "Turquoise Leggings" and selected bizarre evasive names!).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import shutil
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcgen_pipeline.prompt_policy import (
    POLICY_VERSION,
    build_hd_prompt,
    clean_spec,
    validate_bilingual_pair,
    validate_caption,
    validate_mc_against_alpha,
    validate_name_caption_consistency,
)
from mcgen_pipeline.quality_gate import mc_sprite_audit, visible_rgba_sha256
from mcgen_pipeline.queue import Queue
from mcgen_pipeline.transport import _png, _reference, _reference_recipe

ALIASES = dict(
    paper='books_scrolls',
    components='mechanical_parts',
    ranged_weapons='weapons',
    melee_weapons='weapons',
    food='food_drink',
    tools='craft_tools',
    precision_tools='craft_tools',
    armor='clothing_armor',
    materials='minerals_crystals',
    gems='minerals_crystals',
    natural='plants_seeds',
    plants='plants_seeds',
    instruments='musical_instruments',
)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _category(obs: dict) -> str:
    c = obs['actual_category']
    if c == 'accessories':
        return 'jewelry' if 'crown' in obs['actual_name_en'].lower() else 'clothing_armor'
    return ALIASES.get(c, c)


def _resolve(p: str | Path) -> Path:
    path = Path(p)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _write_json(p: Path, v) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding='utf-8')


def _write_rows(p: Path, rs: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rs), encoding='utf-8')


class _LockedQueue:
    def __init__(self, q, db):
        self.q, self.db = q, db

    def __getattr__(self, k):
        return getattr(self.q, k)

    @contextmanager
    def _db(self):
        yield self

    def execute(self, sql, *args):
        return self.db.execute('SELECT 1') if sql.strip().upper() == 'BEGIN IMMEDIATE' else self.db.execute(sql, *args)


def _source_rows(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='source_reviews'").fetchone():
        return []
    return [(json.loads(r['source']), json.loads(r['result'])) for r in db.execute("SELECT source,result FROM source_reviews WHERE status='done'")]


def eligibility(specs, reviewed, baseline):
    used_cids = {s['provenance'].get('selected_candidate_id', s['provenance'].get('candidate_id')) for s in specs}
    old_rows = set(baseline.get('official_row_indices', []))
    old_visible = set(baseline.get('mc16_visible_rgba_sha256', []))
    old_structure = set(baseline.get('mc16_palette_structure_sha256', []))
    used_rows = {s['provenance'].get('index') for s in specs if s['provenance'].get('index') is not None}
    used_visible = {s['provenance'].get('mc16_visible_rgba_sha256') for s in specs if s['provenance'].get('mc16_visible_rgba_sha256')}
    used_structure = {s['provenance'].get('mc16_palette_structure_sha256') for s in specs if s['provenance'].get('mc16_palette_structure_sha256')}

    eligible, excluded = [], []
    for s, o in reviewed:
        cid = s['candidate_id']
        if o.get('decision') != 'approve':
            continue
        if cid in baseline.get('manually_excluded_candidates', []):
            excluded.append(dict(candidate_id=cid, reason='manually_excluded_family'))
            continue
        if not all(o.get(k, '').strip() for k in ('hd_object_description_en', 'hd_object_description_zh')):
            excluded.append(dict(candidate_id=cid, reason='missing_independent_hd_description'))
            continue
        src_path = _resolve(s['source_file'])
        if not src_path.is_file():
            excluded.append(dict(candidate_id=cid, reason='missing_source_file'))
            continue
        audit = mc_sprite_audit(src_path)
        if not audit['passed']:
            excluded.append(dict(candidate_id=cid, reason='failed_sprite_gate:' + ','.join(audit['hard_flags'])))
            continue
        vis_hash = s.get('mc16_visible_rgba_sha256') or audit['metrics']['visible_rgba_sha256']
        struct_hash = s.get('mc16_palette_structure_sha256') or audit['metrics']['palette_structure_sha256']

        reason = None
        if cid in used_cids:
            reason = 'already_selected_or_retired'
        elif s.get('index') is not None and s['index'] in old_rows | used_rows:
            reason = 'historical_or_used_row'
        elif vis_hash in old_visible | used_visible:
            reason = 'duplicate_visible_pixels'
        elif struct_hash in old_structure | used_structure:
            reason = 'duplicate_palette_structure'
        if reason:
            excluded.append(dict(candidate_id=cid, reason=reason))
            continue
        s = {**s, 'mc16_visible_rgba_sha256': vis_hash, 'mc16_palette_structure_sha256': struct_hash}
        eligible.append((s, o, audit))
    return eligible, excluded, used_rows, used_visible, used_structure


def choose(specs, reviewed, baseline, take, max_per_mod, preferred_per_mod=8):
    active = [s for s in specs if not s.get('retired_reason')]
    eligible, excluded, used_rows, used_visible, used_structure = eligibility(specs, reviewed, baseline)
    cats = collections.Counter(s['provenance'].get('category', 'unknown') for s in active)
    mods = collections.Counter(s['provenance'].get('mod_slug', 'unknown') for s in active)
    available = collections.Counter(_category(o) for _, o, _ in eligible)
    selected = []
    remaining = list(eligible)
    while len(selected) < take:
        options = []
        for idx, (s, o, audit) in enumerate(remaining):
            mod = s.get('mod_slug', 'unknown')
            if (
                (s.get('index') is not None and s['index'] in used_rows)
                or s['mc16_visible_rgba_sha256'] in used_visible
                or s['mc16_palette_structure_sha256'] in used_structure
                or mods[mod] >= max_per_mod
            ):
                continue
            options.append(((mods[mod] >= preferred_per_mod, cats[_category(o)], mods[mod], available[_category(o)], s['candidate_id']), idx))
        if not options:
            break
        _, idx = min(options)
        s, o, audit = remaining.pop(idx)
        selected.append((s, o, audit))
        cats[_category(o)] += 1
        mods[s.get('mod_slug', 'unknown')] += 1
        if s.get('index') is not None:
            used_rows.add(s['index'])
        used_visible.add(s['mc16_visible_rgba_sha256'])
        used_structure.add(s['mc16_palette_structure_sha256'])
    reserves = [
        dict(candidate_id=s['candidate_id'], source=s, source_review=o, actual_category=_category(o))
        for s, o, _ in remaining
        if s['mc16_visible_rgba_sha256'] not in used_visible and s['mc16_palette_structure_sha256'] not in used_structure
    ]
    return selected, reserves, excluded, cats, mods


def freeze_source(batch: Path, s: dict, o: dict, audit: dict, sid: str, audit_path: Path, baseline_path: Path | None):
    for key in ('actual_name_en', 'actual_name_zh', 'actual_caption_en', 'actual_caption_zh', 'actual_category'):
        if not o.get(key, '').strip():
            raise ValueError('Approved source review missing ' + key)
    validate_caption(o['actual_name_en'], 'actual_name_en')
    validate_caption(o['actual_name_zh'], 'actual_name_zh')
    validate_bilingual_pair(o['actual_caption_en'], o['actual_caption_zh'], role='mc')
    validate_name_caption_consistency(o['actual_name_en'], o['actual_name_zh'], o['actual_caption_en'], o['actual_caption_zh'])
    validate_mc_against_alpha(o['actual_caption_en'], o['actual_caption_zh'], audit['alpha'])

    src = _resolve(s['source_file'])
    data = src.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != s.get('source_png_sha256', digest) or digest != o['source_sha256']:
        raise ValueError('Changed reviewed source bytes: ' + sid)
    with Image.open(src) as im:
        if im.format != 'PNG' or im.mode != 'RGBA' or im.size != (16, 16):
            raise ValueError('Final source must be native 16x16 RGBA PNG')
        if visible_rgba_sha256(im) != s['mc16_visible_rgba_sha256']:
            raise ValueError('Source visible pixel hash mismatch')

    dst = batch / 'source16' / (sid + '.png')
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if _sha(src) != _sha(dst):
            raise ValueError('Immutable source destination differs')
    else:
        shutil.copyfile(src, dst)

    refdata = _reference(data, 16)
    ref = batch / 'references_frozen' / (sid + '.png')
    ref.parent.mkdir(exist_ok=True)
    if ref.exists() and ref.read_bytes() != refdata:
        raise ValueError('Immutable frozen reference differs')
    if not ref.exists():
        ref.write_bytes(refdata)

    spec_in = dict(
        id=sid,
        mode='mc_to_hd',
        asset_type='item_icon',
        name_en=o['actual_name_en'],
        name_zh=o['actual_name_zh'],
        source_caption_en=o['actual_caption_en'],
        source_caption_zh=o['actual_caption_zh'],
        hd_object_description_en=o['hd_object_description_en'],
        hd_object_description_zh=o['hd_object_description_zh'],
        provenance={'reference_blur_radius': 16},
    )
    prompt = build_hd_prompt(spec_in)
    prov = dict(
        s,
        origin='dataset_mc',
        category=_category(o),
        actual_source_review=o,
        selected_candidate_id=s['candidate_id'],
        review_status='actual_source_visual_approved',
        blind_mc_verified=True,
        mc_sprite_metrics=audit['metrics'],
        dedup_baseline=str(baseline_path) if baseline_path else None,
        selection_audit=str(audit_path),
        reference_blur_radius=16,
        frozen_reference={**_png(refdata), 'path': str(ref), 'recipe': _reference_recipe(16), 'radius': 16},
        frozen_generation_prompt_sha256=hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
        maximum_image_corrections=1,
        prompt_policy_version=POLICY_VERSION,
    )
    return dict(
        id=sid,
        mode='mc_to_hd',
        asset_type='item_icon',
        origin='dataset_mc',
        name_en=o['actual_name_en'],
        name_zh=o['actual_name_zh'],
        source_mc=str(dst),
        source_caption_en=o['actual_caption_en'],
        source_caption_zh=o['actual_caption_zh'],
        hd_object_description_en=o['hd_object_description_en'],
        hd_object_description_zh=o['hd_object_description_zh'],
        group_id=f"mcgen_row_{s.get('index', sid)}",
        provenance=prov,
        generation_prompt=prompt,
    )


def _get_specs(db):
    return [dict(json.loads(r['spec']), retired_reason=r['retired_reason']) for r in db.execute('SELECT spec,retired_reason FROM samples ORDER BY rowid')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--id-prefix', default='MC')
    p.add_argument('--baseline', type=Path)
    p.add_argument('--audit-dir', type=Path)
    p.add_argument('--target', type=int, default=1000)
    p.add_argument('--preferred-per-mod', type=int, default=8)
    p.add_argument('--max-per-mod', type=int, default=15)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('status')
    s = sub.add_parser('select')
    s.add_argument('--take', type=int, default=100)
    s.add_argument('--commit', action='store_true')
    s = sub.add_parser('revise')
    s.add_argument('--sample-id', required=True)
    s.add_argument('--descriptions', type=Path, required=True)
    s.add_argument('--reason', required=True)
    s.add_argument('--evidence', required=True)
    s.add_argument('--commit', action='store_true')
    a = p.parse_args()

    batch = a.batch.resolve()
    if not (batch / 'queue.sqlite3').is_file():
        p.error('Existing batch queue.sqlite3 required')
    q = Queue(batch / 'queue.sqlite3')
    audit_dir = (a.audit_dir or batch / 'selection_audit').resolve()
    baseline = json.loads(a.baseline.read_text(encoding='utf-8')) if a.baseline and a.baseline.is_file() else {}

    if a.command == 'status':
        with q._db() as db:
            sr = _source_rows(db)
            stages = [dict(r) for r in db.execute('SELECT t.stage,t.status,count(*) n FROM tasks t JOIN samples s ON s.id=t.sample_id WHERE s.retired_reason IS NULL GROUP BY t.stage,t.status')]
        print(json.dumps(dict(target=a.target, **q.stats(), stages=stages, source_reviewed=len(sr), source_approved=sum(o.get('decision') == 'approve' for _, o in sr)), ensure_ascii=False, indent=2))
        return

    if a.command == 'select':
        with q._db() as db:
            db.execute('BEGIN IMMEDIATE')
            specs = _get_specs(db)
            active = sum(not s.get('retired_reason') for s in specs)
            reviewed = _source_rows(db)
            picked, reserves, excluded, cats, mods = choose(specs, reviewed, baseline, min(a.take, max(0, a.target - active)), a.max_per_mod, a.preferred_per_mod)
            report = dict(
                target=a.target, active_before=active, new_selected=len(picked), active_after=active + len(picked),
                reviewed=len(reviewed), approved=sum(o.get('decision') == 'approve' for _, o in reviewed),
                categories=dict(cats), unique_mods=len(mods), reserves=len(reserves),
                excluded_reasons=dict(collections.Counter(x['reason'] for x in excluded)),
                commit=a.commit,
            )
            if a.commit and picked:
                run = batch / 'selection_batches' / uuid.uuid4().hex
                run.mkdir(parents=True)
                pat = re.compile(re.escape(a.id_prefix) + r'_(\d+)')
                number = max((int(m.group(1)) for s in specs if (m := pat.fullmatch(s['id']))), default=0) + 1
                new = [freeze_source(batch, s, o, aud, f'{a.id_prefix}_{number + n:04d}', run / 'report.json', a.baseline) for n, (s, o, aud) in enumerate(picked)]
                report['ingest'] = Queue.add_samples(_LockedQueue(q, db), new, enforce_sprite_gate=True)
                report['sample_ids'] = [s['id'] for s in new]
                _write_rows(run / 'specs.jsonl', new)
                _write_rows(run / 'reserves.jsonl', reserves)
                _write_rows(run / 'excluded.jsonl', excluded)
                _write_json(run / 'report.json', report)
                q._event(db, 'progressive_selection', **report)
        _write_json(audit_dir / 'latest_selection_report.json', report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    with q._db() as db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT * FROM samples WHERE id=?', (a.sample_id,)).fetchone()
        if not row or row['retired_reason']:
            raise ValueError('Need active original sample')
        old = json.loads(row['spec'])
        ts = [dict(r) for r in db.execute('SELECT * FROM tasks WHERE sample_id=?', (a.sample_id,))]
        if old['provenance'].get('quality_revision', 0) >= 1:
            raise ValueError('One image correction exhausted; use unrelated approved replacement')
        if any(t['status'] in ('claimed', 'needs_reconcile') for t in ts):
            raise ValueError('First reconcile actual in-flight owners')
        review = next(t for t in ts if t['stage'] == 'review')
        if review['status'] != 'done' or json.loads(review['result'])['output']['decision'] != 'major_mismatch':
            raise ValueError('Actual major review required for one image correction')
        descriptions = json.loads(a.descriptions.read_text(encoding='utf-8-sig'))
        descriptions = descriptions.get(old['id'], descriptions)
        new = clean_spec(old, descriptions)
        new['id'] = old['id'] + '_R1'
        new['provenance'].update(
            quality_revision=1, replaces=old['id'], revision_reason=a.reason, revision_evidence=a.evidence,
            frozen_generation_prompt_sha256=hashlib.sha256(new['generation_prompt'].encode('utf-8')).hexdigest(),
        )
        result = dict(original_id=old['id'], replacement_id=new['id'], quality_revision=1, reason=a.reason, commit=a.commit)
        if a.commit:
            _write_json(batch / 'quality_revisions' / (old['id'] + '_first_audit.json'), dict(sample=dict(row), tasks=ts, observed_correction=result))
            proxy = _LockedQueue(q, db)
            Queue.add_samples(proxy, [new], enforce_sprite_gate=True)
            Queue.retire(proxy, old['id'], 'once-only observed correction: ' + a.reason, new['id'])
            q._event(db, 'quality_revision', **result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
