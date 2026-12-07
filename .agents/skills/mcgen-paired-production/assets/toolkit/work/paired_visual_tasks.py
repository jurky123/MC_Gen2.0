"""Both-route actual HD/MC caption and pair review (v2, multi-bg cards + full v3 validators). No model calls."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcgen_pipeline.prompt_policy import (
    CONTINUOUS_POLICY_VERSIONS,
    validate_bilingual_pair,
    validate_hd_mc_independence,
    validate_hd_style_review,
    validate_mc_against_alpha,
)
from mcgen_pipeline.prompts import build_stage_prompt
from mcgen_pipeline.quality_gate import alpha_audit, render_pair_review_card
from mcgen_pipeline.queue import Queue, _json, _sha
from mcgen_pipeline.remote_worker import seal_result


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8-sig').splitlines() if x.strip()]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in value), encoding='utf-8')
    temp.replace(path)


def exact_review(q, sid, owner):
    """Atomically claim only this sample; never leases unrelated ready review work."""
    with q._db() as db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute("SELECT * FROM tasks WHERE stage='review' AND sample_id=?", (sid,)).fetchone()
        specrow = db.execute('SELECT * FROM samples WHERE id=?', (sid,)).fetchone()
        if specrow['retired_reason']:
            raise ValueError('Retired sample ' + sid)
        spec = json.loads(specrow['spec'])
        if row['status'] == 'pending':
            inputs = q._inputs(db, row)
            if inputs is None:
                raise ValueError('Review dependencies not ready ' + sid)
            for meta in inputs.values():
                if _sha(meta['path']) != meta['sha256']:
                    raise ValueError('Changed actual input ' + sid)
            prompt = build_stage_prompt(spec, 'review')
            digest = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
            db.execute(
                "UPDATE tasks SET status='claimed',attempt=?,claim_token=?,owner=?,lease_until=?,claimed_inputs=?,generation_prompt=?,prompt_sha256=? WHERE task_id=?",
                (row['attempt'] + 1, uuid.uuid4().hex, owner, time.time() + 86400, _json(inputs), prompt, digest, row['task_id']),
            )
            updated = db.execute('SELECT * FROM tasks WHERE task_id=?', (row['task_id'],)).fetchone()
            q._event(db, 'claimed', row['task_id'], attempt=updated['attempt'], owner=owner, claim_token=updated['claim_token'])
            row = updated
        elif row['status'] not in ('claimed', 'done') or row['owner'] != owner:
            raise ValueError('Review already owned or requires reconcile: ' + sid)
        return {
            **{k: row[k] for k in ('task_id', 'sample_id', 'stage', 'attempt', 'claim_token', 'owner', 'prompt_sha256', 'generation_prompt')},
            'inputs': json.loads(row['claimed_inputs']),
            'sample': spec,
        }


def sheet(tasks, outdir: Path) -> list[str]:
    """Render one 4-panel multi-background inspection card PNG per pair task."""
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for idx, t in enumerate(tasks, 1):
        locked = ''
        if t.get('sample', {}).get('mode') == 'mc_to_hd' and t.get('sample', {}).get('provenance', {}).get('blind_mc_verified'):
            locked = t['sample'].get('source_caption_en', '')
        card = render_pair_review_card(
            t['inputs']['hd']['path'],
            t['inputs']['mc']['path'],
            t['sample_id'],
            hd_sha256=t['inputs']['hd']['sha256'],
            mc_sha256=t['inputs']['mc']['sha256'],
            locked_mc_caption=locked,
        )
        safe = ''.join(c if c.isalnum() or c in '_-.' else '_' for c in t['sample_id'])
        path = outdir / f'pair-{idx:03d}-{safe}.png'
        card.save(path)
        paths.append(str(path.resolve()))
    return paths


def pair_inputs(q, db, row):
    sample = db.execute('SELECT spec,inputs,retired_reason FROM samples WHERE id=?', (row['sample_id'],)).fetchone()
    if sample['retired_reason']:
        return None
    spec = json.loads(sample['spec'])
    source = json.loads(sample['inputs'])
    cap_inputs = q._inputs(db, row)
    if cap_inputs is None:
        return None
    if spec['mode'] == 'mc_to_hd':
        mc = source['source_mc']
    else:
        mc_task = db.execute("SELECT status,result FROM tasks WHERE sample_id=? AND stage='mc'", (row['sample_id'],)).fetchone()
        if not mc_task or mc_task['status'] != 'done':
            return None
        mc = json.loads(mc_task['result'])['output']
    images = {'hd': cap_inputs['hd'], 'mc': {k: mc[k] for k in ('path', 'sha256', 'rgba_sha256') if k in mc}}
    for meta in images.values():
        if _sha(meta['path']) != meta['sha256']:
            raise ValueError('Changed image ' + row['sample_id'])
    return spec, cap_inputs, images


def claim_pairs(q, owner, limit, mode=None, sample_ids=None):
    if not owner or limit < 1:
        raise ValueError('Need owner and positive limit')
    tasks = []
    with q._db() as db:
        db.execute('BEGIN IMMEDIATE')
        owned = db.execute("SELECT * FROM tasks WHERE stage='caption' AND status='claimed' AND owner=? ORDER BY rowid", (owner,)).fetchall()
        candidates = owned or db.execute("SELECT * FROM tasks WHERE stage='caption' AND status='pending' ORDER BY rowid").fetchall()
        for row in candidates:
            if sample_ids and row['sample_id'] not in sample_ids:
                continue
            ready = pair_inputs(q, db, row)
            if ready is None:
                if owned:
                    raise ValueError('Owned pair no longer ready ' + row['sample_id'])
                continue
            spec, inputs, images = ready
            if mode and spec['mode'] != mode:
                if owned:
                    raise ValueError('Owner recovery mode mismatch')
                continue
            if row['status'] == 'pending':
                prompt = build_stage_prompt(spec, 'caption')
                digest = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
                db.execute(
                    "UPDATE tasks SET status='claimed',attempt=?,claim_token=?,owner=?,lease_until=?,claimed_inputs=?,generation_prompt=?,prompt_sha256=? WHERE task_id=?",
                    (row['attempt'] + 1, uuid.uuid4().hex, owner, time.time() + 86400, _json(inputs), prompt, digest, row['task_id']),
                )
                row = db.execute('SELECT * FROM tasks WHERE task_id=?', (row['task_id'],)).fetchone()
                q._event(db, 'claimed', row['task_id'], attempt=row['attempt'], owner=owner, claim_token=row['claim_token'])
            claimed = json.loads(row['claimed_inputs'])
            if claimed != inputs:
                raise ValueError('Changed claimed inputs ' + row['sample_id'])
            tasks.append({
                **{k: row[k] for k in ('task_id', 'sample_id', 'stage', 'attempt', 'claim_token', 'owner', 'generation_prompt', 'prompt_sha256')},
                'sample': spec,
                'inputs': claimed,
                'visual_inputs': images,
            })
            if not owned and len(tasks) >= limit:
                break
    return tasks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, required=True)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('claim')
    a.add_argument('--owner', required=True)
    a.add_argument('--limit', type=int, default=12)
    a.add_argument('--outdir', type=Path, required=True)
    a.add_argument('--mode', choices=['mc_to_hd', 'hd_to_mc'])
    a.add_argument('--sample-id', nargs='+')
    a = sub.add_parser('finish')
    a.add_argument('--observations', type=Path, required=True)
    a.add_argument('--tasks', type=Path, required=True)
    args = p.parse_args()
    batch = args.batch.resolve()
    if not (batch / 'queue.sqlite3').is_file():
        p.error('Batch queue does not exist')
    q = Queue(batch / 'queue.sqlite3')

    if args.command == 'claim':
        out = args.outdir.resolve()
        out.mkdir(parents=True, exist_ok=True)
        target = out / 'tasks.jsonl'
        if target.exists():
            tasks = rows(target)
            if any(t['owner'] != args.owner for t in tasks):
                p.error('This folder belongs to another owner')
            with q._db() as db:
                for t in tasks:
                    row = db.execute('SELECT * FROM tasks WHERE task_id=?', (t['task_id'],)).fetchone()
                    if not row or row['owner'] != args.owner or row['claim_token'] != t['claim_token']:
                        p.error('Manifest does not match this queue/claim')
                    if pair_inputs(q, db, row)[2] != t['visual_inputs']:
                        p.error('Manifest image binding changed')
        else:
            tasks = claim_pairs(q, args.owner, args.limit, args.mode, args.sample_id)
            save(target, tasks)
        render = [{**t, 'inputs': t['visual_inputs']} for t in tasks]
        pages = sheet(render, out / 'cards')
        print(json.dumps({'tasks': str(target), 'count': len(tasks), 'cards': pages}, ensure_ascii=False))
        return

    tasks = rows(args.tasks)
    obs = rows(args.observations)
    tm = {t['sample_id']: t for t in tasks}
    if len(tm) != len(tasks) or len({o['sample_id'] for o in obs}) != len(obs):
        p.error('Duplicate sample IDs')
    if not obs:
        p.error('No actual visual observations supplied')

    validated = []
    for o in obs:
        t = tm[o['sample_id']]
        images = t['visual_inputs']
        if o.get('hd_sha256') != images['hd']['sha256'] or o.get('mc_sha256') != images['mc']['sha256']:
            p.error('Explicit observed HD/MC SHA256 mismatch: ' + o['sample_id'])
        for meta in images.values():
            if _sha(meta['path']) != meta['sha256']:
                p.error('Observed input bytes changed: ' + o['sample_id'])
        # Support Blind-MC caption lock inheritance for mc_to_hd
        mc_en = o.get('mc_annotation_en')
        mc_zh = o.get('mc_annotation_zh')
        if t['sample']['mode'] == 'mc_to_hd' and t['sample'].get('provenance', {}).get('blind_mc_verified'):
            mc_en = mc_en or t['sample'].get('source_caption_en')
            mc_zh = mc_zh or t['sample'].get('source_caption_zh')
        validate_bilingual_pair(o.get('annotation_en', ''), o.get('annotation_zh', ''), role='hd')
        validate_bilingual_pair(mc_en or '', mc_zh or '', role='mc')
        validate_hd_mc_independence(o['annotation_en'], mc_en)
        validate_mc_against_alpha(mc_en, mc_zh, alpha_audit(images['mc']['path']))
        if o.get('decision') not in ('pass_minor', 'major_mismatch') or not isinstance(o.get('checks'), dict) or not o['checks']:
            p.error('Need decision and nonempty checks: ' + o['sample_id'])
        if t['sample'].get('provenance', {}).get('prompt_policy_version') in CONTINUOUS_POLICY_VERSIONS:
            validate_hd_style_review(
                dict(decision=o['decision'], style_decision=o.get('style_decision'), hd_style_notes=o.get('hd_style_notes')),
                require_notes=True,
            )
        validated.append({**o, 'mc_annotation_en': mc_en, 'mc_annotation_zh': mc_zh})

    receipt = []
    for o in validated:
        t = tm[o['sample_id']]
        cap = seal_result(t, annotation_en=o['annotation_en'], annotation_zh=o['annotation_zh'])
        cap['observation_notes'] = o.get('notes', '')
        q.complete(cap)
        review = exact_review(q, t['sample_id'], t['owner'] + '-review')
        if review['inputs']['hd']['sha256'] != o['hd_sha256'] or review['inputs']['mc']['sha256'] != o['mc_sha256']:
            raise ValueError('Review actual image binding changed')
        record = seal_result(
            review,
            decision=o['decision'],
            checks=o['checks'],
            mc_annotation_en=o['mc_annotation_en'],
            mc_annotation_zh=o['mc_annotation_zh'],
            hd_style_decision=o.get('style_decision'),
            hd_style_notes=o.get('hd_style_notes'),
        )
        record['observation_notes'] = o.get('notes', '')
        q.complete(record)
        receipt.append({'sample_id': o['sample_id'], 'hd_sha256': o['hd_sha256'], 'mc_sha256': o['mc_sha256'], 'decision': o['decision']})

    save(args.observations.with_suffix('.completion.jsonl'), receipt)
    save(args.observations.with_suffix('.major_mismatch.jsonl'), [o for o in validated if o['decision'] == 'major_mismatch'])
    print(json.dumps({
        'completed': len(receipt),
        'pass_minor': sum(r['decision'] == 'pass_minor' for r in receipt),
        'major_mismatch': sum(r['decision'] == 'major_mismatch' for r in receipt),
        'stats': q.stats(),
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
