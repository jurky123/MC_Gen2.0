"""Read-only image review and versioned caption overlays in the production SQLite (v2).

These rows never become production samples or increase the target pair count.
Upgrades: drops 25-word MC padding floor; enforces meta-leakage ban, EN/ZH parity,
alpha-hole contradiction checks, and HD->MC copy-leak prevention.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from .prompt_policy import (
    HD_STYLE_GUIDANCE,
    validate_bilingual_pair,
    validate_caption,
    validate_hd_description,
    validate_hd_mc_independence,
    validate_hd_style_review,
    validate_mc_against_alpha,
)
from .quality_gate import alpha_audit
from .queue import _json, _sha

TEXTS = ('annotation_en', 'annotation_zh', 'mc_annotation_en', 'mc_annotation_zh')
INSTRUCTIONS = (
    'REMEDIATION REVIEW ONLY. Inspect this ONE bound multi-background HD/MC card and read its printed VISUAL ID. '
    'Return batch_id, sample_id, observed_visual_id, hd_sha256, mc_sha256, style_decision '
    '(continuous_hd|blocky_hd|unclear), annotation_en/zh (HD, 25-65 English words), '
    'mc_annotation_en/zh (MC16 ONLY, concise truthful 12-40 English words, NO padding), and notes. '
    'No meta-framing ("The MC shows", "MC呈现") and no pixel/voxel/mosaic/Minecraft style wording. '
    'Never infer MC micro-texture, clasps, hinges, or holes from HD; cross-check every opening against mc_alpha_audit. '
    + HD_STYLE_GUIDANCE.replace('hd_style_notes', 'notes') + ' '
    'For blocky_hd also return independent hd_object_description_en/zh based strictly on visible MC16 structure. '
    'Submit immediately before looking at the next task.'
)


def ensure_schema(db):
    db.executescript('''
    CREATE TABLE IF NOT EXISTS remediation_reviews(
      external_key TEXT PRIMARY KEY, record TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
      owner TEXT, token TEXT, result TEXT, accepted_submission INTEGER,
      UNIQUE(external_key,record));
    INSERT OR IGNORE INTO hub_settings VALUES('remediation_paused','true');
    ''')


def counts(db):
    result = {r['status']: r['n'] for r in db.execute('SELECT status,count(*) n FROM remediation_reviews GROUP BY status')}
    decisions = {}
    for r in db.execute("SELECT result FROM remediation_reviews WHERE status='done'"):
        decision = json.loads(r[0])['style_decision']
        decisions[decision] = decisions.get(decision, 0) + 1
    return dict(
        status=result,
        style_decisions=decisions,
        paused=json.loads(db.execute("SELECT value FROM hub_settings WHERE key='remediation_paused'").fetchone()[0]),
    )


def public(hub, task):
    extra = (
        ' This is a REPAIRED NATIVE awaiting independent pair approval. Also return decision pass_minor|major_mismatch '
        'and six boolean checks identity,quantity,main_palette,orientation,key_structure,asset_type.'
        if task.get('is_repaired_native') else ''
    )
    return {
        **{k: task[k] for k in ('task_id', 'sample_id', 'stage', 'owner', 'claim_token')},
        'batch_id': hub.batch_id,
        'inputs': {k: {a: b for a, b in v.items() if a != 'path'} for k, v in task['visual_inputs'].items()},
        'is_repaired_native': task.get('is_repaired_native', False),
        'instructions': INSTRUCTIONS + extra,
    }


def bound_task(hub, db, owner, task_id, token):
    saved = db.execute('SELECT task FROM hub_tasks WHERE task_id=? AND claim_token=?', (task_id, token)).fetchone()
    if not saved:
        raise ValueError('Undelivered remediation task')
    task = json.loads(saved[0])
    row = db.execute('SELECT * FROM remediation_reviews WHERE external_key=?', (task['sample_id'],)).fetchone()
    if not row or row['owner'] != hub._owner(owner) or row['token'] != token or task['owner'] != hub._owner(owner):
        raise PermissionError('Remediation claim owner/token mismatch')
    if row['status'] not in ('claimed', 'done'):
        raise ValueError('Inactive remediation claim')
    record = json.loads(row['record'])
    if record['visual_inputs'] != task['visual_inputs']:
        raise ValueError('Remediation binding changed')
    for meta in task['visual_inputs'].values():
        if _sha(meta['path']) != meta['sha256']:
            raise ValueError('Immutable remediation source changed')
    return task


def claim(hub, owner, limit):
    owner = hub._owner(owner)
    with hub.q._db() as db:
        db.execute('BEGIN IMMEDIATE')
        paused = json.loads(db.execute("SELECT value FROM hub_settings WHERE key='remediation_paused'").fetchone()[0])
        tasks = []
        owned = db.execute("SELECT * FROM remediation_reviews WHERE status='claimed' AND owner=? ORDER BY rowid", (owner,)).fetchall()
        for r in owned:
            tid = 'remediate:' + r['external_key']
            if not db.execute('SELECT 1 FROM hub_submissions WHERE task_id=? AND claim_token=?', (tid, r['token'])).fetchone():
                tasks.append(bound_task(hub, db, owner, tid, r['token']))
        if not tasks and not paused:
            rows = db.execute(
                "SELECT * FROM remediation_reviews WHERE status='pending' "
                "ORDER BY coalesce(json_extract(record,'$.is_repaired_native'),0) DESC,"
                "coalesce(json_extract(record,'$.priority'),0) DESC,rowid LIMIT ?",
                (limit,),
            ).fetchall()
            for r in rows:
                rec = json.loads(r['record'])
                token = uuid.uuid4().hex
                tid = 'remediate:' + r['external_key']
                for meta in rec['visual_inputs'].values():
                    if _sha(meta['path']) != meta['sha256']:
                        raise ValueError('Changed remediation source')
                task = dict(
                    batch_id=hub.batch_id,
                    task_id=tid,
                    sample_id=r['external_key'],
                    stage='remediation_review',
                    owner=owner,
                    claim_token=token,
                    inputs=rec['visual_inputs'],
                    visual_inputs=rec['visual_inputs'],
                    is_repaired_native=bool(rec.get('is_repaired_native')),
                )
                db.execute("UPDATE remediation_reviews SET status='claimed',owner=?,token=? WHERE external_key=?", (owner, token, r['external_key']))
                db.execute('INSERT INTO hub_tasks VALUES(?,?,?,?)', (tid, token, owner, _json(task)))
                tasks.append(task)
        pending = db.execute("SELECT count(*) FROM hub_submissions WHERE owner=? AND status='pending_acceptance'", (owner,)).fetchone()[0]
    return dict(batch_id=hub.batch_id, tasks=[public(hub, t) for t in tasks], count=len(tasks), paused=paused, pending_acceptance=pending)


def validate(hub, db, task, o):
    if o.get('batch_id') != hub.batch_id or o.get('sample_id') != task['sample_id'] or o.get('observed_visual_id') != task['sample_id']:
        raise ValueError('Explicit remediation batch/sample/printed ID mismatch')
    if not task.get('require_visual_id'):
        raise ValueError('Actually open this task image first')
    for role in ('hd', 'mc'):
        if o.get(role + '_sha256') != task['visual_inputs'][role]['sha256']:
            raise ValueError('Remediation image SHA binding mismatch')
    if o.get('style_decision') not in ('continuous_hd', 'blocky_hd', 'unclear'):
        raise ValueError('Explicit style_decision required')
    for key in TEXTS:
        if not isinstance(o.get(key), str) or not o[key].strip():
            raise ValueError('Missing caption ' + key)
    validate_bilingual_pair(o['annotation_en'], o['annotation_zh'], role='hd')
    validate_bilingual_pair(o['mc_annotation_en'], o['mc_annotation_zh'], role='mc')
    validate_hd_mc_independence(o['annotation_en'], o['mc_annotation_en'])
    mc_path = task['visual_inputs']['mc']['path']
    if Path(mc_path).is_file():
        validate_mc_against_alpha(o['mc_annotation_en'], o['mc_annotation_zh'], alpha_audit(mc_path))
    if o['style_decision'] == 'blocky_hd':
        validate_hd_description(o, o['mc_annotation_en'])
    if not isinstance(o.get('notes'), str) or not o['notes'].strip():
        raise ValueError('Specific visual notes required')
    if task.get('is_repaired_native'):
        hub._validate_observation(task, o)
        validate_hd_style_review(o)


def accept(hub, db, task, payload, submission_id):
    validate(hub, db, task, payload)
    row = db.execute('SELECT status,result FROM remediation_reviews WHERE external_key=?', (task['sample_id'],)).fetchone()
    if row['status'] == 'done' and row['result'] != _json(payload):
        raise ValueError('Conflicting accepted overlay')
    db.execute(
        "UPDATE remediation_reviews SET status='done',result=?,accepted_submission=? WHERE external_key=?",
        (_json(payload), submission_id, task['sample_id']),
    )
    hub.q._event(
        db, 'remediation_visual_accepted', task['task_id'],
        external_key=task['sample_id'], owner=task['owner'],
        hd_sha256=payload['hd_sha256'], mc_sha256=payload['mc_sha256'],
        style_decision=payload['style_decision'], submission_id=submission_id,
    )
    return {'remediation_external_key': task['sample_id'], 'production_pairs_added': 0}
