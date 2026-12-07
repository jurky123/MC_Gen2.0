"""Durable offline production queue (v2). Construction creates only the SQLite database."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import sqlite3
import time
import uuid
from pathlib import Path

from .prompt_policy import (
    CONTINUOUS_POLICY_VERSIONS,
    validate_bilingual_pair,
    validate_caption,
    validate_hd_style_review,
    validate_mc_against_alpha,
)
from .quality_gate import alpha_audit, mc_sprite_audit


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


class Queue:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS samples(id TEXT PRIMARY KEY, spec TEXT NOT NULL, spec_hash TEXT NOT NULL, inputs TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS tasks(task_id TEXT PRIMARY KEY, sample_id TEXT NOT NULL, stage TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', attempt INTEGER NOT NULL DEFAULT 0, claim_token TEXT, owner TEXT, lease_until REAL, claimed_inputs TEXT, result TEXT, retries INTEGER NOT NULL DEFAULT 0, UNIQUE(sample_id,stage));
                CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, kind TEXT NOT NULL, task_id TEXT, data TEXT NOT NULL);
            ''')
            if 'prompt_sha256' not in {r['name'] for r in db.execute('PRAGMA table_info(tasks)')}:
                db.execute('ALTER TABLE tasks ADD COLUMN prompt_sha256 TEXT')
            for column in ('retired_reason', 'retired_replaced_by'):
                if column not in {r['name'] for r in db.execute('PRAGMA table_info(samples)')}:
                    db.execute('ALTER TABLE samples ADD COLUMN ' + column + ' TEXT')
            if 'generation_prompt' not in {r['name'] for r in db.execute('PRAGMA table_info(tasks)')}:
                db.execute('ALTER TABLE tasks ADD COLUMN generation_prompt TEXT')

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.db_path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def _event(self, db, kind, task_id=None, **data):
        db.execute('INSERT INTO events(at,kind,task_id,data) VALUES(?,?,?,?)', (time.time(), kind, task_id, _json(data)))

    def add_samples(self, samples, *, enforce_sprite_gate: bool = False):
        added = duplicates = 0
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            for source in samples:
                spec = json.loads(_json(source))
                for key in ('id', 'mode', 'asset_type', 'name_en', 'name_zh', 'generation_prompt'):
                    if not isinstance(spec.get(key), str) or not spec[key].strip():
                        raise ValueError('Sample requires nonempty ' + key)
                if spec['mode'] not in ('mc_to_hd', 'hd_to_mc') or spec['asset_type'] not in ('item_icon', 'texture'):
                    raise ValueError('Unsupported mode or asset_type')
                if not isinstance(spec.get('provenance', {}), dict):
                    raise ValueError('provenance must be an object')
                spec.setdefault('provenance', {})
                inputs = {}
                for key in ('source_mc', 'source_hd'):
                    if spec.get(key):
                        p = Path(spec[key]).resolve(strict=True)
                        if not p.is_file():
                            raise ValueError('Input is not a file')
                        spec[key] = str(p)
                        inputs[key] = {'path': str(p), 'sha256': _sha(p)}
                for key, meta in inputs.items():
                    self._image(meta, 16 if key == 'source_mc' else 1024, stage='mc' if key == 'source_mc' else 'hd', asset_type=spec['asset_type'])
                    if key == 'source_mc' and enforce_sprite_gate:
                        audit = mc_sprite_audit(meta['path'], asset_type=spec['asset_type'])
                        if not audit['passed']:
                            raise ValueError(f"{spec['id']}: source_mc failed sprite quality gate: {audit['hard_flags']}")
                if spec['mode'] == 'mc_to_hd' and 'source_mc' not in inputs:
                    raise ValueError('mc_to_hd requires source_mc')
                digest = hashlib.sha256(_json({'spec': spec, 'inputs': inputs}).encode('utf-8')).hexdigest()
                old = db.execute('SELECT spec_hash FROM samples WHERE id=?', (spec['id'],)).fetchone()
                if old:
                    if old['spec_hash'] != digest:
                        raise ValueError('Changed immutable sample: ' + spec['id'])
                    duplicates += 1
                    continue
                db.execute('INSERT INTO samples(id,spec,spec_hash,inputs) VALUES(?,?,?,?)', (spec['id'], _json(spec), digest, _json(inputs)))
                stages = ['hd', 'caption', 'review'] + (['mc'] if spec['mode'] == 'hd_to_mc' else [])
                for stage in stages:
                    db.execute('INSERT INTO tasks(task_id,sample_id,stage) VALUES(?,?,?)', (uuid.uuid4().hex, spec['id'], stage))
                if 'source_hd' in inputs:
                    hd_task = db.execute("SELECT task_id FROM tasks WHERE sample_id=? AND stage='hd'", (spec['id'],)).fetchone()['task_id']
                    reused = {'task_id': hd_task, 'sample_id': spec['id'], 'stage': 'hd', 'status': 'done', 'reused_source_hd': True, 'output': inputs['source_hd']}
                    db.execute("UPDATE tasks SET status='done',result=? WHERE task_id=?", (_json(reused), hd_task))
                    self._event(db, 'source_hd_reused', hd_task, output=inputs['source_hd'])
                self._event(db, 'sample_added', sample_id=spec['id'], spec_hash=digest)
                added += 1
        return {'added': added, 'duplicates': duplicates}

    def _inputs(self, db, task):
        row = db.execute('SELECT * FROM samples WHERE id=?', (task['sample_id'],)).fetchone()
        spec, source = json.loads(row['spec']), json.loads(row['inputs'])
        stages = {r['stage']: r for r in db.execute('SELECT * FROM tasks WHERE sample_id=?', (task['sample_id'],))}

        def output(stage):
            t = stages.get(stage)
            if not t or t['status'] != 'done':
                return None
            return json.loads(t['result'])['output']

        if task['stage'] == 'hd':
            return source
        hd = output('hd')
        if hd is None:
            return None
        result = {'hd': {k: hd[k] for k in ('path', 'sha256', 'rgba_sha256') if k in hd}}
        if task['stage'] == 'review':
            if output('caption') is None:
                return None
            mc = source.get('source_mc') if spec['mode'] == 'mc_to_hd' else output('mc')
            if mc is None:
                return None
            result['mc'] = {k: mc[k] for k in ('path', 'sha256', 'rgba_sha256') if k in mc}
        return result

    def claim(self, stage, owner, limit, lease_seconds=86400, sample_ids=None):
        if stage not in ('hd', 'caption', 'mc', 'review') or not owner or limit < 1 or lease_seconds <= 0:
            raise ValueError('Invalid claim parameters')
        claimed = []
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            for row in db.execute(
                "SELECT * FROM tasks WHERE stage=? AND status='pending' "
                "AND sample_id IN (SELECT id FROM samples WHERE retired_reason IS NULL) ORDER BY rowid",
                (stage,),
            ).fetchall():
                if sample_ids is not None and row['sample_id'] not in sample_ids:
                    continue
                inputs = self._inputs(db, row)
                if inputs is None:
                    continue
                for inp in inputs.values():
                    if _sha(inp['path']) != inp['sha256']:
                        raise ValueError('Input bytes changed: ' + inp['path'])
                token, attempt = uuid.uuid4().hex, row['attempt'] + 1
                db.execute(
                    "UPDATE tasks SET status='claimed',attempt=?,claim_token=?,owner=?,lease_until=?,claimed_inputs=? WHERE task_id=?",
                    (attempt, token, owner, time.time() + lease_seconds, _json(inputs), row['task_id']),
                )
                sample = json.loads(db.execute('SELECT spec FROM samples WHERE id=?', (row['sample_id'],)).fetchone()['spec'])
                from .prompts import build_stage_prompt
                prompt = build_stage_prompt(sample, stage)
                prompt_hash = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
                db.execute('UPDATE tasks SET prompt_sha256=?,generation_prompt=? WHERE task_id=?', (prompt_hash, prompt, row['task_id']))
                task = dict(row)
                task.update(
                    status='claimed',
                    attempt=attempt,
                    claim_token=token,
                    owner=owner,
                    sample=sample,
                    inputs=inputs,
                    generation_prompt=prompt,
                    prompt_sha256=prompt_hash,
                )
                for key in ('claimed_inputs', 'result', 'lease_until', 'retries'):
                    task.pop(key, None)
                claimed.append(task)
                self._event(db, 'claimed', row['task_id'], attempt=attempt, owner=owner, claim_token=token)
                if len(claimed) == limit:
                    break
        return claimed

    def complete(self, result, *, enforce_caption_policy: bool = True, enforce_sprite_gate: bool = False):
        record = json.loads(_json(result))
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            task = db.execute('SELECT * FROM tasks WHERE task_id=?', (record.get('task_id'),)).fetchone()
            if task is None:
                raise ValueError('Unknown task')
            for key in ('attempt', 'claim_token', 'owner'):
                if record.get(key) != task[key]:
                    raise ValueError('Stale or mismatched ' + key)
            if record.get('sample_id', task['sample_id']) != task['sample_id'] or record.get('stage', task['stage']) != task['stage']:
                raise ValueError('Mismatched sample or stage')
            if record.get('prompt_sha256') != task['prompt_sha256']:
                raise ValueError('Exact claimed prompt_sha256 required')
            if task['status'] in ('done', 'refused'):
                if task['result'] == _json(record):
                    return {'task_id': task['task_id'], 'status': task['status'], 'idempotent': True}
                raise ValueError('Conflicting terminal result')
            if task['status'] not in ('claimed', 'needs_reconcile'):
                raise ValueError('Task is not claimed')
            status = record.get('status', 'done')
            if status not in ('done', 'refused'):
                raise ValueError('Result status must be done or refused')
            if status == 'done':
                out = record.get('output')
                if not isinstance(out, dict):
                    raise ValueError('Missing output')
                sample = json.loads(db.execute('SELECT spec FROM samples WHERE id=?', (task['sample_id'],)).fetchone()['spec'])
                inputs = json.loads(task['claimed_inputs'])
                for inp in inputs.values():
                    if _sha(inp['path']) != inp['sha256']:
                        raise ValueError('Claimed input bytes changed: ' + inp['path'])
                binding = out.get('input_sha256', {})
                if not isinstance(binding, dict) or any(binding.get(k) != v['sha256'] for k, v in inputs.items()):
                    raise ValueError('Exact input_sha256 binding required')
                if set(binding) - set(inputs) - ({'reference'} if task['stage'] == 'hd' else set()):
                    raise ValueError('Unexpected input binding')
                if task['stage'] == 'hd' and sample['mode'] == 'mc_to_hd' and 'reference' not in binding:
                    raise ValueError('mc_to_hd HD requires actual versioned deterministic reference binding')
                if 'reference' in binding and 'reference' not in inputs:
                    ref = out.get('reference') or record.get('reference')
                    if not isinstance(ref, dict) or ref.get('sha256') != binding['reference'] or not ref.get('rgba_sha256'):
                        raise ValueError('Additional reference requires verified path, sha256 and rgba_sha256')
                    self._image(ref, minimum=1)
                if task['stage'] == 'hd' and sample['mode'] == 'mc_to_hd':
                    from .transport import _png, _reference, _reference_radius
                    ref = out.get('reference') or record.get('reference') or inputs.get('reference')
                    if not isinstance(ref, dict):
                        raise ValueError('Actual versioned reference metadata required')
                    actual = _png(Path(ref['path']).read_bytes(), (1024, 1024))
                    expected = _png(_reference(Path(inputs['source_mc']['path']).read_bytes(), _reference_radius(ref)))
                    if actual['rgba_sha256'] != expected['rgba_sha256'] or ref.get('rgba_sha256') != expected['rgba_sha256']:
                        raise ValueError('Reference differs from deterministic recipe pixels')
                if task['stage'] in ('hd', 'mc'):
                    self._image(out, 1024 if task['stage'] == 'hd' else 16, task['stage'], sample['asset_type'])
                    if task['stage'] == 'mc' and enforce_sprite_gate:
                        audit = mc_sprite_audit(out['path'], asset_type=sample['asset_type'])
                        if not audit['passed']:
                            raise ValueError(f"Generated MC failed sprite quality gate: {audit['hard_flags']}")
                legacy_compat = bool(sample.get('provenance', {}).get('legacy_caption_compat'))
                if task['stage'] == 'caption':
                    for key in ('annotation_en', 'annotation_zh'):
                        if not isinstance(out.get(key), str) or not out[key].strip():
                            raise ValueError('Caption requires ' + key)
                    if enforce_caption_policy and not legacy_compat:
                        validate_caption(out['annotation_en'], 'annotation_en')
                        validate_caption(out['annotation_zh'], 'annotation_zh')
                if task['stage'] == 'review':
                    for key in ('mc_annotation_en', 'mc_annotation_zh'):
                        if not isinstance(out.get(key), str) or not out[key].strip():
                            raise ValueError('Review requires actual MC caption ' + key)
                    if out.get('decision') not in ('pass_minor', 'major_mismatch') or not isinstance(out.get('checks'), dict) or not out['checks']:
                        raise ValueError('Review requires decision and nonempty checks object')
                    if enforce_caption_policy and not legacy_compat:
                        validate_caption(out['mc_annotation_en'], 'mc_annotation_en')
                        validate_caption(out['mc_annotation_zh'], 'mc_annotation_zh')
                        if inputs.get('mc', {}).get('path'):
                            validate_mc_against_alpha(
                                out['mc_annotation_en'],
                                out['mc_annotation_zh'],
                                alpha_audit(inputs['mc']['path']),
                            )
                    if sample.get('provenance', {}).get('prompt_policy_version') in CONTINUOUS_POLICY_VERSIONS:
                        validate_hd_style_review(
                            dict(
                                decision=out['decision'],
                                style_decision=out.get('hd_style_decision'),
                                hd_style_notes=out.get('hd_style_notes'),
                            ),
                            require_notes=True,
                        )
            db.execute('UPDATE tasks SET status=?,result=?,lease_until=NULL WHERE task_id=?', (status, _json(record), task['task_id']))
            self._event(db, 'completed', task['task_id'], status=status, result=record)
        return {'task_id': task['task_id'], 'status': status, 'idempotent': False}

    @staticmethod
    def _image(out, minimum, stage=None, asset_type=None):
        from PIL import Image
        path = Path(out.get('path', '')).resolve(strict=True)
        if _sha(path) != out.get('sha256'):
            raise ValueError('Output file SHA256 mismatch')
        with Image.open(path) as im:
            im.load()
            if im.format != 'PNG' or min(im.size) < minimum:
                raise ValueError('Output must be native PNG with dimensions >= ' + str(minimum))
            if stage == 'mc' and im.size != (16, 16):
                raise ValueError('MC must be exactly 16x16')
            if stage == 'hd' and im.width != im.height:
                raise ValueError('HD must be square')
            if stage and (im.mode not in ('RGB', 'RGBA') or (asset_type == 'item_icon' and im.mode != 'RGBA')):
                raise ValueError('Item images require RGBA; textures require RGB or RGBA')
            for key, actual in (('width', im.width), ('height', im.height), ('mode', im.mode)):
                if key in out and out[key] != actual:
                    raise ValueError('Incorrect output ' + key)
            rgba = hashlib.sha256(im.convert('RGBA').tobytes()).hexdigest()
            if 'rgba_sha256' in out and out['rgba_sha256'] != rgba:
                raise ValueError('RGBA SHA256 mismatch')

    def expire(self):
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            rows = db.execute("SELECT task_id FROM tasks WHERE status='claimed' AND lease_until<?", (time.time(),)).fetchall()
            for row in rows:
                db.execute("UPDATE tasks SET status='needs_reconcile' WHERE task_id=?", (row['task_id'],))
                self._event(db, 'lease_expired', row['task_id'])
        return {'needs_reconcile': len(rows)}

    def retry(self, task_id, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('Explicit quality retry reason required')
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            task = db.execute('SELECT * FROM tasks WHERE task_id=?', (task_id,)).fetchone()
            if task is None or task['status'] != 'done' or task['retries'] >= 1:
                raise ValueError('Retry requires reconciled successful task with no prior quality retry')
            if db.execute('SELECT retired_reason FROM samples WHERE id=?', (task['sample_id'],)).fetchone()['retired_reason'] is not None:
                raise ValueError('Cannot retry a retired sample')
            if json.loads(task['result']).get('reused_source_hd'):
                raise ValueError('Reused source HD is immutable; create a new sample version')
            downstream = {'hd': ('caption', 'mc', 'review'), 'caption': ('review',), 'mc': ('review',), 'review': ()}[task['stage']]
            for row in db.execute('SELECT stage,status FROM tasks WHERE sample_id=?', (task['sample_id'],)):
                if row['stage'] in downstream and row['status'] != 'pending':
                    raise ValueError('Dependent work already started; cannot invalidate it')
            db.execute("UPDATE tasks SET status='pending',claim_token=NULL,owner=NULL,result=NULL,claimed_inputs=NULL,retries=retries+1 WHERE task_id=?", (task_id,))
            self._event(db, 'quality_retry', task_id, reason=reason, previous_result=json.loads(task['result']))
        return {'task_id': task_id, 'status': 'pending', 'retries': task['retries'] + 1}

    def reconcile(self, task_id, action, reason):
        """Explicit operator resolution after confirming the remote worker stopped."""
        if action not in ('release', 'refused') or not isinstance(reason, str) or not reason.strip():
            raise ValueError('Reconciliation requires release/refused and an explicit remote-stopped reason')
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            task = db.execute('SELECT * FROM tasks WHERE task_id=?', (task_id,)).fetchone()
            if task is None or task['status'] != 'needs_reconcile':
                raise ValueError('Only needs_reconcile tasks can be resolved')
            status = 'pending' if action == 'release' else 'refused'
            result = None if action == 'release' else _json({'task_id': task_id, 'status': 'refused', 'reason': reason, 'operator_reconciled': True})
            db.execute('UPDATE tasks SET status=?,claim_token=NULL,owner=NULL,lease_until=NULL,claimed_inputs=NULL,result=?,prompt_sha256=NULL WHERE task_id=?', (status, result, task_id))
            self._event(db, 'reconciled', task_id, action=action, reason=reason, invalidated_claim_token=task['claim_token'], attempt=task['attempt'])
        return {'task_id': task_id, 'status': status}

    def retire(self, sample_id, reason, replaced_by=None):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('Retirement requires an explicit reason')
        if replaced_by == sample_id:
            raise ValueError('A sample cannot replace itself')
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            sample = db.execute('SELECT * FROM samples WHERE id=?', (sample_id,)).fetchone()
            if sample is None:
                raise ValueError('Unknown sample')
            if replaced_by is not None and db.execute('SELECT id FROM samples WHERE id=?', (replaced_by,)).fetchone() is None:
                raise ValueError('Replacement sample must already exist')
            if sample['retired_reason'] is not None:
                if sample['retired_reason'] == reason and sample['retired_replaced_by'] == replaced_by:
                    return {'sample_id': sample_id, 'status': 'retired', 'idempotent': True}
                raise ValueError('Sample already retired with different details')
            if db.execute("SELECT 1 FROM tasks WHERE sample_id=? AND status IN ('claimed','needs_reconcile')", (sample_id,)).fetchone():
                raise ValueError('Stop and reconcile active claims before retirement')
            cancelled = db.execute("UPDATE tasks SET status='cancelled' WHERE sample_id=? AND status='pending'", (sample_id,)).rowcount
            db.execute('UPDATE samples SET retired_reason=?,retired_replaced_by=? WHERE id=?', (reason, replaced_by, sample_id))
            self._event(db, 'sample_retired', sample_id=sample_id, reason=reason, replaced_by=replaced_by, cancelled_tasks=cancelled)
        return {'sample_id': sample_id, 'status': 'retired', 'cancelled_tasks': cancelled, 'idempotent': False}

    def stats(self):
        with self._db() as db:
            counts = {r['status']: r['n'] for r in db.execute('SELECT status,COUNT(*) n FROM tasks GROUP BY status')}
            return {
                'samples': db.execute('SELECT COUNT(*) FROM samples').fetchone()[0],
                'tasks': sum(counts.values()),
                'by_status': counts,
                'active_samples': db.execute('SELECT COUNT(*) FROM samples WHERE retired_reason IS NULL').fetchone()[0],
                'retired_samples': db.execute('SELECT COUNT(*) FROM samples WHERE retired_reason IS NOT NULL').fetchone()[0],
            }

    def export_samples(self):
        with self._db() as db:
            result = []
            for row in db.execute('SELECT * FROM samples ORDER BY rowid'):
                sample = json.loads(row['spec'])
                sample['retired_reason'] = row['retired_reason']
                sample['replaced_by'] = row['retired_replaced_by']
                sample['spec_sha256'] = row['spec_hash']
                sample['inputs'] = json.loads(row['inputs'])
                sample['tasks'] = []
                for task in db.execute('SELECT * FROM tasks WHERE sample_id=? ORDER BY rowid', (row['id'],)):
                    item = dict(task)
                    for key in ('result', 'claimed_inputs'):
                        item[key] = json.loads(item[key]) if item[key] else None
                    sample['tasks'].append(item)
                result.append(sample)
            return result

    def events(self):
        with self._db() as db:
            return [{**dict(row), 'data': json.loads(row['data'])} for row in db.execute('SELECT * FROM events ORDER BY seq')]
