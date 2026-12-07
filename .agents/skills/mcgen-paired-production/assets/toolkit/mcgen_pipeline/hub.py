"""Shared, hash-bound worker inbox (v2). Only an operator calls accept_inbox.

Key v2 upgrades:
- Blind-MC caption lock for mc_to_hd: prevents HD-leak hallucinations during pair_review.
- Drops artificial 25-word MC padding floor; enforces truthful bilingual parity + alpha-hole contradiction checks.
- Generic started-marker check (no hardcoded batch05 paths).
- Optional canary calibration gate per worker owner.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import io
import json
from pathlib import Path
import time
import uuid

from PIL import Image

from .prompt_policy import (
    CAPTION_GUIDANCE,
    CONTINUOUS_POLICY_VERSIONS,
    HD_STYLE_GUIDANCE,
    POLICY_VERSION,
    build_hd_prompt,
    validate_bilingual_pair,
    validate_caption,
    validate_hd_description,
    validate_hd_mc_independence,
    validate_hd_style_review,
    validate_mc_against_alpha,
    validate_name_caption_consistency,
)
from .quality_gate import alpha_audit, mc_sprite_audit
from .queue import Queue, _json, _sha
from .remote_worker import seal_result
from .transport import _native_png, _png, make_packet, read_packet_tasks

CHECKS = ('identity', 'quantity', 'main_palette', 'orientation', 'key_structure', 'asset_type')
TEXTS = ('annotation_en', 'annotation_zh', 'mc_annotation_en', 'mc_annotation_zh')


def _pair_helpers():
    from work.paired_visual_tasks import claim_pairs, exact_review, pair_inputs
    return claim_pairs, pair_inputs, exact_review


class _TransactionQueue:
    """Run existing claim functions inside the pause gate's transaction."""

    def __init__(self, queue, db):
        self.queue, self.db = queue, db

    def __getattr__(self, key):
        return getattr(self.queue, key)

    @contextmanager
    def _db(self):
        yield self

    def execute(self, sql, *args):
        if sql.strip().upper() == 'BEGIN IMMEDIATE':
            return self.db.execute('SELECT 1')
        return self.db.execute(sql, *args)


class Hub:
    def __init__(self, batch_dir, runtime_dir):
        self.batch_dir = Path(batch_dir).resolve()
        self.runtime_dir = Path(runtime_dir).resolve()
        path = self.batch_dir / 'queue.sqlite3'
        if not path.is_file():
            raise ValueError('Existing production queue required')
        self.q = Queue(path)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        with self.q._db() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS hub_settings(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                INSERT OR IGNORE INTO hub_settings VALUES('paused','true');
                INSERT OR IGNORE INTO hub_settings VALUES('source_caption_refresh_enabled','false');
                INSERT OR IGNORE INTO hub_settings VALUES('require_canary_calibration','false');
                CREATE TABLE IF NOT EXISTS hub_tasks(task_id TEXT NOT NULL,claim_token TEXT NOT NULL,owner TEXT NOT NULL,task TEXT NOT NULL,PRIMARY KEY(task_id,claim_token));
                CREATE TABLE IF NOT EXISTS hub_submissions(id INTEGER PRIMARY KEY AUTOINCREMENT,task_id TEXT NOT NULL,claim_token TEXT NOT NULL,owner TEXT NOT NULL,result_hash TEXT NOT NULL,kind TEXT NOT NULL,payload TEXT NOT NULL,status TEXT NOT NULL DEFAULT 'pending_acceptance',created_at REAL NOT NULL,accepted_at REAL,UNIQUE(task_id,claim_token));
                CREATE TABLE IF NOT EXISTS hub_views(id INTEGER PRIMARY KEY AUTOINCREMENT,task_id TEXT NOT NULL,claim_token TEXT NOT NULL,owner TEXT NOT NULL,asset_key TEXT NOT NULL,sha256 TEXT NOT NULL,delivered_at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS source_reviews(candidate_id TEXT PRIMARY KEY,source TEXT NOT NULL,status TEXT NOT NULL DEFAULT 'pending',owner TEXT,token TEXT,result TEXT);
                CREATE TABLE IF NOT EXISTS worker_calibrations(owner TEXT PRIMARY KEY,passed INTEGER NOT NULL,report TEXT NOT NULL,updated_at REAL NOT NULL);
            ''')
            from .remediation import ensure_schema
            ensure_schema(db)

    @staticmethod
    def _owner(owner):
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError('Nonempty owner required')
        return owner if owner.startswith('hub:') else 'hub:' + owner

    @property
    def batch_id(self):
        return self.batch_dir.name

    def check_batch(self, batch_id=None, required=False):
        if (required or batch_id is not None) and batch_id != self.batch_id:
            raise ValueError('Batch binding mismatch; read status and explicitly use its batch_id')

    def set_setting(self, key: str, value):
        with self.q._db() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT OR REPLACE INTO hub_settings(key,value) VALUES(?,?)', (key, _json(value)))
        return self.status()

    def set_paused(self, paused: bool):
        if type(paused) is not bool:
            raise ValueError('paused must be boolean')
        return self.set_setting('paused', paused)

    def record_calibration(self, owner: str, report: dict):
        owner = self._owner(owner)
        passed = 1 if report.get('calibrated') is True else 0
        with self.q._db() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute(
                'INSERT OR REPLACE INTO worker_calibrations(owner,passed,report,updated_at) VALUES(?,?,?,?)',
                (owner, passed, _json(report), time.time()),
            )
            self.q._event(db, 'worker_calibration_recorded', owner=owner, calibrated=bool(passed))
        return {'owner': owner, 'calibrated': bool(passed)}

    def _require_calibrated(self, db, owner: str, stage: str):
        if stage not in ('source_review', 'pair_review', 'remediation_review'):
            return
        row = db.execute("SELECT value FROM hub_settings WHERE key='require_canary_calibration'").fetchone()
        if not row or json.loads(row[0]) is not True:
            return
        cal = db.execute('SELECT passed FROM worker_calibrations WHERE owner=?', (owner,)).fetchone()
        if not cal or not cal['passed']:
            raise PermissionError(
                f'Owner {owner} has not passed golden canary calibration; '
                'run canary calibration and record_calibration() before claiming visual tasks'
            )

    def status(self):
        with self.q._db() as db:
            settings = {r['key']: json.loads(r['value']) for r in db.execute('SELECT key,value FROM hub_settings')}
            paused = settings.get('paused', True)
            source_caption_refresh_enabled = settings.get('source_caption_refresh_enabled', False)
            require_canary = settings.get('require_canary_calibration', False)
            inbox = {r['status']: r['n'] for r in db.execute('SELECT status,count(*) n FROM hub_submissions GROUP BY status')}
            counts = [
                dict(r) for r in db.execute(
                    'SELECT t.stage,t.status,count(*) n FROM tasks t JOIN samples s ON s.id=t.sample_id '
                    'WHERE s.retired_reason IS NULL GROUP BY t.stage,t.status'
                )
            ]
            decisions = {'pass_minor': 0, 'major_mismatch': 0}
            for r in db.execute(
                "SELECT t.result FROM tasks t JOIN samples s ON s.id=t.sample_id "
                "WHERE s.retired_reason IS NULL AND t.stage='review' AND t.status='done'"
            ):
                decision = json.loads(r['result']).get('output', {}).get('decision')
                if decision in decisions:
                    decisions[decision] += 1
            active = db.execute('SELECT count(*) FROM samples WHERE retired_reason IS NULL').fetchone()[0]
            sources = {r['status']: r['n'] for r in db.execute('SELECT status,count(*) n FROM source_reviews GROUP BY status')}
            cal_ok = db.execute('SELECT count(*) FROM worker_calibrations WHERE passed=1').fetchone()[0]
            from .remediation import counts as remediation_counts
            remediation = remediation_counts(db)
        return {
            'batch_id': self.batch_id,
            'paused': paused,
            'source_caption_refresh_enabled': source_caption_refresh_enabled,
            'require_canary_calibration': require_canary,
            'calibrated_owners': cal_ok,
            'inbox': inbox,
            'source_review_counts': sources,
            'remediation_counts': remediation,
            'remediation_paused': remediation['paused'],
            'active_samples': active,
            'stage_counts': counts,
            'active_pairs_pass_minor': decisions['pass_minor'],
            'active_pairs_major_mismatch': decisions['major_mismatch'],
            'unfinished_hd': sum(r['n'] for r in counts if r['stage'] == 'hd' and r['status'] not in ('done', 'refused')),
            'unfinished_caption': sum(r['n'] for r in counts if r['stage'] == 'caption' and r['status'] not in ('done', 'refused')),
            'claim_zero_does_not_mean_batch_complete': True,
        }

    def _task(self, db, owner, task_id, claim_token):
        owner = self._owner(owner)
        saved = db.execute('SELECT task FROM hub_tasks WHERE task_id=? AND claim_token=?', (task_id, claim_token)).fetchone()
        if saved and json.loads(saved[0])['stage'] == 'remediation_review':
            from .remediation import bound_task
            return bound_task(self, db, owner, task_id, claim_token)
        if saved and json.loads(saved[0])['stage'] == 'source_review':
            task = json.loads(saved[0])
            row = db.execute('SELECT * FROM source_reviews WHERE candidate_id=?', (task['candidate_id'],)).fetchone()
            if not row or row['owner'] != owner or row['token'] != claim_token or task['owner'] != owner:
                raise PermissionError('Owner and claim token do not match source review')
            if row['status'] not in ('claimed', 'done'):
                raise ValueError('Source review no longer active or terminal')
            source = json.loads(row['source'])
            meta = self._source_asset(source)
            if meta != task['inputs']['source_mc']:
                raise ValueError('Bound source bytes or metadata changed')
            return task
        row = db.execute('SELECT * FROM tasks WHERE task_id=?', (task_id,)).fetchone()
        if not row or row['owner'] != owner or row['claim_token'] != claim_token:
            raise PermissionError('Owner and claim token do not match task')
        if row['status'] not in ('claimed', 'needs_reconcile', 'done', 'refused'):
            raise ValueError('Task no longer belongs to an active or terminal claim')
        if not saved:
            raise ValueError('Task was not delivered by this hub')
        task = json.loads(saved[0])
        if task['prompt_sha256'] != row['prompt_sha256'] or hashlib.sha256(task['generation_prompt'].encode('utf-8')).hexdigest() != row['prompt_sha256']:
            raise ValueError('Claimed prompt changed')
        claimed = json.loads(row['claimed_inputs'])
        for key, meta in claimed.items():
            if task['inputs'][key]['sha256'] != meta['sha256']:
                raise ValueError('Claimed input binding changed')
        for meta in self._assets(task).values():
            if _sha(meta['path']) != meta['sha256']:
                raise ValueError('Bound input bytes changed')
        if task['stage'] == 'caption':
            _, pair_inputs, _ = _pair_helpers()
            actual = pair_inputs(self.q, db, row)
            if actual is None or any(actual[2][k]['sha256'] != task['visual_inputs'][k]['sha256'] for k in ('hd', 'mc')):
                raise ValueError('Actual pair binding changed')
        return task

    @staticmethod
    def _assets(task):
        assets = copy.deepcopy(task.get('visual_inputs', task['inputs']))
        if task['stage'] == 'source_review':
            return assets
        if 'source_mc' in assets:
            assets.setdefault('mc', assets['source_mc'])
        if 'source_hd' in assets:
            assets.setdefault('hd', assets['source_hd'])
        return assets

    @staticmethod
    def _blind_mc_locked(task: dict) -> tuple[bool, str, str]:
        sample = task.get('sample') or {}
        if sample.get('mode') != 'mc_to_hd':
            return False, '', ''
        prov = sample.get('provenance') or {}
        sc_en = (sample.get('source_caption_en') or '').strip()
        sc_zh = (sample.get('source_caption_zh') or '').strip()
        if prov.get('blind_mc_verified') and sc_en and sc_zh:
            return True, sc_en, sc_zh
        return False, sc_en, sc_zh

    def _public(self, task):
        if task['stage'] == 'remediation_review':
            from .remediation import public
            return public(self, task)
        out = self._public_record(task)
        if task['stage'] in ('source_review', 'caption'):
            out['instructions'] += ' ' + CAPTION_GUIDANCE
        if task['stage'] == 'source_review':
            out['instructions'] += (
                ' Approved candidates additionally require hd_object_description_en and hd_object_description_zh: '
                'an independently written physical-object description for continuous HD reconstruction (English >=20 words). '
                'Do not copy actual_caption verbatim or invent fine texture.'
            )
        return out

    def _public_record(self, task):
        if task['stage'] == 'source_review':
            audit = mc_sprite_audit(task['inputs']['source_mc']['path'])
            return {
                'batch_id': self.batch_id,
                'task_id': task['task_id'],
                'candidate_id': task['candidate_id'],
                'stage': 'source_review',
                'role': 'source_review',
                'owner': task['owner'],
                'claim_token': task['claim_token'],
                'source_sha256': task['source_sha256'],
                'inputs': {k: {a: b for a, b in v.items() if a != 'path'} for k, v in task['inputs'].items()},
                'mc_sprite_audit': audit,
                'review_flags': task.get('review_flags', []),
                'instructions': (
                    'BLIND MC16 SOURCE REVIEW ONLY (NO HD SHOWN). Get one task image (checker + white + black + alpha), '
                    'read printed VISUAL ID, and submit before viewing another. Return batch_id, candidate_id, source_sha256, '
                    'observed_visual_id, decision approve|reject, actual_name_en/zh, actual_caption_en/zh (truthful 12-40 English words, '
                    'NO padding!), actual_category, and notes. Use honest everyday object names (e.g. Iron Sword, Orange Book, Blue Potion Bottle). '
                    'Verify pale/cyan outlines on Black BG, dark outlines on White BG, and openings strictly on Alpha/alpha_audit. '
                    'Reject monochrome stencils, blurry non-pixel sprites, flat tiles, UI symbols, and unrecognizable blobs.'
                ),
            }
        out = {k: task[k] for k in ('task_id', 'sample_id', 'stage', 'attempt', 'claim_token', 'owner', 'generation_prompt', 'prompt_sha256')}
        out['batch_id'] = self.batch_id
        out['role'] = 'pair_review' if task['stage'] == 'caption' else task['stage']
        out['sample'] = {k: task['sample'].get(k) for k in ('id', 'mode', 'asset_type', 'name_en', 'name_zh')}
        if task['stage'] in ('hd', 'mc'):
            out['sample']['provenance'] = {
                k: task['sample'].get('provenance', {}).get(k)
                for k in ('prompt_policy_version', 'reference_blur_radius', 'quality_revision', 'style_revision')
            }
        out['inputs'] = {k: {a: b for a, b in v.items() if a != 'path'} for k, v in Hub._assets(task).items()}
        if task['stage'] == 'caption':
            out.pop('generation_prompt')
            out['sample'] = {k: task['sample'].get(k) for k in ('id', 'mode', 'asset_type')}
            locked, locked_en, locked_zh = self._blind_mc_locked(task)
            mc_path = task.get('visual_inputs', {}).get('mc', {}).get('path')
            if mc_path and Path(mc_path).is_file():
                out['mc_sprite_audit'] = mc_sprite_audit(mc_path, asset_type=task['sample'].get('asset_type', 'item_icon'))
            if locked:
                out['locked_blind_mc_caption'] = {'en': locked_en, 'zh': locked_zh}
                mc_rule = (
                    'BLIND-MC CAPTION LOCK ACTIVE: mc_annotation_en/zh is locked from blind MC16 review to prevent HD-leak hallucinations. '
                    'You may omit mc_annotation_en/zh (auto-inherited). If you spot a genuine factual error in the locked MC caption, '
                    'set mc_caption_flag=true and explain in mc_flag_reason so it routes to MC-only blind re-review; NEVER rewrite MC from HD details.'
                )
            else:
                mc_rule = (
                    'Return independent mc_annotation_en/zh (12-40 English words, matching Chinese) strictly from visible MC16 pixels '
                    'and alpha_audit, NEVER copying HD micro-details or padding words.'
                )
            out['instructions'] = (
                'Observe HD and native MC16 separately across checker, white, black, and alpha views. '
                'Return sample_id, observed_visual_id, hd_sha256, mc_sha256, annotation_en/zh (factual HD caption, 25-65 English words), '
                'decision (pass_minor|major_mismatch), style_decision (continuous_hd|blocky_hd|unclear), hd_style_notes, '
                'six boolean checks (' + ', '.join(CHECKS) + '), and notes. '
                + mc_rule + ' ' + HD_STYLE_GUIDANCE
            )
        return out

    def claim(self, owner, stage='pair_review', limit=3, capabilities=None, mode=None, sample_ids=None, batch_id=None):
        self.check_batch(batch_id)
        owner = self._owner(owner)
        if stage not in ('remediation_review', 'source_review', 'pair_review', 'hd', 'mc') or not 1 <= limit <= 48:
            raise ValueError('Stage remediation_review/source_review/pair_review/hd/mc and limit 1..48 required')
        needed = {
            'remediation_review': {'image_view'},
            'source_review': {'image_view'},
            'pair_review': {'image_view'},
            'hd': {'image_gen', 'image_view', 'native_upload'},
            'mc': {'image_view', 'pixel_draw', 'native_upload'},
        }[stage]
        if not needed.issubset(set(capabilities or [])):
            raise ValueError('Missing declared capabilities: ' + ','.join(sorted(needed)))
        with self.q._db() as db:
            self._require_calibrated(db, owner, stage)
        if stage == 'remediation_review':
            if mode is not None or sample_ids is not None:
                raise ValueError('Remediation review does not use production sample filters')
            from .remediation import claim as rem_claim
            return rem_claim(self, owner, limit)
        if stage == 'source_review':
            if mode is not None or sample_ids is not None:
                raise ValueError('Source review does not use production sample filters')
            return self._claim_sources(owner, limit)
        actual_stage = 'caption' if stage == 'pair_review' else stage
        claim_pairs, _, _ = _pair_helpers()
        with self.q._db() as db:
            db.execute('BEGIN IMMEDIATE')
            paused = json.loads(db.execute("SELECT value FROM hub_settings WHERE key='paused'").fetchone()[0])
            owned = db.execute(
                "SELECT t.* FROM tasks t JOIN samples s ON s.id=t.sample_id "
                "WHERE t.owner=? AND t.stage=? AND t.status IN ('claimed','needs_reconcile') "
                "AND s.retired_reason IS NULL ORDER BY t.rowid",
                (owner, actual_stage),
            ).fetchall()
            if sample_ids is not None:
                owned = [row for row in owned if row['sample_id'] in sample_ids]
            tasks = []
            for row in owned:
                if db.execute('SELECT 1 FROM hub_submissions WHERE task_id=? AND claim_token=?', (row['task_id'], row['claim_token'])).fetchone():
                    continue
                tasks.append(self._task(db, owner, row['task_id'], row['claim_token']))
            if not owned and not paused:
                proxy = _TransactionQueue(self.q, db)
                if stage == 'pair_review':
                    tasks = claim_pairs(proxy, owner, limit, mode, sample_ids)
                else:
                    if mode is not None:
                        raise ValueError('Mode filtering is supported for pair_review only')
                    tasks = Queue.claim(proxy, actual_stage, owner, limit, sample_ids=sample_ids)
                for i, task in enumerate(tasks):
                    if stage == 'pair_review':
                        task['require_hd_style_decision'] = True
                    if stage in ('hd', 'mc'):
                        folder = self.runtime_dir / 'packets' / task['task_id'] / task['claim_token']
                        folder.mkdir(parents=True, exist_ok=True)
                        packet = folder / 'task.zip'
                        if not packet.exists():
                            make_packet([task], packet, reference_mode='pixels')
                        task = read_packet_tasks(packet, folder / 'input')[0]
                        tasks[i] = task
                    db.execute('INSERT INTO hub_tasks VALUES(?,?,?,?)', (task['task_id'], task['claim_token'], owner, _json(task)))
            pending = db.execute("SELECT count(*) FROM hub_submissions WHERE owner=? AND status='pending_acceptance'", (owner,)).fetchone()[0]
        return {'batch_id': self.batch_id, 'tasks': [self._public(t) for t in tasks], 'count': len(tasks), 'paused': paused, 'pending_acceptance': pending}

    @staticmethod
    def _source_asset(source):
        path = Path(source['source_file']).resolve()
        data = path.read_bytes()
        info = _png(data)
        expected = source.get('source_png_sha256', source.get('source_sha256'))
        if info['sha256'] != expected:
            raise ValueError('Source file SHA256 changed')
        if (info['width'], info['height'], info['mode']) != (16, 16, 'RGBA'):
            raise ValueError('Source review requires native MC16 RGBA')
        return {'path': str(path), **info}

    def _claim_sources(self, owner, limit):
        with self.q._db() as db:
            db.execute('BEGIN IMMEDIATE')
            paused = json.loads(db.execute("SELECT value FROM hub_settings WHERE key='paused'").fetchone()[0])
            refresh_enabled = json.loads(db.execute("SELECT value FROM hub_settings WHERE key='source_caption_refresh_enabled'").fetchone()[0])
            refresh_only = paused and refresh_enabled
            rows = db.execute("SELECT * FROM source_reviews WHERE owner=? AND status='claimed' ORDER BY rowid", (owner,)).fetchall()
            tasks = []
            if rows:
                for row in rows:
                    tid = 'source:' + row['candidate_id']
                    if not db.execute('SELECT 1 FROM hub_submissions WHERE task_id=? AND claim_token=?', (tid, row['token'])).fetchone():
                        tasks.append(self._task(db, owner, tid, row['token']))
            if not tasks and (not paused or refresh_only):
                restriction = " AND json_extract(source,'$.caption_refresh_priority')=1" if refresh_only else ''
                for row in db.execute(
                    "SELECT * FROM source_reviews WHERE status='pending'" + restriction +
                    " ORDER BY CASE WHEN json_extract(source,'$.caption_refresh_priority')=1 THEN 0 ELSE 1 END,rowid LIMIT ?",
                    (limit,),
                ).fetchall():
                    source = json.loads(row['source'])
                    meta = self._source_asset(source)
                    token = uuid.uuid4().hex
                    cid = row['candidate_id']
                    task = {
                        'batch_id': self.batch_id,
                        'task_id': 'source:' + cid,
                        'candidate_id': cid,
                        'stage': 'source_review',
                        'owner': owner,
                        'claim_token': token,
                        'source_sha256': meta['sha256'],
                        'inputs': {'source_mc': meta},
                        'review_flags': [{k: v for k, v in f.items() if k in ('type', 'total_matches')} for f in source.get('review_flags', [])],
                    }
                    db.execute("UPDATE source_reviews SET status='claimed',owner=?,token=? WHERE candidate_id=?", (owner, token, cid))
                    db.execute('INSERT INTO hub_tasks VALUES(?,?,?,?)', (task['task_id'], token, owner, _json(task)))
                    tasks.append(task)
            pending = db.execute("SELECT count(*) FROM hub_submissions WHERE owner=? AND status='pending_acceptance'", (owner,)).fetchone()[0]
        return {
            'batch_id': self.batch_id,
            'tasks': [self._public(t) for t in tasks],
            'count': len(tasks),
            'paused': False if refresh_only else paused,
            'source_caption_refresh_only': refresh_only,
            'pending_acceptance': pending,
        }

    def get_task(self, owner, task_id, claim_token):
        with self.q._db() as db:
            task = self._task(db, owner, task_id, claim_token)
        return self._public(task)

    def get_task_images(self, owner, task_id, claim_token):
        with self.q._db() as db:
            task = self._task(db, owner, task_id, claim_token)
        assets = []
        for key, meta in self._assets(task).items():
            info = _png(Path(meta['path']).read_bytes())
            assets.append({'asset_key': key, **info, 'native_sha256': info['sha256']})
            if key in ('mc', 'source_mc'):
                assets.append({'asset_key': key + '_preview', 'width': 256, 'height': 256, 'mode': 'RGBA', 'native_sha256': info['sha256'], 'display': 'nearest_neighbor_256'})
        return {'batch_id': self.batch_id, 'task_id': task_id, 'assets': assets, 'delivery_is_not_visual_attestation': True}

    def require_printed_visual_id(self, owner, task_id, claim_token):
        with self.q._db() as db:
            db.execute('BEGIN IMMEDIATE')
            task = self._task(db, owner, task_id, claim_token)
            task['require_visual_id'] = True
            db.execute('UPDATE hub_tasks SET task=? WHERE task_id=? AND claim_token=?', (_json(task), task_id, claim_token))

    def read_file(self, owner, task_id, claim_token, asset_key):
        preview = asset_key.endswith('_preview')
        key = asset_key[:-8] if preview else asset_key
        with self.q._db() as db:
            task = self._task(db, owner, task_id, claim_token)
            assets = self._assets(task)
            if key not in assets or (preview and key not in ('mc', 'source_mc')):
                raise ValueError('Unknown bound image asset')
            meta = assets[key]
            data = Path(meta['path']).read_bytes()
            native_sha = hashlib.sha256(data).hexdigest()
            if preview:
                with Image.open(io.BytesIO(data)) as im:
                    if im.size != (16, 16) or im.mode != 'RGBA':
                        raise ValueError('MC must be native16 RGBA')
                    out = io.BytesIO()
                    im.resize((256, 256), Image.Resampling.NEAREST).save(out, format='PNG')
                    data = out.getvalue()
            info = _png(data)
            db.execute(
                'INSERT INTO hub_views(task_id,claim_token,owner,asset_key,sha256,delivered_at) VALUES(?,?,?,?,?,?)',
                (task_id, claim_token, self._owner(owner), asset_key, info['sha256'], time.time()),
            )
        return {'batch_id': self.batch_id, 'data': data, 'mime_type': 'image/png', **info, 'native_sha256': native_sha, 'asset_key': asset_key}

    def _validate_source_observation(self, task, observation):
        if observation.get('batch_id') != self.batch_id:
            raise ValueError('Explicit source observation batch_id required')
        if observation.get('candidate_id') != task['candidate_id']:
            raise ValueError('Explicit candidate_id mismatch')
        if observation.get('source_sha256') != task['source_sha256']:
            raise ValueError('Explicit source SHA256 mismatch')
        if observation.get('observed_visual_id') != task['candidate_id']:
            raise ValueError('Read the printed candidate VISUAL ID from this task image')
        if not task.get('require_visual_id'):
            raise ValueError('Open this source with get_task_images before submitting')
        if observation.get('decision') not in ('approve', 'reject'):
            raise ValueError('Source decision approve or reject required')
        for key in ('actual_name_en', 'actual_name_zh', 'actual_caption_en', 'actual_caption_zh', 'actual_category', 'notes'):
            if not isinstance(observation.get(key), str) or not observation[key].strip():
                raise ValueError('Missing source observation ' + key)
        for key in ('actual_name_en', 'actual_name_zh'):
            validate_caption(observation[key], key)
        validate_bilingual_pair(observation['actual_caption_en'], observation['actual_caption_zh'], role='mc')
        validate_name_caption_consistency(
            observation['actual_name_en'],
            observation['actual_name_zh'],
            observation['actual_caption_en'],
            observation['actual_caption_zh'],
        )
        mc_path = task['inputs']['source_mc']['path']
        validate_mc_against_alpha(observation['actual_caption_en'], observation['actual_caption_zh'], alpha_audit(mc_path))
        if observation['decision'] == 'approve':
            audit = mc_sprite_audit(mc_path)
            if not audit['passed']:
                raise ValueError(f"Cannot approve sprite that failed deterministic quality gate: {audit['hard_flags']}")
            validate_hd_description(observation, observation['actual_caption_en'])

    def _validate_preflight(self, db, task, observation):
        """A proposal can replace an unstarted prompt, never a generated/refused image."""
        if task['stage'] != 'hd' or task['sample']['mode'] != 'mc_to_hd':
            raise ValueError('Preflight correction requires a claimed MC-to-HD task')
        row = db.execute('SELECT * FROM tasks WHERE task_id=?', (task['task_id'],)).fetchone()
        sample = db.execute('SELECT * FROM samples WHERE id=?', (task['sample_id'],)).fetchone()
        if row['status'] != 'claimed' or row['result'] or row['retries'] or sample['retired_reason']:
            raise ValueError('Preflight correction requires active ungenerated claimed HD')
        for key, value in (
            ('batch_id', self.batch_id),
            ('sample_id', task['sample_id']),
            ('task_id', task['task_id']),
            ('claim_token', task['claim_token']),
            ('source_sha256', task['inputs']['source_mc']['sha256']),
            ('prompt_sha256', task['prompt_sha256']),
        ):
            if observation.get(key) != value:
                raise ValueError('Preflight exact ' + key + ' binding required')
        if self._owner(observation.get('owner')) != task['owner']:
            raise PermissionError('Preflight owner mismatch')
        if observation.get('confirmed_no_generation') is not True:
            raise ValueError('Explicit confirmed_no_generation=true required')
        spec = json.loads(sample['spec'])
        prov = spec.get('provenance', {})
        if spec['id'].endswith('_P1') or prov.get('prompt_revision', 0) or prov.get('quality_revision', 0):
            raise ValueError('At most one unstarted P1; generated image revisions cannot use preflight')
        if db.execute('SELECT 1 FROM samples WHERE id=?', (spec['id'] + '_P1',)).fetchone():
            raise ValueError('P1 version already exists')
        if db.execute("SELECT 1 FROM hub_submissions WHERE task_id=? AND kind='native'", (task['task_id'],)).fetchone():
            raise ValueError('Native result or tool refusal already submitted; preflight cannot retry it')
        workspace = self.batch_dir.parent.parent if self.batch_dir.parent.name == 'outputs' else self.batch_dir.parent
        # Generic started-marker scan across runtime_dir/started and work/*/calls
        for marker_dir in [self.runtime_dir / 'started', *list((workspace / 'work').glob('*/calls'))]:
            if marker_dir.is_dir() and any(marker_dir.glob(task['task_id'] + '_*.started.json')):
                raise ValueError('Local generation started marker exists; preflight prohibited')
        for key in ('actual_name_en', 'actual_name_zh', 'actual_caption_en', 'actual_caption_zh', 'actual_category', 'correction_instruction'):
            if not isinstance(observation.get(key), str) or not observation[key].strip():
                raise ValueError('Missing preflight observation ' + key)
        for key in ('actual_name_en', 'actual_name_zh', 'correction_instruction'):
            validate_caption(observation[key], key)
        validate_bilingual_pair(observation['actual_caption_en'], observation['actual_caption_zh'], role='mc')
        validate_name_caption_consistency(
            observation['actual_name_en'],
            observation['actual_name_zh'],
            observation['actual_caption_en'],
            observation['actual_caption_zh'],
        )
        validate_mc_against_alpha(
            observation['actual_caption_en'],
            observation['actual_caption_zh'],
            alpha_audit(task['inputs']['source_mc']['path']),
        )
        validate_hd_description(observation, observation['actual_caption_en'])
        evidence = observation.get('evidence')
        if isinstance(evidence, str):
            evidence = [evidence]
        if not isinstance(evidence, list) or not evidence or any(not isinstance(p, str) or not p.strip() for p in evidence):
            raise ValueError('Actual observed PNG evidence path or nonempty path list required')
        verified = []
        for item in evidence:
            path = Path(item)
            path = path.resolve() if path.is_absolute() else (workspace / path).resolve()
            if not path.is_relative_to(workspace):
                raise ValueError('Preflight evidence must be inside this workspace')
            verified.append({'path': str(path), **_png(path.read_bytes())})
        if 'verified_evidence' in observation and observation['verified_evidence'] != verified:
            raise ValueError('Preflight evidence changed after submission')
        cid = prov.get('selected_candidate_id', prov.get('candidate_id'))
        source = db.execute('SELECT * FROM source_reviews WHERE candidate_id=?', (cid,)).fetchone()
        if not source or source['status'] != 'done' or not source['result']:
            raise ValueError('Completed source review required for preflight correction')
        previous = json.loads(source['result'])
        if previous.get('source_sha256') != observation['source_sha256']:
            raise ValueError('Live source review SHA differs from the claimed MC')
        return row, sample, source, verified

    def _accept_preflight(self, db, task, observation, submission_id):
        row, sample, source, evidence = self._validate_preflight(db, task, observation)
        proxy = _TransactionQueue(self.q, db)
        old = json.loads(sample['spec'])
        sid = old['id']
        nid = sid + '_P1'
        reason = (
            'Accepted unstarted preflight source correction. '
            + observation['correction_instruction']
            + ' Worker confirmed no generation; original bindings retained in audit. P1 does not consume image R1.'
        )
        self.q._event(
            db, 'preflight_correction_audit', task['task_id'],
            submission_id=submission_id, original_sample=dict(sample),
            original_tasks=[dict(r) for r in db.execute('SELECT * FROM tasks WHERE sample_id=?', (sid,))],
            original_source_review=dict(source), proposal=observation, evidence=evidence, replacement_id=nid,
        )
        db.execute("UPDATE tasks SET status='needs_reconcile' WHERE task_id=?", (task['task_id'],))
        self.q._event(db, 'worker_confirmed_unstarted', task['task_id'], reason=reason)
        Queue.reconcile(proxy, task['task_id'], 'release', reason)
        corrected = json.loads(source['result'])
        corrected.update({
            k: observation[k]
            for k in ('actual_name_en', 'actual_name_zh', 'actual_caption_en', 'actual_caption_zh', 'actual_category', 'hd_object_description_en', 'hd_object_description_zh')
        })
        corrected.update(
            notes=reason, operator_preflight_corrected=True,
            preflight_submission_id=submission_id,
            correction_instruction=observation['correction_instruction'], evidence=evidence,
        )
        db.execute('UPDATE source_reviews SET result=? WHERE candidate_id=?', (_json(corrected), source['candidate_id']))
        self.q._event(
            db, 'source_review_observed_correction', candidate_id=source['candidate_id'],
            previous_result=json.loads(source['result']), corrected_result=corrected, reason=reason,
        )
        new = copy.deepcopy(old)
        new.update(
            id=nid,
            name_en=observation['actual_name_en'],
            name_zh=observation['actual_name_zh'],
            source_caption_en=observation['actual_caption_en'],
            source_caption_zh=observation['actual_caption_zh'],
            hd_object_description_en=observation['hd_object_description_en'],
            hd_object_description_zh=observation['hd_object_description_zh'],
            hd_constraints=observation['correction_instruction'],
        )
        prompt = build_hd_prompt(new)
        new['generation_prompt'] = prompt
        new.setdefault('provenance', {}).update(
            prompt_revision=1, replaces=sid, revision_reason=reason,
            category=observation['actual_category'], actual_source_review=corrected,
            preflight_submission_id=submission_id, prompt_policy_version=POLICY_VERSION,
            blind_mc_verified=True,
            frozen_generation_prompt_sha256=hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
        )
        Queue.add_samples(proxy, [new])
        Queue.retire(proxy, sid, reason, nid)
        replacement = Queue.claim(proxy, 'hd', task['owner'], 1, sample_ids={nid})
        if len(replacement) != 1:
            raise ValueError('P1 exact owner claim failed')
        replacement = replacement[0]
        folder = self.runtime_dir / 'packets' / replacement['task_id'] / replacement['claim_token']
        folder.mkdir(parents=True, exist_ok=True)
        packet = folder / 'task.zip'
        make_packet([replacement], packet, reference_mode='pixels')
        replacement = read_packet_tasks(packet, folder / 'input')[0]
        db.execute('INSERT INTO hub_tasks VALUES(?,?,?,?)', (replacement['task_id'], replacement['claim_token'], task['owner'], _json(replacement)))
        self.q._event(
            db, 'preflight_correction_accepted', task['task_id'],
            submission_id=submission_id, original_id=sid, replacement_id=nid,
            replacement_task_id=replacement['task_id'], owner=task['owner'],
            new_claim_token=replacement['claim_token'], source_sha256=observation['source_sha256'],
        )
        return {'replacement_sample_id': nid, 'replacement_task_id': replacement['task_id'], 'replacement_owner': task['owner']}

    @classmethod
    def _resolve_observation(cls, task, observation):
        """Return validated copy of observation, inheriting locked blind-MC captions when applicable."""
        obs = copy.deepcopy(observation)
        if obs.get('sample_id') != task['sample_id']:
            raise ValueError('Explicit sample_id mismatch')
        if task.get('require_visual_id') and not obs.get('observed_visual_id'):
            raise ValueError(
                'Reopen this task get_task_images, actually read the printed VISUAL ID in the bound contact card, '
                'then include observed_visual_id.'
            )
        if 'observed_visual_id' in obs and obs['observed_visual_id'] != task['sample_id']:
            raise ValueError('Printed visual ID does not match claimed sample')
        for key in ('hd', 'mc'):
            if obs.get(key + '_sha256') != task['visual_inputs'][key]['sha256']:
                raise ValueError('Explicit observed ' + key + ' SHA256 mismatch')

        locked, locked_en, locked_zh = cls._blind_mc_locked(task)
        if locked and (not obs.get('mc_annotation_en') or not obs.get('mc_annotation_zh')):
            obs['mc_annotation_en'] = locked_en
            obs['mc_annotation_zh'] = locked_zh
            obs['mc_caption_inherited_from_blind_source'] = True

        for key in TEXTS:
            if not isinstance(obs.get(key), str) or not obs[key].strip():
                raise ValueError('Missing actual observation ' + key)
        validate_bilingual_pair(obs['annotation_en'], obs['annotation_zh'], role='hd')
        validate_bilingual_pair(obs['mc_annotation_en'], obs['mc_annotation_zh'], role='mc')
        validate_hd_mc_independence(obs['annotation_en'], obs['mc_annotation_en'])
        mc_path = task.get('visual_inputs', {}).get('mc', {}).get('path')
        if mc_path and Path(mc_path).is_file():
            validate_mc_against_alpha(obs['mc_annotation_en'], obs['mc_annotation_zh'], alpha_audit(mc_path))

        checks = obs.get('checks', {})
        if not isinstance(checks, dict) or set(checks) != set(CHECKS) or any(type(checks[k]) is not bool for k in CHECKS):
            raise ValueError('Six explicit boolean checks required')
        if obs.get('decision') not in ('pass_minor', 'major_mismatch'):
            raise ValueError('Explicit decision required')
        if obs['decision'] == 'pass_minor' and not all(checks.values()):
            raise ValueError('pass_minor requires all six checks true')
        if task.get('require_hd_style_decision'):
            version = task['sample'].get('provenance', {}).get('prompt_policy_version')
            validate_hd_style_review(obs, require_notes=version in CONTINUOUS_POLICY_VERSIONS)
        return obs

    @classmethod
    def _validate_observation(cls, task, observation):
        cls._resolve_observation(task, observation)

    def _inbox(self, db, task, kind, payload):
        packed = _json(payload)
        digest = hashlib.sha256(packed.encode('utf-8')).hexdigest()
        old = db.execute('SELECT * FROM hub_submissions WHERE task_id=? AND claim_token=?', (task['task_id'], task['claim_token'])).fetchone()
        if old:
            if old['result_hash'] != digest or old['kind'] != kind:
                raise ValueError('Conflicting submission for this claim')
            return {'batch_id': self.batch_id, 'submission_id': old['id'], 'status': old['status'], 'idempotent': True}
        cursor = db.execute(
            'INSERT INTO hub_submissions(task_id,claim_token,owner,result_hash,kind,payload,created_at) VALUES(?,?,?,?,?,?,?)',
            (task['task_id'], task['claim_token'], task['owner'], digest, kind, packed, time.time()),
        )
        return {'batch_id': self.batch_id, 'submission_id': cursor.lastrowid, 'status': 'pending_acceptance', 'idempotent': False}

    def submit_observation(self, owner, task_id, claim_token, observation):
        with self.q._db() as db:
            db.execute('BEGIN IMMEDIATE')
            task = self._task(db, owner, task_id, claim_token)
            if task['stage'] == 'remediation_review':
                from .remediation import validate as rem_validate
                rem_validate(self, db, task, observation)
                return self._inbox(db, task, 'remediation_review', observation)
            if observation.get('kind') == 'preflight_correction':
                *_, evidence = self._validate_preflight(db, task, observation)
                proposal = copy.deepcopy(observation)
                proposal['verified_evidence'] = evidence
                return self._inbox(db, task, 'preflight_correction', proposal)
            if task['stage'] == 'source_review':
                self._validate_source_observation(task, observation)
                return self._inbox(db, task, 'source_review', observation)
            if task['stage'] != 'caption':
                raise ValueError('pair_review task required')
            resolved = self._resolve_observation(task, observation)
            return self._inbox(db, task, 'observation', resolved)

    def submit_native(self, owner, task_id, claim_token, data: bytes):
        with self.q._db() as db:
            db.execute('BEGIN IMMEDIATE')
            task = self._task(db, owner, task_id, claim_token)
            if task['stage'] not in ('hd', 'mc'):
                raise ValueError('Native generation task required')
            info = _native_png(data, task['stage'], task['sample']['asset_type'])
            if task['stage'] == 'mc':
                audit = mc_sprite_audit(data, asset_type=task['sample']['asset_type'])
                if not audit['passed']:
                    raise ValueError(f"Uploaded MC failed sprite quality gate: {audit['hard_flags']}")
            path = self.runtime_dir / 'native' / (info['sha256'] + '.png')
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                path.write_bytes(data)
            record = seal_result(task, path)
            if 'reference' in task['inputs']:
                record['output']['reference'] = task['inputs']['reference']
            return self._inbox(db, task, 'native', record)

    def submit_refused(self, owner, task_id, claim_token, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('Original tool refusal reason required')
        with self.q._db() as db:
            db.execute('BEGIN IMMEDIATE')
            task = self._task(db, owner, task_id, claim_token)
            if task['stage'] not in ('hd', 'mc'):
                raise ValueError('Generation task required')
            return self._inbox(db, task, 'native', seal_result(task, refused=True, refusal_reason=reason))

    def list_inbox(self, status='pending_acceptance', limit=100):
        """Operator-only listing; payloads remain bound to their original claim."""
        if not 1 <= limit <= 1000:
            raise ValueError('Limit 1..1000 required')
        with self.q._db() as db:
            rows = db.execute(
                'SELECT id,task_id,claim_token,owner,result_hash,kind,status,created_at,accepted_at '
                'FROM hub_submissions WHERE status=? ORDER BY id LIMIT ?',
                (status, limit),
            ).fetchall()
        return [{'batch_id': self.batch_id, **dict(r)} for r in rows]

    def accept_inbox(self, submission_id):
        """Operator-only API; never expose as a worker MCP tool."""
        _, _, exact_review = _pair_helpers()
        with self.q._db() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT * FROM hub_submissions WHERE id=?', (submission_id,)).fetchone()
            if not row:
                raise ValueError('Unknown submission')
            if row['status'] == 'accepted':
                return {'batch_id': self.batch_id, 'submission_id': submission_id, 'status': 'accepted', 'idempotent': True}
            task = self._task(db, row['owner'], row['task_id'], row['claim_token'])
            payload = json.loads(row['payload'])
            proxy = _TransactionQueue(self.q, db)
            extra = {}
            if row['kind'] == 'remediation_review':
                from .remediation import accept as rem_accept
                extra = rem_accept(self, db, task, payload, submission_id) or {}
            elif row['kind'] == 'preflight_correction':
                extra = self._accept_preflight(db, task, payload, submission_id)
            elif row['kind'] == 'source_review':
                self._validate_source_observation(task, payload)
                db.execute("UPDATE source_reviews SET status='done',result=? WHERE candidate_id=?", (_json(payload), task['candidate_id']))
                self.q._event(
                    db, 'source_review_accepted',
                    candidate_id=task['candidate_id'], owner=task['owner'],
                    source_sha256=task['source_sha256'], decision=payload['decision'],
                )
            elif row['kind'] == 'observation':
                resolved = self._resolve_observation(task, payload)
                cap = seal_result(task, annotation_en=resolved['annotation_en'], annotation_zh=resolved['annotation_zh'])
                cap['output']['notes'] = resolved.get('notes', '')
                if resolved.get('style_decision'):
                    cap['output']['hd_style_decision'] = resolved['style_decision']
                cap['observation_notes'] = resolved.get('notes', '')
                Queue.complete(proxy, cap)
                review = exact_review(proxy, task['sample_id'], task['owner'] + '-review')
                if any(review['inputs'][k]['sha256'] != resolved[k + '_sha256'] for k in ('hd', 'mc')):
                    raise ValueError('Review pair binding changed')
                result = seal_result(
                    review,
                    decision=resolved['decision'],
                    checks=resolved['checks'],
                    mc_annotation_en=resolved['mc_annotation_en'],
                    mc_annotation_zh=resolved['mc_annotation_zh'],
                    hd_style_decision=resolved.get('style_decision'),
                    hd_style_notes=resolved.get('hd_style_notes'),
                )
                result['output']['notes'] = resolved.get('notes', '')
                if resolved.get('mc_caption_flag'):
                    result['output']['mc_caption_flag'] = True
                    result['output']['mc_flag_reason'] = resolved.get('mc_flag_reason', '')
                result['observation_notes'] = resolved.get('notes', '')
                Queue.complete(proxy, result)
            else:
                Queue.complete(proxy, payload)
            db.execute("UPDATE hub_submissions SET status='accepted',accepted_at=? WHERE id=?", (time.time(), submission_id))
        return {'batch_id': self.batch_id, 'submission_id': submission_id, 'status': 'accepted', 'idempotent': False, **extra}
