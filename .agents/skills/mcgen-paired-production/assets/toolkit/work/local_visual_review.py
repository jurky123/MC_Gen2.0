"""Unified local visual review worker CLI (v2) for source_review, pair_review, and remediation_review.

Replaces b5_pair_review_local.py, b5_source_refresh_local.py, and style_review_local.py.
Uses 4-panel multi-background inspection cards (checker + white + black + alpha) and attaches
full deterministic mc_sprite_audit + alpha_audit to every local task JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcgen_pipeline.hub import Hub
from mcgen_pipeline.quality_gate import mc_sprite_audit, render_blind_mc_card, render_pair_review_card
from mcgen_pipeline.queue import _json


def _put(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def deliver(hub: Hub, task: dict, work: Path) -> dict:
    hub.require_printed_visual_id(task['owner'], task['task_id'], task['claim_token'])
    stage = task['stage']
    if stage == 'source_review':
        raw = hub.read_file(task['owner'], task['task_id'], task['claim_token'], 'source_mc')
        audit = mc_sprite_audit(raw['data'])
        card = render_blind_mc_card(
            raw['data'],
            task['candidate_id'],
            mc_sha256=raw['native_sha256'],
            audit=audit,
            subtitle=f'BATCH: {hub.batch_id} | BLIND MC16 SOURCE REVIEW (NO HD)',
        )
        vid = task['candidate_id']
    else:
        raw_hd = hub.read_file(task['owner'], task['task_id'], task['claim_token'], 'hd')
        raw_mc = hub.read_file(task['owner'], task['task_id'], task['claim_token'], 'mc')
        audit = mc_sprite_audit(raw_mc['data'], asset_type=task.get('sample', {}).get('asset_type', 'item_icon'))
        locked = task.get('locked_blind_mc_caption', {}).get('en', '')
        card = render_pair_review_card(
            raw_hd['data'],
            raw_mc['data'],
            task['sample_id'],
            hd_sha256=raw_hd['native_sha256'],
            mc_sha256=raw_mc['native_sha256'],
            mc_audit=audit,
            locked_mc_caption=locked,
        )
        vid = task['sample_id']

    stem = hashlib.sha256(vid.encode('utf-8')).hexdigest()[:20] + '_' + task['claim_token']
    preview = work / 'previews' / (stem + '.png')
    preview.parent.mkdir(parents=True, exist_ok=True)
    card.save(preview)
    out = dict(task, preview=str(preview.resolve()), require_visual_id=True, mc_sprite_audit=audit)
    task_file = work / 'tasks' / (stem + '.json')
    _put(task_file, out)
    return dict(visual_id=vid, stage=stage, preview=str(preview.resolve()), task_file=str(task_file.resolve()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['claim', 'load', 'submit', 'status'])
    p.add_argument('--stage', choices=['source_review', 'pair_review', 'remediation_review'], default='pair_review')
    p.add_argument('--db', type=Path, required=True)
    p.add_argument('--owner', required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--limit', type=int, default=6)
    p.add_argument('--observations', type=Path)
    a = p.parse_args()

    if not 1 <= a.limit <= 48:
        p.error('limit must be 1..48')
    hub = Hub(a.db.resolve().parent, a.db.resolve().parent / 'hub_runtime')
    owner = hub._owner(a.owner)
    work = a.work.resolve()

    if a.command == 'claim':
        res = hub.claim(owner, stage=a.stage, limit=a.limit, capabilities=['image_view'], batch_id=hub.batch_id)
        delivered = [deliver(hub, t, work) for t in res['tasks']]
        print(_json(dict(count=len(delivered), paused=res.get('paused'), tasks=delivered)))
        return

    if a.command == 'load':
        tasks = [json.loads(f.read_text(encoding='utf-8')) for f in sorted((work / 'tasks').glob('*.json'))]
        print(_json(dict(count=len(tasks), tasks=tasks)))
        return

    if a.command == 'status':
        print(_json(hub.status()))
        return

    if not a.observations:
        p.error('--observations required')
    raw = a.observations.read_text(encoding='utf-8-sig').strip()
    try:
        parsed = json.loads(raw)
        values = parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        values = [json.loads(line) for line in raw.splitlines() if line.strip()]

    tasks = [json.loads(f.read_text(encoding='utf-8')) for f in (work / 'tasks').glob('*.json')]
    receipts = []
    for obs in values:
        vid = obs.get('candidate_id') or obs.get('sample_id')
        matches = [
            t for t in tasks
            if (t.get('candidate_id') == vid or t.get('sample_id') == vid)
            and t['owner'] == owner
            and (not obs.get('claim_token') or t['claim_token'] == obs['claim_token'])
        ]
        if len(matches) != 1:
            raise ValueError(f'Expected 1 exact local task match for {vid}, got {len(matches)}')
        t = matches[0]
        receipt = hub.submit_observation(owner, t['task_id'], t['claim_token'], obs)
        _put(work / 'receipts' / (t['claim_token'] + '.json'), dict(observation=obs, receipt=receipt))
        receipts.append(receipt)
    print(_json(receipts))


if __name__ == '__main__':
    main()
