"""Local single-writer acceptance pump for any authorized batch (v2).

Upgrades:
- Fully parameterized (no hardcoded batch04/batch05 names).
- Optional --spot-audit-every N pauses new claims every N accepted pairs so the coordinator
  runs a stratified spot-audit before letting errors accumulate across hundreds of items.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcgen_pipeline.hub import Hub


def _acquire_lock(lock_path: Path):
    lock_file = lock_path.open('a+b')
    lock_file.write(b'0')
    lock_file.flush()
    lock_file.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('A coordinator already owns this batch')
    return lock_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--watch', action='store_true')
    p.add_argument('--poll-seconds', type=float, default=3.0)
    p.add_argument('--target', type=int, default=500)
    p.add_argument('--spot-audit-every', type=int, default=0, help='Pause hub every N accepted pairs for operator spot-audit (0=off)')
    a = p.parse_args()

    batch = a.batch.resolve()
    runtime = batch / 'hub_runtime'
    hub = Hub(batch, runtime)
    stop = runtime / 'coordinator.stop'
    receipt = runtime / 'coordinator_status.json'
    _lock = _acquire_lock(runtime / 'coordinator.lock')
    (runtime / 'coordinator_process.json').write_text(
        json.dumps(dict(pid=os.getpid(), batch=str(batch), target=a.target), indent=2), encoding='utf-8'
    )
    next_audit_gate = a.spot_audit_every if a.spot_audit_every > 0 else None

    while not stop.exists():
        accepted = []
        with hub.q._db() as db:
            pending = [r[0] for r in db.execute("SELECT id FROM hub_submissions WHERE status='pending_acceptance' ORDER BY id")]
        for ident in pending:
            try:
                accepted.append(hub.accept_inbox(ident))
            except Exception as exc:
                print(json.dumps({'submission_id': ident, 'accept_error': str(exc)}, ensure_ascii=False), flush=True)

        with hub.q._db() as db:
            refused_sources = [
                r[0] for r in db.execute(
                    "SELECT s.id FROM samples s JOIN tasks t ON t.sample_id=s.id "
                    "WHERE s.retired_reason IS NULL AND t.stage='hd' AND t.status='refused'"
                )
            ]
        for sid in refused_sources:
            hub.q.retire(sid, 'Explicit original tool refusal retained in HD result; exclude without rewriting/retrying')

        with hub.q._db() as db:
            rows = db.execute(
                "SELECT t.result FROM tasks t JOIN samples s ON s.id=t.sample_id "
                "WHERE s.retired_reason IS NULL AND t.stage='review' AND t.status='done'"
            ).fetchall()
            approved = sum(json.loads(r[0]).get('output', {}).get('decision') == 'pass_minor' for r in rows)
            majors = sum(json.loads(r[0]).get('output', {}).get('decision') == 'major_mismatch' for r in rows)

        audit_paused = False
        if next_audit_gate and approved >= next_audit_gate:
            hub.set_paused(True)
            audit_paused = True
            next_audit_gate += a.spot_audit_every
            print(json.dumps({'event': 'spot_audit_gate_paused', 'approved': approved, 'next_gate': next_audit_gate}), flush=True)

        state = dict(
            batch=batch.name,
            approved=approved,
            major_mismatch=majors,
            accepted_this_cycle=[r['submission_id'] for r in accepted],
            target=a.target,
            audit_paused=audit_paused,
            stopped=False,
            updated_at=time.time(),
        )
        receipt.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
        if accepted:
            print(json.dumps(state, ensure_ascii=False), flush=True)
        if approved >= a.target:
            print(json.dumps(dict(event='target_reviews_reached', approved=approved, target=a.target)), flush=True)
            break
        if not a.watch:
            break
        time.sleep(max(0.2, min(a.poll_seconds, 30.0)))

    if stop.exists():
        print('Coordinator stopped by local stop file', flush=True)


if __name__ == '__main__':
    main()
