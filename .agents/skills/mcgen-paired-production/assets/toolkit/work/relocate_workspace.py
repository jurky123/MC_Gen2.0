"""Rebase queue and JSON paths after moving a workspace to another machine; retain claim identities."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path


def _enc(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, required=True, help='Path to batch directory containing queue.sqlite3')
    p.add_argument('--old-root', required=True, help='Previous absolute workspace root path')
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1], help='New absolute workspace root path')
    a = p.parse_args()

    root = a.root.resolve()
    batch = a.batch.resolve()
    dbpath = batch / 'queue.sqlite3'
    if not dbpath.is_file():
        p.error(f'Queue DB not found: {dbpath}')

    old = a.old_root.replace('\\', '/').rstrip('/')
    new = root.as_posix()

    def convert(v):
        if isinstance(v, dict):
            return {k: convert(x) for k, x in v.items()}
        if isinstance(v, list):
            return [convert(x) for x in v]
        if isinstance(v, str):
            norm = v.replace('\\', '/')
            if norm == old or norm.startswith(old + '/'):
                return new + norm[len(old):]
        return v

    with sqlite3.connect(dbpath) as db:
        backup = dbpath.with_suffix('.before_relocation.sqlite3')
        if not backup.exists():
            with sqlite3.connect(backup) as dest:
                db.backup(dest)
        db.row_factory = sqlite3.Row
        with db:
            for r in db.execute('SELECT id,spec,inputs FROM samples').fetchall():
                spec, inputs = convert(json.loads(r['spec'])), convert(json.loads(r['inputs']))
                digest = hashlib.sha256(_enc({'spec': spec, 'inputs': inputs}).encode('utf-8')).hexdigest()
                db.execute('UPDATE samples SET spec=?,inputs=?,spec_hash=? WHERE id=?', (_enc(spec), _enc(inputs), digest, r['id']))
            for r in db.execute('SELECT task_id,claimed_inputs,result FROM tasks').fetchall():
                for key in ('claimed_inputs', 'result'):
                    if r[key]:
                        db.execute(f'UPDATE tasks SET {key}=? WHERE task_id=?', (_enc(convert(json.loads(r[key]))), r['task_id']))
            db.execute(
                'INSERT INTO events(at,kind,data) VALUES(?,?,?)',
                (time.time(), 'workspace_relocated', _enc({'old_root': old, 'new_root': new, 'claims_and_prompt_hashes_preserved': True})),
            )
        refs = {}

        def visit(v):
            if isinstance(v, dict):
                if v.get('path') and v.get('sha256') and str(v['path']).replace('\\', '/').startswith(new):
                    refs[v['path']] = v['sha256']
                for x in v.values():
                    visit(x)
            elif isinstance(v, list):
                for x in v:
                    visit(x)

        for table, cols in [('samples', ['inputs']), ('tasks', ['claimed_inputs', 'result'])]:
            for r in db.execute('SELECT ' + ','.join(cols) + ' FROM ' + table):
                for x in r:
                    if x:
                        visit(json.loads(x))
        for path_str, expected_sha in refs.items():
            f = Path(path_str)
            if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != expected_sha:
                raise ValueError('Missing or changed payload: ' + path_str)

    for folder in (batch, root / 'work'):
        if not folder.is_dir():
            continue
        for f in folder.rglob('*'):
            if f.suffix not in {'.json', '.jsonl'}:
                continue
            txt = f.read_text(encoding='utf-8-sig')
            if f.suffix == '.json':
                out = json.dumps(convert(json.loads(txt)), ensure_ascii=False, indent=2)
            else:
                out = ''.join(json.dumps(convert(json.loads(l)), ensure_ascii=False) + '\n' for l in txt.splitlines() if l.strip())
            if out != txt:
                f.write_text(out, encoding='utf-8')

    print(json.dumps({'batch': str(batch), 'root': new, 'verified_payloads': len(refs), 'remote_claims_preserved': True}, ensure_ascii=False))


if __name__ == '__main__':
    main()
