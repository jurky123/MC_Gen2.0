"""Install mcgen-paired-production v2 toolkit into a workspace without touching queue/data files."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', required=True, type=Path)
    p.add_argument(
        '--upgrade-core',
        action='store_true',
        help='Overwrite existing files inside mcgen_pipeline/ and work/ toolkit scripts (never touches queues or data)',
    )
    a = p.parse_args()

    src = Path(__file__).resolve().parents[1] / 'assets/toolkit'
    ws = a.workspace.resolve()
    ws.mkdir(parents=True, exist_ok=True)
    installed = updated = skipped = 0
    for f in sorted(src.rglob('*')):
        if not f.is_file():
            continue
        if '__pycache__' in f.parts or f.suffix in ('.pyc', '.pyo'):
            continue
        rel = f.relative_to(src)
        dest = ws / rel
        if dest.exists():
            if a.upgrade_core:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dest)
                updated += 1
            else:
                skipped += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
        installed += 1
    print(f'Toolkit sync complete: installed={installed}, updated={updated}, preserved={skipped}')


if __name__ == '__main__':
    main()
