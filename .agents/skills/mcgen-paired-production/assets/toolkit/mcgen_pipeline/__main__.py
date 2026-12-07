"""Offline coordinator CLI (v2). Every command is explicit; nothing invokes a model."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
from pathlib import Path

from .catalog import export_dataset, normalize_records
from .prompt_policy import (
    validate_bilingual_pair,
    validate_hd_mc_independence,
    validate_mc_against_alpha,
    validate_name_caption_consistency,
)
from .prompts import build_stage_prompt
from .quality_gate import (
    alpha_audit,
    grade_canary,
    mc_sprite_audit,
    render_blind_mc_card,
    render_pair_review_card,
)
from .queue import Queue
from .transport import make_packet, validate_result_archive


def emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('x', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def replay_claims(queue, stage, owner):
    result = []
    for sample in queue.export_samples():
        for t in sample['tasks']:
            if t['stage'] == stage and t['owner'] == owner and t['status'] == 'claimed':
                prompt = t.get('generation_prompt') or build_stage_prompt(sample, stage)
                result.append({
                    **{k: t[k] for k in ['task_id', 'sample_id', 'stage', 'attempt', 'claim_token', 'owner']},
                    'sample': {k: v for k, v in sample.items() if k not in ['tasks', 'inputs', 'spec_sha256']},
                    'inputs': t['claimed_inputs'],
                    'generation_prompt': prompt,
                    'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
                })
    return result


def chunks(tasks, stage, reference_mode, max_items, max_bytes):
    reserve = min(6 * 1024 * 1024, max_bytes // 2) if stage == 'hd' and reference_mode == 'rebuild' else 65536
    group = []
    seen = set()
    size = reserve
    for task in tasks:
        extra = len(json.dumps(task, ensure_ascii=False).encode('utf-8')) + 4096
        new = {m['sha256']: Path(m['path']).stat().st_size for m in task['inputs'].values() if m['sha256'] not in seen}
        extra += sum(new.values())
        if group and (len(group) >= max_items or size + extra > max_bytes):
            yield group
            group = []
            seen = set()
            size = reserve
            new = {m['sha256']: Path(m['path']).stat().st_size for m in task['inputs'].values()}
            extra = len(json.dumps(task, ensure_ascii=False).encode('utf-8')) + 4096 + sum(new.values())
        if size + extra > max_bytes:
            raise ValueError('One assignment exceeds packet budget; increase --packet-max-mib')
        group.append(task)
        seen.update(new)
        size += extra
    if group:
        yield group


def packetize(tasks, outdir, stage, owner, mode, max_items, max_bytes):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f')
    name = re.sub(r'[^A-Za-z0-9_.-]', '_', owner)
    packets = []

    def emit_group(group):
        target = outdir / f'MCGEN_{stamp}_{name}_{stage}_{len(packets) + 1:03d}.zip'
        staging = Path(str(target) + '.part')
        result = make_packet(group, staging, reference_mode=mode)
        size = staging.stat().st_size
        if size > max_bytes:
            staging.unlink()
            if len(group) == 1:
                raise ValueError('One actual packet exceeds byte budget; increase --packet-max-mib')
            middle = len(group) // 2
            emit_group(group[:middle])
            emit_group(group[middle:])
            return
        staging.rename(target)
        result.update(path=str(target.resolve()), bytes=size, within_packet_budget=True, owner=owner, stage=stage)
        packets.append(result)

    for group in chunks(tasks, stage, mode, max_items, max_bytes):
        emit_group(group)
    return packets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)

    a = sub.add_parser('plan', help='Read-only capacity plan; creates no queue or data')
    a.add_argument('--items', type=int, default=2000)
    a.add_argument('--lanes', type=int, default=4)
    a.add_argument('--calls-per-lane', type=int, default=4)
    a.add_argument('--assignment-size', type=int, default=250)

    a = sub.add_parser('audit-sprites', help='Deterministic MC16 pixel quality audit on PNG folder or JSONL manifest')
    a.add_argument('target', help='Directory of PNGs, single PNG, or JSONL manifest with source_mc/mc_image')
    a.add_argument('--asset-type', choices=['item_icon', 'texture'], default='item_icon')
    a.add_argument('--out', help='Optional JSON report output path')

    a = sub.add_parser('check-captions', help='Deterministic v3 caption + alpha-contradiction + EN/ZH parity scan on JSONL')
    a.add_argument('manifest', help='JSONL manifest containing captions (and optional mc_image/source_mc)')
    a.add_argument('--root', help='Base directory for resolving relative mc_image paths')
    a.add_argument('--out', help='Optional JSON report output path')

    a = sub.add_parser('render-card', help='Render a 4-panel multi-background blind-MC or pair-review PNG card')
    a.add_argument('--mc', required=True)
    a.add_argument('--hd', help='Optional HD PNG for pair-review card')
    a.add_argument('--visual-id', required=True)
    a.add_argument('--out', required=True)

    a = sub.add_parser('grade-canary', help='Grade worker predictions against golden canary ground truth')
    a.add_argument('--truth', required=True)
    a.add_argument('--predictions', required=True)

    a = sub.add_parser('normalize', help='Manifest conversion only, no generation')
    a.add_argument('manifest')
    a.add_argument('--format', default='auto')
    a.add_argument('--out', required=True)

    a = sub.add_parser('init')
    a.add_argument('--db', required=True)

    a = sub.add_parser('ingest')
    a.add_argument('--db', required=True)
    a.add_argument('manifest')
    a.add_argument('--format', default='auto')
    a.add_argument('--enforce-sprite-gate', action='store_true')

    a = sub.add_parser('status')
    a.add_argument('--db', required=True)

    for command in ['dispatch', 'repack']:
        a = sub.add_parser(command)
        a.add_argument('--db', required=True)
        a.add_argument('--stage', choices=['hd', 'caption', 'mc', 'review'], required=True)
        a.add_argument('--owners', nargs='+', required=True)
        a.add_argument('--outdir', required=True)
        a.add_argument('--items-per-owner', type=int, default=250)
        a.add_argument('--lease-hours', type=float, default=24)
        a.add_argument('--reference-mode', choices=['pixels', 'rebuild'], default='rebuild')
        a.add_argument('--packet-items', type=int, default=250)
        a.add_argument('--packet-max-mib', type=float, default=8)

    a = sub.add_parser('local-claim', help='Local agents read original paths without uploading HD images')
    a.add_argument('--db', required=True)
    a.add_argument('--stage', choices=['hd', 'caption', 'mc', 'review'], required=True)
    a.add_argument('--owner', required=True)
    a.add_argument('--limit', type=int, default=50)
    a.add_argument('--out', required=True)

    a = sub.add_parser('import')
    a.add_argument('--db', required=True)
    a.add_argument('archives', nargs='+')
    a.add_argument('--store', required=True)

    a = sub.add_parser('record', help='Commit local result JSONL after actual native/vision work')
    a.add_argument('--db', required=True)
    a.add_argument('results')

    a = sub.add_parser('collect', help='Import only named MCGEN result packages from a downloads folder')
    a.add_argument('--db', required=True)
    a.add_argument('--folder', required=True)
    a.add_argument('--prefix', required=True)
    a.add_argument('--store', required=True)

    a = sub.add_parser('expire')
    a.add_argument('--db', required=True)

    a = sub.add_parser('reconcile')
    a.add_argument('--db', required=True)
    a.add_argument('--task', required=True)
    a.add_argument('--action', choices=['release', 'refused'], required=True)
    a.add_argument('--reason', required=True)
    a.add_argument('--remote-stopped', action='store_true')

    a = sub.add_parser('retry')
    a.add_argument('--db', required=True)
    a.add_argument('--task', required=True)
    a.add_argument('--reason', required=True)

    a = sub.add_parser('retire')
    a.add_argument('--db', required=True)
    a.add_argument('--sample', required=True)
    a.add_argument('--reason', required=True)
    a.add_argument('--replaced-by')

    a = sub.add_parser('snapshot')
    a.add_argument('--db', required=True)
    a.add_argument('--out', required=True)

    a = sub.add_parser('release')
    a.add_argument('--db', required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--no-zip', action='store_true')
    a.add_argument('--allow-partial', action='store_true')
    a.add_argument('--enforce-sprite-gate', action='store_true')

    args = p.parse_args()

    if args.command == 'plan':
        if min(args.items, args.lanes, args.calls_per_lane, args.assignment_size) < 1:
            p.error('Counts must be positive')
        emit({
            'items': args.items,
            'lanes': args.lanes,
            'assignment_size': args.assignment_size,
            'assignment_packs': (args.items + args.assignment_size - 1) // args.assignment_size,
            'logical_image_concurrency': args.lanes * args.calls_per_lane,
            'checkpoint_items': 25,
            'checkpoint_default_mib': 18,
            'checkpoint_max_mib': 32,
            'execution_started': False,
        })
        return

    if args.command == 'audit-sprites':
        target = Path(args.target)
        items = []
        if target.is_dir():
            paths = sorted(target.rglob('*.png'))
            items = [(str(fp.relative_to(target)), fp) for fp in paths]
        elif target.suffix.lower() == '.png':
            items = [(target.name, target)]
        else:
            rows = [json.loads(s) for s in target.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
            for r in rows:
                p_str = r.get('source_mc') or r.get('mc_image') or r.get('mc')
                if p_str:
                    fp = Path(p_str)
                    if not fp.is_absolute():
                        fp = (target.parent / fp).resolve()
                    items.append((r.get('id', r.get('sample_id', fp.name)), fp))
        passed = 0
        failed = []
        soft = []
        for ident, fp in items:
            res = mc_sprite_audit(fp, asset_type=args.asset_type)
            if res['passed']:
                passed += 1
                if res['soft_flags']:
                    soft.append({'id': ident, 'path': str(fp), 'soft_flags': res['soft_flags'], 'metrics': res['metrics']})
            else:
                failed.append({'id': ident, 'path': str(fp), 'hard_flags': res['hard_flags'], 'soft_flags': res['soft_flags'], 'metrics': res['metrics']})
        report = {'total': len(items), 'passed': passed, 'failed_count': len(failed), 'soft_warning_count': len(soft), 'failed': failed, 'soft_warnings': soft}
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        emit({'total': report['total'], 'passed': report['passed'], 'failed_count': report['failed_count'], 'soft_warning_count': report['soft_warning_count']})
        return

    if args.command == 'check-captions':
        mpath = Path(args.manifest).resolve()
        root = Path(args.root).resolve() if args.root else mpath.parent
        rows = [json.loads(s) for s in mpath.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        failures = []
        warnings = []
        for r in rows:
            sid = r.get('id', r.get('sample_id', 'unknown'))
            errs = []
            warns = []
            mc_en = r.get('mc_annotation_en') or r.get('source_caption_en') or ''
            mc_zh = r.get('mc_annotation_zh') or r.get('source_caption_zh') or ''
            hd_en = r.get('hd_annotation_en') or r.get('annotation_en') or ''
            hd_zh = r.get('hd_annotation_zh') or r.get('annotation_zh') or ''
            if mc_en or mc_zh:
                try:
                    warns.extend(validate_bilingual_pair(mc_en, mc_zh, role='mc'))
                except ValueError as exc:
                    errs.append(str(exc))
            if hd_en or hd_zh:
                try:
                    warns.extend(validate_bilingual_pair(hd_en, hd_zh, role='hd'))
                except ValueError as exc:
                    errs.append(str(exc))
            if hd_en and mc_en:
                try:
                    validate_hd_mc_independence(hd_en, mc_en)
                except ValueError as exc:
                    errs.append(str(exc))
            if r.get('name_en') and mc_en:
                try:
                    warns.extend(validate_name_caption_consistency(r.get('name_en', ''), r.get('name_zh', ''), mc_en, mc_zh))
                except ValueError as exc:
                    errs.append(str(exc))
            mc_path_str = r.get('source_mc') or r.get('mc_image') or r.get('mc')
            if mc_path_str and (mc_en or mc_zh):
                mp = Path(mc_path_str)
                mp = mp if mp.is_absolute() else (root / mp)
                if mp.is_file():
                    try:
                        validate_mc_against_alpha(mc_en, mc_zh, alpha_audit(mp))
                    except ValueError as exc:
                        errs.append(str(exc))
            if errs:
                failures.append({'id': sid, 'errors': errs, 'warnings': warns})
            elif warns:
                warnings.append({'id': sid, 'warnings': warns})
        report = {'total': len(rows), 'passed': len(rows) - len(failures), 'failed_count': len(failures), 'warning_count': len(warnings), 'failures': failures, 'warnings': warnings}
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        emit({'total': report['total'], 'passed': report['passed'], 'failed_count': report['failed_count'], 'warning_count': report['warning_count']})
        return

    if args.command == 'render-card':
        mc_p = Path(args.mc)
        mc_sha = hashlib.sha256(mc_p.read_bytes()).hexdigest()
        if args.hd:
            hd_p = Path(args.hd)
            hd_sha = hashlib.sha256(hd_p.read_bytes()).hexdigest()
            card = render_pair_review_card(hd_p, mc_p, args.visual_id, hd_sha256=hd_sha, mc_sha256=mc_sha)
        else:
            card = render_blind_mc_card(mc_p, args.visual_id, mc_sha256=mc_sha)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        card.save(out)
        emit({'card': str(out.resolve()), 'size': list(card.size)})
        return

    if args.command == 'grade-canary':
        truth = json.loads(Path(args.truth).read_text(encoding='utf-8-sig'))
        preds = json.loads(Path(args.predictions).read_text(encoding='utf-8-sig'))
        emit(grade_canary(truth, preds))
        return

    if args.command == 'normalize':
        rows = normalize_records(Path(args.manifest), args.format)
        write_jsonl(args.out, rows)
        emit({'samples': len(rows), 'manifest': str(Path(args.out).resolve())})
        return

    if args.command not in ['init', 'ingest'] and not Path(args.db).is_file():
        p.error('Queue database does not exist; use init/ingest explicitly')
    q = Queue(args.db)
    if args.command == 'init':
        emit(q.stats())
    elif args.command == 'ingest':
        emit(q.add_samples(normalize_records(Path(args.manifest), args.format), enforce_sprite_gate=args.enforce_sprite_gate))
    elif args.command == 'status':
        stages = {}
        for s in q.export_samples():
            for t in s['tasks']:
                key = t['stage'] + ':' + t['status']
                stages[key] = stages.get(key, 0) + 1
        emit({**q.stats(), 'stages': stages})
    elif args.command in ['dispatch', 'repack']:
        if min(args.items_per_owner, args.packet_items, args.packet_max_mib, args.lease_hours) <= 0:
            p.error('Dispatch limits must be positive')
        if len(args.owners) != len(set(args.owners)):
            p.error('Lane owners must be unique')
        plans = []
        for owner in args.owners:
            tasks = q.claim(args.stage, owner, args.items_per_owner, int(args.lease_hours * 3600)) if args.command == 'dispatch' else replay_claims(q, args.stage, owner)
            plans.extend(packetize(tasks, args.outdir, args.stage, owner, args.reference_mode, args.packet_items, int(args.packet_max_mib * 1024 * 1024)))
        if plans:
            write_jsonl(Path(args.outdir) / ('handoff_' + datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f') + '.jsonl'), plans)
        emit({'packets': plans, 'assignment_count': sum(x['task_count'] for x in plans), 'models_started': False})
    elif args.command == 'local-claim':
        if Path(args.out).exists():
            p.error('Claim manifest already exists')
        tasks = q.claim(args.stage, args.owner, args.limit)
        if args.stage == 'hd':
            from .transport import _png, _reference, _reference_recipe, _sample_reference_radius
            refs = Path(args.out).resolve().parent / 'local_input_references'
            for task in tasks:
                if task['sample']['mode'] == 'mc_to_hd':
                    source = task['inputs']['source_mc']
                    radius = _sample_reference_radius(task['sample'])
                    data = _reference(Path(source['path']).read_bytes(), radius)
                    info = _png(data, (1024, 1024))
                    refs.mkdir(parents=True, exist_ok=True)
                    target = refs / (info['sha256'] + '.png')
                    if not target.exists():
                        target.write_bytes(data)
                    task['inputs']['reference'] = {**info, 'path': str(target), 'recipe': _reference_recipe(radius), 'radius': radius}
        write_jsonl(args.out, tasks)
        emit({'tasks': len(tasks), 'manifest': str(Path(args.out).resolve())})
    elif args.command in ['import', 'collect']:
        paths = [Path(x) for x in args.archives] if args.command == 'import' else sorted(Path(args.folder).glob(args.prefix + '*.zip'))
        if args.command == 'collect' and (not args.prefix.startswith('MCGEN_') or any(c in args.prefix for c in '*?[]/\\')):
            p.error('Use a literal MCGEN_ prefix')
        imported = []
        for path in paths:
            if args.command == 'collect':
                import zipfile
                with zipfile.ZipFile(path) as z:
                    if 'results.jsonl' not in z.namelist():
                        continue
            records = validate_result_archive(path, Path(args.store))
            imported.extend(q.complete(r) for r in records)
        emit({'results': imported, 'stats': q.stats()})
    elif args.command == 'record':
        rows = [json.loads(s) for s in Path(args.results).read_text(encoding='utf-8').splitlines() if s.strip()]
        emit([q.complete(r) for r in rows])
    elif args.command == 'expire':
        emit(q.expire())
    elif args.command == 'reconcile':
        if args.action == 'release' and not args.remote_stopped:
            p.error('Release requires --remote-stopped after reconciling remote activity')
        emit(q.reconcile(args.task, args.action, args.reason))
    elif args.command == 'retry':
        emit(q.retry(args.task, args.reason))
    elif args.command == 'retire':
        emit(q.retire(args.sample, args.reason, args.replaced_by))
    elif args.command == 'snapshot':
        write_jsonl(args.out, q.export_samples())
        emit({'snapshot': str(Path(args.out).resolve())})
    elif args.command == 'release':
        samples = q.export_samples()
        active = [s for s in samples if not s.get('retired_reason')]
        passed = sum(
            any(
                t['stage'] == 'review' and t['status'] == 'done'
                and (t.get('result') or {}).get('output', {}).get('decision') == 'pass_minor'
                for t in s['tasks']
            )
            for s in active
        )
        if not args.allow_partial and passed != len(active):
            p.error(f'Batch has {passed}/{len(active)} active passed pairs; finish/reconcile or pass --allow-partial')
        emit(export_dataset(samples, Path(args.out), not args.no_zip, enforce_sprite_gate=args.enforce_sprite_gate))


if __name__ == '__main__':
    main()
