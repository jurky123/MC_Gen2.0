"""Manual/native worker helper (v2, strict MC16). Does not invoke any image backend."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

try:
    from .transport import _native_png, checkpoint, read_packet_tasks
except ImportError:
    from transport import _native_png, checkpoint, read_packet_tasks


def seal_result(
    task,
    output_path=None,
    annotation_en=None,
    annotation_zh=None,
    decision=None,
    checks=None,
    refused=False,
    refusal_reason=None,
    mc_annotation_en=None,
    mc_annotation_zh=None,
    hd_style_decision=None,
    hd_style_notes=None,
):
    """Bind one task to its original native output and actual image inputs."""
    r = {k: task[k] for k in ('task_id', 'sample_id', 'stage', 'attempt', 'claim_token', 'owner')}
    r['status'] = 'refused' if refused else 'done'
    r['prompt_sha256'] = task['prompt_sha256']
    out = {'input_sha256': {n: m['sha256'] for n, m in task.get('inputs', {}).items()}}
    if output_path:
        p = Path(output_path).resolve()
        out.update(_native_png(p.read_bytes(), task['stage'], task.get('sample', {}).get('asset_type', 'item_icon')))
        out['path'] = str(p)
    if annotation_en is not None:
        out['annotation_en'] = annotation_en
    if annotation_zh is not None:
        out['annotation_zh'] = annotation_zh
    if decision is not None:
        out['decision'] = decision
    if checks is not None:
        out['checks'] = checks
    if mc_annotation_en is not None:
        out['mc_annotation_en'] = mc_annotation_en
    if mc_annotation_zh is not None:
        out['mc_annotation_zh'] = mc_annotation_zh
    if hd_style_decision is not None:
        out['hd_style_decision'] = hd_style_decision
    if hd_style_notes is not None:
        out['hd_style_notes'] = hd_style_notes
    if not refused and task['stage'] == 'caption' and (not annotation_en or not annotation_zh):
        raise ValueError('Caption requires observed actual-HD captions in both languages')
    if not refused and task['stage'] == 'review' and decision not in ('pass_minor', 'major_mismatch'):
        raise ValueError('Review decision required')
    if not refused and task['stage'] == 'review' and (not str(mc_annotation_en or '').strip() or not str(mc_annotation_zh or '').strip()):
        raise ValueError('Review requires observed actual-MC captions in both languages')
    r['output'] = out
    r['_transport'] = {
        'inputs': copy.deepcopy(task.get('inputs', {})),
        'prompt_sha256': task['prompt_sha256'],
        'mode': task.get('sample', {}).get('mode'),
        'asset_type': task.get('sample', {}).get('asset_type', 'item_icon'),
    }
    if refusal_reason:
        r['refusal_reason'] = refusal_reason
    return r


def split_tasks(tasks, workers):
    if workers < 1:
        raise ValueError('workers must be positive')
    if len({t['task_id'] for t in tasks}) != len(tasks):
        raise ValueError('Duplicate task ID')
    shards = [[] for _ in range(workers)]
    for t in sorted(tasks, key=lambda t: t['task_id']):
        index = int(hashlib.sha256(t['task_id'].encode('utf-8')).hexdigest(), 16) % workers
        shards[index].append(t)
    return shards


def main():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest='command', required=True)
    a = s.add_parser('list')
    a.add_argument('packet')
    a.add_argument('extract_to')
    a = s.add_parser('split')
    a.add_argument('tasks_jsonl')
    a.add_argument('output_dir')
    a.add_argument('--workers', type=int, required=True)
    a = s.add_parser('seal')
    a.add_argument('tasks_jsonl')
    a.add_argument('task_id')
    a.add_argument('output_dir')
    a.add_argument('--native-output')
    a.add_argument('--annotation-en')
    a.add_argument('--annotation-zh')
    a.add_argument('--decision')
    a.add_argument('--refused', action='store_true')
    a.add_argument('--prefix', default='checkpoint')
    g = a.add_mutually_exclusive_group()
    g.add_argument('--checks-json')
    g.add_argument('--checks-file')
    a.add_argument('--refusal-reason')
    a.add_argument('--mc-annotation-en')
    a.add_argument('--mc-annotation-zh')
    a.add_argument('--hd-style-decision', choices=('continuous_hd', 'blocky_hd', 'unclear'))
    a.add_argument('--hd-style-notes')
    args = p.parse_args()
    if args.command == 'list':
        tasks = read_packet_tasks(args.packet, args.extract_to)
        target = Path(args.extract_to) / 'resolved_tasks.jsonl'
        target.write_text('\n'.join(json.dumps(t, ensure_ascii=False) for t in tasks) + '\n', encoding='utf-8')
        for t in tasks:
            print(json.dumps({k: t[k] for k in ('task_id', 'sample_id', 'stage', 'generation_prompt')}, ensure_ascii=False))
        print('Resolved task file:', target)
    else:
        tasks = [json.loads(x) for x in Path(args.tasks_jsonl).read_text(encoding='utf-8-sig').splitlines() if x.strip()]
        if args.command == 'split':
            directory = Path(args.output_dir)
            directory.mkdir(parents=True, exist_ok=True)
            for index, shard in enumerate(split_tasks(tasks, args.workers)):
                path = directory / f'worker-{index + 1:03d}.jsonl'
                with path.open('x', encoding='utf-8') as f:
                    f.write(''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in shard))
                print(path)
            return
        task = next(t for t in tasks if t['task_id'] == args.task_id)
        checks = (
            json.loads(Path(args.checks_file).read_text(encoding='utf-8-sig'))
            if args.checks_file else
            (json.loads(args.checks_json) if args.checks_json else None)
        )
        result = seal_result(
            task,
            args.native_output,
            args.annotation_en,
            args.annotation_zh,
            args.decision,
            checks=checks,
            refused=args.refused,
            refusal_reason=args.refusal_reason,
            mc_annotation_en=args.mc_annotation_en,
            mc_annotation_zh=args.mc_annotation_zh,
            hd_style_decision=args.hd_style_decision,
            hd_style_notes=args.hd_style_notes,
        )
        for path in checkpoint([result], Path(args.output_dir), args.prefix):
            print(path)


if __name__ == '__main__':
    main()
