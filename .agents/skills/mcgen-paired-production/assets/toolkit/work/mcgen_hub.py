"""Project-local MCP hub CLI (v2). Root-only controls are never exposed as remote tools."""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import secrets
import sys

ROOT = Path(__file__).resolve().parents[1]
vendor = ROOT / 'work/mcgen_hub_vendor'
if vendor.is_dir():
    sys.path.insert(0, str(vendor))
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'command',
        choices=['serve', 'status', 'pause', 'resume', 'inbox', 'accept', 'calibrate', 'set-setting'],
    )
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--runtime-dir', type=Path)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--capability-file', type=Path)
    parser.add_argument('--submission-id', type=int)
    parser.add_argument('--owner')
    parser.add_argument('--canary-report', type=Path)
    parser.add_argument('--key')
    parser.add_argument('--value')
    args = parser.parse_args()

    from mcgen_pipeline.hub import Hub
    batch = args.batch.resolve()
    service_target = ROOT / 'work/mcgen_service_target.json'
    if args.command == 'serve' and service_target.is_file():
        selected = json.loads(service_target.read_text(encoding='utf-8'))
        if Path(selected['service_control_batch']).resolve() == batch:
            batch = Path(selected['active_batch']).resolve()
    runtime = (args.runtime_dir or batch / 'hub_runtime').resolve()
    hub = Hub(batch, runtime)

    if args.command == 'status':
        print(json.dumps(hub.status(), ensure_ascii=False, indent=2))
    elif args.command in ('pause', 'resume'):
        print(json.dumps(hub.set_paused(args.command == 'pause'), ensure_ascii=False, indent=2))
    elif args.command == 'inbox':
        print(json.dumps(hub.list_inbox(), ensure_ascii=False, indent=2))
    elif args.command == 'accept':
        if args.submission_id is None:
            parser.error('accept requires --submission-id')
        print(json.dumps(hub.accept_inbox(args.submission_id), ensure_ascii=False, indent=2))
    elif args.command == 'calibrate':
        if not args.owner or not args.canary_report:
            parser.error('calibrate requires --owner and --canary-report')
        report = json.loads(args.canary_report.read_text(encoding='utf-8-sig'))
        print(json.dumps(hub.record_calibration(args.owner, report), ensure_ascii=False, indent=2))
    elif args.command == 'set-setting':
        if not args.key or args.value is None:
            parser.error('set-setting requires --key and --value (JSON literal)')
        print(json.dumps(hub.set_setting(args.key, json.loads(args.value)), ensure_ascii=False, indent=2))
    else:
        if args.host != '127.0.0.1':
            parser.error('Use loopback 127.0.0.1 and a separately configured HTTPS tunnel')
        from mcgen_pipeline.hub_server import build_app
        import uvicorn
        capability_file = (args.capability_file or runtime / 'runtime.json').resolve()
        capability_file.parent.mkdir(parents=True, exist_ok=True)
        if capability_file.exists():
            info = json.loads(capability_file.read_text(encoding='utf-8'))
            if info['batch'] != str(batch):
                raise ValueError('Capability file belongs to a different batch')
            capability_path = info['capability_path']
        else:
            capability_path = '/' + secrets.token_urlsafe(32)
        info = dict(
            batch=str(batch),
            runtime_dir=str(runtime),
            host=args.host,
            port=args.port,
            capability_path=capability_path,
            local_mcp_url=f'http://{args.host}:{args.port}{capability_path}/mcp',
            transport='stateless JSON Streamable HTTP',
            root_controls='local CLI only',
        )
        capability_file.write_text(json.dumps(info, indent=2), encoding='utf-8')
        print(f'MCGEN v2 hub serving loopback port {args.port}; capability saved to {capability_file}', flush=True)
        uvicorn.run(build_app(hub, capability_path), host=args.host, port=args.port, access_log=False, log_level='warning')


if __name__ == '__main__':
    main()
