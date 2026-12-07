"""Detached service supervisor for hub server, tunnel, and single-writer coordinator (v2)."""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import sys
import time
from urllib.request import urlopen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--port', type=int, default=8767)
    p.add_argument('--spot-audit-every', type=int, default=100)
    a = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    batch = a.batch.resolve()
    runtime = batch / 'hub_runtime'
    runtime.mkdir(parents=True, exist_ok=True)

    lock = (runtime / 'supervisor.lock').open('a+b')
    lock.write(b'0')
    lock.flush()
    lock.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return

    log = (runtime / 'supervisor.log').open('a', encoding='utf-8', buffering=1)
    sys.stdout = log
    sys.stderr = log
    (runtime / 'supervisor_process.json').write_text(
        json.dumps(dict(pid=os.getpid(), parent_pid=os.getppid(), batch=str(batch), port=a.port, started_at=time.time()), indent=2),
        encoding='utf-8',
    )

    children = {}
    handles = []

    def start(name, cmd_args):
        out = (runtime / (name + '.stdout.log')).open('a', encoding='utf-8')
        err = (runtime / (name + '.stderr.log')).open('a', encoding='utf-8')
        handles.extend([out, err])
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        proc = subprocess.Popen(cmd_args, cwd=root, stdout=out, stderr=err, creationflags=flags)
        children[name] = proc
        (runtime / (name + '_process.json')).write_text(
            json.dumps(dict(pid=proc.pid, parent_pid=os.getpid(), batch=str(batch), port=a.port), indent=2),
            encoding='utf-8',
        )
        print('Started', name, proc.pid)

    config_path = batch / 'batch_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    target = int(config.get('target_pairs', 500))
    spot_every = int(config.get('spot_audit_every', a.spot_audit_every))

    server = [sys.executable, '-X', 'utf8', str(root / 'work/mcgen_hub.py'), 'serve', '--batch', str(batch), '--port', str(a.port)]
    coordinator = [
        sys.executable, '-X', 'utf8', str(root / 'work/mcgen_coordinator.py'),
        '--batch', str(batch), '--watch', '--target', str(target), '--spot-audit-every', str(spot_every),
    ]
    commands = {'server': server, 'coordinator': coordinator}
    tunnel_bin = root / 'work/tools/cloudflared.exe'
    if tunnel_bin.is_file():
        commands['tunnel'] = [
            str(tunnel_bin), 'tunnel', '--no-autoupdate',
            '--url', f'http://127.0.0.1:{a.port}',
            '--http-host-header', f'127.0.0.1:{a.port}', '--protocol', 'http2',
        ]

    last_origin = None
    finished = False
    try:
        while not (runtime / 'supervisor.stop').exists():
            for name, cmd_args in commands.items():
                if name == 'coordinator' and finished:
                    continue
                old = children.get(name)
                if old is not None and old.poll() is None:
                    continue
                if name == 'coordinator' and old is not None and old.returncode == 0:
                    state = runtime / 'coordinator_status.json'
                    if state.exists() and json.loads(state.read_text(encoding='utf-8')).get('approved', 0) >= target:
                        finished = True
                        continue
                    if (runtime / 'coordinator.stop').exists():
                        continue
                if name == 'tunnel':
                    for suffix in ('stdout', 'stderr'):
                        (runtime / f'tunnel.{suffix}.log').write_text('', encoding='utf-8')
                start(name, cmd_args)

            cap = runtime / 'runtime.json'
            tlog = runtime / 'tunnel.stderr.log'
            if cap.exists() and tlog.exists():
                text = tlog.read_text(encoding='utf-8', errors='replace')
                match = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com', text)
                if match and 'Registered tunnel connection' in text and match[0] != last_origin:
                    try:
                        with urlopen(f'http://127.0.0.1:{a.port}/health', timeout=2) as r:
                            healthy = json.load(r).get('service') == 'mcgen-hub'
                        if healthy:
                            cfg = json.loads(cap.read_text(encoding='utf-8'))
                            cfg.update(
                                public_origin=match[0],
                                public_mcp_url=match[0] + cfg['capability_path'] + '/mcp',
                                tunnel_process=str(runtime / 'tunnel_process.json'),
                                supervisor_pid=os.getpid(),
                            )
                            (runtime / 'endpoint.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
                            last_origin = match[0]
                            print('Private endpoint configuration updated')
                    except (OSError, ValueError):
                        pass
            time.sleep(3)
    finally:
        for proc in children.values():
            if proc.poll() is None:
                proc.terminate()
        print('Supervisor stopped')


if __name__ == '__main__':
    main()
