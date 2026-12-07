"""Offline, hash-bound native PNG packet transport (v2, strict MC16 + r16 default)."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path, PurePosixPath
from PIL import Image, ImageFilter

MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_OUTPUT_BYTES = 32 * 1024 * 1024
DEFAULT_CHECKPOINT_MAX_BYTES = 18 * 1024 * 1024  # 18 MiB safe default for chat attachments (hard ceiling 32 MiB)
DEFAULT_REFERENCE_RADIUS = 16


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def _png(data: bytes, expected=None) -> dict:
    if len(data) > MAX_OUTPUT_BYTES:
        raise ValueError('PNG exceeds 32 MiB')
    with Image.open(io.BytesIO(data)) as im:
        if im.format != 'PNG':
            raise ValueError('Native output must be PNG')
        if im.width * im.height > 16777216:
            raise ValueError('Image dimensions too large')
        im.load()
        if expected and (im.size != expected or im.mode != 'RGBA'):
            raise ValueError(f'Expected RGBA {expected}, got {im.mode} {im.size}')
        return dict(
            sha256=_sha(data),
            rgba_sha256=_sha(im.convert('RGBA').tobytes()),
            width=im.width,
            height=im.height,
            mode=im.mode,
        )


def _native_png(data: bytes, stage: str, asset_type: str = 'item_icon') -> dict:
    info = _png(data)
    modes = ('RGB', 'RGBA') if asset_type == 'texture' else ('RGBA',)
    if info['mode'] not in modes:
        raise ValueError(f'Expected native {modes}, got {info["mode"]}')
    w, h = info['width'], info['height']
    if stage == 'hd' and (w != h or w < 1024):
        raise ValueError('Native HD must be square and at least 1024 pixels')
    if stage == 'mc' and (w, h) != (16, 16):
        raise ValueError('Native MC must be exactly 16x16')
    return info


def _reference_recipe(radius: int) -> str:
    if isinstance(radius, bool) or not isinstance(radius, int) or not 1 <= radius <= 256:
        raise ValueError('Reference radius must be integer canvas pixels in 1..256')
    return f'NN896-margin64-premultiplied-Gaussian{radius}-RGBA1024'


def _reference_radius(meta: dict) -> int:
    recipe = meta.get('recipe', '')
    match = re.fullmatch(r'NN896-margin64-premultiplied-Gaussian([0-9]+)-RGBA1024', recipe)
    if not match:
        raise ValueError('Unknown reference recipe')
    radius = int(match.group(1))
    _reference_recipe(radius)
    if 'radius' in meta and (type(meta['radius']) is not int or meta['radius'] != radius):
        raise ValueError('Reference radius/recipe mismatch')
    return radius


def _sample_reference_radius(sample: dict) -> int:
    radius = sample.get('provenance', {}).get('reference_blur_radius', DEFAULT_REFERENCE_RADIUS)
    _reference_recipe(radius)
    return radius


def _reference(data: bytes, radius: int = DEFAULT_REFERENCE_RADIUS) -> bytes:
    _reference_recipe(radius)
    with Image.open(io.BytesIO(data)) as im:
        rgba = im.convert('RGBA')
        if rgba.size == (32, 32):
            native = rgba.resize((16, 16), Image.Resampling.NEAREST)
            if native.resize((32, 32), Image.Resampling.NEAREST).tobytes() != rgba.tobytes():
                raise ValueError('Legacy 32x32 MC must be an exact nearest-neighbor 2x16 copy')
            rgba = native
        elif rgba.size != (16, 16):
            raise ValueError('Original MC input must be native 16x16')
        enlarged = rgba.resize((896, 896), Image.Resampling.NEAREST)
    canvas = Image.new('RGBA', (1024, 1024))
    canvas.paste(enlarged, (64, 64))
    channels = [c.filter(ImageFilter.GaussianBlur(radius)) for c in canvas.convert('RGBa').split()]
    result = Image.merge('RGBa', channels).convert('RGBA')
    out = io.BytesIO()
    result.save(out, format='PNG')
    return out.getvalue()


def _safe(name: str) -> str:
    p = PurePosixPath(name)
    if not name or '\\' in name or p.is_absolute() or any(x in ('..', '.') for x in p.parts) or ':' in name:
        raise ValueError(f'Unsafe archive path: {name}')
    return name


def _read_zip(path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate ZIP member')
        if sum(i.file_size for i in z.infolist()) > MAX_ARCHIVE_BYTES:
            raise ValueError('Archive exceeds expanded size limit')
        for i in z.infolist():
            _safe(i.filename)
            if (i.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Symlink member prohibited')
        files = {n: z.read(n) for n in names}
    manifest = json.loads(files['transport_manifest.json'])
    expected = manifest['files']
    if set(files) - {'transport_manifest.json'} != set(expected):
        raise ValueError('Manifest member mismatch')
    for name, digest in expected.items():
        if _sha(files[name]) != digest:
            raise ValueError(f'Hash mismatch: {name}')
    return files


def _zip(files: dict[str, bytes], path) -> Path:
    files = dict(files)
    files['transport_manifest.json'] = _json({'version': 1, 'files': {n: _sha(b) for n, b in files.items()}})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as raw:
        with zipfile.ZipFile(raw, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for name, data in sorted(files.items()):
                z.writestr(name, data)
    return path


def _input_files(task: dict, files: dict[str, bytes]) -> None:
    for name, meta in task.get('inputs', {}).items():
        data = Path(meta['path']).read_bytes()
        info = _png(data)
        if meta.get('sha256') and meta['sha256'] != info['sha256']:
            raise ValueError('Input file changed')
        if meta.get('rgba_sha256') and meta['rgba_sha256'] != info['rgba_sha256']:
            raise ValueError('Input RGBA changed')
        member = 'inputs/' + info['sha256'] + '.png'
        files[member] = data
        meta.update(info)
        meta['path'] = member


def make_packet(tasks, destination, reference_mode='pixels'):
    if reference_mode not in ('pixels', 'rebuild'):
        raise ValueError('reference_mode must be pixels or rebuild')
    tasks = copy.deepcopy(tasks)
    files = {}
    seen = set()
    controls = []
    if not tasks:
        raise ValueError('Cannot make an empty task packet')
    for task in tasks:
        if task['task_id'] in seen:
            raise ValueError('Duplicate task ID')
        seen.add(task['task_id'])
        prompt = task['generation_prompt']
        digest = _sha(prompt.encode('utf-8'))
        if task.get('prompt_sha256', digest) != digest:
            raise ValueError('Prompt digest mismatch')
        task['prompt_sha256'] = digest
        if task['stage'] == 'hd' and task['sample']['mode'] == 'mc_to_hd':
            source = Path(task['inputs']['source_mc']['path']).read_bytes()
            radius = _reference_radius(task['inputs']['reference']) if 'reference' in task['inputs'] else _sample_reference_radius(task['sample'])
            ref = _reference(source, radius)
            info = _png(ref, (1024, 1024))
            if reference_mode == 'pixels':
                member = 'inputs/' + info['sha256'] + '.png'
                files[member] = ref
            else:
                member = 'derived/references/' + info['rgba_sha256'] + '.png'
                if len(controls) < 3:
                    control = 'controls/' + info['sha256'] + '.png'
                    files[control] = ref
                    controls.append({'path': control, **info})
            task['inputs']['reference'] = {
                **info,
                'path': member,
                'recipe': _reference_recipe(radius),
                'radius': radius,
                'expected_rgba_sha256': info['rgba_sha256'],
                'derived': reference_mode == 'rebuild',
            }
        reference = task['inputs'].pop('reference', None) if task['stage'] == 'hd' and task['sample']['mode'] == 'mc_to_hd' else None
        _input_files(task, files)
        if reference:
            task['inputs']['reference'] = reference
    files['tasks.jsonl'] = b'\n'.join(_json(t) for t in tasks) + b'\n'
    files['packet_manifest.json'] = _json({'version': 2, 'task_count': len(tasks), 'reference_mode': reference_mode, 'reference_controls': controls})
    files['remote_worker.py'] = Path(__file__).with_name('remote_worker.py').read_bytes()
    files['transport.py'] = Path(__file__).read_bytes()
    files['instructions.md'] = Path(__file__).with_name('templates').joinpath('worker.md').read_bytes()
    path = _zip(files, destination)
    return {'path': str(path.resolve()), 'sha256': _sha(path.read_bytes()), 'task_count': len(tasks)}


def _extract(files: dict[str, bytes], destination) -> Path:
    destination = Path(destination)
    if destination.exists():
        actual = {p.relative_to(destination).as_posix() for p in destination.rglob('*') if p.is_file()}
        if actual != set(files) or any((destination / n).is_symlink() or (destination / n).read_bytes() != data for n, data in files.items()):
            raise FileExistsError(f'Immutable destination has different contents: {destination}')
        return destination.resolve()
    destination.mkdir(parents=True)
    for name, data in files.items():
        p = destination / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return destination.resolve()


def read_packet_tasks(packet, extract_to):
    files = _read_zip(packet)
    tasks = [json.loads(s) for s in files['tasks.jsonl'].splitlines() if s]
    manifest = json.loads(files['packet_manifest.json'])
    rebuild = manifest.get('reference_mode') == 'rebuild'
    control_pixels = set()
    for control in manifest.get('reference_controls', []):
        data = files[_safe(control['path'])]
        info = _png(data, (1024, 1024))
        if any(info[k] != control[k] for k in info):
            raise ValueError('Reference control mismatch')
        control_pixels.add(info['rgba_sha256'])
    rebuilt_pixels = set()
    seen = set()
    for task in tasks:
        if task['task_id'] in seen:
            raise ValueError('Duplicate task ID')
        seen.add(task['task_id'])
        if _sha(task['generation_prompt'].encode('utf-8')) != task['prompt_sha256']:
            raise ValueError('Prompt changed')
        if task.get('inputs', {}).get('reference'):
            _reference_radius(task['inputs']['reference'])
        if rebuild and task.get('inputs', {}).get('reference', {}).get('derived'):
            reference = task['inputs']['reference']
            radius = _reference_radius(reference)
            source = task['inputs']['source_mc']
            source_bytes = files[_safe(source['path'])]
            if _sha(source_bytes) != source['sha256']:
                raise ValueError('Source MC binding mismatch')
            actual = _reference(source_bytes, radius)
            info = _png(actual, (1024, 1024))
            expected = reference.get('expected_rgba_sha256', reference['rgba_sha256'])
            if info['rgba_sha256'] != expected or reference['rgba_sha256'] != expected:
                raise ValueError('Rebuilt reference pixels differ from packet expectation')
            member = _safe(reference['path'])
            if not member.startswith('derived/references/'):
                raise ValueError('Unsafe derived reference location')
            files[member] = actual
            reference.update(info)
            rebuilt_pixels.add(info['rgba_sha256'])
        for meta in task.get('inputs', {}).values():
            data = files[_safe(meta['path'])]
            if _sha(data) != meta['sha256'] or _png(data)['rgba_sha256'] != meta['rgba_sha256']:
                raise ValueError('Input binding mismatch')
    if rebuild and not control_pixels.issubset(rebuilt_pixels):
        raise ValueError('Reference control has no matching reconstructed source')
    root = _extract(files, extract_to)
    for task in tasks:
        for meta in task.get('inputs', {}).values():
            meta['path'] = str(root / meta['path'])
    return tasks


def _prepare_record(record):
    r = copy.deepcopy(record)
    files = {}
    output = r.get('output', {})
    inputs = r.get('_transport', {}).get('inputs', r.get('inputs', {}))
    binding = output.get('input_sha256', {})
    for name, meta in inputs.items():
        data = Path(meta['path']).read_bytes()
        info = _png(data)
        if info['sha256'] != meta['sha256'] or binding.get(name) != info['sha256']:
            raise ValueError('Result input binding mismatch')
        member = 'inputs/' + info['sha256'] + '.png'
        files[member] = data
        meta.update(info)
        meta['path'] = member
    r['_transport'] = {
        'inputs': inputs,
        'prompt_sha256': r.get('prompt_sha256', r.get('_transport', {}).get('prompt_sha256')),
        'mode': r.get('_transport', {}).get('mode'),
        'asset_type': r.get('_transport', {}).get('asset_type', 'item_icon'),
    }
    if output.get('path'):
        data = Path(output['path']).read_bytes()
        info = _native_png(data, r['stage'], r['_transport']['asset_type'])
        if output.get('sha256', info['sha256']) != info['sha256']:
            raise ValueError('Output changed')
        member = 'outputs/' + info['sha256'] + '.png'
        files[member] = data
        output.update(info)
        output['path'] = member
    elif r.get('status') != 'refused' and r['stage'] in ('hd', 'mc'):
        raise ValueError('Missing native PNG output')
    return r, files


def checkpoint(records, output_dir, prefix, max_items=25, max_bytes=DEFAULT_CHECKPOINT_MAX_BYTES):
    if not 1 <= max_items <= 25 or not 1 <= max_bytes <= 33554432:
        raise ValueError('Checkpoint limits are at most 25 images / 32 MiB')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', prefix):
        raise ValueError('Unsafe checkpoint prefix')
    paths = []
    batch = []
    files = {}
    seen = set()

    def flush():
        if not batch:
            return
        payload = dict(files)
        payload['results.jsonl'] = b'\n'.join(_json(r) for r in batch) + b'\n'
        digest = _sha(payload['results.jsonl'])[:20]
        paths.append(_zip(payload, Path(output_dir) / f'{prefix}-{digest}.zip'))

    for record in records:
        if record['task_id'] in seen:
            raise ValueError('Duplicate result task ID')
        seen.add(record['task_id'])
        r, new = _prepare_record(record)
        candidate = {**files, **new}
        size = sum(map(len, candidate.values())) + sum(len(_json(x)) + 1 for x in batch + [r]) + 4096 + 1024 * len(candidate)
        if batch and (len(batch) >= max_items or size > max_bytes):
            flush()
            batch = []
            files = {}
        size = sum(map(len, new.values())) + len(_json(r)) + 1 + 4096 + 1024 * len(new)
        if size > max_bytes:
            raise ValueError('Single result exceeds checkpoint byte limit')
        batch.append(r)
        files.update(new)
    flush()
    return paths


def validate_result_archive(archive, destination):
    files = _read_zip(archive)
    records = [json.loads(s) for s in files['results.jsonl'].splitlines() if s]
    seen = set()
    for r in records:
        if r['task_id'] in seen:
            raise ValueError('Duplicate result task ID')
        seen.add(r['task_id'])
        out = r.get('output', {})
        inputs = r.get('_transport', {}).get('inputs', {})
        bindings = out.get('input_sha256', {})
        if r.get('_transport', {}).get('mode') == 'mc_to_hd' and r['stage'] == 'hd' and 'reference' not in inputs:
            raise ValueError('Missing actual prepared reference')
        if 'reference' in inputs and 'source_mc' in inputs:
            actual = files[_safe(inputs['reference']['path'])]
            expected = _reference(files[_safe(inputs['source_mc']['path'])], _reference_radius(inputs['reference']))
            if _png(actual)['rgba_sha256'] != _png(expected)['rgba_sha256']:
                raise ValueError('Prepared reference does not match original MC')
        if set(bindings) != set(inputs):
            raise ValueError('Missing actual input reference files')
        for name, meta in inputs.items():
            data = files[_safe(meta['path'])]
            info = _png(data)
            if bindings[name] != info['sha256'] or meta['sha256'] != info['sha256'] or meta.get('rgba_sha256') != info['rgba_sha256']:
                raise ValueError('Actual reference hash/RGBA mismatch')
        if out.get('path'):
            data = files[_safe(out['path'])]
            info = _native_png(data, r['stage'], r.get('_transport', {}).get('asset_type', 'item_icon'))
            if any(out.get(k) != v for k, v in info.items()):
                raise ValueError('Native output metadata mismatch')
        elif r.get('status') != 'refused' and r['stage'] in ('hd', 'mc'):
            raise ValueError('Missing native output')
    version = 'result-' + _sha(Path(archive).read_bytes())[:24]
    root = _extract(files, Path(destination) / version)
    for r in records:
        if r.get('output', {}).get('path'):
            r['output']['path'] = str(root / r['output']['path'])
        for meta in r.get('_transport', {}).get('inputs', {}).values():
            meta['path'] = str(root / meta['path'])
        reference = r.get('_transport', {}).get('inputs', {}).get('reference')
        if reference:
            r['output']['reference'] = copy.deepcopy(reference)
    return records
