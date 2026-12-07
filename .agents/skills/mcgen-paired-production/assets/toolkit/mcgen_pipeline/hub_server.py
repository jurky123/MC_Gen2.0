"""Capability-scoped MCP/HTTP adapter (v2). Queue mutation stays in Hub and root CLI.

Key v2 upgrades:
- Replaces single sky-blue (95,178,221) preview background with 4-panel multi-bg cards
  (neutral gray checkerboard + pure white + pure black + alpha mask).
- Delivers full deterministic mc_sprite_audit + alpha_audit alongside every visual card.
- Displays read-only locked blind-MC caption banner on mc_to_hd pair reviews.
"""
from __future__ import annotations

import base64
import io
import json
import time
from PIL import Image
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations
from starlette.responses import JSONResponse, Response

from .quality_gate import alpha_audit, mc_sprite_audit, render_blind_mc_card, render_pair_review_card

MAX_BODY = 32 * 1024 * 1024


def _invoke(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (ValueError, PermissionError) as exc:
        raise ToolError(str(exc)) from None


def _annotations(readonly=False, idempotent=False):
    return ToolAnnotations(
        readOnlyHint=readonly,
        destructiveHint=False,
        idempotentHint=idempotent,
        openWorldHint=False,
    )


def build_app(hub, capability_path):
    """Build stateless JSON Streamable HTTP; secret path is never logged here."""
    if not capability_path.startswith('/') or len(capability_path) < 33 or '/' in capability_path[1:]:
        raise ValueError('Expected one unguessable capability path segment')
    server = MCPServer(
        'MCGEN Shared Production v2',
        log_level='WARNING',
        instructions=(
            'Use a stable unique owner. Claim only tasks you can perform, then call get_task_images. '
            'Cards show Neutral Checker, Pure White, Pure Black, and Alpha masks (white=opaque, black=clear). '
            'Verify pale/cyan items on Black BG, dark items on White BG, and openings strictly on Alpha/mc_sprite_audit. '
            'Return truthful bilingual object-only descriptions (no meta-framing like "The MC shows", no pixel/raster terms, no padding). '
            'Submit one observation per task; submission enters operator inbox and is not final approval. '
            'Always read status first and bind claim_tasks batch_id explicitly.'
        ),
    )

    def remote_owner(owner):
        if owner.removeprefix('hub:').startswith(('style-fix-local-', 'source-refresh-local-', 'local-')):
            raise ToolError('This owner belongs to a local worker. Use your assigned remote owner.')

    @server.tool(annotations=_annotations(True, True))
    def status() -> dict:
        """Read queue counts and pause state. Does not claim or modify tasks."""
        return hub.status()

    @server.tool(annotations=_annotations())
    def claim_tasks(
        owner: str,
        stage: str = 'pair_review',
        limit: int = 3,
        capabilities: list[str] | None = None,
        mode: str | None = None,
        batch_id: str | None = None,
    ) -> dict:
        """Atomically claim disjoint tasks for this stable owner; paused hub returns no NEW work."""
        if not 1 <= limit <= 6:
            raise ValueError('Claim limit must be 1 through 6')
        remote_owner(owner)
        _invoke(hub.check_batch, batch_id, required=True)
        result = _invoke(hub.claim, owner, stage=stage, limit=limit, capabilities=capabilities, mode=mode, batch_id=batch_id)
        if stage in ('pair_review', 'remediation_review') and not result['count'] and result['pending_acceptance']:
            for _ in range(8):
                time.sleep(1)
                result = _invoke(hub.claim, owner, stage=stage, limit=limit, capabilities=capabilities, mode=mode, batch_id=batch_id)
                if result['count'] or not result['pending_acceptance']:
                    break
        return result

    @server.tool(annotations=_annotations(True, True))
    def get_task(owner: str, task_id: str, claim_token: str, batch_id: str | None = None) -> dict:
        """Read one task bound to its exact owner and claim token, without filesystem access."""
        remote_owner(owner)
        _invoke(hub.check_batch, batch_id)
        return _invoke(hub.get_task, owner, task_id, claim_token)

    @server.tool(annotations=_annotations(True, True), structured_output=False)
    def get_task_images(
        owner: str,
        task_id: str,
        claim_token: str,
        include_alpha: bool = True,
        batch_id: str | None = None,
    ) -> CallToolResult:
        """Serve bound multi-background PNG inspection cards with exact file hashes and pixel/alpha audits."""
        remote_owner(owner)
        _invoke(hub.check_batch, batch_id)
        metadata = _invoke(hub.get_task_images, owner, task_id, claim_token)
        content = [TextContent(text=json.dumps(metadata, ensure_ascii=False))]
        task = _invoke(hub.get_task, owner, task_id, claim_token)

        if task['stage'] == 'source_review':
            hub.require_printed_visual_id(owner, task_id, claim_token)
            raw = hub.read_file(owner, task_id, claim_token, 'source_mc')
            audit = mc_sprite_audit(raw['data'])
            card = render_blind_mc_card(
                raw['data'],
                task['candidate_id'],
                mc_sha256=raw['native_sha256'],
                audit=audit,
                subtitle=f'BATCH: {hub.batch_id} | BLIND MC16 SOURCE REVIEW (NO HD)',
            )
            stream = io.BytesIO()
            card.save(stream, format='PNG')
            content.append(TextContent(text=json.dumps({
                'batch_id': hub.batch_id,
                'candidate_id': task['candidate_id'],
                'source_sha256': raw['native_sha256'],
                'display': '4-panel blind MC16 card (neutral checker, white, black, alpha); native bytes unchanged',
                'mc_sprite_audit': audit,
                'alpha_audit': audit['alpha'],
                'instructions': task['instructions'],
            }, ensure_ascii=False)))
            content.append(ImageContent(data=base64.b64encode(stream.getvalue()).decode(), mime_type='image/png'))
            return CallToolResult(content=content)

        keys = {a['asset_key'] for a in metadata['assets']}
        if {'hd', 'mc'}.issubset(keys) and 'reference' not in keys:
            hub.require_printed_visual_id(owner, task_id, claim_token)
            raw_hd = hub.read_file(owner, task_id, claim_token, 'hd')
            raw_mc = hub.read_file(owner, task_id, claim_token, 'mc')
            audit = mc_sprite_audit(raw_mc['data'], asset_type=task.get('sample', {}).get('asset_type', 'item_icon'))
            locked_mc = task.get('locked_blind_mc_caption', {}).get('en', '')
            card = render_pair_review_card(
                raw_hd['data'],
                raw_mc['data'],
                task['sample_id'],
                hd_sha256=raw_hd['native_sha256'],
                mc_sha256=raw_mc['native_sha256'],
                mc_audit=audit,
                locked_mc_caption=locked_mc,
            )
            stream = io.BytesIO()
            card.save(stream, format='PNG')
            content.append(TextContent(text=json.dumps({
                'sample_id': task['sample_id'],
                'hd_sha256': raw_hd['native_sha256'],
                'mc_sha256': raw_mc['native_sha256'],
                'mc_sprite_audit': audit,
                'mc_alpha_audit': audit['alpha'],
                'locked_blind_mc_caption': task.get('locked_blind_mc_caption'),
                'instructions': (
                    'Read printed VISUAL ID and return observed_visual_id. '
                    'Inspect checker/white/black/alpha panels. Never copy HD micro-details into MC captions.'
                ),
            }, ensure_ascii=False)))
            content.append(ImageContent(data=base64.b64encode(stream.getvalue()).decode(), mime_type='image/png'))
            return CallToolResult(content=content)

        served = set()
        for asset in metadata['assets']:
            key = asset['asset_key']
            if key.endswith('_preview') or asset['sha256'] in served:
                continue
            served.add(asset['sha256'])
            data = hub.read_file(owner, task_id, claim_token, key)['data']
            with Image.open(io.BytesIO(data)) as image:
                rgba = image.convert('RGBA')
                native_size = list(image.size)
                if native_size == [16, 16]:
                    display = rgba.resize((256, 256), Image.Resampling.NEAREST)
                    stream = io.BytesIO()
                    display.save(stream, format='PNG')
                    shown = stream.getvalue()
                else:
                    shown = data
                content.append(TextContent(text=json.dumps({
                    'asset_key': key,
                    'source_sha256': asset['sha256'],
                    'native_size': native_size,
                    'display': 'nearest256 display only; final MC remains native16' if native_size == [16, 16] else 'native PNG bytes',
                    'hash_evidence': 'Server verified original file bytes; model observes returned image',
                }, ensure_ascii=False)))
                content.append(ImageContent(data=base64.b64encode(shown).decode(), mime_type='image/png'))
                if include_alpha:
                    alpha = rgba.getchannel('A')
                    if native_size == [16, 16]:
                        alpha = alpha.resize((256, 256), Image.Resampling.NEAREST)
                    stream = io.BytesIO()
                    alpha.save(stream, format='PNG')
                    content.append(TextContent(text=f'{key} alpha guide only: white = opaque, black = transparent, gray = partial alpha.'))
                    content.append(ImageContent(data=base64.b64encode(stream.getvalue()).decode(), mime_type='image/png'))
        return CallToolResult(content=content)

    @server.tool(annotations=_annotations(False, True))
    def submit_observations(
        owner: str,
        task_id: str,
        claim_token: str,
        observation: dict,
        batch_id: str | None = None,
    ) -> dict:
        """Submit ONE bound visual observation to operator inbox (not final approval)."""
        remote_owner(owner)
        _invoke(hub.check_batch, batch_id)
        return _invoke(hub.submit_observation, owner, task_id, claim_token, observation)

    @server.tool(annotations=_annotations(False, True))
    def submit_refused(owner: str, task_id: str, claim_token: str, reason: str, batch_id: str | None = None) -> dict:
        """Record a generation tool's explicit refusal without rewriting or retrying its subject."""
        _invoke(hub.check_batch, batch_id)
        return _invoke(hub.submit_refused, owner, task_id, claim_token, reason)

    @server.tool(annotations=_annotations(False, True))
    def submit_native(owner: str, task_id: str, claim_token: str, png_base64: str, batch_id: str | None = None) -> dict:
        """Upload a claimed generator's original PNG bytes."""
        _invoke(hub.check_batch, batch_id)
        if len(png_base64) > MAX_BODY:
            raise ValueError('Upload exceeds request budget')
        data = base64.b64decode(png_base64, validate=True)
        return _invoke(hub.submit_native, owner, task_id, claim_token, data)

    @server.custom_route('/health', methods=['GET'])
    async def health(request):
        return JSONResponse({'service': 'mcgen-hub', 'version': 2, 'ok': True, 'batch_id': hub.batch_id})

    @server.custom_route(capability_path + '/data/status', methods=['GET'])
    async def http_status(request):
        return JSONResponse(hub.status())

    def bound(request):
        return request.query_params['owner'], request.path_params['task_id'], request.query_params['claim_token']

    @server.custom_route(capability_path + '/data/tasks/{task_id}', methods=['GET'])
    async def http_task(request):
        try:
            return JSONResponse(hub.get_task(*bound(request)))
        except (ValueError, KeyError, PermissionError):
            return JSONResponse({'batch_id': hub.batch_id, 'error': 'Invalid task binding'}, status_code=403)

    @server.custom_route(capability_path + '/data/images/{task_id}/{asset_key}', methods=['GET'])
    async def http_image(request):
        try:
            asset = hub.read_file(*bound(request), request.path_params['asset_key'])
            return Response(asset['data'], media_type='image/png', headers={
                'X-Source-SHA256': asset.get('native_sha256', asset['sha256']),
                'X-Content-SHA256': asset['sha256'],
                'X-Batch-ID': hub.batch_id,
                'Cache-Control': 'no-store',
            })
        except (ValueError, KeyError, PermissionError):
            return JSONResponse({'batch_id': hub.batch_id, 'error': 'Invalid image binding'}, status_code=403)

    @server.custom_route(capability_path + '/data/upload/{task_id}', methods=['POST'])
    async def http_upload(request):
        try:
            hub.get_task(*bound(request))
            data = bytearray()
            async for part in request.stream():
                data.extend(part)
                if len(data) > MAX_BODY:
                    return JSONResponse({'batch_id': hub.batch_id, 'error': 'Upload too large'}, status_code=413)
            return JSONResponse(hub.submit_native(*bound(request), bytes(data)))
        except (ValueError, KeyError, PermissionError):
            return JSONResponse({'batch_id': hub.batch_id, 'error': 'Invalid native PNG or task binding'}, status_code=403)

    return server.streamable_http_app(
        streamable_http_path=capability_path + '/mcp',
        json_response=True,
        stateless_http=True,
        max_request_body_size=MAX_BODY,
        host='127.0.0.1',
    )
