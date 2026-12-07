"""End-to-end integration test suite for mcgen_pipeline v2 using synthetic PNG fixtures only."""
from __future__ import annotations

import copy
import json
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw

from .catalog import export_dataset, normalize_records
from .hub import Hub
from .prompt_policy import (
    POLICY_VERSION,
    build_hd_prompt,
    clean_spec,
    validate_bilingual_pair,
    validate_caption,
    validate_hd_mc_independence,
    validate_mc_against_alpha,
    validate_name_caption_consistency,
)
from .quality_gate import (
    alpha_audit,
    grade_canary,
    mc_sprite_audit,
    render_blind_mc_card,
    render_pair_review_card,
)
from .queue import Queue
from .remote_worker import seal_result, split_tasks
from .transport import checkpoint, make_packet, read_packet_tasks, validate_result_archive


def rejected(call, exc_types=(ValueError, PermissionError, FileExistsError)):
    try:
        call()
    except exc_types:
        return
    raise AssertionError('Expected invalid operation to be rejected')


def _make_clean_mc16(path: Path, seed: int = 1) -> Path:
    """Create a clean crisp 16x16 RGBA sword-like pixel icon (solid blade, 5 colors, 0 semi)."""
    im = Image.new('RGBA', (16, 16), (0, 0, 0, 0))
    px = im.load()
    palette = [
        (40, 48, 56, 255),
        (165, 185, 205, 255),
        (215, 232, 245, 255),
        (135, 92, 46, 255),
        (210, 175, 65, 255),
    ]
    # Diagonal blade
    for i in range(4, 14):
        px[i, 15 - i] = palette[2]
        if i + 1 < 16:
            px[i + 1, 15 - i] = palette[1]
        if i - 1 >= 0:
            px[i - 1, 15 - i] = palette[0]
    # Crossguard + handle
    for dx in (-2, -1, 0, 1, 2):
        x, y = 5 + dx, 10 + dx
        if 0 <= x < 16 and 0 <= y < 16:
            px[x, y] = palette[4]
    for k in range(3):
        px[2 + k, 13 - k] = palette[3]
    if seed != 1:
        px[13, 2] = ((seed * 37) % 200 + 30, 120, 180, 255)
    im.save(path)
    return path


def run() -> dict:
    checks: list[str] = []
    with tempfile.TemporaryDirectory(prefix='mcgen_v2_fixture_') as directory:
        p = Path(directory)

        # 1. Sprite quality gate tests (clean pass vs monochrome / blur / semi-fog reject)
        src16 = _make_clean_mc16(p / 'clean_sword_16.png')
        mono16 = p / 'mono_16.png'
        im_mono = Image.new('RGBA', (16, 16), (0, 0, 0, 0))
        ImageDraw.Draw(im_mono).rectangle((3, 3, 12, 12), fill=(20, 20, 20, 255))
        im_mono.save(mono16)

        blur16 = p / 'blur_16.png'
        im_blur = Image.new('RGBA', (16, 16), (0, 0, 0, 0))
        for y in range(2, 14):
            for x in range(2, 14):
                im_blur.putpixel((x, y), ((x * 19) % 255, (y * 23) % 255, ((x + y) * 11) % 255, 255))
        im_blur.save(blur16)

        fog16 = p / 'fog_16.png'
        im_fog = Image.open(src16).convert('RGBA')
        for x in range(1, 13):
            im_fog.putpixel((x, 1), (120, 140, 160, 120))
        im_fog.save(fog16)

        clean_audit = mc_sprite_audit(src16)
        assert clean_audit['passed'] and clean_audit['metrics']['enclosed_hole_count'] == 0
        assert not mc_sprite_audit(mono16)['passed']
        assert not mc_sprite_audit(blur16)['passed']
        assert not mc_sprite_audit(fog16)['passed']
        checks.append('sprite_quality_gate_rejects_monochrome_blur_and_semi_fog')

        # 2. Multi-background 4-panel card rendering (no sky-blue camouflage)
        hd = p / 'synthetic_hd.png'
        Image.new('RGBA', (1024, 1024), (80, 150, 210, 255)).save(hd)
        blind_card = render_blind_mc_card(src16, 'TEST_A', audit=clean_audit)
        assert blind_card.size == (1040, 560)
        pair_card = render_pair_review_card(hd, src16, 'TEST_A', mc_audit=clean_audit, locked_mc_caption='A diagonal silver sword.')
        assert pair_card.size[0] == 1120 and pair_card.size[1] >= 760
        checks.append('multi_background_blind_mc_and_pair_review_cards_rendered')

        # 3. Caption anti-hallucination, meta-leakage, EN/ZH parity, alpha contradiction, name consistency
        rejected(lambda: validate_caption('The MC shows a silver sword with brown grip.', 'mc_annotation_en'))
        rejected(lambda: validate_caption('MC呈现一把银色短剑与棕色握柄。', 'mc_annotation_zh'))
        rejected(lambda: validate_caption('Composed of small square pieces arranged diagonally.', 'mc_annotation_en'))
        rejected(lambda: validate_caption('A pixelated sword icon with crisp edges.', 'mc_annotation_en'))
        # Truthful 14-word MC caption succeeds (no 25-word padding trap!)
        good_mc_en = 'A diagonal silver-gray sword with a golden crossguard and a short brown grip.'
        good_mc_zh = '一把斜向摆放的银灰色长剑，配有金色护手和短棕色握柄。'
        validate_bilingual_pair(good_mc_en, good_mc_zh, role='mc')
        # Missing Chinese core noun fails
        rejected(lambda: validate_bilingual_pair('Turquoise armor leggings with dark outline and straight legs.', '青绿色带深色轮廓的直腿装备部件。', role='mc'))
        # Alpha-hole contradiction fails on solid sword
        rejected(lambda: validate_mc_against_alpha('A gray blade with an oval through-hole in the middle of the metal.', '灰刃中央带贯穿孔。', clean_audit['alpha']))
        # Name vs caption contradiction fails
        rejected(lambda: validate_name_caption_consistency('Empty pale blue glass bottle', '空浅蓝玻璃瓶', 'A clear bottle half-full of bright blue liquid with a cork.', '一只半满蓝色液体的带塞玻璃瓶。'))
        # Near-verbatim HD->MC copy fails
        good_hd_en = (
            'A polished diagonal steel sword pointing toward the upper right with a beveled central ridge, '
            'a flared golden crossguard, and a leather-wrapped brown handle ending in a small rounded pommel.'
        )
        good_hd_zh = '一把斜指向右上方的抛光钢剑，剑身带有清晰的中央脊线，配外展金色护手与棕皮革缠绕剑柄及圆润配重球。'
        validate_hd_mc_independence(good_hd_en, good_mc_en)
        rejected(lambda: validate_hd_mc_independence(good_hd_en, good_hd_en))
        checks.append('v3_caption_validators_block_meta_leak_hole_hallucination_noun_drop_and_copy')

        # 4. Canary calibration engine catches rubber-stamping models (like flash_lite)
        gt = [
            {'id': 'C1', 'expected_severity': 'clean'},
            {'id': 'C2', 'expected_severity': 'clean'},
            {'id': 'M1', 'expected_severity': 'major'},
            {'id': 'M2', 'expected_severity': 'major'},
        ]
        rubber_preds = [{'id': x['id'], 'severity': 'clean'} for x in gt]
        assert not grade_canary(gt, rubber_preds)['calibrated']
        assert grade_canary(gt, rubber_preds)['rubber_stamp_detected']
        good_preds = [
            {'id': 'C1', 'severity': 'clean'},
            {'id': 'C2', 'severity': 'clean'},
            {'id': 'M1', 'severity': 'major'},
            {'id': 'M2', 'severity': 'major'},
        ]
        assert grade_canary(gt, good_preds)['calibrated']
        checks.append('canary_calibration_detects_rubber_stamp_and_approves_calibrated_worker')

        # 5. Full Queue + Transport + Blind-MC Lock Hub + Export + ZIP CRC end-to-end
        def make_sample(sid, mode='mc_to_hd', mc_file=src16):
            base = dict(
                id=sid,
                mode=mode,
                asset_type='item_icon',
                name_en='Silver iron sword',
                name_zh='银色铁剑',
                source_caption_en=good_mc_en,
                source_caption_zh=good_mc_zh,
                hd_object_description_en=good_hd_en,
                hd_object_description_zh=good_hd_zh,
                provenance={'synthetic_fixture': True, 'prompt_policy_version': POLICY_VERSION, 'blind_mc_verified': True},
            )
            if mode == 'mc_to_hd':
                base['source_mc'] = str(mc_file)
            base['generation_prompt'] = build_hd_prompt(base)
            return base

        batch_dir = p / 'batch_v2'
        q = Queue(batch_dir / 'queue.sqlite3')
        # Sprite gate rejects monochrome stencil at ingest!
        rejected(lambda: q.add_samples([make_sample('BAD_MONO', mc_file=mono16)], enforce_sprite_gate=True))
        assert q.add_samples([make_sample('TEST_A')], enforce_sprite_gate=True)['added'] == 1
        assert q.add_samples([make_sample('TEST_A')], enforce_sprite_gate=True)['duplicates'] == 1
        rejected(lambda: q.add_samples([{**make_sample('TEST_A'), 'name_en': 'changed'}]))

        task = q.claim('hd', 'worker_hd', 1)[0]
        packet = p / 'packet.zip'
        make_packet([task], packet, 'rebuild')
        resolved = read_packet_tasks(packet, p / 'remote')[0]
        result = seal_result(resolved, hd)
        archives = checkpoint([result], p / 'checkpoints', 'MCGEN_V2_FIXTURE', max_items=25)
        imported = validate_result_archive(archives[0], p / 'imports')[0]
        assert q.complete(imported)['status'] == 'done'
        assert q.complete(validate_result_archive(archives[0], p / 'imports')[0])['idempotent']
        assert Path(imported['output']['path']).read_bytes() == hd.read_bytes()
        checks.append('mc16_to_r16_packet_native1024_checkpoint_idempotent_import')

        # Hub Blind-MC lock test: reviewer omits mc_annotation_en/zh and Hub inherits blind-verified caption!
        hub = Hub(batch_dir, batch_dir / 'hub_runtime')
        hub.set_paused(False)
        hub.set_setting('require_canary_calibration', True)
        # Uncalibrated owner blocked!
        rejected(lambda: hub.claim('reviewer_a', stage='pair_review', limit=1, capabilities=['image_view'], batch_id=hub.batch_id))
        hub.record_calibration('reviewer_a', grade_canary(gt, good_preds))
        claimed_hub = hub.claim('reviewer_a', stage='pair_review', limit=1, capabilities=['image_view'], batch_id=hub.batch_id)
        assert claimed_hub['count'] == 1
        t_pub = claimed_hub['tasks'][0]
        assert 'locked_blind_mc_caption' in t_pub
        hub.require_printed_visual_id('reviewer_a', t_pub['task_id'], t_pub['claim_token'])
        sub = hub.submit_observation(
            'reviewer_a',
            t_pub['task_id'],
            t_pub['claim_token'],
            {
                'sample_id': 'TEST_A',
                'observed_visual_id': 'TEST_A',
                'hd_sha256': t_pub['inputs']['hd']['sha256'],
                'mc_sha256': t_pub['inputs']['mc']['sha256'],
                'annotation_en': good_hd_en,
                'annotation_zh': good_hd_zh,
                # mc_annotation_en/zh intentionally omitted -> inherited from blind source!
                'decision': 'pass_minor',
                'style_decision': 'continuous_hd',
                'hd_style_notes': 'Outer blade edges are continuous smooth diagonals without stair-stepped raster terraces.',
                'checks': {k: True for k in ('identity', 'quantity', 'main_palette', 'orientation', 'key_structure', 'asset_type')},
                'notes': 'HD matches blind-verified MC16 structure.',
            },
        )
        assert hub.accept_inbox(sub['submission_id'])['status'] == 'accepted'
        checks.append('hub_canary_gate_and_blind_mc_lock_inheritance')

        # Release export + ZIP CRC + Python 3.10+ text export
        report = export_dataset(q.export_samples(), p / 'release', enforce_sprite_gate=True)
        assert report['accepted'] == 1 and report['zip_crc_verified']
        pairs = [json.loads(s) for s in (p / 'release/metadata/pairs.jsonl').read_text(encoding='utf-8').splitlines()]
        assert pairs[0]['mc_annotation_basis'] == 'blind_mc16_verified'
        assert (p / 'release/annotations/fine_captions.jsonl').is_file()
        checks.append('export_dataset_v2_python310_safe_and_zip_crc_verified')

        # Concurrent claims + refusal + expiry/reconcile + normalize
        q.add_samples([make_sample('TEST_REFUSED', mode='hd_to_mc')])
        refused = q.claim('hd', 'refuse_worker', 1)[0]
        q.complete(seal_result(refused, refused=True, refusal_reason='Synthetic refusal'))
        rejected(lambda: q.retry(refused['task_id'], 'never retry refusal'))
        q.retire('TEST_REFUSED', 'Retired after refusal')

        q.add_samples([make_sample('TEST_STALE', mode='hd_to_mc')])
        stale = q.claim('hd', 'stale_worker', 1, lease_seconds=0.001)[0]
        time.sleep(0.01)
        assert q.expire()['needs_reconcile'] == 1
        assert not q.claim('hd', 'no_dup', 1)
        q.reconcile(stale['task_id'], 'release', 'Worker stopped')
        rejected(lambda: q.complete(seal_result(stale, hd)))

        concurrent = Queue(p / 'concurrent.sqlite')
        concurrent.add_samples([make_sample(f'C{i}', mode='hd_to_mc') for i in range(16)])
        with ThreadPoolExecutor(max_workers=4) as pool:
            groups = list(pool.map(lambda n: Queue(p / 'concurrent.sqlite').claim('hd', f'lane{n}', 4), range(4)))
        ids = [x['task_id'] for g in groups for x in g]
        assert len(ids) == len(set(ids)) == 16
        shards = split_tasks([x for g in groups for x in g], 4)
        assert sorted(x['task_id'] for g in shards for x in g) == sorted(ids)

        f = p / 'canonical.jsonl'
        f.write_text(json.dumps(make_sample('NORMALIZE'), ensure_ascii=False) + '\n', encoding='utf-8')
        assert normalize_records(f)[0]['id'] == 'NORMALIZE'
        checks.append('refusal_expiry_concurrency_and_normalize_verified')

    return {
        'passed': True,
        'version': '2.0.0',
        'checks': checks,
        'fixture_only': True,
        'model_calls': 0,
    }


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
