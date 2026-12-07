"""Stage-specific prompts (v2). Image creation remains a native tool action by a worker."""
from hashlib import sha256

from .prompt_policy import CAPTION_GUIDANCE, HD_STYLE_GUIDANCE, build_hd_prompt


def build_stage_prompt(sample: dict, stage: str) -> str:
    texture = sample['asset_type'] == 'texture'
    name = sample['name_en']
    if stage == 'hd':
        frozen_sha = sample.get('provenance', {}).get('frozen_generation_prompt_sha256')
        if frozen_sha:
            text = sample.get('generation_prompt', '')
            if sha256(text.encode('utf-8')).hexdigest() != frozen_sha:
                raise ValueError('Frozen HD prompt text does not match its SHA256')
            return text
        return build_hd_prompt(sample)

    if stage == 'caption':
        return (
            f'Inspect the actual attached HD PNG of {name} on neutral, white, and black backgrounds plus its alpha mask. '
            'Write factual bilingual annotation_en and annotation_zh describing ONLY what is visible in the HD image: '
            'subject or material type, quantity, main colors, silhouette, orientation, relative placement, '
            'openings, key parts, and visible surface finish. '
            'Aim for concise factual detail (typically 25-65 English words, never padding). '
            'Describe the actual output rather than copying its generation intent. Leave uncertain details unspecified. '
            'Record the exact input HD SHA256. ' + CAPTION_GUIDANCE
        )

    if stage == 'mc':
        content = (
            'Draw one native 16x16 edge-to-edge pixel material tile matching the HD surface, with repeating boundaries if specified.'
            if texture else
            'Draw one native 16x16 RGBA pixel inventory asset matching the HD subject and visible quantity. '
            'Keep its complete silhouette, openings, main colors, orientation and identifying parts.'
        )
        return (
            f'Inspect the exact attached HD PNG of {name}. {content} '
            'Use deliberate integer-grid shapes and readable pixel clusters with a crisp limited palette (3-40 colors). '
            'Preserve asymmetry and viewer-left/right. '
            'Draw an independent MC-domain asset; do not resize, bilinear-blur, quantize or pixelate the HD raster. '
            'Avoid semi-transparent edge fog, antialiasing, captions, contact sheets, or background scenes. '
            'Save the original 16x16 RGBA PNG and record its input HD SHA256.'
        )

    if stage == 'mc_blind_caption':
        return (
            'BLIND MC16 CAPTION ONLY (no HD image shown). Inspect the 4-panel MC16 card '
            '(neutral checker, pure white, pure black, and alpha mask) together with its exact pixel stats. '
            'Write an honest everyday object name (actual_name_en/zh) and concise factual bilingual '
            'mc_annotation_en/zh (12-40 English words, matching Chinese). '
            'Verify pale/cyan outlines on Black BG, dark outlines on White BG, and openings strictly on Alpha. '
            'Never invent hinges, clasps, micro-textures, or enclosed holes unsupported by the alpha mask. '
            + CAPTION_GUIDANCE
        )

    if stage == 'review':
        blind_note = (
            'For mc_to_hd, the MC target is the fixed original 16x16 source whose blind-reviewed MC caption is authoritative: '
            'do NOT invent HD micro-details into mc_annotation_en/zh; if the blind MC caption itself has a factual error, '
            'flag it in notes for MC-only blind re-review instead of copying from HD. '
            if sample.get('mode') == 'mc_to_hd' else
            'Describe the MC target strictly from its own 16x16 visible pixels without copying HD micro-details. '
        )
        return (
            f'Compare the exact HD and MC16 PNGs for {name} across checker, white, black, and alpha views. '
            'Check subject/material identity, quantity, dominant colors, orientation, key structures, and asset_type. '
            'Pass small ornament, texture and smooth-curve refinements as pass_minor. '
            'Use major_mismatch for serious HD quality failures (blocky_hd or unfocused blur), wrong subject or asset type, '
            'important count/direction/palette/opening errors, or large background contamination. '
            'Return decision, style_decision (continuous_hd|blocky_hd|unclear), hd_style_notes, '
            'six boolean checks, concise actual observations, bilingual mc_annotation_en/zh, and exact HD/MC hashes. '
            + blind_note + CAPTION_GUIDANCE + ' ' + HD_STYLE_GUIDANCE
        )

    raise ValueError('Unknown stage: ' + stage)
