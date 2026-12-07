"""Object-only captions, anti-hallucination validators, and independent continuous-HD intent.

Policy v3 upgrades over v2:
- Blocks meta-framing leakage ("The MC shows...", "MC呈现...", "small square pieces").
- Drops the artificial 25-word MC padding floor (allows truthful 10-45 word MC captions).
- Enforces EN/ZH CJK parity and core noun alignment.
- Enforces deterministic alpha-hole contradiction checks against mc_alpha_audit.
- Enforces name-vs-caption polarity contradiction checks and HD->MC copy-leak detection.
"""
from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path
from typing import Any

POLICY_VERSION = 'continuous-object-v3'
CONTINUOUS_POLICY_VERSIONS = (
    'continuous-object-v1',
    'continuous-object-v2',
    'continuous-object-v3',
)

# Minimum truthful lengths (no artificial padding trap!)
MIN_MC_EN_WORDS = 10
MIN_HD_EN_WORDS = 20
MIN_MC_ZH_CJK = 10
MIN_HD_ZH_CJK = 18

HD_STYLE_GUIDANCE = (
    'Inspect native HD at full size and compare its alpha silhouette with nearest-neighbor MC. '
    'Examine outer edges, major openings and internal part boundaries. Repetitive coarse, similarly '
    'sized horizontal and vertical terraces along intended diagonals or curves are blocky_hd, '
    'even with smooth shading or antialiased step edges. Preserve deliberate facets, square parts '
    'and physical tiers. A single corner or minor roughness is not a major defect. '
    'Identify the inspected part and visible evidence in hd_style_notes, outside captions.'
)

CAPTION_GUIDANCE = (
    'Describe only the actual visible object: count, shape, orientation, relative placement, '
    'main colors, parts, physical structure, and true openings versus solid material. '
    'Use plain object language in both domains. Never use meta-framing ("The MC shows", "MC呈现", '
    '"The image depicts") and never describe raster cells, pixel blocks, small square pieces, '
    'voxel, mosaic, or Minecraft rendering style. '
    'A genuinely square component or tiered physical part remains square or tiered; do not round it. '
    'Keep MC captions concise and truthful (typically 12-40 English words); NEVER pad words or '
    'invent unseen micro-textures, hinges, engravings, or openings.'
)

_STYLE = re.compile(
    r'\b(?:pixels?|pixelated|pixelation|pixel[- ]?art|voxels?|voxelized|mosaics?|blocky|'
    r'block[- ]stepped|stair[- ]stepped|pixel[- ]clusters?|pixel[- ]blocks?|resolution|'
    r'Minecraft|raster|low[- ]res(?:olution)?(?:\s+rendering)?)\b|'
    r'\b(?:stepped|staircase)\s+(?:outline|silhouette|edges?|contours?)\b|'
    r'像素|体素|馬賽克|马赛克|方块风|塊狀渲染|块状渲染|栅格|分辨率|阶梯边|阶梯轮廓|锯齿轮廓|点阵|色块编码',
    re.I,
)

_META_LEAK = re.compile(
    r'(?:^|[.!?]\s+)(?:the\s+)?(?:mc|hd|sprite|icon|image|picture|render|panel|artwork)\s+'
    r'(?:shows?|depicts?|displays?|presents?|features?|contains?|illustrates?)\b|'
    r'\b(?:in\s+the\s+mc|the\s+mc\s+version|the\s+hd\s+version|mc\s+sprite|hd\s+render)\b|'
    r'\b(?:small|tiny|colored|coloured)\s+square\s+(?:pieces?|tiles?|blocks?|cells?|units?)\b|'
    r'\bgrid\s+of\s+(?:colored\s+|coloured\s+)?squares?\b|'
    r'(?:^|[，。；\s])(?:该|此|本)?(?:MC|HD|高清|原)?(?:图|图标|画面|版本)?(?:呈现|展示|显示|描绘)|'
    r'小方格|小方块拼|方块拼成|由(?:若干|多个)?小方块',
    re.I,
)

_HOLE_CLAIM = re.compile(
    r'\b(?:through[- ]hole|oval\s+hole|round\s+hole|circular\s+hole|central\s+(?:hole|opening)|'
    r'open\s+transparent\s+(?:hole|center|centre|window|opening)|hollow\s+interior|'
    r'cutout\s+hole|empty\s+center\s+hole)\b|'
    r'贯穿孔|通孔|中空洞|镂空孔|透明孔洞|中心镂空|内部镂空',
    re.I,
)

_EVASIVE_NAME = re.compile(
    r'\b(?:rounded\s+lump|curved\s+tapered\s+form|tapered\s+form|metal\s+component|'
    r'irregular\s+(?:shape|form|object)|colored\s+form|abstract\s+shape)\b|'
    r'圆润块状物|弯曲渐细形体|金属组件|不规则形体',
    re.I,
)

_NOUN_PARITY_GROUPS: list[tuple[re.Pattern[str], re.Pattern[str], str]] = [
    (re.compile(r'\bleggings\b|\bpants\b|\btrousers\b', re.I), re.compile(r'护腿|裤'), 'leggings/护腿'),
    (re.compile(r'\bboots?\b|\bshoes?\b', re.I), re.compile(r'靴|鞋'), 'boots/靴'),
    (re.compile(r'\bhelmet\b|\bhelm\b', re.I), re.compile(r'头盔|帽|盔'), 'helmet/头盔'),
    (re.compile(r'\bchestplate\b|\btunic\b|\barmor\b', re.I), re.compile(r'胸甲|铠甲|护甲|上衣|袍|甲'), 'chestplate/胸甲'),
    (re.compile(r'\bsword\b', re.I), re.compile(r'剑|刀'), 'sword/剑'),
    (re.compile(r'\bpickaxe\b', re.I), re.compile(r'镐'), 'pickaxe/镐'),
    (re.compile(r'\bbow\b', re.I), re.compile(r'弓'), 'bow/弓'),
    (re.compile(r'\bshield\b', re.I), re.compile(r'盾'), 'shield/盾'),
    (re.compile(r'\bbottle\b|\bflask\b|\bvial\b|\bpotion\b', re.I), re.compile(r'瓶|药水|药剂'), 'bottle/瓶'),
    (re.compile(r'\bbook\b|\btome\b|\bgrimoire\b', re.I), re.compile(r'书|典籍|册'), 'book/书'),
    (re.compile(r'\bcompass\b', re.I), re.compile(r'罗盘|指南针'), 'compass/指南针'),
    (re.compile(r'\bhourglass\b', re.I), re.compile(r'沙漏'), 'hourglass/沙漏'),
]


def _normalized(text: str) -> str:
    return re.sub(r'\W+', ' ', text.lower()).strip()


def _cjk_count(text: str) -> int:
    return len(re.findall(r'[\u4e00-\u9fff]', text))


def _token_set(text: str) -> set[str]:
    stop = {
        'a', 'an', 'the', 'with', 'and', 'of', 'in', 'on', 'at', 'to', 'from',
        'its', 'is', 'are', 'that', 'this', 'by', 'for', 'or', 'as', 'into',
    }
    return {t for t in re.findall(r'[a-z]{2,}', text.lower()) if t not in stop}


def token_jaccard(text_a: str, text_b: str) -> float:
    sa, sb = _token_set(text_a), _token_set(text_b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def validate_hd_style_review(observation: dict[str, Any], *, require_notes: bool = False) -> None:
    style = observation.get('style_decision')
    if style not in ('continuous_hd', 'blocky_hd', 'unclear'):
        raise ValueError('Explicit HD style_decision required')
    if observation['decision'] == 'pass_minor' and style != 'continuous_hd':
        raise ValueError('Only continuous readable HD can pass. Use major_mismatch for quality failures.')
    notes = observation.get('hd_style_notes')
    if require_notes and (not isinstance(notes, str) or not notes.strip()):
        raise ValueError('HD style review requires specific hd_style_notes')


def validate_caption(text: Any, field: str) -> str:
    """Reject empty text, rendering-medium terminology, and meta-framing leakage."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Nonempty object description required: ' + field)
    found = _STYLE.search(text)
    if found:
        raise ValueError(
            f'{field} contains rendering-style terminology; rewrite from actual object facts: {found.group(0)}'
        )
    meta = _META_LEAK.search(text)
    if meta:
        raise ValueError(
            f'{field} contains meta-framing or pixel-euphemism leakage; describe the object directly: {meta.group(0)!r}'
        )
    return text


def validate_bilingual_pair(
    en_text: str,
    zh_text: str,
    *,
    role: str = 'mc',
    strict_noun_parity: bool = True,
) -> list[str]:
    """Validate EN/ZH lengths and core noun alignment. Raises ValueError on hard failure, returns soft warnings."""
    validate_caption(en_text, f'{role}_en')
    validate_caption(zh_text, f'{role}_zh')
    min_en = MIN_HD_EN_WORDS if role == 'hd' else MIN_MC_EN_WORDS
    min_zh = MIN_HD_ZH_CJK if role == 'hd' else MIN_MC_ZH_CJK
    en_words = len(en_text.split())
    zh_cjk = _cjk_count(zh_text)
    if en_words < min_en:
        raise ValueError(f'{role}_en requires at least {min_en} factual English words (got {en_words})')
    if zh_cjk < min_zh:
        raise ValueError(f'{role}_zh requires at least {min_zh} Chinese characters (got {zh_cjk})')

    warnings: list[str] = []
    if en_words > 0 and zh_cjk < max(min_zh, int(en_words * 0.45)):
        warnings.append(f'en_zh_length_imbalance:en_words={en_words},zh_cjk={zh_cjk}')

    for en_pat, zh_pat, label in _NOUN_PARITY_GROUPS:
        if en_pat.search(en_text) and not zh_pat.search(zh_text):
            msg = f'en_zh_noun_missing:{label}'
            if strict_noun_parity:
                raise ValueError(f'{role}_zh omits core object noun present in English ({label})')
            warnings.append(msg)
    return warnings


def validate_mc_against_alpha(mc_en: str, mc_zh: str, alpha_info: dict[str, Any]) -> None:
    """Block hallucinated enclosed through-holes when native 16x16 alpha has zero interior openings.

    Note: 4-connected clear-region flood-fill cannot leak across diagonal 1px opaque boundaries,
    so enclosed_hole_count == 0 guarantees no enclosed hole exists even for thin diagonal sprites.
    """
    enclosed = alpha_info.get('enclosed_hole_count', len(alpha_info.get('enclosed_clear_regions_4_connected', [])))
    if enclosed == 0:
        for field, text in (('mc_annotation_en', mc_en), ('mc_annotation_zh', mc_zh)):
            hit = _HOLE_CLAIM.search(text or '')
            if hit:
                raise ValueError(
                    f'{field} claims an enclosed opening ({hit.group(0)!r}) but native MC16 alpha '
                    'has 0 enclosed transparent holes'
                )


def validate_name_caption_consistency(name_en: str, name_zh: str, caption_en: str, caption_zh: str) -> list[str]:
    """Catch direct contradictions between item name and visual description (e.g. Empty bottle vs half-full liquid)."""
    warnings: list[str] = []
    if re.search(r'\bempty\b', name_en or '', re.I) or '空' in (name_zh or ''):
        if re.search(r'\b(?:half[- ]?full|filled\s+with|containing\s+\w+\s+liquid|liquid\s+inside)\b', caption_en or '', re.I) or re.search(r'半满|装满|装有.*液|内含.*液', caption_zh or ''):
            raise ValueError(
                f'Name/caption polarity contradiction: name ({name_en!r}) says empty while caption describes liquid/contents'
            )
    if _EVASIVE_NAME.search(name_en or '') or _EVASIVE_NAME.search(name_zh or ''):
        warnings.append(f'evasive_placeholder_name:{name_en}')
    return warnings


def validate_hd_mc_independence(hd_en: str, mc_en: str, *, max_jaccard: float = 0.78) -> None:
    """Prevent copying HD caption prose verbatim/near-verbatim into MC caption."""
    if _normalized(hd_en) == _normalized(mc_en):
        raise ValueError('mc_annotation_en must be independently written, not copied verbatim from HD annotation')
    sim = token_jaccard(hd_en, mc_en)
    if sim > max_jaccard:
        raise ValueError(
            f'mc_annotation_en is too similar to HD annotation (token Jaccard={sim:.2f} > {max_jaccard}); '
            'write MC caption strictly from blind MC16 facts without HD leakage'
        )


def validate_hd_description(record: dict[str, Any], source_en: str | None = None) -> None:
    for key in ('hd_object_description_en', 'hd_object_description_zh'):
        validate_caption(record.get(key), key)
    if len(record['hd_object_description_en'].split()) < MIN_HD_EN_WORDS:
        raise ValueError(f'Independent HD object description requires at least {MIN_HD_EN_WORDS} factual English words')
    if _cjk_count(record['hd_object_description_zh']) < MIN_HD_ZH_CJK:
        raise ValueError(f'Independent HD Chinese description requires at least {MIN_HD_ZH_CJK} Chinese characters')
    if source_en and _normalized(record['hd_object_description_en']) == _normalized(source_en):
        raise ValueError('HD object description must be independently written, not copied from the source caption')
    source_zh = record.get('source_caption_zh', record.get('actual_caption_zh'))
    if source_zh and _normalized(record['hd_object_description_zh']) == _normalized(source_zh):
        raise ValueError('HD Chinese description must also be independently written')


def build_hd_prompt(sample: dict[str, Any]) -> str:
    """Compile from independent physical intent, ignoring any obsolete generation_prompt."""
    for key in ('name_en', 'name_zh'):
        validate_caption(sample.get(key), key)
    for key in ('source_caption_en', 'source_caption_zh'):
        if sample.get(key):
            validate_caption(sample[key], key)
    validate_hd_description(sample, sample.get('source_caption_en'))
    constraints = sample.get('hd_constraints', '')
    if constraints:
        validate_caption(constraints, 'hd_constraints')
    texture = sample.get('asset_type') == 'texture'
    layout = (
        'One square edge-to-edge material surface.'
        if texture else
        'One complete isolated inventory asset, or one matching set only when explicitly described. '
        'Show every part with empty margins on a genuine transparent background.'
    )
    ref = (
        'Use only the supplied prepared r16 reference image. It is deliberately softened for guidance. '
        'Reconstruct the object in crisp focus; the softness is not the final surface treatment.'
        if sample.get('mode') == 'mc_to_hd' else
        'Generate independently from this physical design description.'
    )
    return (
        'ASSET: ' + sample['name_en'] + '\n'
        'PHYSICAL DESIGN:\n' + sample['hd_object_description_en'].strip() + '\n'
        + ('PHYSICAL CONSTRAINTS: ' + constraints + '\n' if constraints else '')
        + 'RENDERING:\n' + layout
        + ' Render continuous high-resolution surfaces and coherent natural contours with clearly readable parts. '
        'Retain genuine planar faces, square components, physical corners, tiers, count, proportions, '
        'direction, main colors and true openings from the design. '
        'Reconstruct the opaque silhouette and true openings as geometry. '
        'Draw intended diagonals as continuous straight segments and intended arcs as continuous curves, '
        'including along outer edges and between major parts. Let the physical design determine each edge '
        'direction and each change in direction. Use clean shading across continuous surfaces. '
        + ref
        + ' Native square RGBA PNG, at least 1024 per side. '
        'No scene, floor, cast shadow, writing, watermark, collage, extra props or decorative additions.'
    )


def clean_spec(sample: dict[str, Any], descriptions: dict[str, Any]) -> dict[str, Any]:
    """Return a fully rewritten, audited-policy-ready spec; original is untouched."""
    out = copy.deepcopy(sample)
    required = (
        'name_en', 'name_zh',
        'source_caption_en', 'source_caption_zh',
        'hd_object_description_en', 'hd_object_description_zh',
    )
    for key in required:
        if key not in descriptions:
            raise ValueError('Explicit independently reviewed clean field required: ' + key)
        out[key] = validate_caption(descriptions[key], key)
    validate_bilingual_pair(out['source_caption_en'], out['source_caption_zh'], role='mc')
    validate_name_caption_consistency(out['name_en'], out['name_zh'], out['source_caption_en'], out['source_caption_zh'])
    validate_hd_description(out, out['source_caption_en'])
    if descriptions.get('actual_category'):
        out.setdefault('provenance', {})['category'] = descriptions['actual_category']
    out.pop('hd_constraints', None)
    if descriptions.get('hd_constraints'):
        out['hd_constraints'] = validate_caption(descriptions['hd_constraints'], 'hd_constraints')
    reviewed = out.setdefault('provenance', {}).get('actual_source_review')
    if isinstance(reviewed, dict):
        reviewed.update(
            actual_name_en=out['name_en'],
            actual_name_zh=out['name_zh'],
            actual_caption_en=out['source_caption_en'],
            actual_caption_zh=out['source_caption_zh'],
            hd_object_description_en=out['hd_object_description_en'],
            hd_object_description_zh=out['hd_object_description_zh'],
        )
    out.setdefault('provenance', {})['prompt_policy_version'] = POLICY_VERSION
    out['provenance']['blind_mc_verified'] = True
    out['generation_prompt'] = build_hd_prompt(out)
    out['provenance']['frozen_generation_prompt_sha256'] = hashlib.sha256(
        out['generation_prompt'].encode('utf-8')
    ).hexdigest()
    return out


def build_style_r1_spec(
    sample: dict[str, Any],
    descriptions: dict[str, Any],
    *,
    reason: str,
    evidence: str,
    hd_status: str,
    observed_style_decision: str,
    source_mc: str | Path | None = None,
    new_id: str | None = None,
    allow_user_authorized_style_s1: bool = False,
) -> dict[str, Any]:
    """Construct only; caller separately audits/commits and claims. Never retries refusal."""
    if hd_status != 'done':
        raise ValueError('Style R1 requires a completed generated HD, never a refusal or unknown started task')
    if observed_style_decision != 'blocky_hd':
        raise ValueError('Actual independent blocky_hd review required for style-only R1')
    if not reason or not evidence:
        raise ValueError('Observed style reason and evidence required')
    previous = sample.get('provenance', {})
    if previous.get('style_revision', 0) >= 1 or sample['id'].endswith('_S1'):
        raise ValueError('One user-authorized style S1 already exists; no S2 or further style retry')
    if not allow_user_authorized_style_s1 and (previous.get('quality_revision', 0) >= 1 or sample['id'].endswith('_R1')):
        raise ValueError('Existing one-image correction limit exhausted')
    out = clean_spec(sample, descriptions)
    out['id'] = new_id or sample['id'] + ('_S1' if allow_user_authorized_style_s1 else '_R1')
    if allow_user_authorized_style_s1 and (out['id'] == sample['id'] or not out['id'].endswith('_S1')):
        raise ValueError('Explicit authorized style version must use a distinct _S1 ID')
    if source_mc is not None:
        out['source_mc'] = str(Path(source_mc).resolve())
    if not out.get('source_mc'):
        raise ValueError('Exact fixed final MC path required; never derive MC by shrinking HD')
    from PIL import Image
    with Image.open(out['source_mc']) as im:
        if im.size != (16, 16) or im.mode != 'RGBA':
            raise ValueError('Style repair source must be the fixed native MC16 RGBA')
    out['mode'] = 'mc_to_hd'
    out.pop('source_hd', None)
    out['provenance'].update(
        quality_revision=previous.get('quality_revision', 0) if allow_user_authorized_style_s1 else 1,
        replaces=sample['id'],
        revision_kind='style_only_continuous_hd',
        revision_reason=reason,
        revision_evidence=evidence,
        observed_style_decision=observed_style_decision,
        reference_blur_radius=16,
    )
    if allow_user_authorized_style_s1:
        out['provenance'].update(style_revision=1, user_authorized_style_repair=True)
    out['provenance'].pop('frozen_reference', None)
    out['generation_prompt'] = build_hd_prompt(out)
    out['provenance']['frozen_generation_prompt_sha256'] = hashlib.sha256(
        out['generation_prompt'].encode('utf-8')
    ).hexdigest()
    return out
