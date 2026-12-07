# Internal Contract v2 (`continuous-object-v3`)

Python 3.10+, stdlib + Pillow. UTF-8 JSONL. Zero network calls, zero model calls, zero browser automation in the library.

## 1. Native Domain Specs
- **MC domain**: strictly native `16x16` RGBA PNG (item_icon) or `16x16` RGB/RGBA (texture). Legacy `32x32` inputs are accepted ONLY inside `transport._reference` when every `2x2` RGBA block is pixel-identical; all new queue/output MC files MUST be `16x16`.
- **HD domain**: native square PNG `>= 1024x1024` (RGBA for item_icon, RGB/RGBA for texture).
- **MC→HD Reference**: deterministic `NN896-margin64-premultiplied-Gaussian16-RGBA1024` (radius 16 on 1024 canvas). Legacy `r8`/`r24` recipes remain verifiable when declared explicitly in metadata.

## 2. Deterministic Sprite Quality Gate (`quality_gate.py`)
Before visual review or queue ingest (`--enforce-sprite-gate`), every candidate 16x16 `item_icon` is audited:
- Reject monochrome/flat stencils (`unique_rgb_colors < 3`).
- Reject severe non-pixel bilinear blur (`unique_rgb_colors >= 60`; soft warning at `>= 45`).
- Reject heavy semi-transparent alpha fog (`semi_transparent_pixels >= 10`).
- Reject degenerate dust (`fg_pixels < 12`).
- Compute `visible_rgba_sha256` (zeroing RGB where `alpha == 0`) and `palette_structure_sha256` (color-invariant structure hash) for exact & recolor deduplication. **Never deduplicate by stripping colors from honest item names.**

## 3. Blind-MC Isolation & Caption Policy (`prompt_policy.py`, `continuous-object-v3`)
- **Blind-MC rule**: In `mc_to_hd` mode, `mc_annotation_en/zh` is written during **MC-only blind inspection** (NO HD image shown) using 4-panel multi-background cards (**Neutral Checker + Pure White + Pure Black + Alpha Mask**) plus exact `mc_sprite_audit` facts.
- During `pair_review`, the blind-verified MC caption is **locked read-only** (`provenance.blind_mc_verified=True`): reviewers author HD captions and alignment checks, and flag `mc_caption_flag=True` if the blind MC caption needs MC-only re-review. Reviewers NEVER rewrite MC captions while looking at HD.
- **No padding trap**: truthful lengths (`mc_en >= 10` words, rec 12-40; `hd_en >= 20` words, rec 25-65; `mc_zh >= 10` CJK; `hd_zh >= 18` CJK).
- **Hard validators enforced across Queue, Hub, Remediation, and Export**:
  1. Ban rendering-medium terms (`pixel`, `voxel`, `mosaic`, `Minecraft`, `raster`, `像素`, `马赛克`, `栅格`, etc.).
  2. Ban meta-framing and pixel euphemisms (`The MC shows`, `MC呈现`, `small square pieces`, `小方格`, etc.).
  3. Enforce EN/ZH core noun parity (e.g., `leggings`/`护腿`, `sword`/`剑`, `bottle`/`瓶`, `book`/`书`).
  4. Enforce deterministic alpha-hole contradiction checks (rejects claims of `through-hole` / `镂空` when `enclosed_hole_count == 0`).
  5. Enforce name-vs-caption polarity checks (e.g., `Empty bottle` vs `half-full liquid`).
  6. Enforce HD vs MC lexical independence (rejects near-verbatim copy `token_jaccard > 0.78`).

## 4. Calibration & Verification Gates
- Vision workers MUST pass a golden canary set (`grade_canary`: `major_recall >= 0.85`, `major_precision >= 0.75`, `clean_specificity >= 0.75`, zero rubber-stamping) before production batch work.
- `Queue`, `Hub`, `Transport`, and `Catalog` retain full SQLite schema and SHA-256 byte-preservation backward compatibility with v1 queues.
