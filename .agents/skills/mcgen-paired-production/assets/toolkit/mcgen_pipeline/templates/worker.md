# Offline Native-Image Worker Protocol (v2 — Strict MC16)

Read each assigned task, its exact `generation_prompt`, identifiers, and attached PNG images. Never alter `task_id`, `attempt`, `owner`, `claim_token`, or `prompt_sha256`.

## Domain Contracts
- **HD outputs**: native square PNG `>= 1024x1024` (RGBA for `item_icon`, RGB/RGBA for `texture`). Preserve original native bytes; never collage, crop, or upscale.
- **MC outputs**: strictly native `16x16` PNG (RGBA for `item_icon`, RGB/RGBA for `texture`). Draw deliberate integer-grid pixel clusters (typically 3–40 crisp colors, no semi-transparent edge fog). Never resize, bilinear-blur, or quantize an HD image to fake MC16.
- **`mc_to_hd` references**: deterministic `NN896-margin64-premultiplied-Gaussian16-RGBA1024` (radius 16 unless an older recipe is explicitly declared). Attach the verified PNG directly to the image-generation call. Keep the original `source_mc` unchanged as the final MC target.

## Caption & Review Rules
- **Blind-MC isolation**: In `mc_to_hd`, `mc_annotation_en/zh` is authored in MC-only blind review (NO HD shown) and locked read-only during `pair_review`. Never invent HD micro-details (hinges, clasps, engravings, holes) into MC captions.
- **Truthful lengths**: MC English 12–40 words (min 10), HD English 25–65 words (min 20), with faithful Chinese matching all core nouns. Never pad words.
- **Forbidden phrasing**: No rendering-medium words (`pixel`, `voxel`, `mosaic`, `Minecraft`, `raster`, `像素`, `马赛克`, `栅格`) and no meta-framing (`The MC shows`, `MC呈现`, `small square pieces`).
- **Alpha truth**: Verify openings strictly against the Alpha panel and `alpha_audit`. Never claim an enclosed through-hole when `enclosed_hole_count == 0`.
- **Checkpoints**: Seal at most 25 records and 18 MiB default (32 MiB ceiling) per ZIP using `remote_worker.py`. Never automatically retry tool refusals (`--refused`).
