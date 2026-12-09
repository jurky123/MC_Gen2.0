"""Five-stage deterministic candidate miner for MC-Gen 2.0 FLUX.2-klein v3 dataset expansion.

Mines clean, native 16x16 Straight-RGBA Minecraft item sprites from local corpora
(`mc_text2image32_wl` 552K items + `reference-20261107` lossless16 curated items),
applying:
  1. Strict lossless 2x2 -> 16x16 verification + deterministic pixel quality gates
  2. Exact SHA-256 + perceptual dHash dedup + zero-leakage isolation against frozen
     `flux2_t2i_items_v2` (train/val) and `reference-20261107` (`native16_test` 56)
  3. Canonical silhouette-hash (orig/hflip) anti-recolor-spam cap (<=2/mod, <=6/global)
  4. 16-category semantic stratification + pixel-richness ranking
  5. Disjoint exports:
       - `tier_a_gold_candidates_mini.jsonl` (+5,500 net-new for Blind-MC v2 captioning)
       - `tier_a_gold_candidates_full.jsonl` (+10,500 net-new for v3-full Blind-MC)
       - `tier_b_silver.jsonl` (15,000 clean short-English broad replay items)
       - `val_v3_new.jsonl` (275 unseen-lineage validation candidates)
       - Visual audit contact sheets (`audit_tier_a_by_category.png`, `audit_tier_b_silver_sample.png`)
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mcgen.flux2_pixel import to_native_16x16, upscale_nearest  # noqa: E402

# Filenames / mod fragments that are NOT standalone inventory items (UI, particles, Tinker parts, overlays)
BAD_FILENAME_RE = re.compile(
    r"(?:^|[_\-/])("
    r"gui|slot|button|widget|hud|overlay|tint|mask|empty|blank|template|placeholder|"
    r"debug|missing|test|particle|font|layer|shadow|outline|highlight|background|bg|"
    r"frame|border|arrow_left|arrow_right|checkbox|slider|scrollbar|progress|"
    r"head|handle|binding|guard|plate|rod|limb|bowstring|fletching|shaft|grip|pommel|"
    r"tip|cast|mold|pattern|part|component|fragment_part|blueprint_bg|icon_bg|"
    r"block_side|block_top|block_bottom|front|back|side|top|bottom|stage\d+|frame\d+"
    r")(?:$|[_\-/\.]|\d)",
    re.IGNORECASE,
)
BAD_MOD_RE = re.compile(
    r"(tconstruct|tinkers|hephaestus|materialis|smitheesfoundry|tetra|silentgear|silent_gear)",
    re.IGNORECASE,
)

# 16 balanced item categories (ordered by specificity)
CATEGORY_PATTERNS: list[tuple[str, re.Pattern]] = [
    (
        "music_art",
        re.compile(
            r"\b(ocarina|flute|lute|guitar|harp|violin|banjo|drum|trumpet|whistle|lyre|chime|"
            r"music[_\s]?disc|record|vinyl|bell|gong|tambourine|accordion|piano|sax|violin|"
            r"palette|paintbrush|easel|crayon|chalk|canvas)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vehicle_boat",
        re.compile(
            r"\b(boat|raft|kayak|canoe|ship|minecart|cart|wagon|sled|sleigh|glider|parachute|"
            r"balloon|rocket|jetpack|broom|broomstick|saddle|harness|submarine|airship|bike)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "potion_bottle",
        re.compile(
            r"\b(potion|bottle|flask|vial|elixir|phial|jar|jug|chalice|goblet|mug|cup|teacup|"
            r"canteen|bucket|brew|tonic|syringe|ampoule|carafe|pitcher|thermos|beaker|test[_\s]?tube)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "food_drink",
        re.compile(
            r"\b(apple|bread|cake|pie|cookie|biscuit|stew|soup|broth|meat|beef|steak|pork|bacon|"
            r"ham|chicken|mutton|fish|salmon|cod|tuna|shrimp|crab|sushi|berry|berries|strawberry|"
            r"blueberry|cherry|grape|peach|pear|plum|orange|lemon|lime|banana|mango|melon|coconut|"
            r"carrot|potato|tomato|onion|garlic|pepper|corn|pumpkin|cabbage|lettuce|cheese|butter|"
            r"pizza|burger|sandwich|taco|burrito|dumpling|noodle|ramen|pasta|rice|curry|salad|"
            r"tea|coffee|wine|beer|ale|cider|juice|milk|milkshake|smoothie|honey|jam|syrup|sugar|"
            r"candy|chocolate|donut|muffin|pancake|waffle|croissant|ice[_\s]?cream|popsicle|pudding|"
            r"skewer|kebab|jerky|roast|cooked|baked|fried|toast|egg|omelette|yogurt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ranged_ammo",
        re.compile(
            r"\b(bow|crossbow|longbow|shortbow|gun|rifle|pistol|revolver|shotgun|blaster|cannon|"
            r"musket|slingshot|sling|arrow|bolt|bullet|dart|shuriken|kunai|boomerang|javelin|"
            r"quiver|ammo|cartridge|grenade|bomb|dynamite|firework|flare|blowgun)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "armor",
        re.compile(
            r"\b(helmet|helm|chestplate|cuirass|tunic|leggings|greaves|pants|boots|shoes|armor|"
            r"armour|shield|buckler|cape|cloak|mantle|elytra|wings|mask|crown|tiara|hat|cap|hood|"
            r"goggles|visor|gloves|gauntlet|pauldron|bracer|vest|robe|coat|dress|shirt|sweater)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "accessory",
        re.compile(
            r"\b(ring|amulet|necklace|pendant|locket|bracelet|bangle|anklet|belt|sash|earring|"
            r"brooch|badge|medal|emblem|crest|buckle|ribbon|scarf|glasses|spectacles|monocle|"
            r"charm|trinket|band|signet|collar|choker|pin)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tech_mechanism",
        re.compile(
            r"\b(gear|cog|cogwheel|motor|engine|battery|capacitor|circuit|chip|processor|cpu|"
            r"module|coil|wire|cable|tube|pipe|valve|piston|sensor|antenna|radar|drone|tablet|"
            r"terminal|scanner|generator|turbine|magnet|laser|plasma|reactor|cell|upgrade|"
            r"blueprint|wrench|screwdriver|drill|chainsaw|flashlight|radio|phone|remote|camera|"
            r"microscope|solar|panel|transistor|diode|relay|switch|fuse|compressor|pump)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "magic_arcane",
        re.compile(
            r"\b(wand|staff|scepter|stave|orb|sphere|rune|scroll|tome|grimoire|spellbook|book|"
            r"spell|totem|relic|talisman|sigil|soul|spirit|essence|ether|aether|mana|arcane|"
            r"mystic|enchanted|focus|catalyst|crystal[_\s]?ball|amulet|heart|star|eye|sigil|"
            r"chalice|ritual|tarot|ankh|pendulum|dreamcatcher|voodoo)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "container_storage",
        re.compile(
            r"\b(bag|pouch|backpack|rucksack|satchel|sack|chest|box|crate|barrel|basket|"
            r"briefcase|case|bundle|wallet|purse|lunchbox|toolbox|canister|tank|capsule|pack|"
            r"pouch|urn|vase|pot|coffer|trunk|suitcase|knapsack|holster|caddy)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "decor_utility",
        re.compile(
            r"\b(lantern|torch|candle|lamp|key|lock|padlock|chain|rope|leash|lead|flag|banner|"
            r"sign|painting|mirror|clock|watch|pocket[_\s]?watch|hourglass|compass|map|letter|"
            r"envelope|quill|pen|ink|paper|parchment|trophy|statue|figurine|plush|plushie|doll|"
            r"toy|dice|die|card|chess|gift|present|wreath|crown|bed|chair|table|door|window|"
            r"umbrella|parasol|fan|comb|soap|sponge|broom|mop|ladder|anchor|hook|trap|net|cage)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "flora_nature",
        re.compile(
            r"\b(flower|rose|tulip|lily|lotus|orchid|daisy|poppy|sunflower|blossom|bloom|petal|"
            r"leaf|leaves|branch|twig|stick|sapling|seed|seeds|sprout|root|bulb|mushroom|fungus|"
            r"toadstool|moss|vine|ivy|cactus|bamboo|fern|herb|clover|acorn|pinecone|nut|coral|"
            r"kelp|seaweed|feather|plume|shell|seashell|conch|bone|skull|horn|antler|fang|tooth|"
            r"claw|scale|hide|pelt|fur|leather|wool|silk|web|cobweb|honeycomb|wax|resin|sap|"
            r"bark|wood|log|plank|reed|wheat|barley|oat|cotton|flax|hemp|tea[_\s]?leaf)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "weapon_melee",
        re.compile(
            r"\b(sword|blade|katana|dagger|knife|dirk|stiletto|scythe|sickle|spear|lance|pike|"
            r"halberd|glaive|trident|mace|flail|morningstar|warhammer|battleaxe|greataxe|"
            r"greatsword|broadsword|longsword|shortsword|claymore|scimitar|saber|sabre|rapier|"
            r"cutlass|machete|cleaver|club|baton|cudgel|whip|knuckle|katar|chakram|tonfa|sai|"
            r"staff|hammer|maul|axe)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tool",
        re.compile(
            r"\b(pickaxe|pick|shovel|spade|hoe|shears|scissors|saw|chisel|trowel|rake|pitchfork|"
            r"paxel|multitool|mattock|hatchet|crowbar|pliers|tongs|file|rasp|brush|fishing[_\s]?rod|"
            r"spyglass|telescope|binocular|lighter|flint[_\s]?and[_\s]?steel|match|whistle|"
            r"watering[_\s]?can|scoop|ladle|spatula|whisk|knife|grater|pestle|mortar)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ore_gem_ingot",
        re.compile(
            r"\b(ingot|gem|gemstone|diamond|emerald|ruby|sapphire|amethyst|quartz|topaz|opal|"
            r"pearl|jade|amber|onyx|garnet|citrine|peridot|beryl|crystal|shard|nugget|dust|"
            r"powder|ore|chunk|clump|bar|brick|coal|charcoal|flint|prism|coin|gold|silver|"
            r"copper|iron|steel|bronze|tin|lead|zinc|nickel|platinum|titanium|cobalt|uranium|"
            r"netherite|obsidian|slimeball|clay|sulfur|salt|ash|slag|plate|sheet|wire|gear)\b",
            re.IGNORECASE,
        ),
    ),
]

# Category target quotas for Tier-A Gold mini (+5,500) and full (+10,500)
# Deliberately boosts underrepresented visual categories (food, potions, tech, magic, decor, flora, armor, accessories)
# while preventing ingots/weapons from dominating!
TIER_A_WEIGHTS: dict[str, float] = {
    "weapon_melee": 0.085,
    "tool": 0.075,
    "armor": 0.080,
    "ranged_ammo": 0.055,
    "food_drink": 0.115,
    "potion_bottle": 0.085,
    "magic_arcane": 0.085,
    "tech_mechanism": 0.085,
    "flora_nature": 0.080,
    "decor_utility": 0.075,
    "container_storage": 0.045,
    "accessory": 0.050,
    "ore_gem_ingot": 0.040,
    "vehicle_boat": 0.020,
    "music_art": 0.020,
    "misc_unique": 0.005,
}

# Silver lexical cleanliness filter: rejects generic filler ("purple item"), IDs, or garbage
SILVER_GENERIC_RE = re.compile(
    r"\b(item|icon|texture|sprite|object|thing|stuff|pixel|minecraft|mod|misc|unknown|unnamed|default|generic)\b",
    re.IGNORECASE,
)
SILVER_CLEAN_WORDS_RE = re.compile(r"^[a-z][a-z\s\-]{2,48}$")
# Common English nouns/adjectives to guarantee Silver caption isn't pure mod gibberish
COMMON_MC_WORDS = {
    "red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "magenta", "brown",
    "black", "white", "gray", "grey", "gold", "golden", "silver", "bronze", "copper", "iron",
    "steel", "wooden", "wood", "stone", "crystal", "glass", "ice", "fire", "flame", "lava",
    "water", "dark", "light", "bright", "glowing", "ancient", "magic", "magical", "enchanted",
    "metal", "metallic", "diamond", "emerald", "ruby", "sapphire", "amethyst", "obsidian",
    "sword", "blade", "dagger", "knife", "axe", "pickaxe", "shovel", "hoe", "hammer", "mace",
    "spear", "scythe", "bow", "crossbow", "arrow", "shield", "helmet", "chestplate", "boots",
    "leggings", "armor", "crown", "hat", "mask", "cloak", "cape", "gloves", "ring", "amulet",
    "necklace", "pendant", "belt", "bracelet", "potion", "bottle", "flask", "vial", "jar",
    "bucket", "cup", "mug", "bowl", "apple", "bread", "cake", "pie", "cookie", "soup", "stew",
    "meat", "fish", "berry", "fruit", "cheese", "candy", "honey", "milk", "tea", "coffee",
    "wine", "egg", "carrot", "potato", "mushroom", "flower", "leaf", "leaves", "seed", "branch",
    "feather", "bone", "skull", "horn", "shell", "leather", "wool", "orb", "wand", "staff",
    "book", "scroll", "rune", "totem", "gem", "ingot", "nugget", "dust", "shard", "ore", "coin",
    "gear", "cog", "core", "battery", "cell", "module", "chip", "coil", "wire", "wrench",
    "drill", "lantern", "torch", "candle", "lamp", "key", "lock", "chain", "rope", "bell",
    "clock", "watch", "compass", "map", "bag", "pouch", "backpack", "chest", "box", "crate",
    "barrel", "basket", "boat", "minecart", "saddle", "flute", "harp", "drum", "guitar", "horn",
    "mirror", "trophy", "statue", "doll", "plush", "gift", "card", "dice", "flag", "banner",
    "quill", "letter", "crystal", "heart", "star", "eye", "wing", "wings", "claw", "fang",
}


def normalize_rgba16(arr: np.ndarray) -> np.ndarray:
    """Zero RGB where alpha == 0 so content hashes are canonical."""
    out = arr.copy()
    out[out[..., 3] == 0, :3] = 0
    return out


def content_sha256(arr16: np.ndarray) -> str:
    return hashlib.sha256(normalize_rgba16(arr16).tobytes()).hexdigest()


def compute_dhash64(arr16: np.ndarray) -> int:
    """Compact 64-bit perceptual hash combining 8x9 luminance + 8x8 alpha silhouette."""
    # Downsample 16x16 -> 8x8 via 2x2 average
    a = arr16.astype(np.float32)
    lum = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) * (a[..., 3] / 255.0)
    lum8 = lum.reshape(8, 2, 8, 2).mean(axis=(1, 3))
    # Horizontal gradient bits (8x7 = 56 bits) + top-8 alpha occupancy bits (8 bits) = 64 bits
    hdiff = (lum8[:, 1:] > lum8[:, :-1]).reshape(-1)
    a_bin = (a[..., 3].reshape(4, 4, 2, 8).mean(axis=(1, 3)) >= 64).reshape(-1)[:8]
    bits = np.concatenate([hdiff, a_bin])
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def silhouette_hash_canonical(arr16: np.ndarray) -> str:
    fg = (arr16[..., 3] >= 128).astype(np.uint8)
    b1 = hashlib.md5(fg.tobytes()).hexdigest()[:16]
    b2 = hashlib.md5(np.ascontiguousarray(fg[:, ::-1]).tobytes()).hexdigest()[:16]
    return b1 if b1 <= b2 else b2


def pixel_quality_metrics(arr16: np.ndarray) -> dict:
    alpha = arr16[..., 3]
    fg_mask = alpha >= 128
    fg_pixels = int(fg_mask.sum())
    semi_pixels = int(((alpha > 0) & (alpha < 128)).sum())
    if fg_pixels == 0:
        return {"ok": False, "fg_pixels": 0, "colors": 0, "score": 0.0}

    ys, xs = np.where(fg_mask)
    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)

    # Border coverage (opaque tiles / cropped blocks touch nearly every border pixel)
    border = np.zeros((16, 16), dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    border_fill = float((fg_mask & border).sum()) / float(border.sum())

    # Quantized unique RGB colors on foreground (quantize by 8 to ignore 1-LSB noise)
    fg_rgb = arr16[fg_mask, :3] // 8
    packed = (fg_rgb[:, 0].astype(np.int32) << 10) | (fg_rgb[:, 1].astype(np.int32) << 5) | fg_rgb[:, 2].astype(np.int32)
    colors = int(np.unique(packed).size)

    # Color saturation / contrast richness (std across RGB channels on foreground)
    rgb_std = float(arr16[fg_mask, :3].astype(np.float32).std())

    ok = (
        18 <= fg_pixels <= 232
        and bw >= 5
        and bh >= 5
        and colors >= 4
        and border_fill < 0.85
        and semi_pixels <= max(40, int(fg_pixels * 0.7))
        and rgb_std >= 12.0
    )

    # Aesthetic richness score: peak around 8..32 colors, 45..185 fg_pixels, good contrast, centered bbox
    color_score = min(1.0, colors / 14.0) if colors <= 36 else max(0.3, 1.0 - (colors - 36) / 64.0)
    fill_score = 1.0 - abs(fg_pixels - 110) / 140.0
    fill_score = max(0.1, min(1.0, fill_score))
    contrast_score = min(1.0, rgb_std / 55.0)
    border_pen = 1.0 if border_fill <= 0.35 else max(0.2, 1.0 - (border_fill - 0.35) * 1.5)
    score = 0.40 * color_score + 0.25 * fill_score + 0.25 * contrast_score + 0.10 * border_pen
    return {
        "ok": ok,
        "fg_pixels": fg_pixels,
        "semi_pixels": semi_pixels,
        "colors": colors,
        "bbox": [bw, bh],
        "border_fill": round(border_fill, 3),
        "rgb_std": round(rgb_std, 2),
        "score": round(float(score), 4),
    }


def classify_category(file_name: str, fn_prompt: str, pv_prompt: str) -> str:
    stem = Path(file_name or "").stem.replace("_", " ").replace("-", " ")
    text = f"{stem} {fn_prompt or ''} {pv_prompt or ''}"
    for cat, pat in CATEGORY_PATTERNS:
        if pat.search(text):
            return cat
    return "misc_unique"


def clean_silver_caption(fn_prompt: str, pv_prompt: str) -> str | None:
    """Return a strictly clean, human-readable 2-7 word English short caption for Tier-B Silver, or None."""
    for raw in (pv_prompt, fn_prompt):
        s = " ".join(str(raw or "").strip().lower().split())
        if not s or not SILVER_CLEAN_WORDS_RE.match(s):
            continue
        if SILVER_GENERIC_RE.search(s):
            continue
        words = [w for w in re.split(r"[\s\-]+", s) if w]
        if not (2 <= len(words) <= 7):
            continue
        # Require at least 2 recognizable English visual/item words (or >=60% known words)
        known = sum(1 for w in words if w in COMMON_MC_WORDS)
        if known >= 2 or (len(words) == 2 and known >= 1 and len(words[0]) >= 3 and len(words[1]) >= 3):
            return s
    return None


def load_ui_font(size: int = 12) -> ImageFont.ImageFont:
    for p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def make_checker(size: int = 64, tile: int = 8) -> Image.Image:
    y, x = np.indices((size, size))
    b = (((y // tile) + (x // tile)) % 2 == 0)
    return Image.fromarray(np.where(b[..., None], np.array([42, 46, 56], np.uint8), np.array([28, 31, 38], np.uint8)))


def render_category_audit_sheet(items: list[dict], img_dir: Path, out_path: Path, title: str, per_cat: int = 8):
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_cat[it["category"]].append(it)
    cats = sorted(by_cat.keys())
    cell_w, cell_h = 112, 92
    left_w = 150
    sheet = Image.new("RGB", (left_w + per_cat * cell_w + 16, len(cats) * cell_h + 44), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    ft = load_ui_font(14)
    fl = load_ui_font(11)
    checker = make_checker(64, tile=8)
    draw.text((12, 10), title, fill=(235, 240, 250), font=ft)

    rng = random.Random(20261209)
    for r, cat in enumerate(cats):
        y0 = 40 + r * cell_h
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        draw.text((10, y0 + 20), f"{cat}", fill=(255, 220, 140), font=fl)
        draw.text((10, y0 + 38), f"n={len(pool)}", fill=(160, 215, 255), font=fl)
        for c, it in enumerate(pool[:per_cat]):
            im = Image.open(img_dir / f"{it['sha256']}.png").convert("RGBA")
            prev = upscale_nearest(np.array(im, dtype=np.uint8), scale=4)
            comp = checker.copy()
            comp.paste(prev, (0, 0), mask=prev.getchannel("A"))
            x0 = left_w + c * cell_w
            sheet.paste(comp, (x0, y0))
            lbl = (it.get("silver_caption") or it.get("hint_en") or it.get("file_name") or "")[:15]
            draw.text((x0, y0 + 67), lbl, fill=(210, 215, 225), font=fl)
    sheet.save(out_path)


def render_silver_audit_sheet(items: list[dict], img_dir: Path, out_path: Path, count: int = 64):
    rng = random.Random(20261209)
    pool = list(items)
    rng.shuffle(pool)
    sample = pool[:count]
    cols = 8
    rows = math.ceil(len(sample) / cols)
    cell_w, cell_h = 160, 106
    sheet = Image.new("RGB", (cols * cell_w + 16, rows * cell_h + 40), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    ft = load_ui_font(14)
    fl = load_ui_font(11)
    checker = make_checker(64, tile=8)
    draw.text((12, 10), f"Tier-B Silver Random Audit ({len(sample)} / {len(items)} items — sprite + Silver short caption)", fill=(235, 240, 250), font=ft)
    for idx, it in enumerate(sample):
        r, c = divmod(idx, cols)
        x0, y0 = 12 + c * cell_w, 38 + r * cell_h
        im = Image.open(img_dir / f"{it['sha256']}.png").convert("RGBA")
        prev = upscale_nearest(np.array(im, dtype=np.uint8), scale=4)
        comp = checker.copy()
        comp.paste(prev, (0, 0), mask=prev.getchannel("A"))
        sheet.paste(comp, (x0, y0))
        draw.text((x0, y0 + 67), it["silver_caption"][:22], fill=(170, 235, 200), font=fl)
        draw.text((x0, y0 + 82), f"[{it['category'][:12]}] c={it['quality']['colors']}", fill=(165, 175, 195), font=fl)
    sheet.save(out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "v3_mining")
    ap.add_argument("--gold-mini-count", type=int, default=5500, help="Net-new Tier-A Gold candidates for v3-mini")
    ap.add_argument("--gold-full-count", type=int, default=10500, help="Net-new Tier-A Gold candidates for v3-full")
    ap.add_argument("--silver-count", type=int, default=15000, help="Disjoint Tier-B Silver clean short-caption items")
    ap.add_argument("--val-new-count", type=int, default=275, help="Unseen-lineage new validation items (plus 225 val_v2 = 500)")
    ap.add_argument("--max-per-mod-sil", type=int, default=2, help="Max items per (mod, canonical_silhouette)")
    ap.add_argument("--max-global-sil", type=int, default=6, help="Max items globally per canonical_silhouette")
    ap.add_argument("--max-per-mod-gold", type=int, default=65, help="Max items per mod in Tier-A Gold")
    ap.add_argument("--max-per-mod-silver", type=int, default=160, help="Max items per mod in Tier-B Silver")
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    data_root: Path = args.data_root
    out_dir: Path = args.out
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # ── STEP 0: Load frozen exclusion sets (v2 train/val, v2 rejected, ref test 56) ──
    v2_dir = data_root / "flux2_t2i_items_v2"
    excluded_shas: set[str] = set()
    frozen_val_dhashes: list[int] = []
    frozen_val_lineages: set[str] = set()
    v2_cat_counts = Counter()

    for split_name in ("train.jsonl", "val.jsonl"):
        p = v2_dir / split_name
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            excluded_shas.add(r["sha256"])
            cat = classify_category("", r.get("name_en", ""), r.get("mc_annotation_en", ""))
            v2_cat_counts[cat] += 1
            if split_name == "val.jsonl":
                im_p = v2_dir / r["image"]
                if im_p.is_file():
                    frozen_val_dhashes.append(compute_dhash64(np.array(Image.open(im_p).convert("RGBA"), dtype=np.uint8)))
                if r.get("project_id"):
                    frozen_val_lineages.add(f"proj:{r['project_id']}")
                if r.get("mod_slug"):
                    frozen_val_lineages.add(f"mod:{r['mod_slug']}")

    rej_path = data_root / "hdrepair_v5_v3_rejected_sprites_v2.jsonl"
    if rej_path.is_file():
        for line in rej_path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("sha256"):
                    excluded_shas.add(r["sha256"])

    # Reference-20261107 frozen test 56
    ref_root = data_root / "reference-20261107"
    ref_zips = [ref_root / "archives/high_quality_native16.zip", ref_root / "archives/reviewed_legacy_native16.zip"]
    ref_zip_objs = [zipfile.ZipFile(zp) for zp in ref_zips if zp.is_file()]
    ref_zip_maps = [{name: z for name in z.namelist()} for z in ref_zip_objs]

    def read_ref_png(rel: str) -> np.ndarray | None:
        for zmap in ref_zip_maps:
            if rel in zmap:
                raw = Image.open(io.BytesIO(zmap[rel].read(rel)))
                return to_native_16x16(raw)
        return None

    ref_test_p = ref_root / "manifests/native16_test.jsonl"
    if ref_test_p.is_file():
        for line in ref_test_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            arr = read_ref_png(r.get("target_file16") or r.get("target_file", ""))
            if arr is not None:
                excluded_shas.add(content_sha256(arr))
                frozen_val_dhashes.append(compute_dhash64(arr))
            prov = r.get("provenance") or {}
            if prov.get("project_id"):
                frozen_val_lineages.add(f"proj:{prov['project_id']}")
            if prov.get("mod_slug"):
                frozen_val_lineages.add(f"mod:{prov['mod_slug']}")

    print(
        f"[Init] Frozen exclusions: {len(excluded_shas)} SHAs, {len(frozen_val_dhashes)} val/test dHashes, "
        f"{len(frozen_val_lineages)} val/test lineages ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    funnel = Counter()
    seen_shas: set[str] = set(excluded_shas)
    seen_dhashes_exact: set[int] = set(frozen_val_dhashes)
    mod_sil_counts: Counter = Counter()
    global_sil_counts: Counter = Counter()
    candidates: list[dict] = []
    candidate_arrays: dict[str, np.ndarray] = {}

    frozen_val_dh_arr = np.array(frozen_val_dhashes, dtype=np.uint64)

    def near_frozen_val(dh: int) -> bool:
        if frozen_val_dh_arr.size == 0:
            return False
        xor = frozen_val_dh_arr ^ np.uint64(dh)
        # Fast popcount via numpy view uint8 lookup
        pop = POPCOUNT_LUT[xor.view(np.uint8)].reshape(-1, 8).sum(axis=1)
        return bool((pop <= 3).any())

    # ── STEP 1A: Curated reference-20261107 native16 train+val (deduped against v2 & ref_test) ──
    for mname in ("native16_train.jsonl", "native16_val.jsonl"):
        mp = ref_root / "manifests" / mname
        if not mp.is_file():
            continue
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            funnel["0_scanned_total"] += 1
            r = json.loads(line)
            prov = r.get("provenance") or {}
            proj = str(prov.get("project_id") or "")
            mod = str(prov.get("mod_slug") or r.get("source_family") or "ref_curated")
            if (proj and f"proj:{proj}" in frozen_val_lineages) or (mod and f"mod:{mod}" in frozen_val_lineages):
                funnel["drop_val_lineage"] += 1
                continue
            arr = read_ref_png(r.get("target_file16") or r.get("target_file", ""))
            if arr is None:
                funnel["drop_missing_png"] += 1
                continue
            arr = normalize_rgba16(arr)
            q = pixel_quality_metrics(arr)
            if not q["ok"]:
                funnel["drop_quality_gate"] += 1
                continue
            sha = content_sha256(arr)
            if sha in seen_shas:
                funnel["drop_exact_dup"] += 1
                continue
            dh = compute_dhash64(arr)
            if dh in seen_dhashes_exact or near_frozen_val(dh):
                funnel["drop_dhash_dup"] += 1
                continue
            sil = silhouette_hash_canonical(arr)
            if mod_sil_counts[(mod, sil)] >= args.max_per_mod_sil or global_sil_counts[sil] >= args.max_global_sil:
                funnel["drop_recolor_spam"] += 1
                continue
            seen_shas.add(sha)
            seen_dhashes_exact.add(dh)
            mod_sil_counts[(mod, sil)] += 1
            global_sil_counts[sil] += 1

            short_hint = str(r.get("caption_short") or "").strip()
            cat = classify_category("", short_hint, str(r.get("caption_detailed") or ""))
            silver_cap = clean_silver_caption(short_hint, "")
            funnel["1_survived_pool"] += 1
            candidate_arrays[sha] = arr
            candidates.append(
                {
                    "sha256": sha,
                    "source": f"ref20261107_{mname.replace('.jsonl', '')}",
                    "project_id": proj,
                    "mod_slug": mod,
                    "file_name": short_hint,
                    "hint_en": short_hint,
                    "pv_factual": "",
                    "silver_caption": silver_cap,
                    "category": cat,
                    "silhouette": sil,
                    "quality": q,
                    "priority_bonus": 0.15,
                }
            )

    for z in ref_zip_objs:
        z.close()
    print(f"[Ref20261107] Survived {len(candidates)} unique curated items ({time.perf_counter() - t0:.1f}s)", flush=True)

    # ── STEP 1B: Stream all 552,357 `type=='item'` rows from `mc_text2image32_wl` in vectorized chunks ──
    wl_dir = data_root / "build/mc_text2image32_wl"
    meta = pd.read_parquet(wl_dir / "metadata.parquet", columns=["index", "file_name", "type", "project_id", "mod_slug"])
    fp = pd.read_parquet(wl_dir / "filename_prompts.parquet", columns=["index", "prompt_0"])
    pv = pd.read_parquet(wl_dir / "prompt_views.parquet", columns=["index", "prompt_0"])
    item_df = meta[meta["type"] == "item"].merge(fp, on="index", how="left").merge(pv, on="index", how="left", suffixes=("_fn", "_pv"))
    total_rows = len(meta)
    del meta, fp, pv

    # Stream in ascending mmap index order for fast sequential disk reads;
    # silhouette-cap is applied AFTER sorting surviving candidates by quality score!
    item_df = item_df.sort_values("index").reset_index(drop=True)
    mm = np.memmap(wl_dir / "images.uint8.mmap", dtype=np.uint8, mode="r", shape=(total_rows, 32, 32, 4))

    chunk_sz = 16384
    n_items = len(item_df)
    print(f"[WL] Sequentially scanning {n_items:,} item rows from mc_text2image32_wl in chunks of {chunk_sz}...", flush=True)

    indices_all = item_df["index"].to_numpy(dtype=np.int64)
    fnames_all = item_df["file_name"].fillna("").astype(str).tolist()
    projs_all = item_df["project_id"].fillna("").astype(str).tolist()
    mods_all = item_df["mod_slug"].fillna("").astype(str).tolist()
    fn_all = item_df["prompt_0_fn"].fillna("").astype(str).tolist()
    pv_all = item_df["prompt_0_pv"].fillna("").astype(str).tolist()

    for start in range(0, n_items, chunk_sz):
        end = min(start + chunk_sz, n_items)
        idx_chunk = indices_all[start:end]
        # Read contiguous slice from mmap and slice locally for pure sequential I/O!
        lo, hi = int(idx_chunk[0]), int(idx_chunk[-1]) + 1
        rel_idx = idx_chunk - lo
        imgs32 = np.asarray(mm[lo:hi])[rel_idx]  # (C, 32, 32, 4)

        # Vectorized fast pre-filter: exact 2x2 lossless native16 + fg pixel range 18..232
        sub00 = imgs32[:, 0::2, 0::2, :]
        is_n16 = (
            (sub00 == imgs32[:, 0::2, 1::2, :]).all(axis=(1, 2, 3))
            & (sub00 == imgs32[:, 1::2, 0::2, :]).all(axis=(1, 2, 3))
            & (sub00 == imgs32[:, 1::2, 1::2, :]).all(axis=(1, 2, 3))
        )
        fg_counts = (sub00[..., 3] >= 128).sum(axis=(1, 2))
        fast_ok = is_n16 & (fg_counts >= 18) & (fg_counts <= 232)

        funnel["0_scanned_total"] += (end - start)
        funnel["drop_not_native16_or_fg"] += int((~fast_ok).sum())

        good_positions = np.nonzero(fast_ok)[0]
        for pos in good_positions:
            gi = start + int(pos)
            fn = fnames_all[gi]
            mod = mods_all[gi]
            proj = projs_all[gi]

            if BAD_MOD_RE.search(mod) or BAD_FILENAME_RE.search(fn):
                funnel["drop_bad_filename_or_part"] += 1
                continue
            if (proj and f"proj:{proj}" in frozen_val_lineages) or (mod and f"mod:{mod}" in frozen_val_lineages):
                funnel["drop_val_lineage"] += 1
                continue

            arr = normalize_rgba16(sub00[pos])
            q = pixel_quality_metrics(arr)
            if not q["ok"]:
                funnel["drop_quality_gate"] += 1
                continue

            sha = content_sha256(arr)
            if sha in seen_shas:
                funnel["drop_exact_dup"] += 1
                continue
            dh = compute_dhash64(arr)
            if dh in seen_dhashes_exact or near_frozen_val(dh):
                funnel["drop_dhash_dup"] += 1
                continue

            seen_shas.add(sha)
            seen_dhashes_exact.add(dh)

            fn_p = fn_all[gi]
            pv_p = pv_all[gi]
            cat = classify_category(fn, fn_p, pv_p)
            silver_cap = clean_silver_caption(fn_p, pv_p)
            sil = silhouette_hash_canonical(arr)
            funnel["1_unique_quality_ok"] += 1
            candidate_arrays[sha] = arr
            candidates.append(
                {
                    "sha256": sha,
                    "source": "mc_text2image32_wl",
                    "wl_index": int(idx_chunk[pos]),
                    "project_id": proj,
                    "mod_slug": mod,
                    "file_name": fn,
                    "hint_en": fn_p,
                    "pv_factual": pv_p,
                    "silver_caption": silver_cap,
                    "category": cat,
                    "silhouette": sil,
                    "quality": q,
                    "priority_bonus": 0.05 if silver_cap else 0.0,
                }
            )

        if (start // chunk_sz) % 8 == 0 or end == n_items:
            print(
                f"  scanned {end:,}/{n_items:,} | unique_ok={len(candidates):,} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    del mm, item_df

    # ── STEP 1C: Quality-ranked canonical silhouette-hash anti-recolor-spam cap ──
    # Sort best-shaded & cleanest candidates first (with deterministic hash jitter for mod diversity)
    candidates.sort(
        key=lambda x: -(
            x["quality"]["score"]
            + x["priority_bonus"]
            + (int(x["sha256"][:6], 16) / float(0xFFFFFF)) * 0.15
        )
    )
    filtered_candidates: list[dict] = []
    mod_sil_counts = Counter()
    global_sil_counts = Counter()
    for c in candidates:
        mod_key = c["project_id"] or c["mod_slug"] or "unknown"
        sil = c["silhouette"]
        if mod_sil_counts[(mod_key, sil)] >= args.max_per_mod_sil or global_sil_counts[sil] >= args.max_global_sil:
            funnel["drop_recolor_spam"] += 1
            continue
        mod_sil_counts[(mod_key, sil)] += 1
        global_sil_counts[sil] += 1
        filtered_candidates.append(c)
    candidates = filtered_candidates
    funnel["2_survived_after_sil_cap"] = len(candidates)
    print(
        f"[SilCap] Kept {len(candidates):,} diverse items (dropped {funnel['drop_recolor_spam']:,} recolor/template clones) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # ── STEP 2: Reserve unseen-lineage `val_v3_new` (275 items across clean unseen mods) ──
    # Group candidates by lineage (proj/mod) and pick ~50-80 medium mods exclusively for val_v3_new
    by_lineage: dict[str, list[dict]] = defaultdict(list)
    for c in candidates:
        lk = f"proj:{c['project_id']}" if c["project_id"] else (f"mod:{c['mod_slug']}" if c["mod_slug"] else f"sha:{c['sha256'][:10]}")
        c["lineage_key"] = lk
        by_lineage[lk].append(c)

    # Pick dedicated val lineages (small/medium mods with 2..15 items, high quality, stratified across categories)
    val_candidates_pool: list[dict] = []
    val_lineages: set[str] = set()
    small_lineages = [lk for lk, rows in by_lineage.items() if 2 <= len(rows) <= 12 and not lk.startswith("sha:")]
    rng.shuffle(small_lineages)
    val_cat_counts = Counter()
    val_per_cat_cap = max(20, math.ceil(args.val_new_count / 12))

    for lk in small_lineages:
        if len(val_candidates_pool) >= args.val_new_count:
            break
        rows = sorted(by_lineage[lk], key=lambda x: -(x["quality"]["score"] + x["priority_bonus"]))
        # Take up to 4 top items from this unseen mod, reserving the ENTIRE mod out of training!
        picked = [r for r in rows if r["quality"]["colors"] >= 6 and val_cat_counts[r["category"]] < val_per_cat_cap][:4]
        if not picked:
            continue
        val_lineages.add(lk)
        for r in picked:
            if len(val_candidates_pool) < args.val_new_count:
                val_candidates_pool.append(r)
                val_cat_counts[r["category"]] += 1

    train_candidates = [c for c in candidates if c["lineage_key"] not in val_lineages]
    print(
        f"[Split] Reserved {len(val_candidates_pool)} val_v3_new items across {len(val_lineages)} unseen lineages; "
        f"{len(train_candidates):,} train candidates remain.",
        flush=True,
    )

    # ── STEP 3: Category-balanced stratified selection for Tier-A Gold (mini 5.5K & full 10.5K) ──
    def select_stratified(
        pool: list[dict],
        target_n: int,
        max_per_mod: int,
        require_silver_cap: bool = False,
        min_colors: int = 6,
        exclude_shas: set[str] | None = None,
    ) -> list[dict]:
        ex = exclude_shas or set()
        by_cat: dict[str, list[dict]] = defaultdict(list)
        for c in pool:
            if c["sha256"] in ex:
                continue
            if c["quality"]["colors"] < min_colors:
                continue
            if require_silver_cap and not c.get("silver_caption"):
                continue
            by_cat[c["category"]].append(c)

        # Rank within each category by aesthetic richness + slight deterministic jitter for diversity
        for cat, rows in by_cat.items():
            rows.sort(
                key=lambda x: -(
                    x["quality"]["score"]
                    + x["priority_bonus"]
                    + (int(x["sha256"][:6], 16) / float(0xFFFFFF)) * 0.12
                )
            )

        selected: list[dict] = []
        sel_shas: set[str] = set()
        mod_cnt = Counter()

        # Pass 1: proportional category quotas
        for cat, weight in TIER_A_WEIGHTS.items():
            quota = int(round(target_n * weight))
            taken = 0
            for c in by_cat.get(cat, []):
                if taken >= quota:
                    break
                mk = c["lineage_key"]
                if mod_cnt[mk] >= max_per_mod:
                    continue
                selected.append(c)
                sel_shas.add(c["sha256"])
                mod_cnt[mk] += 1
                taken += 1

        # Pass 2: round-robin backfill across non-ingot/non-misc categories first, then all categories
        if len(selected) < target_n:
            cat_order = [k for k in TIER_A_WEIGHTS if k not in ("ore_gem_ingot", "misc_unique")] + ["ore_gem_ingot", "misc_unique"]
            ptrs = {k: 0 for k in cat_order}
            while len(selected) < target_n:
                progressed = False
                for cat in cat_order:
                    if len(selected) >= target_n:
                        break
                    rows = by_cat.get(cat, [])
                    while ptrs[cat] < len(rows):
                        c = rows[ptrs[cat]]
                        ptrs[cat] += 1
                        if c["sha256"] in sel_shas or mod_cnt[c["lineage_key"]] >= max_per_mod:
                            continue
                        selected.append(c)
                        sel_shas.add(c["sha256"])
                        mod_cnt[c["lineage_key"]] += 1
                        progressed = True
                        break
                if not progressed:
                    break
        return selected

    # Select Gold full (10,500), and Gold mini (5,500) as a clean category-balanced prefix/subset!
    gold_mini = select_stratified(
        train_candidates,
        target_n=args.gold_mini_count,
        max_per_mod=max(35, args.max_per_mod_gold // 2 + 10),
        require_silver_cap=False,
        min_colors=6,
    )
    gold_mini_shas = {c["sha256"] for c in gold_mini}
    gold_extra = select_stratified(
        train_candidates,
        target_n=max(0, args.gold_full_count - len(gold_mini)),
        max_per_mod=args.max_per_mod_gold,
        require_silver_cap=False,
        min_colors=6,
        exclude_shas=gold_mini_shas,
    )
    gold_full = gold_mini + gold_extra
    gold_full_shas = {c["sha256"] for c in gold_full}

    # Select Silver (15,000) strictly disjoint from Gold full AND requiring clean English Silver caption!
    silver = select_stratified(
        train_candidates,
        target_n=args.silver_count,
        max_per_mod=args.max_per_mod_silver,
        require_silver_cap=True,
        min_colors=5,
        exclude_shas=gold_full_shas,
    )

    # ── STEP 4: Export native 16x16 Straight-RGBA PNGs + JSONL manifests ──
    all_exported = val_candidates_pool + gold_full + silver
    for c in all_exported:
        sha = c["sha256"]
        p = img_dir / f"{sha}.png"
        if not p.is_file():
            Image.fromarray(candidate_arrays[sha], mode="RGBA").save(p)
        c["image"] = f"images/{sha}.png"

    def write_jsonl(path: Path, rows: list[dict]):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "tier_a_gold_candidates_mini.jsonl", gold_mini)
    write_jsonl(out_dir / "tier_a_gold_candidates_full.jsonl", gold_full)
    write_jsonl(out_dir / "tier_b_silver.jsonl", silver)
    write_jsonl(out_dir / "val_v3_new.jsonl", val_candidates_pool)

    # ── STEP 5: Render visual audit sheets + full quantitative report ──
    render_category_audit_sheet(
        gold_mini,
        img_dir,
        out_dir / "audit_tier_a_by_category.png",
        title=f"v3-mini Tier-A Gold Candidates ({len(gold_mini):,} net-new items) — 8 random per category",
        per_cat=8,
    )
    render_silver_audit_sheet(silver, img_dir, out_dir / "audit_tier_b_silver_sample.png", count=64)

    def cat_breakdown(rows: list[dict]) -> dict[str, int]:
        return dict(sorted(Counter(r["category"] for r in rows).items(), key=lambda kv: -kv[1]))

    def src_breakdown(rows: list[dict]) -> dict[str, int]:
        return dict(Counter(r["source"] for r in rows))

    # Sanity verification: 0 overlap with excluded_shas or across splits
    val_shas = {r["sha256"] for r in val_candidates_pool}
    silver_shas = {r["sha256"] for r in silver}
    assert not (gold_full_shas & excluded_shas), "LEAKAGE: gold overlaps v2/test!"
    assert not (silver_shas & excluded_shas), "LEAKAGE: silver overlaps v2/test!"
    assert not (val_shas & excluded_shas), "LEAKAGE: val_v3_new overlaps v2/test!"
    assert not (gold_full_shas & silver_shas), "OVERLAP: gold & silver!"
    assert not (gold_full_shas & val_shas), "OVERLAP: gold & val!"
    assert not (silver_shas & val_shas), "OVERLAP: silver & val!"

    report = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "funnel": dict(funnel),
        "frozen_exclusions": {
            "shas": len(excluded_shas),
            "val_test_dhashes": len(frozen_val_dhashes),
            "val_test_lineages": len(frozen_val_lineages),
        },
        "survived_pool_total": len(candidates),
        "survived_with_clean_silver_caption": sum(1 for c in train_candidates if c.get("silver_caption")),
        "counts": {
            "v2_existing_gold": sum(v2_cat_counts.values()),
            "tier_a_gold_mini_new": len(gold_mini),
            "tier_a_gold_full_new": len(gold_full),
            "tier_b_silver": len(silver),
            "val_v3_new": len(val_candidates_pool),
            "v3_mini_total_train": 4284 + len(gold_mini) + len(silver),
            "v3_full_total_train": 4284 + len(gold_full) + len(silver),
        },
        "sources": {
            "gold_mini": src_breakdown(gold_mini),
            "gold_full": src_breakdown(gold_full),
            "silver": src_breakdown(silver),
            "val_v3_new": src_breakdown(val_candidates_pool),
        },
        "categories": {
            "v2_existing": dict(sorted(v2_cat_counts.items(), key=lambda kv: -kv[1])),
            "gold_mini_new": cat_breakdown(gold_mini),
            "gold_full_new": cat_breakdown(gold_full),
            "silver": cat_breakdown(silver),
            "val_v3_new": cat_breakdown(val_candidates_pool),
        },
        "leakage_checks_passed": True,
    }
    (out_dir / "mining_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== M1 MINING COMPLETE ===", flush=True)
    print(json.dumps(report["counts"], indent=2), flush=True)
    print("Categories (gold_mini_new):", report["categories"]["gold_mini_new"], flush=True)
    print("Categories (silver):", report["categories"]["silver"], flush=True)
    print(f"Report -> {out_dir / 'mining_report.json'}", flush=True)


# Lookup table for ultra-fast uint8 popcount
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


if __name__ == "__main__":
    main()
