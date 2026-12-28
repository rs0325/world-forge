"""Ported/Adapted from mc-blueprint-blockdata/src/mcblockdata/classification.py (MIT License).

ブロック ID と server JAR タグから材質・形状・ファミリー・風化連鎖・
銅 4 段階酸化連鎖（既定 ``waxed_*`` 出力）を分類する。
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from worldforge.blockdata.jars import read_server_entries
from worldforge.blockdata.texture_metrics import (
    estimate_visual_attributes,
    load_bundled_face_visual_attributes,
    load_bundled_visual_attributes,
)
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION

MATERIALS: tuple[str, ...] = (
    "stone",
    "brick",
    "wood",
    "plaster",
    "terracotta",
    "concrete",
    "metal",
    "glass",
    "soil",
    "sand",
    "plant",
    "wool",
    "ice_snow",
    "ore",
    "mineral",
    "light",
    "liquid",
    "other",
)

SHAPES: tuple[str, ...] = (
    "full",
    "stairs",
    "slab",
    "wall",
    "fence",
    "fence_gate",
    "pane",
    "door",
    "trapdoor",
    "button",
    "pressure_plate",
    "sign",
    "hanging_sign",
    "carpet",
    "rail",
    "plant",
    "fluid",
)

VARIANTS: tuple[tuple[str, str], ...] = (
    ("_hanging_sign", "hanging_sign"),
    ("_pressure_plate", "pressure_plate"),
    ("_fence_gate", "fence_gate"),
    ("_trapdoor", "trapdoor"),
    ("_stairs", "stairs"),
    ("_slab", "slab"),
    ("_wall", "wall"),
    ("_fence", "fence"),
    ("_pane", "pane"),
    ("_door", "door"),
    ("_button", "button"),
    ("_sign", "sign"),
    ("_carpet", "carpet"),
)

# 銅 4 段階酸化連鎖テーブル（unaffected, exposed, weathered, oxidized）
COPPER_OXIDATION_STAGES: tuple[str, ...] = (
    "unaffected",
    "exposed",
    "weathered",
    "oxidized",
)

SEMANTIC_TEXTURES: tuple[str, ...] = (
    "brick",
    "tile",
    "cobbled",
    "polished",
    "cut",
    "chiseled",
    "rough",
    "planks",
    "log",
    "metallic",
    "matte",
    "fabric",
    "glass",
    "organic",
    "other",
)

SEMANTIC_USAGES: tuple[str, ...] = (
    "wall",
    "roof",
    "floor",
    "foundation",
    "trim",
    "glazing",
    "decor",
)

DEGRADATION_KINDS: tuple[str, ...] = (
    "none",
    "oxidation",
    "cracked",
    "mossy",
    "red_rust",
)

DEGRADATION_STAGES: tuple[str, ...] = (
    "clean",
    "exposed",
    "weathered",
    "oxidized",
    "cracked",
    "mossy",
    "red_rust",
)

_WOOD_SUB_SPECIES: tuple[str, ...] = (
    "pale_oak",
    "dark_oak",
    "oak",
    "spruce",
    "birch",
    "jungle",
    "acacia",
    "mangrove",
    "cherry",
    "crimson",
    "warped",
    "bamboo",
    "poplar",
)

_COPPER_UNWAXED_CHAINS: tuple[tuple[str, str, str, str], ...] = (
    ("copper_block", "exposed_copper", "weathered_copper", "oxidized_copper"),
    ("cut_copper", "exposed_cut_copper", "weathered_cut_copper", "oxidized_cut_copper"),
    (
        "cut_copper_stairs",
        "exposed_cut_copper_stairs",
        "weathered_cut_copper_stairs",
        "oxidized_cut_copper_stairs",
    ),
    (
        "cut_copper_slab",
        "exposed_cut_copper_slab",
        "weathered_cut_copper_slab",
        "oxidized_cut_copper_slab",
    ),
    ("chiseled_copper", "exposed_chiseled_copper", "weathered_chiseled_copper", "oxidized_chiseled_copper"),
    ("copper_grate", "exposed_copper_grate", "weathered_copper_grate", "oxidized_copper_grate"),
    ("copper_bulb", "exposed_copper_bulb", "weathered_copper_bulb", "oxidized_copper_bulb"),
    ("copper_door", "exposed_copper_door", "weathered_copper_door", "oxidized_copper_door"),
    ("copper_trapdoor", "exposed_copper_trapdoor", "weathered_copper_trapdoor", "oxidized_copper_trapdoor"),
    ("copper_bars", "exposed_copper_bars", "weathered_copper_bars", "oxidized_copper_bars"),
    ("copper_chain", "exposed_copper_chain", "weathered_copper_chain", "oxidized_copper_chain"),
    ("copper_chest", "exposed_copper_chest", "weathered_copper_chest", "oxidized_copper_chest"),
    (
        "copper_golem_statue",
        "exposed_copper_golem_statue",
        "weathered_copper_golem_statue",
        "oxidized_copper_golem_statue",
    ),
    ("copper_lantern", "exposed_copper_lantern", "weathered_copper_lantern", "oxidized_copper_lantern"),
    ("lightning_rod", "exposed_lightning_rod", "weathered_lightning_rod", "oxidized_lightning_rod"),
)

_COPPER_PATH_INDEX: dict[str, tuple[tuple[str, str, str, str], int, bool]] = {}
for _chain in _COPPER_UNWAXED_CHAINS:
    for _stage_idx, _name in enumerate(_chain):
        _COPPER_PATH_INDEX[_name] = (_chain, _stage_idx, False)
        _COPPER_PATH_INDEX[f"waxed_{_name}"] = (_chain, _stage_idx, True)


def copper_oxidation_chain(
    block_id: str,
    *,
    waxed: bool = True,
) -> tuple[str, str, str, str] | None:
    """銅系ブロックの 4 段階酸化連鎖を返す（既定は建築劣化を防ぐ ``waxed_*`` 出力）。"""
    namespace, sep, path = block_id.partition(":")
    if not sep:
        namespace, path = "minecraft", namespace
    entry = _COPPER_PATH_INDEX.get(path)
    if entry is None:
        return None
    chain, _, _ = entry
    prefix = "waxed_" if waxed else ""
    return (
        f"{namespace}:{prefix}{chain[0]}",
        f"{namespace}:{prefix}{chain[1]}",
        f"{namespace}:{prefix}{chain[2]}",
        f"{namespace}:{prefix}{chain[3]}",
    )


def copper_oxidation_stage(block_id: str) -> tuple[str, bool] | None:
    """銅系ブロックの ``(酸化段階名, waxedフラグ)`` を返す。非銅系は None。"""
    _, sep, path = block_id.partition(":")
    if not sep:
        path = block_id
    entry = _COPPER_PATH_INDEX.get(path)
    if entry is None:
        return None
    _, stage_idx, is_waxed = entry
    return COPPER_OXIDATION_STAGES[stage_idx], is_waxed


_UNCONSTRUCTIBLE = frozenset({
    "air", "cave_air", "void_air", "barrier", "bedrock", "budding_amethyst",
    "command_block", "chain_command_block", "repeating_command_block", "end_gateway",
    "end_portal", "end_portal_frame", "jigsaw", "light", "petrified_oak_slab", "player_head",
    "player_wall_head", "reinforced_deepslate",
    "spawner", "trial_spawner", "vault", "suspicious_gravel", "suspicious_sand",
    "test_block", "test_instance_block",
})

# 26.4.1 のアイテムレジストリと、設置・成長・状態操作で別 ID になるブロックを照合した。
_INDIRECT_PLACEMENT = frozenset({
    "attached_melon_stem", "attached_pumpkin_stem", "bamboo_sapling", "beetroots",
    "big_dripleaf_stem", "bubble_column", "carrots", "cave_vines", "cave_vines_plant",
    "chorus_plant", "cocoa", "dirt_path", "farmland", "fire", "frogspawn", "frosted_ice",
    "kelp_plant", "lava", "lava_cauldron", "melon_stem", "moving_piston",
    "nether_portal", "piston_head", "pitcher_crop", "potatoes", "powder_snow",
    "powder_snow_cauldron", "pumpkin_stem", "redstone_wire", "soul_fire",
    "sweet_berry_bush", "tall_seagrass", "torchflower_crop", "tripwire",
    "twisting_vines_plant", "water", "water_cauldron", "weeping_vines_plant", "wheat",
})


def survival_metadata(block_id: str) -> dict[str, bool]:
    """ブロックのアイテム入手可否と、現地で作る手段を含む建築可否を返す。"""
    path = block_id.removeprefix("minecraft:")
    constructible = path not in _UNCONSTRUCTIBLE and not path.startswith(("infested_", "structure_"))
    indirect = path in _INDIRECT_PLACEMENT or path.startswith("potted_") or path.endswith(
        ("_wall_sign", "_wall_hanging_sign", "_wall_banner", "_wall_head", "_wall_skull",
         "wall_torch", "_coral_wall_fan", "candle_cake")
    )
    return {"obtainable": constructible and not indirect, "constructible": constructible}


def placement_metadata(block_id: str, blocks: Mapping[str, Any]) -> dict[str, Any]:
    """配置制約用の属性を既存の見た目分類と独立して生成する。"""
    metadata: dict[str, Any] = {"survivalMeta": survival_metadata(block_id)}
    if not block_id.startswith("minecraft:"):
        return metadata

    path = block_id.removeprefix("minecraft:")
    copper = _COPPER_PATH_INDEX.get(path)
    if copper is not None:
        chain, stage, waxed = copper
        degrading = f"minecraft:{chain[stage]}"
        stable = f"minecraft:waxed_{chain[stage]}"
        metadata["oxidation"] = {
            "stage": COPPER_OXIDATION_STAGES[stage],
            "waxed": waxed,
            "waxedChain": [f"minecraft:waxed_{name}" for name in chain],
        }
        if stable in blocks and degrading in blocks:
            dynamic = {
                "kind": "copper_oxidation", "stableBlock": stable, "degradingBlock": degrading,
            }
            if not waxed and stage + 1 < len(chain):
                next_id = f"minecraft:{chain[stage + 1]}"
                if next_id in blocks:
                    dynamic["nextBlock"] = next_id
            metadata["dynamicDegradation"] = dynamic
    elif path.endswith(("_coral", "_coral_block", "_coral_fan", "_coral_wall_fan")):
        live = f"minecraft:{path.removeprefix('dead_')}"
        dead = f"minecraft:dead_{path.removeprefix('dead_')}"
        if live in blocks and dead in blocks:
            metadata["dynamicDegradation"] = {
                "kind": "coral_dry", "stableBlock": dead, "degradingBlock": live,
            }
    elif path.endswith("_leaves"):
        metadata["dynamicDegradation"] = {
            "kind": "leaf_decay", "stableBlock": block_id, "degradingBlock": block_id,
            "stateProperty": "persistent", "stableValue": "true", "degradingValue": "false",
        }
    elif path in {"ice", "frosted_ice"}:
        metadata["dynamicDegradation"] = {"kind": "ice_melt", "degradingBlock": block_id}
    return metadata


def classify_blocks(
    blocks: dict[str, dict[str, Any]],
    server_jar: Path | None = None,
    *,
    minecraft_version: str = DEFAULT_MINECRAFT_VERSION,
    block_tags: Mapping[str, set[str]] | None = None,
) -> dict[str, dict[str, str]]:
    """ブロック辞書へ材質・形状・ファミリー・風化・銅酸化連鎖を付与しファミリー辞書を返す。"""
    tags = block_tags if block_tags is not None else (
        read_block_tags(server_jar) if server_jar is not None else {}
    )
    tagged: dict[str, set[str]] = defaultdict(set)
    for tag, block_ids in tags.items():
        for block_id in block_ids:
            tagged[block_id].add(tag)

    families: dict[str, dict[str, str]] = defaultdict(dict)
    family_bases: dict[str, str | None] = {}
    for block_id, block in blocks.items():
        path = block_id.partition(":")[2]
        shape, base = _shape_and_base(path)
        material = _material(path, tagged[block_id])
        block.update(material=material, shape=shape)
        sub_material = _sub_material(path)
        if sub_material:
            block["subMaterial"] = sub_material

        for suffix, _ in VARIANTS:
            if path.endswith(suffix):
                namespace = block_id.partition(":")[0]
                full_id = next(
                    (
                        f"{namespace}:{candidate}"
                        for candidate in _full_candidates(base)
                        if f"{namespace}:{candidate}" in blocks
                    ),
                    None,
                )
                family_name = full_id.partition(":")[2] if full_id else base
                families[family_name][shape] = block_id
                family_bases[family_name] = full_id
                break

        weathering = _weathering(path, blocks)
        if weathering:
            block["weathering"] = weathering

        block.update(placement_metadata(block_id, blocks))

    for family_id, family in families.items():
        full_id = family_bases[family_id]
        if full_id and full_id in blocks:
            family.setdefault("full", full_id)
        if len(family) < 2:
            continue
        for _, bid in family.items():
            blocks[bid]["family"] = family_id
            if full_id:
                blocks[bid]["material"] = blocks[full_id]["material"]
    resolved_families = {key: value for key, value in sorted(families.items()) if len(value) > 1}
    for block_id, block in blocks.items():
        block["attributes"] = extract_semantic_attributes(
            block_id,
            block,
            resolved_families,
            minecraft_version=minecraft_version,
        )
    return resolved_families


def _extract_block_median_oklab(block: Mapping[str, Any]) -> tuple[float, float, float] | None:
    faces = block.get("faces")
    if not isinstance(faces, Mapping):
        return None
    side = [
        faces[f]["median"]
        for f in ("north", "south", "east", "west")
        if f in faces and isinstance(faces[f], Mapping) and "median" in faces[f]
    ]
    pool = (
        side
        if side
        else [v["median"] for v in faces.values() if isinstance(v, Mapping) and "median" in v]
    )
    if not pool:
        return None
    n = float(len(pool))
    return (
        sum(float(v[0]) for v in pool) / n,
        sum(float(v[1]) for v in pool) / n,
        sum(float(v[2]) for v in pool) / n,
    )


def extract_semantic_attributes(
    block_id: str,
    block: Mapping[str, Any],
    families: Mapping[str, Mapping[str, str]] | None = None,
    *,
    visual_attributes: Mapping[str, Any] | None = None,
    minecraft_version: str = DEFAULT_MINECRAFT_VERSION,
) -> dict[str, Any]:
    """ブロック定義とファミリー情報から意味属性および視覚・質感 9 属性を抽出する。

    実 JAR 生成と代表生成で 100% 同一関数を使用し、個別ブロック ID の例外分岐を持たない。
    同梱数値統計 JSON が存在する場合は実測値を優先適用し、未収録ブロックは規則推定へフォールバックする。
    """
    _, sep, path = block_id.partition(":")
    if not sep:
        path = block_id
    material = str(block.get("material", "other"))
    shape = str(block.get("shape", "full"))
    family_name = block.get("family")
    family_members = families.get(str(family_name), {}) if (families and family_name) else {}

    sub_material = _extract_semantic_sub_material(path, material)
    texture = _extract_semantic_texture(path, material, shape)
    usages = _extract_semantic_usages(material, shape, texture, sub_material, family_members)
    degradation = _extract_semantic_degradation(block_id, path, block)

    if visual_attributes is not None:
        visual = dict(visual_attributes)
        visual.setdefault("minecraftVersion", minecraft_version)
    else:
        bundled_ver, bundled_map = load_bundled_visual_attributes(minecraft_version)
        bundled_entry = bundled_map.get(block_id)
        if bundled_entry is not None:
            visual = {
                "processingLevel": float(bundled_entry["processingLevel"]),
                "patternRegularity": float(bundled_entry["patternRegularity"]),
                "surfaceRoughness": float(bundled_entry["surfaceRoughness"]),
                "patternScale": float(bundled_entry["patternScale"]),
                "directionality": {
                    "kind": str(bundled_entry["directionality"]["kind"]),
                    "strength": float(bundled_entry["directionality"]["strength"]),
                },
                "visualComplexity": float(bundled_entry["visualComplexity"]),
                "metallicGloss": float(bundled_entry["metallicGloss"]),
                "borderProminence": float(bundled_entry["borderProminence"]),
                "themeAffinity": {
                    str(k): float(v) for k, v in bundled_entry["themeAffinity"].items()
                },
                "visualAttributeSource": str(bundled_entry["visualAttributeSource"]),
                "minecraftVersion": bundled_ver,
            }
            _, bundled_faces = load_bundled_face_visual_attributes(minecraft_version)
            face_entry = bundled_faces.get(block_id)
            if face_entry:
                visual["faceAttributes"] = {
                    str(fk): list(fv) if isinstance(fv, tuple) else dict(fv)
                    for fk, fv in face_entry.items()
                }
        else:
            visual = estimate_visual_attributes(
                material=material,
                sub_material=sub_material,
                texture=texture,
                degradation_kind=str(degradation["kind"]),
                degradation_stage=str(degradation["stage"]),
                median_oklab=_extract_block_median_oklab(block),
                minecraft_version=minecraft_version,
            )

    return {
        "subMaterial": sub_material,
        "texture": texture,
        "usages": usages,
        "degradation": degradation,
        **visual,
    }


def _extract_semantic_sub_material(path: str, material: str) -> str | None:
    if material == "metal":
        if "copper" in path:
            return "copper"
        if "netherite" in path:
            return "netherite"
        if "gold" in path or "bell" in path:
            return "gold"
        if any(tok in path for tok in ("iron", "anvil", "chain", "hopper", "cauldron", "rail")):
            return "iron"
        return None

    if material in {"stone", "brick", "mineral"}:
        for key, sub in (
            ("deepslate", "deepslate"),
            ("blackstone", "blackstone"),
            ("andesite", "andesite"),
            ("granite", "granite"),
            ("diorite", "diorite"),
            ("tuff", "tuff"),
            ("sandstone", "sandstone"),
            ("prismarine", "prismarine"),
            ("quartz", "quartz"),
            ("calcite", "calcite"),
            ("basalt", "basalt"),
            ("obsidian", "obsidian"),
            ("mud_brick", "mud"),
            ("nether_brick", "nether"),
            ("netherrack", "nether"),
            ("end_stone", "end_stone"),
            ("purpur", "purpur"),
            ("cobble", "cobblestone"),
            ("amethyst", "amethyst"),
            ("diamond", "diamond"),
            ("emerald", "emerald"),
            ("lapis", "lapis"),
            ("coal", "coal"),
            ("redstone", "redstone"),
            ("dripstone", "dripstone"),
        ):
            if key in path:
                return sub
        if "stone" in path:
            return "stone"
        if "brick" in path:
            return "clay_brick"
        return None

    if material == "wood":
        for species in _WOOD_SUB_SPECIES:
            if path.startswith(f"{species}_") or f"_{species}_" in path or path == species:
                return species
        return None

    if material == "terracotta":
        return "glazed_terracotta" if "glazed" in path else "terracotta"
    if material == "concrete":
        return "concrete_powder" if "powder" in path else "concrete"
    if material == "glass":
        if "tinted" in path:
            return "tinted_glass"
        if "stained" in path:
            return "stained_glass"
        return "clear_glass"
    if material == "wool":
        return "carpet" if "carpet" in path else "wool"
    if material == "ice_snow":
        return "snow" if "snow" in path else "ice"
    return None


def _extract_semantic_texture(path: str, material: str, shape: str) -> str:
    if "tile" in path:
        return "tile"
    if "brick" in path:
        return "brick"
    if "cobble" in path:
        return "cobbled"
    if "chiseled" in path:
        return "chiseled"
    if "polished" in path or "smooth" in path:
        return "polished"
    if "cut" in path:
        return "cut"
    if "planks" in path or (
        material == "wood"
        and shape
        in {
            "stairs",
            "slab",
            "fence",
            "fence_gate",
            "door",
            "trapdoor",
            "sign",
            "hanging_sign",
            "button",
            "pressure_plate",
        }
    ):
        return "planks"
    if any(tok in path for tok in ("log", "stem", "hyphae")) or path.endswith("_wood"):
        return "log"
    if material == "metal":
        return "metallic"
    if material == "glass":
        return "glass"
    if material == "wool":
        return "fabric"
    if material in {"concrete", "terracotta", "plaster"}:
        return "matte"
    if material in {"plant", "soil"}:
        return "organic"
    if material in {"stone", "sand", "ore", "ice_snow"}:
        return "rough"
    if material == "mineral":
        return "polished" if any(tok in path for tok in ("block", "quartz")) else "rough"
    return "other"


def _extract_semantic_usages(
    material: str,
    shape: str,
    texture: str,
    sub_material: str | None,
    family_members: Mapping[str, str],
) -> dict[str, float]:
    has_roof_variants = "stairs" in family_members or "slab" in family_members
    structural_mat = material in {"stone", "brick", "wood", "metal", "concrete", "terracotta", "plaster"}

    if shape == "stairs":
        roof = 0.95 if structural_mat else 0.45
        raw = {
            "wall": 0.25,
            "roof": roof,
            "floor": 0.20,
            "foundation": 0.25,
            "trim": 0.85,
            "glazing": 0.0,
            "decor": 0.65,
        }
    elif shape == "slab":
        roof = 0.92 if structural_mat else 0.45
        raw = {
            "wall": 0.30,
            "roof": roof,
            "floor": 0.72 if structural_mat else 0.35,
            "foundation": 0.35,
            "trim": 0.82,
            "glazing": 0.0,
            "decor": 0.65,
        }
    elif shape == "wall":
        raw = {
            "wall": 0.72,
            "roof": 0.15,
            "floor": 0.10,
            "foundation": 0.60,
            "trim": 0.82,
            "glazing": 0.0,
            "decor": 0.68,
        }
    elif shape in {"fence", "fence_gate"}:
        raw = {
            "wall": 0.20,
            "roof": 0.10,
            "floor": 0.05,
            "foundation": 0.10,
            "trim": 0.78,
            "glazing": 0.0,
            "decor": 0.78,
        }
    elif shape == "pane":
        raw = {
            "wall": 0.15,
            "roof": 0.05,
            "floor": 0.0,
            "foundation": 0.0,
            "trim": 0.55,
            "glazing": 0.96 if material == "glass" else 0.30,
            "decor": 0.65,
        }
    elif shape in {"door", "trapdoor"}:
        raw = {
            "wall": 0.15,
            "roof": 0.15,
            "floor": 0.25,
            "foundation": 0.0,
            "trim": 0.72,
            "glazing": 0.10,
            "decor": 0.72,
        }
    elif shape in {"carpet", "sign", "hanging_sign", "button", "pressure_plate"}:
        raw = {
            "wall": 0.05,
            "roof": 0.0,
            "floor": 0.35 if shape == "carpet" else 0.05,
            "foundation": 0.0,
            "trim": 0.60,
            "glazing": 0.0,
            "decor": 0.82,
        }
    elif shape in {"plant", "rail", "fluid"}:
        raw = {
            "wall": 0.0,
            "roof": 0.0,
            "floor": 0.0,
            "foundation": 0.0,
            "trim": 0.10,
            "glazing": 0.0,
            "decor": 0.55 if shape == "plant" else 0.15,
        }
    elif material in {"stone", "brick"}:
        refined = texture in {"brick", "tile", "polished", "cut", "chiseled"}
        roof = 0.82 + (0.05 if has_roof_variants else 0.0) + (0.04 if texture in {"brick", "tile", "polished"} else 0.0)
        raw = {
            "wall": 0.95 if refined else 0.86,
            "roof": min(0.92, roof),
            "floor": 0.88 if refined else 0.80,
            "foundation": 0.95 if texture in {"cobbled", "rough"} or sub_material in {"deepslate", "blackstone"} else 0.90,
            "trim": 0.85 if texture in {"chiseled", "polished", "cut"} else 0.70,
            "glazing": 0.0,
            "decor": 0.58,
        }
    elif material == "wood":
        is_log = texture == "log"
        raw = {
            "wall": 0.80 if is_log else 0.88,
            "roof": 0.45 if is_log else (0.86 if has_roof_variants else 0.80),
            "floor": 0.65 if is_log else 0.92,
            "foundation": 0.60 if is_log else 0.35,
            "trim": 0.90 if is_log else 0.76,
            "glazing": 0.0,
            "decor": 0.72,
        }
    elif material == "metal":
        is_copper = sub_material == "copper"
        raw = {
            "wall": 0.80 if is_copper else 0.76,
            "roof": 0.84 if is_copper else 0.68,
            "floor": 0.74,
            "foundation": 0.75,
            "trim": 0.88,
            "glazing": 0.0,
            "decor": 0.80,
        }
    elif material in {"concrete", "terracotta", "plaster"}:
        raw = {
            "wall": 0.92,
            "roof": 0.74 if material == "terracotta" else 0.62,
            "floor": 0.78,
            "foundation": 0.65,
            "trim": 0.66,
            "glazing": 0.0,
            "decor": 0.66,
        }
    elif material == "wool":
        raw = {
            "wall": 0.35,
            "roof": 0.20,
            "floor": 0.45,
            "foundation": 0.05,
            "trim": 0.35,
            "glazing": 0.0,
            "decor": 0.85,
        }
    elif material == "glass":
        raw = {
            "wall": 0.30,
            "roof": 0.35,
            "floor": 0.25,
            "foundation": 0.0,
            "trim": 0.30,
            "glazing": 0.98,
            "decor": 0.70,
        }
    elif material == "mineral":
        raw = {
            "wall": 0.76,
            "roof": 0.56,
            "floor": 0.72,
            "foundation": 0.65,
            "trim": 0.80,
            "glazing": 0.0,
            "decor": 0.82,
        }
    elif material == "ice_snow":
        raw = {
            "wall": 0.35,
            "roof": 0.40,
            "floor": 0.30,
            "foundation": 0.15,
            "trim": 0.30,
            "glazing": 0.25 if sub_material == "ice" else 0.0,
            "decor": 0.65,
        }
    elif material == "light":
        raw = {
            "wall": 0.15,
            "roof": 0.10,
            "floor": 0.15,
            "foundation": 0.0,
            "trim": 0.60,
            "glazing": 0.15,
            "decor": 0.90,
        }
    else:
        raw = {
            "wall": 0.20,
            "roof": 0.15,
            "floor": 0.20,
            "foundation": 0.20,
            "trim": 0.20,
            "glazing": 0.0,
            "decor": 0.35,
        }

    return {k: round(max(0.0, min(1.0, float(raw[k]))), 4) for k in SEMANTIC_USAGES}


def _extract_semantic_degradation(
    block_id: str,
    path: str,
    block: Mapping[str, Any],
) -> dict[str, Any]:
    ox = block.get("oxidation")
    ox_stage: str | None = None
    if isinstance(ox, Mapping) and isinstance(ox.get("stage"), str):
        ox_stage = str(ox["stage"])
    else:
        stage_info = copper_oxidation_stage(block_id)
        if stage_info is not None:
            ox_stage = stage_info[0]

    if ox_stage is not None:
        if ox_stage == "unaffected":
            return {"kind": "none", "stage": "clean", "level": 0.0}
        if ox_stage == "exposed":
            return {"kind": "oxidation", "stage": "exposed", "level": 0.35}
        if ox_stage == "weathered":
            return {"kind": "oxidation", "stage": "weathered", "level": 0.7}
        if ox_stage == "oxidized":
            return {"kind": "oxidation", "stage": "oxidized", "level": 1.0}

    if path.startswith("cracked_") or "_cracked_" in path:
        return {"kind": "cracked", "stage": "cracked", "level": 0.6}
    if path.startswith("mossy_") or "_mossy_" in path:
        return {"kind": "mossy", "stage": "mossy", "level": 0.6}
    if path.startswith("chipped_"):
        return {"kind": "cracked", "stage": "cracked", "level": 0.4}
    if path.startswith("damaged_"):
        return {"kind": "cracked", "stage": "cracked", "level": 0.8}
    return {"kind": "none", "stage": "clean", "level": 0.0}


def _shape_and_base(path: str) -> tuple[str, str]:
    if path in {"water", "lava"}:
        return "fluid", path
    if path in {
        "attached_melon_stem",
        "attached_pumpkin_stem",
        "melon_stem",
        "pumpkin_stem",
        "big_dripleaf_stem",
        "bamboo",
    } or path.endswith(
        ("_leaves", "_sapling", "_flower", "_tulip", "_orchid", "_mushroom", "_shrub")
    ):
        return "plant", path
    if path == "iron_bars" or path == "copper_bars" or path.endswith("_copper_bars"):
        return "pane", path
    for suffix, shape in VARIANTS:
        if path.endswith(suffix):
            return shape, path[: -len(suffix)]
    if path.endswith("_rail") or path == "rail":
        return "rail", path.removesuffix("_rail")
    return "full", path


def _full_candidates(base: str) -> tuple[str, ...]:
    return (base, f"{base}s", f"{base}_planks", f"{base}_block")


def _material(path: str, tags: set[str]) -> str:
    tag_names = {tag.removeprefix("minecraft:") for tag in tags}
    tag_text = " ".join(tag_names)
    if "sandstone" in path:
        return "stone"
    if path in {"crimson_nylium", "warped_nylium", "soul_soil"}:
        return "soil"
    if path in {
        "furnace",
        "blast_furnace",
        "smoker",
        "dispenser",
        "dropper",
        "observer",
        "bone_block",
        "tnt",
    }:
        return "mineral" if path in {"bone_block", "tnt"} else "stone"
    if path == "petrified_oak_slab":
        return "wood"
    if path in {
        "hay_block",
        "honey_block",
        "honeycomb_block",
        "resin_block",
        "resin_clump",
        "sponge",
        "wet_sponge",
        "slime_block",
        "target",
        "chorus_plant",
        "lily_pad",
        "tripwire",
        "cobweb",
    }:
        return "plant"
    if path in {"composter", "creaking_heart", "fletching_table", "lectern", "loom"}:
        return "wood"
    if path in {
        "comparator",
        "ender_chest",
        "enchanting_table",
        "grindstone",
        "repeater",
        "respawn_anchor",
        "vault",
    }:
        return "stone"
    if path in {"conduit", "calibrated_sculk_sensor"}:
        return "mineral"
    if path == "decorated_pot":
        return "terracotta"
    if path == "hopper":
        return "metal"
    if path.startswith("sculk") or path.endswith("_shulker_box") or path == "shulker_box":
        return "mineral"
    if path in {"water", "lava", "bubble_column", "water_cauldron"} or "fluids" in tag_names:
        return "liquid"
    if path.endswith(("_banner", "_wall_banner", "_bed")):
        return "wool"
    if path.startswith("potted_"):
        return "plant"

    wood_species = (
        "oak",
        "spruce",
        "birch",
        "jungle",
        "acacia",
        "dark_oak",
        "mangrove",
        "cherry",
        "pale_oak",
        "crimson",
        "warped",
        "bamboo",
    )
    wood_parts = (
        "_planks",
        "_log",
        "_wood",
        "_stem",
        "_hyphae",
        "_stairs",
        "_slab",
        "_fence",
        "_button",
        "_door",
        "_trapdoor",
        "_pressure_plate",
        "_sign",
        "_hanging_sign",
        "_fence_gate",
    )
    if path.startswith(tuple(f"{species}_" for species in wood_species)) and any(
        part in path for part in wood_parts
    ):
        return "wood"
    if any(tag.startswith("wooden_") for tag in tag_names) or tag_names & {
        "logs",
        "planks",
        "wooden_blocks",
        "bamboo_blocks",
    }:
        return "wood"
    if path in {
        "barrel",
        "bee_nest",
        "beehive",
        "bookshelf",
        "chest",
        "chiseled_bookshelf",
        "cartography_table",
        "crafting_table",
        "jukebox",
        "ladder",
        "note_block",
        "scaffolding",
        "trapped_chest",
    }:
        return "wood"
    if tag_names & {
        "flowers",
        "small_flowers",
        "tall_flowers",
        "saplings",
        "leaves",
        "crops",
        "wart_blocks",
        "corals",
    }:
        return "plant"
    if "wool" in path or "wool" in tag_text or "carpets" in tag_text or path.endswith("_carpet"):
        return "wool"
    if any(word in path for word in ("glass", "pane")) or "glass" in tag_text:
        return "glass"
    if any(word in path for word in ("ice", "snow", "powder_snow")):
        return "ice_snow"
    if (
        path.endswith("_ore")
        or path.startswith("ore_")
        or "raw_" in path
        or "ancient_debris" in path
    ):
        return "ore"
    if any(word in path for word in ("copper", "iron", "gold", "netherite", "anvil", "chain")):
        return "metal"
    if path in {
        "bell",
        "cauldron",
        "heavy_weighted_pressure_plate",
        "rail",
        "activator_rail",
        "detector_rail",
        "powered_rail",
    }:
        return "metal"
    if "concrete" in path:
        return "concrete"
    if "terracotta" in path:
        return "terracotta"
    if any(
        word in path
        for word in (
            "torch",
            "lantern",
            "light",
            "candle",
            "glowstone",
            "sea_lantern",
            "shroomlight",
            "redstone_lamp",
        )
    ):
        return "light"
    if path in {"beacon", "campfire", "end_rod", "fire", "soul_campfire", "soul_fire"}:
        return "light"
    if any(
        word in path
        for word in (
            "amethyst",
            "diamond_block",
            "emerald_block",
            "lapis_block",
            "coal_block",
            "quartz_block",
            "redstone_block",
            "redstone_wire",
        )
    ):
        return "mineral"
    if any(
        path == word
        or path.startswith(f"{word}_")
        or path.endswith(f"_{word}")
        or f"_{word}_" in path
        for word in (
            "stone",
            "cobblestone",
            "cobble",
            "deepslate",
            "tuff",
            "basalt",
            "granite",
            "diorite",
            "andesite",
            "blackstone",
            "netherrack",
            "end_stone",
            "prismarine",
            "obsidian",
            "purpur",
            "quartz",
            "calcite",
            "dripstone",
            "lodestone",
            "heavy_core",
            "magma_block",
            "stonecutter",
        )
    ):
        return "stone"
    if any(word in path for word in ("bricks", "brick", "tiles")):
        return "brick"
    if path in {
        "attached_melon_stem",
        "attached_pumpkin_stem",
        "melon_stem",
        "pumpkin_stem",
        "big_dripleaf_stem",
        "bamboo",
    }:
        return "plant"
    if any(word in path for word in ("log", "wood", "planks", "hyphae")) or path.endswith(
        ("crimson_stem", "warped_stem")
    ) or path.startswith("bamboo_"):
        return "wood"
    if (
        any(word in path for word in ("dirt", "grass_block", "mud", "podzol", "mycelium", "farmland"))
        or path == "soul_soil"
    ):
        return "soil"
    if any(word in path for word in ("sand", "gravel", "clay")):
        return "sand"
    if any(
        word in path
        for word in (
            "flower",
            "shrub",
            "leaves",
            "sapling",
            "grass",
            "fern",
            "vine",
            "moss",
            "azalea",
            "seagrass",
            "coral",
            "fungus",
            "mushroom",
            "roots",
            "cactus",
            "bush",
            "kelp",
            "dripleaf",
            "sprouts",
            "lichen",
            "pumpkin",
            "melon",
            "wart",
            "berry",
            "cocoa",
            "carrots",
            "potatoes",
            "wheat",
            "sugar_cane",
        )
    ):
        return "plant"
    return "other"


def _sub_material(path: str) -> str | None:
    if "stone_brick" in path:
        return "brick_pattern"
    if path.endswith(("_planks", "_log", "_wood", "_stem", "_hyphae")):
        return path.rsplit("_", 1)[-1]
    return None


def _weathering(path: str, blocks: Mapping[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for kind, prefix in (("moss", "mossy"), ("crack", "cracked")):
        target = f"minecraft:{prefix}_{path}"
        if target in blocks:
            result[kind] = target
    return result


def read_block_tags(server_jar: Path) -> dict[str, set[str]]:
    """公式 server JAR のブロックタグを読み、参照先タグをブロック ID に展開する。"""
    raw_tags: dict[str, list[Any]] = {}
    entries = read_server_entries(server_jar, "data/minecraft/tags/block/")
    for name, content in entries.items():
        match = re.fullmatch(r"data/minecraft/tags/block/(.+)\.json", name)
        if match:
            contents = json.loads(content)
            raw_tags[f"minecraft:{match.group(1)}"] = contents.get("values", [])

    resolved: dict[str, set[str]] = {}

    def resolve(tag: str, active: frozenset[str] = frozenset()) -> set[str]:
        if tag in resolved:
            return resolved[tag]
        if tag in active:
            return set()
        found: set[str] = set()
        for entry in raw_tags.get(tag, []):
            value = entry.get("id") if isinstance(entry, dict) else entry
            if not isinstance(value, str):
                continue
            if value.startswith("#"):
                nested_tag = value[1:]
                if ":" not in nested_tag:
                    nested_tag = f"minecraft:{nested_tag}"
                found.update(resolve(nested_tag, active | {tag}))
            else:
                found.add(value if ":" in value else f"minecraft:{value}")
        resolved[tag] = found
        return found

    return {tag: resolve(tag) for tag in raw_tags}
