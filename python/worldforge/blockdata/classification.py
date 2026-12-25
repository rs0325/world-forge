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


def classify_blocks(
    blocks: dict[str, dict[str, Any]],
    server_jar: Path | None = None,
) -> dict[str, dict[str, str]]:
    """ブロック辞書へ材質・形状・ファミリー・風化・銅酸化連鎖を付与しファミリー辞書を返す。"""
    tags = _read_block_tags(server_jar) if server_jar is not None else {}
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

        ox_chain = copper_oxidation_chain(block_id, waxed=True)
        if ox_chain is not None:
            stage_info = copper_oxidation_stage(block_id)
            assert stage_info is not None
            block["oxidation"] = {
                "stage": stage_info[0],
                "waxed": stage_info[1],
                "waxedChain": list(ox_chain),
            }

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
    return {key: value for key, value in sorted(families.items()) if len(value) > 1}


def _shape_and_base(path: str) -> tuple[str, str]:
    if path in {"water", "lava"}:
        return "fluid", path
    if path.endswith(
        ("_leaves", "_sapling", "_flower", "_tulip", "_orchid", "_mushroom", "_shrub")
    ):
        return "plant", path
    if path == "iron_bars":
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
    if any(word in path for word in ("log", "wood", "planks", "stem", "hyphae", "bamboo")):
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


def _read_block_tags(server_jar: Path) -> dict[str, set[str]]:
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
