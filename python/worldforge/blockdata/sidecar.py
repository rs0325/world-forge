"""Ported/Adapted from mc-blueprint-blockdata/src/mcblockdata/sidecar.py (MIT License).

BlockData v3 向けブロック属性サイドカー（独立支持面・生存条件・物理フラグ・世界観/除外タグ）。
``infested_*``・危険・技術/不可視・異世界ブロックの既定除外タグ（``DEFAULT_EXCLUDE_TAGS``）を定義する。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

DIRECTIONS: tuple[str, ...] = ("up", "down", "north", "south", "east", "west")

# 既定の除外タグ（検索・パレット選定で明示指定がない限り除外する）
DEFAULT_EXCLUDE_TAGS: frozenset[str] = frozenset(
    {
        "INFESTED",
        "HAZARD_DYNAMIC",
        "TECHNICAL_INVISIBLE",
        "NETHER",
        "END_FANTASY",
    }
)

_OPPOSITE_HORIZONTAL = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
}
_STAIR_LEFT = {
    "north": "west",
    "south": "east",
    "east": "north",
    "west": "south",
}
_STAIR_RIGHT = {
    "north": "east",
    "south": "west",
    "east": "south",
    "west": "north",
}

_TECHNICAL_INVISIBLE_PATHS = frozenset(
    {
        "air",
        "cave_air",
        "void_air",
        "barrier",
        "light",
        "structure_void",
        "structure_block",
        "jigsaw",
        "command_block",
        "chain_command_block",
        "repeating_command_block",
        "moving_piston",
        "piston_head",
        "test_block",
        "test_instance_block",
    }
)

_GRAVITY_PATHS = frozenset(
    {
        "sand",
        "red_sand",
        "gravel",
        "anvil",
        "chipped_anvil",
        "damaged_anvil",
        "dragon_egg",
        "suspicious_sand",
        "suspicious_gravel",
    }
)

_REPLACEABLE_PATHS = frozenset(
    {
        "air",
        "cave_air",
        "void_air",
        "water",
        "lava",
        "bubble_column",
        "structure_void",
        "light",
        "fire",
        "soul_fire",
        "short_grass",
        "tall_grass",
        "fern",
        "large_fern",
        "dead_bush",
        "bush",
        "vine",
        "glow_lichen",
        "seagrass",
        "tall_seagrass",
        "nether_sprouts",
        "warped_roots",
        "crimson_roots",
        "hanging_roots",
    }
)

_HAZARD_PATHS = frozenset(
    {
        "lava",
        "fire",
        "soul_fire",
        "magma_block",
        "tnt",
        "cactus",
        "sweet_berry_bush",
        "wither_rose",
        "powder_snow",
        "pointed_dripstone",
        "campfire",
        "soul_campfire",
    }
)

_END_FANTASY_EXACT = frozenset(
    {
        "end_stone",
        "end_stone_bricks",
        "end_stone_brick_stairs",
        "end_stone_brick_slab",
        "end_stone_brick_wall",
        "end_rod",
        "end_portal",
        "end_portal_frame",
        "end_gateway",
        "dragon_egg",
        "dragon_head",
        "dragon_wall_head",
        "shulker_box",
    }
)

_NETHER_EXACT = frozenset(
    {
        "netherrack",
        "nether_bricks",
        "cracked_nether_bricks",
        "chiseled_nether_bricks",
        "nether_brick_stairs",
        "nether_brick_slab",
        "nether_brick_wall",
        "nether_brick_fence",
        "red_nether_bricks",
        "red_nether_brick_stairs",
        "red_nether_brick_slab",
        "red_nether_brick_wall",
        "nether_wart",
        "nether_wart_block",
        "warped_wart_block",
        "nether_quartz_ore",
        "nether_gold_ore",
        "nether_sprouts",
        "nether_portal",
        "ancient_debris",
        "netherite_block",
        "basalt",
        "polished_basalt",
        "smooth_basalt",
        "crying_obsidian",
        "respawn_anchor",
        "glowstone",
        "shroomlight",
        "magma_block",
        "gilded_blackstone",
    }
)

_OVERWORLD_WOOD_SPECIES = (
    "oak",
    "spruce",
    "birch",
    "jungle",
    "acacia",
    "dark_oak",
    "mangrove",
    "cherry",
    "pale_oak",
    "bamboo",
)

_NON_FULL_DECOR_PATHS = frozenset(
    {
        "torch",
        "wall_torch",
        "soul_torch",
        "soul_wall_torch",
        "redstone_torch",
        "redstone_wall_torch",
        "lantern",
        "soul_lantern",
        "lever",
        "tripwire_hook",
        "ladder",
        "redstone_wire",
        "repeater",
        "comparator",
        "bell",
        "chest",
        "trapped_chest",
        "ender_chest",
        "cobweb",
        "campfire",
        "soul_campfire",
    }
)


def extract_block_sidecar(block_id: str, block: Mapping[str, Any]) -> dict[str, Any]:
    """単一ブロック定義からサイドカー属性（タグ・物理フラグ・支持プロファイル・生存則）を抽出する。"""
    path = block_id.partition(":")[2]
    props: dict[str, list[str]] = dict(block.get("properties", {}))
    shape = str(block.get("shape", "full"))
    material = str(block.get("material", "other"))

    multi_cell = _extract_multi_cell(path, shape, props)
    physics_flags = _extract_physics_flags(path, shape, props, multi_cell is not None)
    context_tags = _extract_context_tags(path, shape, material)
    support_profiles = _extract_support_profiles(path, shape, props, physics_flags["replaceable"])
    survival_rule = _extract_survival_rule(
        path, shape, props, physics_flags["gravity"], multi_cell
    )

    entry: dict[str, Any] = {
        "contextTags": context_tags,
        "physicsFlags": physics_flags,
        "supportProfiles": support_profiles,
        "survivalRule": survival_rule,
    }
    if multi_cell is not None:
        entry["multiCell"] = multi_cell
    return entry


def build_sidecar(base_data: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """ブロック辞書全体からブロック別サイドカー辞書を構築する。"""
    blocks = base_data["blocks"]
    return {
        block_id: extract_block_sidecar(block_id, blocks[block_id])
        for block_id in sorted(blocks)
    }


def _extract_multi_cell(
    path: str, shape: str, props: Mapping[str, list[str]]
) -> dict[str, Any] | None:
    if shape == "door" and "half" in props and {"lower", "upper"}.issubset(props["half"]):
        return {
            "kind": "door",
            "partProperty": "half",
            "baseValue": "lower",
            "partnerValue": "upper",
            "offset": [0, 1, 0],
            "offsetFromFacing": False,
        }
    if path.endswith("_bed") and "part" in props and {"foot", "head"}.issubset(props["part"]):
        return {
            "kind": "bed",
            "partProperty": "part",
            "baseValue": "foot",
            "partnerValue": "head",
            "offsetFromFacing": True,
        }
    return None


def _extract_physics_flags(
    path: str,
    shape: str,
    props: Mapping[str, list[str]],
    is_multiblock: bool,
) -> dict[str, Any]:
    gravity = path in _GRAVITY_PATHS or path.endswith("_concrete_powder")
    needs_persistent = "persistent" in props
    waterloggable = "waterlogged" in props
    replaceable = path in _REPLACEABLE_PATHS

    auto_state_kind = "none"
    if shape == "stairs":
        auto_state_kind = "stairs"
    elif shape == "fence":
        auto_state_kind = "fence"
    elif shape == "wall":
        auto_state_kind = "wall"
    elif shape == "pane" or path == "iron_bars":
        auto_state_kind = "pane"
    elif shape == "fence_gate":
        auto_state_kind = "fence_gate"
    elif needs_persistent:
        auto_state_kind = "leaves"
    elif shape == "door":
        auto_state_kind = "door"
    elif path.endswith("_bed") and "part" in props:
        auto_state_kind = "bed"
    elif shape == "rail":
        auto_state_kind = "rail"
    elif path == "redstone_wire":
        auto_state_kind = "redstone_wire"
    elif path in {"chest", "trapped_chest"}:
        auto_state_kind = "chest"

    auto_connect = auto_state_kind in {
        "stairs",
        "fence",
        "wall",
        "pane",
        "fence_gate",
        "rail",
        "redstone_wire",
        "chest",
    }

    flags: list[str] = []
    if gravity:
        flags.append("GRAVITY")
    if needs_persistent:
        flags.append("NEEDS_PERSISTENT")
    if is_multiblock:
        flags.append("MULTIBLOCK")
    if auto_connect:
        flags.append("AUTO_CONNECT")
    if waterloggable:
        flags.append("WATERLOGGABLE")
    if replaceable:
        flags.append("REPLACEABLE")

    return {
        "gravity": gravity,
        "needsPersistent": needs_persistent,
        "multiblock": is_multiblock,
        "autoConnect": auto_connect,
        "waterloggable": waterloggable,
        "replaceable": replaceable,
        "autoStateKind": auto_state_kind,
        "flags": flags,
    }


def _is_end_fantasy(path: str) -> bool:
    if path in _END_FANTASY_EXACT:
        return True
    return (
        path.startswith(("purpur_", "chorus_", "end_stone"))
        or path == "purpur_block"
        or path.endswith("_shulker_box")
    )


def _is_nether(path: str) -> bool:
    if path in _NETHER_EXACT:
        return True
    return (
        path.startswith(("crimson_", "warped_", "soul_", "blackstone", "polished_blackstone"))
        or "blackstone" in path
        or "nether_brick" in path
        or "netherrack" in path
    )


def _extract_context_tags(path: str, shape: str, material: str) -> list[str]:
    tags: list[str] = []

    if path.startswith("infested_"):
        tags.append("INFESTED")
        return tags

    if path in _TECHNICAL_INVISIBLE_PATHS:
        tags.append("TECHNICAL_INVISIBLE")
        return tags

    is_end = _is_end_fantasy(path)
    is_nether = _is_nether(path)
    if is_end:
        tags.append("END_FANTASY")
    if is_nether:
        tags.append("NETHER")
    if path in _HAZARD_PATHS:
        tags.append("HAZARD_DYNAMIC")

    if is_end or is_nether:
        return tags

    is_timber = not path.endswith(("_leaves", "_sapling")) and (
        path.startswith(tuple(f"{sp}_" for sp in _OVERWORLD_WOOD_SPECIES))
        or (material == "wood" and not path.startswith(("crimson_", "warped_")))
    )
    is_processed_stone = material in {"stone", "brick", "mineral"} and (
        any(
            token in path
            for token in (
                "brick",
                "cobble",
                "polished_",
                "cut_",
                "smooth_",
                "chiseled_",
                "pillar",
                "tiles",
                "sandstone",
                "prismarine",
                "quartz",
                "stone_stairs",
                "stone_slab",
            )
        )
        or (material == "stone" and shape in {"stairs", "slab", "wall"})
    )
    is_plaster = not path.endswith("_concrete_powder") and (
        material in {"plaster", "concrete", "terracotta"}
        or path in {"calcite", "quartz_block", "smooth_quartz", "bone_block", "snow_block"}
    )

    if is_processed_stone:
        tags.append("PROCESSED_STONE")
    if is_timber:
        tags.append("TIMBER")
    if is_plaster:
        tags.append("PLASTER")

    if (
        is_processed_stone
        or is_timber
        or is_plaster
        or shape
        in {
            "carpet",
            "pane",
            "door",
            "trapdoor",
            "fence",
            "fence_gate",
            "wall",
            "stairs",
            "slab",
            "sign",
            "hanging_sign",
        }
        or material in {"wool", "glass", "metal", "light", "brick", "concrete", "terracotta"}
    ):
        if "BUILDING_STANDARD" not in tags:
            tags.insert(0, "BUILDING_STANDARD")

    if not tags:
        tags.append(
            "OVERWORLD_NATURAL"
            if material in {"plant", "soil", "sand", "liquid", "ice_snow", "ore"}
            else "BUILDING_STANDARD"
        )
    return tags


def _face(
    *, full: bool = False, center: bool = False, rigid: bool = False, carpet: bool = False
) -> dict[str, bool]:
    return {"full": full, "center": center, "rigid": rigid, "carpetSupport": carpet}


def _uniform_faces(
    *, full: bool = False, center: bool = False, rigid: bool = False, up_carpet: bool = False
) -> dict[str, dict[str, bool]]:
    return {
        d: _face(full=full, center=center, rigid=rigid, carpet=(up_carpet if d == "up" else False))
        for d in DIRECTIONS
    }


def _extract_support_profiles(
    path: str, shape: str, props: Mapping[str, list[str]], replaceable: bool
) -> list[dict[str, Any]]:
    if path in _TECHNICAL_INVISIBLE_PATHS and path != "barrier":
        return [{"when": {}, "faces": _uniform_faces()}]
    if shape == "fluid" or path in {"bubble_column", "fire", "soul_fire"}:
        return [{"when": {}, "faces": _uniform_faces()}]
    if shape == "carpet" or path in {"moss_carpet", "pale_moss_carpet"}:
        return [{"when": {}, "faces": _uniform_faces(up_carpet=False)}]
    if path.endswith("_leaves") or "persistent" in props:
        return [{"when": {}, "faces": _uniform_faces(up_carpet=True)}]

    if shape == "fence" or shape == "pane" or path == "iron_bars":
        faces = _uniform_faces(up_carpet=True)
        faces["up"] = _face(center=True, carpet=True)
        faces["down"] = _face(center=True)
        return [{"when": {}, "faces": faces}]

    if shape == "wall":
        profiles: list[dict[str, Any]] = []
        if "up" in props and "true" in props["up"]:
            pillar = _uniform_faces(up_carpet=True)
            pillar["up"] = _face(center=True, carpet=True)
            pillar["down"] = _face(center=True)
            profiles.append({"when": {"up": "true"}, "faces": pillar})
        profiles.append({"when": {}, "faces": _uniform_faces(up_carpet=True)})
        return profiles

    if shape == "slab":
        profiles = []
        if "type" in props:
            if "double" in props["type"]:
                profiles.append(
                    {
                        "when": {"type": "double"},
                        "faces": _uniform_faces(full=True, center=True, rigid=True, up_carpet=True),
                    }
                )
            if "top" in props["type"]:
                top_faces = _uniform_faces(up_carpet=True)
                top_faces["up"] = _face(full=True, center=True, rigid=True, carpet=True)
                profiles.append({"when": {"type": "top"}, "faces": top_faces})
        bottom_faces = _uniform_faces(up_carpet=True)
        bottom_faces["down"] = _face(full=True, center=True, rigid=True)
        profiles.append({"when": {}, "faces": bottom_faces})
        return profiles

    if shape == "stairs":
        return _stair_support_profiles(props)

    if shape == "trapdoor":
        return _trapdoor_support_profiles(props)

    if shape != "full" or path in _NON_FULL_DECOR_PATHS:
        return [{"when": {}, "faces": _uniform_faces(up_carpet=(not replaceable))}]

    return [
        {
            "when": {},
            "faces": _uniform_faces(full=True, center=True, rigid=True, up_carpet=True),
        }
    ]


def _stair_support_profiles(props: Mapping[str, list[str]]) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for half in props.get("half", ()):
        for facing in props.get("facing", ()):
            if facing not in _OPPOSITE_HORIZONTAL:
                continue
            for stair_shape in props.get("shape", ()):
                faces = _uniform_faces(up_carpet=True)
                if half == "top":
                    faces["up"] = _face(full=True, center=True, rigid=True, carpet=True)
                else:
                    faces["down"] = _face(full=True, center=True, rigid=True)
                if stair_shape == "straight":
                    faces[facing] = _face(full=True, center=True, rigid=True)
                elif stair_shape == "inner_left":
                    faces[facing] = _face(full=True, center=True, rigid=True)
                    faces[_STAIR_LEFT[facing]] = _face(full=True, center=True, rigid=True)
                elif stair_shape == "inner_right":
                    faces[facing] = _face(full=True, center=True, rigid=True)
                    faces[_STAIR_RIGHT[facing]] = _face(full=True, center=True, rigid=True)
                profiles.append(
                    {
                        "when": {"half": half, "facing": facing, "shape": stair_shape},
                        "faces": faces,
                    }
                )
    fallback = _uniform_faces(up_carpet=True)
    fallback["down"] = _face(full=True, center=True, rigid=True)
    profiles.append({"when": {}, "faces": fallback})
    return profiles


def _trapdoor_support_profiles(props: Mapping[str, list[str]]) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    if "open" in props and "false" in props["open"] and "half" in props:
        if "top" in props["half"]:
            top_closed = _uniform_faces(up_carpet=True)
            top_closed["up"] = _face(full=True, center=True, rigid=True, carpet=True)
            profiles.append({"when": {"open": "false", "half": "top"}, "faces": top_closed})
        if "bottom" in props["half"]:
            bottom_closed = _uniform_faces(up_carpet=True)
            bottom_closed["down"] = _face(full=True, center=True, rigid=True)
            profiles.append({"when": {"open": "false", "half": "bottom"}, "faces": bottom_closed})
    if "open" in props and "true" in props["open"] and "facing" in props:
        for facing in props["facing"]:
            opp = _OPPOSITE_HORIZONTAL.get(facing)
            if opp is not None:
                opened = _uniform_faces(up_carpet=True)
                opened[opp] = _face(full=True, center=True, rigid=True)
                profiles.append({"when": {"open": "true", "facing": facing}, "faces": opened})
    fallback = _uniform_faces(up_carpet=True)
    fallback["down"] = _face(full=True, center=True, rigid=True)
    profiles.append({"when": {}, "faces": fallback})
    return profiles


def _extract_survival_rule(
    path: str,
    shape: str,
    props: Mapping[str, list[str]],
    gravity: bool,
    multi_cell: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if shape == "carpet" or path in {"moss_carpet", "pale_moss_carpet"}:
        return {
            "kind": "carpet_like",
            "face": "down",
            "requiredSupport": "non_air_or_carpet_support",
            "verificationStatus": "verified",
        }
    if gravity:
        return {
            "kind": "gravity",
            "face": "down",
            "requiredSupport": "non_replaceable",
            "verificationStatus": "verified",
        }
    if shape == "door" and multi_cell is not None:
        return {
            "kind": "multiblock_partner",
            "face": "down",
            "requiredSupport": "rigid",
            "verificationStatus": "verified",
        }
    if path in {"torch", "soul_torch", "redstone_torch", "copper_torch"}:
        return {
            "kind": "solid_support",
            "face": "down",
            "requiredSupport": "center",
            "verificationStatus": "verified",
        }
    if path in {"wall_torch", "soul_wall_torch", "redstone_wall_torch", "copper_wall_torch"}:
        return {
            "kind": "solid_support",
            "face": "facing_opposite",
            "requiredSupport": "full",
            "verificationStatus": "verified",
        }
    if (path == "lantern" or path.endswith("_lantern")) and "hanging" in props:
        return {
            "kind": "solid_support",
            "face": "down",
            "requiredSupport": "center",
            "verificationStatus": "verified",
        }
    return {"kind": "none", "verificationStatus": "verified"}
