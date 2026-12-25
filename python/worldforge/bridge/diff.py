"""統一 3相混在差分計画器（設置・修正・Undo 共通パイプライン）。

ブロックを DEPENDENT / GRAVITY / RIGID の3種に分類し、支持体の変更に伴って
隣接する依存ブロック・重力ブロックが脱落・落下しないよう、
Phase 1（依存/重力先行撤去 Y↓）→ Phase 2（剛体変更 撤去Y↓/設置Y↑）→
Phase 3（重力Y↑ → 依存・二体ブロックY↑＋NBT反映）の適用計画を生成する。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3
from worldforge.storage.volume import Volume

AIR = BlockState.of("minecraft:air")

_AIR_NAMES = frozenset({"air", "cave_air", "void_air"})

_GRAVITY_EXACT = frozenset(
    {
        "sand",
        "red_sand",
        "suspicious_sand",
        "gravel",
        "suspicious_gravel",
        "anvil",
        "chipped_anvil",
        "damaged_anvil",
        "scaffolding",
        "dragon_egg",
    }
)

_DEPENDENT_EXACT = frozenset(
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
        "snow",
        "water",
        "lava",
        "ladder",
        "vine",
        "glow_lichen",
        "sculk_vein",
        "tripwire_hook",
        "tripwire",
        "bell",
        "rail",
        "powered_rail",
        "detector_rail",
        "activator_rail",
        "redstone_wire",
        "repeater",
        "comparator",
        "flower_pot",
        "cake",
        "brewing_stand",
        "sea_pickle",
        "pointed_dripstone",
        "frogspawn",
        "turtle_egg",
        "sniffer_egg",
        "amethyst_cluster",
        "large_amethyst_bud",
        "medium_amethyst_bud",
        "small_amethyst_bud",
        "short_grass",
        "tall_grass",
        "fern",
        "large_fern",
        "dead_bush",
        "seagrass",
        "tall_seagrass",
        "kelp",
        "kelp_plant",
        "sugar_cane",
        "bamboo",
        "bamboo_sapling",
        "cactus",
        "brown_mushroom",
        "red_mushroom",
        "crimson_fungus",
        "warped_fungus",
        "crimson_roots",
        "warped_roots",
        "nether_sprouts",
        "lily_pad",
        "azalea",
        "flowering_azalea",
        "big_dripleaf",
        "big_dripleaf_stem",
        "small_dripleaf",
        "moss_carpet",
        "pink_petals",
        "wheat",
        "carrots",
        "potatoes",
        "beetroots",
        "nether_wart",
        "sweet_berry_bush",
        "cave_vines",
        "cave_vines_plant",
        "hanging_roots",
        "spore_blossom",
        "dandelion",
        "poppy",
        "blue_orchid",
        "allium",
        "azure_bluet",
        "red_tulip",
        "orange_tulip",
        "white_tulip",
        "pink_tulip",
        "oxeye_daisy",
        "cornflower",
        "lily_of_the_valley",
        "wither_rose",
        "torchflower",
        "torchflower_crop",
        "pitcher_plant",
        "pitcher_crop",
        "sunflower",
        "lilac",
        "rose_bush",
        "peony",
        "fire",
        "soul_fire",
    }
)

_DEPENDENT_SUFFIXES = (
    "_door",
    "_bed",
    "_sign",
    "_hanging_sign",
    "_carpet",
    "_banner",
    "_button",
    "_pressure_plate",
    "_sapling",
    "_candle",
    "_coral",
    "_coral_fan",
    "_coral_wall_fan",
    "_tulip",
)

_BLOCK_ENTITY_EXACT = frozenset(
    {
        "chest",
        "trapped_chest",
        "ender_chest",
        "shulker_box",
        "barrel",
        "furnace",
        "blast_furnace",
        "smoker",
        "hopper",
        "dispenser",
        "dropper",
        "brewing_stand",
        "beacon",
        "lectern",
        "jukebox",
        "enchanting_table",
        "campfire",
        "soul_campfire",
        "chiseled_bookshelf",
        "decorated_pot",
        "spawner",
        "trial_spawner",
        "vault",
        "crafter",
        "command_block",
        "chain_command_block",
        "repeating_command_block",
        "structure_block",
        "jigsaw",
        "beehive",
        "bee_nest",
        "bell",
        "conduit",
        "daylight_detector",
        "comparator",
        "sculk_sensor",
        "calibrated_sculk_sensor",
        "sculk_shrieker",
        "sculk_catalyst",
        "suspicious_sand",
        "suspicious_gravel",
        "creaking_heart",
        "copper_golem_statue",
        "moving_piston",
        "potent_sulfur",
        "end_gateway",
        "end_portal",
        "test_block",
        "test_instance_block",
    }
)

_BLOCK_ENTITY_SUFFIXES = (
    "_sign",
    "_hanging_sign",
    "_shulker_box",
    "_chest",
    "_shelf",
    "_banner",
    "_skull",
    "_head",
    "_copper_golem_statue",
)

_BLOCK_ENTITY_EXCLUDE = frozenset({"piston_head"})

_FACING_VECTORS: dict[str, Vec3] = {
    "north": Vec3(0, 0, -1),
    "south": Vec3(0, 0, 1),
    "east": Vec3(1, 0, 0),
    "west": Vec3(-1, 0, 0),
    "up": Vec3(0, 1, 0),
    "down": Vec3(0, -1, 0),
}


class BlockCategory(StrEnum):
    """3相差分におけるブロック物理分類。"""

    DEPENDENT = "dependent"
    GRAVITY = "gravity"
    RIGID = "rigid"


@dataclass(frozen=True, slots=True)
class BlockOp:
    """単一セルに対する配置・撤去操作。"""

    pos: Vec3
    state: BlockState
    nbt: dict[str, Any] | None = None
    phase: int = 0
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ThreePhaseDiff:
    """3相混在差分の実行計画。"""

    phase1_remove: tuple[BlockOp, ...]
    phase2_rigid: tuple[BlockOp, ...]
    phase3_place: tuple[BlockOp, ...]
    evacuated_positions: frozenset[Vec3]
    changed_positions: frozenset[Vec3]

    @property
    def all_ops(self) -> tuple[BlockOp, ...]:
        return self.phase1_remove + self.phase2_rigid + self.phase3_place

    @property
    def is_empty(self) -> bool:
        return not (self.phase1_remove or self.phase2_rigid or self.phase3_place)

    @property
    def touched_positions(self) -> frozenset[Vec3]:
        return frozenset(op.pos for op in self.all_ops)


def _short_name(state: BlockState | None) -> str:
    if state is None:
        return "air"
    _, _, name = state.id.rpartition(":")
    return name


def is_air(state: BlockState | None) -> bool:
    """空気系ブロックまたは未設定セルかを返す。"""
    return state is None or _short_name(state) in _AIR_NAMES


def is_block_entity(state: BlockState | None) -> bool:
    """NBT を保持しうる BlockEntity ブロックかを判定する（MC 26.4.1 BlockEntityTypes 準拠）。"""
    if is_air(state):
        return False
    name = _short_name(state)
    if name in _BLOCK_ENTITY_EXCLUDE:
        return False
    if name in _BLOCK_ENTITY_EXACT:
        return True
    return name.endswith(_BLOCK_ENTITY_SUFFIXES)


def classify_block(state: BlockState | None) -> BlockCategory:
    """ブロックを DEPENDENT / GRAVITY / RIGID の3種に分類する。"""
    if is_air(state):
        return BlockCategory.RIGID
    name = _short_name(state)
    if name in _GRAVITY_EXACT or name.endswith("_concrete_powder"):
        return BlockCategory.GRAVITY
    if name in _DEPENDENT_EXACT or name.endswith(_DEPENDENT_SUFFIXES):
        return BlockCategory.DEPENDENT
    return BlockCategory.RIGID


def support_positions(pos: Vec3, state: BlockState) -> tuple[Vec3, ...]:
    """``pos`` にある ``DEPENDENT`` / ``GRAVITY`` ブロックが依存する支持セル座標を返す。"""
    category = classify_block(state)
    if category == BlockCategory.RIGID:
        return ()
    if category == BlockCategory.GRAVITY:
        return (pos + Vec3(0, -1, 0),)

    name = _short_name(state)

    if name in ("water", "lava"):
        return (
            pos + Vec3(0, -1, 0),
            pos + Vec3(1, 0, 0),
            pos + Vec3(-1, 0, 0),
            pos + Vec3(0, 0, 1),
            pos + Vec3(0, 0, -1),
        )

    if name in ("vine", "glow_lichen", "sculk_vein"):
        supports = [
            pos + vec
            for prop, vec in _FACING_VECTORS.items()
            if state.get(prop) == "true"
        ]
        return tuple(supports) if supports else (pos + Vec3(0, -1, 0),)

    face = state.get("face")
    facing = state.get("facing")
    if face == "ceiling" or state.get("hanging") == "true" or name in (
        "spore_blossom",
        "hanging_roots",
        "cave_vines",
        "cave_vines_plant",
    ):
        return (pos + Vec3(0, 1, 0),)
    if name.endswith("_hanging_sign") and "_wall_" not in name:
        return (pos + Vec3(0, 1, 0),)

    if face == "wall" or (
        facing in _FACING_VECTORS
        and (
            "wall_" in name
            or "_wall_" in name
            or name in ("ladder", "tripwire_hook")
            or state.get("attachment") in ("single_wall", "double_wall")
        )
    ):
        assert facing is not None
        return (pos - _FACING_VECTORS[facing],)

    if state.get("attachment") == "ceiling":
        return (pos + Vec3(0, 1, 0),)

    if name.endswith("_door"):
        return (pos + Vec3(0, -1, 0),)

    return (pos + Vec3(0, -1, 0),)


def coupled_positions(pos: Vec3, state: BlockState) -> tuple[Vec3, ...]:
    """二体ブロック（扉・ベッド・二段植物）の相方セル座標を返す。"""
    name = _short_name(state)
    half = state.get("half")
    if name.endswith("_door") or name in (
        "tall_grass",
        "large_fern",
        "sunflower",
        "lilac",
        "rose_bush",
        "peony",
        "pitcher_plant",
    ):
        if half == "lower":
            return (pos + Vec3(0, 1, 0),)
        if half == "upper":
            return (pos + Vec3(0, -1, 0),)

    if name.endswith("_bed"):
        facing = state.get("facing")
        part = state.get("part")
        if facing in _FACING_VECTORS:
            vec = _FACING_VECTORS[facing]
            if part == "foot":
                return (pos + vec,)
            if part == "head":
                return (pos - vec,)
    return ()


def _state_at(volume: Volume, pos: Vec3) -> BlockState:
    state = volume.get(pos)
    return AIR if state is None else state


def _nbt_at(nbt_map: Mapping[Vec3, dict[str, Any]] | None, pos: Vec3) -> dict[str, Any] | None:
    if nbt_map is None:
        return None
    return nbt_map.get(pos)


def plan_three_phase_diff(
    before: Volume,
    after: Volume,
    *,
    before_nbt: Mapping[Vec3, dict[str, Any]] | None = None,
    after_nbt: Mapping[Vec3, dict[str, Any]] | None = None,
) -> ThreePhaseDiff:
    """``before`` から ``after`` への統一 3相混在差分を計画する。

    Phase 2 で変更・撤去される支持セルに隣接する既存 ``DEPENDENT`` / ``GRAVITY``
    ブロック（およびその連鎖依存・二体相方）も自動検出し、Phase 1 で上から先行撤去
    したうえで Phase 3 で下から再設置する。
    """
    all_positions: set[Vec3] = set(before.positions()) | set(after.positions())
    if before_nbt:
        all_positions.update(before_nbt.keys())
    if after_nbt:
        all_positions.update(after_nbt.keys())

    changed_positions: set[Vec3] = set()
    phase2_modified: set[Vec3] = set()

    for pos in all_positions:
        b_state = _state_at(before, pos)
        a_state = _state_at(after, pos)
        b_nbt = _nbt_at(before_nbt, pos)
        a_nbt = _nbt_at(after_nbt, pos)
        if b_state == a_state and b_nbt == a_nbt:
            continue
        changed_positions.add(pos)
        b_cat = classify_block(b_state)
        a_cat = classify_block(a_state)
        if (not is_air(b_state) and b_cat == BlockCategory.RIGID) or (
            not is_air(a_state) and a_cat == BlockCategory.RIGID
        ):
            phase2_modified.add(pos)

    # 支持体が Phase 2 または依存変更で乱される既存 DEPENDENT / GRAVITY を連鎖検出する。
    disrupted: set[Vec3] = set(phase2_modified) | set(changed_positions)
    evacuated: set[Vec3] = set()

    candidates = [
        pos
        for pos in all_positions
        if pos not in changed_positions
        and not is_air(_state_at(before, pos))
        and classify_block(_state_at(before, pos)) in (BlockCategory.DEPENDENT, BlockCategory.GRAVITY)
    ]

    while True:
        added = False
        for pos in candidates:
            if pos in evacuated:
                continue
            b_state = _state_at(before, pos)
            deps = support_positions(pos, b_state) + coupled_positions(pos, b_state)
            if any(dep in disrupted for dep in deps):
                evacuated.add(pos)
                disrupted.add(pos)
                added = True
        if not added:
            break

    # Phase 1: DEPENDENT / GRAVITY 先行撤去（Y 降順）
    phase1_targets: list[tuple[Vec3, str]] = []
    for pos in changed_positions | evacuated:
        b_state = _state_at(before, pos)
        if is_air(b_state):
            continue
        b_cat = classify_block(b_state)
        if b_cat in (BlockCategory.DEPENDENT, BlockCategory.GRAVITY):
            reason = "evacuate_support_dependent" if pos in evacuated else f"remove_{b_cat.value}"
            phase1_targets.append((pos, reason))

    phase1_targets.sort(key=lambda item: (-item[0].y, item[0].z, item[0].x))
    phase1_remove = tuple(
        BlockOp(pos=pos, state=AIR, nbt=None, phase=1, reason=reason)
        for pos, reason in phase1_targets
    )

    # Phase 2: RIGID 変更（撤去 Y 降順 → 設置/置換 Y 昇順）
    phase2_removals: list[BlockOp] = []
    phase2_placements: list[BlockOp] = []
    for pos in changed_positions:
        b_state = _state_at(before, pos)
        a_state = _state_at(after, pos)
        a_nbt = _nbt_at(after_nbt, pos)
        b_is_rigid = not is_air(b_state) and classify_block(b_state) == BlockCategory.RIGID
        a_is_rigid = not is_air(a_state) and classify_block(a_state) == BlockCategory.RIGID

        if b_is_rigid and not a_is_rigid:
            phase2_removals.append(
                BlockOp(pos=pos, state=AIR, nbt=None, phase=2, reason="remove_rigid")
            )
        elif a_is_rigid:
            phase2_placements.append(
                BlockOp(pos=pos, state=a_state, nbt=a_nbt, phase=2, reason="place_rigid")
            )

    phase2_removals.sort(key=lambda op: (-op.pos.y, op.pos.z, op.pos.x))
    phase2_placements.sort(key=lambda op: (op.pos.y, op.pos.z, op.pos.x))
    phase2_rigid = tuple(phase2_removals + phase2_placements)

    # Phase 3: GRAVITY 設置（Y 昇順）→ DEPENDENT 設置（Y 昇順）＋ NBT 反映
    phase3_gravity: list[BlockOp] = []
    phase3_dependent: list[BlockOp] = []
    for pos in changed_positions | evacuated:
        a_state = _state_at(after, pos)
        if is_air(a_state):
            continue
        a_cat = classify_block(a_state)
        a_nbt = _nbt_at(after_nbt, pos) if pos in changed_positions else _nbt_at(before_nbt, pos)
        if a_cat == BlockCategory.GRAVITY:
            reason = "restore_gravity" if pos in evacuated else "place_gravity"
            phase3_gravity.append(
                BlockOp(pos=pos, state=a_state, nbt=a_nbt, phase=3, reason=reason)
            )
        elif a_cat == BlockCategory.DEPENDENT:
            reason = "restore_dependent" if pos in evacuated else "place_dependent"
            phase3_dependent.append(
                BlockOp(pos=pos, state=a_state, nbt=a_nbt, phase=3, reason=reason)
            )

    phase3_gravity.sort(key=lambda op: (op.pos.y, op.pos.z, op.pos.x))
    phase3_dependent.sort(key=lambda op: (op.pos.y, op.pos.z, op.pos.x))
    phase3_place = tuple(phase3_gravity + phase3_dependent)

    return ThreePhaseDiff(
        phase1_remove=phase1_remove,
        phase2_rigid=phase2_rigid,
        phase3_place=phase3_place,
        evacuated_positions=frozenset(evacuated),
        changed_positions=frozenset(changed_positions),
    )
