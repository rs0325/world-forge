"""実行可能パラメトリック建築部品の展開、テンプレート縮退、およびクリアランス収集。"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import Any

from worldforge.blockdata.index import default_block_index
from worldforge.ir.schema import (
    ClearanceReservation,
    CompileNotice,
    LocalFrame,
    NormalizedPart,
    basic_decor_spec,
    basic_shape_args,
    basic_shape_spec,
    load_parts_catalog,
    validate_basic_decor_props,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes

_AIR_BLOCK_IDS: frozenset[str] = frozenset(
    {"minecraft:air", "minecraft:cave_air", "minecraft:void_air"}
)

# MC 26.4.1 バニラブロックのプロパティ対応規則（サフィックス, 完全一致名）
_VANILLA_PROPERTY_RULES: dict[str, tuple[tuple[str, ...], frozenset[str]]] = {
    "axis": (
        ("_log", "_wood", "_hyphae", "_bamboo_block", "_copper_chain", "_pillar"),
        frozenset(
            {
                "bamboo_block",
                "basalt",
                "polished_basalt",
                "bone_block",
                "copper_chain",
                "iron_chain",
                "chain",
                "creaking_heart",
                "crimson_stem",
                "stripped_crimson_stem",
                "warped_stem",
                "stripped_warped_stem",
                "deepslate",
                "infested_deepslate",
                "hay_block",
                "muddy_mangrove_roots",
                "nether_portal",
                "ochre_froglight",
                "pearlescent_froglight",
                "verdant_froglight",
            }
        ),
    ),
    "type": (
        ("_slab", "_copper_chest"),
        frozenset({"chest", "copper_chest", "trapped_chest", "piston_head", "moving_piston"}),
    ),
    "half": (
        ("_stairs", "_door", "_trapdoor"),
        frozenset(
            {
                "large_fern",
                "lilac",
                "peony",
                "pitcher_crop",
                "pitcher_plant",
                "rose_bush",
                "small_dripleaf",
                "sunflower",
                "tall_grass",
                "tall_seagrass",
            }
        ),
    ),
    "shape": (
        ("_stairs",),
        frozenset({"rail", "powered_rail", "detector_rail", "activator_rail"}),
    ),
    "hinge": (
        ("_door",),
        frozenset(),
    ),
    "open": (
        ("_door", "_trapdoor", "_fence_gate"),
        frozenset({"barrel"}),
    ),
    "hanging": (
        ("_copper_lantern",),
        frozenset({"lantern", "soul_lantern", "copper_lantern", "mangrove_propagule"}),
    ),
    "lit": (
        ("_candle", "_candle_cake", "_copper_bulb", "_campfire", "_redstone_ore"),
        frozenset(
            {
                "blast_furnace",
                "campfire",
                "candle",
                "candle_cake",
                "copper_bulb",
                "furnace",
                "redstone_lamp",
                "redstone_ore",
                "redstone_torch",
                "redstone_wall_torch",
                "smoker",
            }
        ),
    ),
    "persistent": (
        ("_leaves",),
        frozenset(),
    ),
    "facing": (
        (
            "_stairs",
            "_door",
            "_trapdoor",
            "_fence_gate",
            "_bed",
            "_wall_banner",
            "_wall_sign",
            "_wall_hanging_sign",
            "_button",
            "_shulker_box",
            "_glazed_terracotta",
            "_anvil",
            "_wall_torch",
            "_wall_head",
            "_wall_skull",
            "_coral_wall_fan",
            "_chest",
            "_campfire",
            "_shelf",
            "_golem_statue",
            "_lightning_rod",
        ),
        frozenset(
            {
                "amethyst_cluster",
                "anvil",
                "attached_melon_stem",
                "attached_pumpkin_stem",
                "barrel",
                "bee_nest",
                "beehive",
                "bell",
                "big_dripleaf",
                "big_dripleaf_stem",
                "blast_furnace",
                "calibrated_sculk_sensor",
                "campfire",
                "carved_pumpkin",
                "chain_command_block",
                "chest",
                "chiseled_bookshelf",
                "cocoa",
                "command_block",
                "comparator",
                "decorated_pot",
                "dispenser",
                "dried_ghast",
                "dropper",
                "end_portal_frame",
                "end_rod",
                "furnace",
                "grindstone",
                "hopper",
                "ice_crystal",
                "jack_o_lantern",
                "ladder",
                "large_amethyst_bud",
                "leaf_litter",
                "lectern",
                "lever",
                "lightning_rod",
                "loom",
                "medium_amethyst_bud",
                "moving_piston",
                "observer",
                "pink_petals",
                "piston",
                "piston_head",
                "repeater",
                "repeating_command_block",
                "shelf_mushroom",
                "shulker_box",
                "small_amethyst_bud",
                "small_dripleaf",
                "smoker",
                "sticky_piston",
                "stonecutter",
                "tripwire_hook",
                "vault",
                "wall_torch",
                "wildflowers",
            }
        ),
    ),
}


def _block_supports_property(block_id: str, prop_name: str) -> bool:
    """対象ブロック ID が指定プロパティをバニラ MC 26.4.1 でサポートするか判定する。"""
    if block_id in _AIR_BLOCK_IDS:
        return False
    rec = default_block_index().get(block_id)
    if rec is not None:
        return prop_name in rec.properties
    rule = _VANILLA_PROPERTY_RULES.get(prop_name)
    if rule is None:
        return True
    short_name = block_id.split(":", 1)[1] if ":" in block_id else block_id
    suffixes, exact_names = rule
    return short_name in exact_names or short_name.endswith(suffixes)


def resolve_role_block(
    roles: Mapping[str, str],
    role_key: str,
    fallback_id: str,
    **properties: str,
) -> BlockState:
    """役割辞書からブロック ID を解決し、対応するプロパティのみ付与した BlockState を返す。"""
    raw = roles.get(role_key, fallback_id)
    # 役割値が別ロール名への間接参照であれば1段解決する
    resolved = roles.get(raw, raw)
    base = BlockState.parse(resolved)
    if not properties:
        return base
    props = dict(base.properties)
    changed = False
    for k, v in properties.items():
        if k in props:
            continue
        if _block_supports_property(base.id, k):
            props[k] = v
            changed = True
    if not changed:
        return base
    return BlockState(base.id, tuple(sorted(props.items())))


def _is_pane_block(block_id: str) -> bool:
    return block_id.endswith("_pane") or block_id == "minecraft:iron_bars"


def _compute_mullion_columns(
    u_lo: int,
    u_hi: int,
    *,
    total_width: int,
    mullion_prop: Any,
    auto_min_width: int = 5,
) -> frozenset[int]:
    """広幅窓の偶奇幅に対する左右対称なマリオン（方立）列インデックス集合を返す。"""
    if mullion_prop is False:
        return frozenset()
    enabled = (mullion_prop is True) or (mullion_prop is None and total_width >= auto_min_width)
    inner_w = u_hi - u_lo + 1
    if not enabled or inner_w < 3:
        return frozenset()
    if inner_w == 3:
        return frozenset({u_lo + 1})
    if inner_w == 4:
        return frozenset({u_lo + 1, u_lo + 2})
    if inner_w == 5:
        return frozenset({u_lo + 2})
    if inner_w == 6:
        return frozenset({u_lo + 1, u_lo + 4})
    if inner_w == 7:
        return frozenset({u_lo + 3})
    if inner_w == 8:
        return frozenset({u_lo + 2, u_lo + 5})
    if inner_w == 9:
        return frozenset({u_lo + 2, u_lo + 6})
    # 10 以上も左右対称に 3 マス間隔で分割
    cols: set[int] = set()
    offset = 2
    while u_lo + offset <= u_hi - offset:
        cols.add(u_lo + offset)
        cols.add(u_hi - offset)
        offset += 3
    return frozenset(cols)


def _resolve_mullion_block(
    roles: Mapping[str, str],
    ref_block: BlockState,
    *,
    mullion_prop: Any = None,
) -> BlockState:
    """マリオン（方立）用ブロックを解決する（非対応ブロックへ axis を付与しない）。

    明示 ``mullion=True`` 指定時は既存互換のフェンス派生を優先し、広幅自動分割時は
    ``glass_pane`` と完全接続・気密（``ENVELOPE_GAP == 0``）を保つフルブロック柱材を用いる。
    """
    if "mullion" in roles:
        return resolve_role_block(roles, "mullion", "minecraft:oak_fence", axis="y")
    if "window_mullion" in roles:
        return resolve_role_block(roles, "window_mullion", "minecraft:oak_fence", axis="y")
    if mullion_prop is True:
        return BlockState.of(_derive_variant_id(ref_block.id, "fence", "minecraft:oak_fence"))
    return resolve_role_block(
        roles,
        "pillar",
        roles.get("wall", "minecraft:stone_bricks"),
        axis="y",
    )


def _reconcile_locked_stairs(
    volume: BlockVolume,
    locked_stairs_out: set[Vec3] | None,
) -> None:
    """``locked_stairs_out`` から階段以外で上書きされた座標を除外し整合を保つ。"""
    if locked_stairs_out is None:
        return
    stale = {
        pos
        for pos in locked_stairs_out
        if (st := volume.get(pos)) is None or not st.id.endswith("_stairs")
    }
    locked_stairs_out.difference_update(stale)


class _WriteTrackingVolume:
    """``compile_part`` の全書き込み座標を追跡し、ロック階段の上書き解除漏れを防ぐ薄いプロキシ。"""

    def __init__(self, inner: BlockVolume) -> None:
        self._inner = inner
        self.written_positions: set[Vec3] = set()

    def set(self, pos: Vec3, state: BlockState, *args: Any, **kwargs: Any) -> None:
        self.written_positions.add(pos)
        self._inner.set(pos, state, *args, **kwargs)

    def __iter__(self) -> Any:
        return iter(self._inner)

    def __len__(self) -> int:
        return len(self._inner)

    def __contains__(self, pos: object) -> bool:
        return pos in self._inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def resolve_part_template(
    part: NormalizedPart,
    host_span: tuple[int, int],
    catalog: Mapping[str, Any] | None = None,
) -> tuple[str, tuple[int, int], list[CompileNotice]]:
    """ホスト寸法と指定サイズから適用テンプレートを決定論的に解決する。

    ``minSize`` を満たさない場合は ``fallbackChain`` を順に辿って縮退し、
    ``PART_DEGRADED`` 通知を記録する。
    """
    resolved_catalog = catalog if catalog is not None else load_parts_catalog()
    parts_table = resolved_catalog["parts"]
    initial_spec = parts_table.get(part.part_type)
    if initial_spec is None:
        raise WorldForgeError(f"未知の部品タイプです: {part.part_type!r}")

    default_w, default_h = initial_spec.get("defaultSize", [1, 1])
    req_w, req_h = part.size if part.size is not None else (int(default_w), int(default_h))
    avail_w = min(req_w, max(1, host_span[0]))
    avail_h = min(req_h, max(1, host_span[1]))

    chain = [part.part_type, *initial_spec.get("fallbackChain", ())]
    notices: list[CompileNotice] = []
    chosen_type = part.part_type
    for candidate in chain:
        cand_spec = parts_table.get(candidate)
        if cand_spec is None:
            continue
        min_w, min_h = int(cand_spec["minSize"][0]), int(cand_spec["minSize"][1])
        if avail_w >= min_w and avail_h >= min_h:
            chosen_type = candidate
            break
    else:
        raise WorldForgeError(
            f"部品 {part.part_type!r} (sourceId={part.source_id!r}) は有効サイズ "
            f"[{avail_w}, {avail_h}] に対して最小寸法を満たす縮退候補がありません（候補: {chain}）"
        )

    if chosen_type != part.part_type:
        notices.append(
            CompileNotice(
                code="PART_DEGRADED",
                source_id=part.source_id,
                message=(
                    f"部品 {part.part_type}（要求/有効サイズ {[avail_w, avail_h]}）は "
                    f"minSize {list(initial_spec['minSize'])} 未満のため {chosen_type} へ縮退しました。"
                ),
            )
        )

    eff_size = (avail_w, avail_h)
    return chosen_type, eff_size, notices


def _place(
    volume: BlockVolume,
    frame: LocalFrame,
    u: int,
    v: int,
    w: int,
    state: BlockState,
    source_id: str,
) -> Vec3:
    pos = frame.to_world(u, v, w)
    volume.set(pos, frame.transform_state(state), source_id=source_id)
    return pos


def _make_glazing_state(roles: Mapping[str, str]) -> BlockState:
    base = resolve_role_block(roles, "glazing", "minecraft:glass_pane")
    if _is_pane_block(base.id):
        return base.with_defaults(
            {"east": "true", "west": "true", "north": "false", "south": "false"}
        )
    return base


def _is_solid_cell(volume: BlockVolume, pos: Vec3) -> bool:
    state = volume.get(pos)
    return state is not None and state.id != "minecraft:air"


def _is_empty_cell(volume: BlockVolume, pos: Vec3) -> bool:
    return not _is_solid_cell(volume, pos)


def _derive_variant_id(block_id: str, target_shape: str, fallback: str) -> str:
    """ブロック ID（階段/スラブ/フルブロック等）から同素材の指定形状バリアント ID を導出する。"""
    from worldforge.ir.shaders import derive_shape_variant_id

    cand = derive_shape_variant_id(block_id, target_shape)
    if cand is not None:
        return cand
    # 階段・スラブ・塀・フェンス等からの逆導出を試みる
    raw_name = block_id.split(":", 1)[1] if ":" in block_id else block_id
    for suffix in ("_stairs", "_slab", "_wall", "_fence", "_trapdoor", "_planks", "_log"):
        if raw_name.endswith(suffix):
            stem = raw_name[: -len(suffix)]
            for base_suffix in ("_planks", "s", ""):
                trial = f"minecraft:{stem}{base_suffix}"
                cand = derive_shape_variant_id(trial, target_shape)
                if cand is not None:
                    return cand
            break
    return fallback


def _resolve_derived_slab(
    roles: Mapping[str, str],
    preferred_role: str,
    source_role: str,
    fallback_slab: str,
    *,
    slab_type: str,
) -> BlockState:
    if preferred_role in roles:
        return resolve_role_block(roles, preferred_role, fallback_slab, type=slab_type)
    src = resolve_role_block(roles, source_role, fallback_slab)
    if src.id.endswith("_slab"):
        return src.with_property("type", slab_type)
    derived_id = _derive_variant_id(src.id, "slab", fallback_slab)
    return BlockState.of(derived_id, type=slab_type)


def _place_around_column(
    volume: BlockVolume,
    frame: LocalFrame,
    u: int,
    v: int,
    w0: int,
    roles: Mapping[str, str],
    stair_role: str,
    stair_fallback: str,
    *,
    is_base: bool,
    source_id: str,
    corner_slab: BlockState | None = None,
) -> None:
    """柱セル ``(u, v, w0)`` の周囲空き外周面へ対称に柱頭（逆さ階段）または柱脚（下付き階段）を展開する。

    既存ソリッド壁・床を削らず、正面 ``(u, v, w0+1)`` は必ず配置する。
    柱セル ``(u, v, w0)`` が存在する場合に限り、他の空き外周面および直交する2空き面の外角コーナーへ拡張する。
    """
    half = "bottom" if is_base else "top"
    front_stair = resolve_role_block(
        roles, stair_role, stair_fallback,
        facing="north", half=half, shape="straight",
    )
    _place(volume, frame, u, v, w0 + 1, front_stair, source_id)

    pillar_pos = frame.to_world(u, v, w0)
    if not _is_solid_cell(volume, pillar_pos):
        return

    # 基準フレーム (south wall: +w=south, +u=east) における柱向き facing
    # (du, dw, facing_toward_pillar)
    side_specs: tuple[tuple[int, int, str], ...] = (
        (0, 1, "north"),   # 正面 (+w) -> 北向き（柱向き）
        (0, -1, "south"),  # 背面 (-w) -> 南向き（柱向き）
        (-1, 0, "east"),   # 左 (-u)  -> 東向き（柱向き）
        (1, 0, "west"),    # 右 (+u)  -> 西向き（柱向き）
    )
    active_dirs: set[tuple[int, int]] = {(0, 1)}
    for du, dw, facing in side_specs[1:]:
        pos = frame.to_world(u + du, v, w0 + dw)
        if _is_empty_cell(volume, pos):
            stair = resolve_role_block(
                roles, stair_role, stair_fallback,
                facing=facing, half=half, shape="straight",
            )
            _place(volume, frame, u + du, v, w0 + dw, stair, source_id)
            active_dirs.add((du, dw))

    # 直交する2つの空き面が隣接する外角コーナーへ補完配置
    corner_pairs: tuple[tuple[tuple[int, int], tuple[int, int], str], ...] = (
        ((0, 1), (-1, 0), "north"),
        ((0, 1), (1, 0), "north"),
        ((0, -1), (-1, 0), "south"),
        ((0, -1), (1, 0), "south"),
    )
    for d1, d2, corner_facing in corner_pairs:
        if d1 in active_dirs and d2 in active_dirs:
            cu = u + d1[0] + d2[0]
            cw = w0 + d1[1] + d2[1]
            cpos = frame.to_world(cu, v, cw)
            if _is_empty_cell(volume, cpos):
                if corner_slab is not None:
                    _place(volume, frame, cu, v, cw, corner_slab, source_id)
                else:
                    corner_stair = resolve_role_block(
                        roles, stair_role, stair_fallback,
                        facing=corner_facing, half=half, shape="straight",
                    )
                    _place(volume, frame, cu, v, cw, corner_stair, source_id)


def _expand_framed_door(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
    *,
    flush: bool = False,
) -> list[ClearanceReservation]:
    sid = part.source_id
    width, height = size
    u_mid = u0 + width // 2

    door_lower = resolve_role_block(
        part.roles, "door", "minecraft:oak_door",
        facing="north", half="lower", hinge="left", open="false",
    )
    door_upper = resolve_role_block(
        part.roles, "door", "minecraft:oak_door",
        facing="north", half="upper", hinge="left", open="false",
    )
    if flush:
        _place(volume, frame, u_mid, v0, w0, door_lower, sid)
        _place(volume, frame, u_mid, v0 + 1, w0, door_upper, sid)
        return [
            ClearanceReservation(
                owner_id=sid,
                kind="door_exterior",
                bounds=frame.to_world_aabb((u_mid, u_mid), (v0, v0 + 1), (w0 + 1, w0 + 1)),
            ),
            ClearanceReservation(
                owner_id=sid,
                kind="door_interior",
                bounds=frame.to_world_aabb((u_mid, u_mid), (v0, v0 + 1), (w0 - 1, w0 - 1)),
            ),
        ]
    lintel = resolve_role_block(
        part.roles, "trim_stairs", "minecraft:oak_stairs",
        facing="north", half="top", shape="straight",
    )
    step = resolve_role_block(
        part.roles, "door_step", "minecraft:stone_brick_slab", type="bottom",
    )
    if "door_hood" in part.roles:
        raw_hood = resolve_role_block(part.roles, "door_hood", "minecraft:spruce_slab")
        if raw_hood.id.endswith("_slab"):
            hood = raw_hood.with_property("type", "top")
        elif raw_hood.id.endswith("_stairs"):
            hood = raw_hood.with_defaults({"facing": "north", "half": "bottom", "shape": "straight"})
        else:
            hood = raw_hood
    else:
        hood = resolve_role_block(
            part.roles, "trim_stairs", "minecraft:oak_stairs",
            facing="north", half="bottom", shape="straight",
        )

    _place(volume, frame, u_mid, v0, w0, door_lower, sid)
    _place(volume, frame, u_mid, v0 + 1, w0, door_upper, sid)
    if height >= 3:
        _place(volume, frame, u_mid, v0 + 2, w0, lintel, sid)

    if width >= 3:
        frame_block = resolve_role_block(
            part.roles, "door_frame", part.roles.get("pillar", "minecraft:oak_log"),
        )
        if frame_block.id.endswith("_log") or frame_block.id.endswith("_wood"):
            frame_block = frame_block.with_defaults({"axis": "y"})
        corbel = resolve_role_block(
            part.roles, "trim_stairs", "minecraft:oak_stairs",
            facing="north", half="top", shape="straight",
        )
        for u_side in (u0, u0 + width - 1):
            for v in range(v0, v0 + height):
                _place(volume, frame, u_side, v, w0, frame_block, sid)
            if height >= 3:
                _place(volume, frame, u_side, v0 + height - 2, w0 + 1, corbel, sid)
        for u in range(u0, u0 + width):
            _place(volume, frame, u, v0 - 1, w0 + 1, step, sid)
            if height >= 3:
                _place(volume, frame, u, v0 + height - 1, w0 + 1, hood, sid)
    else:
        _place(volume, frame, u_mid, v0 - 1, w0 + 1, step, sid)
        if height >= 3:
            _place(volume, frame, u_mid, v0 + 2, w0 + 1, hood, sid)

    return [
        ClearanceReservation(
            owner_id=sid,
            kind="door_exterior",
            bounds=frame.to_world_aabb((u_mid, u_mid), (v0, v0 + 1), (w0 + 1, w0 + 1)),
        ),
        ClearanceReservation(
            owner_id=sid,
            kind="door_interior",
            bounds=frame.to_world_aabb((u_mid, u_mid), (v0, v0 + 1), (w0 - 1, w0 - 1)),
        ),
    ]


def _expand_shuttered_window(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
    *,
    flush: bool = False,
    enable_shutters: bool = True,
    enable_trim: bool = True,
) -> list[ClearanceReservation]:
    sid = part.source_id
    width, height = size
    glazing = _make_glazing_state(part.roles)
    # 内側開口幅 (u0+1 .. u0+width-2)、高さ (v0+1 .. v0+height-2)
    u_inner_lo = u0 + 1
    u_inner_hi = u0 + width - 2
    v_inner_lo = v0 + 1
    v_inner_hi = v0 + height - 2
    if flush:
        for u in range(u_inner_lo, u_inner_hi + 1):
            for v in range(v_inner_lo, v_inner_hi + 1):
                _place(volume, frame, u, v, w0, glazing, sid)
        return [
            ClearanceReservation(
                owner_id=sid,
                kind="daylight",
                bounds=frame.to_world_aabb(
                    (u_inner_lo, u_inner_hi),
                    (v_inner_lo, v_inner_hi),
                    (w0 + 1, w0 + 1),
                ),
            )
        ]

    sill = resolve_role_block(
        part.roles, "trim_stairs", "minecraft:oak_stairs",
        facing="north", half="top", shape="straight",
    )
    lintel = resolve_role_block(
        part.roles, "trim_stairs", "minecraft:oak_stairs",
        facing="north", half="bottom", shape="straight",
    )
    shutter = resolve_role_block(
        part.roles, "shutter", "minecraft:spruce_trapdoor",
        facing="south", half="bottom", open="true",
    )
    sill_proj = _resolve_derived_slab(
        part.roles, "window_sill_slab", "trim_stairs", "minecraft:oak_slab", slab_type="top",
    )
    hood_proj = _resolve_derived_slab(
        part.roles, "window_hood_slab", "trim_stairs", "minecraft:oak_slab", slab_type="bottom",
    )

    mullion_prop = part.props.get("mullion")
    mullion_cols = _compute_mullion_columns(
        u_inner_lo,
        u_inner_hi,
        total_width=width,
        mullion_prop=mullion_prop,
    )
    mullion_block = (
        _resolve_mullion_block(part.roles, sill, mullion_prop=mullion_prop)
        if mullion_cols
        else None
    )

    for u in range(u_inner_lo, u_inner_hi + 1):
        _place(volume, frame, u, v0, w0, sill, sid)
        if enable_trim:
            _place(volume, frame, u, v0, w0 + 1, sill_proj, sid)
        for v in range(v_inner_lo, v_inner_hi + 1):
            if u in mullion_cols and mullion_block is not None:
                _place(volume, frame, u, v, w0, mullion_block, sid)
            else:
                _place(volume, frame, u, v, w0, glazing, sid)
        _place(volume, frame, u, v0 + height - 1, w0, lintel, sid)
        if height >= 3 and enable_trim:
            _place(volume, frame, u, v0 + height - 1, w0 + 1, hood_proj, sid)

    if enable_shutters:
        for v in range(v_inner_lo, v_inner_hi + 1):
            _place(volume, frame, u0, v, w0 + 1, shutter, sid)
            _place(volume, frame, u0 + width - 1, v, w0 + 1, shutter, sid)

    return [
        ClearanceReservation(
            owner_id=sid,
            kind="daylight",
            bounds=frame.to_world_aabb(
                (u_inner_lo, u_inner_hi),
                (v_inner_lo, v_inner_hi),
                (w0 + 1, w0 + 1),
            ),
        )
    ]


def _expand_recessed_window(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
    *,
    flush: bool = False,
    enable_trim: bool = True,
) -> list[ClearanceReservation]:
    sid = part.source_id
    width, height = size
    glazing = _make_glazing_state(part.roles)
    v_glass_lo = v0 + 1
    v_glass_hi = v0 + height - 2 if height >= 3 else v0 + height - 1
    if flush:
        for u in range(u0, u0 + width):
            for v in range(v_glass_lo, v_glass_hi + 1):
                _place(volume, frame, u, v, w0, glazing, sid)
        return [
            ClearanceReservation(
                owner_id=sid,
                kind="daylight",
                bounds=frame.to_world_aabb(
                    (u0, u0 + width - 1),
                    (v_glass_lo, v_glass_hi),
                    (w0 + 1, w0 + 1),
                ),
            )
        ]

    sill = resolve_role_block(
        part.roles, "trim_stairs", "minecraft:oak_stairs",
        facing="north", half="top", shape="straight",
    )
    lintel = resolve_role_block(
        part.roles, "trim_stairs", "minecraft:oak_stairs",
        facing="north", half="bottom", shape="straight",
    )
    sill_proj = _resolve_derived_slab(
        part.roles, "window_sill_slab", "trim_stairs", "minecraft:oak_slab", slab_type="top",
    )
    hood_proj = _resolve_derived_slab(
        part.roles, "window_hood_slab", "trim_stairs", "minecraft:oak_slab", slab_type="bottom",
    )

    mullion_prop = part.props.get("mullion")
    mullion_cols = _compute_mullion_columns(
        u0,
        u0 + width - 1,
        total_width=width,
        mullion_prop=mullion_prop,
    )
    mullion_block = (
        _resolve_mullion_block(part.roles, sill, mullion_prop=mullion_prop)
        if mullion_cols
        else None
    )

    for u in range(u0, u0 + width):
        _place(volume, frame, u, v0, w0, sill, sid)
        if enable_trim:
            _place(volume, frame, u, v0, w0 + 1, sill_proj, sid)
        for v in range(v_glass_lo, v_glass_hi + 1):
            if u in mullion_cols and mullion_block is not None:
                _place(volume, frame, u, v, w0, mullion_block, sid)
            else:
                _place(volume, frame, u, v, w0, glazing, sid)
        if height >= 3:
            _place(volume, frame, u, v0 + height - 1, w0, lintel, sid)
            if enable_trim:
                _place(volume, frame, u, v0 + height - 1, w0 + 1, hood_proj, sid)

    return [
        ClearanceReservation(
            owner_id=sid,
            kind="daylight",
            bounds=frame.to_world_aabb(
                (u0, u0 + width - 1),
                (v_glass_lo, v_glass_hi),
                (w0 + 1, w0 + 1),
            ),
        )
    ]


def _expand_slit_window(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
) -> list[ClearanceReservation]:
    sid = part.source_id
    width, height = size
    glazing = _make_glazing_state(part.roles)
    mullion_prop = part.props.get("mullion")
    mullion_cols = _compute_mullion_columns(
        u0,
        u0 + width - 1,
        total_width=width,
        mullion_prop=mullion_prop,
    )
    ref_block = resolve_role_block(part.roles, "trim_stairs", "minecraft:oak_stairs")
    mullion_block = (
        _resolve_mullion_block(part.roles, ref_block, mullion_prop=mullion_prop)
        if mullion_cols
        else None
    )
    for u in range(u0, u0 + width):
        for v in range(v0, v0 + height):
            if u in mullion_cols and mullion_block is not None:
                _place(volume, frame, u, v, w0, mullion_block, sid)
            else:
                _place(volume, frame, u, v, w0, glazing, sid)
    return [
        ClearanceReservation(
            owner_id=sid,
            kind="daylight",
            bounds=frame.to_world_aabb(
                (u0, u0 + width - 1),
                (v0, v0 + height - 1),
                (w0 + 1, w0 + 1),
            ),
        )
    ]


def _expand_column_capital(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
) -> list[ClearanceReservation]:
    sid = part.source_id
    width, _ = size
    for u in range(u0, u0 + width):
        _place_around_column(
            volume,
            frame,
            u,
            v0,
            w0,
            part.roles,
            "capital_stairs",
            "minecraft:oak_stairs",
            is_base=False,
            source_id=sid,
        )
    return []


def _place_beam_corbel_column(
    volume: BlockVolume,
    frame: LocalFrame,
    roles: Mapping[str, str],
    u: int,
    v: int,
    w0: int,
    source_id: str,
    *,
    include_lower: bool = True,
    locked_stairs_out: set[Vec3] | None = None,
) -> Vec3:
    """単一列 ``u`` の高さ ``v`` へ持ち送り階段（＋条件付き下段受けスラブ）を配置する共通ヘルパー。"""
    corbel = resolve_role_block(
        roles, "corbel_stairs", roles.get("trim_stairs", "minecraft:oak_stairs"),
        facing="north", half="top", shape="straight",
    )
    corbel_pos = _place(volume, frame, u, v, w0 + 1, corbel, source_id)
    if locked_stairs_out is not None and corbel.id.endswith("_stairs"):
        locked_stairs_out.add(corbel_pos)
    if include_lower:
        lower_corbel = _resolve_derived_slab(
            roles, "corbel_lower", "corbel_stairs", "minecraft:oak_slab", slab_type="top",
        )
        lower_pos = frame.to_world(u, v - 1, w0 + 1)
        wall_pos = frame.to_world(u, v - 1, w0)
        if _is_empty_cell(volume, lower_pos) and _is_solid_cell(volume, wall_pos):
            _place(volume, frame, u, v - 1, w0 + 1, lower_corbel, source_id)
    return corbel_pos


def _expand_beam_corbel(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
) -> list[ClearanceReservation]:
    sid = part.source_id
    width, _ = size
    for u in range(u0, u0 + width):
        _place_beam_corbel_column(volume, frame, part.roles, u, v0, w0, sid, include_lower=True)
    return []


def _expand_backed_bargeboard(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
) -> list[ClearanceReservation]:
    sid = part.source_id
    width, _ = size
    backing = resolve_role_block(
        part.roles, "roof_backing", "minecraft:spruce_stairs",
        facing="south", half="top", shape="straight",
    )
    drop_trim = _resolve_derived_slab(
        part.roles, "bargeboard_drop", "roof_backing", "minecraft:spruce_slab", slab_type="top",
    )
    for u in range(u0, u0 + width):
        _place(volume, frame, u, v0, w0 + 1, backing, sid)

    # 端飾り・中央段差飾り（幅3以上または endDrop 指定時）
    if width >= 3 or bool(part.props.get("endDrop", False)):
        drop_us = [u0, u0 + width - 1]
        if width >= 5:
            drop_us.append(u0 + width // 2)
        for du in sorted(set(drop_us)):
            drop_pos = frame.to_world(du, v0 - 1, w0 + 1)
            if _is_empty_cell(volume, drop_pos):
                _place(volume, frame, du, v0 - 1, w0 + 1, drop_trim, sid)
    return []


def _expand_ridge_finial(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
) -> list[ClearanceReservation]:
    """棟端の鬼瓦・懸魚・頂部フィニアルを展開する（既存棟頂の高さを自動探索し、未検出時は ``v0`` へフォールバック）。"""
    sid = part.source_id
    _, height = size

    # u0 列（w0 または w0+1）の既存屋根・棟頂の最高 Y を自動探索
    base_world = frame.to_world(u0, v0, w0)
    bounds = volume.bounds()
    v_ridge = v0
    if bounds is not None:
        max_found_y: int | None = None
        for dw in (0, 1):
            probe = frame.to_world(u0, v0, w0 + dw)
            for y in range(bounds.max.y, base_world.y - 1, -1):
                if _is_solid_cell(volume, Vec3(probe.x, y, probe.z)):
                    if max_found_y is None or y > max_found_y:
                        max_found_y = y
                    break
        if max_found_y is not None:
            v_ridge = v0 + (max_found_y - base_world.y)

    corbel = resolve_role_block(
        part.roles, "trim_stairs", "minecraft:oak_stairs",
        facing="north", half="top", shape="straight",
    )
    post = resolve_role_block(
        part.roles, "roof_finial_post", "minecraft:stone_brick_wall",
    )
    finial_raw = resolve_role_block(
        part.roles, "roof_finial", part.roles.get("roof_ridge_cap", "minecraft:stone_brick_slab"),
    )
    finial = (
        finial_raw.with_property("type", "bottom")
        if finial_raw.id.endswith("_slab")
        else finial_raw
    )

    # 棟端下の逆さ階段受け（空きかつ背後に支持あり）
    under_pos = frame.to_world(u0, v_ridge - 1, w0 + 1)
    under_back = frame.to_world(u0, v_ridge - 1, w0)
    if _is_empty_cell(volume, under_pos) and _is_solid_cell(volume, under_back):
        _place(volume, frame, u0, v_ridge - 1, w0 + 1, corbel, sid)

    # 鬼瓦ポスト（棟端 w0+1）と頂部フィニアル
    _place(volume, frame, u0, v_ridge, w0 + 1, post, sid)
    if height >= 2:
        _place(volume, frame, u0, v_ridge + 1, w0 + 1, finial, sid)
        ridge_cap_pos = frame.to_world(u0, v_ridge + 1, w0)
        if _is_empty_cell(volume, ridge_cap_pos) and _is_solid_cell(volume, frame.to_world(u0, v_ridge, w0)):
            _place(volume, frame, u0, v_ridge + 1, w0, finial, sid)
    else:
        _place(volume, frame, u0, v_ridge, w0 + 1, finial, sid)
    return []


def _expand_hip_corner_trim(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
) -> list[ClearanceReservation]:
    """寄棟・入母屋の軒角へ外角マイター階段・反り先端スラブ・下面持ち送りを展開する。"""
    sid = part.source_id
    width, _ = size
    corner_side = str(part.props.get("corner", "right"))
    miter_shape = "outer_left" if corner_side == "left" else "outer_right"

    corner_stair = resolve_role_block(
        part.roles, "roof_stairs", "minecraft:spruce_stairs",
        facing="north", half="bottom", shape=miter_shape,
    )
    tip_slab = _resolve_derived_slab(
        part.roles, "roof_ridge_cap", "roof_stairs", "minecraft:spruce_slab", slab_type="bottom",
    )
    under_corbel = resolve_role_block(
        part.roles, "roof_backing", "minecraft:spruce_stairs",
        facing="north", half="top", shape="straight",
    )

    for u in range(u0, u0 + width):
        _place(volume, frame, u, v0, w0 + 1, corner_stair, sid)
        _place(volume, frame, u, v0, w0 + 2, tip_slab, sid)
        under_pos = frame.to_world(u, v0 - 1, w0 + 1)
        if _is_empty_cell(volume, under_pos):
            _place(volume, frame, u, v0 - 1, w0 + 1, under_corbel, sid)
    return []


def _expand_hanging_lantern(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    *,
    snap_to_support: bool = False,
) -> list[ClearanceReservation]:
    sid = part.source_id
    lantern = resolve_role_block(part.roles, "lantern", "minecraft:lantern", hanging="true")
    pos = frame.to_world(u0, v0, w0)
    if snap_to_support and w0 == 0 and volume.get(pos + Vec3(0, 1, 0)) is None:
        bounds = volume.bounds()
        if bounds is not None:
            for y in range(pos.y + 1, bounds.max.y + 1):
                above = Vec3(pos.x, y, pos.z)
                state = volume.get(above)
                if state is not None and state.id != "minecraft:air":
                    pos = Vec3(pos.x, y - 1, pos.z)
                    break
    volume.set(pos, frame.transform_state(lantern), source_id=sid)
    return []


def _expand_hearth_assembly(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
) -> list[ClearanceReservation]:
    """水平面床ホスト上の暖炉小物。中央 ``u0`` を中心に接地・面接触する炉床＋焚き火＋囲い・マントル棚・煙道を配置する。"""
    sid = part.source_id
    width, height = size
    flue_height = int(part.props.get("flueHeight", 0))
    base_block = resolve_role_block(part.roles, "hearth_base", "minecraft:cobblestone")
    fire_block = resolve_role_block(
        part.roles, "hearth_fire", "minecraft:campfire", facing="south", lit="true",
    )
    trim_left = resolve_role_block(
        part.roles, "hearth_trim", "minecraft:stone_brick_stairs",
        facing="east", half="bottom", shape="straight",
    )
    trim_right = resolve_role_block(
        part.roles, "hearth_trim", "minecraft:stone_brick_stairs",
        facing="west", half="bottom", shape="straight",
    )
    hood_slab = resolve_role_block(
        part.roles, "hearth_slab", "minecraft:stone_brick_slab", type="top",
    )
    mantel_stair = resolve_role_block(
        part.roles, "hearth_trim", "minecraft:stone_brick_stairs",
        facing="north", half="top", shape="straight",
    )

    if width >= 3:
        # 既存炉床3セル (w0) および w0+1 の3セル互換を維持
        _place(volume, frame, u0 - 1, v0, w0, base_block, sid)
        _place(volume, frame, u0, v0, w0, fire_block, sid)
        _place(volume, frame, u0 + 1, v0, w0, base_block, sid)
        if height >= 2 or flue_height > 0:
            _place(volume, frame, u0 - 1, v0, w0 + 1, trim_left, sid)
            _place(volume, frame, u0, v0, w0 + 1, hood_slab, sid)
            _place(volume, frame, u0 + 1, v0, w0 + 1, trim_right, sid)
        if height >= 3 or flue_height > 0:
            # 袖壁・張り出しマントル棚 (w0+2)
            for du in (-1, 0, 1):
                _place(volume, frame, u0 + du, v0, w0 + 2, base_block, sid)
                front_pos = frame.to_world(u0 + du, v0 - 1, w0 + 2)
                if _is_empty_cell(volume, front_pos):
                    _place(volume, frame, u0 + du, v0 - 1, w0 + 2, mantel_stair, sid)
            # 中央煙道 (w0+3..)
            total_h = max(height, 2 + flue_height)
            for dw in range(3, total_h):
                _place(volume, frame, u0, v0, w0 + dw, base_block, sid)
    else:
        _place(volume, frame, u0, v0, w0, fire_block, sid)
        if height >= 2 or flue_height > 0:
            _place(volume, frame, u0, v0, w0 + 1, hood_slab, sid)
        if height >= 3 or flue_height > 0:
            total_h = max(height, 2 + flue_height)
            for dw in range(2, total_h):
                _place(volume, frame, u0, v0, w0 + dw, base_block, sid)
    return []


def _expand_rect_archway(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
) -> list[ClearanceReservation]:
    """矩形まぐさ通行開口（``opening.archway`` の幅 1..2 縮退先を含む）。密度 0 でも窓ガラスで閉塞しない。"""
    sid = part.source_id
    width, height = size
    air = BlockState.of("minecraft:air")
    arch_block = resolve_role_block(
        part.roles, "arch_stone", part.roles.get("pillar", "minecraft:stone_bricks"),
    )
    col_base = resolve_role_block(part.roles, "column_base", arch_block.id)
    impost = resolve_role_block(part.roles, "impost", arch_block.id)

    # 通行開口を空気で carve
    for u in range(u0, u0 + width):
        for v in range(v0, v0 + height):
            _place(volume, frame, u, v, w0, air, sid)

    # 両端脚部ピア（礎石 -> ピア -> 起拱受け impost -> まぐさ受け）の鉛直圧縮支持連続接地
    for u_pier in (u0 - 1, u0 + width):
        for v in range(v0, v0 + height + 1):
            if v == v0 and height >= 3:
                cell = col_base
            elif v == v0 + height - 1:
                cell = impost
            else:
                cell = arch_block
            _place(volume, frame, u_pier, v, w0, cell, sid)

    # 上部まぐさ（両端脚部と面接触する連続フルブロック）
    for u in range(u0, u0 + width):
        _place(volume, frame, u, v0 + height, w0, arch_block, sid)

    return [
        ClearanceReservation(
            owner_id=sid,
            kind="arch_opening",
            bounds=frame.to_world_aabb(
                (u0, u0 + width - 1),
                (v0, v0 + height - 1),
                (w0, w0),
            ),
        )
    ]


def _is_existing_reserved_or_solid(volume: BlockVolume, pos: Vec3) -> bool:
    """既存ソリッド構造物（上階床・壁・階段等）または既存 sourceId 付き carve 空洞（階段頭上等）か判定する。"""
    if _is_solid_cell(volume, pos):
        return True
    return volume.source_id_at(pos) is not None


def _expand_structural_column(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
    *,
    host_height_limit: int | None = None,
    locked_stairs_out: set[Vec3] | None = None,
) -> list[ClearanceReservation]:
    """独立・半独立柱（礎石＋axis='y' 柱身＋profile_sweep(column_loop) 柱頭/柱脚整合）。

    階高上限および既存の構造物・上階床・既設階段（頭上クリアランス含む）を侵害しない高さへ自動クランプする。
    """
    from worldforge.ir.micro_ops import ProfileElement, profile_sweep
    from worldforge.model.vec import AABB

    sid = part.source_id
    width, req_height = size
    col_w = max(1, min(2, width))
    col_d = col_w

    # floor ホスト時は柱用の鉛直フレーム (u=+X, v=+Y, w=+Z) へ変換
    is_horizontal_host = frame.host in ("floor", "ceiling")
    if is_horizontal_host:
        base_pos = frame.to_world(u0, v0, w0)
        from worldforge.model.transform import Transform

        col_frame = LocalFrame(
            host="south",
            origin=base_pos,
            u_axis=Vec3(1, 0, 0),
            v_axis=Vec3(0, 1, 0),
            w_axis=Vec3(0, 0, 1),
            state_transform=Transform.identity(),
        )
        cu0, cv0, cw0 = 0, 0, 0
        max_h = req_height
    else:
        col_frame = frame
        cu0, cv0, cw0 = u0, v0, w0
        max_h = (
            max(0, min(req_height, host_height_limit - cv0))
            if host_height_limit is not None
            else req_height
        )

    if max_h <= 0:
        return []

    core_u = range(cu0, cu0 + col_w)
    core_w = range(cw0 - col_d + 1, cw0 + 1)

    # 上方にある既設構造物（上階床・階段・階段頭上 carve 等）を上書きしないよう高さを安全クランプ
    # 壁面ホストの柱は壁面 w0 内へ埋め込む場合があるため、floor ホスト時は全コア既存予約を回避し、
    # 壁面ホスト時は階段・上階床（source_id が walls/foundation 以外）の衝突を回避する
    eff_height = 0
    for dv in range(max_h):
        blocked = False
        for u in core_u:
            for w in core_w:
                pos = col_frame.to_world(u, cv0 + dv, w)
                if is_horizontal_host:
                    if _is_existing_reserved_or_solid(volume, pos):
                        blocked = True
                        break
                else:
                    existing_sid = volume.source_id_at(pos)
                    if existing_sid is not None and ".walls." not in existing_sid and not existing_sid.startswith("host."):
                        blocked = True
                        break
            if blocked:
                break
        if blocked:
            break
        eff_height = dv + 1

    if eff_height <= 0:
        return []

    base_block = resolve_role_block(
        part.roles, "column_base", part.roles.get("foundation", "minecraft:polished_andesite"),
    )
    shaft_block = resolve_role_block(part.roles, "pillar", "minecraft:oak_log", axis="y")

    # 既存ソリッド壁・階段・階段頭上 carve を破壊しないよう、柱コア外の既存占有/予約セルを保護クリアランスとして収集
    protected: list[AABB] = []
    for dv in (0, eff_height - 1):
        for u in range(cu0 - 1, cu0 + col_w + 1):
            for w in range(cw0 - col_d, cw0 + 2):
                if u in core_u and w in core_w:
                    continue
                pos = col_frame.to_world(u, cv0 + dv, w)
                if _is_existing_reserved_or_solid(volume, pos):
                    protected.append(AABB(pos, pos))

    # 1. 柱コア（礎石 + axis='y' 柱身）
    for v in range(cv0, cv0 + eff_height):
        state = base_block if v == cv0 else shaft_block
        for u in core_u:
            for w in core_w:
                _place(volume, col_frame, u, v, w, state, sid)

    # 2. profile_sweep(path_kind="column_loop") で柱脚・柱頭リングを 4 方位・鏡映整合で展開
    enable_base = bool(part.props.get("columnBase", eff_height >= 3))
    enable_capital = bool(part.props.get("columnCapital", eff_height >= 2))
    sweep_profile: list[ProfileElement] = []
    if enable_base:
        sweep_profile.append(
            ProfileElement(
                dv=0,
                dw=1,
                block_shape="stairs_bottom",
                facing_mode="inward",
                role="capital_stairs",
            )
        )
    if enable_capital:
        sweep_profile.append(
            ProfileElement(
                dv=eff_height - 1,
                dw=1,
                block_shape="stairs_top",
                facing_mode="inward",
                role="capital_stairs",
            )
        )

    if sweep_profile:
        sweep_roles = dict(part.roles)
        if "capital_stairs" not in sweep_roles:
            sweep_roles["capital_stairs"] = sweep_roles.get("trim_stairs", "minecraft:stone_brick_stairs")
        res = profile_sweep(
            volume,
            col_frame,
            sweep_profile,
            path_kind="column_loop",
            u0=cu0,
            v0=cv0,
            w0=cw0,
            width=col_w,
            height=eff_height,
            depth=col_d,
            roles=sweep_roles,
            clearances=protected,
            lock_stairs=True,
            source_id=sid,
        )
        if locked_stairs_out is not None:
            locked_stairs_out.update(res.locked_stair_positions)

    return []


def _expand_structural_beam(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
    *,
    host_height_limit: int | None = None,
    locked_stairs_out: set[Vec3] | None = None,
) -> list[ClearanceReservation]:
    """水平梁（向きに応じた水平 axis 自動変換＋両端 beam_corbel 受け）。"""
    sid = part.source_id
    width, height = size
    raw_v_beam = v0 + height - 1
    v_beam = (
        min(raw_v_beam, max(0, host_height_limit - 1))
        if host_height_limit is not None
        else raw_v_beam
    )
    w_beam = w0 + 1

    # 基準フレーム (south 壁: u=+X) の水平軸 axis="x" を付与し、transform_state で east/west は axis="z" へ変換
    beam_state = resolve_role_block(part.roles, "beam", "minecraft:oak_log", axis="x")
    for u in range(u0, u0 + width):
        _place(volume, frame, u, v_beam, w_beam, beam_state, sid)

    # 両端 beam_corbel 受け（既存 beam_corbel ヘルパーと実装を一本化）
    end_us = (u0,) if width == 1 else (u0, u0 + width - 1)
    for u_end in end_us:
        _place_beam_corbel_column(
            volume,
            frame,
            part.roles,
            u_end,
            v_beam - 1,
            w0,
            sid,
            include_lower=(height >= 3),
            locked_stairs_out=locked_stairs_out,
        )

    return []


def _make_part_local_frame(
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    width: int,
    *,
    mirrored: bool = False,
) -> LocalFrame:
    """ホスト変換済みフレームの ``(u0, v0, w0)`` を原点とする部品局所フレームを返す。

    ``mirrored=True`` の場合、ホスト配置座標・方位は再鏡映せず、
    部品幅 ``width`` の範囲内でのみ未変換の局所形状を鏡映する（二重鏡映禁止）。
    """
    from worldforge.ir.micro_ops import mirror_local_frame

    local = LocalFrame(
        host=frame.host,
        origin=frame.to_world(u0, v0, w0),
        u_axis=frame.u_axis,
        v_axis=frame.v_axis,
        w_axis=frame.w_axis,
        state_transform=frame.state_transform,
    )
    if mirrored:
        return mirror_local_frame(local, max(1, width))
    return local


def _resolve_full_opaque_backing(roles: Mapping[str, str]) -> tuple[BlockState, BlockState]:
    """三段階窓枠の壁材および 6 面 256px フル不透過な背面裏打ちブロックを解決する。"""
    from worldforge.ir.primitives import _is_full_opaque_cell

    wall_block = resolve_role_block(roles, "wall", "minecraft:stone_bricks")
    backing_cand = resolve_role_block(roles, "backing", wall_block.id)

    def _is_full(st: BlockState) -> bool:
        probe = BlockVolume()
        origin = Vec3(0, 0, 0)
        probe.set(origin, st)
        return _is_full_opaque_cell(probe, origin)

    if not _is_full(wall_block):
        wall_block = BlockState.of("minecraft:stone_bricks")
    backing_block = backing_cand if _is_full(backing_cand) else wall_block
    return wall_block, backing_block


def _expand_tri_depth_window(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
    *,
    flush: bool = False,
    existing_clearances: Sequence[ClearanceReservation] = (),
    locked_stairs_out: set[Vec3] | None = None,
) -> list[ClearanceReservation]:
    """三段階奥行き窓枠（外額縁 w=+1 + 中間彫込み枠 w=0 + 後退ガラス＆6面256px裏打ち w=-1）。"""
    from worldforge.ir.micro_ops import (
        ProfileElement,
        SculptCell,
        compose_micro_op_results,
        profile_sweep,
        relief_recess,
        stair_sculpt,
    )
    from worldforge.model.vec import AABB

    sid = part.source_id
    width, height = size
    pframe = _make_part_local_frame(frame, u0, v0, w0, width, mirrored=part.mirrored)
    u_lo, u_hi = 1, width - 2
    v_lo, v_hi = 1, height - 2
    glass_w = max(1, u_hi - u_lo + 1)
    glass_h = max(1, v_hi - v_lo + 1)
    glazing = _make_glazing_state(part.roles)

    if flush:
        for u in range(u_lo, u_hi + 1):
            for v in range(v_lo, v_hi + 1):
                _place(volume, pframe, u, v, 0, glazing, sid)
        return [
            ClearanceReservation(
                owner_id=sid,
                kind="daylight",
                bounds=pframe.to_world_aabb((u_lo, u_hi), (v_lo, v_hi), (1, 1)),
            )
        ]

    wall_block, backing_block = _resolve_full_opaque_backing(part.roles)
    eff_roles = dict(part.roles)
    eff_roles.setdefault("trim_stairs", "minecraft:stone_brick_stairs")
    eff_roles["wall"] = wall_block.id
    eff_roles["backing"] = backing_block.id
    constraints = getattr(volume, "geometry_constraints", None)

    # 1. w=-1: 後退彫込み + 6面256px気密裏打ち + 後退ガラス（広幅時マリオン分割）
    relief_res = relief_recess(
        volume,
        pframe,
        u0=u_lo,
        v0=v_lo,
        w0=0,
        width=glass_w,
        height=glass_h,
        depth=-1,
        mode="relief",
        block=wall_block,
        backing_block=backing_block,
        stepped=False,
        auto_backing=True,
        constraints=constraints,
        source_id=sid,
    )

    mullion_prop = part.props.get("mullion")
    mullion_cols = _compute_mullion_columns(
        u_lo,
        u_hi,
        total_width=width,
        mullion_prop=mullion_prop,
    )
    ref_stair = resolve_role_block(eff_roles, "trim_stairs", "minecraft:stone_brick_stairs")
    mullion_block = (
        _resolve_mullion_block(eff_roles, ref_stair, mullion_prop=mullion_prop)
        if mullion_cols
        else None
    )
    for u in range(u_lo, u_hi + 1):
        for v in range(v_lo, v_hi + 1):
            if u in mullion_cols and mullion_block is not None:
                _place(volume, pframe, u, v, -1, mullion_block, sid)
            else:
                _place(volume, pframe, u, v, -1, glazing, sid)

    # 2. w=0: 中間彫込み枠（stair_sculpt による窓台・鴨居・左右竪枠・4角支持）
    sculpt_cells: list[SculptCell] = []
    for u in range(u_lo, u_hi + 1):
        sculpt_cells.append(
            SculptCell(
                du=u,
                dv=0,
                dw=0,
                kind="stairs",
                role="trim_stairs",
                facing="north",
                half="bottom",
                shape="straight",
                lock_stair=True,
            )
        )
        sculpt_cells.append(
            SculptCell(
                du=u,
                dv=height - 1,
                dw=0,
                kind="stairs",
                role="trim_stairs",
                facing="north",
                half="top",
                shape="straight",
                lock_stair=True,
            )
        )
    for v in range(v_lo, v_hi + 1):
        sculpt_cells.append(
            SculptCell(
                du=0,
                dv=v,
                dw=0,
                kind="stairs",
                role="trim_stairs",
                facing="west",
                half="bottom",
                shape="straight",
                lock_stair=True,
            )
        )
        sculpt_cells.append(
            SculptCell(
                du=width - 1,
                dv=v,
                dw=0,
                kind="stairs",
                role="trim_stairs",
                facing="east",
                half="bottom",
                shape="straight",
                lock_stair=True,
            )
        )
    for cu, cv in ((0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)):
        sculpt_cells.append(
            SculptCell(
                du=cu,
                dv=cv,
                dw=0,
                kind="full",
                role="wall",
                block=wall_block,
                lock_stair=False,
            )
        )
    sculpt_res = stair_sculpt(
        volume,
        pframe,
        sculpt_cells,
        u0=0,
        v0=0,
        w0=0,
        roles=eff_roles,
        constraints=constraints,
        source_id=sid,
    )

    # 3. w=+1: 外額縁（profile_sweep(path_kind="rect_frame") による庇・窓台・マイター枠）
    outer_clearances: list[ClearanceReservation | AABB] = list(existing_clearances)
    for du in range(width):
        for dv in range(height):
            pos = pframe.to_world(du, dv, 1)
            if _is_solid_cell(volume, pos):
                outer_clearances.append(AABB(pos, pos))

    sweep_res = profile_sweep(
        volume,
        pframe,
        (
            ProfileElement(
                dv=0,
                dw=1,
                block_shape="stairs_frame",
                facing_mode="inward",
                role="trim_stairs",
            ),
        ),
        path_kind="rect_frame",
        u0=u_lo,
        v0=v_lo,
        w0=0,
        width=glass_w,
        height=glass_h,
        roles=eff_roles,
        clearances=outer_clearances,
        lock_stairs=True,
        constraints=constraints,
        source_id=sid,
    )

    composed = compose_micro_op_results(relief_res, sculpt_res, sweep_res, source_id=sid)
    if locked_stairs_out is not None:
        locked_stairs_out.update(composed.locked_stair_positions)

    return [
        ClearanceReservation(
            owner_id=sid,
            kind="daylight",
            bounds=pframe.to_world_aabb((u_lo, u_hi), (v_lo, v_hi), (1, 1)),
        )
    ]


def _expand_curved_column_capital(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
    *,
    existing_clearances: Sequence[ClearanceReservation] = (),
    locked_stairs_out: set[Vec3] | None = None,
) -> list[ClearanceReservation]:
    """多段曲線柱頭（profile_sweep(column_loop) 多段拡幅リング + stair_sculpt アバカス/持ち送り彫刻）。"""
    from worldforge.ir.micro_ops import (
        ProfileElement,
        SculptCell,
        compose_micro_op_results,
        profile_sweep,
        stair_sculpt,
    )
    from worldforge.model.vec import AABB

    sid = part.source_id
    width, height = size
    col_w = max(1, min(2, width))
    col_d = col_w
    pframe = _make_part_local_frame(frame, u0, v0, w0, col_w, mirrored=part.mirrored)

    core_u = range(0, col_w)
    core_w = range(-col_d + 1, 1)
    protected: list[ClearanceReservation | AABB] = list(existing_clearances)
    for dv in range(height):
        for u in range(-1, col_w + 1):
            for w in range(-col_d, 2):
                if u in core_u and w in core_w:
                    continue
                pos = pframe.to_world(u, dv, w)
                if _is_existing_reserved_or_solid(volume, pos):
                    protected.append(AABB(pos, pos))

    eff_roles = dict(part.roles)
    eff_roles.setdefault("capital_stairs", eff_roles.get("trim_stairs", "minecraft:oak_stairs"))
    eff_roles.setdefault("trim", eff_roles.get("pillar", "minecraft:oak_planks"))

    # 1. 多段拡幅リング（profile_sweep(path_kind="column_loop")）
    sweep_profile: list[ProfileElement] = [
        ProfileElement(
            dv=0,
            dw=1,
            block_shape="stairs_top",
            facing_mode="inward",
            role="capital_stairs",
        )
    ]
    if height >= 3:
        for mid_dv in range(1, height - 1):
            sweep_profile.append(
                ProfileElement(
                    dv=mid_dv,
                    dw=1,
                    block_shape="stairs_top",
                    facing_mode="inward",
                    role="capital_stairs",
                )
            )
    if height >= 2:
        sweep_profile.append(
            ProfileElement(
                dv=height - 1,
                dw=1,
                block_shape="slab_top",
                facing_mode="inward",
                role="trim",
            )
        )

    sweep_res = profile_sweep(
        volume,
        pframe,
        sweep_profile,
        path_kind="column_loop",
        u0=0,
        v0=0,
        w0=0,
        width=col_w,
        height=height,
        depth=col_d,
        roles=eff_roles,
        clearances=protected,
        lock_stairs=True,
        source_id=sid,
    )

    # 2. 上段アバカス/持ち送り彫刻（stair_sculpt）
    top_dv = height - 1
    sculpt_cells: list[SculptCell] = []
    for du in range(col_w):
        sculpt_cells.append(
            SculptCell(
                du=du,
                dv=top_dv,
                dw=1,
                kind="stairs",
                role="capital_stairs",
                facing="north",
                half="top",
                shape="straight",
                lock_stair=True,
            )
        )
        sculpt_cells.append(
            SculptCell(
                du=du,
                dv=top_dv,
                dw=-col_d,
                kind="stairs",
                role="capital_stairs",
                facing="south",
                half="top",
                shape="straight",
                lock_stair=True,
            )
        )
    for dw in range(-col_d + 1, 1):
        sculpt_cells.append(
            SculptCell(
                du=-1,
                dv=top_dv,
                dw=dw,
                kind="stairs",
                role="capital_stairs",
                facing="east",
                half="top",
                shape="straight",
                lock_stair=True,
            )
        )
        sculpt_cells.append(
            SculptCell(
                du=col_w,
                dv=top_dv,
                dw=dw,
                kind="stairs",
                role="capital_stairs",
                facing="west",
                half="top",
                shape="straight",
                lock_stair=True,
            )
        )

    sculpt_res = stair_sculpt(
        volume,
        pframe,
        sculpt_cells,
        u0=0,
        v0=0,
        w0=0,
        roles=eff_roles,
        clearances=protected,
        source_id=sid,
    )

    composed = compose_micro_op_results(sweep_res, sculpt_res, source_id=sid)
    if locked_stairs_out is not None:
        locked_stairs_out.update(composed.locked_stair_positions)
    return []


def _expand_compound_cornice(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
    *,
    existing_clearances: Sequence[ClearanceReservation] = (),
    locked_stairs_out: set[Vec3] | None = None,
) -> list[ClearanceReservation]:
    """複合軒（連続コーニス profile_sweep + 周期持ち送り stair_sculpt + 垂木列 rafter tails）。"""
    from worldforge.ir.micro_ops import (
        ProfileElement,
        SculptCell,
        compose_micro_op_results,
        profile_sweep,
        stair_sculpt,
    )
    from worldforge.ir.primitives import _is_full_opaque_cell
    from worldforge.model.vec import AABB

    sid = part.source_id
    width, _ = size
    pframe = _make_part_local_frame(frame, u0, v0, w0, width, mirrored=part.mirrored)
    corbel_step = max(2, int(part.props.get("corbelStep", 2)))
    rafter_step = max(2, int(part.props.get("rafterStep", 2)))
    enable_rafters = bool(part.props.get("rafterTails", True))
    require_roof_support = bool(part.props.get("requireRoofSupport", False))

    eff_roles = dict(part.roles)
    eff_roles.setdefault("corbel_stairs", eff_roles.get("trim_stairs", "minecraft:oak_stairs"))

    # 既存クリアランスおよび既存ソリッドセルを保護し、低軒下・開口クリアランスを侵害しない
    protected: list[ClearanceReservation | AABB] = list(existing_clearances)
    protected_boxes: list[AABB] = [c.bounds for c in existing_clearances]
    for du in range(width):
        for dv in (-1, 0):
            for dw in (1, 2):
                pos = pframe.to_world(du, dv, dw)
                if _is_solid_cell(volume, pos):
                    box = AABB(pos, pos)
                    protected.append(box)
                    protected_boxes.append(box)

    def _is_protected(pos: Vec3) -> bool:
        return any(box.contains(pos) for box in protected_boxes)

    # 1. 連続コーニス（profile_sweep(path_kind="line")）
    cornice_res = profile_sweep(
        volume,
        pframe,
        (
            ProfileElement(
                dv=0,
                dw=1,
                block_shape="stairs_top",
                facing_mode="inward",
                role="corbel_stairs",
            ),
        ),
        path_kind="line",
        u0=0,
        v0=0,
        w0=0,
        width=width,
        roles=eff_roles,
        clearances=protected,
        lock_stairs=True,
        source_id=sid,
    )
    placed_cornice = set(cornice_res.placed_cells)

    # 2. 周期持ち送り（stair_sculpt、背面フル不透過壁支持＆非クリアランス箇所のみ）
    corbel_cells: list[SculptCell] = []
    for du in range(width):
        if du % corbel_step != 0 and not (width >= 3 and du == width - 1):
            continue
        wall_below = pframe.to_world(du, -1, 0)
        corbel_pos = pframe.to_world(du, -1, 1)
        if (
            _is_full_opaque_cell(volume, wall_below)
            and _is_empty_cell(volume, corbel_pos)
            and not _is_protected(corbel_pos)
        ):
            corbel_cells.append(
                SculptCell(
                    du=du,
                    dv=-1,
                    dw=1,
                    kind="stairs",
                    role="corbel_stairs",
                    facing="north",
                    half="top",
                    shape="straight",
                    lock_stair=True,
                )
            )

    results = [cornice_res]
    if corbel_cells:
        results.append(
            stair_sculpt(
                volume,
                pframe,
                corbel_cells,
                u0=0,
                v0=0,
                w0=0,
                roles=eff_roles,
                clearances=protected,
                source_id=sid,
            )
        )

    # 3. 垂木列（rafter tails: コーニスに 128px 面接触し、直下壁支持により片持ち距離 <= 2 を保つ周期トップハーフ）
    if enable_rafters:
        rafter_slab = _resolve_derived_slab(
            eff_roles, "rafter_slab", "roof_backing", "minecraft:spruce_slab", slab_type="top",
        )
        for du in range(width):
            if du % rafter_step != 0:
                continue
            cornice_pos = pframe.to_world(du, 0, 1)
            rafter_pos = pframe.to_world(du, 0, 2)
            wall_below = pframe.to_world(du, -1, 0)
            roof_above_ok = (not require_roof_support) or _is_solid_cell(
                volume, pframe.to_world(du, 1, 2)
            )
            if (
                cornice_pos in placed_cornice
                and _is_full_opaque_cell(volume, wall_below)
                and roof_above_ok
                and _is_empty_cell(volume, rafter_pos)
                and not _is_protected(rafter_pos)
            ):
                volume.set(rafter_pos, pframe.transform_state(rafter_slab), source_id=sid)

    composed = compose_micro_op_results(*results, source_id=sid)
    if locked_stairs_out is not None:
        locked_stairs_out.update(composed.locked_stair_positions)
    return []


def _expand_basic_shape(
    volume: BlockVolume,
    part: NormalizedPart,
    origin: Vec3,
    existing_clearances: Sequence[ClearanceReservation],
) -> tuple[list[ClearanceReservation], list[CompileNotice], frozenset[Vec3]]:
    from worldforge.ir.micro_ops import _ClearanceGuardedVolume
    from worldforge.ir.primitives import (
        CylinderOpening,
        extrude_profile_section,
        generate_arch,
        generate_cylinder_wall,
        generate_depth_relief,
        generate_disc_floor,
        generate_pitched_join,
        generate_pitched_plane,
        generate_revolved_shell,
    )

    spec = basic_shape_spec(part.part_type)
    assert spec is not None
    kind, role = spec["generator"], spec["role"]
    args = basic_shape_args(part.part_type, part.props, part.size, part.host, part.source_id)
    face = args.get("normal", args.get("facing", "up" if part.host in ("floor", "ceiling") else part.host))
    fallback = "minecraft:spruce_planks" if role == "roof" else "minecraft:stone_bricks"
    if "block" not in args:
        args["block"] = resolve_role_block(part.roles, role, fallback)
    args["source_id"] = part.source_id
    surface = args.get("solver") == "surface"
    if surface:
        args["constraints"] = getattr(volume, "geometry_constraints", None)
    if isinstance(args.get("slope_ratio"), list):
        args["slope_ratio"] = tuple(args["slope_ratio"])

    notices: list[CompileNotice] = []
    clearances: list[ClearanceReservation] = []
    if kind == "arch":
        result = generate_arch(volume, origin, **args)
        if result.clearances and not surface:
            core = result.clearances[0].bounds
            columns: dict[tuple[int, int], tuple[int, int]] = {}
            for pos in result.carved_cells:
                if not core.contains(pos):
                    lo, hi = columns.get((pos.x, pos.z), (pos.y, pos.y))
                    columns[pos.x, pos.z] = min(lo, pos.y), max(hi, pos.y)
            clearances.extend(
                ClearanceReservation(part.source_id, "arch_opening", AABB(Vec3(x, lo, z), Vec3(x, hi, z)))
                for (x, z), (lo, hi) in columns.items()
            )
    elif kind == "cylinder_wall":
        openings = []
        for opening in args.pop("openings", ()):
            if "cells" in opening:
                opening = {**opening, "cells": frozenset(map(tuple, opening["cells"]))}
            openings.append(CylinderOpening(**opening))
        result = generate_cylinder_wall(volume, origin, openings=openings, **args)
    elif kind == "disc_floor":
        cutout_cells = set()
        for cutout in args.pop("cutouts", ()):
            x, z = cutout["origin"]
            width, depth = cutout["size"]
            cutout_cells.update(
                (origin.x + dx, origin.z + dz)
                for dx in range(x, x + width) for dz in range(z, z + depth)
            )
        result = generate_disc_floor(volume, origin, cutout_cells=cutout_cells, **args)
    elif kind == "revolved_shell":
        radii = args.pop("radii")
        result = generate_revolved_shell(
            volume, origin, len(radii), radii, auto_connect=False, mirrored=part.mirrored, **args,
        )
    elif kind == "pitched_plane":
        if "base_y" in args:
            args["base_y"] += origin.y
        result = generate_pitched_plane(volume, origin, **args)
    elif kind == "pitched_join":
        args["join_type"] = args.pop("joinType", "hip")
        result = generate_pitched_join(volume, origin, auto_connect=False, **args)
    elif kind == "depth_relief":
        args["edge_profile"] = args.pop("edgeProfile", "square")
        if surface:
            result = generate_depth_relief(volume, origin, auto_connect=False, **args)
            skipped = volume.geometry_skipped_positions
        else:
            guarded = _ClearanceGuardedVolume(volume, tuple(c.bounds for c in existing_clearances))
            result = generate_depth_relief(guarded, origin, auto_connect=False, **args)
            skipped = guarded.skipped
        if skipped:
            notices.append(CompileNotice(
                "RELIEF_CLEARANCE_PROTECTED", part.source_id,
                f"クリアランスに重なる {len(skipped)} セルの変更を省略しました。",
            ))
    else:
        section = [
            (cell["s"], cell["v"], cell["block"]) if "block" in cell else (cell["s"], cell["v"])
            for cell in args.pop("section")
        ]
        path = [origin + Vec3.from_seq(point) for point in args.pop("path")]
        result = extrude_profile_section(
            volume, section, path=path, closed_loop=args.pop("closedLoop", False), auto_connect=False, **args,
        )
        notices.extend(CompileNotice("SECTION_CONTACT", part.source_id, n.reason) for n in result.notices)

    for pos in set(result.placed_cells):
        state = volume.get(pos)
        if state is None or state.id in _AIR_BLOCK_IDS or volume.source_id_at(pos) != part.source_id:
            continue
        cell_face = face
        if kind in ("cylinder_wall", "revolved_shell"):
            dx, dz = pos.x - origin.x, pos.z - origin.z
            if abs(dx) > abs(dz):
                cell_face = "east" if dx > 0 else "west"
            elif abs(dz) > abs(dx):
                cell_face = "south" if dz > 0 else "north"
            else:
                cell_face = "up" if dx == dz == 0 else None
        elif kind == "pitched_join":
            facing = state.get("facing")
            if facing in (args["facing"], args["cross_facing"]):
                cell_face = facing
        axis_auto = pos in result.auto_axis_cells or (
            state.get("axis") is None and _block_supports_property(state.id, "axis")
        )
        volume.set(pos, state, CellAttributes(
            role=role, element="basic_shape", face=cell_face, axis_auto=axis_auto,
        ), source_id=part.source_id)
    return [*result.clearances, *clearances], notices, result.locked_stair_positions


def _expand_geometry(
    volume: BlockVolume,
    part: NormalizedPart,
    origin: Vec3,
    clearances: Sequence[ClearanceReservation],
    locked_positions: set[Vec3] | None,
    host_source_ids: Sequence[str] | None,
) -> tuple[list[ClearanceReservation], frozenset[Vec3]]:
    import numpy as np

    from worldforge.ir.constraints import PlacementConstraints
    from worldforge.ir.geometry_field import TransformedField, geometry_material_roles
    from worldforge.ir.shape_solver import VoxelShapeSolver
    from worldforge.model.transform import Transform

    props = basic_shape_args(part.part_type, part.props, part.size, part.host, part.source_id)
    node = props["geometry"]
    field = props["field"]
    angle, dx, dy, dz = part.geometry_pose or (0.0, 0.0, 0.0, 0.0)
    radians = math.radians(angle)
    c, s = round(math.cos(radians), 15), round(math.sin(radians), 15)
    reflection = -1 if part.mirrored else 1
    matrix = np.array(((c, 0, -reflection * s), (0, 1, 0), (s, 0, reflection * c)))
    shift = np.asarray(tuple(origin), dtype=float) + (dx, dy, dz) + 0.5 - matrix.sum(axis=1) / 2
    field = TransformedField(field, matrix, tuple(shift))

    zero = Vec3(0, 0, 0)
    orientation = Transform.rotation(round(angle / 90) * 90 % 360, zero)
    if part.mirrored:
        orientation = Transform.mirror("z", 0).then(orientation)
    editable = set(props.get("editable_source_ids", ()))
    carve = props.get("carve_host", False) or props.get("mode") == "difference"
    if props.get("carve_host") or (carve and not editable):
        editable.update(host_source_ids if host_source_ids is not None else getattr(volume, "roof_host_sources", ()))

    constraints = getattr(volume, "geometry_constraints", None) or PlacementConstraints()
    solver = VoxelShapeSolver(constraints=constraints)
    # 材料の検証時点では隣接セルが未確定なので、支持と接続はソルバーで判定する。
    material_constraints = replace(
        constraints, normal_placement_only=False, survival_state_only=False, respect_physics=False,
    )

    def explicit(state: BlockState, field_name: str, role: str) -> BlockState:
        try:
            return material_constraints.resolve_explicit(state, solver.index)
        except WorldForgeError as exc:
            raise WorldForgeError(f"{part.source_id} の {field_name}（ロール {role}）: {exc}") from exc

    default_role = "wall"
    block = resolve_role_block(part.roles, default_role, "minecraft:stone_bricks")
    if "block" in props:
        block = explicit(BlockState.parse(props["block"]), "props.block", default_role)

    role_blocks = {}
    if not carve:
        used_roles = geometry_material_roles(node, default_role)
        if "block" not in props and (
            default_role in used_roles or any(role not in part.roles for role in used_roles)
        ) and default_role in part.roles:
            block = explicit(block, f"roles.{default_role}", default_role)
        for role in used_roles:
            if role != default_role and role in part.roles:
                state = resolve_role_block(part.roles, role, str(block))
                role_blocks[role] = orientation.apply_state(explicit(state, f"roles.{role}", role))

    result = solver.solve(
        field, volume, orientation.apply_state(block), source_id=part.source_id,
        role=default_role, role_blocks=role_blocks, carve_only=carve,
        face={"floor": "up", "ceiling": "down"}.get(part.host, part.host),
        editable_source_ids=editable, locked_positions=locked_positions or (),
        clearances=(*clearances, *getattr(volume, "geometry_clearances", ())),
    )
    openings = (
        [ClearanceReservation(part.source_id, "opening", AABB(pos, pos)) for pos in result.carved_cells]
        if carve else []
    )
    return openings, result.locked_stair_positions


def compile_spiral_part(
    volume: BlockVolume,
    part: NormalizedPart,
    shell: Collection[Vec3],
    sources: set[str],
    outline: set[tuple[int, int]] | None,
    clearances: Sequence[ClearanceReservation],
    locked_stairs_out: set[Vec3],
) -> None:
    """開口施工後の外殻へスパイラル装飾を適用する。"""
    from worldforge.ir.spiral_ops import spiral_wrap

    result = spiral_wrap(
        volume, shell, outline=outline, target_sources=sources,
        clearances=(*clearances, *getattr(volume, "geometry_clearances", ())),
        locked_positions=locked_stairs_out, constraints=getattr(volume, "geometry_constraints", None),
        roles=part.roles, mirrored=part.mirrored, source_id=part.source_id,
        **{key: value for key, value in part.props.items() if key != "target"},
    )
    locked_stairs_out.difference_update(result.placed_cells, result.carved_cells)


def _expand_basic_decor(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    spec: Mapping[str, Any],
    existing_clearances: Sequence[ClearanceReservation],
    locked_stairs_out: set[Vec3] | None,
) -> None:
    from worldforge.ir.micro_ops import (
        ProfileElement,
        SculptCell,
        profile_sweep,
        relief_recess,
        stair_sculpt,
        surface_pattern,
    )
    from worldforge.ir.symmetry_ops import transform_local_frame

    # 展開済みの原点を固定し、局所方向とブロック状態だけをその原点の周りで変換する。
    local = _make_part_local_frame(frame, part.u or 0, part.v or 0, part.w, 1, mirrored=part.mirrored)
    if part.decor_rotation:
        local = transform_local_frame(local, Transform.rotation(part.decor_rotation, local.origin))

    placement = dict(
        clearances=(*existing_clearances, *getattr(volume, "geometry_clearances", ()), *part.clearances),
        constraints=getattr(volume, "geometry_constraints", None),
        index=default_block_index(),
        source_id=part.source_id,
    )
    generator = spec["generator"]
    args = dict(part.props)
    if generator == "compose":
        from worldforge.ir.decor_compose import DecorComposeError, place_decor_compose

        diagnostics = getattr(volume, "decor_diagnostics", None)

        def record_metrics(before, after, core, explicit_coords):
            from worldforge.ir.decor_staging import _local_uvw
            from worldforge.verify.decor_metrics import evaluate_standalone_ornament, summarize_decor_metrics

            footprint = AABB.of(Vec3(*_local_uvw(local, core.min)), Vec3(*_local_uvw(local, core.max)))
            context = after.bounds() or core
            depth = AABB.of(Vec3(*_local_uvw(local, context.min)), Vec3(*_local_uvw(local, context.max)))
            region = AABB(
                Vec3(footprint.min.x, footprint.min.y, min(depth.min.z, footprint.min.z)),
                Vec3(footprint.max.x, footprint.max.y, max(depth.max.z, footprint.max.z)),
            )
            metrics = evaluate_standalone_ornament(
                before, after, placement["index"], frame=local, region=region, explicit_coords=explicit_coords,
                sealed_support=True, clearances=placement["clearances"], constraints=placement["constraints"],
                include_signatures=False,
            )
            diagnostics.append({
                "source_id": part.source_id,
                "bounds": [core.min.to_list(), core.max.to_list()],
                "u_axis": local.u_axis.to_list(),
                "w_axis": local.w_axis.to_list(),
                **summarize_decor_metrics(metrics),
            })

        result = place_decor_compose(
            volume, local, args, size=part.size or tuple(spec["defaultSize"]), roles=part.roles,
            locked_positions=locked_stairs_out or (), on_staged=record_metrics if diagnostics is not None else None,
            **placement,
        )
        if result.failure is not None:
            raise DecorComposeError(part.source_id, result.failure)
        if locked_stairs_out is not None:
            locked_stairs_out.update(result.locked_stair_positions)
        return
    if generator != "ornament":
        args.update(placement)
    if generator not in ("stair_sculpt", "ornament"):
        width, height = part.size if part.size is not None else spec["defaultSize"]
        args.setdefault("width", width)
        args.setdefault("height", height)

    if generator == "ornament":
        from worldforge.ir.ornament import DecorIntent, place_ornament

        validate_basic_decor_props(part.part_type, part.props, part.source_id)
        overrides = args.pop("roles", {})
        roles = {**part.roles, **{key: part.roles.get(value, value) for key, value in overrides.items()}}
        try:
            result = place_ornament(volume, local, DecorIntent(size=part.size, **args), roles=roles, **placement)
        except ValueError as exc:
            raise WorldForgeError(f"{part.source_id} の装飾を生成できません: {exc}") from exc
        if result.failure is not None:
            raise WorldForgeError(f"{part.source_id} の装飾を配置できません: {result.failure.message}")
    elif generator == "relief_recess":
        args.setdefault("block", resolve_role_block(part.roles, spec["role"], "minecraft:stone_bricks"))
        for key in ("block", "backing_block"):
            if key in args:
                state = args[key]
                args[key] = local.transform_state(BlockState.parse(state) if isinstance(state, str) else state)
        if args.get("mode") == "shadow_groove" and "groove_block" in args:
            groove = BlockState.parse(args["groove_block"])
            if not groove.id.endswith("_stairs") and (
                args.get("groove_axis", "vertical") == "vertical" or args.get("groove_style") == "wall"
            ):
                # 階段で成形する溝は micro_ops 側で向きを確定する。
                groove = local.transform_state(groove)
            args["groove_block"] = groove
        result = relief_recess(volume, local, **args)
    elif generator == "profile_sweep":
        profile = []
        for entry in args.pop("profile"):
            block_shape = entry.get("block_shape", "full")
            if ":" in block_shape:
                block_shape = BlockState.parse(block_shape)
            profile.append(ProfileElement(**{**entry, "block_shape": block_shape}))
        result = profile_sweep(volume, local, profile, roles=part.roles, **args)
    elif generator == "stair_sculpt":
        cells = [SculptCell(**cell) for cell in args.pop("cells")]
        result = stair_sculpt(volume, local, cells, roles=part.roles, **args)
    elif generator == "surface_pattern":
        result = surface_pattern(volume, local, roles=part.roles, **args)
    else:
        raise WorldForgeError(f"未対応の基本装飾ジェネレータです: {generator!r}")

    if locked_stairs_out is not None:
        locked_stairs_out.difference_update(result.placed_cells, result.carved_cells)
        locked_stairs_out.update(result.locked_stair_positions)


def compile_part(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    host_span: tuple[int, int],
    catalog: Mapping[str, Any] | None = None,
    *,
    default_v: int = 0,
    snap_ceiling_support: bool = False,
    flush_openings: bool = False,
    enable_shutters: bool = True,
    enable_window_trim: bool = True,
    existing_clearances: Sequence[ClearanceReservation] = (),
    locked_stairs_out: set[Vec3] | None = None,
    geometry_host_source_ids: Sequence[str] | None = None,
) -> tuple[list[ClearanceReservation], list[CompileNotice]]:
    """単一建築部品を局所フレーム ``(u, v, w)`` 経由で ``BlockVolume`` へ展開する。"""
    resolved_catalog = catalog if catalog is not None else load_parts_catalog()
    decor = basic_decor_spec(part.part_type)
    if decor is not None:
        _expand_basic_decor(volume, part, frame, decor, existing_clearances, locked_stairs_out)
        return [], []
    if basic_shape_spec(part.part_type) is not None:
        surface = part.props.get("solver") == "surface"
        tracker = _WriteTrackingVolume(volume) if locked_stairs_out is not None or surface else None
        if surface and tracker is not None:
            tracker.geometry_clearances = (*existing_clearances, *getattr(volume, "geometry_clearances", ()))
            tracker.geometry_locked_positions = locked_stairs_out or ()
            tracker.geometry_host_sources = geometry_host_source_ids
            tracker.geometry_skipped_positions = set()
        target = tracker if tracker is not None else volume
        origin = frame.to_world(part.u or 0, part.v or 0, part.w)
        if part.part_type == "shape.geometry":
            clearances, newly_locked = _expand_geometry(
                target, part, origin, existing_clearances, locked_stairs_out, geometry_host_source_ids,
            )
            notices = []
        else:
            clearances, notices, newly_locked = _expand_basic_shape(target, part, origin, existing_clearances)
        if locked_stairs_out is not None and tracker is not None:
            locked_stairs_out.difference_update(tracker.written_positions)
            locked_stairs_out.update(newly_locked)
            _reconcile_locked_stairs(volume, locked_stairs_out)
        return clearances, notices
    chosen_type, eff_size, notices = resolve_part_template(part, host_span, resolved_catalog)
    spec = resolved_catalog["parts"][chosen_type]
    generator = str(spec["generator"])

    # 床面ホストの柱は part.size[1] が鉛直高さであり床奥行き (host_span[1]) で切り詰めない
    if generator == "structural_column" and frame.host in ("floor", "ceiling"):
        default_w, default_h = spec.get("defaultSize", [1, 4])
        req_w, req_h = part.size if part.size is not None else (int(default_w), int(default_h))
        eff_size = (min(req_w, max(1, host_span[0])), max(1, req_h))

    u0 = part.u if part.u is not None else max(0, (host_span[0] - eff_size[0]) // 2)
    if generator == "compound_cornice":
        u0 = max(0, min(u0, max(0, host_span[0] - 1)))
        if u0 + eff_size[0] > host_span[0]:
            eff_size = (max(1, host_span[0] - u0), eff_size[1])
    if part.v is not None:
        v0 = part.v
    elif generator == "structural_column" and frame.host not in ("floor", "ceiling"):
        # 壁面柱の既定位置は床側（下端基準）とし、壁最上段からの上向き逸脱を防ぐ
        v0 = 0
    elif generator in ("structural_beam", "curved_column_capital"):
        # 梁・多段柱頭の既定位置は上端が default_v（壁最上段）に収まるよう下端基準を補正する
        v0 = max(0, default_v - eff_size[1] + 1)
    else:
        v0 = default_v
    w0 = part.w

    tracker = _WriteTrackingVolume(volume) if locked_stairs_out is not None else None
    target_vol: BlockVolume = tracker if tracker is not None else volume  # type: ignore[assignment]
    newly_locked: set[Vec3] | None = set() if locked_stairs_out is not None else None

    if spec.get("primitiveGenerator") and chosen_type == part.part_type:
        if flush_openings and spec.get("category") == "opening":
            if chosen_type == "opening.portico_entry":
                clearances = _expand_framed_door(target_vol, part, frame, u0, v0, w0, eff_size, flush=True)
            elif chosen_type != "opening.archway":
                clearances = _expand_recessed_window(target_vol, part, frame, u0, v0, w0, eff_size, flush=True)
            else:
                from worldforge.ir.primitives import expand_large_building_part

                clearances = expand_large_building_part(
                    target_vol,
                    part,
                    frame,
                    eff_size,
                    u0=u0,
                    v0=v0,
                    w0=w0,
                    flush=True,
                    locked_stairs_out=newly_locked,
                )
        else:
            from worldforge.ir.primitives import expand_large_building_part

            clearances = expand_large_building_part(
                target_vol,
                part,
                frame,
                eff_size,
                u0=u0,
                v0=v0,
                w0=w0,
                flush=flush_openings,
                locked_stairs_out=newly_locked,
            )
    elif generator == "framed_door":
        clearances = _expand_framed_door(target_vol, part, frame, u0, v0, w0, eff_size, flush=flush_openings)
    elif generator == "tri_depth_window":
        clearances = _expand_tri_depth_window(
            target_vol,
            part,
            frame,
            u0,
            v0,
            w0,
            eff_size,
            flush=flush_openings,
            existing_clearances=existing_clearances,
            locked_stairs_out=newly_locked,
        )
    elif generator == "curved_column_capital":
        clearances = _expand_curved_column_capital(
            target_vol,
            part,
            frame,
            u0,
            v0,
            w0,
            eff_size,
            existing_clearances=existing_clearances,
            locked_stairs_out=newly_locked,
        )
    elif generator == "compound_cornice":
        clearances = _expand_compound_cornice(
            target_vol,
            part,
            frame,
            u0,
            v0,
            w0,
            eff_size,
            existing_clearances=existing_clearances,
            locked_stairs_out=newly_locked,
        )
    elif generator == "shuttered_window":
        clearances = _expand_shuttered_window(
            target_vol,
            part,
            frame,
            u0,
            v0,
            w0,
            eff_size,
            flush=flush_openings,
            enable_shutters=enable_shutters,
            enable_trim=enable_window_trim,
        )
    elif generator == "recessed_window":
        clearances = _expand_recessed_window(
            target_vol,
            part,
            frame,
            u0,
            v0,
            w0,
            eff_size,
            flush=flush_openings,
            enable_trim=enable_window_trim,
        )
    elif generator == "slit_window":
        clearances = _expand_slit_window(target_vol, part, frame, u0, v0, w0, eff_size)
    elif generator == "rect_archway":
        clearances = _expand_rect_archway(target_vol, part, frame, u0, v0, w0, eff_size)
    elif generator == "structural_column":
        clearances = _expand_structural_column(
            target_vol,
            part,
            frame,
            u0,
            v0,
            w0,
            eff_size,
            host_height_limit=None if frame.host in ("floor", "ceiling") else host_span[1],
            locked_stairs_out=newly_locked,
        )
    elif generator == "structural_beam":
        clearances = _expand_structural_beam(
            target_vol,
            part,
            frame,
            u0,
            v0,
            w0,
            eff_size,
            host_height_limit=host_span[1],
            locked_stairs_out=newly_locked,
        )
    elif generator == "column_capital":
        clearances = _expand_column_capital(target_vol, part, frame, u0, v0, w0, eff_size)
    elif generator == "beam_corbel":
        clearances = _expand_beam_corbel(target_vol, part, frame, u0, v0, w0, eff_size)
    elif generator == "backed_bargeboard":
        clearances = _expand_backed_bargeboard(target_vol, part, frame, u0, v0, w0, eff_size)
    elif generator == "ridge_finial":
        clearances = _expand_ridge_finial(target_vol, part, frame, u0, v0, w0, eff_size)
    elif generator == "hip_corner_trim":
        clearances = _expand_hip_corner_trim(target_vol, part, frame, u0, v0, w0, eff_size)
    elif generator == "hanging_lantern":
        clearances = _expand_hanging_lantern(
            target_vol, part, frame, u0, v0, w0, snap_to_support=snap_ceiling_support
        )
    elif generator == "hearth_assembly":
        clearances = _expand_hearth_assembly(target_vol, part, frame, u0, v0, w0, eff_size)
    else:
        raise WorldForgeError(f"未対応の部品ジェネレータです: {generator!r}")

    if locked_stairs_out is not None and tracker is not None and newly_locked is not None:
        # 今回書き込んだ全座標のうち、新規ロック対象外（非ロック階段・非階段・空気）を確実に解除
        locked_stairs_out.difference_update(tracker.written_positions - newly_locked)
        locked_stairs_out.update(
            p for p in newly_locked if (st := volume.get(p)) is not None and st.id.endswith("_stairs")
        )
        _reconcile_locked_stairs(volume, locked_stairs_out)

    return clearances, notices
