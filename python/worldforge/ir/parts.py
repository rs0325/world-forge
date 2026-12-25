"""実行可能パラメトリック建築部品の展開、テンプレート縮退、およびクリアランス収集。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from worldforge.blockdata.index import representative_block_index
from worldforge.ir.schema import (
    ClearanceReservation,
    CompileNotice,
    LocalFrame,
    NormalizedPart,
    load_parts_catalog,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume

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
    rec = representative_block_index().get(block_id)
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

    use_mullion = width >= 5 and bool(part.props.get("mullion", False))
    u_mullion = u0 + width // 2 if use_mullion else None
    mullion_block: BlockState | None = None
    if use_mullion:
        if "mullion" in part.roles:
            mullion_block = resolve_role_block(part.roles, "mullion", "minecraft:oak_fence")
        elif "window_mullion" in part.roles:
            mullion_block = resolve_role_block(part.roles, "window_mullion", "minecraft:oak_fence")
        else:
            mullion_block = BlockState.of(_derive_variant_id(sill.id, "fence", "minecraft:oak_fence"))
        if mullion_block.id.endswith("_log") or mullion_block.id.endswith("_wood"):
            mullion_block = mullion_block.with_defaults({"axis": "y"})

    for u in range(u_inner_lo, u_inner_hi + 1):
        _place(volume, frame, u, v0, w0, sill, sid)
        if enable_trim:
            _place(volume, frame, u, v0, w0 + 1, sill_proj, sid)
        for v in range(v_inner_lo, v_inner_hi + 1):
            if u_mullion is not None and u == u_mullion and mullion_block is not None:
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

    for u in range(u0, u0 + width):
        _place(volume, frame, u, v0, w0, sill, sid)
        if enable_trim:
            _place(volume, frame, u, v0, w0 + 1, sill_proj, sid)
        for v in range(v_glass_lo, v_glass_hi + 1):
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
    for u in range(u0, u0 + width):
        for v in range(v0, v0 + height):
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
    corbel = resolve_role_block(
        part.roles, "corbel_stairs", "minecraft:oak_stairs",
        facing="north", half="top", shape="straight",
    )
    lower_corbel = _resolve_derived_slab(
        part.roles, "corbel_lower", "corbel_stairs", "minecraft:oak_slab", slab_type="top",
    )
    for u in range(u0, u0 + width):
        _place(volume, frame, u, v0, w0 + 1, corbel, sid)
        lower_pos = frame.to_world(u, v0 - 1, w0 + 1)
        wall_pos = frame.to_world(u, v0 - 1, w0)
        if _is_empty_cell(volume, lower_pos) and _is_solid_cell(volume, wall_pos):
            _place(volume, frame, u, v0 - 1, w0 + 1, lower_corbel, sid)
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
) -> tuple[list[ClearanceReservation], list[CompileNotice]]:
    """単一建築部品を局所フレーム ``(u, v, w)`` 経由で ``BlockVolume`` へ展開する。"""
    resolved_catalog = catalog if catalog is not None else load_parts_catalog()
    chosen_type, eff_size, notices = resolve_part_template(part, host_span, resolved_catalog)
    spec = resolved_catalog["parts"][chosen_type]
    generator = str(spec["generator"])

    u0 = part.u if part.u is not None else max(0, (host_span[0] - eff_size[0]) // 2)
    v0 = part.v if part.v is not None else default_v
    w0 = part.w

    if spec.get("primitiveGenerator") and chosen_type == part.part_type:
        if flush_openings and spec.get("category") == "opening":
            if chosen_type == "opening.portico_entry":
                return _expand_framed_door(volume, part, frame, u0, v0, w0, eff_size, flush=True), notices
            return _expand_recessed_window(volume, part, frame, u0, v0, w0, eff_size, flush=True), notices
        from worldforge.ir.primitives import expand_large_building_part

        clearances = expand_large_building_part(
            volume,
            part,
            frame,
            eff_size,
            u0=u0,
            v0=v0,
            w0=w0,
        )
        return clearances, notices

    if generator == "framed_door":
        clearances = _expand_framed_door(volume, part, frame, u0, v0, w0, eff_size, flush=flush_openings)
    elif generator == "shuttered_window":
        clearances = _expand_shuttered_window(
            volume,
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
            volume,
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
        clearances = _expand_slit_window(volume, part, frame, u0, v0, w0, eff_size)
    elif generator == "column_capital":
        clearances = _expand_column_capital(volume, part, frame, u0, v0, w0, eff_size)
    elif generator == "beam_corbel":
        clearances = _expand_beam_corbel(volume, part, frame, u0, v0, w0, eff_size)
    elif generator == "backed_bargeboard":
        clearances = _expand_backed_bargeboard(volume, part, frame, u0, v0, w0, eff_size)
    elif generator == "ridge_finial":
        clearances = _expand_ridge_finial(volume, part, frame, u0, v0, w0, eff_size)
    elif generator == "hip_corner_trim":
        clearances = _expand_hip_corner_trim(volume, part, frame, u0, v0, w0, eff_size)
    elif generator == "hanging_lantern":
        clearances = _expand_hanging_lantern(
            volume, part, frame, u0, v0, w0, snap_to_support=snap_ceiling_support
        )
    elif generator == "hearth_assembly":
        clearances = _expand_hearth_assembly(volume, part, frame, u0, v0, w0, eff_size)
    else:
        raise WorldForgeError(f"未対応の部品ジェネレータです: {generator!r}")

    return clearances, notices
