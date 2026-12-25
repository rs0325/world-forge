"""実行可能パラメトリック建築部品の展開、テンプレート縮退、およびクリアランス収集。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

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


def resolve_role_block(
    roles: Mapping[str, str],
    role_key: str,
    fallback_id: str,
    **properties: str,
) -> BlockState:
    """役割辞書からブロック ID を解決し、必要なプロパティを付与した BlockState を返す。"""
    raw = roles.get(role_key, fallback_id)
    # 役割値が別ロール名への間接参照であれば1段解決する
    resolved = roles.get(raw, raw)
    base = BlockState.parse(resolved)
    if not properties:
        return base
    props = dict(base.properties)
    for k, v in properties.items():
        props.setdefault(k, v)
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


def _expand_framed_door(
    volume: BlockVolume,
    part: NormalizedPart,
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    size: tuple[int, int],
) -> list[ClearanceReservation]:
    sid = part.source_id
    door_lower = resolve_role_block(
        part.roles, "door", "minecraft:oak_door",
        facing="north", half="lower", hinge="left", open="false",
    )
    door_upper = resolve_role_block(
        part.roles, "door", "minecraft:oak_door",
        facing="north", half="upper", hinge="left", open="false",
    )
    lintel = resolve_role_block(
        part.roles, "trim_stairs", "minecraft:oak_stairs",
        facing="north", half="top", shape="straight",
    )
    step = resolve_role_block(
        part.roles, "door_step", "minecraft:stone_brick_slab", type="bottom",
    )

    _place(volume, frame, u0, v0, w0, door_lower, sid)
    _place(volume, frame, u0, v0 + 1, w0, door_upper, sid)
    if size[1] >= 3:
        _place(volume, frame, u0, v0 + 2, w0, lintel, sid)
    _place(volume, frame, u0, v0 - 1, w0 + 1, step, sid)

    return [
        ClearanceReservation(
            owner_id=sid,
            kind="door_exterior",
            bounds=frame.to_world_aabb((u0, u0), (v0, v0 + 1), (w0 + 1, w0 + 1)),
        ),
        ClearanceReservation(
            owner_id=sid,
            kind="door_interior",
            bounds=frame.to_world_aabb((u0, u0), (v0, v0 + 1), (w0 - 1, w0 - 1)),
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
) -> list[ClearanceReservation]:
    sid = part.source_id
    width, height = size
    glazing = _make_glazing_state(part.roles)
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

    # 内側開口幅 (u0+1 .. u0+width-2)、高さ (v0+1 .. v0+height-2)
    u_inner_lo = u0 + 1
    u_inner_hi = u0 + width - 2
    v_inner_lo = v0 + 1
    v_inner_hi = v0 + height - 2

    for u in range(u_inner_lo, u_inner_hi + 1):
        _place(volume, frame, u, v0, w0, sill, sid)
        for v in range(v_inner_lo, v_inner_hi + 1):
            _place(volume, frame, u, v, w0, glazing, sid)
        _place(volume, frame, u, v0 + height - 1, w0, lintel, sid)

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
) -> list[ClearanceReservation]:
    sid = part.source_id
    width, height = size
    glazing = _make_glazing_state(part.roles)
    sill = resolve_role_block(
        part.roles, "trim_stairs", "minecraft:oak_stairs",
        facing="north", half="top", shape="straight",
    )
    lintel = resolve_role_block(
        part.roles, "trim_stairs", "minecraft:oak_stairs",
        facing="north", half="bottom", shape="straight",
    )

    v_glass_lo = v0 + 1
    v_glass_hi = v0 + height - 2 if height >= 3 else v0 + height - 1
    for u in range(u0, u0 + width):
        _place(volume, frame, u, v0, w0, sill, sid)
        for v in range(v_glass_lo, v_glass_hi + 1):
            _place(volume, frame, u, v, w0, glazing, sid)
        if height >= 3:
            _place(volume, frame, u, v0 + height - 1, w0, lintel, sid)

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
    capital = resolve_role_block(
        part.roles, "capital_stairs", "minecraft:oak_stairs",
        facing="north", half="top", shape="straight",
    )
    for u in range(u0, u0 + width):
        _place(volume, frame, u, v0, w0 + 1, capital, sid)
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
    for u in range(u0, u0 + width):
        _place(volume, frame, u, v0, w0 + 1, corbel, sid)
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
    for u in range(u0, u0 + width):
        _place(volume, frame, u, v0, w0 + 1, backing, sid)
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
    """水平面床ホスト上の暖炉小物。中央 ``u0`` を中心に接地・面接触する炉床＋焚き火＋囲いを配置する。"""
    sid = part.source_id
    width, height = size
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

    if width >= 3:
        _place(volume, frame, u0 - 1, v0, w0, base_block, sid)
        _place(volume, frame, u0, v0, w0, fire_block, sid)
        _place(volume, frame, u0 + 1, v0, w0, base_block, sid)
        if height >= 2:
            _place(volume, frame, u0 - 1, v0, w0 + 1, trim_left, sid)
            _place(volume, frame, u0, v0, w0 + 1, hood_slab, sid)
            _place(volume, frame, u0 + 1, v0, w0 + 1, trim_right, sid)
    else:
        _place(volume, frame, u0, v0, w0, fire_block, sid)
        if height >= 2:
            _place(volume, frame, u0, v0, w0 + 1, hood_slab, sid)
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
        clearances = _expand_framed_door(volume, part, frame, u0, v0, w0, eff_size)
    elif generator == "shuttered_window":
        clearances = _expand_shuttered_window(volume, part, frame, u0, v0, w0, eff_size)
    elif generator == "recessed_window":
        clearances = _expand_recessed_window(volume, part, frame, u0, v0, w0, eff_size)
    elif generator == "slit_window":
        clearances = _expand_slit_window(volume, part, frame, u0, v0, w0, eff_size)
    elif generator == "column_capital":
        clearances = _expand_column_capital(volume, part, frame, u0, v0, w0, eff_size)
    elif generator == "beam_corbel":
        clearances = _expand_beam_corbel(volume, part, frame, u0, v0, w0, eff_size)
    elif generator == "backed_bargeboard":
        clearances = _expand_backed_bargeboard(volume, part, frame, u0, v0, w0, eff_size)
    elif generator == "hanging_lantern":
        clearances = _expand_hanging_lantern(
            volume, part, frame, u0, v0, w0, snap_to_support=snap_ceiling_support
        )
    elif generator == "hearth_assembly":
        clearances = _expand_hearth_assembly(volume, part, frame, u0, v0, w0, eff_size)
    else:
        raise WorldForgeError(f"未対応の部品ジェネレータです: {generator!r}")

    return clearances, notices
