"""偶数幅・奇数幅完全閉合＆逆さ階段裏打ち対応の切妻屋根ソルバ（RoofAssembly）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from worldforge.ir.compound_roof import RiseKind, eval_roof_rise, resolve_roof_surface_full
from worldforge.ir.normalizer import make_horizontal_frame, make_wall_frame, wall_host_span
from worldforge.ir.parts import _WriteTrackingVolume, compile_part, resolve_role_block
from worldforge.ir.schema import (
    ClearanceReservation,
    CompileNotice,
    NormalizedBuilding,
    NormalizedPart,
    RidgeStyle,
    RoofPitch,
    RoofProfile,
    basic_shape_spec,
)
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes


def _make_coord(axis: str, along: int, y: int, across: int) -> Vec3:
    """棟軸 ``axis`` に応じて ``(along, y, across)`` をワールド ``Vec3`` へ変換する。"""
    if axis == "x":
        return Vec3(along, y, across)
    return Vec3(across, y, along)


def compile_gable_roof(
    volume: BlockVolume,
    building: NormalizedBuilding,
    catalog: Mapping[str, Any] | None = None,
    *,
    stage_filter: str | None = None,
    existing_clearances: Sequence[ClearanceReservation] = (),
    locked_stairs_out: set[Vec3] | None = None,
) -> tuple[list[ClearanceReservation], list[CompileNotice]]:
    """切妻屋根（奇数幅・偶数幅の完全閉合＋全段/妻側逆さ階段裏打ち＋妻壁充填）を展開する。"""
    roof = building.roof
    if roof is None:
        return [], []

    tracker = _WriteTrackingVolume(volume) if locked_stairs_out is not None else None
    target_vol: BlockVolume = tracker if tracker is not None else volume  # type: ignore[assignment]

    ox, oz = building.origin
    width, depth = building.size
    axis = roof.axis
    oh = roof.overhang
    eave_y = roof.base_y
    pitch: RoofPitch = roof.pitch  # type: ignore[assignment]
    profile: RoofProfile = roof.profile  # type: ignore[assignment]
    ridge_style: RidgeStyle = roof.ridge_style  # type: ignore[assignment]

    if pitch not in ("standard", "steep", "shallow"):
        raise WorldForgeError(
            f"roof.pitch は 'standard' / 'steep' / 'shallow' である必要があります: {pitch!r}"
        )
    if profile not in ("linear", "curved"):
        raise WorldForgeError(
            f"roof.profile は 'linear' / 'curved' である必要があります: {profile!r}"
        )
    if ridge_style not in ("auto", "beam_and_cap", "compact_slab"):
        raise WorldForgeError(
            f"roof.ridge_style は 'auto' / 'beam_and_cap' / 'compact_slab' である必要があります: {ridge_style!r}"
        )

    if axis == "x":
        l_min, l_max = ox, ox + width - 1
        s_min, s_max = oz, oz + depth - 1
        slope_lo_dir, slope_hi_dir = "south", "north"
        back_lo_dir, back_hi_dir = "north", "south"
    else:
        l_min, l_max = oz, oz + depth - 1
        s_min, s_max = ox, ox + width - 1
        slope_lo_dir, slope_hi_dir = "east", "west"
        back_lo_dir, back_hi_dir = "west", "east"

    span = s_max - s_min + 1
    lo_outer = s_min - oh
    hi_outer = s_max + oh

    gable_wall_block = resolve_role_block(roof.roles, "gable_wall", "minecraft:oak_planks")
    backing_full = resolve_role_block(roof.roles, "roof_backing_full", "minecraft:spruce_planks")
    surface_full = resolve_roof_surface_full(roof.roles, backing_full)
    slope_lo = resolve_role_block(
        roof.roles, "roof_stairs", "minecraft:spruce_stairs",
        facing=slope_lo_dir, half="bottom", shape="straight",
    )
    slope_hi = resolve_role_block(
        roof.roles, "roof_stairs", "minecraft:spruce_stairs",
        facing=slope_hi_dir, half="bottom", shape="straight",
    )
    back_lo = resolve_role_block(
        roof.roles, "roof_backing", "minecraft:spruce_stairs",
        facing=back_lo_dir, half="top", shape="straight",
    )
    back_hi = resolve_role_block(
        roof.roles, "roof_backing", "minecraft:spruce_stairs",
        facing=back_hi_dir, half="top", shape="straight",
    )
    ridge_beam = resolve_role_block(
        roof.roles, "roof_ridge_beam", "minecraft:oak_log", axis=axis,
    )
    ridge_cap = resolve_role_block(
        roof.roles, "roof_ridge_cap", "minecraft:spruce_slab", type="bottom",
    )
    slab_bottom = resolve_role_block(
        roof.roles, "roof_slab", roof.roles.get("roof_ridge_cap", "minecraft:spruce_slab"), type="bottom",
    )

    has_trim_role = ("roof_trim_stairs" in roof.roles) or ("bargeboard" in roof.roles)
    trim_role_key = "roof_trim_stairs" if "roof_trim_stairs" in roof.roles else "bargeboard"
    trim_lo = (
        resolve_role_block(
            roof.roles, trim_role_key, "minecraft:spruce_stairs",
            facing=slope_lo_dir, half="bottom", shape="straight",
        )
        if has_trim_role
        else slope_lo
    )
    trim_hi = (
        resolve_role_block(
            roof.roles, trim_role_key, "minecraft:spruce_stairs",
            facing=slope_hi_dir, half="bottom", shape="straight",
        )
        if has_trim_role
        else slope_hi
    )

    is_odd = (span % 2) == 1
    steps = ((span - 1) // 2 + oh) if is_odd else (span // 2 + oh)
    step_rises: list[tuple[int, int, RiseKind]] = []
    for k in range(steps):
        y_off, rk = eval_roof_rise(k, max(1, steps), pitch=pitch, profile=profile)
        y_lo = eave_y + y_off
        y_hi = y_lo + 1 if rk == "double_step" else y_lo
        step_rises.append((y_lo, y_hi, rk))

    if step_rises:
        last_y_lo, last_y_hi, last_rk = step_rises[-1]
        y_ridge = last_y_hi
    else:
        last_y_lo, last_y_hi, last_rk = eave_y, eave_y, "stair"
        y_ridge = eave_y

    sid_gable_wall = f"{roof.source_id}.gable_wall"
    sid_gable = f"{roof.source_id}.gable"
    sid_bargeboard = f"{roof.source_id}.bargeboard"
    sid_backing = f"{roof.source_id}.backing"
    sid_ridge = f"{roof.source_id}.ridge"
    ridge_cap_attr = CellAttributes(role="roof_ridge_cap", element="roof")
    ridge_beam_attr = CellAttributes(role="roof_ridge_beam", element="roof")

    # 1. 妻壁（l_min, l_max）を屋根裏面直下まで隙間なく充填
    for l_pos in (l_min, l_max):
        for s in range(s_min, s_max + 1):
            dist_from_outer = min(s - lo_outer, hi_outer - s)
            if dist_from_outer < steps:
                roof_surface_y = step_rises[dist_from_outer][0]
            else:
                roof_surface_y = y_ridge
            for y in range(eave_y, roof_surface_y):
                target_vol.set(
                    _make_coord(axis, l_pos, y, s),
                    gable_wall_block,
                    source_id=sid_gable_wall,
                )

    # 2. 屋根段と全段下面の裏打ち（妻側オーバーハング含む）
    for l_pos in range(l_min - oh, l_max + oh + 1):
        is_gable_overhang = l_pos < l_min or l_pos > l_max
        is_gable_plane = l_pos in (l_min, l_max)

        for k in range(steps):
            s_lo = lo_outer + k
            s_hi = hi_outer - k
            y_lo, y_hi, rk = step_rises[k]
            use_trim = has_trim_role and (is_gable_overhang or k == 0)
            active_lo = trim_lo if use_trim else slope_lo
            active_hi = trim_hi if use_trim else slope_hi

            # 裏打ち（k >= 1 かつ y_lo > eave_y）
            if k >= 1 and roof.backing and y_lo > eave_y:
                y_back = y_lo - 1
                if is_gable_overhang:
                    b_lo = backing_full if rk in ("bottom_slab", "top_slab") else back_lo
                    b_hi = backing_full if rk in ("bottom_slab", "top_slab") else back_hi
                    target_vol.set(_make_coord(axis, l_pos, y_back, s_lo), b_lo, source_id=sid_bargeboard)
                    target_vol.set(_make_coord(axis, l_pos, y_back, s_hi), b_hi, source_id=sid_bargeboard)
                elif not is_gable_plane:
                    # 外壁真上（s == s_min or s == s_max）は eave_y .. y_lo - 1 を壁材で密閉
                    if s_lo == s_min:
                        for yy in range(eave_y, y_lo):
                            target_vol.set(_make_coord(axis, l_pos, yy, s_lo), gable_wall_block, source_id=sid_gable)
                    else:
                        b_lo = backing_full if rk in ("bottom_slab", "top_slab") else back_lo
                        target_vol.set(_make_coord(axis, l_pos, y_back, s_lo), b_lo, source_id=sid_backing)
                    if s_hi == s_max:
                        for yy in range(eave_y, y_lo):
                            target_vol.set(_make_coord(axis, l_pos, yy, s_hi), gable_wall_block, source_id=sid_gable)
                    else:
                        b_hi = backing_full if rk in ("bottom_slab", "top_slab") else back_hi
                        target_vol.set(_make_coord(axis, l_pos, y_back, s_hi), b_hi, source_id=sid_backing)

            # 屋根面ブロック
            if rk == "bottom_slab":
                target_vol.set(_make_coord(axis, l_pos, y_lo, s_lo), slab_bottom, source_id=sid_gable)
                target_vol.set(_make_coord(axis, l_pos, y_lo, s_hi), slab_bottom, source_id=sid_gable)
            elif rk == "top_slab":
                target_vol.set(_make_coord(axis, l_pos, y_lo, s_lo), surface_full, source_id=sid_gable)
                target_vol.set(_make_coord(axis, l_pos, y_lo, s_hi), surface_full, source_id=sid_gable)
            elif rk == "double_step":
                target_vol.set(_make_coord(axis, l_pos, y_lo, s_lo), surface_full, source_id=sid_gable)
                target_vol.set(_make_coord(axis, l_pos, y_lo, s_hi), surface_full, source_id=sid_gable)
                target_vol.set(_make_coord(axis, l_pos, y_hi, s_lo), active_lo, source_id=sid_gable)
                target_vol.set(_make_coord(axis, l_pos, y_hi, s_hi), active_hi, source_id=sid_gable)
            else:
                target_vol.set(_make_coord(axis, l_pos, y_lo, s_lo), active_lo, source_id=sid_gable)
                target_vol.set(_make_coord(axis, l_pos, y_lo, s_hi), active_hi, source_id=sid_gable)

        # 3. 棟の完全閉合
        if is_odd:
            s_mid = (lo_outer + hi_outer) // 2
            if last_rk == "double_step" and roof.backing and not is_gable_plane:
                # 急勾配の左右下段フルブロックと中央棟下を隙間なく接続
                target_vol.set(_make_coord(axis, l_pos, y_ridge - 1, s_mid), backing_full, source_id=sid_backing)
            if ridge_style == "compact_slab":
                if last_rk == "bottom_slab":
                    if roof.backing and not is_gable_plane and y_ridge - 1 >= eave_y:
                        target_vol.set(_make_coord(axis, l_pos, y_ridge - 1, s_mid), backing_full, source_id=sid_backing)
                    target_vol.set(_make_coord(axis, l_pos, y_ridge, s_mid), backing_full, source_id=sid_ridge)
                else:
                    target_vol.set(_make_coord(axis, l_pos, y_ridge, s_mid), backing_full, source_id=sid_ridge)
                    target_vol.set(
                        _make_coord(axis, l_pos, y_ridge + 1, s_mid), ridge_cap, ridge_cap_attr,
                        source_id=sid_ridge,
                    )
            else:
                target_vol.set(
                    _make_coord(axis, l_pos, y_ridge, s_mid), ridge_beam, ridge_beam_attr,
                    source_id=sid_ridge,
                )
                target_vol.set(
                    _make_coord(axis, l_pos, y_ridge + 1, s_mid), ridge_cap, ridge_cap_attr,
                    source_id=sid_ridge,
                )
        else:
            s_mid_lo = lo_outer + steps - 1
            s_mid_hi = hi_outer - (steps - 1)
            if last_rk != "bottom_slab":
                for s_mid in (s_mid_lo, s_mid_hi):
                    target_vol.set(
                        _make_coord(axis, l_pos, y_ridge + 1, s_mid), ridge_cap, ridge_cap_attr,
                        source_id=sid_ridge,
                    )

    if locked_stairs_out is not None and tracker is not None:
        locked_stairs_out.difference_update(tracker.written_positions)

    # 4. 屋根付属部品（stage_filter 指定時は該当 Stage のみ展開）
    return compile_roof_parts(
        volume,
        building,
        stage_filter=stage_filter,
        catalog=catalog,
        existing_clearances=existing_clearances,
        locked_stairs_out=locked_stairs_out,
    )


def compile_roof_parts(
    volume: BlockVolume,
    building: NormalizedBuilding,
    *,
    stage_filter: str | None = None,
    catalog: Mapping[str, Any] | None = None,
    existing_clearances: Sequence[ClearanceReservation] = (),
    locked_stairs_out: set[Vec3] | None = None,
) -> tuple[list[ClearanceReservation], list[CompileNotice]]:
    """屋根付属部品（軒・妻側・壁面・天井吊り）を Stage 条件に従って展開する。"""
    roof = building.roof
    if roof is None:
        return [], []

    if roof.axis == "x":
        eave_hosts = ("north", "south")
        gable_hosts = ("west", "east")
    else:
        eave_hosts = ("west", "east")
        gable_hosts = ("north", "south")

    clearances: list[ClearanceReservation] = []
    notices: list[CompileNotice] = []
    beam_y = roof.base_y - 1

    for part in roof.parts:
        if stage_filter is not None and part.stage != stage_filter:
            continue
        clearances.extend(part.clearances)
        c, n = _compile_roof_part(
            volume,
            building,
            part,
            eave_hosts=eave_hosts,
            gable_hosts=gable_hosts,
            beam_y=beam_y,
            catalog=catalog,
            existing_clearances=(*existing_clearances, *clearances),
            locked_stairs_out=locked_stairs_out,
        )
        clearances.extend(c)
        notices.extend(n)

    return clearances, notices


def _compile_roof_part(
    volume: BlockVolume,
    building: NormalizedBuilding,
    part: NormalizedPart,
    *,
    eave_hosts: tuple[str, str],
    gable_hosts: tuple[str, str],
    beam_y: int,
    catalog: Mapping[str, Any] | None,
    existing_clearances: Sequence[ClearanceReservation] = (),
    locked_stairs_out: set[Vec3] | None = None,
) -> tuple[list[ClearanceReservation], list[CompileNotice]]:
    clearances: list[ClearanceReservation] = []
    notices: list[CompileNotice] = []

    if part.host in ("eaves", "gable"):
        # 軒側または妻側の両面の梁高さへ配置（u 未指定なら両端＋中央の列を展開）
        target_hosts = eave_hosts if part.host == "eaves" else gable_hosts
        for host in target_hosts:
            frame = make_wall_frame(host, building.origin, building.size, beam_y)
            span_u, _ = wall_host_span(host, building.size, 1)
            if part.part_type == "eave.compound_cornice":
                if part.u is not None:
                    u_clamped = max(0, min(part.u, span_u - 1))
                    max_w = max(1, span_u - u_clamped)
                    u_positions = (u_clamped,)
                    sub_size: tuple[int, int] | None = (
                        (min(part.size[0], max_w), part.size[1])
                        if part.size is not None
                        else (max_w, 1)
                    )
                elif part.size is not None:
                    clamped_w = min(part.size[0], span_u)
                    u_positions = (max(0, (span_u - clamped_w) // 2),)
                    sub_size = (clamped_w, part.size[1])
                else:
                    u_positions = (0,)
                    sub_size = (span_u, 1)
            elif part.u is not None:
                u_positions = (part.u,)
                sub_size = part.size
            else:
                u_positions = tuple(sorted({0, span_u // 2, span_u - 1}))
                sub_size = part.size
            for u_pos in u_positions:
                sub_part = NormalizedPart(
                    source_id=part.source_id,
                    id=part.id,
                    host=host,
                    part_type=part.part_type,
                    u=u_pos,
                    v=part.v if part.v is not None else 0,
                    w=part.w,
                    size=sub_size,
                    roles=part.roles,
                    props=part.props,
                    structural=part.structural,
                    stage=part.stage,
                    min_density=part.min_density,
                    clearances=part.clearances,
                    mirrored=part.mirrored,
                    explicit_instance=part.explicit_instance,
                )
                c, n = compile_part(
                    volume,
                    sub_part,
                    frame,
                    (span_u, 1),
                    catalog,
                    default_v=0,
                    existing_clearances=existing_clearances,
                    locked_stairs_out=locked_stairs_out,
                )
                clearances.extend(c)
                notices.extend(n)
    elif part.host in ("north", "south", "east", "west"):
        frame = make_wall_frame(part.host, building.origin, building.size, beam_y)
        span_u, _ = wall_host_span(part.host, building.size, 1)
        c, n = compile_part(
            volume,
            part,
            frame,
            (span_u, 1),
            catalog,
            default_v=0,
            existing_clearances=existing_clearances,
            locked_stairs_out=locked_stairs_out,
        )
        clearances.extend(c)
        notices.extend(n)
    elif part.host == "ceiling" or (part.host == "floor" and basic_shape_spec(part.part_type)):
        frame = make_horizontal_frame(
            part.host, building.facing, building.origin, building.size, beam_y
        )
        span_u, span_v = (
            (building.size[0], building.size[1])
            if building.facing in ("north", "south")
            else (building.size[1], building.size[0])
        )
        c, n = compile_part(
            volume,
            part,
            frame,
            (span_u, span_v),
            catalog,
            default_v=span_v // 2,
            snap_ceiling_support=True,
            existing_clearances=existing_clearances,
            locked_stairs_out=locked_stairs_out,
        )
        clearances.extend(c)
        notices.extend(n)
    else:
        raise WorldForgeError(
            f"屋根部品 {part.part_type!r} (sourceId={part.source_id!r}) で未対応の host です: {part.host!r}"
        )

    return clearances, notices
