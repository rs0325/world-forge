"""偶数幅・奇数幅完全閉合＆逆さ階段裏打ち対応の切妻屋根ソルバ（RoofAssembly）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from worldforge.ir.normalizer import make_horizontal_frame, make_wall_frame, wall_host_span
from worldforge.ir.parts import compile_part, resolve_role_block
from worldforge.ir.schema import (
    ClearanceReservation,
    CompileNotice,
    NormalizedBuilding,
    NormalizedPart,
)
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume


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
) -> tuple[list[ClearanceReservation], list[CompileNotice]]:
    """切妻屋根（奇数幅・偶数幅の完全閉合＋全段/妻側逆さ階段裏打ち＋妻壁充填）を展開する。"""
    roof = building.roof
    if roof is None:
        return [], []

    ox, oz = building.origin
    width, depth = building.size
    axis = roof.axis
    oh = roof.overhang
    eave_y = roof.base_y

    if axis == "x":
        l_min, l_max = ox, ox + width - 1
        s_min, s_max = oz, oz + depth - 1
        slope_lo_dir, slope_hi_dir = "south", "north"
        back_lo_dir, back_hi_dir = "north", "south"
        eave_hosts = ("north", "south")
        gable_hosts = ("west", "east")
    else:
        l_min, l_max = oz, oz + depth - 1
        s_min, s_max = ox, ox + width - 1
        slope_lo_dir, slope_hi_dir = "east", "west"
        back_lo_dir, back_hi_dir = "west", "east"
        eave_hosts = ("west", "east")
        gable_hosts = ("north", "south")

    span = s_max - s_min + 1
    lo_outer = s_min - oh
    hi_outer = s_max + oh

    gable_wall_block = resolve_role_block(roof.roles, "gable_wall", "minecraft:oak_planks")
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

    is_odd = (span % 2) == 1
    steps = ((span - 1) // 2 + oh) if is_odd else (span // 2 + oh)
    y_ridge = eave_y + max(0, steps - 1)

    sid_gable_wall = f"{roof.source_id}.gable_wall"
    sid_gable = f"{roof.source_id}.gable"
    sid_bargeboard = f"{roof.source_id}.bargeboard"
    sid_backing = f"{roof.source_id}.backing"
    sid_ridge = f"{roof.source_id}.ridge"

    # 1. 妻壁（l_min, l_max）を屋根裏面直下まで隙間なく充填
    for l_pos in (l_min, l_max):
        for s in range(s_min, s_max + 1):
            dist_from_outer = min(s - lo_outer, hi_outer - s)
            # 屋根面は y = eave_y + dist_from_outer に配置（奇数幅中央は y_ridge に棟木）
            roof_surface_y = min(eave_y + dist_from_outer, y_ridge)
            for y in range(eave_y, roof_surface_y):
                volume.set(
                    _make_coord(axis, l_pos, y, s),
                    gable_wall_block,
                    source_id=sid_gable_wall,
                )

    # 2. 屋根段と全段下面の逆さ階段裏打ち（妻側オーバーハング含む）
    for l_pos in range(l_min - oh, l_max + oh + 1):
        is_gable_overhang = l_pos < l_min or l_pos > l_max
        is_gable_plane = l_pos in (l_min, l_max)

        for k in range(steps):
            s_lo = lo_outer + k
            s_hi = hi_outer - k
            y = eave_y + k

            # 裏打ち（k >= 1 の直下 y - 1）
            if k >= 1 and roof.backing:
                y_back = y - 1
                if is_gable_overhang:
                    volume.set(_make_coord(axis, l_pos, y_back, s_lo), back_lo, source_id=sid_bargeboard)
                    volume.set(_make_coord(axis, l_pos, y_back, s_hi), back_hi, source_id=sid_bargeboard)
                elif not is_gable_plane:
                    # 外壁真上（s == s_min or s == s_max）は壁材で密閉、内側は逆さ階段裏打ち
                    if s_lo == s_min:
                        volume.set(_make_coord(axis, l_pos, y_back, s_lo), gable_wall_block, source_id=sid_gable)
                    else:
                        volume.set(_make_coord(axis, l_pos, y_back, s_lo), back_lo, source_id=sid_backing)
                    if s_hi == s_max:
                        volume.set(_make_coord(axis, l_pos, y_back, s_hi), gable_wall_block, source_id=sid_gable)
                    else:
                        volume.set(_make_coord(axis, l_pos, y_back, s_hi), back_hi, source_id=sid_backing)

            # 屋根面階段
            volume.set(_make_coord(axis, l_pos, y, s_lo), slope_lo, source_id=sid_gable)
            volume.set(_make_coord(axis, l_pos, y, s_hi), slope_hi, source_id=sid_gable)

        # 3. 棟の完全閉合（奇数幅: 中央1列棟木＋棟冠、偶数幅: 中央2列対向階段＋2列棟冠）
        if is_odd:
            s_mid = (lo_outer + hi_outer) // 2
            volume.set(_make_coord(axis, l_pos, y_ridge, s_mid), ridge_beam, source_id=sid_ridge)
            volume.set(_make_coord(axis, l_pos, y_ridge + 1, s_mid), ridge_cap, source_id=sid_ridge)
        else:
            s_mid_lo = lo_outer + steps - 1
            s_mid_hi = hi_outer - (steps - 1)
            # 中央2列の対向階段は k = steps - 1 で配置済み。その上に2列棟冠を配置して完全閉合。
            volume.set(_make_coord(axis, l_pos, y_ridge + 1, s_mid_lo), ridge_cap, source_id=sid_ridge)
            volume.set(_make_coord(axis, l_pos, y_ridge + 1, s_mid_hi), ridge_cap, source_id=sid_ridge)

    # 4. 屋根付属部品（stage_filter 指定時は該当 Stage のみ展開）
    return compile_roof_parts(
        volume,
        building,
        stage_filter=stage_filter,
        catalog=catalog,
    )


def compile_roof_parts(
    volume: BlockVolume,
    building: NormalizedBuilding,
    *,
    stage_filter: str | None = None,
    catalog: Mapping[str, Any] | None = None,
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
        c, n = _compile_roof_part(
            volume,
            building,
            part,
            eave_hosts=eave_hosts,
            gable_hosts=gable_hosts,
            beam_y=beam_y,
            catalog=catalog,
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
) -> tuple[list[ClearanceReservation], list[CompileNotice]]:
    clearances: list[ClearanceReservation] = []
    notices: list[CompileNotice] = []

    if part.host in ("eaves", "gable"):
        # 軒側または妻側の両面の梁高さへ配置（u 未指定なら両端＋中央の列を展開）
        target_hosts = eave_hosts if part.host == "eaves" else gable_hosts
        for host in target_hosts:
            frame = make_wall_frame(host, building.origin, building.size, beam_y)
            span_u, _ = wall_host_span(host, building.size, 1)
            if part.u is not None:
                u_positions = (part.u,)
            else:
                u_positions = tuple(sorted({0, span_u // 2, span_u - 1}))
            for u_pos in u_positions:
                sub_part = NormalizedPart(
                    source_id=part.source_id,
                    id=part.id,
                    host=host,
                    part_type=part.part_type,
                    u=u_pos,
                    v=part.v if part.v is not None else 0,
                    w=part.w,
                    size=part.size,
                    roles=part.roles,
                    props=part.props,
                    structural=part.structural,
                    stage=part.stage,
                )
                c, n = compile_part(volume, sub_part, frame, (span_u, 1), catalog, default_v=0)
                clearances.extend(c)
                notices.extend(n)
    elif part.host in ("north", "south", "east", "west"):
        frame = make_wall_frame(part.host, building.origin, building.size, beam_y)
        span_u, _ = wall_host_span(part.host, building.size, 1)
        c, n = compile_part(volume, part, frame, (span_u, 1), catalog, default_v=0)
        clearances.extend(c)
        notices.extend(n)
    elif part.host == "ceiling":
        frame = make_horizontal_frame(
            "ceiling", building.facing, building.origin, building.size, beam_y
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
        )
        clearances.extend(c)
        notices.extend(n)
    else:
        raise WorldForgeError(
            f"屋根部品 {part.part_type!r} (sourceId={part.source_id!r}) で未対応の host です: {part.host!r}"
        )

    return clearances, notices
