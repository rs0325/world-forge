"""大型単体建築・円筒塔・ホール・階段向けの中間幾何プリミティブ群。

4連結以上の連続壁厚円筒、面接触円盤床、半円/尖頭/欠円アーチ、直線/L字階段、
および中心柱付き螺旋階段を決定論的に生成し、すべての配置・開口 carve セルへ
不変 ``sourceId`` を付与する。
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from worldforge.ir.parts import (
    _derive_variant_id,
    _is_empty_cell,
    _is_solid_cell,
    _make_glazing_state,
    _place_around_column,
    _resolve_derived_slab,
    resolve_role_block,
)
from worldforge.ir.schema import ClearanceReservation, LocalFrame, NormalizedPart
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS, HORIZONTAL
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import Volume

_AIR = BlockState.of("minecraft:air")

_CW: dict[str, str] = {
    "north": "east",
    "east": "south",
    "south": "west",
    "west": "north",
}
_CCW: dict[str, str] = {
    "north": "west",
    "west": "south",
    "south": "east",
    "east": "north",
}
_DIRECTION_ANGLE_DEG: dict[str, float] = {
    "east": 0.0,
    "south": 90.0,
    "west": 180.0,
    "north": 270.0,
}

# 時計回りの中心柱周囲8ステップ: (dx, dz, facing_or_none)
# 辺位置（偶数番）は中心柱と直接面接触する階段、角位置（奇数番）は前段と面接触する踊り場
_SPIRAL_RING_CW: tuple[tuple[int, int, str | None], ...] = (
    (1, 0, "south"),
    (1, 1, None),
    (0, 1, "west"),
    (-1, 1, None),
    (-1, 0, "north"),
    (-1, -1, None),
    (0, -1, "east"),
    (1, -1, None),
)
_SPIRAL_RING_CCW: tuple[tuple[int, int, str | None], ...] = (
    (1, 0, "north"),
    (1, -1, None),
    (0, -1, "west"),
    (-1, -1, None),
    (-1, 0, "south"),
    (-1, 1, None),
    (0, 1, "east"),
    (1, 1, None),
)


@dataclass(frozen=True, slots=True)
class CylinderOpening:
    """円筒壁の開口指定（底面からの相対高さ範囲と方位または直接オフセット指定）。"""

    y_start: int
    y_end: int
    direction: str | None = None
    angle_deg: float | None = None
    width: int = 1
    cells: frozenset[tuple[int, int]] | None = None


@dataclass(frozen=True, slots=True)
class PrimitiveResult:
    """幾何プリミティブの生成結果サマリ。"""

    source_id: str
    placed_cells: tuple[Vec3, ...]
    carved_cells: tuple[Vec3, ...]
    clearances: tuple[ClearanceReservation, ...] = ()
    landing_cells: tuple[Vec3, ...] = ()
    end_pos: Vec3 | None = None


def _to_block_state(block: BlockState | str) -> BlockState:
    return BlockState.parse(block) if isinstance(block, str) else block


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


_OPPOSITE: dict[str, str] = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
}


def _vec_to_direction(vec: Vec3) -> str:
    for name, dvec in DIRECTIONS.items():
        if dvec == vec:
            return name
    raise WorldForgeError(f"単位方位ベクトルではありません: {vec}")


def _is_wood_block(block_id: str) -> bool:
    wood_tokens = (
        "oak", "spruce", "birch", "jungle", "acacia", "dark_oak",
        "mangrove", "cherry", "bamboo", "crimson", "warped", "pale_oak",
        "_planks", "_log", "_wood", "_fence",
    )
    return any(tok in block_id for tok in wood_tokens)


def _disc_offsets(radius: float) -> set[tuple[int, int]]:
    """中心 (0, 0) からの距離が ``radius`` 以下の格子点集合を返す。"""
    r_lim = int(math.ceil(radius))
    r_sq = radius * radius + 1e-9
    return {
        (dx, dz)
        for dx in range(-r_lim, r_lim + 1)
        for dz in range(-r_lim, r_lim + 1)
        if dx * dx + dz * dz <= r_sq
    }


def _wrap_angle_diff(a_deg: float, b_deg: float) -> float:
    diff = (a_deg - b_deg + 180.0) % 360.0 - 180.0
    return abs(diff)


def _resolve_opening_offsets(
    wall_offsets: set[tuple[int, int]],
    outer_radius: float,
    opening: CylinderOpening,
) -> set[tuple[int, int]]:
    if opening.cells is not None:
        return set(opening.cells) & wall_offsets

    if opening.direction is not None:
        if opening.direction not in _DIRECTION_ANGLE_DEG:
            raise WorldForgeError(
                f"CylinderOpening の direction は north/south/east/west が必要です: {opening.direction!r}"
            )
        target_angle = _DIRECTION_ANGLE_DEG[opening.direction]
    elif opening.angle_deg is not None:
        target_angle = float(opening.angle_deg) % 360.0
    else:
        raise WorldForgeError("CylinderOpening には direction, angle_deg, cells のいずれかが必要です")

    if opening.width < 1:
        raise WorldForgeError(f"CylinderOpening の width は 1 以上が必要です: {opening.width}")

    # 外周半径に基づく開口の半角（最低でも中心方位の1列を確実に含む）
    half_angle_deg = math.degrees(opening.width / max(1.0, 2.0 * outer_radius))
    selected: set[tuple[int, int]] = set()
    for dx, dz in wall_offsets:
        if dx == 0 and dz == 0:
            continue
        ang = math.degrees(math.atan2(dz, dx)) % 360.0
        if _wrap_angle_diff(ang, target_angle) <= half_angle_deg + 1e-6:
            selected.add((dx, dz))

    if not selected and wall_offsets:
        # 幅が狭く格子点に乗らなかった場合は最も近い壁セルを選出
        nearest = min(
            wall_offsets,
            key=lambda p: (
                _wrap_angle_diff(math.degrees(math.atan2(p[1], p[0])) % 360.0, target_angle),
                p[1],
                p[0],
            ),
        )
        selected.add(nearest)
    return selected


def generate_cylinder_wall(
    volume: Volume,
    center: Vec3,
    outer_radius: float | int,
    *,
    thickness: int = 1,
    height: int = 1,
    block: BlockState | str = "minecraft:stone_bricks",
    source_id: str = "primitive.cylinder_wall",
    openings: Sequence[CylinderOpening] = (),
    carve_interior: bool = False,
) -> PrimitiveResult:
    """ピンホール・対角のみ接触を生まない 4連結以上の連続壁厚円筒を生成する。

    内側領域の全セルについて 8近傍が外側円板に含まれることを強制するため、
    ``thickness=1`` でも斜め45度付近で自動的にコーナーが面接触で補強され、
    室内空気と外気が対角エッジで接するピンホールや擬似浮遊が発生しない。
    """
    r_out = float(outer_radius)
    if r_out < 2.0:
        raise WorldForgeError(f"outer_radius は 2 以上が必要です: {outer_radius}")
    if thickness < 1:
        raise WorldForgeError(f"thickness は 1 以上が必要です: {thickness}")
    if height < 1:
        raise WorldForgeError(f"height は 1 以上が必要です: {height}")

    state = _to_block_state(block)
    outer_set = _disc_offsets(r_out)
    r_in = max(0.0, r_out - float(thickness))

    raw_inner = {
        (dx, dz)
        for dx, dz in outer_set
        if dx * dx + dz * dz < r_in * r_in - 1e-9
    }
    # 形態学的保護: 内側セルの 8近傍がすべて outer_set に含まれるセルのみ内側とする
    inner_set = {
        (dx, dz)
        for dx, dz in raw_inner
        if all(
            (dx + ox, dz + oz) in outer_set
            for ox in (-1, 0, 1)
            for oz in (-1, 0, 1)
        )
    }
    wall_offsets = outer_set - inner_set

    # 開口セル表: y_offset -> set[(dx, dz)]
    carve_by_y: dict[int, set[tuple[int, int]]] = {}
    for opening in openings:
        if opening.y_end < opening.y_start:
            raise WorldForgeError(
                f"CylinderOpening の y_end ({opening.y_end}) は y_start ({opening.y_start}) 以上が必要です"
            )
        op_offsets = _resolve_opening_offsets(wall_offsets, r_out, opening)
        for dy in range(max(0, opening.y_start), min(height - 1, opening.y_end) + 1):
            carve_by_y.setdefault(dy, set()).update(op_offsets)

    placed: list[Vec3] = []
    carved: list[Vec3] = []
    sorted_wall = sorted(wall_offsets, key=lambda p: (p[1], p[0]))
    sorted_inner = sorted(inner_set, key=lambda p: (p[1], p[0]))

    for dy in range(height):
        y = center.y + dy
        opened_offsets = carve_by_y.get(dy, set())
        for dx, dz in sorted_wall:
            pos = Vec3(center.x + dx, y, center.z + dz)
            if (dx, dz) in opened_offsets:
                volume.set(pos, _AIR, source_id=source_id)
                carved.append(pos)
            else:
                volume.set(pos, state, source_id=source_id)
                placed.append(pos)
        if carve_interior:
            for dx, dz in sorted_inner:
                pos = Vec3(center.x + dx, y, center.z + dz)
                volume.set(pos, _AIR, source_id=source_id)
                carved.append(pos)

    return PrimitiveResult(
        source_id=source_id,
        placed_cells=tuple(placed),
        carved_cells=tuple(carved),
    )


def generate_disc_floor(
    volume: Volume,
    center: Vec3,
    radius: float | int,
    *,
    block: BlockState | str = "minecraft:oak_planks",
    source_id: str = "primitive.disc_floor",
    inner_hole_radius: float = 0.0,
    cutout_cells: Collection[Vec3 | tuple[int, int]] = (),
    carve_cutouts: bool = True,
) -> PrimitiveResult:
    """円筒壁と完全面接触する充填円盤床を生成する（中央開口・階段吹抜け穴対応）。"""
    r_out = float(radius)
    if r_out < 1.0:
        raise WorldForgeError(f"radius は 1 以上が必要です: {radius}")
    if inner_hole_radius < 0.0:
        raise WorldForgeError(f"inner_hole_radius は 0 以上が必要です: {inner_hole_radius}")

    state = _to_block_state(block)
    disc = _disc_offsets(r_out)

    cutout_xz: set[tuple[int, int]] = set()
    for item in cutout_cells:
        if isinstance(item, Vec3):
            cutout_xz.add((item.x, item.z))
        else:
            cutout_xz.add((int(item[0]), int(item[1])))

    hole_sq = inner_hole_radius * inner_hole_radius - 1e-9
    placed: list[Vec3] = []
    carved: list[Vec3] = []

    for dx, dz in sorted(disc, key=lambda p: (p[1], p[0])):
        wx, wz = center.x + dx, center.z + dz
        pos = Vec3(wx, center.y, wz)
        in_center_hole = inner_hole_radius > 0.0 and (dx * dx + dz * dz) < hole_sq
        if in_center_hole or (wx, wz) in cutout_xz:
            if carve_cutouts:
                volume.set(pos, _AIR, source_id=source_id)
                carved.append(pos)
        else:
            volume.set(pos, state, source_id=source_id)
            placed.append(pos)

    return PrimitiveResult(
        source_id=source_id,
        placed_cells=tuple(placed),
        carved_cells=tuple(carved),
    )


def _arch_curve_height(
    u: int,
    span: int,
    arch_rise: int,
    arch_type: str,
) -> int:
    """開口スパン位置 ``u`` におけるアーチ曲線高さ（``1..arch_rise``）を返す。"""
    u_mid = (span - 1) / 2.0
    half = span / 2.0
    t = abs(u - u_mid) / half
    t = min(1.0, max(0.0, t))

    if arch_type == "semicircular":
        ratio = math.sqrt(max(0.0, 1.0 - t * t))
    elif arch_type == "pointed":
        # 2円弧交差（正三角形ゴシックアーチ）を 0..1 へ正規化
        s = (1.0 + t) / 2.0
        ratio = math.sqrt(max(0.0, 1.0 - s * s)) / math.sqrt(0.75)
    elif arch_type == "segmental":
        # 欠円アーチ（矢高比 k=0.45 の浅い円弧）
        k = 0.45
        r_seg = (1.0 + k * k) / (2.0 * k)
        y_val = math.sqrt(max(0.0, r_seg * r_seg - t * t)) - (r_seg - k)
        ratio = max(0.0, y_val / k)
    else:
        raise WorldForgeError(
            f"arch_type は semicircular / pointed / segmental のいずれかが必要です: {arch_type!r}"
        )

    return max(1, min(arch_rise, int(math.floor(ratio * arch_rise + 0.5))))


def generate_arch(
    volume: Volume,
    origin: Vec3,
    span: int,
    height: int,
    *,
    thickness: int = 1,
    arch_type: str = "semicircular",
    normal: str = "south",
    block: BlockState | str = "minecraft:stone_bricks",
    source_id: str = "primitive.arch",
    spring_height: int = 0,
    carve_opening: bool = True,
    include_spandrel: bool = False,
    smooth_intrados: bool = False,
    stair_block: BlockState | str | None = None,
    slab_block: BlockState | str | None = None,
    keystone_block: BlockState | str | None = None,
    impost_block: BlockState | str | None = None,
) -> PrimitiveResult:
    """半円・尖頭・欠円アーチを生成し、全アーチ部材の面接触と内側開口の自動 carve を保証する。

    ``origin`` は開口底面の左端前面（壁面局所座標 ``u=0, v=0, w=0``）とし、
    ``v=+Y``, ``w=normal``, ``u = v × w``、厚み方向は ``-w`` 方向へ ``thickness`` マス展開する。
    開口マスクの 8近傍境界をアーチリングとして配置するため、斜め上がり部でも必ず
    4連結（6近傍面接触）となり擬似浮遊が生じない。
    """
    if span < 3:
        raise WorldForgeError(f"arch の span は 3 以上が必要です: {span}")
    if height < 2:
        raise WorldForgeError(f"arch の height は 2 以上が必要です: {height}")
    if thickness < 1:
        raise WorldForgeError(f"arch の thickness は 1 以上が必要です: {thickness}")
    if spring_height < 0 or spring_height >= height:
        raise WorldForgeError(
            f"spring_height は 0 以上かつ height ({height}) 未満が必要です: {spring_height}"
        )
    if normal not in HORIZONTAL:
        raise WorldForgeError(f"normal は north/south/east/west のいずれかが必要です: {normal!r}")

    state = _to_block_state(block)
    keystone_state = _to_block_state(keystone_block) if keystone_block is not None else None
    impost_state = _to_block_state(impost_block) if impost_block is not None else None
    w_axis = DIRECTIONS[normal]
    v_axis = Vec3(0, 1, 0)
    u_axis = _cross(v_axis, w_axis)

    arch_rise = height - spring_height
    opening_2d: set[tuple[int, int]] = set()
    max_open_v = 0
    min_open_h = height
    for u in range(span):
        curve_h = _arch_curve_height(u, span, arch_rise, arch_type)
        col_h = min(height, spring_height + curve_h)
        max_open_v = max(max_open_v, col_h - 1)
        min_open_h = min(min_open_h, col_h)
        for v in range(col_h):
            opening_2d.add((u, v))

    # 8近傍境界をアーチリングとすることで全アーチ部材が必ず 4連結（面接触）になる
    ring_2d: set[tuple[int, int]] = set()
    for u, v in opening_2d:
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                cand = (u + du, v + dv)
                if cand[1] >= 0 and cand not in opening_2d:
                    ring_2d.add(cand)

    if include_spandrel:
        top_v = max_open_v + 1
        for u in range(-1, span + 1):
            for v in range(0, top_v + 1):
                if (u, v) not in opening_2d:
                    ring_2d.add((u, v))

    # 要石（クラウン頂点）と起拱受け（spring_height - 1 の左右脚部）座標集合
    crown_v = max_open_v + 1
    keystone_coords: set[tuple[int, int]] = set()
    if keystone_state is not None:
        if span % 2 == 1:
            keystone_coords.add((span // 2, crown_v))
        else:
            keystone_coords.add((span // 2 - 1, crown_v))
            keystone_coords.add((span // 2, crown_v))
    impost_coords: set[tuple[int, int]] = set()
    if impost_state is not None:
        impost_v = max(0, spring_height - 1)
        impost_coords.add((-1, impost_v))
        impost_coords.add((span, impost_v))

    # 内周曲線平滑化（逆さ階段＋クラウン直下上付きスラブ）
    intrados_cells: dict[tuple[int, int], BlockState] = {}
    if smooth_intrados:
        resolved_stair = (
            _to_block_state(stair_block)
            if stair_block is not None
            else BlockState.of(_derive_variant_id(state.id, "stairs", "minecraft:stone_brick_stairs"))
        )
        resolved_slab = (
            _to_block_state(slab_block)
            if slab_block is not None
            else BlockState.of(_derive_variant_id(state.id, "slab", "minecraft:stone_brick_slab"))
        )
        dir_neg_u = _vec_to_direction(Vec3(-u_axis.x, 0, -u_axis.z))
        dir_pos_u = _vec_to_direction(Vec3(u_axis.x, 0, u_axis.z))
        min_smooth_v = max(1, spring_height)
        for u, v in sorted(opening_2d, key=lambda p: (p[1], p[0])):
            if v < min_smooth_v:
                continue
            if (u, v + 1) not in ring_2d:
                continue
            left_ring = (u - 1, v) in ring_2d
            right_ring = (u + 1, v) in ring_2d
            if left_ring and not right_ring:
                intrados_cells[(u, v)] = (
                    resolved_stair.with_property("facing", dir_neg_u)
                    .with_property("half", "top")
                    .with_property("shape", "straight")
                )
            elif right_ring and not left_ring:
                intrados_cells[(u, v)] = (
                    resolved_stair.with_property("facing", dir_pos_u)
                    .with_property("half", "top")
                    .with_property("shape", "straight")
                )
            elif not left_ring and not right_ring and v == max_open_v:
                intrados_cells[(u, v)] = resolved_slab.with_property("type", "top")

    placed: list[Vec3] = []
    carved: list[Vec3] = []

    for depth_idx in range(thickness):
        w_offset = w_axis * (-depth_idx)
        for u, v in sorted(ring_2d, key=lambda p: (p[1], p[0])):
            pos = origin + (u_axis * u) + (v_axis * v) + w_offset
            cell_state = state
            if keystone_state is not None and (u, v) in keystone_coords:
                cell_state = keystone_state
            elif impost_state is not None and (u, v) in impost_coords:
                cell_state = impost_state
            volume.set(pos, cell_state, source_id=source_id)
            placed.append(pos)
        for (u, v), smooth_state in sorted(intrados_cells.items(), key=lambda item: (item[0][1], item[0][0])):
            pos = origin + (u_axis * u) + (v_axis * v) + w_offset
            volume.set(pos, smooth_state, source_id=source_id)
            placed.append(pos)
        if carve_opening:
            for u, v in sorted(opening_2d, key=lambda p: (p[1], p[0])):
                if (u, v) in intrados_cells:
                    continue
                pos = origin + (u_axis * u) + (v_axis * v) + w_offset
                volume.set(pos, _AIR, source_id=source_id)
                carved.append(pos)

    clearances: tuple[ClearanceReservation, ...] = ()
    if carved and min_open_h > 0:
        rect_opening_cells = [
            origin + (u_axis * u) + (v_axis * v) + (w_axis * (-depth_idx))
            for depth_idx in range(thickness)
            for u in range(span)
            for v in range(min_open_h)
        ]
        clearances = (
            ClearanceReservation(
                owner_id=source_id,
                kind="arch_opening",
                bounds=AABB.from_points(rect_opening_cells),
            ),
        )

    return PrimitiveResult(
        source_id=source_id,
        placed_cells=tuple(placed),
        carved_cells=tuple(carved),
        clearances=clearances,
    )


def generate_stairs(
    volume: Volume,
    start: Vec3,
    direction: str,
    height: int,
    *,
    width: int = 1,
    layout: str = "straight",
    turn: str = "right",
    landing_step: int | None = None,
    stair_block: BlockState | str = "minecraft:oak_stairs",
    landing_block: BlockState | str = "minecraft:oak_planks",
    support_block: BlockState | str | None = None,
    source_id: str = "primitive.stairs",
    headroom: int = 3,
    fill_under: bool = True,
    handrail: bool = False,
    handrail_block: BlockState | str = "minecraft:oak_fence",
    open_under: bool = False,
) -> PrimitiveResult:
    """直線階段および踊り場付き L字階段を生成し、全段・踊り場の頭上 ``headroom`` マスを自動 carve する。"""
    if direction not in HORIZONTAL:
        raise WorldForgeError(f"direction は north/south/east/west のいずれかが必要です: {direction!r}")
    if height < 1:
        raise WorldForgeError(f"height は 1 以上が必要です: {height}")
    if width < 1:
        raise WorldForgeError(f"width は 1 以上が必要です: {width}")
    if layout not in ("straight", "l_shaped"):
        raise WorldForgeError(f"layout は straight / l_shaped のいずれかが必要です: {layout!r}")
    if turn not in ("left", "right"):
        raise WorldForgeError(f"turn は left / right のいずれかが必要です: {turn!r}")
    if headroom < 1:
        raise WorldForgeError(f"headroom は 1 以上が必要です: {headroom}")

    base_stair = _to_block_state(stair_block)
    landing_state = _to_block_state(landing_block)
    support_state = _to_block_state(support_block) if support_block is not None else landing_state
    handrail_state = _to_block_state(handrail_block)

    placed: list[Vec3] = []
    carved: list[Vec3] = []
    landings: list[Vec3] = []
    carved_set: set[Vec3] = set()
    placed_set: set[Vec3] = set()
    handrail_candidates: list[tuple[Vec3, BlockState]] = []

    def _carve_above(pos: Vec3) -> None:
        for dy in range(1, headroom + 1):
            cpos = Vec3(pos.x, pos.y + dy, pos.z)
            if cpos not in placed_set:
                volume.set(cpos, _AIR, source_id=source_id)
                if cpos not in carved_set:
                    carved_set.add(cpos)
                    carved.append(cpos)

    def _place_support(pos: Vec3, step_dir: str | None = None) -> None:
        if open_under:
            if pos.y > start.y and step_dir is not None:
                spos = Vec3(pos.x, pos.y - 1, pos.z)
                if spos not in placed_set:
                    stringer = (
                        base_stair.with_property("facing", _OPPOSITE[step_dir])
                        .with_property("half", "top")
                        .with_property("shape", "straight")
                    )
                    volume.set(spos, stringer, source_id=source_id)
                    placed_set.add(spos)
                    placed.append(spos)
            return
        if not fill_under:
            return
        for y in range(start.y, pos.y):
            spos = Vec3(pos.x, y, pos.z)
            if spos not in placed_set:
                volume.set(spos, support_state, source_id=source_id)
                placed_set.add(spos)
                placed.append(spos)

    def _flush_handrails() -> None:
        if not handrail:
            return
        for hpos, hstate in handrail_candidates:
            if hpos not in placed_set and hpos not in carved_set:
                volume.set(hpos, hstate, source_id=source_id)
                placed_set.add(hpos)
                placed.append(hpos)

    fwd1 = DIRECTIONS[direction]
    lat1 = DIRECTIONS[_CW[direction]]

    if layout == "straight" or height == 1:
        stair_state = base_stair.with_property("facing", direction).with_property("half", "bottom").with_property("shape", "straight")
        end_pos = start
        for step in range(height):
            for w in range(width):
                pos = start + (fwd1 * step) + (lat1 * w) + Vec3(0, step, 0)
                _place_support(pos, direction)
                volume.set(pos, stair_state, source_id=source_id)
                placed_set.add(pos)
                placed.append(pos)
                _carve_above(pos)
                if handrail and w == width - 1:
                    outer = pos + lat1
                    handrail_candidates.append((outer, landing_state))
                    handrail_candidates.append((Vec3(outer.x, outer.y + 1, outer.z), handrail_state))
                if step == height - 1 and w == 0:
                    end_pos = pos
        _flush_handrails()
        clearances = (
            (
                ClearanceReservation(
                    owner_id=source_id,
                    kind="stair_headroom",
                    bounds=AABB.from_points(carved),
                ),
            )
            if carved
            else ()
        )
        return PrimitiveResult(
            source_id=source_id,
            placed_cells=tuple(placed),
            carved_cells=tuple(carved),
            clearances=clearances,
            landing_cells=(),
            end_pos=end_pos,
        )

    # L字階段: 第1区間 -> 踊り場 (width × width) -> 90度転回した第2区間
    split = landing_step if landing_step is not None else max(1, height // 2)
    split = max(1, min(height - 1, split))

    stair_state1 = base_stair.with_property("facing", direction).with_property("half", "bottom").with_property("shape", "straight")
    for step in range(split):
        for w in range(width):
            pos = start + (fwd1 * step) + (lat1 * w) + Vec3(0, step, 0)
            _place_support(pos, direction)
            volume.set(pos, stair_state1, source_id=source_id)
            placed_set.add(pos)
            placed.append(pos)
            _carve_above(pos)
            if handrail and w == width - 1:
                outer = pos + lat1
                handrail_candidates.append((outer, landing_state))
                handrail_candidates.append((Vec3(outer.x, outer.y + 1, outer.z), handrail_state))

    # 踊り場（高さ = start.y + split - 1 の水平面を width × width で配置）
    landing_y = start.y + split - 1
    landing_origin = start + (fwd1 * split)
    landing_origin = Vec3(landing_origin.x, landing_y, landing_origin.z)
    for dl in range(width):
        for w in range(width):
            lpos = landing_origin + (fwd1 * dl) + (lat1 * w)
            _place_support(lpos, None)
            volume.set(lpos, landing_state, source_id=source_id)
            placed_set.add(lpos)
            placed.append(lpos)
            landings.append(lpos)
            _carve_above(lpos)

    dir2 = _CW[direction] if turn == "right" else _CCW[direction]
    fwd2 = DIRECTIONS[dir2]
    # 第2区間の幅軸は踊り場の辺に沿わせる
    lat2 = fwd1
    if turn == "right":
        second_origin = landing_origin + (lat1 * width)
    else:
        second_origin = landing_origin - lat1

    stair_state2 = base_stair.with_property("facing", dir2).with_property("half", "bottom").with_property("shape", "straight")
    end_pos = landing_origin
    for idx, step in enumerate(range(split, height)):
        for w in range(width):
            pos = second_origin + (fwd2 * idx) + (lat2 * w) + Vec3(0, idx + 1, 0)
            _place_support(pos, dir2)
            volume.set(pos, stair_state2, source_id=source_id)
            placed_set.add(pos)
            placed.append(pos)
            _carve_above(pos)
            if handrail and w == width - 1:
                outer = pos + lat2
                handrail_candidates.append((outer, landing_state))
                handrail_candidates.append((Vec3(outer.x, outer.y + 1, outer.z), handrail_state))
            if step == height - 1 and w == 0:
                end_pos = pos

    _flush_handrails()
    clearances = (
        (
            ClearanceReservation(
                owner_id=source_id,
                kind="stair_headroom",
                bounds=AABB.from_points(carved),
            ),
        )
        if carved
        else ()
    )
    return PrimitiveResult(
        source_id=source_id,
        placed_cells=tuple(placed),
        carved_cells=tuple(carved),
        clearances=clearances,
        landing_cells=tuple(landings),
        end_pos=end_pos,
    )


def generate_spiral_stairs(
    volume: Volume,
    center: Vec3,
    height: int,
    *,
    radius: int = 1,
    clockwise: bool = True,
    pillar_block: BlockState | str = "minecraft:stone_bricks",
    stair_block: BlockState | str = "minecraft:oak_stairs",
    landing_block: BlockState | str = "minecraft:oak_planks",
    source_id: str = "primitive.spiral_stairs",
    headroom: int = 3,
    start_step: int = 0,
    handrail: bool = False,
    handrail_block: BlockState | str = "minecraft:oak_fence",
    light_steps: bool = False,
) -> PrimitiveResult:
    """中心柱付き螺旋階段を生成し、全段・踊り場の頭上 ``headroom`` マスを自動 carve する。

    1周（8ステップ）でちょうど4マス上昇（4辺が階段・4角が踊り場）する構造のため、
    同じ ``(x, z)`` の上段は必ず ``y + 4`` に配置され、``headroom=3`` の頭上クリアランスが
    上周回の踏面と干渉せず完全に確保される。また全段が中心柱または隣接段と6近傍面接触する。
    """
    if height < 1:
        raise WorldForgeError(f"height は 1 以上が必要です: {height}")
    if radius < 1:
        raise WorldForgeError(f"radius は 1 以上が必要です: {radius}")
    if headroom < 1:
        raise WorldForgeError(f"headroom は 1 以上が必要です: {headroom}")

    pillar_state = _to_block_state(pillar_block)
    base_stair = _to_block_state(stair_block)
    raw_landing = _to_block_state(landing_block)
    if light_steps:
        slab_id = (
            raw_landing.id
            if raw_landing.id.endswith("_slab")
            else _derive_variant_id(raw_landing.id, "slab", "minecraft:oak_slab")
        )
        landing_state = BlockState.of(slab_id, type="top")
    else:
        landing_state = raw_landing
    handrail_state = _to_block_state(handrail_block)
    ring = _SPIRAL_RING_CW if clockwise else _SPIRAL_RING_CCW

    placed: list[Vec3] = []
    carved: list[Vec3] = []
    landings: list[Vec3] = []
    step_cells: list[tuple[Vec3, BlockState, bool]] = []
    handrail_positions: list[Vec3] = []

    # 1. 中心柱を底面から最上段+headroom まで連続構築（接地連結のアンカー）
    pillar_top_y = center.y + height + headroom - 1
    pillar_positions: set[Vec3] = set()
    for y in range(center.y, pillar_top_y + 1):
        ppos = Vec3(center.x, y, center.z)
        volume.set(ppos, pillar_state, source_id=source_id)
        pillar_positions.add(ppos)
        placed.append(ppos)

    # 2. 各段（辺=階段、角=踊り場）を 1周8ステップ・4段上昇で決定
    #    height 段上がるには 2 * height ステップ（各上昇ごとに辺+角のペア）
    total_steps = height * 2
    end_pos = center
    for idx in range(total_steps):
        ring_idx = (start_step + idx) % 8
        dx, dz, facing = ring[ring_idx]
        dy = idx // 2
        y = center.y + dy
        is_landing = facing is None
        if is_landing:
            state = landing_state
        else:
            state = (
                base_stair.with_property("facing", facing)
                .with_property("half", "bottom")
                .with_property("shape", "straight")
            )

        # 内周 (r=1) から指定 radius まで踏面を張る（角踊り場は radius x radius で面接触保証）
        if is_landing:
            for rx in range(1, radius + 1):
                for rz in range(1, radius + 1):
                    pos = Vec3(center.x + dx * rx, y, center.z + dz * rz)
                    step_cells.append((pos, state, True))
                    if handrail and radius >= 2 and rx == radius and rz == radius:
                        handrail_positions.append(Vec3(pos.x, pos.y + 1, pos.z))
                    if idx == total_steps - 1 and rx == 1 and rz == 1:
                        end_pos = pos
        else:
            for r in range(1, radius + 1):
                pos = Vec3(center.x + dx * r, y, center.z + dz * r)
                step_cells.append((pos, state, False))
                if idx == total_steps - 1 and r == 1:
                    end_pos = pos

    occupied_steps = {pos for pos, _, _ in step_cells} | pillar_positions
    valid_handrails = [p for p in handrail_positions if p not in occupied_steps]
    occupied_all = occupied_steps | set(valid_handrails)

    # 3. 頭上 headroom マスを carve（ただし他段・中心柱・手すりは保護）
    carved_set: set[Vec3] = set()
    for pos, _, _ in step_cells:
        for h in range(1, headroom + 1):
            cpos = Vec3(pos.x, pos.y + h, pos.z)
            if cpos not in occupied_all:
                volume.set(cpos, _AIR, source_id=source_id)
                if cpos not in carved_set:
                    carved_set.add(cpos)
                    carved.append(cpos)

    # 4. 階段・踊り場・手すりを配置
    for pos, state, is_landing in step_cells:
        volume.set(pos, state, source_id=source_id)
        placed.append(pos)
        if is_landing:
            landings.append(pos)
    for hpos in valid_handrails:
        volume.set(hpos, handrail_state, source_id=source_id)
        placed.append(hpos)

    clearances = (
        (
            ClearanceReservation(
                owner_id=source_id,
                kind="spiral_stair_headroom",
                bounds=AABB.from_points(carved),
            ),
        )
        if carved
        else ()
    )
    return PrimitiveResult(
        source_id=source_id,
        placed_cells=tuple(placed),
        carved_cells=tuple(carved),
        clearances=clearances,
        landing_cells=tuple(landings),
        end_pos=end_pos,
    )


def expand_large_building_part(
    volume: Volume,
    part: NormalizedPart,
    frame: LocalFrame,
    size: tuple[int, int],
    *,
    u0: int = 0,
    v0: int = 0,
    w0: int = 0,
    roles_override: Mapping[str, str] | None = None,
) -> list[ClearanceReservation]:
    """``data/parts/large_building.json`` の大型建築・和風・内装部品を専用プリミティブで展開する。"""
    roles = dict(part.roles)
    if roles_override:
        roles.update(roles_override)
    sid = part.source_id
    width, height = size

    def _put(u: int, v: int, w: int, state: BlockState) -> Vec3:
        pos = frame.to_world(u, v, w)
        volume.set(pos, frame.transform_state(state), source_id=sid)
        return pos

    ptype = part.part_type

    if ptype == "opening.arch_window":
        arch_type = str(part.props.get("archType", "semicircular"))
        smooth_intrados = bool(part.props.get("smoothIntrados", True))
        arch_block = resolve_role_block(roles, "arch_stone", "minecraft:stone_bricks")
        glazing = _make_glazing_state(roles)
        normal = frame.host if frame.host in HORIZONTAL else "south"
        origin = frame.to_world(u0 + 1, v0, w0)
        inner_span = max(3, width - 2)
        inner_h = max(2, height - 1)
        # 壁内 w0 はフルブロックリング＋全面ガラスで気密 (ENVELOPE_GAP=0) を確保
        res = generate_arch(
            volume,
            origin,
            span=inner_span,
            height=inner_h,
            thickness=1,
            arch_type=arch_type,
            normal=normal,
            block=arch_block,
            source_id=sid,
            carve_opening=True,
            smooth_intrados=False,
        )
        for pos in res.carved_cells:
            volume.set(pos, frame.transform_state(glazing), source_id=sid)

        # 外周 w0+1 に平滑アーチ額縁（逆さ階段内周・要石・起拱受け）と突出窓台を重ねる
        if smooth_intrados:
            keystone = (
                resolve_role_block(roles, "keystone", "minecraft:chiseled_stone_bricks")
                if "keystone" in roles
                else None
            )
            impost = (
                resolve_role_block(roles, "impost", "minecraft:polished_andesite")
                if "impost" in roles
                else None
            )
            stair_block = (
                resolve_role_block(roles, "trim_stairs", "minecraft:stone_brick_stairs")
                if "trim_stairs" in roles
                else None
            )
            origin_front = frame.to_world(u0 + 1, v0, w0 + 1)
            generate_arch(
                volume,
                origin_front,
                span=inner_span,
                height=inner_h,
                thickness=1,
                arch_type=arch_type,
                normal=normal,
                block=arch_block,
                source_id=sid,
                carve_opening=False,
                smooth_intrados=True,
                stair_block=stair_block,
                keystone_block=keystone,
                impost_block=impost,
            )

        sill_slab = _resolve_derived_slab(
            roles, "window_sill_slab", "arch_stone", "minecraft:stone_brick_slab", slab_type="top",
        )
        for u in range(u0, u0 + width):
            sill_pos = frame.to_world(u, v0 - 1, w0 + 1)
            if _is_empty_cell(volume, sill_pos):
                _put(u, v0 - 1, w0 + 1, sill_slab)

        clear_w = w0 + 2 if smooth_intrados else w0 + 1
        return [
            ClearanceReservation(
                owner_id=sid,
                kind="daylight",
                bounds=frame.to_world_aabb(
                    (u0 + 1, u0 + inner_span),
                    (v0, v0 + inner_h - 1),
                    (clear_w, clear_w),
                ),
            )
        ]

    if ptype == "opening.portico_entry":
        pillar_ref = resolve_role_block(roles, "pillar", "minecraft:stone_bricks")
        foundation = resolve_role_block(roles, "foundation", roles.get("column_base", "minecraft:stone_bricks"))
        col_base = resolve_role_block(roles, "column_base", foundation.id)
        if "portico_post" in roles:
            post = resolve_role_block(roles, "portico_post", "minecraft:stone_brick_wall")
        elif _is_wood_block(pillar_ref.id):
            post = BlockState.of(_derive_variant_id(pillar_ref.id, "fence", "minecraft:oak_fence"))
        else:
            post = BlockState.of(_derive_variant_id(pillar_ref.id, "wall", "minecraft:stone_brick_wall"))
        capital = resolve_role_block(
            roles, "capital_stairs", roles.get("trim_stairs", "minecraft:stone_brick_stairs"),
            facing="north", half="top", shape="straight",
        )
        roof_slab = resolve_role_block(roles, "portico_slab", "minecraft:stone_brick_slab", type="bottom")
        eave_left = resolve_role_block(
            roles, "trim_stairs", "minecraft:stone_brick_stairs",
            facing="east", half="bottom", shape="straight",
        )
        eave_right = resolve_role_block(
            roles, "trim_stairs", "minecraft:stone_brick_stairs",
            facing="west", half="bottom", shape="straight",
        )
        lintel = resolve_role_block(
            roles, "trim_stairs", "minecraft:stone_brick_stairs",
            facing="north", half="top", shape="straight",
        )
        door_lo = resolve_role_block(roles, "door", "minecraft:oak_door", facing="north", half="lower", hinge="left", open="false")
        door_hi = resolve_role_block(roles, "door", "minecraft:oak_door", facing="north", half="upper", hinge="left", open="false")

        mid = u0 + width // 2
        _put(mid, v0, w0, door_lo)
        _put(mid, v0 + 1, w0, door_hi)
        _put(mid, v0 + 2, w0, lintel)

        # 奥行 w0+1..w0+2 のポーチ石床接地（v0-1）
        for u in range(u0, u0 + width):
            _put(u, v0 - 1, w0 + 1, foundation)
            _put(u, v0 - 1, w0 + 2, foundation)

        # 前縁 w0+2 の両端にのみ細身3段柱（礎石 -> 細身ポスト -> 逆さ階段柱頭）を配置し w0+1 側面を開放
        for u_side in (u0, u0 + width - 1):
            _put(u_side, v0, w0 + 2, col_base)
            for v in range(v0 + 1, v0 + height - 1):
                _put(u_side, v, w0 + 2, post)
            _put(u_side, v0 + height - 1, w0 + 2, capital)

        # 切妻ペディメント庇 (w0+1..w0+2, v0+height)
        for dw in (1, 2):
            for u in range(u0, u0 + width):
                if u == u0:
                    _put(u, v0 + height, w0 + dw, eave_left)
                elif u == u0 + width - 1:
                    _put(u, v0 + height, w0 + dw, eave_right)
                else:
                    _put(u, v0 + height, w0 + dw, roof_slab)

        # height >= 4 時は天井裏 (mid, v0+height-1, w0+1) に吊りランタン
        if height >= 4:
            lantern = resolve_role_block(roles, "lantern", "minecraft:lantern", hanging="true")
            _put(mid, v0 + height - 1, w0 + 1, lantern)

        return [
            ClearanceReservation(
                owner_id=sid,
                kind="portico_passage",
                bounds=frame.to_world_aabb((mid, mid), (v0, v0 + 1), (w0 + 1, w0 + 2)),
            )
        ]

    if ptype == "opening.engawa_bay":
        deck = resolve_role_block(roles, "engawa_deck", "minecraft:spruce_planks")
        rail = resolve_role_block(roles, "engawa_rail", "minecraft:spruce_fence")
        shoji = resolve_role_block(roles, "shoji", "minecraft:white_stained_glass_pane")
        for u in range(u0, u0 + width):
            _put(u, v0 - 1, w0 + 1, deck)
            _put(u, v0 - 1, w0 + 2, deck)
            _put(u, v0, w0 + 2, rail)
            for v in range(v0, v0 + max(2, height - 1)):
                _put(u, v, w0, shoji)
        return [
            ClearanceReservation(
                owner_id=sid,
                kind="engawa_walkway",
                bounds=frame.to_world_aabb((u0, u0 + width - 1), (v0, v0 + 1), (w0 + 1, w0 + 1)),
            )
        ]

    if ptype == "joint.column_base":
        corner_slab = _resolve_derived_slab(
            roles, "column_base_slab", "column_base", "minecraft:stone_brick_slab", slab_type="bottom",
        )
        plinth = resolve_role_block(roles, "column_base", "minecraft:polished_andesite")
        for u in range(u0, u0 + width):
            _place_around_column(
                volume,
                frame,
                u,
                v0,
                w0,
                roles,
                "capital_stairs",
                "minecraft:stone_brick_stairs",
                is_base=True,
                source_id=sid,
                corner_slab=corner_slab,
            )
            under_front = frame.to_world(u, v0 - 1, w0 + 1)
            if _is_empty_cell(volume, under_front):
                _put(u, v0 - 1, w0 + 1, plinth)
        return []

    if ptype == "joint.knee_brace":
        brace = resolve_role_block(
            roles, "brace_stairs", "minecraft:spruce_stairs",
            facing="north", half="top", shape="straight",
        )
        if "knee_brace_post" in roles:
            post = resolve_role_block(roles, "knee_brace_post", "minecraft:spruce_fence")
        elif _is_wood_block(brace.id):
            post = BlockState.of(_derive_variant_id(brace.id, "fence", "minecraft:spruce_fence"))
        else:
            post = BlockState.of(_derive_variant_id(brace.id, "wall", "minecraft:stone_brick_wall"))
        top_slab = _resolve_derived_slab(
            roles, "rafter_slab", "brace_stairs", "minecraft:spruce_slab", slab_type="top",
        )
        for u in range(u0, u0 + width):
            # 垂直受け材 (v0-1, w0+1)
            if _is_empty_cell(volume, frame.to_world(u, v0 - 1, w0 + 1)):
                _put(u, v0 - 1, w0 + 1, post)
            # 斜め方杖 (v0, w0+1)
            _put(u, v0, w0 + 1, brace)
            # 上段受けスラブ: 軒裏 (v0+1, w0+1) がソリッドなら先端 (v0+1, w0+2)、空きなら直上 (v0+1, w0+1) へ面接触配置
            if _is_solid_cell(volume, frame.to_world(u, v0 + 1, w0 + 1)):
                if _is_empty_cell(volume, frame.to_world(u, v0 + 1, w0 + 2)):
                    _put(u, v0 + 1, w0 + 2, top_slab)
            else:
                _put(u, v0 + 1, w0 + 1, top_slab)
        return []

    if ptype == "eave.rafter_tails":
        rafter_stair = resolve_role_block(
            roles, "roof_backing", "minecraft:spruce_stairs",
            facing="north", half="top", shape="straight",
        )
        rafter_slab = resolve_role_block(roles, "rafter_slab", "minecraft:spruce_slab", type="top")
        for idx, u in enumerate(range(u0, u0 + width)):
            if idx % 2 == 0:
                _put(u, v0, w0 + 1, rafter_stair)
                _put(u, v0, w0 + 2, rafter_slab)
            else:
                _put(u, v0, w0 + 1, rafter_slab)
        return []

    if ptype == "trim.belt_course_mitered":
        belt = resolve_role_block(roles, "belt_stairs", "minecraft:stone_brick_stairs", facing="north", half="top", shape="straight")
        for u in range(u0, u0 + width):
            _put(u, v0, w0 + 1, belt)
        return []

    if ptype == "prop.bookshelf_wall":
        shelf = resolve_role_block(roles, "bookshelf", "minecraft:bookshelf")
        pilaster = resolve_role_block(roles, "pillar", "minecraft:spruce_log")
        if pilaster.id.endswith("_log") or pilaster.id.endswith("_wood"):
            pilaster = pilaster.with_defaults({"axis": "y"})
        cornice_stair = resolve_role_block(
            roles, "trim_stairs", "minecraft:spruce_stairs",
            facing="north", half="top", shape="straight",
        )
        cornice_slab = _resolve_derived_slab(
            roles, "table_top", "trim_stairs", "minecraft:spruce_slab", slab_type="bottom",
        )
        baseboard = _resolve_derived_slab(
            roles, "table_top", "trim_stairs", "minecraft:spruce_slab", slab_type="bottom",
        )

        if frame.host in HORIZONTAL:
            for u in range(u0, u0 + width):
                is_edge = width >= 3 and u in (u0, u0 + width - 1)
                for v in range(v0, v0 + height):
                    _put(u, v, w0, pilaster if is_edge else shelf)
                # 上冠コーニス (v0 + height が空きのとき)
                if _is_empty_cell(volume, frame.to_world(u, v0 + height, w0)):
                    _put(u, v0 + height, w0, cornice_stair if is_edge else cornice_slab)
                # 下部巾木トリム (v0, w0+1 が空きのとき)
                if _is_empty_cell(volume, frame.to_world(u, v0, w0 + 1)):
                    _put(u, v0, w0 + 1, baseboard)
        else:
            # floor ホスト時: w0 に本棚＋両端ピラスター、w0+1 に上冠スラブ
            for u in range(u0, u0 + width):
                is_edge = width >= 3 and u in (u0, u0 + width - 1)
                for v in range(v0, v0 + height):
                    _put(u, v, w0, pilaster if is_edge else shelf)
                    if _is_empty_cell(volume, frame.to_world(u, v, w0 + 1)):
                        _put(u, v, w0 + 1, cornice_slab)
        return []

    if ptype == "prop.dining_table_set":
        table_slab = resolve_role_block(roles, "table_top", "minecraft:spruce_slab", type="double")
        leg = resolve_role_block(roles, "table_leg", "minecraft:spruce_fence")
        cap = resolve_role_block(
            roles, "shutter", "minecraft:spruce_trapdoor",
            facing="south", half="bottom", open="false",
        )
        # floor フレーム (facing="south" 基準): v 軸は北 (-Z)、w 軸は上 (+Y)
        # v_table の北側 (v_table + 1) の椅子は背もたれ北 (facing="north") でテーブル向き
        # v_table の南側 (v_table - 1) の椅子は背もたれ南 (facing="south") でテーブル向き
        chair_north_side = resolve_role_block(
            roles, "chair_stairs", "minecraft:oak_stairs",
            facing="north", half="bottom", shape="straight",
        )
        chair_south_side = resolve_role_block(
            roles, "chair_stairs", "minecraft:oak_stairs",
            facing="south", half="bottom", shape="straight",
        )

        depth = height
        v_table = v0 + 1 if depth >= 3 else v0

        # 全幅連続天板: 両端に脚 (w0) + 脚上フラット天板キャップ (w0+1)、中間に上付きスラブ (w0)
        for u in range(u0, u0 + width):
            if u in (u0, u0 + width - 1):
                _put(u, v_table, w0, leg)
                _put(u, v_table, w0 + 1, cap)
            else:
                _put(u, v_table, w0, table_slab)

        # 椅子は必ず床上 w0 のテーブル側面へテーブル向きで配置
        chair_us = (
            list(range(u0 + 1, u0 + width - 1))
            if width >= 3
            else [u0 + width // 2]
        )
        if depth >= 3:
            for u in chair_us:
                _put(u, v0, w0, chair_south_side)
                _put(u, v0 + 2, w0, chair_north_side)
        elif depth == 2:
            for u in chair_us:
                _put(u, v0 + 1, w0, chair_north_side)
        return []

    if ptype == "prop.wall_lantern":
        bracket = resolve_role_block(roles, "lantern_bracket", "minecraft:oak_fence")
        lantern = resolve_role_block(roles, "lantern", "minecraft:lantern", hanging="true")
        _put(u0, v0 + 1, w0 + 1, bracket)
        _put(u0, v0, w0 + 1, lantern)
        return []

    if ptype == "prop.planter_box":
        soil = resolve_role_block(roles, "planter_soil", "minecraft:dirt")
        trim = resolve_role_block(roles, "planter_trim", "minecraft:spruce_trapdoor", facing="south", half="bottom", open="true")
        plant = resolve_role_block(roles, "planter_plant", "minecraft:oak_leaves", persistent="true")
        for u in range(u0, u0 + width):
            _put(u, v0, w0 + 1, soil)
            _put(u, v0, w0 + 2, trim)
            _put(u, v0 + 1, w0 + 1, plant)
        return []

    if ptype == "prop.lantern_chandelier":
        chain = resolve_role_block(roles, "chandelier_chain", "minecraft:iron_bars")
        arm = resolve_role_block(roles, "chandelier_arm", "minecraft:spruce_fence")
        lantern = resolve_role_block(roles, "lantern", "minecraft:lantern", hanging="true")
        _put(u0, v0, w0, chain)
        _put(u0, v0, w0 + 1, arm)
        _put(u0, v0, w0 + 2, lantern)
        if width >= 3:
            _put(u0 - 1, v0, w0 + 1, arm)
            _put(u0 + 1, v0, w0 + 1, arm)
            _put(u0 - 1, v0, w0 + 2, lantern)
            _put(u0 + 1, v0, w0 + 2, lantern)
        return []

    raise WorldForgeError(f"未対応の大型建築部品タイプです: {ptype!r}")
