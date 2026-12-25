"""2D 距離場（Distance Field / Roof Height Envelope）による決定論的複合屋根ソルバ。

多翼建築（L字・T字・十字/U字）の寄棟（``hip``）・多翼切妻（``gable_multi``）、
入母屋（``irimoya`` / 半寄棟）、および屋根斜面へ直交突出するドーマー（``dormer``）を
2D 高さ場から決定論的に生成する。

全斜面・谷樋・隅棟・軒オーバーハング下面へ逆さ階段またはフルブロック裏打ちを自動配置し、
偶数幅ウイングの 2 列対向階段＋2 列棟冠を維持したうえで ``AutoStateLinker`` による
コーナー階段（``inner_*`` / ``outer_*``）接続を行う。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from worldforge.contracts.types import OPPOSITE_FACE
from worldforge.ir.auto_state import AutoStateLinker, AutoStateResult
from worldforge.ir.parts import resolve_role_block
from worldforge.ir.schema import (
    ClearanceReservation,
    RidgeStyle,
    RoofPitch,
    RoofProfile,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes

RoofKind = Literal["hip", "gable_multi", "irimoya", "dormer"]
AxisKind = Literal["x", "z"]
CardinalFace = Literal["north", "south", "east", "west"]
RiseKind = Literal["stair", "bottom_slab", "top_slab", "double_step"]

_AIR = BlockState.parse("minecraft:air")

_CARDINAL_OFFSETS: tuple[tuple[CardinalFace, int, int], ...] = (
    ("north", 0, -1),
    ("south", 0, 1),
    ("west", -1, 0),
    ("east", 1, 0),
)

_DIAGONAL_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
)

_ALL_8_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, -1),
    (0, 1),
    (-1, 0),
    (1, 0),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
)

_DEFAULT_ROLES: dict[str, str] = {
    "gable_wall": "minecraft:oak_planks",
    "roof_stairs": "minecraft:spruce_stairs",
    "roof_backing": "minecraft:spruce_stairs",
    "roof_backing_full": "minecraft:spruce_planks",
    "roof_valley_backing": "minecraft:spruce_planks",
    "roof_ridge_beam": "minecraft:oak_log",
    "roof_ridge_cap": "minecraft:spruce_slab",
    "dormer_wall": "minecraft:oak_planks",
    "glazing": "minecraft:glass_pane",
}


@dataclass(frozen=True, slots=True)
class RoofWing:
    """複合屋根を構成する単一矩形ウイング（壁フットプリント基準）。"""

    x0: int
    z0: int
    width: int
    depth: int
    axis: AxisKind | None = None
    overhang: int | None = None
    wing_id: str = ""
    pitch: RoofPitch | None = None

    def __post_init__(self) -> None:
        if self.width < 3 or self.depth < 3:
            raise WorldForgeError(
                f"RoofWing の幅・奥行は 3 以上である必要があります: width={self.width}, depth={self.depth}"
            )
        if self.axis is not None and self.axis not in ("x", "z"):
            raise WorldForgeError(f"RoofWing.axis は 'x' または 'z' である必要があります: {self.axis!r}")
        if self.overhang is not None and self.overhang < 0:
            raise WorldForgeError(f"RoofWing.overhang は 0 以上である必要があります: {self.overhang}")
        if self.pitch is not None and self.pitch not in ("standard", "steep", "shallow"):
            raise WorldForgeError(
                f"RoofWing.pitch は 'standard' / 'steep' / 'shallow' である必要があります: {self.pitch!r}"
            )

    @property
    def x1(self) -> int:
        return self.x0 + self.width - 1

    @property
    def z1(self) -> int:
        return self.z0 + self.depth - 1

    def resolved_axis(self, default_axis: AxisKind = "x") -> AxisKind:
        if self.axis is not None:
            return self.axis
        if self.width > self.depth:
            return "x"
        if self.depth > self.width:
            return "z"
        return default_axis

    def resolved_overhang(self, default_overhang: int) -> int:
        return default_overhang if self.overhang is None else self.overhang

    def resolved_pitch(self, default_pitch: RoofPitch = "standard") -> RoofPitch:
        return default_pitch if self.pitch is None else self.pitch


@dataclass(frozen=True, slots=True)
class DormerSpec:
    """屋根斜面へ直交突出する切妻ドーマーの仕様。"""

    face: CardinalFace
    center_u: int
    width: int = 3
    window_height: int = 2
    front_coord: int | None = None
    base_y: int | None = None
    overhang: int = 1
    dormer_id: str = "dormer_1"

    def __post_init__(self) -> None:
        if self.face not in ("north", "south", "east", "west"):
            raise WorldForgeError(f"DormerSpec.face が不正です: {self.face!r}")
        if self.width < 3:
            raise WorldForgeError(f"DormerSpec.width は 3 以上である必要があります: {self.width}")
        if self.window_height < 1:
            raise WorldForgeError(
                f"DormerSpec.window_height は 1 以上である必要があります: {self.window_height}"
            )
        if self.overhang < 0:
            raise WorldForgeError(f"DormerSpec.overhang は 0 以上である必要があります: {self.overhang}")


@dataclass(frozen=True, slots=True)
class CompoundRoofSpec:
    """2D 距離場複合屋根ソルバの入力仕様。"""

    roof_type: RoofKind
    wings: tuple[RoofWing, ...]
    base_y: int
    overhang: int = 1
    backing: bool = True
    axis: AxisKind = "x"
    irimoya_hip_height: int | None = None
    dormers: tuple[DormerSpec, ...] = ()
    roles: Mapping[str, str] = field(default_factory=lambda: dict(_DEFAULT_ROLES))
    source_id: str = "roof"
    pitch: RoofPitch = "standard"
    profile: RoofProfile = "linear"
    ridge_style: RidgeStyle = "auto"

    def __post_init__(self) -> None:
        if self.roof_type not in ("hip", "gable_multi", "irimoya", "dormer"):
            raise WorldForgeError(f"未対応の roof_type です: {self.roof_type!r}")
        if not self.wings:
            raise WorldForgeError("CompoundRoofSpec.wings は 1 つ以上必要です")
        if self.overhang < 0:
            raise WorldForgeError(f"overhang は 0 以上である必要があります: {self.overhang}")
        if self.axis not in ("x", "z"):
            raise WorldForgeError(f"axis は 'x' または 'z' である必要があります: {self.axis!r}")
        if self.irimoya_hip_height is not None and self.irimoya_hip_height < 1:
            raise WorldForgeError(
                f"irimoya_hip_height は 1 以上である必要があります: {self.irimoya_hip_height}"
            )
        if not self.source_id:
            raise WorldForgeError("source_id は空でない文字列である必要があります")
        if self.pitch not in ("standard", "steep", "shallow"):
            raise WorldForgeError(
                f"pitch は 'standard' / 'steep' / 'shallow' である必要があります: {self.pitch!r}"
            )
        if self.profile not in ("linear", "curved"):
            raise WorldForgeError(
                f"profile は 'linear' / 'curved' である必要があります: {self.profile!r}"
            )
        if self.ridge_style not in ("auto", "beam_and_cap", "compact_slab"):
            raise WorldForgeError(
                f"ridge_style は 'auto' / 'beam_and_cap' / 'compact_slab' である必要があります: {self.ridge_style!r}"
            )


_WOOD_ROOF_STEMS: frozenset[str] = frozenset({
    "oak",
    "spruce",
    "birch",
    "jungle",
    "acacia",
    "dark_oak",
    "mangrove",
    "cherry",
    "bamboo",
    "crimson",
    "warped",
})


def resolve_roof_surface_full(
    roles: Mapping[str, str],
    fallback: BlockState,
) -> BlockState:
    """外面露出する屋根フルブロック（double_step 下段・top_slab）を屋根表面素材から解決する。

    明示ロール ``roof_surface_full`` を最優先し、未指定時は ``roof_stairs`` から同素材フルブロックを
    導出する（例: ``deepslate_tile_stairs`` → ``deepslate_tiles``、``spruce_stairs`` → ``spruce_planks``、
    ``waxed_cut_copper_stairs`` → ``waxed_cut_copper``）。導出不能時のみ ``fallback`` へ退避する。
    """
    if "roof_surface_full" in roles:
        return resolve_role_block(roles, "roof_surface_full", fallback.id)

    stairs_state = resolve_role_block(roles, "roof_stairs", "minecraft:spruce_stairs")
    stairs_id = stairs_state.id
    raw_name = stairs_id.split(":", 1)[1] if ":" in stairs_id else stairs_id
    if not raw_name.endswith("_stairs"):
        return fallback

    stem = raw_name[: -len("_stairs")]
    from worldforge.ir.shaders import derive_shape_variant_id

    for cand in (
        f"minecraft:{stem}_planks",
        f"minecraft:{stem}s",
        f"minecraft:{stem}",
        f"minecraft:{stem}_block",
    ):
        if derive_shape_variant_id(cand, "full") is not None:
            return BlockState.of(cand)

    if stem in _WOOD_ROOF_STEMS:
        return BlockState.of(f"minecraft:{stem}_planks")
    if stem == "brick" or stem.endswith(("_brick", "_tile")):
        return BlockState.of(f"minecraft:{stem}s")
    if stem.endswith(
        (
            "_copper",
            "stone",
            "andesite",
            "diorite",
            "granite",
            "deepslate",
            "blackstone",
            "prismarine",
            "sandstone",
            "tuff",
            "mud",
        )
    ):
        return BlockState.of(f"minecraft:{stem}")
    return fallback


def eval_roof_rise(
    step_from_eave: int,
    total_steps: int,
    pitch: RoofPitch = "standard",
    profile: RoofProfile = "linear",
) -> tuple[int, RiseKind]:
    """軒先からのステップ数に応じた屋根上昇量と段種別を返す。

    戻り値 ``(y_offset, rise_kind)`` は単調非減少で、隣接ステップ間で気密・面接触を維持する。
    """
    if pitch not in ("standard", "steep", "shallow"):
        raise WorldForgeError(
            f"pitch は 'standard' / 'steep' / 'shallow' である必要があります: {pitch!r}"
        )
    if profile not in ("linear", "curved"):
        raise WorldForgeError(
            f"profile は 'linear' / 'curved' である必要があります: {profile!r}"
        )
    step = max(0, int(step_from_eave))
    total = max(1, int(total_steps))

    if profile == "linear":
        if pitch == "standard":
            return step, "stair"
        if pitch == "steep":
            return step * 2, "double_step"
        return step // 2, ("bottom_slab" if (step % 2 == 0) else "top_slab")

    # profile == "curved": 軒先スラブ緩勾配 -> 中腹 1:1 -> 棟際急勾配の和風反り屋根
    if step == 0:
        return 0, "bottom_slab"
    if step == 1:
        return 0, "top_slab"

    if pitch == "shallow":
        steep_start = total
    elif pitch == "steep":
        steep_start = total if total <= 2 else max(2, total // 2)
    else:
        steep_start = total if total <= 3 else max(2, total - max(1, total // 3))

    y = 0
    prev_kind: RiseKind = "top_slab"
    for i in range(2, step + 1):
        y += 2 if prev_kind == "double_step" else 1
        prev_kind = "double_step" if i >= steep_start else "stair"
    return y, prev_kind


@dataclass(frozen=True, slots=True)
class CompoundRoofResult:
    """複合屋根ソルバの展開結果サマリ。"""

    roof_type: RoofKind
    envelope_heights: Mapping[tuple[int, int], int]
    footprint_mask: frozenset[tuple[int, int]]
    wall_footprint_mask: frozenset[tuple[int, int]]
    ridge_cells: tuple[Vec3, ...]
    valley_cells: tuple[Vec3, ...]
    hip_cells: tuple[Vec3, ...]
    clearances: tuple[ClearanceReservation, ...]
    auto_state_result: AutoStateResult | None
    bounds: AABB | None


def wing_footprint(wings: Sequence[RoofWing]) -> set[tuple[int, int]]:
    """軒の張り出しを除いた全翼の占有範囲をワールド座標で返す。"""
    return {
        (x, z) for w in wings
        for x in range(w.x0, w.x1 + 1)
        for z in range(w.z0, w.z1 + 1)
    }


def _build_masks(
    wings: Sequence[RoofWing],
    default_overhang: int,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    wall_mask = wing_footprint(wings)
    roof_mask: set[tuple[int, int]] = set()
    for w in wings:
        oh = w.resolved_overhang(default_overhang)
        for x in range(w.x0 - oh, w.x1 + oh + 1):
            for z in range(w.z0 - oh, w.z1 + oh + 1):
                roof_mask.add((x, z))
    return wall_mask, roof_mask


def compute_chebyshev_distance_field(
    roof_mask: set[tuple[int, int]],
) -> dict[tuple[int, int], int]:
    """2D マスクの外縁からの 8 近傍チェビシェフ（L∞）距離場 ``d >= 0`` を決定論的に算出する。"""
    if not roof_mask:
        return {}
    dist: dict[tuple[int, int], int] = {}
    queue: deque[tuple[int, int]] = deque()

    for cell in sorted(roof_mask):
        cx, cz = cell
        if any((cx + dx, cz + dz) not in roof_mask for dx, dz in _ALL_8_OFFSETS):
            dist[cell] = 0
            queue.append(cell)

    while queue:
        cx, cz = queue.popleft()
        cur_d = dist[(cx, cz)]
        for dx, dz in _ALL_8_OFFSETS:
            nb = (cx + dx, cz + dz)
            if nb in roof_mask and nb not in dist:
                dist[nb] = cur_d + 1
                queue.append(nb)

    return dist


def _wing_extended_bounds(
    wing_idx: int,
    wings: Sequence[RoofWing],
    default_overhang: int,
    default_axis: AxisKind,
) -> tuple[int, int, int, int]:
    """他ウイングに突き当たる妻端を相手ウイングの中心線まで延長した屋根領域を返す。"""
    w = wings[wing_idx]
    oh = w.resolved_overhang(default_overhang)
    axis = w.resolved_axis(default_axis)
    rx0, rx1 = w.x0 - oh, w.x1 + oh
    rz0, rz1 = w.z0 - oh, w.z1 + oh

    for j, other in enumerate(wings):
        if j == wing_idx:
            continue
        o_oh = other.resolved_overhang(default_overhang)
        ox0, ox1 = other.x0 - o_oh, other.x1 + o_oh
        oz0, oz1 = other.z0 - o_oh, other.z1 + o_oh

        if axis == "x":
            # Z 方向で重なる相手ウイングへ X 端が隣接・交差している場合、相手 X 中心まで延長
            if not (w.z1 < other.z0 - 1 or w.z0 > other.z1 + 1):
                o_mid_x = (other.x0 + other.x1) // 2
                if w.x0 <= other.x1 + 1 and w.x1 > other.x1:
                    rx0 = min(rx0, max(ox0, o_mid_x))
                if w.x1 >= other.x0 - 1 and w.x0 < other.x0:
                    rx1 = max(rx1, min(ox1, o_mid_x))
        else:
            # X 方向で重なる相手ウイングへ Z 端が隣接・交差している場合、相手 Z 中心まで延長
            if not (w.x1 < other.x0 - 1 or w.x0 > other.x1 + 1):
                o_mid_z = (other.z0 + other.z1) // 2
                if w.z0 <= other.z1 + 1 and w.z1 > other.z1:
                    rz0 = min(rz0, max(oz0, o_mid_z))
                if w.z1 >= other.z0 - 1 and w.z0 < other.z0:
                    rz1 = max(rz1, min(oz1, o_mid_z))

    return rx0, rx1, rz0, rz1


def compute_gable_multi_envelope(
    wings: Sequence[RoofWing],
    roof_mask: set[tuple[int, int]],
    default_overhang: int,
    default_axis: AxisKind,
) -> dict[tuple[int, int], int]:
    """各ウイングの切妻屋根面エンベロープを ``max`` 合成した 2D 高さ場を算出する。"""
    heights: dict[tuple[int, int], int] = {}
    for idx, w in enumerate(wings):
        oh = w.resolved_overhang(default_overhang)
        axis = w.resolved_axis(default_axis)
        rx0, rx1, rz0, rz1 = _wing_extended_bounds(idx, wings, default_overhang, default_axis)
        s_lo = (w.z0 - oh) if axis == "x" else (w.x0 - oh)
        s_hi = (w.z1 + oh) if axis == "x" else (w.x1 + oh)

        for x in range(rx0, rx1 + 1):
            for z in range(rz0, rz1 + 1):
                if (x, z) not in roof_mask:
                    continue
                s = z if axis == "x" else x
                h = min(s - s_lo, s_hi - s)
                if h < 0:
                    continue
                prev = heights.get((x, z))
                if prev is None or h > prev:
                    heights[(x, z)] = h
    return heights


def compute_irimoya_envelope(
    wings: Sequence[RoofWing],
    roof_mask: set[tuple[int, int]],
    default_overhang: int,
    default_axis: AxisKind,
    hip_height: int | None,
) -> dict[tuple[int, int], int]:
    """下部を寄棟（L∞ 距離場）、切替高さ以降を主軸切妻とする入母屋 2D 高さ場を算出する。"""
    hip_field = compute_chebyshev_distance_field(roof_mask)
    if not hip_field:
        return {}
    gable_field = compute_gable_multi_envelope(wings, roof_mask, default_overhang, default_axis)
    max_gable = max(gable_field.values(), default=0)

    if hip_height is None:
        cut = max(2, min(max_gable - 1, max(hip_field.values(), default=2) // 2 + 1))
    else:
        cut = min(hip_height, max(1, max_gable))

    xs = [p[0] for p in roof_mask]
    zs = [p[1] for p in roof_mask]
    min_x, max_x = min(xs), max(xs)
    min_z, max_z = min(zs), max(zs)

    heights: dict[tuple[int, int], int] = {}
    for cell in roof_mask:
        x, z = cell
        d_gable_end = (
            min(x - min_x, max_x - x) if default_axis == "x" else min(z - min_z, max_z - z)
        )
        if d_gable_end < cut:
            heights[cell] = hip_field[cell]
        else:
            heights[cell] = gable_field[cell]
    return heights


def _classify_and_orient_cell(
    x: int,
    z: int,
    heights: Mapping[tuple[int, int], int],
) -> tuple[str, CardinalFace | None, bool]:
    """高さ場の局所勾配からセル種別・階段向き・棟冠有無を決定論的に返す。

    戻り値: ``(kind, facing, needs_ridge_cap)``
    - ``kind``: ``"ridge_beam"`` | ``"ridge_stair"`` | ``"valley"`` | ``"hip"`` | ``"slope"`` | ``"flat"``
    """
    h = heights[(x, z)]
    nbr_h: dict[CardinalFace, int] = {}
    up_dirs: list[CardinalFace] = []
    down_dirs: list[CardinalFace] = []
    eq_dirs: list[CardinalFace] = []

    for face, dx, dz in _CARDINAL_OFFSETS:
        nh = heights.get((x + dx, z + dz), -1)
        nbr_h[face] = nh
        if nh > h:
            up_dirs.append(face)
        elif nh < h:
            down_dirs.append(face)
        else:
            eq_dirs.append(face)

    has_higher_diag = any(heights.get((x + dx, z + dz), -1) > h for dx, dz in _DIAGONAL_OFFSETS)

    # 1. 谷樋: 直交する 2 方向以上が高い
    if len(up_dirs) >= 2:
        return "valley", up_dirs[0], False

    # 2. 通常斜面: ちょうど 1 方向が高い
    if len(up_dirs) == 1:
        return "slope", up_dirs[0], False

    # 3. 局所極大または隅棟（up_dirs == []）
    # 反対向きの 2 方向がともに低い → 奇数幅の 1 列棟木（または単一点頂点）
    ns_both_down = nbr_h["north"] < h and nbr_h["south"] < h
    ew_both_down = nbr_h["west"] < h and nbr_h["east"] < h
    if ns_both_down or ew_both_down:
        return "ridge_beam", None, True

    # 直交する 2 方向が低い → 隅棟（外角）または偶数幅 2x2 頂点コーナー
    if len(down_dirs) == 2:
        facing = OPPOSITE_FACE[down_dirs[0]]  # type: ignore[assignment]
        if has_higher_diag:
            return "hip", facing, False
        return "ridge_stair", facing, True

    # 1 方向だけ低く反対側が同高 → 偶数幅 2 列対向階段の棟（または入母屋破風端の階段）
    if len(down_dirs) == 1:
        low_dir = down_dirs[0]
        facing = OPPOSITE_FACE[low_dir]  # type: ignore[assignment]
        if has_higher_diag:
            return "slope", facing, False
        return "ridge_stair", facing, True

    # 4 方向すべて同高（まれな平坦内陸セル）
    return "flat", None, False


def _set_cell(
    volume: BlockVolume,
    pos: Vec3,
    state: BlockState,
    *,
    source_id: str,
    role: str,
    element: str,
    face: str | None = None,
) -> None:
    volume.set(
        pos,
        state,
        CellAttributes(
            role=role,
            element=element,
            face=face,
            source=source_id,
            operation="compile_compound_roof",
        ),
        source_id=source_id,
    )


def _dormer_geometry(
    dormer: DormerSpec,
    wall_mask: set[tuple[int, int]],
    base_heights: Mapping[tuple[int, int], int],
    roof_base_y: int,
) -> tuple[int, int, int, int, int, int, int]:
    """ドーマーの前面位置・奥行範囲・横幅範囲・窓台高さ・棟高さを決定論的に解決する。

    戻り値: ``(u_lo, u_hi, w_front, w_back, win_y_lo, win_y_hi, dormer_ridge_y)``
    - ``face in ("north", "south")`` のとき ``u = x``, ``w = z``
    - ``face in ("east", "west")`` のとき ``u = z``, ``w = x``
    """
    u_lo = dormer.center_u - (dormer.width // 2)
    u_hi = u_lo + dormer.width - 1

    if dormer.face in ("north", "south"):
        wall_ws = [z for (x, z) in wall_mask if u_lo <= x <= u_hi]
        if not wall_ws:
            raise WorldForgeError(
                f"ドーマー {dormer.dormer_id!r} の範囲 x=[{u_lo}..{u_hi}] に建物壁が存在しません"
            )
        wall_edge = max(wall_ws) if dormer.face == "south" else min(wall_ws)
        inward_step = -1 if dormer.face == "south" else 1
    else:
        wall_ws = [x for (x, z) in wall_mask if u_lo <= z <= u_hi]
        if not wall_ws:
            raise WorldForgeError(
                f"ドーマー {dormer.dormer_id!r} の範囲 z=[{u_lo}..{u_hi}] に建物壁が存在しません"
            )
        wall_edge = max(wall_ws) if dormer.face == "east" else min(wall_ws)
        inward_step = -1 if dormer.face == "east" else 1

    w_front = dormer.front_coord if dormer.front_coord is not None else wall_edge

    # 前面位置のベース屋根高さを参照して窓台高さを決める
    def _base_h_at(u: int, w: int) -> int:
        coord = (u, w) if dormer.face in ("north", "south") else (w, u)
        return base_heights.get(coord, -1)

    front_h = _base_h_at(dormer.center_u, w_front)
    if front_h < 0:
        raise WorldForgeError(
            f"ドーマー {dormer.dormer_id!r} の前面座標 w={w_front} が屋根マスク外です"
        )

    win_h = dormer.window_height
    half_span = (dormer.width - 1) // 2 + dormer.overhang
    if dormer.base_y is not None:
        win_y_lo = dormer.base_y
        win_y_hi = win_y_lo + win_h - 1
        dormer_eave_y = win_y_hi + 1
        dormer_ridge_y = dormer_eave_y + half_span
    else:
        main_ridge_y = roof_base_y + max(base_heights.values(), default=0)
        win_y_lo = roof_base_y + front_h
        win_y_hi = win_y_lo + win_h - 1
        dormer_eave_y = win_y_hi + 1
        dormer_ridge_y = dormer_eave_y + half_span
        if dormer_ridge_y > main_ridge_y - 1:
            # まず窓台を外壁上端へ下げて主棟との主従関係を保つ
            win_y_lo = roof_base_y + max(0, front_h - 1)
            win_y_hi = win_y_lo + win_h - 1
            dormer_eave_y = win_y_hi + 1
            dormer_ridge_y = dormer_eave_y + half_span
        if dormer_ridge_y > main_ridge_y - 1:
            # なお超過する場合のみ窓高さを max(1, ...) へ調整
            excess = dormer_ridge_y - (main_ridge_y - 1)
            win_h = max(1, win_h - excess)
            win_y_hi = win_y_lo + win_h - 1
            dormer_eave_y = win_y_hi + 1
            dormer_ridge_y = dormer_eave_y + half_span

    # 内側へ進み、ベース屋根高さがドーマー棟高さに達する位置まで伸ばす
    w_back = w_front
    while True:
        w_back += inward_step
        bh = _base_h_at(dormer.center_u, w_back)
        if bh < 0:
            raise WorldForgeError(f"ドーマー {dormer.dormer_id!r} が母屋屋根面に接合しません")
        if roof_base_y + bh >= dormer_ridge_y:
            break

    return u_lo, u_hi, w_front, w_back, win_y_lo, win_y_hi, dormer_ridge_y


def _apply_dormer(
    volume: BlockVolume,
    spec: CompoundRoofSpec,
    dormer: DormerSpec,
    geometry: tuple[int, int, int, int, int, int, int],
    base_heights: Mapping[tuple[int, int], int],
    *,
    dormer_wall_block: BlockState,
    glazing_block: BlockState,
    dormer_trim_blocks: Mapping[CardinalFace, BlockState],
    stair_blocks: Mapping[CardinalFace, BlockState],
    back_stair_blocks: Mapping[CardinalFace, BlockState],
    backing_full_block: BlockState,
    ridge_beam_x: BlockState,
    ridge_beam_z: BlockState,
    ridge_cap_block: BlockState,
) -> tuple[list[Vec3], list[Vec3], list[ClearanceReservation]]:
    """屋根斜面へ直交突出する切妻ドーマー（屋根・谷接合・チーク壁・窓開口・内部 carve）を展開する。"""
    u_lo, u_hi, w_front, w_back, win_y_lo, win_y_hi, dormer_ridge_y = geometry
    oh = dormer.overhang
    dormer_eave_y = win_y_hi + 1
    is_ns = dormer.face in ("north", "south")
    outward_step = 1 if dormer.face in ("south", "east") else -1
    inward_step = -outward_step
    u_lo_dir: CardinalFace = "east" if is_ns else "south"
    u_hi_dir: CardinalFace = "west" if is_ns else "north"
    ridge_beam = ridge_beam_z if is_ns else ridge_beam_x

    def _to_vec(u: int, y: int, w: int) -> Vec3:
        return Vec3(u, y, w) if is_ns else Vec3(w, y, u)

    def _base_world_y(u: int, w: int) -> int:
        coord = (u, w) if is_ns else (w, u)
        bh = base_heights.get(coord)
        return (spec.base_y + bh) if bh is not None else (spec.base_y - 1)

    sid_prefix = f"{spec.source_id}.dormer.{dormer.dormer_id}"
    sid_wall = f"{sid_prefix}.wall"
    sid_window = f"{sid_prefix}.window"
    sid_roof = f"{sid_prefix}.roof"
    sid_valley = f"{sid_prefix}.valley"
    sid_backing = f"{sid_prefix}.backing"
    sid_ridge = f"{sid_prefix}.ridge"

    w_min_in = min(w_front, w_back)
    w_max_in = max(w_front, w_back)
    w_front_oh = w_front + outward_step * oh
    w_min_all = min(w_front_oh, w_back)
    w_max_all = max(w_front_oh, w_back)

    u_outer_lo = u_lo - oh
    u_outer_hi = u_hi + oh
    span_u = u_outer_hi - u_outer_lo + 1
    is_odd = (span_u % 2) == 1
    steps = (span_u - 1) // 2 if is_odd else span_u // 2

    def _dormer_roof_y(u: int) -> int:
        dist = min(u - u_outer_lo, u_outer_hi - u)
        return min(dormer_eave_y + dist, dormer_ridge_y)

    # 1. ドーマー内部（前面壁の内側〜ベース屋根交差部）および窓正面採光空間を carve し、母屋屋根と整合させる
    for w in range(w_min_in, w_max_in + 1):
        if w == w_front:
            continue
        for u in range(u_lo + 1, u_hi):
            top_y = _dormer_roof_y(u) - 1
            for y in range(win_y_lo, top_y):
                pos = _to_vec(u, y, w)
                if volume.get(pos) is not None:
                    _set_cell(
                        volume,
                        pos,
                        _AIR,
                        source_id=f"{sid_prefix}.carve",
                        role="dormer_carve",
                        element="carve",
                    )

    w_clr = w_front + outward_step
    for u in range(u_lo + 1, u_hi):
        for y in range(win_y_lo, win_y_hi + 1):
            pos = _to_vec(u, y, w_clr)
            existing = volume.get(pos)
            if existing is not None and existing.id != "minecraft:air":
                _set_cell(
                    volume,
                    pos,
                    _AIR,
                    source_id=f"{sid_prefix}.carve",
                    role="dormer_carve",
                    element="daylight_carve",
                )

    # 2. チーク壁（左右側壁 u = u_lo, u_hi）をドーマー屋根下面までフルブロック充填
    for u in (u_lo, u_hi):
        roof_y = _dormer_roof_y(u)
        for w in range(w_min_in, w_max_in + 1):
            base_y_here = _base_world_y(u, w)
            y_start = min(win_y_lo - 1, base_y_here)
            for y in range(y_start, roof_y):
                _set_cell(
                    volume,
                    _to_vec(u, y, w),
                    dormer_wall_block,
                    source_id=sid_wall,
                    role="dormer_wall",
                    element="cheek_wall",
                    face=dormer.face,
                )

    # 3. 前面壁・窓台・まぐさ・窓開口（glazing）
    for u in range(u_lo, u_hi + 1):
        roof_y = _dormer_roof_y(u)
        base_y_here = _base_world_y(u, w_front)
        y_start = min(win_y_lo - 1, base_y_here)
        for y in range(y_start, roof_y):
            is_window = (u_lo < u < u_hi) and (win_y_lo <= y <= win_y_hi)
            if is_window:
                _set_cell(
                    volume,
                    _to_vec(u, y, w_front),
                    glazing_block,
                    source_id=sid_window,
                    role="glazing",
                    element="dormer_window",
                    face=dormer.face,
                )
            else:
                _set_cell(
                    volume,
                    _to_vec(u, y, w_front),
                    dormer_wall_block,
                    source_id=sid_wall,
                    role="dormer_wall",
                    element="front_wall",
                    face=dormer.face,
                )

    # 3b. 正面窓下に逆さ階段の窓台を添える（既存ソリッドを壊さない空きセルのみ）
    inward_face: CardinalFace = OPPOSITE_FACE[dormer.face]  # type: ignore[assignment]
    sill_block = dormer_trim_blocks[inward_face]
    w_sill = w_front + outward_step
    y_sill = win_y_lo - 1
    for u in range(u_lo + 1, u_hi):
        sill_pos = _to_vec(u, y_sill, w_sill)
        existing_sill = volume.get(sill_pos)
        if existing_sill is None or existing_sill.id == "minecraft:air":
            _set_cell(
                volume,
                sill_pos,
                sill_block,
                source_id=f"{sid_prefix}.trim",
                role="dormer_trim",
                element="dormer_sill",
                face=inward_face,
            )

    # 4. ドーマー小切妻屋根・谷樋接合・裏打ち
    ridge_cells: list[Vec3] = []
    valley_cells: list[Vec3] = []
    use_compact_dormer_ridge = spec.ridge_style in ("auto", "compact_slab")

    for w in range(w_min_all, w_max_all + 1):
        is_front_overhang = (
            (w > w_front) if outward_step > 0 else (w < w_front)
        )
        for u in range(u_outer_lo, u_outer_hi + 1):
            dy = _dormer_roof_y(u)
            base_y_here = _base_world_y(u, w)
            # ベース屋根より低い位置はベース屋根に埋没するためスキップ（ただし同高は谷樋）
            if not is_front_overhang and dy < base_y_here:
                continue

            is_valley = (not is_front_overhang) and (dy == base_y_here)
            dist = min(u - u_outer_lo, u_outer_hi - u)

            # 棟中央（奇数幅）
            if is_odd and dist == steps:
                pos = _to_vec(u, dy, w)
                if use_compact_dormer_ridge:
                    back_pos = _to_vec(u, dy - 1, w)
                    existing_back = volume.get(back_pos)
                    if existing_back is None or existing_back.id == "minecraft:air":
                        _set_cell(
                            volume,
                            back_pos,
                            backing_full_block,
                            source_id=sid_backing,
                            role="roof_backing",
                            element="dormer_ridge_backing",
                        )
                    _set_cell(
                        volume,
                        pos,
                        ridge_cap_block,
                        source_id=sid_ridge,
                        role="roof_ridge_cap",
                        element="dormer_ridge_cap",
                    )
                    ridge_cells.append(pos)
                else:
                    _set_cell(
                        volume,
                        pos,
                        ridge_beam,
                        source_id=sid_ridge,
                        role="roof_ridge_beam",
                        element="dormer_ridge",
                    )
                    cap_pos = _to_vec(u, dy + 1, w)
                    _set_cell(
                        volume,
                        cap_pos,
                        ridge_cap_block,
                        source_id=sid_ridge,
                        role="roof_ridge_cap",
                        element="dormer_ridge_cap",
                    )
                    ridge_cells.append(pos)
                    if spec.backing and dy - 1 >= base_y_here and is_front_overhang:
                        _set_cell(
                            volume,
                            _to_vec(u, dy - 1, w),
                            backing_full_block,
                            source_id=sid_backing,
                            role="roof_backing",
                            element="dormer_backing",
                        )
                continue

            # 左右斜面階段
            is_lo_side = (u - u_outer_lo) < (u_outer_hi - u)
            facing = u_lo_dir if is_lo_side else u_hi_dir
            back_facing = OPPOSITE_FACE[facing]  # type: ignore[index]
            pos = _to_vec(u, dy, w)

            # 谷樋セルはベース屋根とドーマー屋根の交差部。
            # 階段を配置しつつ、直下へフルブロック水切り裏打ちを入れて完全密閉する。
            _set_cell(
                volume,
                pos,
                stair_blocks[facing],
                source_id=sid_valley if is_valley else sid_roof,
                role="roof_valley" if is_valley else "roof_stairs",
                element="dormer_valley" if is_valley else "dormer_slope",
                face=facing,
            )
            if is_valley:
                valley_cells.append(pos)

            # 偶数幅の 2 列棟冠
            if not is_odd and dist == steps - 1:
                _set_cell(
                    volume,
                    _to_vec(u, dy + 1, w),
                    ridge_cap_block,
                    source_id=sid_ridge,
                    role="roof_ridge_cap",
                    element="dormer_ridge_cap",
                )
                ridge_cells.append(pos)

            # 裏打ち（dist >= 1 または谷樋）
            if spec.backing:
                back_pos = _to_vec(u, dy - 1, w)
                existing_back = volume.get(back_pos)
                if is_valley:
                    _set_cell(
                        volume,
                        back_pos,
                        backing_full_block,
                        source_id=sid_backing,
                        role="roof_valley_backing",
                        element="dormer_valley_backing",
                    )
                elif dist >= 1 and (existing_back is None or existing_back.id == "minecraft:air"):
                    back_state = (
                        back_stair_blocks[back_facing]  # type: ignore[index]
                        if is_front_overhang
                        else backing_full_block
                    )
                    _set_cell(
                        volume,
                        back_pos,
                        back_state,
                        source_id=sid_backing,
                        role="roof_backing",
                        element="dormer_backing",
                        face=back_facing if is_front_overhang else None,
                    )

    # 5. ドーマー前面採光クリアランス予約
    w_clr = w_front + outward_step
    p0 = _to_vec(u_lo + 1, win_y_lo, w_clr)
    p1 = _to_vec(u_hi - 1, win_y_hi, w_clr)
    clearances = [
        ClearanceReservation(
            owner_id=sid_window,
            kind="daylight",
            bounds=AABB.of(p0, p1),
        )
    ]
    return ridge_cells, valley_cells, clearances


def compile_compound_roof(
    volume: BlockVolume,
    spec: CompoundRoofSpec,
    *,
    auto_link: bool = True,
) -> CompoundRoofResult:
    """2D 距離場複合屋根ソルバを実行し、``BlockVolume`` へ屋根・裏打ち・妻壁・ドーマーを展開する。"""
    roles = {**_DEFAULT_ROLES, **dict(spec.roles)}
    wall_mask, roof_mask = _build_masks(spec.wings, spec.overhang)

    if spec.roof_type == "hip":
        heights = compute_chebyshev_distance_field(roof_mask)
    elif spec.roof_type in ("gable_multi", "dormer"):
        heights = compute_gable_multi_envelope(spec.wings, roof_mask, spec.overhang, spec.axis)
    elif spec.roof_type == "irimoya":
        heights = compute_irimoya_envelope(
            spec.wings,
            roof_mask,
            spec.overhang,
            spec.axis,
            spec.irimoya_hip_height,
        )
    else:
        raise WorldForgeError(f"未対応の roof_type です: {spec.roof_type!r}")

    # セルごとの勾配・反り屋根変換（y_lo, y_hi, rise_kind）を事前算出
    is_standard_linear = (
        spec.profile == "linear"
        and spec.pitch == "standard"
        and all(w.pitch in (None, "standard") for w in spec.wings)
    )
    max_h = max(heights.values(), default=0)
    total_steps = max(1, max_h)

    wing_bounds_with_pitch: list[tuple[int, int, int, int, RoofPitch]] = []
    if not is_standard_linear:
        for w in spec.wings:
            oh = w.resolved_overhang(spec.overhang)
            wing_bounds_with_pitch.append(
                (w.x0 - oh, w.x1 + oh, w.z0 - oh, w.z1 + oh, w.resolved_pitch(spec.pitch))
            )

    cell_rise: dict[tuple[int, int], tuple[int, int, RiseKind]] = {}
    for cell, h in heights.items():
        if is_standard_linear:
            cell_rise[cell] = (spec.base_y + h, spec.base_y + h, "stair")
        else:
            cx, cz = cell
            cell_pitch: RoofPitch = spec.pitch
            for rx0, rx1, rz0, rz1, wp in wing_bounds_with_pitch:
                if rx0 <= cx <= rx1 and rz0 <= cz <= rz1:
                    cell_pitch = wp
                    break
            y_off, rk = eval_roof_rise(h, total_steps, pitch=cell_pitch, profile=spec.profile)
            y_lo = spec.base_y + y_off
            y_hi = y_lo + 1 if rk == "double_step" else y_lo
            cell_rise[cell] = (y_lo, y_hi, rk)

    eff_heights = (
        heights
        if is_standard_linear
        else {cell: cell_rise[cell][1] - spec.base_y for cell in roof_mask}
    )

    dormers = [(d, _dormer_geometry(d, wall_mask, eff_heights, spec.base_y)) for d in spec.dormers]
    gable_wall_block = resolve_role_block(roles, "gable_wall", "minecraft:oak_planks")
    backing_full_block = resolve_role_block(roles, "roof_backing_full", "minecraft:spruce_planks")
    surface_full_block = resolve_roof_surface_full(roles, backing_full_block)
    valley_backing_block = resolve_role_block(roles, "roof_valley_backing", "minecraft:spruce_planks")
    ridge_beam_x = resolve_role_block(roles, "roof_ridge_beam", "minecraft:oak_log", axis="x")
    ridge_beam_z = resolve_role_block(roles, "roof_ridge_beam", "minecraft:oak_log", axis="z")
    ridge_cap_block = resolve_role_block(roles, "roof_ridge_cap", "minecraft:spruce_slab", type="bottom")
    slab_bottom_block = resolve_role_block(
        roles, "roof_slab", roles.get("roof_ridge_cap", "minecraft:spruce_slab"), type="bottom"
    )
    dormer_wall_block = resolve_role_block(roles, "dormer_wall", "minecraft:oak_planks")
    glazing_block = resolve_role_block(roles, "glazing", "minecraft:glass_pane")

    dormer_trim_fallback = roles.get("trim_stairs", roles.get("roof_stairs", "minecraft:spruce_stairs"))
    dormer_trim_blocks: dict[CardinalFace, BlockState] = {
        face: resolve_role_block(
            roles,
            "dormer_trim",
            dormer_trim_fallback,
            facing=face,
            half="top",
            shape="straight",
        )
        for face in ("north", "south", "east", "west")
    }

    has_trim_role = ("roof_trim_stairs" in spec.roles) or ("bargeboard" in spec.roles)
    trim_role_key = "roof_trim_stairs" if "roof_trim_stairs" in spec.roles else "bargeboard"
    trim_stair_blocks: dict[CardinalFace, BlockState] | None = (
        {
            face: resolve_role_block(
                roles,
                trim_role_key,
                "minecraft:spruce_stairs",
                facing=face,
                half="bottom",
                shape="straight",
            )
            for face in ("north", "south", "east", "west")
        }
        if has_trim_role
        else None
    )

    stair_blocks: dict[CardinalFace, BlockState] = {
        face: resolve_role_block(
            roles,
            "roof_stairs",
            "minecraft:spruce_stairs",
            facing=face,
            half="bottom",
            shape="straight",
        )
        for face in ("north", "south", "east", "west")
    }
    back_stair_blocks: dict[CardinalFace, BlockState] = {
        face: resolve_role_block(
            roles,
            "roof_backing",
            "minecraft:spruce_stairs",
            facing=face,
            half="top",
            shape="straight",
        )
        for face in ("north", "south", "east", "west")
    }

    sid_slope = f"{spec.source_id}.slope"
    sid_ridge = f"{spec.source_id}.ridge"
    sid_valley = f"{spec.source_id}.valley"
    sid_hip = f"{spec.source_id}.hip"
    sid_backing = f"{spec.source_id}.backing"
    sid_gable_wall = f"{spec.source_id}.gable_wall"

    # 1. 妻壁・段差破風壁・外壁天端密閉の充填（屋根面の直下まで）
    #    - wall_mask の外周エッジで、外側へ勾配が下がらない妻面は base_y .. y_lo-1 を充填
    #    - 屋根面同士の段差 >= 2（入母屋破風壁・異高ウイング接合部）も垂直充填
    filled_wall_cells: set[Vec3] = set()
    for x, z in sorted(roof_mask):
        h = heights[(x, z)]
        y_lo, _, _ = cell_rise[(x, z)]

        # (a) 壁フットプリント外周の妻面・外壁天端処理
        if (x, z) in wall_mask:
            is_gable_wall_col = False
            for _, dx, dz in _CARDINAL_OFFSETS:
                if (x + dx, z + dz) not in wall_mask:
                    nh = heights.get((x + dx, z + dz), -1)
                    if nh >= h:
                        is_gable_wall_col = True
                        break
            if is_gable_wall_col:
                for y in range(spec.base_y, y_lo):
                    pos = Vec3(x, y, z)
                    _set_cell(
                        volume,
                        pos,
                        gable_wall_block,
                        source_id=sid_gable_wall,
                        role="gable_wall",
                        element="gable_wall",
                    )
                    filled_wall_cells.add(pos)
            elif h >= 1 and y_lo > spec.base_y:
                # 軒側の外壁直上をフルブロックで密閉（h==1 は y_lo-1 まで、h>=2 は base_y のみ）
                seal_top = y_lo if h == 1 else (spec.base_y + 1)
                for y in range(spec.base_y, seal_top):
                    pos = Vec3(x, y, z)
                    _set_cell(
                        volume,
                        pos,
                        gable_wall_block,
                        source_id=sid_gable_wall,
                        role="gable_wall",
                        element="eave_wall_seal",
                    )
                    filled_wall_cells.add(pos)

        # (b) 隣接屋根セルとの高さ段差 >= 2（入母屋破風壁・多翼段差接合）を垂直充填
        nbr_tops = [
            cell_rise[(x + dx, z + dz)][1]
            for _, dx, dz in _CARDINAL_OFFSETS
            if (x + dx, z + dz) in cell_rise
        ]
        if nbr_tops:
            min_nbr_top = min(nbr_tops)
            if y_lo - min_nbr_top >= 2:
                for y in range(min_nbr_top + 1, y_lo):
                    pos = Vec3(x, y, z)
                    if pos not in filled_wall_cells:
                        _set_cell(
                            volume,
                            pos,
                            gable_wall_block,
                            source_id=sid_gable_wall,
                            role="gable_wall",
                            element="step_gable_wall",
                        )
                        filled_wall_cells.add(pos)

    # 2. 屋根面（階段・スラブ・急勾配・棟木・棟冠）と全段裏打ちの配置
    ridge_cells: list[Vec3] = []
    valley_cells: list[Vec3] = []
    hip_cells: list[Vec3] = []

    for x, z in sorted(roof_mask):
        h = heights[(x, z)]
        y_lo, y_hi, rise_kind = cell_rise[(x, z)]
        kind, facing, needs_cap = _classify_and_orient_cell(x, z, heights)
        is_trim_edge = (h == 0) or (
            (x, z) not in wall_mask
            and any((x + dx, z + dz) not in roof_mask for _, dx, dz in _CARDINAL_OFFSETS)
        )
        use_trim = (trim_stair_blocks is not None) and is_trim_edge

        # (a) 屋根面ブロック
        if kind == "ridge_beam":
            is_single_point_apex = all(
                heights.get((x + dx, z + dz), -1) < h for _, dx, dz in _CARDINAL_OFFSETS
            )
            use_compact_ridge = (spec.ridge_style == "compact_slab") or (
                spec.ridge_style == "auto"
                and (spec.roof_type == "hip" or is_single_point_apex)
            )
            pos = Vec3(x, y_lo, z)
            if use_compact_ridge:
                if rise_kind == "top_slab":
                    # 周囲が同高さ bottom_slab のためフルブロック1段で +0.5 段の自然な棟収まり
                    _set_cell(
                        volume,
                        pos,
                        backing_full_block,
                        source_id=sid_ridge,
                        role="roof_backing_full",
                        element="ridge_compact_full",
                    )
                    ridge_cells.append(pos)
                else:
                    back_pos = Vec3(x, y_lo - 1, z)
                    if back_pos not in filled_wall_cells and y_lo - 1 >= spec.base_y:
                        _set_cell(
                            volume,
                            back_pos,
                            backing_full_block,
                            source_id=sid_backing,
                            role="roof_backing",
                            element="ridge_compact_backing",
                        )
                    _set_cell(
                        volume,
                        pos,
                        ridge_cap_block,
                        source_id=sid_ridge,
                        role="roof_ridge_cap",
                        element="ridge_cap",
                    )
                    ridge_cells.append(pos)
                # compact_slab では y+1 への突出を配置しない
                needs_cap = False
            else:
                has_ew_ridge = (
                    heights.get((x - 1, z), -1) == h or heights.get((x + 1, z), -1) == h
                )
                beam = ridge_beam_x if has_ew_ridge else ridge_beam_z
                _set_cell(
                    volume,
                    pos,
                    beam,
                    source_id=sid_ridge,
                    role="roof_ridge_beam",
                    element="ridge_beam",
                )
                ridge_cells.append(pos)
                # beam_and_cap の棟冠は y_lo + 1 に配置
                if needs_cap:
                    cap_pos = Vec3(x, y_lo + 1, z)
                    _set_cell(
                        volume,
                        cap_pos,
                        ridge_cap_block,
                        source_id=sid_ridge,
                        role="roof_ridge_cap",
                        element="ridge_cap",
                    )
                    needs_cap = False
        elif kind == "flat":
            pos = Vec3(x, y_lo, z)
            _set_cell(
                volume,
                pos,
                backing_full_block,
                source_id=sid_ridge,
                role="roof_ridge_beam",
                element="ridge_flat",
            )
            ridge_cells.append(pos)
        else:
            assert facing is not None
            if kind == "valley":
                cell_sid = sid_valley
                cell_role = "roof_valley"
                valley_cells.append(Vec3(x, y_hi, z))
            elif kind == "hip":
                cell_sid = sid_hip
                cell_role = "roof_hip"
                hip_cells.append(Vec3(x, y_hi, z))
            elif kind == "ridge_stair":
                cell_sid = sid_ridge
                cell_role = "roof_ridge"
                ridge_cells.append(Vec3(x, y_hi, z))
            else:
                cell_sid = sid_slope
                cell_role = trim_role_key if use_trim else "roof_stairs"

            active_stairs = trim_stair_blocks if use_trim else stair_blocks
            assert active_stairs is not None

            if rise_kind == "bottom_slab":
                _set_cell(
                    volume,
                    Vec3(x, y_lo, z),
                    slab_bottom_block,
                    source_id=cell_sid,
                    role=cell_role,
                    element=kind,
                    face=facing,
                )
            elif rise_kind == "top_slab":
                _set_cell(
                    volume,
                    Vec3(x, y_lo, z),
                    surface_full_block,
                    source_id=cell_sid,
                    role="roof_surface_full",
                    element=f"{kind}_full",
                    face=facing,
                )
            elif rise_kind == "double_step":
                _set_cell(
                    volume,
                    Vec3(x, y_lo, z),
                    surface_full_block,
                    source_id=cell_sid,
                    role="roof_surface_full",
                    element=f"{kind}_lower",
                )
                _set_cell(
                    volume,
                    Vec3(x, y_hi, z),
                    active_stairs[facing],
                    source_id=cell_sid,
                    role=cell_role,
                    element=kind,
                    face=facing,
                )
            else:
                _set_cell(
                    volume,
                    Vec3(x, y_lo, z),
                    active_stairs[facing],
                    source_id=cell_sid,
                    role=cell_role,
                    element=kind,
                    face=facing,
                )

        # (b) 棟冠スラブ（偶数幅 2 列対向階段の上端; bottom_slab 上には置かない）
        if needs_cap and rise_kind != "bottom_slab":
            cap_pos = Vec3(x, y_hi + 1, z)
            _set_cell(
                volume,
                cap_pos,
                ridge_cap_block,
                source_id=sid_ridge,
                role="roof_ridge_cap",
                element="ridge_cap",
            )

        # (c) 裏打ち（soffit backing）: 全段 y_lo > base_y の直下 y_lo - 1 へ配置
        if spec.backing and h >= 1 and y_lo > spec.base_y:
            back_pos = Vec3(x, y_lo - 1, z)
            if back_pos not in filled_wall_cells:
                if kind == "valley":
                    _set_cell(
                        volume,
                        back_pos,
                        valley_backing_block,
                        source_id=sid_backing,
                        role="roof_valley_backing",
                        element="valley_backing",
                    )
                elif kind in ("hip", "ridge_beam", "ridge_stair", "flat") or rise_kind in (
                    "bottom_slab",
                    "top_slab",
                ):
                    _set_cell(
                        volume,
                        back_pos,
                        backing_full_block,
                        source_id=sid_backing,
                        role="roof_backing",
                        element=f"{kind}_backing",
                    )
                else:
                    assert facing is not None
                    has_corner_nbr = False
                    for _, dx, dz in _CARDINAL_OFFSETS:
                        if (x + dx, z + dz) in roof_mask:
                            nk, _, _ = _classify_and_orient_cell(x + dx, z + dz, heights)
                            if nk in ("valley", "hip"):
                                has_corner_nbr = True
                                break
                    if has_corner_nbr:
                        _set_cell(
                            volume,
                            back_pos,
                            backing_full_block,
                            source_id=sid_backing,
                            role="roof_backing",
                            element="corner_adjacent_backing",
                        )
                    else:
                        back_facing = OPPOSITE_FACE[facing]  # type: ignore[index]
                        _set_cell(
                            volume,
                            back_pos,
                            back_stair_blocks[back_facing],  # type: ignore[index]
                            source_id=sid_backing,
                            role="roof_backing",
                            element="soffit_backing",
                            face=back_facing,
                        )

    # 3. ドーマー展開（指定時）
    clearances: list[ClearanceReservation] = []
    for dormer, geometry in dormers:
        d_ridge, d_valley, d_clr = _apply_dormer(
            volume,
            spec,
            dormer,
            geometry,
            eff_heights,
            dormer_wall_block=dormer_wall_block,
            glazing_block=glazing_block,
            dormer_trim_blocks=dormer_trim_blocks,
            stair_blocks=stair_blocks,
            back_stair_blocks=back_stair_blocks,
            backing_full_block=backing_full_block,
            ridge_beam_x=ridge_beam_x,
            ridge_beam_z=ridge_beam_z,
            ridge_cap_block=ridge_cap_block,
        )
        ridge_cells.extend(d_ridge)
        valley_cells.extend(d_valley)
        clearances.extend(d_clr)

    # 4. AutoStateLinker によるコーナー階段（inner_*/outer_*）および板ガラス自動接続
    auto_result: AutoStateResult | None = None
    if auto_link:
        auto_result = AutoStateLinker().apply(volume)

    return CompoundRoofResult(
        roof_type=spec.roof_type,
        envelope_heights=heights,
        footprint_mask=frozenset(roof_mask),
        wall_footprint_mask=frozenset(wall_mask),
        ridge_cells=tuple(ridge_cells),
        valley_cells=tuple(valley_cells),
        hip_cells=tuple(hip_cells),
        clearances=tuple(clearances),
        auto_state_result=auto_result,
        bounds=volume.bounds(),
    )
