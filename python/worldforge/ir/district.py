"""WF-23: District 街区コンパイラ（道路網・広場・街灯・複数棟配置・パレット統制・アプローチ接続）。

大通り・脇道・広場を舗装面・縁石・堅固面支持の街灯（``street_lantern``）付きで決定論的に
生成し、通常建物（``compile_authoring_ir``）および WF-22 複合屋根建物
（``compile_compound_roof`` の L字/T字/入母屋/ドーマー）を街区共通パレット統制のもとで
複数区画へ配置する。

すべての棟・道路・広場・街灯・アプローチへ一意な階層的 ``sourceId``
（``district.<id>.street.*``, ``district.<id>.plaza.*``, ``district.<id>.plot.<plot_id>.*``）
を付与し、全出力へ ``AutoStateLinker`` を適用（``sourceId``・``CellAttributes`` 保持）する。
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from zlib import crc32

from worldforge.blockdata.physical import get_default_physical_shape_registry, physical_shape_for_state
from worldforge.contracts.types import OPPOSITE_FACE, BlockPhysicalShape
from worldforge.ir.auto_state import AutoStateLinker, AutoStateResult, filter_locked_stair_positions
from worldforge.ir.compiler import _building_outline, compile_authoring_ir
from worldforge.ir.compound_roof import (
    AxisKind,
    CardinalFace,
    CompoundRoofSpec,
    DormerSpec,
    RoofKind,
    RoofWing,
    compile_compound_roof,
    wing_footprint,
)
from worldforge.ir.decoration import (
    apply_building_decorations,
    evaluate_building_decoration,
    resolve_building_decoration_profile,
)
from worldforge.ir.palette_resolver import PaletteIntent
from worldforge.ir.parts import resolve_role_block
from worldforge.ir.schema import (
    ClearanceReservation,
    CompileResult,
    NormalizedBuilding,
    NormalizedRoof,
    NormalizedStory,
    load_parts_catalog,
)
from worldforge.ir.vertical_support import supported_climbers
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes

StreetKind = Literal["avenue", "side_street", "alley"]
BuildingKind = Literal["authoring_ir", "compound_roof"]
VerticalAccessKind = Literal["ladder", "scaffolding"]
HierarchyRole = Literal["landmark", "standard", "background"]

_AIR = BlockState.parse("minecraft:air")

# 街区全体の既定パレット（道路・広場・街灯・各棟の共通色調/屋根/壁材を統制）
DEFAULT_DISTRICT_PALETTE: dict[str, str] = {
    # 道路・広場・街灯
    "street_pavement": "minecraft:cobblestone",
    "side_street_pavement": "minecraft:stone_bricks",
    "plaza_pavement": "minecraft:polished_andesite",
    "street_curb": "minecraft:stone_bricks",
    "approach_pavement": "minecraft:stone_bricks",
    "street_lantern_base": "minecraft:cobblestone_wall",
    "street_lantern_post": "minecraft:oak_fence",
    "street_lantern": "minecraft:lantern",
    # 建物共通パレット
    "foundation": "minecraft:stone_bricks",
    "floor": "minecraft:oak_planks",
    "pillar": "minecraft:oak_log",
    "beam": "minecraft:oak_log",
    "wall": "minecraft:oak_planks",
    "gable_wall": "minecraft:oak_planks",
    "roof_stairs": "minecraft:spruce_stairs",
    "roof_backing": "minecraft:spruce_stairs",
    "roof_backing_full": "minecraft:spruce_planks",
    "roof_valley_backing": "minecraft:spruce_planks",
    "roof_ridge_beam": "minecraft:oak_log",
    "roof_ridge_cap": "minecraft:spruce_slab",
    "dormer_wall": "minecraft:oak_planks",
    "glazing": "minecraft:glass_pane",
    "door": "minecraft:oak_door",
    "door_step": "minecraft:stone_brick_slab",
    "trim_stairs": "minecraft:oak_stairs",
    "corbel_stairs": "minecraft:oak_stairs",
    "capital_stairs": "minecraft:oak_stairs",
    "shutter": "minecraft:spruce_trapdoor",
    "lantern": "minecraft:lantern",
}

_BUILDING_PALETTE_KEYS: frozenset[str] = frozenset(
    {
        "roof",
        "roof_slab",
        "trim",
        "trim_slab",
        "accent",
        "door_frame",
        "door_hood",
        "foundation",
        "floor",
        "pillar",
        "beam",
        "wall",
        "gable_wall",
        "roof_stairs",
        "roof_backing",
        "roof_backing_full",
        "roof_valley_backing",
        "roof_ridge_beam",
        "roof_ridge_cap",
        "dormer_wall",
        "glazing",
        "door",
        "door_step",
        "trim_stairs",
        "corbel_stairs",
        "capital_stairs",
        "shutter",
        "lantern",
    }
)


@dataclass(frozen=True, slots=True)
class StreetSegment:
    """軸平行な道路区間仕様（大通り・脇道・路地）。"""

    street_id: str
    start: tuple[int, int]
    end: tuple[int, int]
    width: int = 3
    kind: StreetKind = "avenue"
    clearance_height: int = 4
    curb: bool = True
    lantern_spacing: int = 8
    lantern_sides: tuple[Literal["left", "right"], ...] = ("left", "right")

    def __post_init__(self) -> None:
        if not self.street_id:
            raise WorldForgeError("StreetSegment.street_id は空でない文字列である必要があります")
        if self.start[0] != self.end[0] and self.start[1] != self.end[1]:
            raise WorldForgeError(
                f"StreetSegment {self.street_id!r} は X 軸または Z 軸平行である必要があります: "
                f"start={self.start}, end={self.end}"
            )
        if self.width < 1:
            raise WorldForgeError(f"StreetSegment.width は 1 以上である必要があります: {self.width}")
        if self.clearance_height < 3:
            raise WorldForgeError(
                f"StreetSegment.clearance_height は 3 以上である必要があります: {self.clearance_height}"
            )
        if self.lantern_spacing < 0:
            raise WorldForgeError(
                f"StreetSegment.lantern_spacing は 0 以上である必要があります: {self.lantern_spacing}"
            )

    @property
    def is_x_axis(self) -> bool:
        """X 方向に伸びる道路なら ``True``（Z 方向なら ``False``）。"""
        return self.start[1] == self.end[1]


@dataclass(frozen=True, slots=True)
class PlazaSpec:
    """矩形広場の仕様。"""

    plaza_id: str
    origin: tuple[int, int]
    size: tuple[int, int]
    clearance_height: int = 4
    curb: bool = True
    corner_lanterns: bool = True

    def __post_init__(self) -> None:
        if not self.plaza_id:
            raise WorldForgeError("PlazaSpec.plaza_id は空でない文字列である必要があります")
        if self.size[0] < 3 or self.size[1] < 3:
            raise WorldForgeError(f"PlazaSpec.size は 3x3 以上である必要があります: {self.size}")
        if self.clearance_height < 3:
            raise WorldForgeError(
                f"PlazaSpec.clearance_height は 3 以上である必要があります: {self.clearance_height}"
            )


@dataclass(frozen=True, slots=True)
class VerticalAccessSpec:
    """棟内に配置する垂直移動シャフト（はしご / 足場）の仕様。"""

    kind: VerticalAccessKind
    position: tuple[int, int]
    y_start: int
    y_end: int
    facing: CardinalFace = "south"
    relative: bool = True
    upper_target_offset: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("ladder", "scaffolding"):
            raise WorldForgeError(f"VerticalAccessSpec.kind が不正です: {self.kind!r}")
        if self.y_end < self.y_start:
            raise WorldForgeError(
                f"VerticalAccessSpec は y_end >= y_start が必要です: {self.y_start}..{self.y_end}"
            )
        if self.facing not in ("north", "south", "east", "west"):
            raise WorldForgeError(f"VerticalAccessSpec.facing が不正です: {self.facing!r}")


@dataclass(frozen=True, slots=True)
class CompoundBuildingConfig:
    """WF-22 複合屋根建物（L字/T字/入母屋/ドーマー）を街区区画へ配置するための仕様。"""

    roof_type: RoofKind
    wings: tuple[RoofWing, ...]
    wall_height: int = 4
    stories: int = 1
    overhang: int = 1
    backing: bool = True
    axis: AxisKind = "x"
    irimoya_hip_height: int | None = None
    dormers: tuple[DormerSpec, ...] = ()
    door_face: CardinalFace = "south"
    door_coord: int | None = None
    interior_pillars: tuple[tuple[int, int], ...] = ()
    wings_relative: bool = True

    def __post_init__(self) -> None:
        if not self.wings:
            raise WorldForgeError("CompoundBuildingConfig.wings は 1 つ以上必要です")
        if self.wall_height < 3:
            raise WorldForgeError(
                f"CompoundBuildingConfig.wall_height は 3 以上である必要があります: {self.wall_height}"
            )
        if self.stories < 1:
            raise WorldForgeError(
                f"CompoundBuildingConfig.stories は 1 以上である必要があります: {self.stories}"
            )


@dataclass(frozen=True, slots=True)
class DistrictBuildingSpec:
    """街区内の 1 棟仕様（通常 Authoring IR 建物または WF-22 複合屋根建物）。"""

    building_id: str
    kind: BuildingKind = "authoring_ir"
    authoring_ir: Mapping[str, Any] | None = None
    compound: CompoundBuildingConfig | None = None
    vertical_access: tuple[VerticalAccessSpec, ...] = ()
    role_overrides: Mapping[str, str] = field(default_factory=dict)
    target_stage: str = "props_weathering"
    entry_anchor_override: Vec3 | None = None
    extra_targets: tuple[Vec3, ...] = ()

    def __post_init__(self) -> None:
        if not self.building_id:
            raise WorldForgeError("DistrictBuildingSpec.building_id は空でない文字列である必要があります")
        if self.kind == "authoring_ir" and self.authoring_ir is None:
            raise WorldForgeError(
                f"建物 {self.building_id!r} (kind='authoring_ir') には authoring_ir が必要です"
            )
        if self.kind == "compound_roof" and self.compound is None:
            raise WorldForgeError(
                f"建物 {self.building_id!r} (kind='compound_roof') には compound が必要です"
            )


@dataclass(frozen=True, slots=True)
class PlotSpec:
    """街区内の 1 建築区画仕様。"""

    plot_id: str
    origin: tuple[int, int]
    size: tuple[int, int]
    building: DistrictBuildingSpec
    base_y: int | None = None
    facing: CardinalFace = "south"
    hierarchy_role: HierarchyRole = "standard"
    variation_seed: int | None = None

    def __post_init__(self) -> None:
        if not self.plot_id:
            raise WorldForgeError("PlotSpec.plot_id は空でない文字列である必要があります")
        if self.hierarchy_role not in ("landmark", "standard", "background"):
            raise WorldForgeError(f"区画の階層が不正です: {self.hierarchy_role!r}")
        if self.size[0] < 3 or self.size[1] < 3:
            raise WorldForgeError(f"PlotSpec.size は 3x3 以上である必要があります: {self.size}")
        if self.facing not in ("north", "south", "east", "west"):
            raise WorldForgeError(f"PlotSpec.facing が不正です: {self.facing!r}")


@dataclass(frozen=True, slots=True)
class DistrictSpec:
    """街区全体のコンパイル仕様。"""

    district_id: str
    ground_y: int = 0
    streets: tuple[StreetSegment, ...] = ()
    plazas: tuple[PlazaSpec, ...] = ()
    plots: tuple[PlotSpec, ...] = ()
    palette: Mapping[str, str] = field(default_factory=dict)
    road_origin: Vec3 | None = None
    enforce_palette: bool = True

    def __post_init__(self) -> None:
        if not self.district_id:
            raise WorldForgeError("DistrictSpec.district_id は空でない文字列である必要があります")


@dataclass(frozen=True, slots=True)
class CompiledDistrictBuilding:
    """街区内へコンパイルされた単一棟のメタデータ。"""

    plot_id: str
    building_id: str
    source_id_prefix: str
    footprint_bounds: AABB
    envelope_bounds: AABB
    occupied_cells: frozenset[Vec3]
    entry_anchor: Vec3
    upper_targets: tuple[Vec3, ...]
    all_targets: tuple[Vec3, ...]
    structural_source_ids: frozenset[str]
    clearances: tuple[ClearanceReservation, ...]
    applied_roles: Mapping[str, str]
    hierarchy_role: HierarchyRole = "standard"
    decoration_density: float | None = None
    normalized_ir: dict[str, Any] | None = None
    locked_stair_positions: frozenset[Vec3] = frozenset()


@dataclass(frozen=True, slots=True)
class DistrictCompileResult:
    """``compile_district`` の統合コンパイル結果。"""

    district_id: str
    volume: BlockVolume
    ground_y: int
    palette: Mapping[str, str]
    road_origin: Vec3
    street_clearances: tuple[ClearanceReservation, ...]
    building_clearances: tuple[ClearanceReservation, ...]
    buildings: tuple[CompiledDistrictBuilding, ...]
    street_cells: frozenset[Vec3]
    plaza_cells: frozenset[Vec3]
    approach_cells: frozenset[Vec3]
    lantern_positions: tuple[Vec3, ...]
    source_ids: frozenset[str]
    auto_state_result: AutoStateResult
    locked_stairs_by_plot: Mapping[str, frozenset[Vec3]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 内部ヘルパ: 道路・広場・街灯・アプローチ
# ---------------------------------------------------------------------------


def _street_pavement_xz(street: StreetSegment) -> list[tuple[int, int]]:
    x0, z0 = street.start
    x1, z1 = street.end
    cells: list[tuple[int, int]] = []
    if street.is_x_axis:
        lo_x, hi_x = min(x0, x1), max(x0, x1)
        for x in range(lo_x, hi_x + 1):
            for dz in range(street.width):
                cells.append((x, z0 + dz))
    else:
        lo_z, hi_z = min(z0, z1), max(z0, z1)
        for z in range(lo_z, hi_z + 1):
            for dx in range(street.width):
                cells.append((x0 + dx, z))
    return cells


def _street_clearance_aabb(street: StreetSegment, ground_y: int) -> AABB:
    x0, z0 = street.start
    x1, z1 = street.end
    if street.is_x_axis:
        lo_x, hi_x = min(x0, x1), max(x0, x1)
        return AABB(
            Vec3(lo_x, ground_y + 1, z0),
            Vec3(hi_x, ground_y + street.clearance_height, z0 + street.width - 1),
        )
    lo_z, hi_z = min(z0, z1), max(z0, z1)
    return AABB(
        Vec3(x0, ground_y + 1, lo_z),
        Vec3(x0 + street.width - 1, ground_y + street.clearance_height, hi_z),
    )


def _street_curb_candidates(street: StreetSegment) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """道路の left / right 縁石座標リストを返す。"""
    x0, z0 = street.start
    x1, z1 = street.end
    left: list[tuple[int, int]] = []
    right: list[tuple[int, int]] = []
    if street.is_x_axis:
        lo_x, hi_x = min(x0, x1), max(x0, x1)
        for x in range(lo_x, hi_x + 1):
            left.append((x, z0 - 1))
            right.append((x, z0 + street.width))
    else:
        lo_z, hi_z = min(z0, z1), max(z0, z1)
        for z in range(lo_z, hi_z + 1):
            left.append((x0 - 1, z))
            right.append((x0 + street.width, z))
    return left, right


def _plaza_pavement_xz(plaza: PlazaSpec) -> list[tuple[int, int]]:
    x0, z0 = plaza.origin
    w, d = plaza.size
    return [(x, z) for x in range(x0, x0 + w) for z in range(z0, z0 + d)]


def _plaza_curb_xz(plaza: PlazaSpec) -> list[tuple[int, int]]:
    x0, z0 = plaza.origin
    w, d = plaza.size
    curbs: list[tuple[int, int]] = []
    for x in range(x0 - 1, x0 + w + 1):
        curbs.append((x, z0 - 1))
        curbs.append((x, z0 + d))
    for z in range(z0, z0 + d):
        curbs.append((x0 - 1, z))
        curbs.append((x0 + w, z))
    return curbs


def _place_street_lantern(
    volume: BlockVolume,
    x: int,
    ground_y: int,
    z: int,
    *,
    source_id: str,
    palette: Mapping[str, str],
) -> None:
    """縁石上の堅固面支持による街灯柱（基礎壁＋フェンス柱＋ランタン）を配置する。"""
    curb_block = resolve_role_block(palette, "street_curb", "minecraft:stone_bricks")
    base_wall = resolve_role_block(palette, "street_lantern_base", "minecraft:cobblestone_wall")
    post_fence = resolve_role_block(palette, "street_lantern_post", "minecraft:oak_fence")
    lantern_block = resolve_role_block(
        palette, "street_lantern", "minecraft:lantern", hanging="false"
    )

    volume.set(
        Vec3(x, ground_y, z),
        curb_block,
        CellAttributes(role="street_curb", element="lantern_footing", source=source_id),
        source_id=source_id,
    )
    volume.set(
        Vec3(x, ground_y + 1, z),
        base_wall,
        CellAttributes(role="street_lantern", element="lantern_base", source=source_id),
        source_id=source_id,
    )
    volume.set(
        Vec3(x, ground_y + 2, z),
        post_fence,
        CellAttributes(role="street_lantern", element="lantern_post", source=source_id),
        source_id=source_id,
    )
    volume.set(
        Vec3(x, ground_y + 3, z),
        post_fence,
        CellAttributes(role="street_lantern", element="lantern_post", source=source_id),
        source_id=source_id,
    )
    volume.set(
        Vec3(x, ground_y + 4, z),
        lantern_block,
        CellAttributes(role="street_lantern", element="lantern_head", source=source_id),
        source_id=source_id,
    )


def _sync_door_pairs(volume: BlockVolume) -> None:
    """扉の上下ペア整合を保ち、既存 sourceId / CellAttributes を保持する。"""
    updates: list[tuple[Vec3, BlockState, Any, str | None]] = []
    for pos, state in volume:
        if state.id.endswith("_door") and state.get("half") == "lower":
            upper_pos = pos + Vec3(0, 1, 0)
            upper = volume.get(upper_pos)
            if upper is not None and upper.id == state.id:
                expected_upper = state.with_property("half", "upper")
                if upper != expected_upper:
                    updates.append(
                        (
                            upper_pos,
                            expected_upper,
                            volume.attributes(upper_pos),
                            volume.source_id_at(upper_pos),
                        )
                    )
    for pos, state, attrs, sid in updates:
        volume.set(pos, state, attrs, source_id=sid)


# ---------------------------------------------------------------------------
# 内部ヘルパ: 垂直移動シャフト & 個別棟コンパイル
# ---------------------------------------------------------------------------


def _apply_vertical_access(
    volume: BlockVolume,
    access_specs: Sequence[VerticalAccessSpec],
    *,
    plot_origin: tuple[int, int],
    base_y: int,
    prefix: str,
    roles: Mapping[str, str],
    physical_shapes: Mapping[str, BlockPhysicalShape],
    locked_stairs: frozenset[Vec3] = frozenset(),
) -> tuple[list[Vec3], frozenset[Vec3]]:
    """垂直設備を施工し、上端の到達目標と上書きされなかった彫刻階段を返す。"""
    wall_block = resolve_role_block(roles, "wall", "minecraft:oak_planks")
    extra_targets: list[Vec3] = []
    shafts: set[Vec3] = set()
    overwritten: set[Vec3] = set()

    for idx, va in enumerate(access_specs, start=1):
        ax = plot_origin[0] + va.position[0] if va.relative else va.position[0]
        az = plot_origin[1] + va.position[1] if va.relative else va.position[1]
        y0 = base_y + va.y_start if va.relative else va.y_start
        y1 = base_y + va.y_end if va.relative else va.y_end
        shafts.update(Vec3(ax, y, az) for y in range(y0, y1 + 1))
        sid = f"{prefix}.vertical_access.{va.kind}_{idx}"

        if va.kind == "ladder":
            state = BlockState.parse(f"minecraft:ladder[facing={va.facing}]")
            back_delta = DIRECTIONS[OPPOSITE_FACE[va.facing]]
            for y in range(y0, y1 + 1):
                pos = Vec3(ax, y, az)
                volume.set(
                    pos,
                    state,
                    CellAttributes(role="vertical_access", element="ladder", source=sid),
                    source_id=sid,
                )
                # はしご背面の支持壁が空なら壁ブロックを補完してバニラ生存条件を保証
                back_pos = pos + back_delta
                back_st = volume.get(back_pos)
                if back_st is None or back_st.id == "minecraft:air":
                    overwritten.add(back_pos)
                    volume.set(
                        back_pos,
                        wall_block,
                        CellAttributes(role="wall", element="ladder_backing", source=f"{sid}.backing"),
                        source_id=f"{sid}.backing",
                    )
        else:
            state = BlockState.parse("minecraft:scaffolding")
            for y in range(y0, y1 + 1):
                pos = Vec3(ax, y, az)
                volume.set(
                    pos,
                    state,
                    CellAttributes(role="vertical_access", element="scaffolding", source=sid),
                    source_id=sid,
                )

        # 上端から降りるための頭上 2 マス開口を床干渉のみ除去（屋根は維持）
        for head_y in (y1 + 1, y1 + 2):
            head_pos = Vec3(ax, head_y, az)
            existing = volume.get(head_pos)
            existing_sid = volume.source_id_at(head_pos) or ""
            if existing is not None and existing.id != "minecraft:air" and "roof" not in existing_sid:
                volume.set(head_pos, _AIR, source_id=f"{sid}.headroom")
                overwritten.add(head_pos)

        if va.upper_target_offset is not None:
            dx, dy, dz = va.upper_target_offset
            extra_targets.append(Vec3(ax + dx, y1 + dy, az + dz))
        else:
            extra_targets.append(Vec3(ax, y1 + 1, az))

    if shafts:
        unsupported = shafts - supported_climbers(
            volume, lambda state: physical_shape_for_state(state, runtime_shapes=physical_shapes)
        )
        if unsupported:
            raise WorldForgeError(f"はしご・足場の支持がありません: {next(iter(unsupported))}")
    return extra_targets, filter_locked_stair_positions(volume, locked_stairs.difference(shafts, overwritten))


def _building_roles_from_palette(
    palette: Mapping[str, str],
    plot: PlotSpec,
    enforce_palette: bool,
) -> dict[str, str]:
    roles = {k: v for k, v in palette.items() if k in _BUILDING_PALETTE_KEYS}
    overrides = plot.building.role_overrides
    if plot.hierarchy_role == "landmark":
        roles.update(
            trim="minecraft:polished_blackstone_bricks",
            trim_stairs="minecraft:polished_blackstone_brick_stairs",
            trim_slab="minecraft:polished_blackstone_brick_slab",
            corbel_stairs="minecraft:polished_blackstone_brick_stairs",
            capital_stairs="minecraft:polished_blackstone_brick_stairs",
            accent="minecraft:dark_oak_planks",
        )
    return {**overrides, **roles} if enforce_palette else {**roles, **overrides}


def _variation_seed(plot: PlotSpec) -> int:
    return plot.variation_seed if plot.variation_seed is not None else crc32(plot.plot_id.encode())


def _decoration_density(plot: PlotSpec) -> float | None:
    seed = _variation_seed(plot)
    if plot.hierarchy_role == "landmark":
        return (75 + seed % 16) / 100
    if plot.hierarchy_role == "background":
        return (25 + seed % 21) / 100
    return None


def _vary_background(building: dict[str, Any], seed: int, style: str) -> None:
    """既存の開口同士を干渉させず、単独の窓と空いた壁面の持送りに個体差を付ける。"""
    catalog = load_parts_catalog()
    roof = building.get("roof")
    if roof is None:
        roof = dict(catalog["styles"].get(style, {}).get("defaultRoof", {}))
        building["roof"] = roof
    if roof:
        roof["pitch"] = ("standard", "shallow", "steep")[seed % 3]
    w, d = building["size"]
    spans = {"east": d, "west": d, "north": w, "south": w}
    for i, story in enumerate(building["stories"]):
        if story.get("ops") or building.get("ops"):
            continue
        parts = story.setdefault("parts", [])
        for part in parts:
            host = part.get("host")
            kind = part.get("type", "")
            if host not in spans or not kind.endswith("_window") or "u" not in part:
                continue
            if sum(p.get("host") == host for p in parts) != 1:
                continue
            span = spans[host]
            width = (part.get("size") or catalog["parts"][kind]["defaultSize"])[0]
            if span >= width + 4:
                part["u"] = 2 + seed % (span - width - 3)
        if i != 0:
            continue
        free = [face for face in spans if all(p.get("host") != face for p in parts)]
        if free:
            face = free[seed % len(free)]
            parts.append({
                "type": "joint.beam_corbel", "host": face,
                "u": 1 + seed % (spans[face] - 2), "v": story.get("height", 4) - 2,
            })


def prepare_plot_authoring_ir(
    plot: PlotSpec,
    *,
    base_y: int,
    palette: Mapping[str, str],
    enforce_palette: bool,
    palette_intent: PaletteIntent | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """区画用 Authoring IR へ座標・向き・共通パレットを注入して正規化前辞書と適用ロールを返す。"""
    spec = plot.building
    assert spec.authoring_ir is not None
    ir_copy = copy.deepcopy(dict(spec.authoring_ir))
    palette_roles = _building_roles_from_palette(palette, plot, enforce_palette)
    seed = _variation_seed(plot)
    density = _decoration_density(plot)
    if palette_intent is not None:
        ir_copy["palette"] = palette_intent.to_dict()
    if density is not None:
        ir_copy["decorationDensity"] = density
        ir_copy["weathering"] = {
            "age": 0.35, "cracks": {"amount": 0.25}, **(ir_copy.get("weathering") or {}), "seed": seed,
        }

    existing_top_roles = (
        dict(ir_copy.get("roles", {})) if isinstance(ir_copy.get("roles"), Mapping) else {}
    )
    if enforce_palette:
        merged_top = {**existing_top_roles, **palette_roles}
    else:
        merged_top = {**palette_roles, **existing_top_roles}
    ir_copy["roles"] = merged_top

    raw_buildings = ir_copy.get("buildings")
    if not isinstance(raw_buildings, list) or not raw_buildings:
        raise WorldForgeError(
            f"区画 {plot.plot_id!r} の authoring_ir に buildings が含まれていません"
        )

    for b in raw_buildings:
        if not isinstance(b, dict):
            continue
        b.setdefault("origin", [plot.origin[0], plot.origin[1]])
        b.setdefault("baseY", base_y)
        b.setdefault("facing", plot.facing)
        if palette_intent is not None and enforce_palette:
            b.pop("palette", None)
        if density is not None:
            b["decorationDensity"] = density
        if plot.hierarchy_role == "background":
            _vary_background(b, seed, ir_copy.get("style", "medieval_cottage"))
        if enforce_palette:
            for scope in (b, *b.get("stories", ()), b.get("roof")):
                if scope:
                    for item in (scope, *scope.get("parts", ())):
                        item["roles"] = {**(item.get("roles") or {}), **palette_roles}

    return ir_copy, palette_roles


def finalize_compiled_authoring_plot(
    compiled: CompileResult,
    plot: PlotSpec,
    *,
    base_y: int,
    prefix: str,
    physical_shapes: Mapping[str, BlockPhysicalShape],
    fallback_entry_anchor: Vec3 | None = None,
) -> tuple[BlockVolume, CompiledDistrictBuilding]:
    """コンパイル済み Authoring IR 棟へ垂直移動・階層 ``sourceId``・メタデータを確定付与する。"""
    spec = plot.building
    building = compiled.normalized_ir.buildings[0]
    va_targets, locks = _apply_vertical_access(
        compiled.volume,
        spec.vertical_access,
        plot_origin=plot.origin,
        base_y=base_y,
        prefix=prefix,
        roles=building.roles,
        physical_shapes=physical_shapes,
        locked_stairs=compiled.locked_stair_positions,
    )

    remapped_vol = BlockVolume()
    occupied: set[Vec3] = set()
    footprint_pts: list[Vec3] = []
    for pos, state in compiled.volume:
        if state.id.partition(":")[2] in ("air", "cave_air", "void_air"):
            continue
        orig_sid = compiled.volume.source_id_at(pos)
        new_sid = (
            orig_sid
            if (orig_sid is not None and orig_sid.startswith(f"{prefix}."))
            else (f"{prefix}.{orig_sid}" if orig_sid else f"{prefix}.structure")
        )
        orig_attrs = compiled.volume.attributes(pos)
        remapped_vol.set(pos, state, orig_attrs, source_id=new_sid)
        occupied.add(pos)
        if pos.y == base_y:
            footprint_pts.append(pos)

    if not occupied:
        raise WorldForgeError(f"区画 {plot.plot_id!r} のコンパイル結果が空です")

    envelope_bounds = AABB.from_points(occupied)
    assert envelope_bounds is not None
    footprint_bounds = AABB.from_points(footprint_pts) if footprint_pts else envelope_bounds

    entry_anchor = spec.entry_anchor_override or compiled.entry_anchor or fallback_entry_anchor
    if entry_anchor is None:
        entry_anchor = Vec3(
            plot.origin[0] + plot.size[0] // 2,
            base_y + 1,
            plot.origin[1] + plot.size[1] - 1,
        )

    upper_targets: list[Vec3] = [
        t for t in compiled.traversal_targets if t.y > base_y + 1
    ]
    for t in (*va_targets, *spec.extra_targets):
        if t not in upper_targets:
            upper_targets.append(t)

    all_targets_list: list[Vec3] = [entry_anchor]
    for t in (*compiled.traversal_targets, *upper_targets):
        if t not in all_targets_list:
            all_targets_list.append(t)

    remapped_clearances = tuple(
        ClearanceReservation(
            owner_id=(
                c.owner_id
                if c.owner_id.startswith(f"{prefix}.")
                else f"{prefix}.{c.owner_id}"
            ),
            kind=c.kind,
            bounds=c.bounds,
        )
        for c in compiled.clearances
    )
    remapped_structural = frozenset(
        s if s.startswith(f"{prefix}.") else f"{prefix}.{s}"
        for s in compiled.structural_source_ids
    )

    meta = CompiledDistrictBuilding(
        plot_id=plot.plot_id,
        building_id=spec.building_id,
        source_id_prefix=prefix,
        footprint_bounds=footprint_bounds,
        envelope_bounds=envelope_bounds,
        occupied_cells=frozenset(occupied),
        entry_anchor=entry_anchor,
        upper_targets=tuple(upper_targets),
        all_targets=tuple(all_targets_list),
        structural_source_ids=remapped_structural,
        clearances=remapped_clearances,
        applied_roles=dict(building.roles),
        hierarchy_role=plot.hierarchy_role,
        decoration_density=building.decoration_density,
        normalized_ir=compiled.normalized_ir.to_dict(),
        locked_stair_positions=locks,
    )
    return remapped_vol, meta


def _compile_authoring_plot(
    plot: PlotSpec,
    *,
    base_y: int,
    prefix: str,
    palette: Mapping[str, str],
    enforce_palette: bool,
    physical_shapes: Mapping[str, BlockPhysicalShape],
    palette_intent: PaletteIntent | None = None,
    project_root: Path | None = None,
) -> tuple[BlockVolume, CompiledDistrictBuilding]:
    ir_copy, _ = prepare_plot_authoring_ir(
        plot,
        base_y=base_y,
        palette=palette,
        enforce_palette=enforce_palette,
        palette_intent=palette_intent,
    )
    compiled = compile_authoring_ir(
        ir_copy,
        physical_shapes=physical_shapes,
        target_stage=plot.building.target_stage,
        project_root=project_root,
    )
    return finalize_compiled_authoring_plot(
        compiled,
        plot,
        base_y=base_y,
        prefix=prefix,
        physical_shapes=physical_shapes,
    )


def _compile_compound_plot(
    plot: PlotSpec,
    *,
    base_y: int,
    prefix: str,
    palette: Mapping[str, str],
    physical_shapes: Mapping[str, BlockPhysicalShape],
    enforce_palette: bool,
) -> tuple[BlockVolume, CompiledDistrictBuilding]:
    spec = plot.building
    cfg = spec.compound
    assert cfg is not None
    roles = _building_roles_from_palette(palette, plot, enforce_palette)

    ox, oz = plot.origin
    shifted_wings = tuple(
        RoofWing(
            x0=(ox + w.x0) if cfg.wings_relative else w.x0,
            z0=(oz + w.z0) if cfg.wings_relative else w.z0,
            width=w.width,
            depth=w.depth,
            axis=w.axis,
            overhang=w.overhang,
            wing_id=w.wing_id,
        )
        for w in cfg.wings
    )
    shifted_dormers = tuple(
        DormerSpec(
            face=d.face,
            center_u=(
                (ox + d.center_u if d.face in ("north", "south") else oz + d.center_u)
                if cfg.wings_relative
                else d.center_u
            ),
            width=d.width,
            window_height=d.window_height,
            front_coord=(
                None
                if d.front_coord is None
                else (
                    (oz + d.front_coord if d.face in ("north", "south") else ox + d.front_coord)
                    if cfg.wings_relative
                    else d.front_coord
                )
            ),
            base_y=None if d.base_y is None else (base_y + d.base_y if cfg.wings_relative else d.base_y),
            overhang=d.overhang,
            dormer_id=d.dormer_id,
        )
        for d in cfg.dormers
    )

    wall_mask = wing_footprint(shifted_wings)

    foundation_block = resolve_role_block(roles, "foundation", "minecraft:stone_bricks")
    floor_block = resolve_role_block(roles, "floor", "minecraft:oak_planks")
    wall_block = resolve_role_block(roles, "wall", "minecraft:oak_planks")
    pillar_block = resolve_role_block(roles, "pillar", "minecraft:oak_log", axis="y")
    door_lower = resolve_role_block(
        roles,
        "door",
        "minecraft:oak_door",
        facing=OPPOSITE_FACE[cfg.door_face],
        half="lower",
        hinge="left",
        open="false",
    )
    door_upper = door_lower.with_property("half", "upper")

    vol = BlockVolume()
    total_wall_height = cfg.wall_height * cfg.stories
    sid_foundation = f"{prefix}.foundation"
    sid_floor = f"{prefix}.floor"
    sid_wall = f"{prefix}.wall"
    sid_pillar = f"{prefix}.pillar"
    sid_door = f"{prefix}.door"

    perimeter_cells: set[tuple[int, int]] = set()
    interior_cells: set[tuple[int, int]] = set()
    for x, z in sorted(wall_mask):
        is_perimeter = any(
            (x + dx, z + dz) not in wall_mask
            for dx, dz in ((0, -1), (0, 1), (-1, 0), (1, 0))
        )
        if is_perimeter:
            perimeter_cells.add((x, z))
            vol.set(
                Vec3(x, base_y, z),
                foundation_block,
                CellAttributes(role="foundation", element="foundation", source=sid_foundation),
                source_id=sid_foundation,
            )
            for y in range(base_y + 1, base_y + total_wall_height + 1):
                vol.set(
                    Vec3(x, y, z),
                    wall_block,
                    CellAttributes(role="wall", element="wall", source=sid_wall),
                    source_id=sid_wall,
                )
        else:
            interior_cells.add((x, z))
            vol.set(
                Vec3(x, base_y, z),
                floor_block,
                CellAttributes(role="floor", element="floor", source=sid_floor),
                source_id=sid_floor,
            )
            # 多階建ての中間階床を生成
            for story_idx in range(1, cfg.stories):
                story_y = base_y + story_idx * cfg.wall_height
                vol.set(
                    Vec3(x, story_y, z),
                    floor_block,
                    CellAttributes(role="floor", element=f"story_{story_idx + 1}_floor", source=f"{sid_floor}.s{story_idx + 1}"),
                    source_id=f"{sid_floor}.s{story_idx + 1}",
                )

    # 内部支持柱
    world_pillars: list[tuple[int, int]] = []
    for px, pz in cfg.interior_pillars:
        wx = ox + px if cfg.wings_relative else px
        wz = oz + pz if cfg.wings_relative else pz
        world_pillars.append((wx, wz))
        vol.set(
            Vec3(wx, base_y, wz),
            foundation_block,
            CellAttributes(role="foundation", element="pillar_base", source=sid_foundation),
            source_id=sid_foundation,
        )
        for y in range(base_y + 1, base_y + total_wall_height + 1):
            vol.set(
                Vec3(wx, y, wz),
                pillar_block,
                CellAttributes(role="pillar", element="interior_pillar", source=sid_pillar),
                source_id=sid_pillar,
            )

    # 入口ドアを外壁の door_face 側へ配置
    xs_all = [x for x, _ in wall_mask]
    zs_all = [z for _, z in wall_mask]
    min_x, max_x = min(xs_all), max(xs_all)
    min_z, max_z = min(zs_all), max(zs_all)
    if cfg.door_face == "south":
        edge_cells = sorted(x for (x, z) in perimeter_cells if z == max_z and (x, z - 1) in interior_cells)
        door_x = (ox + cfg.door_coord) if (cfg.door_coord is not None and cfg.wings_relative) else (
            cfg.door_coord if cfg.door_coord is not None else edge_cells[len(edge_cells) // 2]
        )
        door_xz = (door_x, max_z)
    elif cfg.door_face == "north":
        edge_cells = sorted(x for (x, z) in perimeter_cells if z == min_z and (x, z + 1) in interior_cells)
        door_x = (ox + cfg.door_coord) if (cfg.door_coord is not None and cfg.wings_relative) else (
            cfg.door_coord if cfg.door_coord is not None else edge_cells[len(edge_cells) // 2]
        )
        door_xz = (door_x, min_z)
    elif cfg.door_face == "east":
        edge_cells = sorted(z for (x, z) in perimeter_cells if x == max_x and (x - 1, z) in interior_cells)
        door_z = (oz + cfg.door_coord) if (cfg.door_coord is not None and cfg.wings_relative) else (
            cfg.door_coord if cfg.door_coord is not None else edge_cells[len(edge_cells) // 2]
        )
        door_xz = (max_x, door_z)
    else:
        edge_cells = sorted(z for (x, z) in perimeter_cells if x == min_x and (x + 1, z) in interior_cells)
        door_z = (oz + cfg.door_coord) if (cfg.door_coord is not None and cfg.wings_relative) else (
            cfg.door_coord if cfg.door_coord is not None else edge_cells[len(edge_cells) // 2]
        )
        door_xz = (min_x, door_z)

    dx, dz = door_xz
    vol.set(
        Vec3(dx, base_y + 1, dz),
        door_lower,
        CellAttributes(role="door", element="entry_door", face=cfg.door_face, source=sid_door),
        source_id=sid_door,
    )
    vol.set(
        Vec3(dx, base_y + 2, dz),
        door_upper,
        CellAttributes(role="door", element="entry_door", face=cfg.door_face, source=sid_door),
        source_id=sid_door,
    )

    out_dir = DIRECTIONS[cfg.door_face]
    in_dir = DIRECTIONS[OPPOSITE_FACE[cfg.door_face]]
    door_clearances = [
        ClearanceReservation(
            owner_id=sid_door,
            kind="door_exterior",
            bounds=AABB.of(
                Vec3(dx, base_y + 1, dz) + out_dir,
                Vec3(dx, base_y + 2, dz) + out_dir,
            ),
        ),
        ClearanceReservation(
            owner_id=sid_door,
            kind="door_interior",
            bounds=AABB.of(
                Vec3(dx, base_y + 1, dz) + in_dir,
                Vec3(dx, base_y + 2, dz) + in_dir,
            ),
        ),
    ]

    # WF-22 複合屋根を展開
    roof_spec = CompoundRoofSpec(
        roof_type=cfg.roof_type,
        pitch=(
            ("standard", "shallow", "steep")[_variation_seed(plot) % 3]
            if plot.hierarchy_role == "background" else "standard"
        ),
        wings=shifted_wings,
        base_y=base_y + total_wall_height + 1,
        overhang=cfg.overhang,
        backing=cfg.backing,
        axis=cfg.axis,
        irimoya_hip_height=cfg.irimoya_hip_height,
        dormers=shifted_dormers,
        roles=roles,
        source_id=f"{prefix}.roof",
    )
    roof_res = compile_compound_roof(vol, roof_spec, auto_link=False)

    # 内部柱を屋根直下まで延長
    vol_bounds = vol.bounds()
    if vol_bounds is not None and world_pillars:
        for wx, wz in world_pillars:
            roof_y: int | None = None
            for y in range(base_y + total_wall_height + 1, vol_bounds.max.y + 1):
                st = vol.get(Vec3(wx, y, wz))
                if st is not None and st.id != "minecraft:air":
                    roof_y = y
                    break
            if roof_y is not None:
                for y in range(base_y + total_wall_height + 1, roof_y):
                    vol.set(
                        Vec3(wx, y, wz),
                        pillar_block,
                        CellAttributes(role="pillar", element="interior_pillar", source=sid_pillar),
                        source_id=sid_pillar,
                    )

    entry_anchor = spec.entry_anchor_override or Vec3(dx, base_y + 1, dz)
    clearances = (*door_clearances, *roof_res.clearances)
    density = _decoration_density(plot)
    locked_stairs: set[Vec3] = set()
    if density is not None and spec.target_stage == "props_weathering":
        # 翼の実輪郭と各階の高さを通常棟と同じ装飾処理に渡す。
        building = NormalizedBuilding(
            id=spec.building_id,
            source_id=prefix,
            origin=(min_x, min_z),
            base_y=base_y,
            size=(max_x - min_x + 1, max_z - min_z + 1),
            facing=cfg.door_face,
            entry_anchor=entry_anchor,
            roles=roles,
            stories=tuple(
                NormalizedStory(
                    id=f"s{i + 1}", source_id=f"{prefix}.s{i + 1}",
                    base_y=base_y + i * cfg.wall_height, height=cfg.wall_height, roles=roles,
                )
                for i in range(cfg.stories)
            ),
            roof=NormalizedRoof(
                source_id=roof_spec.source_id, roof_type=cfg.roof_type, axis=cfg.axis,
                overhang=cfg.overhang, backing=cfg.backing, base_y=roof_spec.base_y,
                roles=roles, pitch=roof_spec.pitch,
                wings=tuple(
                    {"x0": w.x0, "z0": w.z0, "width": w.width, "depth": w.depth}
                    for w in shifted_wings
                ),
            ),
            decoration_density=density,
        )
        style = "irimoya_manor" if cfg.roof_type == "irimoya" else "compound_cottage"
        profile = resolve_building_decoration_profile(style)
        apply_building_decorations(
            vol, building, _building_outline(building),
            evaluate_building_decoration(profile, density), clearances,
            locked_stairs_out=locked_stairs,
        )

    va_targets, locks = _apply_vertical_access(
        vol,
        spec.vertical_access,
        plot_origin=plot.origin,
        base_y=base_y,
        prefix=prefix,
        roles=roles,
        physical_shapes=physical_shapes,
        locked_stairs=frozenset(locked_stairs),
    )

    occupied = frozenset(pos for pos, st in vol if st.id != "minecraft:air")
    envelope_bounds = AABB.from_points(occupied)
    assert envelope_bounds is not None
    footprint_bounds = AABB.from_points(Vec3(x, base_y, z) for x, z in wall_mask)
    assert footprint_bounds is not None

    interior_entry_target = Vec3(dx, base_y + 1, dz) + in_dir

    upper_targets: list[Vec3] = []
    for story_idx in range(1, cfg.stories):
        story_y = base_y + story_idx * cfg.wall_height
        # 上階床の代表的な空きセルをターゲットに選定
        chosen: Vec3 | None = None
        for ix, iz in sorted(interior_cells):
            if (
                vol.get(Vec3(ix, story_y, iz)) is not None
                and (vol.get(Vec3(ix, story_y + 1, iz)) is None or vol.get(Vec3(ix, story_y + 1, iz)).id == "minecraft:air")  # type: ignore[union-attr]
                and (vol.get(Vec3(ix, story_y + 2, iz)) is None or vol.get(Vec3(ix, story_y + 2, iz)).id == "minecraft:air")  # type: ignore[union-attr]
            ):
                chosen = Vec3(ix, story_y + 1, iz)
                break
        if chosen is not None:
            upper_targets.append(chosen)
    for t in (*va_targets, *spec.extra_targets):
        if t not in upper_targets:
            upper_targets.append(t)

    all_targets_list: list[Vec3] = [entry_anchor, interior_entry_target]
    for t in upper_targets:
        if t not in all_targets_list:
            all_targets_list.append(t)

    meta = CompiledDistrictBuilding(
        plot_id=plot.plot_id,
        building_id=spec.building_id,
        source_id_prefix=prefix,
        footprint_bounds=footprint_bounds,
        envelope_bounds=envelope_bounds,
        occupied_cells=occupied,
        entry_anchor=entry_anchor,
        upper_targets=tuple(upper_targets),
        all_targets=tuple(all_targets_list),
        structural_source_ids=frozenset(),
        clearances=clearances,
        applied_roles=roles,
        hierarchy_role=plot.hierarchy_role,
        decoration_density=density,
        locked_stair_positions=locks,
    )
    return vol, meta


def _find_exterior_entry_xz(
    entry_anchor: Vec3,
    facing: CardinalFace,
    building_xz: frozenset[tuple[int, int]],
) -> tuple[int, int]:
    """玄関アンカーの屋外側 1 マス（建物フットプリント外）の (x, z) を決定論的に返す。"""
    # まず指定 facing 方向を優先、次に 4 近傍で建物外のセルを探す
    preferred = (facing, *(f for f in ("south", "north", "east", "west") if f != facing))
    for face in preferred:
        d = DIRECTIONS[face]
        cand = (entry_anchor.x + d.x, entry_anchor.z + d.z)
        if cand not in building_xz:
            return cand
    return (entry_anchor.x, entry_anchor.z)


def _route_approach_xz(
    start_xz: tuple[int, int],
    road_xz: set[tuple[int, int]],
    blocked_xz: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    """玄関前から最寄り道路/広場舗装セルまでの決定論的アプローチ経路 (x, z) 列を返す。"""
    if not road_xz:
        return [start_xz]
    target = min(
        road_xz,
        key=lambda p: (abs(p[0] - start_xz[0]) + abs(p[1] - start_xz[1]), p[1], p[0]),
    )
    if start_xz == target:
        return [start_xz]

    def _trace(x_first: bool) -> list[tuple[int, int]]:
        cx, cz = start_xz
        path = [(cx, cz)]
        if x_first:
            step_x = 1 if target[0] > cx else -1
            while cx != target[0]:
                cx += step_x
                path.append((cx, cz))
            step_z = 1 if target[1] > cz else -1
            while cz != target[1]:
                cz += step_z
                path.append((cx, cz))
        else:
            step_z = 1 if target[1] > cz else -1
            while cz != target[1]:
                cz += step_z
                path.append((cx, cz))
            step_x = 1 if target[0] > cx else -1
            while cx != target[0]:
                cx += step_x
                path.append((cx, cz))
        return path

    cand_a = _trace(True)
    cand_b = _trace(False)
    hits_a = sum(1 for p in cand_a if p in blocked_xz and p != start_xz)
    hits_b = sum(1 for p in cand_b if p in blocked_xz and p != start_xz)
    chosen = cand_a if hits_a <= hits_b else cand_b
    return [p for p in chosen if p not in road_xz]


# ---------------------------------------------------------------------------
# メインコンパイラ: compile_district
# ---------------------------------------------------------------------------


def compile_district(
    spec: DistrictSpec,
    *,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
) -> DistrictCompileResult:
    """``DistrictSpec`` から街区全体を決定論的にコンパイルする。"""
    if physical_shapes is None:
        physical_shapes = get_default_physical_shape_registry()

    # ID 一意性検証
    seen_streets: set[str] = set()
    for st in spec.streets:
        if st.street_id in seen_streets:
            raise WorldForgeError(f"重複する street_id です: {st.street_id!r}")
        seen_streets.add(st.street_id)

    seen_plazas: set[str] = set()
    for pl in spec.plazas:
        if pl.plaza_id in seen_plazas:
            raise WorldForgeError(f"重複する plaza_id です: {pl.plaza_id!r}")
        seen_plazas.add(pl.plaza_id)

    seen_plots: set[str] = set()
    for plot in spec.plots:
        if plot.plot_id in seen_plots:
            raise WorldForgeError(f"重複する plot_id です: {plot.plot_id!r}")
        seen_plots.add(plot.plot_id)

    palette = {**DEFAULT_DISTRICT_PALETTE, **dict(spec.palette)}
    ground_y = spec.ground_y
    did = spec.district_id

    volume = BlockVolume()
    street_clearances: list[ClearanceReservation] = []
    building_clearances: list[ClearanceReservation] = []

    # 1. 道路・広場の舗装セルを確定
    street_pavement_map: dict[tuple[int, int], tuple[BlockState, str]] = {}
    plaza_pavement_map: dict[tuple[int, int], tuple[BlockState, str]] = {}

    for st in spec.streets:
        pave_role = "street_pavement" if st.kind == "avenue" else "side_street_pavement"
        pave_block = resolve_role_block(palette, pave_role, "minecraft:cobblestone")
        sid_pave = f"district.{did}.street.{st.street_id}.pavement"
        for xz in _street_pavement_xz(st):
            street_pavement_map.setdefault(xz, (pave_block, sid_pave))
        street_clearances.append(
            ClearanceReservation(
                owner_id=f"district.{did}.street.{st.street_id}",
                kind="street_clearance",
                bounds=_street_clearance_aabb(st, ground_y),
            )
        )

    for pl in spec.plazas:
        pave_block = resolve_role_block(palette, "plaza_pavement", "minecraft:polished_andesite")
        sid_pave = f"district.{did}.plaza.{pl.plaza_id}.pavement"
        for xz in _plaza_pavement_xz(pl):
            plaza_pavement_map[xz] = (pave_block, sid_pave)
        x0, z0 = pl.origin
        w, d = pl.size
        street_clearances.append(
            ClearanceReservation(
                owner_id=f"district.{did}.plaza.{pl.plaza_id}",
                kind="plaza_clearance",
                bounds=AABB(
                    Vec3(x0, ground_y + 1, z0),
                    Vec3(x0 + w - 1, ground_y + pl.clearance_height, z0 + d - 1),
                ),
            )
        )

    all_road_xz: set[tuple[int, int]] = set(street_pavement_map) | set(plaza_pavement_map)

    # 2. 全棟を独立コンパイル（棟間重複検出のため個別占有セルを保全）
    compiled_pairs: list[tuple[PlotSpec, BlockVolume, CompiledDistrictBuilding]] = []
    all_building_footprint_xz: set[tuple[int, int]] = set()
    all_building_envelope_xz: set[tuple[int, int]] = set()

    for plot in spec.plots:
        plot_base_y = plot.base_y if plot.base_y is not None else ground_y
        prefix = f"district.{did}.plot.{plot.plot_id}"
        if plot.building.kind == "authoring_ir":
            b_vol, meta = _compile_authoring_plot(
                plot,
                base_y=plot_base_y,
                prefix=prefix,
                palette=palette,
                enforce_palette=spec.enforce_palette,
                physical_shapes=physical_shapes,
            )
        else:
            b_vol, meta = _compile_compound_plot(
                plot,
                base_y=plot_base_y,
                prefix=prefix,
                palette=palette,
                physical_shapes=physical_shapes,
                enforce_palette=spec.enforce_palette,
            )
        compiled_pairs.append((plot, b_vol, meta))
        building_clearances.extend(meta.clearances)
        for pos in meta.occupied_cells:
            all_building_envelope_xz.add((pos.x, pos.z))
            if pos.y == plot_base_y:
                all_building_footprint_xz.add((pos.x, pos.z))

    # 3. 各棟の entryAnchor から最寄り道路/広場までのアプローチ経路を算出
    approach_map: dict[tuple[int, int], str] = {}
    for plot, _b_vol, meta in compiled_pairs:
        b_xz = frozenset((p.x, p.z) for p in meta.occupied_cells if p.y == (plot.base_y if plot.base_y is not None else ground_y))
        door_face = (
            plot.building.compound.door_face
            if plot.building.kind == "compound_roof" and plot.building.compound is not None
            else plot.facing
        )
        start_xz = _find_exterior_entry_xz(meta.entry_anchor, door_face, b_xz)
        path_xz = _route_approach_xz(start_xz, all_road_xz, all_building_footprint_xz)
        sid_app = f"{meta.source_id_prefix}.approach"
        for xz in path_xz:
            approach_map.setdefault(xz, sid_app)

    # 4. 舗装面（道路・広場・アプローチ）を書き込む
    street_cells: set[Vec3] = set()
    for (x, z), (block, sid) in sorted(street_pavement_map.items()):
        pos = Vec3(x, ground_y, z)
        volume.set(
            pos,
            block,
            CellAttributes(role="street_pavement", element="pavement", source=sid),
            source_id=sid,
        )
        street_cells.add(pos)

    plaza_cells: set[Vec3] = set()
    for (x, z), (block, sid) in sorted(plaza_pavement_map.items()):
        pos = Vec3(x, ground_y, z)
        volume.set(
            pos,
            block,
            CellAttributes(role="plaza_pavement", element="pavement", source=sid),
            source_id=sid,
        )
        plaza_cells.add(pos)

    approach_block = resolve_role_block(palette, "approach_pavement", "minecraft:stone_bricks")
    approach_cells: set[Vec3] = set()
    for (x, z), sid in sorted(approach_map.items()):
        if (x, z) in all_road_xz or (x, z) in all_building_footprint_xz:
            continue
        pos = Vec3(x, ground_y, z)
        volume.set(
            pos,
            approach_block,
            CellAttributes(role="approach_pavement", element="approach", source=sid),
            source_id=sid,
        )
        approach_cells.add(pos)

    # 5. 縁石と堅固面支持の街灯を配置（舗装・アプローチ・建物範囲へは配置しない）
    curb_block = resolve_role_block(palette, "street_curb", "minecraft:stone_bricks")
    no_curb_xz = all_road_xz | set(approach_map) | all_building_footprint_xz
    no_lantern_xz = no_curb_xz | all_building_envelope_xz
    lantern_positions: list[Vec3] = []
    placed_lantern_xz: set[tuple[int, int]] = set()

    def _can_place_lantern(xz: tuple[int, int]) -> bool:
        if xz in no_lantern_xz:
            return False
        # 既存街灯と隣接させない（視認性とフェンス誤連結防止）
        lx, lz = xz
        for ox, oz in placed_lantern_xz:
            if abs(ox - lx) <= 1 and abs(oz - lz) <= 1:
                return False
        return True

    for st in spec.streets:
        if not st.curb:
            continue
        left_curbs, right_curbs = _street_curb_candidates(st)
        sid_curb = f"district.{did}.street.{st.street_id}.curb"
        for xz in (*left_curbs, *right_curbs):
            if xz in no_curb_xz:
                continue
            volume.set(
                Vec3(xz[0], ground_y, xz[1]),
                curb_block,
                CellAttributes(role="street_curb", element="curb", source=sid_curb),
                source_id=sid_curb,
            )

        if st.lantern_spacing > 0:
            lantern_seq = 0
            for side_name, side_curbs in (("left", left_curbs), ("right", right_curbs)):
                if side_name not in st.lantern_sides:
                    continue
                for idx in range(1, len(side_curbs), st.lantern_spacing):
                    xz = side_curbs[idx]
                    if not _can_place_lantern(xz):
                        continue
                    lantern_seq += 1
                    sid_lantern = f"district.{did}.street.{st.street_id}.lantern.{lantern_seq}"
                    _place_street_lantern(
                        volume, xz[0], ground_y, xz[1], source_id=sid_lantern, palette=palette
                    )
                    placed_lantern_xz.add(xz)
                    lantern_positions.append(Vec3(xz[0], ground_y + 4, xz[1]))

    for pl in spec.plazas:
        if not pl.curb:
            continue
        sid_curb = f"district.{did}.plaza.{pl.plaza_id}.curb"
        for xz in _plaza_curb_xz(pl):
            if xz in no_curb_xz:
                continue
            volume.set(
                Vec3(xz[0], ground_y, xz[1]),
                curb_block,
                CellAttributes(role="street_curb", element="curb", source=sid_curb),
                source_id=sid_curb,
            )
        if pl.corner_lanterns:
            x0, z0 = pl.origin
            w, d = pl.size
            corners = ((x0 - 1, z0 - 1), (x0 + w, z0 - 1), (x0 - 1, z0 + d), (x0 + w, z0 + d))
            lantern_seq = 0
            for xz in corners:
                if not _can_place_lantern(xz):
                    continue
                lantern_seq += 1
                sid_lantern = f"district.{did}.plaza.{pl.plaza_id}.lantern.{lantern_seq}"
                _place_street_lantern(
                    volume, xz[0], ground_y, xz[1], source_id=sid_lantern, palette=palette
                )
                placed_lantern_xz.add(xz)
                lantern_positions.append(Vec3(xz[0], ground_y + 4, xz[1]))

    # 6. 全棟ブロックを統合ボリュームへ書き込み
    compiled_buildings: list[CompiledDistrictBuilding] = []
    for _plot, b_vol, meta in compiled_pairs:
        for pos, state in b_vol:
            if state.id == "minecraft:air":
                continue
            volume.set(
                pos,
                state,
                b_vol.attributes(pos),
                source_id=b_vol.source_id_at(pos),
            )
        compiled_buildings.append(meta)

    # 7. 全出力へ扉整合＋AutoStateLinker を適用（sourceId・CellAttributes 完全保持）
    _sync_door_pairs(volume)
    locks = {b.plot_id: b.locked_stair_positions for b in compiled_buildings}
    auto_state_result = AutoStateLinker(runtime_shapes=physical_shapes).apply(
        volume, locked_positions=frozenset().union(*locks.values())
    )

    # 8. 街区道路起点（road_origin）を決定
    if spec.road_origin is not None:
        road_origin = spec.road_origin
    elif street_cells:
        first_road = min(street_cells, key=lambda p: (p.z, p.x))
        road_origin = Vec3(first_road.x, ground_y + 1, first_road.z)
    elif plaza_cells:
        first_plaza = min(plaza_cells, key=lambda p: (p.z, p.x))
        road_origin = Vec3(first_plaza.x, ground_y + 1, first_plaza.z)
    elif compiled_buildings:
        road_origin = compiled_buildings[0].entry_anchor
    else:
        road_origin = Vec3(0, ground_y + 1, 0)

    source_ids = frozenset(
        sid
        for pos, _st in volume
        if (sid := volume.source_id_at(pos)) is not None
    )

    return DistrictCompileResult(
        district_id=did,
        volume=volume,
        ground_y=ground_y,
        palette=palette,
        road_origin=road_origin,
        street_clearances=tuple(street_clearances),
        building_clearances=tuple(building_clearances),
        buildings=tuple(compiled_buildings),
        street_cells=frozenset(street_cells),
        plaza_cells=frozenset(plaza_cells),
        approach_cells=frozenset(approach_cells),
        lantern_positions=tuple(lantern_positions),
        source_ids=source_ids,
        auto_state_result=auto_state_result,
        locked_stairs_by_plot=locks,
    )
