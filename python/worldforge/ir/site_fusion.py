"""WF-32: 街区×大型地形 融合コンパイラ＆統合検証（M3 Fusion）。

傾斜・河川を含む地形 ``Volume``（``terrain.py`` / ``large_terrain.py`` / 既存ワールド）上に、
複数棟（単体コテージ・L字多翼複合屋根棟・高床見張り塔など）を WF-31 ``grade_site`` により
局所勾配に応じた最適方式（``cut_and_fill`` / ``retaining_wall`` / ``stilts`` / ``auto``）で
造成融合し、造成後の統合標高マップ上で WF-32 ``build_terrain_road_network`` により
街区道路起点から河川橋・アプローチ階段経由で全棟の ``entryAnchor`` を接続する。

``verify_terrain_district_fusion`` は以下を一括検証する:
- 全棟に対する WF-31 ``verify_grading``（基礎接地 100%・垂直断崖 0 件・擁壁/束柱正常）
- 棟間実占有セル重複・最小セットバック・道路頭上クリアランス検証
- 街区道路起点から橋・アプローチ階段を経由した全棟 ``entryAnchor`` および上階ターゲットへの
  ``verify_traversal(..., allow_vertical_movement=True)`` 到達率 100% 検証
- 橋・階段・街灯・建物の接地連結性・擬似浮遊・禁止ブロック・バニラ生存検証
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from worldforge.blockdata.geometry import contact_pixels
from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.contracts.types import (
    BlockPhysicalShape,
    ViolationItem,
    ViolationReport,
)
from worldforge.ir.auto_state import AutoStateLinker, AutoStateResult
from worldforge.ir.compound_roof import RoofWing, wing_footprint
from worldforge.ir.district import (
    DEFAULT_DISTRICT_PALETTE,
    CompiledDistrictBuilding,
    PlotSpec,
    _compile_authoring_plot,
    _compile_compound_plot,
    _find_exterior_entry_xz,
    _sync_door_pairs,
    _variation_seed,
)
from worldforge.ir.grading import (
    GradingResult,
    GradingStrategy,
    SurfaceHeightmap,
    extract_surface_heightmap,
    grade_site,
    is_structural_solid_block,
    resolve_footprint_mask,
)
from worldforge.ir.palette_resolver import (
    MaterialPaletteResolver,
    PaletteIntent,
    ResolvedPalette,
    ResolvedSlot,
    SlotIntent,
    validate_layer_group_mixing,
)
from worldforge.ir.schema import ClearanceReservation
from worldforge.ir.terrain_roads import (
    DEFAULT_TERRAIN_ROAD_PALETTE,
    RoadRouteSpec,
    TerrainRoadNetworkResult,
    build_terrain_road_network,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION
from worldforge.storage.volume import BlockVolume, Volume

if TYPE_CHECKING:
    from worldforge.verify.contact import VisualShapeCache

_AIR_NAMES = frozenset({"air", "cave_air", "void_air"})

_FUSION_CODE_ORDER: dict[str, int] = {
    "UNGROUNDED_FOUNDATION": 0,
    "ARTIFICIAL_CLIFF_SEAM": 1,
    "RETAINING_WALL_GAP": 2,
    "STILT_PIER_UNGROUNDED": 3,
    "BRIDGE_PIER_UNGROUNDED": 4,
    "BUILDING_OVERLAP": 5,
    "BUILDING_CELL_CORRUPTED": 6,
    "SETBACK_VIOLATION": 7,
    "FUSION_ROAD_CLEARANCE_INTRUSION": 8,
    "FUSION_ROAD_UNREACHABLE": 9,
    "UNGROUNDED_COMPONENT": 10,
    "EDGE_OR_POINT_ONLY_CONTACT": 11,
    "CLEARANCE_INTRUSION": 12,
    "FORBIDDEN_BLOCK_POLICY": 13,
    "VANILLA_SURVIVAL_VIOLATION": 14,
}


@dataclass(frozen=True, slots=True)
class TerrainEnvironmentProfile:
    """造成前の陸域地質・地表色と、全有効列中の水面率・陸域中の積雪氷率。"""

    dominant_geology: str
    surface_oklab: tuple[float, float, float] | None
    water_ratio: float
    cold_ratio: float

    @property
    def local_masonry(self) -> str:
        return {
            "deepslate": "minecraft:deepslate_bricks",
            "blackstone": "minecraft:polished_blackstone_bricks",
            "sandstone": "minecraft:sandstone",
            "red_sandstone": "minecraft:red_sandstone",
        }.get(self.dominant_geology, "minecraft:stone_bricks")


def extract_terrain_environment_profile(
    terrain_volume: Volume,
    surface_heightmap: SurfaceHeightmap,
    *,
    bounds: AABB | None = None,
    block_index: BlockIndex | None = None,
) -> TerrainEnvironmentProfile:
    """水底を除く表層3段で岩種を集計し、地表の上面色が得られる列から中央値を求める。"""
    index = block_index if block_index is not None else default_block_index()
    surface = surface_heightmap
    rocks: Counter[str] = Counter()
    colors = []
    land = water = cold = 0
    for iz, ix in np.ndindex(surface.heights.shape):
        x, z = surface.origin_x + ix, surface.origin_z + iz
        h = surface.height_at(x, z)
        wet = surface.is_water_at(x, z)
        top = surface.water_level_at(x, z) if wet else h
        if top < surface.min_y or (bounds and not bounds.contains(Vec3(x, top, z))):
            continue
        if wet:
            water += 1
            continue
        land += 1
        above = Vec3(x, h + 1, z)
        cover = terrain_volume.get(above) if bounds is None or bounds.contains(above) else None
        snowy = cover is not None and cover.id == "minecraft:snow"
        for y in range(h, h - 3, -1):
            if y < surface.min_y or (bounds and y < bounds.min.y):
                break
            state = terrain_volume.get(Vec3(x, y, z))
            if state is None:
                continue
            name = state.id.partition(":")[2]
            rec = index.get(state.id)
            if "deepslate" in name:
                rocks["deepslate"] += 1
                rec = rec or index.get("minecraft:cobbled_deepslate")
            elif "blackstone" in name or name == "basalt":
                rocks["blackstone"] += 1
            elif name.endswith("sandstone"):
                rocks["red_sandstone" if name.endswith("red_sandstone") else "sandstone"] += 1
            elif name in ("stone", "andesite", "granite", "diorite", "tuff", "cobblestone"):
                rocks["stone"] += 1
            if y == h:
                snowy |= name in ("snow_block", "powder_snow", "ice", "packed_ice", "blue_ice")
                if rec and (color := rec.face_oklab.get("top")) is not None:
                    colors.append(color)
        cold += snowy
    median = tuple(map(float, np.median(colors, axis=0))) if colors else None
    return TerrainEnvironmentProfile(
        rocks.most_common(1)[0][0] if rocks else "stone",
        median, water / max(1, land + water), cold / max(1, land),
    )


@dataclass(frozen=True, slots=True)
class HarmonizedDistrictPalette:
    """棟別 IR へ渡す意図、混色検査用の解決結果、道路を含む適用ロール。"""

    intent: PaletteIntent
    resolved: ResolvedPalette
    roles: Mapping[str, str]


def resolve_harmonized_district_palette(
    env_profile: TerrainEnvironmentProfile,
    *,
    theme: str | None = None,
    seed: int = 0,
    overrides: Mapping[str, str] | None = None,
) -> HarmonizedDistrictPalette:
    """現地の石積みに明るい木壁と暗い屋根を合わせる。明示ロールを最後に優先する。"""
    overrides = overrides or {}
    light = env_profile.surface_oklab[0] if env_profile.surface_oklab else 0.6
    wall = "birch_planks" if light < 0.55 or env_profile.cold_ratio > 0.25 else "oak_planks"
    masonry = overrides.get("foundation", env_profile.local_masonry)
    sandstone = masonry in ("minecraft:sandstone", "minecraft:red_sandstone")
    intent = PaletteIntent(
        theme=theme or "medieval",
        seed_offset=seed,
        weathering=0.2 + 0.5 * env_profile.water_ratio,
        foundation=(
            SlotIntent(material="stone", sub_material=masonry.partition(":")[2])
            if sandstone else SlotIntent(fixed_block=masonry)
        ),
        wall=SlotIntent(fixed_block=overrides.get("wall", f"minecraft:{wall}")),
        roof=SlotIntent(fixed_block=overrides.get("roof", "minecraft:polished_blackstone_bricks")),
        decor=SlotIntent(fixed_block=overrides.get("trim", "minecraft:stone_bricks")),
    )
    resolved = MaterialPaletteResolver().resolve(intent)
    if sandstone:
        # 代表索引に砂岩がないため、再解決可能な材質指定と施工用の単材層を分ける。
        slab = f"{masonry}_slab"
        foundation = ResolvedSlot(
            slot="foundation", primary=masonry, variations=(), damp_layers=(), top_layers=(),
            family_variants={"full": masonry, "slab": slab, "stairs": f"{masonry}_stairs"},
            mixing_report=validate_layer_group_mixing((masonry,)),
        )
        resolved = replace(
            resolved, foundation=foundation,
            roles={**resolved.roles, "foundation": masonry, "door_step": slab},
        )
    roles = {
        **resolved.roles,
        # 代表索引に深層岩レンガのハーフがない場合も、玄関の段差は半ブロックに保つ。
        "door_step": (
            "minecraft:deepslate_brick_slab"
            if resolved.foundation.primary == "minecraft:deepslate_bricks" else resolved.roles["door_step"]
        ),
        "street_curb": resolved.foundation.primary,
        "road_curb": resolved.foundation.primary,
        "roof_backing_full": resolved.roof.primary,
        "roof_valley_backing": resolved.roof.primary,
        "dormer_wall": resolved.wall.primary,
        **overrides,
    }
    return HarmonizedDistrictPalette(intent, resolved, roles)


@dataclass(frozen=True, slots=True)
class FusedBuildingPlacement:
    """地形上へ造成融合配置する単一棟の仕様。"""

    plot: PlotSpec
    strategy: GradingStrategy = "auto"
    target_y: int | None = None
    pad_margin: int = 1
    max_slope_ratio: int = 1
    stilt_spacing: int = 4
    enable_vegetation: bool = True
    road_width: int = 3
    road_clearance_height: int = 4


@dataclass(frozen=True, slots=True)
class SiteFusionSpec:
    """街区×大型地形 融合コンパイル仕様。"""

    fusion_id: str
    terrain_volume: Volume
    placements: tuple[FusedBuildingPlacement, ...]
    road_origin_xz: tuple[int, int] | None = None
    road_origin_y: int | None = None
    palette: Mapping[str, str] = field(default_factory=dict)
    road_palette: Mapping[str, str] = field(default_factory=dict)
    enforce_palette: bool = True
    road_width: int = 3
    road_clearance_height: int = 4
    lantern_spacing: int = 8
    seed: int = 0
    bounds: AABB | None = None
    harmonize_palette: bool = False
    theme: str | None = None

    def __post_init__(self) -> None:
        if not self.fusion_id:
            raise WorldForgeError("SiteFusionSpec.fusion_id は空でない文字列である必要があります")
        if not self.placements:
            raise WorldForgeError("SiteFusionSpec.placements は 1 棟以上指定する必要があります")
        if self.road_width < 1:
            raise WorldForgeError(f"SiteFusionSpec.road_width は 1 以上である必要があります: {self.road_width}")
        if self.road_clearance_height < 3:
            raise WorldForgeError(
                f"SiteFusionSpec.road_clearance_height は 3 以上である必要があります: {self.road_clearance_height}"
            )


@dataclass(frozen=True, slots=True)
class FusedBuildingRecord:
    """造成・配置・道路接続が完了した 1 棟の融合メタデータ。"""

    plot_id: str
    building_id: str
    building: CompiledDistrictBuilding
    grading: GradingResult
    pre_grading_heightmap: np.ndarray
    approach_goal_xz: tuple[int, int]
    building_volume: BlockVolume


@dataclass(frozen=True, slots=True)
class SiteFusionResult:
    """``compile_terrain_district_fusion`` の統合出力。"""

    fusion_id: str
    volume: BlockVolume
    natural_surface: SurfaceHeightmap
    graded_heightmap: np.ndarray
    buildings: tuple[FusedBuildingRecord, ...]
    road_network: TerrainRoadNetworkResult
    road_origin: Vec3
    road_clearances: tuple[ClearanceReservation, ...]
    building_clearances: tuple[ClearanceReservation, ...]
    source_ids: frozenset[str]
    auto_state_result: AutoStateResult
    locked_stairs_by_plot: Mapping[str, frozenset[Vec3]] = field(default_factory=dict)
    environment: TerrainEnvironmentProfile | None = None
    harmonized_palette: HarmonizedDistrictPalette | None = None
    road_palette: Mapping[str, str] = field(default_factory=dict)


def _clone_volume(volume: Volume) -> BlockVolume:
    out = BlockVolume()
    for pos, state in volume:
        out.set(pos, state, volume.attributes(pos), source_id=volume.source_id_at(pos))
    return out


def _plot_footprint_cells(plot: PlotSpec) -> frozenset[tuple[int, int]]:
    """PlotSpec から建物 2D フットプリント XZ 集合を算出する。"""
    spec = plot.building
    ox, oz = plot.origin
    if spec.kind == "compound_roof" and spec.compound is not None:
        cfg = spec.compound
        shifted = tuple(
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
        return wing_footprint(shifted)

    # authoring_ir: buildings[0].size があればそちらを優先、なければ plot.size
    w, d = plot.size
    if spec.authoring_ir is not None:
        raw_buildings = spec.authoring_ir.get("buildings")
        if isinstance(raw_buildings, Sequence) and raw_buildings:
            b0 = raw_buildings[0]
            if isinstance(b0, Mapping):
                sz = b0.get("size")
                if isinstance(sz, Sequence) and len(sz) == 2:
                    w, d = int(sz[0]), int(sz[1])
                orig = b0.get("origin")
                if isinstance(orig, Sequence) and len(orig) == 2:
                    ox, oz = int(orig[0]), int(orig[1])
    return resolve_footprint_mask((ox, oz, w, d))


def _default_road_origin_xz(
    surface: SurfaceHeightmap,
    blocked_xz: frozenset[tuple[int, int]],
) -> tuple[int, int]:
    """明示指定がない場合、非水没・非障害物の南西側平坦セルを街区道路起点に選ぶ。"""
    ox, oz = surface.origin_x, surface.origin_z
    for lz in range(2, surface.size_z - 2):
        for lx in range(2, surface.size_x - 2):
            wx, wz = ox + lx, oz + lz
            if surface.water_mask[lz, lx] or (wx, wz) in blocked_xz:
                continue
            return (wx, wz)
    return (ox + 1, oz + 1)


def compile_terrain_district_fusion(
    spec: SiteFusionSpec,
    *,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    project_root: Path | None = None,
) -> SiteFusionResult:
    """傾斜・河川付き地形上へ複数棟の造成融合＋等高線街路・橋・階段ネットワークを構築する。"""
    if physical_shapes is None:
        physical_shapes = get_default_physical_shape_registry()

    seen_plots: set[str] = set()
    for p in spec.placements:
        if p.plot.plot_id in seen_plots:
            raise WorldForgeError(f"重複する plot_id です: {p.plot.plot_id!r}")
        seen_plots.add(p.plot.plot_id)

    natural_surface = extract_surface_heightmap(spec.terrain_volume, bounds=spec.bounds)
    work_vol = _clone_volume(spec.terrain_volume)
    current_hmap = natural_surface.heights.copy()
    current_wmask = natural_surface.water_mask.copy()
    current_wlevel = natural_surface.water_level.copy()
    ox, oz, min_y = natural_surface.origin_x, natural_surface.origin_z, natural_surface.min_y

    palette = {**DEFAULT_DISTRICT_PALETTE, **dict(spec.palette)}
    road_palette = {**DEFAULT_TERRAIN_ROAD_PALETTE, **dict(spec.road_palette)}
    environment = harmony = None
    if spec.harmonize_palette:
        environment = extract_terrain_environment_profile(spec.terrain_volume, natural_surface, bounds=spec.bounds)
        harmony = resolve_harmonized_district_palette(
            environment, theme=spec.theme, seed=spec.seed, overrides=spec.palette,
        )
        palette.update(harmony.roles)
        if "road_curb" not in spec.road_palette:
            road_palette["road_curb"] = harmony.roles["road_curb"]

    building_records: list[FusedBuildingRecord] = []
    all_building_occupied: set[Vec3] = set()
    all_building_footprint_xz: set[tuple[int, int]] = set()
    all_building_clearances: list[ClearanceReservation] = []

    # 1. 各棟を WF-31 grade_site で局所勾配に応じた最適方式により造成し、pad_y + 1 へ融合配置
    for idx, placement in enumerate(spec.placements):
        plot = placement.plot
        if plot.hierarchy_role != "standard" and plot.variation_seed is None:
            plot = replace(plot, variation_seed=spec.seed + _variation_seed(plot))
        fp_cells = _plot_footprint_cells(plot)
        pre_hmap = current_hmap.copy()

        # 現時点の地形標高・水域を使って敷地造成
        surface_now = SurfaceHeightmap(
            origin_x=ox,
            origin_z=oz,
            min_y=min_y,
            max_y=natural_surface.max_y,
            heights=current_hmap,
            water_mask=current_wmask,
            water_level=current_wlevel,
        )
        grading_res = grade_site(
            fp_cells,
            volume=work_vol,
            heightmap=surface_now,
            strategy=placement.strategy,
            target_y=placement.target_y,
            pad_margin=placement.pad_margin,
            max_slope_ratio=placement.max_slope_ratio,
            stilt_spacing=placement.stilt_spacing,
            enable_vegetation=placement.enable_vegetation,
            seed=spec.seed + idx * 97,
            protected_positions=all_building_occupied,
        )
        work_vol = grading_res.volume
        current_hmap = grading_res.heightmap.copy()
        current_wmask = grading_res.water_mask.copy()

        base_y = grading_res.building_base_y  # pad_y + 1
        prefix = f"site.fusion.{spec.fusion_id}.plot.{plot.plot_id}"
        if plot.building.kind == "authoring_ir":
            b_vol, meta = _compile_authoring_plot(
                plot,
                palette_intent=harmony.intent if harmony else None,
                base_y=base_y,
                prefix=prefix,
                palette=palette,
                enforce_palette=spec.enforce_palette,
                physical_shapes=physical_shapes,
                project_root=project_root,
            )
        else:
            b_vol, meta = _compile_compound_plot(
                plot,
                base_y=base_y,
                prefix=prefix,
                palette=palette,
                physical_shapes=physical_shapes,
                enforce_palette=spec.enforce_palette,
            )

        # 建物セルを統合ボリュームへ書き込み
        for pos, state in b_vol:
            if state.id.partition(":")[2] in _AIR_NAMES:
                continue
            work_vol.set(
                pos,
                state,
                b_vol.attributes(pos),
                source_id=b_vol.source_id_at(pos),
            )

        door_face = (
            plot.building.compound.door_face
            if plot.building.kind == "compound_roof" and plot.building.compound is not None
            else plot.facing
        )
        approach_goal_xz = _find_exterior_entry_xz(meta.entry_anchor, door_face, fp_cells)

        all_building_occupied.update(meta.occupied_cells)
        all_building_footprint_xz.update(fp_cells)
        if spec.harmonize_palette or plot.hierarchy_role != "standard":
            # 台輪・持送りなど、建物本体から道路の頭上空間へ張り出す部分を避ける。
            clearance = max(spec.road_clearance_height, placement.road_clearance_height)
            all_building_footprint_xz.update(
                (p.x, p.z) for p in meta.occupied_cells if p.y <= base_y + clearance
            )
        all_building_clearances.extend(meta.clearances)

        building_records.append(
            FusedBuildingRecord(
                plot_id=plot.plot_id,
                building_id=plot.building.building_id,
                building=meta,
                grading=grading_res,
                pre_grading_heightmap=pre_hmap,
                approach_goal_xz=approach_goal_xz,
                building_volume=b_vol,
            )
        )

    # 2. 造成後の統合標高マップ上で街区道路起点から河川橋・アプローチ階段経由で全棟玄関を接続
    blocked_xz: set[tuple[int, int]] = set(all_building_footprint_xz)
    approach_goals = {rec.approach_goal_xz for rec in building_records}
    blocked_xz -= approach_goals

    road_origin_xz = (
        spec.road_origin_xz
        if spec.road_origin_xz is not None
        else _default_road_origin_xz(natural_surface, frozenset(blocked_xz))
    )
    blocked_xz.discard(road_origin_xz)

    route_specs: list[RoadRouteSpec] = []
    for placement, rec in zip(spec.placements, building_records, strict=True):
        # 玄関ドア下半分 entry_anchor.y に対し、玄関前路面天端は entry_anchor.y - 1 (= base_y)
        goal_y = rec.building.entry_anchor.y - 1
        route_specs.append(
            RoadRouteSpec(
                road_id=f"to_{rec.plot_id}",
                start=road_origin_xz,
                goal=rec.approach_goal_xz,
                width=min(spec.road_width, placement.road_width),
                start_y=spec.road_origin_y,
                goal_y=goal_y,
                clearance_height=max(spec.road_clearance_height, placement.road_clearance_height),
                lantern_spacing=spec.lantern_spacing,
                place_curbs=True,
                place_lanterns=True,
            )
        )

    graded_surface = SurfaceHeightmap(
        origin_x=ox,
        origin_z=oz,
        min_y=min_y,
        max_y=max(natural_surface.max_y, (work_vol.bounds().max.y if work_vol.bounds() else natural_surface.max_y)),
        heights=current_hmap,
        water_mask=current_wmask,
        water_level=current_wlevel,
    )

    road_network = build_terrain_road_network(
        work_vol,
        route_specs,
        heightmap=graded_surface,
        blocked_mask=blocked_xz,
        building_occupied=all_building_occupied,
        palette=road_palette,
        seed=spec.seed + 7919,
        apply_auto_state=False,
        physical_shapes=physical_shapes,
    )
    final_vol = road_network.volume

    # 3. 全出力へ扉整合＋AutoStateLinker を一括適用（sourceId・CellAttributes 完全保持）
    _sync_door_pairs(final_vol)
    locks = {r.plot_id: r.building.locked_stair_positions for r in building_records}
    auto_state_result = AutoStateLinker(runtime_shapes=physical_shapes).apply(
        final_vol, locked_positions=frozenset().union(*locks.values())
    )

    # 最終ボリューム参照を持つ FusedBuildingRecord へ更新
    finalized_records = tuple(
        FusedBuildingRecord(
            plot_id=rec.plot_id,
            building_id=rec.building_id,
            building=rec.building,
            grading=GradingResult(
                volume=final_vol,
                heightmap=rec.grading.heightmap,
                origin_x=rec.grading.origin_x,
                origin_z=rec.grading.origin_z,
                min_y=rec.grading.min_y,
                water_mask=rec.grading.water_mask,
                strategy=rec.grading.strategy,
                pad_y=rec.grading.pad_y,
                footprint_cells=rec.grading.footprint_cells,
                pad_cells=rec.grading.pad_cells,
                foundation_contact_cells=rec.grading.foundation_contact_cells,
                retaining_wall_cells=rec.grading.retaining_wall_cells,
                stilt_cells=rec.grading.stilt_cells,
                vegetation_cells=rec.grading.vegetation_cells,
                modified_bounds=rec.grading.modified_bounds,
                source_ids=rec.grading.source_ids,
                cut_volume=rec.grading.cut_volume,
                fill_volume=rec.grading.fill_volume,
                building_offset_y=rec.grading.building_offset_y,
            ),
            pre_grading_heightmap=rec.pre_grading_heightmap,
            approach_goal_xz=rec.approach_goal_xz,
            building_volume=rec.building_volume,
        )
        for rec in building_records
    )

    all_sids = frozenset(
        sid
        for pos, _st in final_vol
        if (sid := final_vol.source_id_at(pos)) is not None
    )

    return SiteFusionResult(
        fusion_id=spec.fusion_id,
        volume=final_vol,
        natural_surface=natural_surface,
        graded_heightmap=road_network.heightmap,
        buildings=finalized_records,
        road_network=road_network,
        road_origin=road_network.road_origin,
        road_clearances=road_network.clearances,
        building_clearances=tuple(all_building_clearances),
        source_ids=all_sids,
        auto_state_result=auto_state_result,
        locked_stairs_by_plot=locks,
        environment=environment,
        harmonized_palette=harmony,
        road_palette=road_palette,
    )


def _detect_building_cell_integrity(
    result: SiteFusionResult,
) -> list[ViolationItem]:
    """最終統合 ``Volume`` 上に各棟の期待占有セルと所有元 ``sourceId`` が欠損なく残っているか照合する。"""
    vol = result.volume
    violations: list[ViolationItem] = []
    for idx, rec in enumerate(result.buildings, start=1):
        corrupted: list[Vec3] = []
        for pos, expected_state in rec.building_volume:
            if expected_state.id.partition(":")[2] in _AIR_NAMES:
                continue
            expected_sid = rec.building_volume.source_id_at(pos)
            actual_state = vol.get(pos)
            actual_sid = vol.source_id_at(pos)
            if (
                actual_state is None
                or actual_state.id.partition(":")[2] in _AIR_NAMES
                or actual_state.id != expected_state.id
                or actual_sid != expected_sid
            ):
                corrupted.append(pos)
        if corrupted:
            ordered = tuple(sorted(set(corrupted), key=lambda p: (p.y, p.z, p.x)))
            bounds = AABB.from_points(ordered)
            assert bounds is not None
            violations.append(
                ViolationItem(
                    violation_id=f"building_cell_corrupted_{idx}",
                    badge=f"V{idx}",
                    code="BUILDING_CELL_CORRUPTED",
                    severity="error",
                    source_id=rec.building.source_id_prefix,
                    bounds=bounds,
                    cells=ordered,
                    message=(
                        f"区画 {rec.plot_id!r} ({rec.building_id}) の期待占有セルのうち "
                        f"{len(ordered)} 箇所が最終統合 Volume 上で欠損または他要素に上書きされています。"
                    ),
                )
            )
    return violations


def _detect_bridge_pier_ungrounded(
    result: SiteFusionResult,
    *,
    physical_shapes: Mapping[str, BlockPhysicalShape],
    shape_cache: VisualShapeCache,
) -> list[ViolationItem]:
    """計画済み全橋脚列が河床の堅固な自然地盤まで鉛直連続接地していることを個別検証する。"""
    rn = result.road_network
    vol = result.volume
    surf = result.natural_surface

    columns: list[tuple[int, int, int]] = list(rn.bridge_pier_columns)
    if not columns and rn.bridge_pier_cells:
        by_xz: dict[tuple[int, int], int] = {}
        for p in rn.bridge_pier_cells:
            by_xz[(p.x, p.z)] = max(by_xz.get((p.x, p.z), p.y), p.y + 1)
        columns = [(x, z, deck_y) for (x, z), deck_y in sorted(by_xz.items())]

    if not columns:
        return []

    bad_cells: set[Vec3] = set()
    for x, z, deck_y in columns:
        if not surf.contains_xz(x, z):
            continue
        nat_y = surf.height_at(x, z)
        if deck_y - 1 < nat_y:
            continue
        # 河床の自然地盤自体が上面堅固であること
        bed_pos = Vec3(x, nat_y, z)
        bed_state = vol.get(bed_pos)
        if not is_structural_solid_block(bed_state, physical_shapes=physical_shapes):
            bad_cells.add(bed_pos)
            continue
        # nat_y .. deck_y - 1 まで鉛直連続に上面堅固かつ面接触していること
        for y in range(nat_y + 1, deck_y):
            p = Vec3(x, y, z)
            cur_st = vol.get(p)
            below_st = vol.get(Vec3(x, y - 1, z))
            if (
                not is_structural_solid_block(cur_st, physical_shapes=physical_shapes)
                or not is_structural_solid_block(below_st, physical_shapes=physical_shapes)
                or contact_pixels(shape_cache.get(below_st), "up", shape_cache.get(cur_st)) <= 0
            ):
                bad_cells.add(p)
                break

    if not bad_cells:
        return []

    ordered = tuple(sorted(bad_cells, key=lambda p: (p.y, p.z, p.x)))
    bounds = AABB.from_points(ordered)
    assert bounds is not None
    bridge_sid = next((s for s in sorted(rn.source_ids) if ".bridge" in s), "site.road.bridge")
    return [
        ViolationItem(
            violation_id="bridge_pier_ungrounded_1",
            badge="V1",
            code="BRIDGE_PIER_UNGROUNDED",
            severity="error",
            source_id=bridge_sid,
            bounds=bounds,
            cells=ordered,
            message=(
                f"橋脚列が河床の堅固な自然地盤まで鉛直連続接地していない箇所が "
                f"{len(ordered)} 箇所検出されました。"
            ),
        )
    ]


def _detect_fusion_road_unreachable(
    result: SiteFusionResult,
    *,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    allow_vertical_movement: bool = True,
) -> list[ViolationItem]:
    """街区道路起点から橋・アプローチ階段経由で全棟 entryAnchor および上階ターゲットへの到達性を検証する。

    全体 Volume 到達性に加え、生成した街路・橋・アプローチ階段・各棟接続面上での連続到達も検証し、
    橋・道路破断時の自然地形迂回によるすり抜けを防止する。
    """
    target_owner: dict[Vec3, tuple[FusedBuildingRecord, str]] = {}
    ordered_targets: list[Vec3] = []
    entry_targets: list[Vec3] = []
    for rec in result.buildings:
        entry_targets.append(rec.building.entry_anchor)
        for tgt in rec.building.all_targets:
            if tgt not in target_owner:
                role = "entryAnchor" if tgt == rec.building.entry_anchor else "上階/室内ターゲット"
                target_owner[tgt] = (rec, role)
                ordered_targets.append(tgt)

    if not ordered_targets:
        return []

    from worldforge.verify.traversal import verify_traversal

    raw = verify_traversal(
        result.volume,
        entry_anchor=result.road_origin,
        targets=ordered_targets,
        physical_shapes=physical_shapes,
        allow_vertical_movement=allow_vertical_movement,
    )
    reported_targets: set[Vec3] = set()
    violations: list[ViolationItem] = []
    for item in raw:
        tgt = item.cells[0]
        reported_targets.add(tgt)
        owner = target_owner.get(tgt)
        idx = len(violations) + 1
        if owner is not None:
            rec, role = owner
            sid = item.source_id or rec.building.source_id_prefix
            msg = (
                f"街区道路起点 {result.road_origin} から区画 {rec.plot_id!r} ({rec.building_id}) の"
                f" {role} {tgt} へ橋・アプローチ階段経由で通行到達できません。"
            )
        else:
            sid = item.source_id
            msg = f"街区道路起点 {result.road_origin} から目標座標 {tgt} へ通行到達できません。"
        violations.append(
            ViolationItem(
                violation_id=f"fusion_road_unreachable_{idx}",
                badge=f"V{idx}",
                code="FUSION_ROAD_UNREACHABLE",
                severity="error",
                source_id=sid,
                bounds=item.bounds,
                cells=item.cells,
                message=msg,
            )
        )

    # 生成した街路・橋・アプローチ階段・各棟接続面のみを抽出した回廊 Volume 上での連続到達検証
    rn = result.road_network
    corridor_xz: set[tuple[int, int]] = {
        (p.x, p.z)
        for p in (*rn.paving_cells, *rn.stair_cells, *rn.bridge_cells)
    }
    for seg in rn.segments:
        corridor_xz.update((p.x, p.z) for p in seg.curb_cells)
    corridor_xz.add((result.road_origin.x, result.road_origin.z))
    for rec in result.buildings:
        corridor_xz.add(rec.approach_goal_xz)
        corridor_xz.update((p.x, p.z) for p in rec.building.occupied_cells)

    corridor_vol = BlockVolume()
    for pos, state in result.volume:
        if (pos.x, pos.z) in corridor_xz:
            corridor_vol.set(
                pos,
                state,
                result.volume.attributes(pos),
                source_id=result.volume.source_id_at(pos),
            )

    remaining_entries = [t for t in entry_targets if t not in reported_targets]
    if remaining_entries:
        corridor_raw = verify_traversal(
            corridor_vol,
            entry_anchor=result.road_origin,
            targets=remaining_entries,
            physical_shapes=physical_shapes,
            allow_vertical_movement=allow_vertical_movement,
        )
        for item in corridor_raw:
            tgt = item.cells[0]
            if tgt in reported_targets:
                continue
            reported_targets.add(tgt)
            owner = target_owner.get(tgt)
            idx = len(violations) + 1
            if owner is not None:
                rec, role = owner
                sid = item.source_id or rec.building.source_id_prefix
                msg = (
                    f"生成された街路・橋・アプローチ階段上のみで起点 {result.road_origin} から"
                    f"区画 {rec.plot_id!r} ({rec.building_id}) の {role} {tgt} へ連続到達できません。"
                )
            else:
                sid = item.source_id
                msg = f"生成街路上で目標座標 {tgt} へ連続到達できません。"
            violations.append(
                ViolationItem(
                    violation_id=f"fusion_road_unreachable_{idx}",
                    badge=f"V{idx}",
                    code="FUSION_ROAD_UNREACHABLE",
                    severity="error",
                    source_id=sid,
                    bounds=item.bounds,
                    cells=item.cells,
                    message=msg,
                )
            )

    return violations


def _detect_fusion_road_clearance_intrusions(
    result: SiteFusionResult,
    *,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
) -> list[ViolationItem]:
    """道路頭上クリアランス予約箱への障害物侵入を検出する。"""
    if not result.road_clearances:
        return []
    from worldforge.verify.clearance import detect_clearance_intrusions

    raw = detect_clearance_intrusions(
        result.volume,
        [(c.owner_id, c.kind, c.bounds) for c in result.road_clearances],
        physical_shapes=physical_shapes,
    )
    return [
        ViolationItem(
            violation_id=f"fusion_road_clearance_intrusion_{idx}",
            badge=f"V{idx}",
            code="FUSION_ROAD_CLEARANCE_INTRUSION",
            severity="error",
            source_id=item.source_id,
            bounds=item.bounds,
            cells=item.cells,
            message=f"道路頭上クリアランス侵入: {item.message}",
        )
        for idx, item in enumerate(raw, start=1)
    ]


def verify_terrain_district_fusion(
    fusion_result: SiteFusionResult,
    *,
    min_setback: int = 2,
    max_natural_step: int = 2,
    allow_vertical_movement: bool = True,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    min_contact_pixels: int | None = None,
    revision: int = 1,
    minecraft_version: str = DEFAULT_MINECRAFT_VERSION,
) -> ViolationReport:
    """街区×大型地形融合結果 ``SiteFusionResult`` を総合検証し ``ViolationReport`` を返す。"""
    from worldforge.verify.clearance import detect_clearance_intrusions
    from worldforge.verify.connectivity import detect_ungrounded_components
    from worldforge.verify.contact import (
        DEFAULT_CONTACT_PIXEL_THRESHOLD,
        VisualShapeCache,
        analyze_contacts,
        detect_edge_or_point_only_contacts,
        extract_non_air_cells,
    )
    from worldforge.verify.district_verify import (
        detect_building_overlap_and_setback,
        detect_district_hierarchy,
        detect_environment_disharmony,
    )
    from worldforge.verify.engine import (
        _default_visual_shape_resolver,
        suggest_camera_for_violation,
    )
    from worldforge.verify.grading_verify import verify_grading
    from worldforge.verify.semantic import (
        detect_forbidden_blocks,
        detect_vanilla_survival_violations,
    )

    if physical_shapes is None:
        physical_shapes = get_default_physical_shape_registry()
    if min_contact_pixels is None:
        min_contact_pixels = DEFAULT_CONTACT_PIXEL_THRESHOLD

    vol = fusion_result.volume
    shape_cache = VisualShapeCache(
        lambda state: _default_visual_shape_resolver(state, physical_shapes)
    )
    cells = extract_non_air_cells(vol, shape_cache)
    occupied_positions = set(cells[0].keys())

    raw_violations: list[ViolationItem] = []

    # 1. 全棟に対する WF-31 verify_grading（基礎接地 100%・垂直断崖 0 件・擁壁/束柱正常）
    # 他棟の擁壁/束柱・道路橋脚の列は他要素の構造物であり、当該棟の ARTIFICIAL_CLIFF_SEAM 対象外
    road_structure_xz: set[tuple[int, int]] = set()
    rn = fusion_result.road_network
    for p in (*rn.paving_cells, *rn.stair_cells, *rn.bridge_cells, *rn.bridge_pier_cells, *rn.railing_cells):
        road_structure_xz.add((p.x, p.z))

    for rec in fusion_result.buildings:
        g_report = verify_grading(
            rec.grading,
            natural_heightmap=rec.pre_grading_heightmap,
            building_volume=rec.building_volume,
            max_natural_step=max_natural_step,
            physical_shapes=physical_shapes,
            build_id=f"{fusion_result.fusion_id}:{rec.plot_id}",
            revision=revision,
            minecraft_version=minecraft_version,
        )
        mod_bounds = rec.grading.modified_bounds
        for v in g_report.violations:
            if v.code == "ARTIFICIAL_CLIFF_SEAM":
                # 当該棟の造成変更範囲内かつ道路/橋構造外の断崖セルのみを残す
                own_cells = tuple(
                    c
                    for c in v.cells
                    if (c.x, c.z) not in road_structure_xz
                    and (
                        mod_bounds is None
                        or (
                            mod_bounds.min.x - 1 <= c.x <= mod_bounds.max.x + 1
                            and mod_bounds.min.z - 1 <= c.z <= mod_bounds.max.z + 1
                        )
                    )
                )
                if not own_cells:
                    continue
                own_bounds = AABB.from_points(own_cells)
                assert own_bounds is not None
                raw_violations.append(
                    ViolationItem(
                        violation_id=f"{rec.plot_id}_{v.violation_id}",
                        badge=v.badge,
                        code=v.code,
                        severity=v.severity,
                        source_id=v.source_id,
                        bounds=own_bounds,
                        cells=own_cells,
                        message=f"[区画 {rec.plot_id}] {v.message}",
                    )
                )
                continue
            raw_violations.append(
                ViolationItem(
                    violation_id=f"{rec.plot_id}_{v.violation_id}",
                    badge=v.badge,
                    code=v.code,
                    severity=v.severity,
                    source_id=v.source_id,
                    bounds=v.bounds,
                    cells=v.cells,
                    message=f"[区画 {rec.plot_id}] {v.message}",
                )
            )

    # 2. 棟間実占有セル重複・最小セットバック＆最終統合 Volume の各棟セル/sourceId 照合
    compiled_buildings = tuple(rec.building for rec in fusion_result.buildings)
    raw_violations.extend(detect_district_hierarchy(compiled_buildings))
    if fusion_result.environment is not None:
        raw_violations.extend(detect_environment_disharmony(fusion_result))
    raw_violations.extend(
        detect_building_overlap_and_setback(compiled_buildings, min_setback=min_setback)
    )
    raw_violations.extend(_detect_building_cell_integrity(fusion_result))

    # 2b. 計画済み全橋脚列の個別河床接地検証
    raw_violations.extend(
        _detect_bridge_pier_ungrounded(
            fusion_result,
            physical_shapes=physical_shapes,
            shape_cache=shape_cache,
        )
    )

    # 3. 道路頭上クリアランス侵入検証
    raw_violations.extend(
        _detect_fusion_road_clearance_intrusions(
            fusion_result,
            physical_shapes=physical_shapes,
        )
    )

    # 4. 街区道路起点 -> 橋・アプローチ階段経由 -> 全棟 entryAnchor ＆ 上階ターゲット到達 100% 検証
    raw_violations.extend(
        _detect_fusion_road_unreachable(
            fusion_result,
            physical_shapes=physical_shapes,
            allow_vertical_movement=allow_vertical_movement,
        )
    )

    # 5. 橋・階段・街灯・建物の接地連結性・擬似浮遊・開口クリアランス・禁止ブロック・バニラ生存検証
    raw_violations.extend(detect_forbidden_blocks(vol))

    ground_y = fusion_result.natural_surface.min_y
    contact_analysis = analyze_contacts(
        vol,
        ground_y=ground_y,
        min_contact_pixels=min_contact_pixels,
        shape_cache=shape_cache,
        cells=cells,
    )
    raw_violations.extend(
        detect_ungrounded_components(
            vol,
            ground_y=ground_y,
            min_contact_pixels=min_contact_pixels,
            shape_cache=shape_cache,
            contact_analysis=contact_analysis,
            suppress_pseudo_floating_only=True,
        )
    )
    raw_violations.extend(
        detect_edge_or_point_only_contacts(
            vol,
            ground_y=ground_y,
            min_contact_pixels=min_contact_pixels,
            shape_cache=shape_cache,
            contact_analysis=contact_analysis,
        )
    )
    if fusion_result.building_clearances:
        raw_violations.extend(
            detect_clearance_intrusions(
                vol,
                [(c.owner_id, c.kind, c.bounds) for c in fusion_result.building_clearances],
                physical_shapes=physical_shapes,
            )
        )
    raw_violations.extend(
        detect_vanilla_survival_violations(
            vol,
            physical_shapes=physical_shapes,
        )
    )

    raw_violations.sort(
        key=lambda item: (
            _FUSION_CODE_ORDER.get(item.code, 99),
            item.bounds.min.y,
            item.bounds.min.z,
            item.bounds.min.x,
            item.source_id is None,
            item.source_id or "",
        )
    )

    volume_bounds = AABB.from_points(occupied_positions) if occupied_positions else None
    final_violations: list[ViolationItem] = []
    for idx, item in enumerate(raw_violations, start=1):
        camera = suggest_camera_for_violation(
            item.bounds,
            occupied_positions,
            volume_bounds=volume_bounds,
        )
        final_violations.append(
            ViolationItem(
                violation_id=f"v{idx}_{item.code.lower()}",
                badge=f"V{idx}",
                code=item.code,
                severity=item.severity,
                source_id=item.source_id,
                bounds=item.bounds,
                cells=item.cells,
                message=item.message,
                suggested_camera=camera,
            )
        )

    return ViolationReport(
        build_id=f"site_fusion:{fusion_result.fusion_id}",
        revision=revision,
        violations=tuple(final_violations),
        minecraft_version=minecraft_version,
    )
