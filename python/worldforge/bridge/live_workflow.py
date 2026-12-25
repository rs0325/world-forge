"""WF-33: 既存ワールド読取→造成融合生成→ライブ段階設置・部分改修・安全 Undo 統合ワークフロー。

任意の ``LiveWorldBridge``（``SimulatedMinecraftBridge`` / ``VanillaProtocolBridge`` /
``GdmcHttpBridge``）上で以下の一貫パイプラインを提供する:

1. ``read_existing_terrain``: 既存ワールド領域を読み取り、WF-31 ``extract_surface_heightmap`` で
   自然標高マップ・水面マスクおよび既存 BlockEntity 位置を抽出。
2. ``plan_and_verify_fusion``: 読取済み既存地形上に Stage 0 造成（WF-31）→ Stage 1〜4
   建築/街区・等高線道路/階段/河川橋（WF-32）を生成し、``VerificationEngine``（Stage 0 造成ゲート込み）
   ＋ ``verify_grading`` ＋ ``verify_terrain_district_fusion`` の累積検証を実行。
3. ``apply_fusion_live``: 検証合格ボリュームを ``LiveSessionManager.apply_volume``
   （統一 3 相混在差分・未検証 BlockEntity 保護・読戻し確定）でライブ適用。
4. ``patch_building_part_live``: 単一 ``sourceId`` 部品を ``WorldForgeService.patch_scene_part`` で
   局所更新し、累積再検証（Stage 0〜4＋造成/到達性）合格後に最小 3 相ライブ差分のみを適用。
5. ``safe_undo``: ``LiveSessionManager.undo`` によりプレイヤー手修正競合スキップ（支持体退避連鎖の
   不動点保留含む）と未検証 BlockEntity 保護付きで安全復元。
"""

from __future__ import annotations

import copy
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.bridge.diff import AIR, ThreePhaseDiff, is_air, is_block_entity
from worldforge.bridge.protocol import LiveWorldBridge, WorldSnapshot
from worldforge.bridge.undo_journal import (
    ApplyResult,
    LiveSessionManager,
    UndoJournal,
    UndoResult,
    UnsafeBlockEntityOverwriteError,
)
from worldforge.contracts.types import BlockPhysicalShape, ViolationReport
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.compiler import compile_authoring_ir, patch_part
from worldforge.ir.district import (
    DEFAULT_DISTRICT_PALETTE,
    CompiledDistrictBuilding,
    PlotSpec,
    _sync_door_pairs,
    finalize_compiled_authoring_plot,
    prepare_plot_authoring_ir,
)
from worldforge.ir.grading import (
    GradingResult,
    SurfaceHeightmap,
    extract_surface_heightmap,
    serialize_grading_context,
)
from worldforge.ir.schema import STAGE_INDEX, STAGES, ClearanceReservation
from worldforge.ir.site_fusion import (
    FusedBuildingPlacement,
    FusedBuildingRecord,
    SiteFusionResult,
    SiteFusionSpec,
    compile_terrain_district_fusion,
    verify_terrain_district_fusion,
)
from worldforge.mcp.server import WorldForgeService
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.state_store import BuildState, InspectionState
from worldforge.storage.volume import BlockVolume, Volume
from worldforge.verify.engine import VerificationEngine

_AIR_NAMES = frozenset({"air", "cave_air", "void_air"})


@dataclass(frozen=True, slots=True)
class ExistingTerrainSnapshot:
    """既存ワールドから読み取った地形スナップショット・標高マップ・BlockEntity 情報。"""

    bounds: AABB
    snapshot: WorldSnapshot
    surface: SurfaceHeightmap
    existing_block_entities: Mapping[Vec3, BlockState] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FusionPlan:
    """造成融合の生成・累積検証結果と部分改修用メタデータ。"""

    fusion_id: str
    bounds: AABB
    terrain: ExistingTerrainSnapshot
    spec: SiteFusionSpec
    fusion_result: SiteFusionResult
    fusion_report: ViolationReport
    stage_reports: Mapping[str, ViolationReport]
    authoring_build_ids: Mapping[str, str]
    min_setback: int = 2
    max_natural_step: int = 2
    allow_vertical_movement: bool = True
    revision: int = 1

    @property
    def error_count(self) -> int:
        return self.fusion_report.error_count + sum(
            rep.error_count for rep in self.stage_reports.values()
        )

    @property
    def passed(self) -> bool:
        return self.error_count == 0


@dataclass(frozen=True, slots=True)
class LiveApplyOutcome:
    """ライブ 3 相適用および読戻し確認の結果。"""

    tx_id: str
    bounds: AABB
    apply_result: ApplyResult
    readback_snapshot: WorldSnapshot
    plan: FusionPlan


@dataclass(frozen=True, slots=True)
class LivePartPatchOutcome:
    """単一 ``sourceId`` 部分改修の累積再検証・最小ライブ差分適用結果。"""

    plot_id: str
    target_source_id: str
    tx_id: str
    changed_bounds: AABB | None
    apply_result: ApplyResult
    readback_snapshot: WorldSnapshot
    fusion_report: ViolationReport
    stage_report: ViolationReport
    plan: FusionPlan


def _clone_volume(volume: Volume) -> BlockVolume:
    out = BlockVolume()
    for pos, state in volume:
        out.set(pos, state, volume.attributes(pos), source_id=volume.source_id_at(pos))
    return out


def _aabb_contains_aabb(outer: AABB, inner: AABB) -> bool:
    return (
        outer.min.x <= inner.min.x
        and outer.min.y <= inner.min.y
        and outer.min.z <= inner.min.z
        and outer.max.x >= inner.max.x
        and outer.max.y >= inner.max.y
        and outer.max.z >= inner.max.z
    )


def _compute_volume_diff_positions(before: Volume, after: Volume) -> frozenset[Vec3]:
    """2 つの Volume 間で実ブロック状態（BlockState）が変化した全セル座標集合を返す。"""
    before_cells = {
        pos: state
        for pos, state in before
        if not is_air(state)
    }
    after_cells = {
        pos: state
        for pos, state in after
        if not is_air(state)
    }
    return frozenset(
        pos
        for pos in before_cells.keys() | after_cells.keys()
        if before_cells.get(pos) != after_cells.get(pos)
    )


def _restore_untouched_existing_block_entities(
    volume: BlockVolume,
    terrain: ExistingTerrainSnapshot,
) -> None:
    """造成・建築・道路で上書きされていない既存 BlockEntity の元 BlockState を保全する。"""
    for pos, orig_state in terrain.existing_block_entities.items():
        if volume.source_id_at(pos) is not None:
            continue
        cur = volume.get(pos)
        if cur is not None and cur.id == orig_state.id and cur != orig_state:
            volume.set(pos, orig_state, volume.attributes(pos), source_id=None)


def _preserved_nbt_for_apply(
    terrain: ExistingTerrainSnapshot,
    target_volume: Volume,
    bounds: AABB,
    explicit_nbt: Mapping[Vec3, dict[str, Any]] | None = None,
    only_positions: Collection[Vec3] | None = None,
    canonicalize_state: Any = None,
) -> dict[Vec3, dict[str, Any]]:
    """変更されない既存 BlockEntity の NBT を保持し、意図しない上書き差分を防ぐ。"""
    pos_filter = frozenset(only_positions) if only_positions is not None else None
    nbt_out: dict[Vec3, dict[str, Any]] = {}
    for pos, nbt_data in terrain.snapshot.nbt.items():
        if not bounds.contains(pos):
            continue
        if pos_filter is not None and pos not in pos_filter:
            continue
        before_state = terrain.snapshot.state_at(pos)
        after_state = target_volume.get(pos) or AIR
        if callable(canonicalize_state):
            before_state = canonicalize_state(before_state)
            after_state = canonicalize_state(after_state)
        if before_state == after_state:
            nbt_out[pos] = copy.deepcopy(nbt_data)
    if explicit_nbt:
        for pos, nbt_data in explicit_nbt.items():
            if bounds.contains(pos) and (pos_filter is None or pos in pos_filter):
                nbt_out[pos] = copy.deepcopy(nbt_data)
    return nbt_out


def _filter_cross_plot_cliff_violations(
    report: ViolationReport,
    *,
    rec: FusedBuildingRecord,
    fusion_result: SiteFusionResult,
) -> ViolationReport:
    """複数棟・道路統合ボリューム上で他棟・道路構造由来の ARTIFICIAL_CLIFF_SEAM を除外する。"""
    rn = fusion_result.road_network
    road_structure_xz: set[tuple[int, int]] = {
        (p.x, p.z)
        for p in (
            *rn.paving_cells,
            *rn.stair_cells,
            *rn.bridge_cells,
            *rn.bridge_pier_cells,
            *rn.railing_cells,
        )
    }
    other_structure_xz: set[tuple[int, int]] = set()
    for other in fusion_result.buildings:
        if other.plot_id == rec.plot_id:
            continue
        other_structure_xz.update(other.grading.pad_cells)
        other_structure_xz.update((p.x, p.z) for p in other.grading.retaining_wall_cells)
        other_structure_xz.update((p.x, p.z) for p in other.grading.stilt_cells)

    mod_bounds = rec.grading.modified_bounds
    kept = []
    for v in report.violations:
        if v.code == "ARTIFICIAL_CLIFF_SEAM":
            own_cells = tuple(
                c
                for c in v.cells
                if (c.x, c.z) not in road_structure_xz
                and (c.x, c.z) not in other_structure_xz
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
        kept.append(v)
    if len(kept) == len(report.violations):
        return report
    return ViolationReport(
        build_id=report.build_id,
        revision=report.revision,
        violations=tuple(kept),
        minecraft_version=report.minecraft_version,
    )


class LiveFusionWorkflow:
    """既存ワールド読取→造成融合→ライブ 3 相設置→部分改修→安全 Undo を統括するワークフロー。"""

    def __init__(
        self,
        bridge: LiveWorldBridge,
        journal: UndoJournal,
        *,
        build_id: str = "live_fusion",
        service: WorldForgeService | None = None,
        state_root: str | Path | None = None,
        verification_engine: VerificationEngine | None = None,
        physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    ) -> None:
        self.bridge = bridge
        self.journal = journal
        self.build_id = build_id
        self.session = LiveSessionManager(bridge, journal, build_id=build_id)
        self._physical_shapes = (
            physical_shapes
            if physical_shapes is not None
            else get_default_physical_shape_registry()
        )
        self.verification_engine = verification_engine or VerificationEngine()
        self._temp_state_dir: tempfile.TemporaryDirectory[str] | None = None
        if service is not None:
            self.service = service
        elif state_root is not None:
            self.service = WorldForgeService(
                state_root,
                verification_engine=self.verification_engine,
            )
        else:
            self._temp_state_dir = tempfile.TemporaryDirectory(prefix="wf_live_fusion_")
            self.service = WorldForgeService(
                self._temp_state_dir.name,
                verification_engine=self.verification_engine,
            )

        self._desynced_fusions: dict[str, str] = {}
        self._tx_context: dict[str, tuple[str, str, str | None, BuildState | None]] = {}

    def is_desynced(self, fusion_id: str) -> bool:
        """指定 ``fusion_id`` が実ワールドと乖離し再同期必須状態か返す。"""
        return fusion_id in self._desynced_fusions

    def desync_reason(self, fusion_id: str) -> str | None:
        return self._desynced_fusions.get(fusion_id)

    def _expand_terrain_snapshot_for_unread_bounds(
        self,
        terrain: ExistingTerrainSnapshot,
        target_bounds: AABB,
        fusion_volume: BlockVolume,
    ) -> ExistingTerrainSnapshot:
        """融合結果が初期読取 ``bounds`` を超える場合、未読領域を追加読取して既存ブロック＆NBT を保全する。"""
        if _aabb_contains_aabb(terrain.bounds, target_bounds):
            return terrain

        expanded_bounds = terrain.bounds.union(target_bounds)
        expanded_snap = self.bridge.read_region(expanded_bounds)

        merged_snap_vol = _clone_volume(terrain.snapshot.volume)
        merged_nbt: dict[Vec3, dict[str, Any]] = {
            pos: copy.deepcopy(data) for pos, data in terrain.snapshot.nbt.items()
        }
        merged_be: dict[Vec3, BlockState] = dict(terrain.existing_block_entities)

        for pos, state in expanded_snap.volume:
            if terrain.bounds.contains(pos) or is_air(state):
                continue
            merged_snap_vol.set(pos, state)
            if is_block_entity(state):
                merged_be[pos] = state
            nbt_val = expanded_snap.nbt_at(pos)
            if nbt_val is not None:
                merged_nbt[pos] = copy.deepcopy(nbt_val)
            # 融合ボリューム側で未書込みの未読セルへ既存ブロックを複写し、空気消去を防止する。
            if fusion_volume.source_id_at(pos) is None and is_air(fusion_volume.get(pos)):
                fusion_volume.set(pos, state, source_id=None)

        for pos, nbt_val in expanded_snap.nbt.items():
            if not terrain.bounds.contains(pos) and pos not in merged_nbt:
                merged_nbt[pos] = copy.deepcopy(nbt_val)

        merged_snapshot = WorldSnapshot(
            bounds=expanded_bounds,
            volume=merged_snap_vol,
            nbt=merged_nbt,
        )
        return ExistingTerrainSnapshot(
            bounds=expanded_bounds,
            snapshot=merged_snapshot,
            surface=terrain.surface,
            existing_block_entities=merged_be,
        )

    def close(self) -> None:
        if self._temp_state_dir is not None:
            self._temp_state_dir.cleanup()
            self._temp_state_dir = None

    def __enter__(self) -> LiveFusionWorkflow:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def read_existing_terrain(self, bounds: AABB) -> ExistingTerrainSnapshot:
        """既存ワールドの ``bounds`` を読み取り、自然標高マップ・水面マスク・既存 BlockEntity を抽出する。"""
        snapshot = self.bridge.read_region(bounds)
        surface = extract_surface_heightmap(snapshot.volume, bounds=bounds)
        existing_be = {
            pos: state
            for pos, state in snapshot.volume
            if is_block_entity(state)
        }
        return ExistingTerrainSnapshot(
            bounds=bounds,
            snapshot=snapshot,
            surface=surface,
            existing_block_entities=existing_be,
        )

    def _verify_authoring_stages(
        self,
        normalized_ir_dict: Mapping[str, Any],
        *,
        build_id: str,
        revision: int,
        target_stage: str,
        grading_result: GradingResult,
        natural_heightmap: Any,
        max_natural_step: int,
        allow_vertical_movement: bool,
        verify_all_stages: bool,
        rec: FusedBuildingRecord,
        fusion_result: SiteFusionResult,
    ) -> ViolationReport:
        """Stage 0〜target_stage の累積検証（Stage 0 造成ゲート込み）を実行する。"""
        target_idx = STAGE_INDEX[target_stage]
        stages_to_run = STAGES[: target_idx + 1] if verify_all_stages else (target_stage,)
        last_report: ViolationReport | None = None
        for st in stages_to_run:
            compiled = compile_authoring_ir(
                normalized_ir_dict,
                physical_shapes=self._physical_shapes,
                target_stage=st,
                catalog=self.service._catalog,
            )
            rep = self.verification_engine.verify(
                compiled.volume,
                build_id=build_id,
                revision=revision,
                ground_y=grading_result.building_base_y,
                clearances=[(c.owner_id, c.kind, c.bounds) for c in compiled.clearances],
                physical_shapes=self._physical_shapes,
                normalized_ir=compiled.normalized_ir,
                stage=st,
                structural_source_ids=compiled.structural_source_ids,
                entry_anchor=compiled.entry_anchor,
                traversal_targets=compiled.traversal_targets or None,
                allow_vertical_movement=allow_vertical_movement,
                grading_result=grading_result,
                natural_heightmap=natural_heightmap,
                grading_building_volume=compiled.volume,
                grading_max_natural_step=max_natural_step,
            )
            rep = _filter_cross_plot_cliff_violations(
                rep,
                rec=rec,
                fusion_result=fusion_result,
            )
            last_report = rep
            if rep.error_count > 0:
                return rep
        assert last_report is not None
        return last_report

    def plan_and_verify_fusion(
        self,
        terrain: ExistingTerrainSnapshot,
        placements: Sequence[FusedBuildingPlacement],
        *,
        fusion_id: str = "live_fusion_site",
        road_origin_xz: tuple[int, int] | None = None,
        road_origin_y: int | None = None,
        palette: Mapping[str, str] | None = None,
        road_palette: Mapping[str, str] | None = None,
        enforce_palette: bool = True,
        road_width: int = 3,
        road_clearance_height: int = 4,
        lantern_spacing: int = 8,
        seed: int = 0,
        min_setback: int = 2,
        max_natural_step: int = 2,
        allow_vertical_movement: bool = True,
        verify_all_stages: bool = True,
        reject_on_error: bool = True,
    ) -> FusionPlan:
        """既存地形上へ造成融合（WF-31 + WF-32）を生成し、Stage 0〜4 累積検証を実行する。"""
        spec = SiteFusionSpec(
            fusion_id=fusion_id,
            terrain_volume=terrain.snapshot.volume,
            placements=tuple(placements),
            road_origin_xz=road_origin_xz,
            road_origin_y=road_origin_y,
            palette=dict(palette) if palette is not None else {},
            road_palette=dict(road_palette) if road_palette is not None else {},
            enforce_palette=enforce_palette,
            road_width=road_width,
            road_clearance_height=road_clearance_height,
            lantern_spacing=lantern_spacing,
            seed=seed,
            bounds=terrain.bounds,
        )
        fusion_result = compile_terrain_district_fusion(
            spec,
            physical_shapes=self._physical_shapes,
        )
        _restore_untouched_existing_block_entities(fusion_result.volume, terrain)
        fusion_report = verify_terrain_district_fusion(
            fusion_result,
            min_setback=min_setback,
            max_natural_step=max_natural_step,
            allow_vertical_movement=allow_vertical_movement,
            physical_shapes=self._physical_shapes,
        )

        effective_palette = {**DEFAULT_DISTRICT_PALETTE, **dict(spec.palette)}
        stage_reports: dict[str, ViolationReport] = {}
        authoring_build_ids: dict[str, str] = {}

        for placement, rec in zip(spec.placements, fusion_result.buildings, strict=True):
            plot = placement.plot
            if plot.building.kind == "authoring_ir":
                prepared_ir, _roles = prepare_plot_authoring_ir(
                    plot,
                    base_y=rec.grading.building_base_y,
                    palette=effective_palette,
                    enforce_palette=spec.enforce_palette,
                )
                svc_build_id = f"{fusion_id}__{plot.plot_id}"
                existing = self.service.state_store.load(svc_build_id)
                grading_ctx = serialize_grading_context(
                    rec.grading,
                    rec.pre_grading_heightmap,
                    max_natural_step=max_natural_step,
                )
                composed = self.service.compose_scene(
                    prepared_ir,
                    build_id=svc_build_id,
                    target_stage=plot.building.target_stage,
                    expected_revision=existing.revision if existing is not None else None,
                    grading_context=grading_ctx,
                )
                authoring_build_ids[plot.plot_id] = svc_build_id
                saved = self.service.state_store.load(svc_build_id)
                assert saved is not None

                stage_reports[plot.plot_id] = self._verify_authoring_stages(
                    saved.ir,
                    build_id=svc_build_id,
                    revision=int(composed["revision"]),
                    target_stage=plot.building.target_stage,
                    grading_result=rec.grading,
                    natural_heightmap=rec.pre_grading_heightmap,
                    max_natural_step=max_natural_step,
                    allow_vertical_movement=allow_vertical_movement,
                    verify_all_stages=verify_all_stages,
                    rec=rec,
                    fusion_result=fusion_result,
                )
            elif plot.building.kind == "compound_roof":
                # 複合屋根棟も無言スキップせず、Stage 0 造成ゲート込みで検証する
                rep = self.verification_engine.verify(
                    rec.building_volume,
                    build_id=f"{fusion_id}__{plot.plot_id}",
                    revision=1,
                    ground_y=rec.grading.building_base_y,
                    clearances=[(c.owner_id, c.kind, c.bounds) for c in rec.building.clearances],
                    physical_shapes=self._physical_shapes,
                    stage=plot.building.target_stage,
                    structural_source_ids=rec.building.structural_source_ids,
                    entry_anchor=rec.building.entry_anchor,
                    traversal_targets=rec.building.all_targets or None,
                    allow_vertical_movement=allow_vertical_movement,
                    grading_result=rec.grading,
                    natural_heightmap=rec.pre_grading_heightmap,
                    grading_building_volume=rec.building_volume,
                    grading_max_natural_step=max_natural_step,
                )
                stage_reports[plot.plot_id] = _filter_cross_plot_cliff_violations(
                    rep,
                    rec=rec,
                    fusion_result=fusion_result,
                )
            else:
                raise WorldForgeError(
                    f"区画 {plot.plot_id!r} の building.kind={plot.building.kind!r} は未対応です"
                )

        fused_bounds = fusion_result.volume.bounds()
        effective_bounds = (
            terrain.bounds.union(fused_bounds) if fused_bounds is not None else terrain.bounds
        )
        effective_terrain = self._expand_terrain_snapshot_for_unread_bounds(
            terrain,
            effective_bounds,
            fusion_result.volume,
        )
        _restore_untouched_existing_block_entities(fusion_result.volume, effective_terrain)

        plan = FusionPlan(
            fusion_id=fusion_id,
            bounds=effective_bounds,
            terrain=effective_terrain,
            spec=spec,
            fusion_result=fusion_result,
            fusion_report=fusion_report,
            stage_reports=stage_reports,
            authoring_build_ids=authoring_build_ids,
            min_setback=min_setback,
            max_natural_step=max_natural_step,
            allow_vertical_movement=allow_vertical_movement,
            revision=1,
        )

        if reject_on_error and not plan.passed:
            details = [
                f"{v.code}@{v.bounds}: {v.message}"
                for v in plan.fusion_report.violations
                if v.severity == "error"
            ]
            for pid, rep in plan.stage_reports.items():
                details.extend(
                    f"[{pid}] {v.code}@{v.bounds}: {v.message}"
                    for v in rep.violations
                    if v.severity == "error"
                )
            raise WorldForgeError(
                f"造成融合の累積検証で {plan.error_count} 件のエラーが検出されたため適用を拒否しました: "
                + "; ".join(details)
            )

        self._desynced_fusions.pop(fusion_id, None)
        return plan

    def apply_fusion_live(
        self,
        plan: FusionPlan,
        *,
        bounds: AABB | None = None,
        target_nbt: Mapping[Vec3, dict[str, Any]] | None = None,
        allow_unsafe_block_entity_overwrite: bool = False,
        suppress_updates: bool = True,
    ) -> LiveApplyOutcome:
        """検証合格済みの ``FusionPlan`` を統一 3 相混在差分でライブ適用し読戻し結果を返す。"""
        if not plan.passed:
            raise WorldForgeError(
                f"未合格の FusionPlan（error_count={plan.error_count}）はライブ適用できません"
            )

        apply_bounds = bounds or plan.bounds
        if not _aabb_contains_aabb(plan.terrain.bounds, apply_bounds):
            raise WorldForgeError(
                f"読取済み領域 {plan.terrain.bounds} を超える未読範囲 {apply_bounds} への適用は"
                "既存ワールド消去防止のため拒否されました"
            )
        effective_nbt = _preserved_nbt_for_apply(
            plan.terrain,
            plan.fusion_result.volume,
            apply_bounds,
            explicit_nbt=target_nbt,
            canonicalize_state=getattr(self.bridge, "canonicalize_state", None),
        )
        apply_result = self.session.apply_volume(
            plan.fusion_result.volume,
            bounds=apply_bounds,
            target_nbt=effective_nbt or None,
            allow_unsafe_block_entity_overwrite=allow_unsafe_block_entity_overwrite,
            suppress_updates=suppress_updates,
        )
        self._tx_context[apply_result.tx_id] = ("apply", plan.fusion_id, None, None)
        if apply_result.status == "partial_failure":
            self._desynced_fusions[plan.fusion_id] = (
                f"apply_fusion_live (tx_id={apply_result.tx_id}) で partial_failure が発生しました"
            )
        readback = self.bridge.read_region(apply_bounds)
        return LiveApplyOutcome(
            tx_id=apply_result.tx_id,
            bounds=apply_bounds,
            apply_result=apply_result,
            readback_snapshot=readback,
            plan=plan,
        )

    def patch_building_part_live(
        self,
        plan: FusionPlan,
        plot_id: str,
        target_source_id: str,
        patch: Mapping[str, Any] | None,
        *,
        expected_revision: int | None = None,
        allow_unsafe_block_entity_overwrite: bool = False,
        suppress_updates: bool = True,
    ) -> LivePartPatchOutcome:
        """単一 ``sourceId`` 部品を部分改修し、累積再検証合格後に最小 3 相ライブ差分のみを適用する。"""
        if plan.fusion_id in self._desynced_fusions:
            raise WorldForgeError(
                f"fusion_id={plan.fusion_id!r} は実ワールドと保存状態が乖離（desynced）しているため"
                f"部分改修を拒否しました（理由: {self._desynced_fusions[plan.fusion_id]}）。"
                "再読取・再計画してから実行してください。"
            )

        rec_idx = next(
            (i for i, r in enumerate(plan.fusion_result.buildings) if r.plot_id == plot_id),
            None,
        )
        if rec_idx is None:
            raise WorldForgeError(f"指定された plot_id が見つかりません: {plot_id!r}")
        if plot_id not in plan.authoring_build_ids:
            raise WorldForgeError(
                f"plot_id={plot_id!r} は Authoring IR 建物ではないため部分改修できません"
            )

        rec = plan.fusion_result.buildings[rec_idx]
        placement = plan.spec.placements[rec_idx]
        plot = placement.plot
        svc_build_id = plan.authoring_build_ids[plot_id]
        prefix = rec.building.source_id_prefix

        local_source_id = (
            target_source_id[len(prefix) + 1 :]
            if target_source_id.startswith(f"{prefix}.")
            else target_source_id
        )

        current_state = self.service.state_store.load(
            svc_build_id,
            expected_revision=expected_revision,
        )
        if current_state is None:
            raise WorldForgeError(f"StateStore にビルドが見つかりません: {svc_build_id!r}")
        cur_rev = current_state.revision
        pre_patch_state = copy.deepcopy(current_state)

        # 検証通過・ライブ適用成功まで StateStore を確定しない（インメモリでパッチ適用・再コンパイル）
        patched_ir = patch_part(
            current_state.ir,
            local_source_id,
            patch,
            catalog=self.service._catalog,
        )
        patched_compile = compile_authoring_ir(
            patched_ir,
            physical_shapes=self._physical_shapes,
            target_stage=current_state.stage,
            catalog=self.service._catalog,
        )
        base_y = rec.grading.building_base_y
        new_b_vol, updated_meta = finalize_compiled_authoring_plot(
            patched_compile,
            plot,
            base_y=base_y,
            prefix=prefix,
            applied_roles=rec.building.applied_roles,
            physical_shapes=self._physical_shapes,
            fallback_entry_anchor=rec.building.entry_anchor,
        )
        new_occupied = updated_meta.occupied_cells

        updated_vol = _clone_volume(plan.fusion_result.volume)
        # 対象棟の旧占有セルのうち新規占有に含まれないセルのみ撤去
        for old_pos in rec.building.occupied_cells - new_occupied:
            updated_vol.set(old_pos, AIR)
        for pos, state in new_b_vol:
            updated_vol.set(pos, state, new_b_vol.attributes(pos), source_id=new_b_vol.source_id_at(pos))

        _sync_door_pairs(updated_vol)
        auto_state_result = AutoStateLinker(runtime_shapes=self._physical_shapes).apply(updated_vol)
        _restore_untouched_existing_block_entities(updated_vol, plan.terrain)

        updated_buildings: list[FusedBuildingRecord] = []
        updated_all_clearances: list[ClearanceReservation] = []
        for idx, existing_rec in enumerate(plan.fusion_result.buildings):
            g = existing_rec.grading
            refreshed_grading = GradingResult(
                volume=updated_vol,
                heightmap=g.heightmap,
                origin_x=g.origin_x,
                origin_z=g.origin_z,
                min_y=g.min_y,
                water_mask=g.water_mask,
                strategy=g.strategy,
                pad_y=g.pad_y,
                footprint_cells=g.footprint_cells,
                pad_cells=g.pad_cells,
                foundation_contact_cells=g.foundation_contact_cells,
                retaining_wall_cells=g.retaining_wall_cells,
                stilt_cells=g.stilt_cells,
                vegetation_cells=g.vegetation_cells,
                modified_bounds=g.modified_bounds,
                source_ids=g.source_ids,
                cut_volume=g.cut_volume,
                fill_volume=g.fill_volume,
                building_offset_y=g.building_offset_y,
            )
            if idx == rec_idx:
                new_rec = FusedBuildingRecord(
                    plot_id=existing_rec.plot_id,
                    building_id=existing_rec.building_id,
                    building=updated_meta,
                    grading=refreshed_grading,
                    pre_grading_heightmap=existing_rec.pre_grading_heightmap,
                    approach_goal_xz=existing_rec.approach_goal_xz,
                    building_volume=new_b_vol,
                )
            else:
                new_rec = FusedBuildingRecord(
                    plot_id=existing_rec.plot_id,
                    building_id=existing_rec.building_id,
                    building=existing_rec.building,
                    grading=refreshed_grading,
                    pre_grading_heightmap=existing_rec.pre_grading_heightmap,
                    approach_goal_xz=existing_rec.approach_goal_xz,
                    building_volume=existing_rec.building_volume,
                )
            updated_buildings.append(new_rec)
            updated_all_clearances.extend(new_rec.building.clearances)

        updated_sids = frozenset(
            sid
            for pos, _st in updated_vol
            if (sid := updated_vol.source_id_at(pos)) is not None
        )
        updated_fusion_result = SiteFusionResult(
            fusion_id=plan.fusion_result.fusion_id,
            volume=updated_vol,
            natural_surface=plan.fusion_result.natural_surface,
            graded_heightmap=plan.fusion_result.graded_heightmap,
            buildings=tuple(updated_buildings),
            road_network=plan.fusion_result.road_network,
            road_origin=plan.fusion_result.road_origin,
            road_clearances=plan.fusion_result.road_clearances,
            building_clearances=tuple(updated_all_clearances),
            source_ids=updated_sids,
            auto_state_result=auto_state_result,
        )

        # 累積再検証: Stage 0〜4（Stage 0 造成ゲート込み）＋街区/地形融合到達性
        updated_rec = updated_buildings[rec_idx]
        stage_report = self._verify_authoring_stages(
            patched_compile.normalized_ir.to_dict(),
            build_id=svc_build_id,
            revision=cur_rev + 1,
            target_stage=current_state.stage,
            grading_result=updated_rec.grading,
            natural_heightmap=updated_rec.pre_grading_heightmap,
            max_natural_step=plan.max_natural_step,
            allow_vertical_movement=plan.allow_vertical_movement,
            verify_all_stages=True,
            rec=updated_rec,
            fusion_result=updated_fusion_result,
        )
        if stage_report.error_count > 0:
            raise WorldForgeError(
                f"部分改修の Stage 0〜4 累積再検証で {stage_report.error_count} 件のエラーが検出されたため"
                "ライブ適用を拒否しました: "
                + "; ".join(f"{v.code}@{v.bounds}: {v.message}" for v in stage_report.violations)
            )

        fusion_report = verify_terrain_district_fusion(
            updated_fusion_result,
            min_setback=plan.min_setback,
            max_natural_step=plan.max_natural_step,
            allow_vertical_movement=plan.allow_vertical_movement,
            physical_shapes=self._physical_shapes,
            revision=plan.revision + 1,
        )
        if fusion_report.error_count > 0:
            raise WorldForgeError(
                f"部分改修の統合融合再検証で {fusion_report.error_count} 件のエラーが検出されたため"
                "ライブ適用を拒否しました: "
                + "; ".join(f"{v.code}@{v.bounds}: {v.message}" for v in fusion_report.violations)
            )

        # 変更セル集合を厳密抽出し、差分 0 件ならライブ書込みを行わず no-op を返す
        changed_positions = _compute_volume_diff_positions(plan.fusion_result.volume, updated_vol)
        if not changed_positions:
            readback = self.bridge.read_region(updated_meta.envelope_bounds)
            noop_apply = ApplyResult(
                tx_id="",
                bounds=updated_meta.envelope_bounds,
                diff=ThreePhaseDiff(
                    phase1_remove=(),
                    phase2_rigid=(),
                    phase3_place=(),
                    changed_positions=frozenset(),
                    evacuated_positions=frozenset(),
                ),
                applied_count=0,
                partial_failures=(),
                status="no_op",
            )
            return LivePartPatchOutcome(
                plot_id=plot_id,
                target_source_id=local_source_id,
                tx_id="",
                changed_bounds=None,
                apply_result=noop_apply,
                readback_snapshot=readback,
                fusion_report=fusion_report,
                stage_report=stage_report,
                plan=plan,
            )

        changed_bounds = AABB.from_points(changed_positions)
        assert changed_bounds is not None
        effective_nbt = _preserved_nbt_for_apply(
            plan.terrain,
            updated_vol,
            changed_bounds,
            only_positions=changed_positions,
            canonicalize_state=getattr(self.bridge, "canonicalize_state", None),
        )
        try:
            apply_result = self.session.apply_volume(
                updated_vol,
                bounds=changed_bounds,
                only_positions=changed_positions,
                target_nbt=effective_nbt or None,
                allow_unsafe_block_entity_overwrite=allow_unsafe_block_entity_overwrite,
                suppress_updates=suppress_updates,
            )
        except UnsafeBlockEntityOverwriteError:
            # 事前拒否のため実ワールド未変更・StateStore 未確定のまま送出
            raise
        except Exception as exc:
            self._desynced_fusions[plan.fusion_id] = (
                f"patch_building_part_live のライブ適用中に例外が発生しました: {exc}"
            )
            raise

        readback = self.bridge.read_region(changed_bounds)
        if apply_result.status == "partial_failure":
            self._tx_context[apply_result.tx_id] = (
                "patch",
                plan.fusion_id,
                svc_build_id,
                pre_patch_state,
            )
            self._desynced_fusions[plan.fusion_id] = (
                f"patch_building_part_live (tx_id={apply_result.tx_id}) で partial_failure が発生しました"
            )
            return LivePartPatchOutcome(
                plot_id=plot_id,
                target_source_id=local_source_id,
                tx_id=apply_result.tx_id,
                changed_bounds=changed_bounds,
                apply_result=apply_result,
                readback_snapshot=readback,
                fusion_report=fusion_report,
                stage_report=stage_report,
                plan=plan,
            )

        # 検証合格＆ライブ適用成功後にのみ StateStore を確定更新する
        self.service.patch_scene_part(
            svc_build_id,
            expected_revision=cur_rev,
            target_source_id=local_source_id,
            patch=patch,
        )
        self._tx_context[apply_result.tx_id] = (
            "patch",
            plan.fusion_id,
            svc_build_id,
            pre_patch_state,
        )

        new_stage_reports = dict(plan.stage_reports)
        new_stage_reports[plot_id] = stage_report
        updated_bounds = plan.bounds.union(changed_bounds)
        updated_plan = FusionPlan(
            fusion_id=plan.fusion_id,
            bounds=updated_bounds,
            terrain=plan.terrain,
            spec=plan.spec,
            fusion_result=updated_fusion_result,
            fusion_report=fusion_report,
            stage_reports=new_stage_reports,
            authoring_build_ids=plan.authoring_build_ids,
            min_setback=plan.min_setback,
            max_natural_step=plan.max_natural_step,
            allow_vertical_movement=plan.allow_vertical_movement,
            revision=plan.revision + 1,
        )

        return LivePartPatchOutcome(
            plot_id=plot_id,
            target_source_id=local_source_id,
            tx_id=apply_result.tx_id,
            changed_bounds=changed_bounds,
            apply_result=apply_result,
            readback_snapshot=readback,
            fusion_report=fusion_report,
            stage_report=stage_report,
            plan=updated_plan,
        )

    def safe_undo(
        self,
        tx_id: str,
        *,
        force_overwrite_conflicts: bool = False,
        allow_unsafe_block_entity_overwrite: bool = False,
        suppress_updates: bool = True,
    ) -> UndoResult:
        """プレイヤー手修正競合スキップ（支持体退避連鎖の不動点保留含む）付きで安全復元する。

        Undo 後は保存済み IR と呼び出し側 ``FusionPlan`` の乖離を防ぐため、
        部分改修トランザクションのクリーン復元時は ``StateStore`` の IR を変更前へ復元しつつ、
        対象 ``fusion_id`` を再同期必須（``desynced``）として記録する。
        """
        undo_result = self.session.undo(
            tx_id,
            force_overwrite_conflicts=force_overwrite_conflicts,
            allow_unsafe_block_entity_overwrite=allow_unsafe_block_entity_overwrite,
            suppress_updates=suppress_updates,
        )
        ctx = self._tx_context.get(tx_id)
        if ctx is not None and undo_result.status != "no_op":
            kind, fusion_id, svc_build_id, pre_patch_state = ctx
            if (
                kind == "patch"
                and undo_result.status == "undone"
                and svc_build_id is not None
                and pre_patch_state is not None
            ):
                latest = self.service.state_store.load(svc_build_id)
                if latest is not None:
                    merged_seq = {
                        scope: max(
                            latest.next_part_seq.get(scope, 0),
                            pre_patch_state.next_part_seq.get(scope, 0),
                        )
                        for scope in set(latest.next_part_seq) | set(pre_patch_state.next_part_seq)
                    }
                    restored_ir = copy.deepcopy(pre_patch_state.ir)
                    if isinstance(restored_ir, dict) and "nextPartSeq" in restored_ir:
                        restored_ir["nextPartSeq"] = dict(merged_seq)
                    restored = BuildState(
                        build_id=latest.build_id,
                        revision=latest.revision + 1,
                        minecraft_version=pre_patch_state.minecraft_version,
                        data_version=pre_patch_state.data_version,
                        stage=pre_patch_state.stage,
                        ir=restored_ir,
                        next_part_seq=merged_seq,
                        inspection=InspectionState(revision=latest.revision + 1),
                        metadata=copy.deepcopy(pre_patch_state.metadata),
                    )
                    self.service.state_store.save(restored, expected_revision=latest.revision)
            self._desynced_fusions[fusion_id] = (
                f"safe_undo (tx_id={tx_id}, status={undo_result.status}) が実行されました"
            )
        return undo_result
