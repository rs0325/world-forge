"""WorldForge MCP サーバー（FastMCP）およびテスト直接呼出し用コアサービス（WF-15a）。

5 ツール（compose_scene / patch_scene_part / inspect_build / advance_stage / export_build）を
単一 StateStore・累積再検証・ROI 優先撮影・L1 画像伝達契約で統合する。
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ModuleNotFoundError:
    from mcp.server.fastmcp import FastMCP  # type: ignore[no-redef]
from mcp.types import CallToolResult

from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.contracts.types import BlockPhysicalShape, ShotSpec as ContractShotSpec, ViolationReport
from worldforge.ir.compiler import compile_authoring_ir, patch_part
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.grading import deserialize_grading_context
from worldforge.ir.schema import STAGE_INDEX, STAGES, CompileResult, NormalizedIR, load_parts_catalog
from worldforge.mcp.image_contract import (
    RenderedShotArtifact,
    build_l1_inspection_content,
    record_l1_delivery,
)
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.render.camera_planner import (
    MAX_STAGE_SHOTS,
    plan_inspection_shots,
    required_stage_shot_ids,
)
from worldforge.render.headless import render_shots, shot_from_contract
from worldforge.render.scene import export_scene
from worldforge.storage.litematic import export_litematic
from worldforge.storage.schem import export_schem
from worldforge.storage.state_store import BuildState, InspectionState, RevisionConflict, StateStore
from worldforge.storage.volume import BlockVolume
from worldforge.verify.engine import VerificationEngine

ExportFormat = Literal["schem", "litematic"]


def _aabb_to_list(box: AABB | None) -> list[list[int]] | None:
    if box is None:
        return None
    return [box.min.to_list(), box.max.to_list()]


def _aabb_from_list(raw: Any) -> AABB | None:
    if raw is None:
        return None
    return AABB(Vec3.from_seq(raw[0]), Vec3.from_seq(raw[1]))


def _compute_changed_bounds(before: BlockVolume, after: BlockVolume) -> AABB | None:
    """変更前後 BlockVolume 間で状態または sourceId が変化した全セルの AABB を返す。"""
    before_cells = {pos: (state, before.source_id_at(pos)) for pos, state in before}
    after_cells = {pos: (state, after.source_id_at(pos)) for pos, state in after}
    changed: list[Vec3] = []
    for pos in before_cells.keys() | after_cells.keys():
        if before_cells.get(pos) != after_cells.get(pos):
            changed.append(pos)
    return AABB.from_points(changed) if changed else None


class WorldForgeService:
    """WorldForge MCP ツールのコアサービス実装（テストから直接呼出し可能）。"""

    def __init__(
        self,
        state_root: str | Path,
        *,
        assets_dir: str | Path | None = None,
        verification_engine: VerificationEngine | None = None,
        catalog: Mapping[str, Any] | None = None,
        lock_dir: Path | None = None,
        project_root: str | Path | None = None,
    ) -> None:
        self.state_store = StateStore(state_root, lock_dir=lock_dir)
        self._assets_dir = Path(assets_dir).resolve() if assets_dir is not None else None
        self._physical_shapes = get_default_physical_shape_registry()
        self.verification_engine = verification_engine or VerificationEngine()
        self._catalog = catalog if catalog is not None else load_parts_catalog()
        self.project_root = Path(project_root).resolve() if project_root is not None else Path.cwd()

    @staticmethod
    def _saved_constraints(current: BuildState) -> tuple[PlacementConstraints | None, bool]:
        saved = current.metadata.get("constraints")
        constraints = None
        if saved is not None and current.metadata.get("placementConstraintsConfigured", True):
            constraints = PlacementConstraints(
                **(dict(saved) | {key: frozenset(saved[key]) for key in ("denied_blocks", "denied_tags")})
            )
        return constraints, saved is None

    def _compile_saved(
        self, current: BuildState, *, ir: NormalizedIR | None = None, target_stage: str | None = None,
        physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    ) -> CompileResult:
        constraints, discover_constraints = self._saved_constraints(current)
        return compile_authoring_ir(
            current.ir if ir is None else ir,
            physical_shapes=self._physical_shapes if physical_shapes is None else physical_shapes,
            target_stage=target_stage if target_stage is not None else current.stage,
            catalog=self._catalog,
            constraints=constraints,
            discover_constraints=discover_constraints,
            project_root=self.project_root,
        )

    def _render_dir(self, build_id: str, revision: int) -> Path:
        return self.state_store.root / "builds" / build_id / "renders" / f"rev_{revision}"

    def _verify_compile_result(
        self,
        compile_result: CompileResult,
        *,
        build_id: str,
        revision: int,
        grading_context: Mapping[str, Any] | None = None,
    ) -> ViolationReport:
        ground_y: int | None = None
        if compile_result.normalized_ir.buildings:
            ground_y = min(b.base_y for b in compile_result.normalized_ir.buildings)
        clearances = [
            (c.owner_id, c.kind, c.bounds) for c in compile_result.clearances
        ]
        grading_result = None
        natural_heightmap = None
        grading_max_step = 2
        if isinstance(grading_context, Mapping):
            grading_result, natural_heightmap, grading_max_step = deserialize_grading_context(
                grading_context
            )
            if ground_y is None:
                ground_y = grading_result.building_base_y
        return self.verification_engine.verify(
            compile_result.volume,
            build_id=build_id,
            revision=revision,
            ground_y=ground_y,
            physical_shapes=self._physical_shapes,
            clearances=clearances,
            normalized_ir=compile_result.normalized_ir,
            stage=compile_result.stage,
            structural_source_ids=compile_result.structural_source_ids,
            entry_anchor=compile_result.entry_anchor,
            traversal_targets=compile_result.traversal_targets or None,
            grading_result=grading_result,
            natural_heightmap=natural_heightmap,
            grading_building_volume=compile_result.volume if grading_result is not None else None,
            grading_max_natural_step=grading_max_step,
        )

    def compose_scene(
        self,
        authoring_ir: Mapping[str, Any],
        build_id: str | None = None,
        *,
        target_stage: str | None = None,
        expected_revision: int | None = None,
        grading_context: Mapping[str, Any] | None = None,
        constraints: Mapping[str, object] | None = None,
        constraints_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """簡潔 Authoring IR をコンパイル・検証し、StateStore へ永続化する。

        既存 ``build_id`` を更新する場合は ``expected_revision`` の明示指定が必須であり、
        既存部品の確定 ``sourceId`` を保持したまま新規部品のみ採番する。
        ``constraints`` または ``constraints_path`` でプロジェクトの配置制約を上書きできる。
        既存ビルドの更新時に両方を省略すると保存済み制約を引き継ぐ。
        """
        resolved_build_id = build_id if build_id is not None else f"build_{uuid4().hex[:12]}"
        current = self.state_store.load(resolved_build_id)
        if current is None:
            if expected_revision is not None and expected_revision != 0:
                raise RevisionConflict(None)
            save_expected_revision = 0
            next_revision = 1
            seq_holder = BuildState(build_id=resolved_build_id, revision=1)
            existing_ir: Mapping[str, Any] | None = None
        else:
            if expected_revision is None:
                raise WorldForgeError(
                    f"既存ビルド {resolved_build_id!r} を更新する場合は expected_revision の指定が必要です"
                )
            if expected_revision != current.revision:
                raise RevisionConflict(current)
            save_expected_revision = expected_revision
            next_revision = current.revision + 1
            seq_holder = BuildState(
                build_id=resolved_build_id,
                revision=next_revision,
                next_part_seq=dict(current.next_part_seq),
            )
            existing_ir = current.ir if current.ir else None

        resolved_constraints: PlacementConstraints | Mapping[str, object] | None = constraints
        discover_constraints = True
        if current is not None and constraints is None and constraints_path is None:
            resolved_constraints, discover_constraints = self._saved_constraints(current)

        compile_result = compile_authoring_ir(
            authoring_ir,
            physical_shapes=self._physical_shapes,
            state_store=seq_holder,
            target_stage=target_stage,
            catalog=self._catalog,
            existing_ir=existing_ir,
            constraints=resolved_constraints,
            constraints_path=constraints_path,
            discover_constraints=discover_constraints,
            project_root=self.project_root,
        )
        effective_grading_ctx: dict[str, Any] | None = None
        if grading_context is not None:
            effective_grading_ctx = dict(grading_context)
        elif current is not None and isinstance(current.metadata.get("gradingContext"), Mapping):
            effective_grading_ctx = dict(current.metadata["gradingContext"])

        report = self._verify_compile_result(
            compile_result,
            build_id=resolved_build_id,
            revision=next_revision,
            grading_context=effective_grading_ctx,
        )
        notices_json = [n.to_dict() for n in compile_result.notices]

        metadata_out: dict[str, Any] = {
            **compile_result.metadata,
            "placementConstraintsConfigured": compile_result.placement_constraints is not None,
            "lastReport": report.to_dict(),
            "changedBounds": None,
            "notices": notices_json,
            "stageLocked": False,
            "finalized": False,
        }
        if effective_grading_ctx is not None:
            metadata_out["gradingContext"] = effective_grading_ctx

        new_state = BuildState(
            build_id=resolved_build_id,
            revision=next_revision,
            stage=compile_result.stage,
            ir=compile_result.normalized_ir.to_dict(),
            next_part_seq=dict(compile_result.normalized_ir.next_part_seq),
            inspection=InspectionState(revision=next_revision),
            metadata=metadata_out,
        )
        self.state_store.save(new_state, expected_revision=save_expected_revision)

        return {
            **compile_result.metadata,
            "buildId": resolved_build_id,
            "revision": next_revision,
            "stage": compile_result.stage,
            "notices": notices_json,
            "report": report.to_dict(),
        }

    def patch_scene_part(
        self,
        build_id: str,
        expected_revision: int,
        target_source_id: str,
        patch: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """楽観ロック検証のうえ 1 部品のみ局所修正し、再コンパイル＋累積再検証を行う。"""
        current = self.state_store.load(build_id, expected_revision=expected_revision)
        if current is None:
            raise WorldForgeError(f"ビルドが見つかりません: {build_id!r}")

        before_result = self._compile_saved(current)
        patched_ir = patch_part(
            current.ir,
            target_source_id,
            patch,
            catalog=self._catalog,
        )
        after_result = self._compile_saved(current, ir=patched_ir)

        next_revision = current.revision + 1
        changed_bounds = _compute_changed_bounds(before_result.volume, after_result.volume)
        grading_ctx = (
            dict(current.metadata["gradingContext"])
            if isinstance(current.metadata.get("gradingContext"), Mapping)
            else None
        )
        report = self._verify_compile_result(
            after_result,
            build_id=build_id,
            revision=next_revision,
            grading_context=grading_ctx,
        )
        notices_json = [n.to_dict() for n in after_result.notices]

        metadata_out: dict[str, Any] = {
            **after_result.metadata,
            "placementConstraintsConfigured": after_result.placement_constraints is not None,
            "lastReport": report.to_dict(),
            "changedBounds": _aabb_to_list(changed_bounds),
            "notices": notices_json,
            "stageLocked": False,
            "finalized": False,
        }
        if grading_ctx is not None:
            metadata_out["gradingContext"] = grading_ctx

        new_state = BuildState(
            build_id=build_id,
            revision=next_revision,
            minecraft_version=current.minecraft_version,
            data_version=current.data_version,
            stage=current.stage,
            ir=after_result.normalized_ir.to_dict(),
            next_part_seq=dict(current.next_part_seq),
            inspection=InspectionState(revision=next_revision),
            metadata=metadata_out,
        )
        self.state_store.save(new_state, expected_revision=expected_revision)

        return {
            **after_result.metadata,
            "buildId": build_id,
            "revision": next_revision,
            "stage": current.stage,
            "targetSourceId": target_source_id,
            "changedBounds": _aabb_to_list(changed_bounds),
            "notices": notices_json,
            "report": report.to_dict(),
        }

    def inspect_build(
        self,
        build_id: str,
        *,
        shot_ids: Sequence[str] | None = None,
        stage_lock: bool = False,
        synthetic: bool = False,
        assets: str | Path | None = None,
        max_shots: int = MAX_STAGE_SHOTS,
        width: int = 640,
        height: int = 480,
    ) -> CallToolResult:
        """カメラ計画→実撮影（既撮影再利用）→L1 記録を行い、CallToolResult を返す。"""
        current = self.state_store.load(build_id)
        if current is None:
            raise WorldForgeError(f"ビルドが見つかりません: {build_id!r}")

        compile_result = self._compile_saved(current)
        volume = compile_result.volume

        report_raw = current.metadata.get("lastReport")
        if isinstance(report_raw, Mapping) and int(report_raw.get("revision", -1)) == current.revision:
            report = ViolationReport.from_dict(report_raw)
        else:
            report = self._verify_compile_result(
                compile_result,
                build_id=build_id,
                revision=current.revision,
            )

        changed_bounds = _aabb_from_list(current.metadata.get("changedBounds"))
        same_rev_inspection = current.inspection.revision == current.revision
        already_delivered = (
            set(current.inspection.delivered_shots) if same_rev_inspection else set()
        )
        already_rendered = (
            dict(current.inspection.rendered_shots) if same_rev_inspection else {}
        )

        # 全候補ショット（shot_ids 明示指定や再利用時の引き当て用）
        all_stage_specs = plan_inspection_shots(
            volume,
            report,
            changed_bounds=changed_bounds,
            stage_lock=True,
            delivered_shot_ids=(),
            max_shots=MAX_STAGE_SHOTS,
            stage=current.stage,
        )
        all_roi_specs = plan_inspection_shots(
            volume,
            report,
            changed_bounds=changed_bounds,
            stage_lock=False,
            delivered_shot_ids=(),
            max_shots=MAX_STAGE_SHOTS,
            stage=current.stage,
        )
        catalog_specs: dict[str, ContractShotSpec] = {
            spec.shot_id: spec for spec in (*all_roi_specs, *all_stage_specs)
        }

        if shot_ids is not None:
            selected_specs: list[ContractShotSpec] = []
            for sid in shot_ids:
                if sid not in catalog_specs:
                    raise WorldForgeError(f"未知または対象外の shot_id です: {sid!r}")
                selected_specs.append(catalog_specs[sid])
            target_specs = tuple(selected_specs[:max_shots])
        else:
            target_specs = plan_inspection_shots(
                volume,
                report,
                changed_bounds=changed_bounds,
                stage_lock=stage_lock,
                delivered_shot_ids=already_delivered,
                max_shots=max_shots,
                stage=current.stage,
            )
            # 同一 revision の対象ショットが全て既配信済みなら既撮影成果物を再利用して返す
            if not target_specs:
                fallback = all_stage_specs if stage_lock else all_roi_specs
                target_specs = tuple(fallback[:max_shots])

        render_dir = self._render_dir(build_id, current.revision)
        violation_by_id = {v.violation_id: v for v in report.violations}

        to_render: list[ContractShotSpec] = []
        reused_ids: set[str] = set()
        for spec in target_specs:
            png_path = render_dir / f"{spec.shot_id}.png"
            json_path = render_dir / f"{spec.shot_id}.json"
            if (
                spec.shot_id in already_rendered
                and png_path.is_file()
                and png_path.stat().st_size > 0
                and json_path.is_file()
            ):
                reused_ids.add(spec.shot_id)
            else:
                to_render.append(spec)

        newly_rendered_legends: dict[str, dict[str, Any]] = {}
        if to_render:
            def _has_visible_cell(box: AABB) -> bool:
                for pos, st in volume:
                    if st.id != "minecraft:air" and box.contains(pos):
                        return True
                return False

            headless_shots = []
            for spec in to_render:
                frame_bounds: AABB | None = None
                if spec.kind == "violation_closeup" and spec.overlays and spec.overlays.violation_ids:
                    v_item = violation_by_id.get(spec.overlays.violation_ids[0])
                    if v_item is not None:
                        frame_bounds = v_item.bounds
                elif spec.shot_id == "roi_changed_bounds" and changed_bounds is not None:
                    frame_bounds = changed_bounds
                if frame_bounds is not None and not _has_visible_cell(frame_bounds):
                    expanded = AABB(
                        frame_bounds.min - Vec3(1, 1, 1),
                        frame_bounds.max + Vec3(1, 1, 1),
                    )
                    frame_bounds = expanded if _has_visible_cell(expanded) else None
                headless_shots.append(
                    shot_from_contract(
                        spec,
                        report,
                        revision=current.revision,
                        bounds=frame_bounds,
                    )
                )

            scene_bytes = export_scene(volume)
            resolved_assets = Path(assets).resolve() if assets is not None else self._assets_dir
            legends = render_shots(
                scene_bytes,
                headless_shots,
                render_dir,
                assets=resolved_assets,
                synthetic=synthetic,
                width=width,
                height=height,
            )
            for spec, legend in zip(to_render, legends, strict=True):
                if int(legend.get("pendingChunkCount", -1)) != 0:
                    raise WorldForgeError(
                        f"描画未完了のショットがあります: {spec.shot_id} "
                        f"(pendingChunkCount={legend.get('pendingChunkCount')})"
                    )
                newly_rendered_legends[spec.shot_id] = legend

        artifacts: list[RenderedShotArtifact] = []
        for spec in target_specs:
            png_path = render_dir / f"{spec.shot_id}.png"
            if spec.shot_id in newly_rendered_legends:
                legend_data = newly_rendered_legends[spec.shot_id]
                reused = False
            else:
                legend_data = json.loads((render_dir / f"{spec.shot_id}.json").read_text(encoding="utf-8"))
                reused = True
            if int(legend_data.get("pendingChunkCount", -1)) != 0:
                raise WorldForgeError(
                    f"キャッシュ凡例の描画が完了していません: {spec.shot_id}"
                )
            artifacts.append(
                RenderedShotArtifact(
                    shot_id=spec.shot_id,
                    png_path=png_path,
                    legend=legend_data,
                    reused=reused,
                )
            )

        summary = {
            **compile_result.metadata,
            "buildId": build_id,
            "revision": current.revision,
            "stage": current.stage,
            "stageLock": stage_lock,
            "passed": report.passed,
            "errorCount": report.error_count,
            "warningCount": report.warning_count,
            "reusedShots": sorted(reused_ids),
            "renderedShots": [spec.shot_id for spec in to_render],
        }
        content_blocks, rendered_hashes, delivered_ids = build_l1_inspection_content(
            summary,
            artifacts,
        )
        record_l1_delivery(
            self.state_store,
            build_id,
            current.revision,
            rendered_hashes,
            delivered_ids,
        )
        return CallToolResult(content=content_blocks, isError=False)

    def advance_stage(
        self,
        build_id: str,
        expected_revision: int,
        target_stage: str,
    ) -> dict[str, Any]:
        """隣接 Stage 遷移または最終 Stage 確定を行う。

        - 遷移可能なのは隣接次 Stage (``STAGE_INDEX[target] == STAGE_INDEX[current] + 1``)
          または最終 Stage (``props_weathering``) の確定のみ。
        - 途中 Stage の飛び越し・後退・非最終 Stage での同一 Stage 再指定は拒否する。
        - 遷移先へ進んだ直後は未確定 (``stageLocked=False, finalized=False``) とし、
          最終 Stage の確定時のみ ``error_count == 0`` かつ必須 L1 ショット配信済みを確認して
          ``finalized=True, stageLocked=True`` を保存する。
        """
        if target_stage not in STAGE_INDEX:
            raise WorldForgeError(f"未対応の target_stage です: {target_stage!r}")

        current = self.state_store.load(build_id, expected_revision=expected_revision)
        if current is None:
            raise WorldForgeError(f"ビルドが見つかりません: {build_id!r}")

        cur_idx = STAGE_INDEX[current.stage]
        tgt_idx = STAGE_INDEX[target_stage]
        final_stage = STAGES[-1]
        is_finalizing = current.stage == final_stage and target_stage == final_stage
        is_adjacent_advance = tgt_idx == cur_idx + 1

        if tgt_idx < cur_idx:
            raise WorldForgeError(
                f"ステージを後退させることはできません: {current.stage!r} -> {target_stage!r}"
            )
        if not is_finalizing and not is_adjacent_advance:
            if tgt_idx == cur_idx:
                raise WorldForgeError(
                    f"非最終ステージで同一ステージへの再指定はできません: {current.stage!r} -> {target_stage!r}"
                )
            raise WorldForgeError(
                f"途中ステージを飛び越して遷移することはできません: {current.stage!r} -> {target_stage!r}"
            )

        current_compile = self._compile_saved(current)
        grading_ctx = (
            dict(current.metadata["gradingContext"])
            if isinstance(current.metadata.get("gradingContext"), Mapping)
            else None
        )
        current_report = self._verify_compile_result(
            current_compile,
            build_id=build_id,
            revision=current.revision,
            grading_context=grading_ctx,
        )
        if current_report.error_count > 0:
            raise WorldForgeError(
                f"ステージ遷移を拒否しました: 未解決の error 違反が {current_report.error_count} 件あります"
            )

        if (
            current.inspection.revision != current.revision
            or not current.inspection.l1_emitted
            or not current.inspection.delivered_shots
        ):
            raise WorldForgeError(
                f"ステージ遷移を拒否しました: revision={current.revision} の L1 視覚検査ショットが未配信です"
            )

        required_shots = required_stage_shot_ids(current.stage)
        delivered_set = set(current.inspection.delivered_shots)
        missing_shots = [sid for sid in required_shots if sid not in delivered_set]
        if missing_shots:
            raise WorldForgeError(
                f"ステージ遷移を拒否しました: 必須 L1 視覚ショットが不足しています "
                f"(stage={current.stage}, missing={missing_shots})"
            )

        next_revision = current.revision + 1
        next_compile = self._compile_saved(current, target_stage=target_stage)
        next_report = self._verify_compile_result(
            next_compile,
            build_id=build_id,
            revision=next_revision,
            grading_context=grading_ctx,
        )
        if is_finalizing and next_report.error_count > 0:
            raise WorldForgeError(
                f"最終ステージ確定を拒否しました: 未解決の error 違反が {next_report.error_count} 件あります"
            )
        notices_json = [n.to_dict() for n in next_compile.notices]

        metadata_out: dict[str, Any] = {
            **next_compile.metadata,
            "placementConstraintsConfigured": next_compile.placement_constraints is not None,
            "lastReport": next_report.to_dict(),
            "changedBounds": None,
            "notices": notices_json,
            "stageLocked": is_finalizing,
            "finalized": is_finalizing,
            "previousStage": current.stage,
        }
        if grading_ctx is not None:
            metadata_out["gradingContext"] = grading_ctx

        new_state = BuildState(
            build_id=build_id,
            revision=next_revision,
            minecraft_version=current.minecraft_version,
            data_version=current.data_version,
            stage=target_stage,
            ir=next_compile.normalized_ir.to_dict(),
            next_part_seq=dict(current.next_part_seq),
            inspection=InspectionState(revision=next_revision),
            metadata=metadata_out,
        )
        self.state_store.save(new_state, expected_revision=expected_revision)

        return {
            **next_compile.metadata,
            "buildId": build_id,
            "previousStage": current.stage,
            "stage": target_stage,
            "revision": next_revision,
            "stageLocked": is_finalizing,
            "finalized": is_finalizing,
            "deliveredShotsForPreviousRevision": list(current.inspection.delivered_shots),
            "report": next_report.to_dict(),
        }

    def export_build(
        self,
        build_id: str,
        output_path: str | Path,
        format: ExportFormat = "schem",
        *,
        name: str | None = None,
    ) -> dict[str, Any]:
        """確定済み Volume から純関数静的出力（.schem / .litematic、MC 26.4.1 / DataVersion 5141）を行う。"""
        if format not in ("schem", "litematic"):
            raise WorldForgeError(f"未対応の出力形式です: {format!r}（許可: 'schem', 'litematic'）")

        current = self.state_store.load(build_id)
        if current is None:
            raise WorldForgeError(f"ビルドが見つかりません: {build_id!r}")

        if not bool(current.metadata.get("finalized", False)) or current.stage != STAGES[-1]:
            raise WorldForgeError(
                f"出力を拒否しました: ビルド {build_id!r} は最終ステージ確定（finalized=True）されていません "
                f"(stage={current.stage!r}, finalized={bool(current.metadata.get('finalized', False))})"
            )

        compile_result = self._compile_saved(current)
        report = self._verify_compile_result(
            compile_result,
            build_id=build_id,
            revision=current.revision,
        )
        if report.error_count > 0:
            raise WorldForgeError(
                f"出力を拒否しました: 未解決の error 違反が {report.error_count} 件あります"
            )

        target_path = Path(output_path)
        if format == "schem":
            exported = export_schem(
                compile_result.volume,
                target_path,
                data_version=current.data_version,
            )
        else:
            exported = export_litematic(
                compile_result.volume,
                target_path,
                name=name or build_id,
                data_version=current.data_version,
            )

        return {
            **compile_result.metadata,
            "buildId": build_id,
            "revision": current.revision,
            "format": format,
            "outputPath": str(exported),
            "minecraftVersion": current.minecraft_version,
            "dataVersion": current.data_version,
            "blockCount": len(compile_result.volume),
        }


def create_mcp_server(
    service: WorldForgeService | None = None,
    *,
    state_root: str | Path | None = None,
    assets_dir: str | Path | None = None,
) -> FastMCP:
    """5 ツールを登録した ``FastMCP('worldforge')`` インスタンスを構築する。"""
    resolved_service = service or WorldForgeService(
        state_root or os.environ.get("WORLDFORGE_STATE_ROOT", ".worldforge-state"),
        assets_dir=assets_dir or os.environ.get("WORLDFORGE_ASSETS_DIR"),
    )
    server = FastMCP("worldforge")

    @server.tool(name="compose_scene")
    def compose_scene(
        authoring_ir: dict[str, Any],
        build_id: str | None = None,
        target_stage: str | None = None,
        expected_revision: int | None = None,
        constraints: dict[str, Any] | None = None,
        constraints_path: str | None = None,
    ) -> dict[str, Any]:
        """Authoring IR をコンパイル・検証し、ビルド状態を永続化する。"""
        return resolved_service.compose_scene(
            authoring_ir,
            build_id=build_id,
            target_stage=target_stage,
            expected_revision=expected_revision,
            constraints=constraints,
            constraints_path=constraints_path,
        )

    @server.tool(name="patch_scene_part")
    def patch_scene_part(
        build_id: str,
        expected_revision: int,
        target_source_id: str,
        patch: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """指定 sourceId の 1 部品のみを楽観ロック付きで修正し、累積再検証する。"""
        return resolved_service.patch_scene_part(
            build_id,
            expected_revision,
            target_source_id,
            patch,
        )

    @server.tool(name="inspect_build")
    def inspect_build(
        build_id: str,
        shot_ids: list[str] | None = None,
        stage_lock: bool = False,
        synthetic: bool = False,
    ) -> CallToolResult:
        """ROI 優先または Stage 確定差分で撮影し、TextContent + ImageContent を返す。"""
        return resolved_service.inspect_build(
            build_id,
            shot_ids=shot_ids,
            stage_lock=stage_lock,
            synthetic=synthetic,
        )

    @server.tool(name="advance_stage")
    def advance_stage(
        build_id: str,
        expected_revision: int,
        target_stage: str,
    ) -> dict[str, Any]:
        """error 0 件かつ必須 L1 視覚ショット配信済みの場合のみステージ遷移を許可する。"""
        return resolved_service.advance_stage(
            build_id,
            expected_revision,
            target_stage,
        )

    @server.tool(name="export_build")
    def export_build(
        build_id: str,
        output_path: str,
        format: ExportFormat = "schem",
    ) -> dict[str, Any]:
        """確定 Volume から .schem または .litematic (MC 26.4.1 / DataVersion 5141) を静的出力する。"""
        return resolved_service.export_build(
            build_id,
            output_path,
            format=format,
        )

    return server
