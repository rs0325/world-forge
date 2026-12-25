"""WF-33 + M3統合: 既存ワールド読取→造成融合生成→3相ライブ設置・部分改修・安全Undo E2E。

以下を一貫検証する:
1. M3 公開 API 再エクスポートおよび VerificationEngine Stage 0 造成ゲート統合配線（後方互換含む）
2. (a) SimulatedMinecraftBridge 上の完全ライブ造成融合 E2E（読取→Stage 0〜4 造成融合＆累積検証→
   3相ライブ適用＆読戻し→単一 sourceId 部分改修→プレイヤー競合注入＆支持体退避連鎖保留付き安全 Undo、
   および未検証 BlockEntity 上書き拒否 UNSAFE_BLOCK_ENTITY_OVERWRITE）
3. (b) Playwright ヘッドレス視覚確認（WF_RENDER_SMOKE=1 時に造成融合村を撮影、pendingChunkCount==0）
4. (c) 実公式バニラ ``server-26.4.1.jar``（127.0.0.1・online-mode=false・Mod ゼロ）に対する
   ``LocalVanillaServer`` + ``VanillaProtocolBridge`` + ``LiveFusionWorkflow`` ライブ E2E 検証
   （重力砂・壁付松明・二段扉・アイテム入りチェスト＆看板＆型付き配列 NBT 往復・負座標・
   3 棟造成融合・単一 ``sourceId`` 部分改修・競合スキップ安全 Undo・終了後残留 Java プロセスゼロ）。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nbtlib import Byte, ByteArray, Compound, Double, Float, Int, IntArray, List, Long, LongArray, Short, String
from PIL import Image

from worldforge.bridge import (
    ApplyPhaseResult,
    BlockOp,
    LiveFusionWorkflow,
    LiveSessionManager,
    LocalVanillaServer,
    SimulatedMinecraftBridge,
    UndoJournal,
    UnsafeBlockEntityOverwriteError,
    VanillaProtocolBridge,
    default_blocks_report_path,
    default_server_jar_path,
    normalize_be_nbt,
)
from worldforge.ir import (
    AUTHORING_IR_VERSION,
    CompoundBuildingConfig,
    DistrictBuildingSpec,
    FusedBuildingPlacement,
    PlotSpec,
    RoofWing,
    SiteFusionSpec,
    VerticalAccessSpec,
    build_terrain_road_network,
    compile_authoring_ir,
    compile_terrain_district_fusion,
    extract_surface_heightmap,
    fuse_building_on_terrain,
    grade_site,
    route_contour_road,
    verify_terrain_district_fusion,
)
from worldforge.ir.grading import serialize_grading_context
from worldforge.mcp.server import WorldForgeService
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.render.headless import ShotSpec, render_shots
from worldforge.render.scene import export_scene
from worldforge.storage.volume import BlockVolume
from worldforge.verify import VerificationEngine, verify_grading

_AIR = BlockState.parse("minecraft:air")
_BEDROCK = BlockState.parse("minecraft:bedrock")
_STONE = BlockState.parse("minecraft:stone")
_DIRT = BlockState.parse("minecraft:dirt")
_GRASS = BlockState.parse("minecraft:grass_block")
_GRAVEL = BlockState.parse("minecraft:gravel")
_WATER = BlockState.parse("minecraft:water")
_CHEST = BlockState.parse("minecraft:chest[facing=south]")
_TORCH = BlockState.parse("minecraft:torch")


def _make_river_and_slope_terrain(
    *,
    size_x: int = 56,
    size_z: int = 44,
) -> BlockVolume:
    """西岸丘陵・中央蛇行河川・東岸斜面を持つ決定的既存ワールド地形を構築する。"""
    vol = BlockVolume()
    water_level = 6

    for z in range(size_z):
        river_cx = 26.0 + 1.5 * np.sin(z / 9.0)
        for x in range(size_x):
            dist_river = abs(x - river_cx)
            if dist_river <= 2.3:
                h = 3 if dist_river <= 1.2 else 4
                is_river = True
            elif x < river_cx:
                slope = 7.0 + (22 - x) * 0.08 + (20 - z) * 0.04
                h = int(round(max(7.0, min(10.0, slope))))
                is_river = False
            else:
                slope = 7.0 + (x - 30) * 0.22 + (30 - z) * 0.08
                h = int(round(max(7.0, min(13.0, slope))))
                is_river = False

            vol.set(Vec3(x, 0, z), _BEDROCK, source_id="terrain.bedrock")
            for y in range(1, h):
                blk = _DIRT if y >= h - 2 else _STONE
                vol.set(Vec3(x, y, z), blk, source_id="terrain.subsoil")
            vol.set(
                Vec3(x, h, z),
                _GRAVEL if is_river else _GRASS,
                source_id="terrain.surface",
            )
            if is_river:
                for y in range(h + 1, water_level + 1):
                    vol.set(Vec3(x, y, z), _WATER, source_id="terrain.water")

    return vol


def _cottage_authoring_ir(*, building_id: str = "cottage_west") -> dict[str, Any]:
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": building_id,
                "size": [9, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"host": "north", "type": "opening.framed_door", "u": 4},
                            {
                                "id": "south_window",
                                "host": "south",
                                "type": "opening.shuttered_window",
                                "u": 3,
                                "size": [2, 2],
                            },
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }


def _three_building_placements() -> tuple[FusedBuildingPlacement, ...]:
    """切盛土コテージ＋石垣擁壁 L 字複合屋根棟＋川辺高床見張り塔の 3 棟配置。"""
    return (
        FusedBuildingPlacement(
            plot=PlotSpec(
                plot_id="west_cottage",
                origin=(5, 29),
                size=(9, 7),
                facing="north",
                building=DistrictBuildingSpec(
                    building_id="cottage_west",
                    kind="authoring_ir",
                    authoring_ir=_cottage_authoring_ir(building_id="cottage_west"),
                ),
            ),
            strategy="cut_and_fill",
            pad_margin=1,
        ),
        FusedBuildingPlacement(
            plot=PlotSpec(
                plot_id="east_guildhall",
                origin=(36, 9),
                size=(9, 10),
                facing="south",
                building=DistrictBuildingSpec(
                    building_id="guildhall_east",
                    kind="compound_roof",
                    compound=CompoundBuildingConfig(
                        roof_type="gable_multi",
                        wings=(
                            RoofWing(x0=0, z0=0, width=9, depth=6, axis="x", wing_id="main"),
                            RoofWing(x0=0, z0=6, width=5, depth=4, axis="z", wing_id="side"),
                        ),
                        wall_height=4,
                        stories=1,
                        overhang=1,
                        door_face="south",
                    ),
                ),
            ),
            strategy="retaining_wall",
            pad_margin=1,
        ),
        FusedBuildingPlacement(
            plot=PlotSpec(
                plot_id="river_watchtower",
                origin=(18, 6),
                size=(7, 7),
                facing="south",
                building=DistrictBuildingSpec(
                    building_id="watchtower_river",
                    kind="compound_roof",
                    compound=CompoundBuildingConfig(
                        roof_type="hip",
                        wings=(RoofWing(x0=0, z0=0, width=7, depth=7, wing_id="tower"),),
                        wall_height=4,
                        stories=2,
                        overhang=1,
                        door_face="south",
                    ),
                    vertical_access=(
                        VerticalAccessSpec(
                            kind="ladder",
                            position=(3, 1),
                            y_start=1,
                            y_end=4,
                            facing="south",
                            upper_target_offset=(0, 1, 1),
                        ),
                    ),
                ),
            ),
            strategy="stilts",
            pad_margin=1,
        ),
    )


def _find_conflict_and_support_pair(
    apply_record_before: dict[Vec3, Any],
    apply_record_applied: dict[Vec3, Any],
) -> tuple[Vec3, Vec3]:
    """融合適用で新規設置された剛体支持体とその直上の新規変更セル対を探す。"""
    for pos, app_rec in sorted(
        apply_record_applied.items(),
        key=lambda kv: (kv[0].y, kv[0].z, kv[0].x),
    ):
        before_rec = apply_record_before.get(pos)
        if before_rec is None or before_rec.state != _AIR:
            continue
        if app_rec.state.id not in (
            "minecraft:oak_planks",
            "minecraft:spruce_planks",
            "minecraft:stone_bricks",
            "minecraft:cobblestone",
        ):
            continue
        above = pos + Vec3(0, 1, 0)
        above_before = apply_record_before.get(above)
        above_app = apply_record_applied.get(above)
        if (
            above_before is not None
            and above_app is not None
            and above_before.state == _AIR
            and above_app.state != _AIR
            and above_app.state != _TORCH
        ):
            return pos, above
    raise AssertionError("競合注入用の剛体支持体＋直上セル対が見つかりませんでした")


def test_m3_public_api_exports_and_engine_stage0_grading_gate() -> None:
    """M3 公開 API 再エクスポートと VerificationEngine の Stage 0 造成ゲート有効化・後方互換を検証。"""
    assert callable(extract_surface_heightmap)
    assert callable(grade_site)
    assert callable(fuse_building_on_terrain)
    assert callable(route_contour_road)
    assert callable(build_terrain_road_network)
    assert callable(compile_terrain_district_fusion)
    assert callable(verify_terrain_district_fusion)
    assert callable(verify_grading)
    assert SiteFusionSpec is not None
    assert LiveFusionWorkflow is not None

    # 斜面地形 + 小住宅を WF-31 造成融合し、VerificationEngine で Stage 0 造成ゲートを検証
    terrain = BlockVolume()
    for z in range(24):
        for x in range(24):
            h = 5 + x // 6
            terrain.set(Vec3(x, 0, z), _BEDROCK, source_id="terrain.bedrock")
            for y in range(1, h):
                terrain.set(Vec3(x, y, z), _DIRT if y >= h - 2 else _STONE, source_id="terrain.subsoil")
            terrain.set(Vec3(x, h, z), _GRASS, source_id="terrain.surface")

    natural = extract_surface_heightmap(terrain)
    cottage_ir = _cottage_authoring_ir(building_id="gate_cottage")
    cottage_ir["buildings"][0]["origin"] = [7, 8]
    grading = grade_site((7, 8, 9, 7), volume=terrain, heightmap=natural, strategy="cut_and_fill")
    cottage_ir["buildings"][0]["baseY"] = grading.building_base_y
    compiled = compile_authoring_ir(cottage_ir, target_stage="props_weathering")

    engine = VerificationEngine()

    # 1. grading_result 未指定時は M1/M2 平坦仮想地盤モードと 100% 後方互換
    rep_legacy = engine.verify(
        compiled.volume,
        build_id="m3_gate_legacy",
        revision=1,
        ground_y=grading.building_base_y,
        clearances=[(c.owner_id, c.kind, c.bounds) for c in compiled.clearances],
        normalized_ir=compiled.normalized_ir,
        stage="props_weathering",
        structural_source_ids=compiled.structural_source_ids,
        entry_anchor=compiled.entry_anchor,
        traversal_targets=compiled.traversal_targets,
    )
    assert rep_legacy.passed is True

    # 2. grading_result + natural_heightmap 指定時は Stage 0〜4 すべてで造成ゲートが通過
    for st in ("site_anchor", "structural_frame", "envelope_roof", "openings_trims", "props_weathering"):
        st_compiled = compile_authoring_ir(cottage_ir, target_stage=st)
        rep = engine.verify(
            st_compiled.volume,
            build_id="m3_gate_normal",
            revision=1,
            ground_y=grading.building_base_y,
            clearances=[(c.owner_id, c.kind, c.bounds) for c in st_compiled.clearances],
            normalized_ir=st_compiled.normalized_ir,
            stage=st,
            structural_source_ids=st_compiled.structural_source_ids,
            entry_anchor=st_compiled.entry_anchor,
            traversal_targets=st_compiled.traversal_targets,
            grading_result=grading,
            natural_heightmap=natural,
            grading_building_volume=st_compiled.volume,
        )
        assert rep.passed is True, f"stage={st}: {[v.to_dict() for v in rep.violations]}"

    # 3. 造成パッド直下に空洞を注入すると Stage 0（site_anchor）および Stage 4 で UNGROUNDED_FOUNDATION 検出
    grading.volume.set(Vec3(10, grading.pad_y, 10), _AIR, source_id="test.defect")
    rep_defect_s0 = engine.verify(
        compiled.volume,
        build_id="m3_gate_defect",
        revision=2,
        ground_y=grading.building_base_y,
        normalized_ir=compiled.normalized_ir,
        stage="site_anchor",
        grading_result=grading,
        natural_heightmap=natural,
        grading_building_volume=compiled.volume,
    )
    assert any(v.code == "UNGROUNDED_FOUNDATION" for v in rep_defect_s0.violations)


def test_m3_live_fusion_e2e_on_simulated_bridge(tmp_path: Path) -> None:
    """(a) SimulatedMinecraftBridge 上の完全 E2E（読取→造成融合→3相適用→単一sourceId改修→競合安全Undo）。"""
    terrain_vol = _make_river_and_slope_terrain()
    bridge = SimulatedMinecraftBridge(
        supports_block_entity_read=True,
        supports_block_entity_write=True,
        strict_physics=True,
    )

    # 既存ワールド投入（斜面＋河川）
    for pos, st in terrain_vol:
        bridge.set_block_direct(pos, st)

    # 範囲外の既存プレイヤーチェスト（アイテム NBT 付き）を南西端へ配置
    terrain_surface = extract_surface_heightmap(terrain_vol)
    chest_x, chest_z = 1, 41
    chest_pos = Vec3(chest_x, terrain_surface.height_at(chest_x, chest_z) + 1, chest_z)
    chest_nbt = {"Items": [{"id": "minecraft:diamond", "Count": 9, "Slot": 0}]}
    bridge.set_block_direct(chest_pos, _CHEST, nbt=chest_nbt)

    world_bounds = AABB(Vec3(0, 0, 0), Vec3(55, 28, 43))
    journal = UndoJournal(tmp_path / "m3_sim_undo.sqlite")
    try:
        with LiveFusionWorkflow(
            bridge,
            journal,
            build_id="m3_sim_e2e",
            state_root=tmp_path / "state",
        ) as wf:
            # 1. 既存ワールド読取（標高マップ・水面マスク・既存 BlockEntity 抽出）
            existing = wf.read_existing_terrain(world_bounds)
            assert existing.surface.water_mask.any()
            assert chest_pos in existing.existing_block_entities
            assert existing.snapshot.nbt_at(chest_pos) == chest_nbt

            # 2. Stage 0〜4 造成融合生成＆累積検証（0 エラー、橋・階段経由 100% 到達）
            plan = wf.plan_and_verify_fusion(
                existing,
                _three_building_placements(),
                fusion_id="sim_river_town",
                road_origin_xz=(4, 20),
                road_width=3,
                road_clearance_height=4,
                lantern_spacing=8,
                seed=2026,
            )
            assert plan.passed is True
            assert plan.error_count == 0
            assert len(plan.fusion_result.road_network.bridge_cells) > 0
            assert len(plan.fusion_result.road_network.stair_cells) > 0
            assert "west_cottage" in plan.stage_reports
            assert plan.stage_reports["west_cottage"].passed is True
            # 複合屋根棟も無言スキップされず stage_reports に含まれること
            assert "east_guildhall" in plan.stage_reports
            assert plan.stage_reports["east_guildhall"].passed is True
            assert "river_watchtower" in plan.stage_reports
            assert plan.stage_reports["river_watchtower"].passed is True

            # 3. 3 相ライブ適用＆読戻し確認（範囲外チェスト NBT 無傷、脱落・落下 0 件）
            bridge.reset_physics_events()
            applied = wf.apply_fusion_live(plan)
            assert applied.apply_result.status == "applied"
            assert applied.apply_result.partial_failures == ()
            assert bridge.dropped_items == []
            assert bridge.fallen_blocks == []
            assert applied.readback_snapshot.state_at(chest_pos) == _CHEST
            assert applied.readback_snapshot.nbt_at(chest_pos) == chest_nbt

            # 4. 単一 sourceId 部分改修（同一建物外接箱内のプレイヤー手修正保全＋対象外全セル完全一致＋0差分no-op＋検証失敗時IR非汚染）
            cottage_rec = next(r for r in plan.fusion_result.buildings if r.plot_id == "west_cottage")
            cottage_env = cottage_rec.building.envelope_bounds
            # 同一建物外接箱内の非対象空気セルへプレイヤー手修正ブロックを配置
            player_edit_pos: Vec3 | None = None
            for py in range(cottage_env.min.y + 1, cottage_env.max.y):
                for pz in range(cottage_env.min.z + 1, cottage_env.max.z):
                    for px in range(cottage_env.min.x + 1, cottage_env.max.x):
                        cand = Vec3(px, py, pz)
                        if bridge.get_block(cand) == _AIR and bridge.get_block(cand - Vec3(0, 1, 0)) != _AIR:
                            player_edit_pos = cand
                            break
                    if player_edit_pos is not None:
                        break
                if player_edit_pos is not None:
                    break
            assert player_edit_pos is not None
            player_edit_block = BlockState.parse("minecraft:bookshelf")
            bridge.set_block_direct(player_edit_pos, player_edit_block)

            cottage_before_sids = {
                sid
                for pos, _st in plan.fusion_result.volume
                if (sid := plan.fusion_result.volume.source_id_at(pos)) is not None
                and sid.startswith("site.fusion.sim_river_town.plot.west_cottage.")
            }
            target_sid = "cottage_west.s1.south_window"

            # 部分改修前の全セル (BlockState, sourceId, NBT) スナップショットを取得
            before_world_snap = bridge.read_region(world_bounds)
            before_all_cells: dict[Vec3, tuple[BlockState, str | None, dict[str, Any] | None]] = {}
            for pos, st in before_world_snap.volume:
                before_all_cells[pos] = (
                    st,
                    plan.fusion_result.volume.source_id_at(pos),
                    before_world_snap.nbt_at(pos),
                )

            # 4a. 検証失敗する部分改修（禁止ブロック barrier）が保存済み IR を汚染しないこと
            svc_bid = plan.authoring_build_ids["west_cottage"]
            state_before_fail = wf.service.state_store.load(svc_bid)
            assert state_before_fail is not None
            with pytest.raises(WorldForgeError):
                wf.patch_building_part_live(
                    plan,
                    "west_cottage",
                    target_sid,
                    {"roles": {"glazing": "minecraft:barrier"}},
                )
            state_after_fail = wf.service.state_store.load(svc_bid)
            assert state_after_fail is not None
            assert state_after_fail.revision == state_before_fail.revision
            assert state_after_fail.ir == state_before_fail.ir

            # 4b. 正常な部分改修（最小差分適用）
            bridge.reset_physics_events()
            patched = wf.patch_building_part_live(
                plan,
                "west_cottage",
                target_sid,
                {"roles": {"glazing": "minecraft:light_blue_stained_glass_pane"}},
            )
            assert patched.stage_report.passed is True
            assert patched.fusion_report.passed is True
            assert patched.apply_result.status == "applied"
            assert patched.apply_result.partial_failures == ()
            assert bridge.dropped_items == []
            assert bridge.fallen_blocks == []
            assert patched.changed_bounds is not None
            assert len(patched.apply_result.diff.all_ops) < len(applied.apply_result.diff.all_ops) // 10

            # 同一建物外接箱内のプレイヤー手修正ブロックが無傷で残っていること
            assert bridge.get_block(player_edit_pos) == player_edit_block

            # 対象外セル全件の (BlockState, sourceId, NBT) が部分改修前後で完全一致すること
            after_world_snap = bridge.read_region(world_bounds)
            touched_by_patch = patched.apply_result.diff.touched_positions
            for pos in before_all_cells.keys() | {p for p, _ in after_world_snap.volume}:
                if pos in touched_by_patch:
                    continue
                b_st = before_world_snap.state_at(pos)
                a_st = after_world_snap.state_at(pos)
                b_sid = plan.fusion_result.volume.source_id_at(pos)
                a_sid = patched.plan.fusion_result.volume.source_id_at(pos)
                b_nbt = before_world_snap.nbt_at(pos)
                a_nbt = after_world_snap.nbt_at(pos)
                assert (a_st, a_sid, a_nbt) == (b_st, b_sid, b_nbt), f"対象外セル {pos} が変化しました"

            # 変更対象以外の sourceId が完全に不変であること
            cottage_after_sids = {
                sid
                for pos, _st in patched.plan.fusion_result.volume
                if (sid := patched.plan.fusion_result.volume.source_id_at(pos)) is not None
                and sid.startswith("site.fusion.sim_river_town.plot.west_cottage.")
            }
            assert cottage_after_sids == cottage_before_sids

            # ライブ読戻しに改修後のガラス板が反映され、範囲外チェストも無傷であること
            patched_glass_positions = [
                pos
                for pos, st in patched.plan.fusion_result.volume
                if st.id == "minecraft:light_blue_stained_glass_pane"
                and (patched.plan.fusion_result.volume.source_id_at(pos) or "").endswith(target_sid)
            ]
            assert len(patched_glass_positions) > 0
            for gp in patched_glass_positions:
                assert bridge.get_block(gp).id == "minecraft:light_blue_stained_glass_pane"
            assert bridge.get_nbt(chest_pos) == chest_nbt

            # 4c. 差分ゼロ改修がライブ書込みゼロの no-op になること
            tx_count_before_noop = len(journal.list_transactions("m3_sim_e2e"))
            noop = wf.patch_building_part_live(
                patched.plan,
                "west_cottage",
                target_sid,
                {"roles": {"glazing": "minecraft:light_blue_stained_glass_pane"}},
            )
            assert noop.apply_result.status == "no_op"
            assert noop.apply_result.applied_count == 0
            assert noop.changed_bounds is None
            assert noop.tx_id == ""
            assert len(journal.list_transactions("m3_sim_e2e")) == tx_count_before_noop
            assert bridge.get_block(player_edit_pos) == player_edit_block

            # 5. 部分改修トランザクションのクリーン Undo -> 保存 IR 復元＆desynced で次回改修を明示拒否
            undo_patch = wf.safe_undo(patched.tx_id)
            assert undo_patch.status == "undone"
            assert undo_patch.conflict_cells == ()
            assert undo_patch.partial_failures == ()
            assert wf.is_desynced("sim_river_town") is True
            restored_state = wf.service.state_store.load(svc_bid)
            assert restored_state is not None
            assert restored_state.ir == state_before_fail.ir
            with pytest.raises(WorldForgeError, match="desynced"):
                wf.patch_building_part_live(
                    patched.plan,
                    "west_cottage",
                    target_sid,
                    {"roles": {"glazing": "minecraft:glass_pane"}},
                )

            # 6. プレイヤー手修正競合（剛体支持体直上への松明設置）注入 -> safe_undo
            bridge.set_block_direct(player_edit_pos, _AIR)  # 事前配置した手修正を除去して元テスト条件へ戻す
            tx_record = journal.get_transaction(applied.tx_id)
            assert tx_record is not None
            support_pos, conflict_pos = _find_conflict_and_support_pair(
                tx_record.before_cells,
                tx_record.applied_cells,
            )
            bridge.set_block_direct(conflict_pos, _TORCH)

            bridge.reset_physics_events()
            undo_fusion = wf.safe_undo(applied.tx_id)
            assert undo_fusion.status == "partial_undo"
            assert conflict_pos in undo_fusion.conflict_cells
            assert support_pos in undo_fusion.deferred_cells
            assert undo_fusion.partial_failures == ()
            assert undo_fusion.restored_count > 0
            assert bridge.dropped_items == []
            assert bridge.fallen_blocks == []

            # 競合セルと保留支持体は保全され、それ以外は元の斜面地形＋範囲外チェストへ完全復元
            assert bridge.get_block(conflict_pos) == _TORCH
            assert bridge.get_block(support_pos) == tx_record.applied_cells[support_pos].state
            assert bridge.get_block(chest_pos) == _CHEST
            assert bridge.get_nbt(chest_pos) == chest_nbt

            protected = set(undo_fusion.conflict_cells) | set(undo_fusion.deferred_cells)
            for pos, before_rec in tx_record.before_cells.items():
                if pos in protected:
                    continue
                assert bridge.get_block(pos) == before_rec.state
    finally:
        journal.close()


def test_m3_unsafe_block_entity_overwrite_rejected(tmp_path: Path) -> None:
    """既存未検証チェスト上書き時に UNSAFE_BLOCK_ENTITY_OVERWRITE で拒否されること。"""
    terrain_vol = _make_river_and_slope_terrain()
    # NBT 読取/書込未対応ブリッジを模擬
    bridge = SimulatedMinecraftBridge(
        supports_block_entity_read=False,
        supports_block_entity_write=False,
        strict_physics=True,
    )
    for pos, st in terrain_vol:
        bridge.set_block_direct(pos, st)

    # west_cottage の建設フットプリント内へ既存チェストを配置
    surface = extract_surface_heightmap(terrain_vol)
    cx, cz = 9, 32
    chest_pos = Vec3(cx, surface.height_at(cx, cz) + 1, cz)
    bridge.set_block_direct(chest_pos, _CHEST)

    world_bounds = AABB(Vec3(0, 0, 0), Vec3(55, 28, 43))
    journal = UndoJournal(tmp_path / "m3_unsafe_be.sqlite")
    try:
        with LiveFusionWorkflow(
            bridge,
            journal,
            build_id="m3_unsafe_be",
            state_root=tmp_path / "state",
        ) as wf:
            existing = wf.read_existing_terrain(world_bounds)
            assert chest_pos in existing.existing_block_entities

            plan = wf.plan_and_verify_fusion(
                existing,
                (_three_building_placements()[0],),
                fusion_id="unsafe_be_test",
                road_origin_xz=(4, 20),
                seed=2026,
            )
            assert plan.passed is True

            with pytest.raises(UnsafeBlockEntityOverwriteError) as exc_info:
                wf.apply_fusion_live(plan)
            assert exc_info.value.code == "UNSAFE_BLOCK_ENTITY_OVERWRITE"
            assert chest_pos in exc_info.value.positions
            # 既存チェストが破壊されていないこと
            assert bridge.get_block(chest_pos) == _CHEST
    finally:
        journal.close()


def test_m3_playwright_headless_visual_smoke(tmp_path: Path) -> None:
    """(b) Playwright ヘッドレス視覚確認（WF_RENDER_SMOKE=1 時）: 造成融合村を撮影し pendingChunkCount==0 を検証。"""
    if os.getenv("WF_RENDER_SMOKE") != "1":
        pytest.skip("WF_RENDER_SMOKE=1 が未設定のためヘッドレス撮影をスキップ")

    terrain_vol = _make_river_and_slope_terrain()
    spec = SiteFusionSpec(
        fusion_id="m3_visual_village",
        terrain_volume=terrain_vol,
        placements=_three_building_placements(),
        road_origin_xz=(4, 20),
        road_width=3,
        road_clearance_height=4,
        lantern_spacing=8,
        seed=2026,
    )
    fusion_result = compile_terrain_district_fusion(spec)
    report = verify_terrain_district_fusion(fusion_result, min_setback=2, allow_vertical_movement=True)
    assert report.passed is True

    scene_bytes = export_scene(fusion_result.volume)
    shots = [
        ShotSpec(shot_id="m3_village_overview", revision=1, view="south_east"),
        ShotSpec(shot_id="m3_village_top", revision=1, view="top"),
    ]
    render_dir = tmp_path / "m3_render"
    legends = render_shots(
        scene_bytes,
        shots,
        render_dir,
        synthetic=True,
        width=640,
        height=480,
    )
    assert len(legends) == 2
    for shot, legend in zip(shots, legends, strict=True):
        assert legend["pendingChunkCount"] == 0
        png_path = render_dir / f"{shot.shot_id}.png"
        assert png_path.is_file() and png_path.stat().st_size > 0
        with Image.open(png_path) as img:
            assert img.format == "PNG"
            assert img.size == (640, 480)


def test_m3_live_vanilla_server_26_4_1_e2e(tmp_path: Path) -> None:
    """(c) 実公式バニラ ``server-26.4.1.jar``（Mod ゼロ）対向ライブ E2E 検証。

    以下を実際の公式バニラ Minecraft 26.4.1 サーバー上で一貫検証する:
    1. 負座標での重力砂・壁付松明・二段扉・アイテム入りチェスト＆看板＆型付き配列 NBT 往復・
       空タグ ``{}`` による中身残留防止・3 相差分適用＆完全 Undo
    2. 3 棟造成融合（切盛土・石垣擁壁・高床＋橋・階段）の既存地形読取→検証→ライブ 3 相適用→
       単一 ``sourceId`` 部分改修→競合スキップ安全 Undo
    3. サーバー終了後の残留 Java プロセスゼロ確認
    """
    server_jar = default_server_jar_path()
    blocks_json = default_blocks_report_path()
    if not server_jar.is_file() or not blocks_json.is_file():
        pytest.skip(
            f"キャッシュ済み server-26.4.1.jar または blocks.json が未配置のためスキップ: "
            f"{server_jar} / {blocks_json}"
        )

    server = LocalVanillaServer(
        server_jar=server_jar,
        work_dir=tmp_path / "vanilla_server",
        view_distance=10,
        simulation_distance=10,
    )
    server_pid: int | None = None
    try:
        server.start()
        server_pid = server.pid
        assert server.is_running is True
        assert server_pid is not None

        with VanillaProtocolBridge(
            "127.0.0.1",
            server.port,
            tick_budget_ms=15,
            blocks_json=blocks_json,
        ) as bridge:
            caps = bridge.get_capabilities()
            assert caps.adapter_name == "vanilla-protocol-26.4.1"
            assert caps.mc_version == "26.4.1"
            assert caps.can_safely_roundtrip_block_entities is True

            # ---------------------------------------------------------------
            # Part 1: 負座標での物理（重力砂・壁付松明・二段扉）＆完全 BE NBT 往復
            # ---------------------------------------------------------------
            bx, by, bz = -24, 20, -22
            stone = BlockState.of("minecraft:stone")
            cobble = BlockState.of("minecraft:cobblestone")
            planks = BlockState.of("minecraft:oak_planks")
            sand = BlockState.of("minecraft:sand")
            wall_torch = BlockState.of("minecraft:wall_torch", facing="east")
            door_lo = BlockState.of("minecraft:oak_door", facing="north", half="lower")
            door_hi = BlockState.of("minecraft:oak_door", facing="north", half="upper")
            chest = BlockState.of("minecraft:chest", facing="south")
            sign = BlockState.of("minecraft:oak_sign", rotation="0")

            chest_pos = Vec3(bx + 3, by + 1, bz)
            sign_pos = Vec3(bx + 4, by + 1, bz)
            typed_chest_nbt = normalize_be_nbt(
                Compound(
                    {
                        "Items": List[Compound](
                            [
                                Compound(
                                    {
                                        "Slot": Byte(0),
                                        "id": String("minecraft:diamond"),
                                        "count": Int(7),
                                        "components": Compound(
                                            {
                                                "minecraft:custom_data": Compound(
                                                    {
                                                        "b": Byte(5),
                                                        "s": Short(-12),
                                                        "i": Int(12345),
                                                        "l": Long(9876543210),
                                                        "f": Float(1.5),
                                                        "d": Double(2.25),
                                                        "ba": ByteArray([1, -2, 3]),
                                                        "ia": IntArray([10, -20, 30]),
                                                        "la": LongArray([100, -200]),
                                                    }
                                                )
                                            }
                                        ),
                                    }
                                )
                            ]
                        )
                    }
                )
            )
            sign_nbt = normalize_be_nbt(
                Compound(
                    {
                        "front_text": Compound(
                            {
                                "messages": List[String](
                                    [
                                        String("WorldForge"),
                                        String("MC 26.4.1"),
                                        String("Vanilla"),
                                        String("Protocol779"),
                                    ]
                                ),
                                "color": String("black"),
                                "has_glowing_text": Byte(0),
                            }
                        )
                    }
                )
            )
            assert typed_chest_nbt is not None
            assert sign_nbt is not None

            # 初期シーンを実バニラサーバーへ構築（Phase順で床/壁 -> 砂 -> 松明/扉/チェスト/看板）
            setup_ops = [
                *[BlockOp(Vec3(bx + dx, by, bz), stone) for dx in range(5)],
                BlockOp(Vec3(bx, by + 1, bz), stone),
                BlockOp(Vec3(bx, by + 2, bz), stone),
                BlockOp(Vec3(bx, by + 3, bz), sand),
                BlockOp(Vec3(bx, by + 4, bz), sand),
                BlockOp(Vec3(bx + 1, by + 1, bz), wall_torch),
                BlockOp(Vec3(bx + 2, by + 1, bz), door_lo),
                BlockOp(Vec3(bx + 2, by + 2, bz), door_hi),
                BlockOp(chest_pos, chest, nbt=typed_chest_nbt),
                BlockOp(sign_pos, sign, nbt=sign_nbt),
            ]
            setup_res = bridge.apply_phase_ops(setup_ops, suppress_updates=True)
            assert setup_res.ok, setup_res.failed_ops

            # 読取で型付き配列 NBT・看板 NBT が損失なく取得できること
            part1_bounds = AABB(Vec3(bx, by, bz), Vec3(bx + 4, by + 4, bz))
            snap1 = bridge.read_region(part1_bounds)
            assert snap1.state_at(Vec3(bx, by + 3, bz)) == bridge.canonicalize_state(sand)
            assert snap1.state_at(Vec3(bx + 1, by + 1, bz)) == bridge.canonicalize_state(wall_torch)
            assert snap1.state_at(Vec3(bx + 2, by + 1, bz)) == bridge.canonicalize_state(door_lo)
            assert snap1.state_at(Vec3(bx + 2, by + 2, bz)) == bridge.canonicalize_state(door_hi)
            read_chest_nbt = snap1.nbt_at(chest_pos)
            assert read_chest_nbt is not None
            assert "ia:[I;10,-20,30]" in read_chest_nbt["snbt"]
            assert "ba:[B;1b,-2b,3b]" in read_chest_nbt["snbt"]
            assert "la:[L;100L,-200L]" in read_chest_nbt["snbt"]
            assert "s:-12s" in read_chest_nbt["snbt"]
            assert "l:9876543210L" in read_chest_nbt["snbt"]
            read_sign_nbt = snap1.nbt_at(sign_pos)
            assert read_sign_nbt is not None
            assert "WorldForge" in read_sign_nbt["snbt"]

            # 3 相差分適用: 支持壁 (stone->planks)・扉下床 (stone->cobble) 交換、
            # チェストを空 (nbt=None -> {} 明示付与で中身残留ゼロ) へ変更 -> Undo で完全復元!
            journal1 = UndoJournal(tmp_path / "vanilla_part1.sqlite")
            mgr1 = LiveSessionManager(bridge, journal1, build_id="vanilla-part1")
            target1 = BlockVolume()
            for dx in range(5):
                target1.set(Vec3(bx + dx, by, bz), cobble if dx == 2 else stone)
            target1.set(Vec3(bx, by + 1, bz), planks)
            target1.set(Vec3(bx, by + 2, bz), planks)
            target1.set(Vec3(bx, by + 3, bz), sand)
            target1.set(Vec3(bx, by + 4, bz), sand)
            target1.set(Vec3(bx + 1, by + 1, bz), wall_torch)
            target1.set(Vec3(bx + 2, by + 1, bz), door_lo)
            target1.set(Vec3(bx + 2, by + 2, bz), door_hi)
            target1.set(chest_pos, chest)
            target1.set(sign_pos, sign)

            apply1 = mgr1.apply_volume(
                target1,
                bounds=part1_bounds,
                target_nbt={sign_pos: read_sign_nbt},
            )
            assert apply1.status == "applied", apply1.partial_failures
            after1 = bridge.read_region(part1_bounds)
            assert after1.state_at(Vec3(bx, by + 1, bz)) == bridge.canonicalize_state(planks)
            assert after1.state_at(Vec3(bx, by + 3, bz)) == bridge.canonicalize_state(sand)
            assert after1.state_at(Vec3(bx, by + 4, bz)) == bridge.canonicalize_state(sand)
            assert after1.state_at(Vec3(bx + 1, by + 1, bz)) == bridge.canonicalize_state(wall_torch)
            assert after1.state_at(Vec3(bx + 2, by + 1, bz)) == bridge.canonicalize_state(door_lo)
            assert after1.state_at(Vec3(bx + 2, by + 2, bz)) == bridge.canonicalize_state(door_hi)
            # 空タグ {} 明示付与により元のダイヤモンドが残留していないこと（Items:[] のみ）
            cleared_chest_nbt = after1.nbt_at(chest_pos)
            assert cleared_chest_nbt is None or (
                "diamond" not in cleared_chest_nbt["snbt"]
                and "Items:[]" in cleared_chest_nbt["snbt"]
            )

            # Undo で元の壁・床・型付き配列入りチェスト NBT・看板 NBT が完全復元されること
            undo1 = mgr1.undo(apply1.tx_id)
            assert undo1.status == "undone", undo1.partial_failures
            assert undo1.conflict_cells == ()
            restored1 = bridge.read_region(part1_bounds)
            assert restored1.state_at(Vec3(bx, by + 1, bz)) == bridge.canonicalize_state(stone)
            assert restored1.state_at(Vec3(bx, by + 3, bz)) == bridge.canonicalize_state(sand)
            assert restored1.state_at(Vec3(bx + 1, by + 1, bz)) == bridge.canonicalize_state(wall_torch)
            assert restored1.nbt_at(chest_pos) == read_chest_nbt
            assert restored1.nbt_at(sign_pos) == read_sign_nbt

            # ---------------------------------------------------------------
            # Part 1b (Critical 2): 32,767 文字超過の大容量 Items チェスト分割往復 E2E
            # ---------------------------------------------------------------
            from worldforge.bridge import (
                MAX_CHAT_COMMAND_UTF16_LEN,
                build_setblock_commands,
                serialize_canonical_snbt,
                utf16_len,
            )

            large_chest_pos = Vec3(bx + 3, by + 1, bz + 2)
            large_items = List[Compound](
                [
                    Compound(
                        {
                            "Slot": Byte(slot),
                            "id": String("minecraft:paper"),
                            "count": Int((slot % 16) + 1),
                            "components": Compound(
                                {
                                    "minecraft:custom_data": Compound(
                                        {
                                            "slot_tag": String(f"slot_{slot:02d}"),
                                            "payload": String(f"S{slot:02d}_" + ("Z" * 1450)),
                                        }
                                    )
                                }
                            ),
                        }
                    )
                    for slot in range(27)
                ]
            )
            large_chest_compound = Compound({"Items": large_items})
            assert utf16_len(serialize_canonical_snbt(large_chest_compound)) > MAX_CHAT_COMMAND_UTF16_LEN
            split_cmds = build_setblock_commands(
                large_chest_pos, chest, large_chest_compound, suppress_updates=True
            )
            assert len(split_cmds) == 29  # setblock {} + set value [] + 27x append value {...}
            assert all(utf16_len(c) <= MAX_CHAT_COMMAND_UTF16_LEN for c in split_cmds)

            large_chest_nbt = normalize_be_nbt(large_chest_compound)
            assert large_chest_nbt is not None
            large_bounds = AABB(
                Vec3(large_chest_pos.x, by, large_chest_pos.z),
                Vec3(large_chest_pos.x, by + 1, large_chest_pos.z),
            )
            large_vol = BlockVolume()
            large_vol.set(Vec3(large_chest_pos.x, by, large_chest_pos.z), stone)
            large_vol.set(large_chest_pos, chest)

            large_apply = mgr1.apply_volume(
                large_vol,
                bounds=large_bounds,
                target_nbt={large_chest_pos: large_chest_nbt},
            )
            assert large_apply.status == "applied", large_apply.partial_failures
            assert large_apply.partial_failures == ()

            large_readback = bridge.read_region(large_bounds)
            read_large_nbt = large_readback.nbt_at(large_chest_pos)
            assert read_large_nbt is not None
            assert bridge.nbt_matches(read_large_nbt, large_chest_nbt) is True
            for slot in (0, 13, 26):
                assert f'slot_tag:"slot_{slot:02d}"' in read_large_nbt["snbt"]

            # Undo で大容量チェスト撤去 -> クリーン復元確認
            large_undo = mgr1.undo(large_apply.tx_id)
            assert large_undo.status == "undone", large_undo.partial_failures

            # ---------------------------------------------------------------
            # Part 1c (Issue #8): 実公式サーバー上で空 BlockEntity 群を nbt=None 設置・読戻し・Undo
            # ---------------------------------------------------------------
            empty_be_states = [
                BlockState.of("minecraft:campfire", facing="north", lit="true"),
                BlockState.of("minecraft:soul_campfire", facing="north", lit="true"),
                BlockState.of("minecraft:furnace", facing="north"),
                BlockState.of("minecraft:smoker", facing="north"),
                BlockState.of("minecraft:blast_furnace", facing="north"),
                BlockState.of("minecraft:barrel", facing="up"),
                BlockState.of("minecraft:hopper", facing="down"),
                BlockState.of("minecraft:brewing_stand"),
                BlockState.of("minecraft:chiseled_bookshelf", facing="north"),
                BlockState.of("minecraft:decorated_pot", facing="north"),
                BlockState.of("minecraft:lectern", facing="north"),
                BlockState.of("minecraft:jukebox"),
                BlockState.of("minecraft:beacon"),
                BlockState.of("minecraft:bell", facing="north"),
                BlockState.of("minecraft:crafter", orientation="north_up"),
                BlockState.of("minecraft:copper_golem_statue", facing="north"),
            ]
            be_z = bz + 4
            be_bounds = AABB(
                Vec3(bx, by, be_z),
                Vec3(bx + len(empty_be_states) - 1, by + 1, be_z),
            )
            be_vol = BlockVolume()
            for idx, st in enumerate(empty_be_states):
                be_vol.set(Vec3(bx + idx, by, be_z), stone)
                be_vol.set(Vec3(bx + idx, by + 1, be_z), st)

            be_apply = mgr1.apply_volume(be_vol, bounds=be_bounds)
            assert be_apply.status == "applied", be_apply.partial_failures
            assert be_apply.partial_failures == ()

            be_readback = bridge.read_region(be_bounds)
            for idx, st in enumerate(empty_be_states):
                pos = Vec3(bx + idx, by + 1, be_z)
                assert be_readback.state_at(pos) == bridge.canonicalize_state(st)
                assert bridge.nbt_matches(be_readback.nbt_at(pos), None) is True

            be_undo = mgr1.undo(be_apply.tx_id)
            assert be_undo.status == "undone", (
                f"status={be_undo.status}, conflicts={be_undo.conflict_cells}, "
                f"deferred={be_undo.deferred_cells}, failures={be_undo.partial_failures}"
            )
            assert be_undo.conflict_cells == ()
            be_after_undo = bridge.read_region(be_bounds)
            for idx in range(len(empty_be_states)):
                assert be_after_undo.state_at(Vec3(bx + idx, by + 1, be_z)) == _AIR
            journal1.close()

            # ---------------------------------------------------------------
            # Part 2: 3 棟造成融合・単一 sourceId 改修・競合スキップ安全 Undo E2E
            # ---------------------------------------------------------------
            # スーパーフラット地表 (y=0..6) の上（y_offset=10）へ斜面＋河川地形を配置
            y_off = 10
            raw_terrain = _make_river_and_slope_terrain()
            shifted_terrain = BlockVolume()
            for pos, st in raw_terrain:
                shifted_terrain.set(Vec3(pos.x, pos.y + y_off, pos.z), st)

            # テスト領域をクリアして斜面＋河川地形と範囲外プレイヤーチェストを実サーバーへ投入
            world_bounds = AABB(Vec3(0, y_off, 0), Vec3(55, y_off + 28, 43))
            surface = extract_surface_heightmap(shifted_terrain)
            p_chest_x, p_chest_z = 1, 41
            p_chest_pos = Vec3(p_chest_x, surface.height_at(p_chest_x, p_chest_z) + 1, p_chest_z)
            p_chest_nbt = normalize_be_nbt({"Items": [{"id": "minecraft:emerald", "Count": 5, "Slot": 0}]})
            assert p_chest_nbt is not None

            seed_ops = [
                BlockOp(pos, st, phase=2, reason="seed_terrain")
                for pos, st in sorted(shifted_terrain, key=lambda kv: (kv[0].y, kv[0].z, kv[0].x))
            ]
            seed_ops.append(BlockOp(p_chest_pos, _CHEST, nbt=p_chest_nbt, phase=2, reason="seed_chest"))
            seed_res = bridge.apply_phase_ops(seed_ops, suppress_updates=True)
            assert seed_res.ok, seed_res.failed_ops

            journal2 = UndoJournal(tmp_path / "vanilla_fusion_undo.sqlite")
            try:
                with LiveFusionWorkflow(
                    bridge,
                    journal2,
                    build_id="m3_vanilla_e2e",
                    state_root=tmp_path / "vanilla_state",
                ) as wf:
                    # 1. 実サーバーから既存地形＋チェスト NBT を読取
                    existing = wf.read_existing_terrain(world_bounds)
                    assert existing.surface.water_mask.any()
                    assert p_chest_pos in existing.existing_block_entities
                    server_chest_nbt = existing.snapshot.nbt_at(p_chest_pos)
                    assert server_chest_nbt is not None
                    assert "minecraft:emerald" in server_chest_nbt["snbt"]
                    assert "Slot:0b" in server_chest_nbt["snbt"]
                    assert "count:5" in server_chest_nbt["snbt"]

                    # 2. 3 棟造成融合計画＆累積検証（0 エラー）
                    plan = wf.plan_and_verify_fusion(
                        existing,
                        _three_building_placements(),
                        fusion_id="vanilla_river_town",
                        road_origin_xz=(4, 20),
                        road_width=3,
                        road_clearance_height=4,
                        lantern_spacing=8,
                        seed=2026,
                    )
                    assert plan.passed is True
                    assert plan.error_count == 0

                    # 3. 3 相ライブ適用＆実サーバー読戻し確認
                    applied = wf.apply_fusion_live(plan)
                    assert applied.apply_result.status == "applied", applied.apply_result.partial_failures
                    assert applied.apply_result.partial_failures == ()
                    assert applied.readback_snapshot.state_at(p_chest_pos) == bridge.canonicalize_state(_CHEST)
                    assert applied.readback_snapshot.nbt_at(p_chest_pos) == server_chest_nbt

                    # 4. 単一 sourceId 部分改修＆最小 3 相ライブ差分適用
                    target_sid = "cottage_west.s1.south_window"
                    patched = wf.patch_building_part_live(
                        plan,
                        "west_cottage",
                        target_sid,
                        {"roles": {"glazing": "minecraft:light_blue_stained_glass_pane"}},
                    )
                    assert patched.stage_report.passed is True
                    assert patched.fusion_report.passed is True
                    assert patched.apply_result.status == "applied", patched.apply_result.partial_failures
                    assert patched.apply_result.partial_failures == ()
                    assert len(patched.apply_result.diff.all_ops) < len(applied.apply_result.diff.all_ops) // 10

                    # 5. 部分改修のクリーン Undo
                    undo_patch = wf.safe_undo(patched.tx_id)
                    assert undo_patch.status == "undone", undo_patch.partial_failures
                    assert undo_patch.conflict_cells == ()

                    # 6. 実サーバーへプレイヤー手修正競合を注入 -> 競合スキップ安全 Undo
                    tx_record = journal2.get_transaction(applied.tx_id)
                    assert tx_record is not None
                    support_pos, conflict_pos = _find_conflict_and_support_pair(
                        tx_record.before_cells,
                        tx_record.applied_cells,
                    )
                    edit_res = bridge.apply_phase_ops([BlockOp(conflict_pos, _TORCH)])
                    assert edit_res.ok, edit_res.failed_ops

                    undo_fusion = wf.safe_undo(applied.tx_id)
                    assert undo_fusion.status == "partial_undo"
                    assert conflict_pos in undo_fusion.conflict_cells
                    assert support_pos in undo_fusion.deferred_cells
                    assert undo_fusion.partial_failures == ()

                    final_snap = bridge.read_region(world_bounds)
                    assert final_snap.state_at(conflict_pos) == bridge.canonicalize_state(_TORCH)
                    assert final_snap.state_at(support_pos) == tx_record.applied_cells[support_pos].state
                    assert final_snap.state_at(p_chest_pos) == bridge.canonicalize_state(_CHEST)
                    assert final_snap.nbt_at(p_chest_pos) == server_chest_nbt
            finally:
                journal2.close()
    finally:
        server.stop()

    # 終了後に起動した Java サーバープロセスが完全に終了（残留プロセスゼロ）していること
    assert server.is_running is False
    if server_pid is not None and os.name == "nt":
        import ctypes

        SYNCHRONIZE = 0x00100000
        handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, server_pid)
        if handle:
            wait_res = ctypes.windll.kernel32.WaitForSingleObject(handle, 0)
            ctypes.windll.kernel32.CloseHandle(handle)
            assert wait_res == 0, f"Java サーバープロセス PID={server_pid} が終了せず残留しています"


def _make_compact_flat_terrain(*, size_x: int = 24, size_z: int = 24, height: int = 6) -> BlockVolume:
    vol = BlockVolume()
    for z in range(size_z):
        for x in range(size_x):
            vol.set(Vec3(x, 0, z), _BEDROCK, source_id="terrain.bedrock")
            for y in range(1, height):
                vol.set(Vec3(x, y, z), _DIRT if y >= height - 2 else _STONE, source_id="terrain.subsoil")
            vol.set(Vec3(x, height, z), _GRASS, source_id="terrain.surface")
    return vol


def test_m3_unread_bounds_expansion_preserves_existing_world_and_rejects_explicit_unread(
    tmp_path: Path,
) -> None:
    """High 2 回帰: 融合結果が初期読取 bounds を超えても未読領域の既存ブロック＆NBT を空気消去しないこと。"""
    terrain_vol = _make_compact_flat_terrain(size_x=24, size_z=24, height=6)
    bridge = SimulatedMinecraftBridge(
        supports_block_entity_read=True,
        supports_block_entity_write=True,
        strict_physics=True,
    )
    for pos, st in terrain_vol:
        bridge.set_block_direct(pos, st)

    # 初期読取 max_y=11 より上（y=14）に既存の柱＋チェスト NBT を配置
    pillar_x, pillar_z = 2, 2
    for y in range(7, 15):
        bridge.set_block_direct(Vec3(pillar_x, y, pillar_z), _STONE)
    high_chest_pos = Vec3(pillar_x, 15, pillar_z)
    high_chest_nbt = {"Items": [{"id": "minecraft:gold_ingot", "Count": 4, "Slot": 0}]}
    bridge.set_block_direct(high_chest_pos, _CHEST, nbt=high_chest_nbt)

    # 屋根より低い max_y=11 で初期読取
    initial_bounds = AABB(Vec3(0, 0, 0), Vec3(23, 11, 23))
    placement = FusedBuildingPlacement(
        plot=PlotSpec(
            plot_id="cottage_high_roof",
            origin=(8, 10),
            size=(9, 7),
            facing="north",
            building=DistrictBuildingSpec(
                building_id="cottage_high",
                kind="authoring_ir",
                authoring_ir=_cottage_authoring_ir(building_id="cottage_high"),
            ),
        ),
        strategy="cut_and_fill",
        pad_margin=1,
    )

    journal = UndoJournal(tmp_path / "m3_unread_bounds.sqlite")
    try:
        with LiveFusionWorkflow(
            bridge,
            journal,
            build_id="m3_unread_bounds",
            state_root=tmp_path / "state",
        ) as wf:
            existing = wf.read_existing_terrain(initial_bounds)
            plan = wf.plan_and_verify_fusion(
                existing,
                (placement,),
                fusion_id="unread_expand_test",
                road_origin_xz=(5, 5),
                seed=7,
            )
            assert plan.bounds.max.y > initial_bounds.max.y

            applied = wf.apply_fusion_live(plan)
            assert applied.apply_result.status == "applied"
            # 初期読取範囲外（y=14, 15）にあった既存ブロックとチェスト NBT が一切消去されていないこと
            assert bridge.get_block(Vec3(pillar_x, 14, pillar_z)) == _STONE
            assert bridge.get_block(high_chest_pos) == _CHEST
            assert bridge.get_nbt(high_chest_pos) == high_chest_nbt

            # 読取済み範囲をさらに超える明示 bounds は拒否されること
            with pytest.raises(WorldForgeError, match="未読範囲"):
                wf.apply_fusion_live(plan, bounds=AABB(Vec3(0, 0, 0), Vec3(30, 30, 30)))
    finally:
        journal.close()


def test_m3_partial_failure_marks_desynced_and_keeps_state_unmodified(tmp_path: Path) -> None:
    """High 3 回帰: partial_failure 発生時に保存 IR を確定せず desynced とし次回部分改修を拒否すること。"""
    terrain_vol = _make_compact_flat_terrain(size_x=24, size_z=24, height=6)

    class _PartialFailBridge(SimulatedMinecraftBridge):
        def __init__(self) -> None:
            super().__init__(
                supports_block_entity_read=True,
                supports_block_entity_write=True,
                strict_physics=True,
            )
            self.fail_next_apply = False

        def apply_phase_ops(self, ops, *, suppress_updates: bool = True):
            res = super().apply_phase_ops(ops, suppress_updates=suppress_updates)
            if self.fail_next_apply and ops:
                self.fail_next_apply = False
                return ApplyPhaseResult(
                    applied_count=max(0, res.applied_count - 1),
                    failed_ops=((ops[0].pos, "simulated partial failure"),),
                    dropped_items=res.dropped_items,
                )
            return res

    bridge = _PartialFailBridge()
    for pos, st in terrain_vol:
        bridge.set_block_direct(pos, st)

    placement = FusedBuildingPlacement(
        plot=PlotSpec(
            plot_id="cottage_pf",
            origin=(8, 10),
            size=(9, 7),
            facing="north",
            building=DistrictBuildingSpec(
                building_id="cottage_pf_b",
                kind="authoring_ir",
                authoring_ir=_cottage_authoring_ir(building_id="cottage_pf_b"),
            ),
        ),
        strategy="cut_and_fill",
        pad_margin=1,
    )
    world_bounds = AABB(Vec3(0, 0, 0), Vec3(23, 24, 23))
    journal = UndoJournal(tmp_path / "m3_pf.sqlite")
    try:
        with LiveFusionWorkflow(
            bridge,
            journal,
            build_id="m3_pf",
            state_root=tmp_path / "state",
        ) as wf:
            existing = wf.read_existing_terrain(world_bounds)
            plan = wf.plan_and_verify_fusion(
                existing,
                (placement,),
                fusion_id="pf_test",
                road_origin_xz=(5, 5),
                seed=11,
            )
            wf.apply_fusion_live(plan)

            svc_bid = plan.authoring_build_ids["cottage_pf"]
            state_before = wf.service.state_store.load(svc_bid)
            assert state_before is not None

            bridge.fail_next_apply = True
            outcome = wf.patch_building_part_live(
                plan,
                "cottage_pf",
                "cottage_pf_b.s1.south_window",
                {"roles": {"glazing": "minecraft:light_blue_stained_glass_pane"}},
            )
            assert outcome.apply_result.status == "partial_failure"
            assert wf.is_desynced("pf_test") is True

            state_after = wf.service.state_store.load(svc_bid)
            assert state_after is not None
            assert state_after.revision == state_before.revision
            assert state_after.ir == state_before.ir

            with pytest.raises(WorldForgeError, match="desynced"):
                wf.patch_building_part_live(
                    plan,
                    "cottage_pf",
                    "cottage_pf_b.s1.south_window",
                    {"roles": {"glazing": "minecraft:glass_pane"}},
                )
    finally:
        journal.close()


def test_m3_grading_protects_prior_building_and_verify_detects_cell_corruption() -> None:
    """High 4 回帰: 後続棟の造成による先行棟セル干渉を拒否し、最終 Volume 欠損・sourceId 破壊を検出すること。"""
    terrain_vol = _make_compact_flat_terrain(size_x=28, size_z=24, height=6)

    # 1. 先行棟の占有セルに後続棟の造成（cut_and_fill）が干渉する場合は明示拒否
    p1 = FusedBuildingPlacement(
        plot=PlotSpec(
            plot_id="plot_a",
            origin=(5, 8),
            size=(9, 7),
            facing="north",
            building=DistrictBuildingSpec(
                building_id="b_a",
                kind="authoring_ir",
                authoring_ir=_cottage_authoring_ir(building_id="b_a"),
            ),
        ),
        strategy="cut_and_fill",
        target_y=6,
        pad_margin=1,
    )
    p2_interfering = FusedBuildingPlacement(
        plot=PlotSpec(
            plot_id="plot_b",
            origin=(12, 8),
            size=(9, 7),
            facing="north",
            building=DistrictBuildingSpec(
                building_id="b_b",
                kind="authoring_ir",
                authoring_ir=_cottage_authoring_ir(building_id="b_b"),
            ),
        ),
        strategy="cut_and_fill",
        target_y=8,
        pad_margin=2,
    )
    with pytest.raises(WorldForgeError, match="保護セル"):
        compile_terrain_district_fusion(
            SiteFusionSpec(
                fusion_id="protect_test",
                terrain_volume=terrain_vol,
                placements=(p1, p2_interfering),
                road_origin_xz=(2, 2),
                seed=1,
            )
        )

    # 2. 正常融合後に最終統合 Volume の建物セル 1 箇所を上書き改変すると BUILDING_CELL_CORRUPTED を検出
    fusion_ok = compile_terrain_district_fusion(
        SiteFusionSpec(
            fusion_id="integrity_test",
            terrain_volume=terrain_vol,
            placements=(p1,),
            road_origin_xz=(2, 2),
            seed=1,
        )
    )
    assert verify_terrain_district_fusion(fusion_ok).passed is True
    sample_pos = next(iter(fusion_ok.buildings[0].building.occupied_cells))
    fusion_ok.volume.set(sample_pos, _STONE, source_id="tampered.other")
    rep_corrupt = verify_terrain_district_fusion(fusion_ok)
    assert any(v.code == "BUILDING_CELL_CORRUPTED" for v in rep_corrupt.violations)


def test_m3_grading_physical_shape_support_and_stilt_connectivity() -> None:
    """Medium 6 回帰: 松明・下付きハーフ等の非堅固支持および孤立高床床セルを検出すること。"""
    terrain = _make_compact_flat_terrain(size_x=20, size_z=20, height=6)
    natural = extract_surface_heightmap(terrain)

    # 1. cut_and_fill パッド天端を松明・下付きハーフに差し替えると UNGROUNDED_FOUNDATION
    g_cf = grade_site((6, 6, 5, 5), volume=terrain, heightmap=natural, strategy="cut_and_fill")
    assert verify_grading(g_cf, natural_heightmap=natural).passed is True

    g_cf.volume.set(Vec3(8, g_cf.pad_y, 8), _TORCH, source_id="test.torch")
    rep_torch = verify_grading(g_cf, natural_heightmap=natural)
    assert any(v.code == "UNGROUNDED_FOUNDATION" for v in rep_torch.violations)

    g_cf.volume.set(
        Vec3(8, g_cf.pad_y, 8),
        BlockState.parse("minecraft:oak_slab[type=bottom]"),
        source_id="test.slab",
    )
    rep_slab = verify_grading(g_cf, natural_heightmap=natural)
    assert any(v.code == "UNGROUNDED_FOUNDATION" for v in rep_slab.violations)

    # 2. stilts: 束柱セルを松明へ差し替えると STILT_PIER_UNGROUNDED、かつ空隙越しに浮いた建物最下層は UNGROUNDED_FOUNDATION
    g_stilt = grade_site(
        (6, 6, 5, 5), volume=terrain, heightmap=natural, strategy="stilts", target_y=10
    )
    assert verify_grading(g_stilt, natural_heightmap=natural).passed is True

    floating_bldg = BlockVolume()
    # (7, 11, 7) は周囲と接せず、直下 (7, 10, 7) は梁がない空隙だが最寄り梁からマンハッタン距離 1
    floating_pos = Vec3(7, g_stilt.pad_y + 1, 7)
    assert g_stilt.volume.get(Vec3(7, g_stilt.pad_y, 7)) is None or g_stilt.volume.get(Vec3(7, g_stilt.pad_y, 7)) == _AIR
    floating_bldg.set(floating_pos, _STONE, source_id="test.floating")
    rep_float = verify_grading(g_stilt, natural_heightmap=natural, building_volume=floating_bldg)
    assert any(v.code == "UNGROUNDED_FOUNDATION" for v in rep_float.violations)

    # 束柱の 1 セルを松明へ置換 -> STILT_PIER_UNGROUNDED
    pier_cell = next(p for p in g_stilt.stilt_cells if p.y == g_stilt.pad_y - 1 and g_stilt.volume.get(p) is not None and not g_stilt.volume.get(p).id.endswith("_stairs"))
    g_stilt.volume.set(pier_cell, _TORCH, source_id="test.bad_pier")
    rep_pier = verify_grading(g_stilt, natural_heightmap=natural)
    assert any(v.code == "STILT_PIER_UNGROUNDED" for v in rep_pier.violations)


def test_m3_bridge_pier_individual_grounding_and_road_corridor_reachability() -> None:
    """Medium 7 回帰: 橋脚下端欠損を BRIDGE_PIER_UNGROUNDED で検出し、橋/道路破断を迂回許さず検出すること。"""
    terrain = _make_river_and_slope_terrain(size_x=50, size_z=30)
    east_cottage = FusedBuildingPlacement(
        plot=PlotSpec(
            plot_id="east_cottage",
            origin=(36, 12),
            size=(9, 7),
            facing="west",
            building=DistrictBuildingSpec(
                building_id="cottage_east",
                kind="authoring_ir",
                authoring_ir=_cottage_authoring_ir(building_id="cottage_east"),
            ),
        ),
        strategy="retaining_wall",
        pad_margin=1,
    )
    fusion = compile_terrain_district_fusion(
        SiteFusionSpec(
            fusion_id="bridge_check",
            terrain_volume=terrain,
            placements=(east_cottage,),
            road_origin_xz=(10, 14),
            road_width=3,
            seed=42,
        )
    )
    assert len(fusion.road_network.bridge_pier_columns) > 0
    assert verify_terrain_district_fusion(fusion).passed is True

    # 1. 橋脚列の最下端 1 セルを水に削る（橋桁は残っているため連結性だけでは見逃されるケース）
    px, pz, deck_y = fusion.road_network.bridge_pier_columns[0]
    nat_y = fusion.natural_surface.height_at(px, pz)
    cut_y = min(deck_y - 1, nat_y + 1)
    saved_state = fusion.volume.get(Vec3(px, cut_y, pz))
    saved_sid = fusion.volume.source_id_at(Vec3(px, cut_y, pz))
    fusion.volume.set(Vec3(px, cut_y, pz), _WATER, source_id="test.erode")
    rep_pier = verify_terrain_district_fusion(fusion)
    assert any(v.code == "BRIDGE_PIER_UNGROUNDED" for v in rep_pier.violations)
    assert saved_state is not None
    fusion.volume.set(Vec3(px, cut_y, pz), saved_state, source_id=saved_sid)

    # 2. 生成道路の橋断面を全幅（欄干・桁・橋床含む）完全に切断 -> 自然地形迂回があっても FUSION_ROAD_UNREACHABLE
    seg = fusion.road_network.segments[0]
    bridge_indices = [idx for idx, is_br in enumerate(seg.path.is_bridge) if is_br]
    assert bridge_indices
    cut_xz = seg.path.cells[bridge_indices[len(bridge_indices) // 2]]
    for p in (
        *fusion.road_network.paving_cells,
        *fusion.road_network.stair_cells,
        *fusion.road_network.bridge_cells,
        *fusion.road_network.railing_cells,
        *seg.curb_cells,
    ):
        if p.x == cut_xz[0] and abs(p.z - cut_xz[1]) <= 4:
            fusion.volume.set(p, _AIR, source_id="test.road_break")
    rep_road = verify_terrain_district_fusion(fusion)
    assert any(v.code == "FUSION_ROAD_UNREACHABLE" for v in rep_road.violations)


def test_m3_service_stage0_grading_context_auto_gate(tmp_path: Path) -> None:
    """Medium 8 回帰: WorldForgeService の compose_scene / patch_scene_part / advance_stage が gradingContext で Stage 0 造成ゲートを自動実行すること。"""
    terrain = _make_compact_flat_terrain(size_x=24, size_z=24, height=6)
    natural = extract_surface_heightmap(terrain)
    grading = grade_site((7, 8, 9, 7), volume=terrain, heightmap=natural, strategy="cut_and_fill")

    cottage_ir = _cottage_authoring_ir(building_id="svc_cottage")
    cottage_ir["buildings"][0]["origin"] = [7, 8]
    cottage_ir["buildings"][0]["baseY"] = grading.building_base_y

    # 造成パッド直下へ空洞を注入した gradingContext を作成
    grading.volume.set(Vec3(10, grading.pad_y, 10), _AIR, source_id="test.hole")
    bad_ctx = serialize_grading_context(grading, natural)

    svc = WorldForgeService(tmp_path / "svc_state")
    comp = svc.compose_scene(
        cottage_ir,
        build_id="svc_graded_build",
        target_stage="props_weathering",
        grading_context=bad_ctx,
    )
    assert any(v["code"] == "UNGROUNDED_FOUNDATION" for v in comp["report"]["violations"])

    # patch_scene_part でも gradingContext が引き継がれて Stage 0 造成ゲートが実行されること
    patched = svc.patch_scene_part(
        "svc_graded_build",
        expected_revision=int(comp["revision"]),
        target_source_id="svc_cottage.s1.south_window",
        patch={"roles": {"glazing": "minecraft:light_blue_stained_glass_pane"}},
    )
    assert any(v["code"] == "UNGROUNDED_FOUNDATION" for v in patched["report"]["violations"])

    # advance_stage も未解決の Stage 0 造成エラーにより拒否されること
    with pytest.raises(WorldForgeError, match="error"):
        svc.advance_stage(
            "svc_graded_build",
            expected_revision=int(patched["revision"]),
            target_stage="props_weathering",
        )


def test_m3_lava_excluded_from_water_mask_and_post_grading_water_mask_matches_volume() -> None:
    """Medium 9 回帰: 溶岩を水面マスク・水再生成対象から除外し、造成後 water_mask を実水セルと一致させること。"""
    vol = _make_compact_flat_terrain(size_x=20, size_z=20, height=6)
    lava = BlockState.parse("minecraft:lava")

    # (3, 3) に溶岩池、(15, 15) と (11, 10) に水池を配置
    for y in (5, 6):
        vol.set(Vec3(3, y, 3), lava, source_id="terrain.lava")
        vol.set(Vec3(15, y, 15), _WATER, source_id="terrain.water")
        vol.set(Vec3(11, y, 10), _WATER, source_id="terrain.water")

    surf = extract_surface_heightmap(vol)
    assert surf.is_water_at(3, 3) is False
    assert surf.is_water_at(15, 15) is True
    assert surf.is_water_at(11, 10) is True

    # (11, 10) を含むパッドを target_y=7 で盛土造成 -> (11, 10) は陸地化され water_mask=False になること
    g = grade_site(
        (8, 8, 5, 5),
        volume=vol,
        heightmap=surf,
        strategy="cut_and_fill",
        target_y=7,
        pad_margin=1,
    )
    # 溶岩セルが水に置換されていないこと
    assert g.volume.get(Vec3(3, 6, 3)) == lava
    assert bool(g.water_mask[3 - g.origin_z, 3 - g.origin_x]) is False
    # 埋め立てられた (11, 10) は実 Volume に水がなく water_mask も False、残存水池 (15, 15) は True
    assert bool(g.water_mask[10 - g.origin_z, 11 - g.origin_x]) is False
    assert bool(g.water_mask[15 - g.origin_z, 15 - g.origin_x]) is True

