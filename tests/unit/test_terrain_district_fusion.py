"""WF-32: 地形追従街路・アプローチ階段・橋ルーティング＆街区×大型地形統合検証の単体・反証テスト。"""

from __future__ import annotations

import numpy as np
import pytest

from worldforge.ir.compound_roof import RoofWing
from worldforge.ir.district import (
    CompoundBuildingConfig,
    DistrictBuildingSpec,
    PlotSpec,
    VerticalAccessSpec,
)
from worldforge.ir.grading import (
    SOURCE_ID_RETAINING_WALL,
    SOURCE_ID_STILTS,
    extract_surface_heightmap,
)
from worldforge.ir.schema import AUTHORING_IR_VERSION
from worldforge.ir.site_fusion import (
    FusedBuildingPlacement,
    SiteFusionSpec,
    compile_terrain_district_fusion,
    verify_terrain_district_fusion,
)
from worldforge.ir.terrain_roads import (
    RoadRouteSpec,
    build_terrain_road_network,
    route_contour_road,
)
from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume

_AIR = BlockState.parse("minecraft:air")
_BEDROCK = BlockState.parse("minecraft:bedrock")
_STONE = BlockState.parse("minecraft:stone")
_DIRT = BlockState.parse("minecraft:dirt")
_GRASS = BlockState.parse("minecraft:grass_block")
_GRAVEL = BlockState.parse("minecraft:gravel")
_WATER = BlockState.parse("minecraft:water")
_OAK_LOG = BlockState.parse("minecraft:oak_log[axis=y]")
_OAK_LEAVES = BlockState.parse("minecraft:oak_leaves[persistent=true]")
_COBBLESTONE = BlockState.parse("minecraft:cobblestone")


def _make_river_and_slope_terrain(
    *,
    size_x: int = 56,
    size_z: int = 44,
    with_overhanging_tree: bool = False,
) -> BlockVolume:
    """西側丘陵・中央蛇行河川・東側対岸斜面を持つ決定的地形 BlockVolume を構築する。"""
    vol = BlockVolume()
    water_level = 6

    for z in range(size_z):
        # 緩やかに蛇行する河川中心 X（幅約 5 マス）
        river_cx = 26.0 + 1.5 * np.sin(z / 9.0)
        for x in range(size_x):
            dist_river = abs(x - river_cx)
            if dist_river <= 2.3:
                # 河床（水深 2〜3 マス）
                h = 3 if dist_river <= 1.2 else 4
                is_river = True
            elif x < river_cx:
                # 西岸: 南側は緩斜面 (y=7..8)、北西〜川辺は少し起伏あり
                slope = 7.0 + (22 - x) * 0.08 + (20 - z) * 0.04
                h = int(round(max(7.0, min(10.0, slope))))
                is_river = False
            else:
                # 東岸（対岸）: 東・北に向かって中斜面 (y=7..12)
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

    if with_overhanging_tree:
        # 道路通過予定域の西岸 (x=15, z=20) 付近に張り出す樹木を配置（頭上伐開テスト用）
        surface = extract_surface_heightmap(vol)
        tx, tz = 15, 22
        ty = surface.height_at(tx, tz)
        for dy in range(1, 5):
            vol.set(Vec3(tx, ty + dy, tz), _OAK_LOG, source_id="terrain.tree.overhang")
        for dx in range(-2, 3):
            for dz in range(-3, 2):
                for dy in (3, 4):
                    if dx == 0 and dz == 0 and dy == 3:
                        continue
                    p = Vec3(tx + dx, ty + dy, tz + dz)
                    if vol.get(p) is None:
                        vol.set(p, _OAK_LEAVES, source_id="terrain.tree.overhang")

    return vol


def _cottage_authoring_ir(*, building_id: str = "cottage_west") -> dict:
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
                            {"host": "south", "type": "opening.shuttered_window", "u": 3, "size": [2, 2]},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }


def _make_three_building_fusion_spec(
    terrain: BlockVolume,
    *,
    seed: int = 2026,
) -> SiteFusionSpec:
    """川の対岸を含む 3 棟（cut_and_fill コテージ＋retaining_wall L字複合屋根棟＋川辺 stilts 見張り塔）。"""
    return SiteFusionSpec(
        fusion_id="river_town",
        terrain_volume=terrain,
        road_origin_xz=(4, 20),
        road_width=3,
        road_clearance_height=4,
        lantern_spacing=8,
        seed=seed,
        placements=(
            # 1. 西岸南側: cut_and_fill 単体コテージ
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
            # 2. 東岸（対岸）北側: retaining_wall L字多翼複合屋根棟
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
            # 3. 川辺（水際に掛かる）: stilts 2階建てはしご見張り塔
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
        ),
    )


# ---------------------------------------------------------------------------
# 1. 等高線ルータ単体テスト（急勾配回避・隣接標高差 <= 1・決定論性）
# ---------------------------------------------------------------------------


def test_route_contour_road_avoids_steep_cliff_and_preserves_max_step() -> None:
    """急崖を迂回して等高線沿いにルートを選び、全隣接ステップの標高差が <= 1 になること。"""
    sz, sx = 24, 24
    hmap = np.full((sz, sx), 8, dtype=np.int32)
    # 中央に急崖（標高 15）を配置し、南側 (z=18..22) に緩やかな等高線迂回路を設ける
    hmap[4:16, 8:16] = 15
    hmap[16:18, 8:16] = 11

    p1 = route_contour_road((2, 10), (21, 10), hmap)
    p2 = route_contour_road((2, 10), (21, 10), hmap)

    assert p1 == p2
    assert p1.cells[0] == (2, 10)
    assert p1.cells[-1] == (21, 10)

    # 急崖の高台 (h == 15) を踏まずに迂回していること
    assert all(hmap[z, x] < 15 for x, z in p1.cells)

    # 計画路面標高の隣接差がすべて <= 1 であること
    for a, b in zip(p1.elevations, p1.elevations[1:]):
        assert abs(b - a) <= 1


# ---------------------------------------------------------------------------
# 2. 河川＋斜面上の 3 棟融合街区: 正常統合検証 0 エラー・到達率 100%
# ---------------------------------------------------------------------------


def test_river_and_slope_three_building_fusion_passes_with_zero_errors() -> None:
    """河川対岸を含む 3 棟融合街区で橋・階段が自動生成され、検証 0 エラー＆全到達 100% を達成する。"""
    terrain = _make_river_and_slope_terrain(with_overhanging_tree=False)
    spec = _make_three_building_fusion_spec(terrain, seed=2026)

    result = compile_terrain_district_fusion(spec)

    # 造成戦略の確認: cut_and_fill / retaining_wall / stilts の 3 種すべてが機能していること
    strategies = {rec.plot_id: rec.grading.strategy for rec in result.buildings}
    assert strategies == {
        "west_cottage": "cut_and_fill",
        "east_guildhall": "retaining_wall",
        "river_watchtower": "stilts",
    }
    east_rec = next(r for r in result.buildings if r.plot_id == "east_guildhall")
    tower_rec = next(r for r in result.buildings if r.plot_id == "river_watchtower")
    assert len(east_rec.grading.retaining_wall_cells) > 0
    assert SOURCE_ID_RETAINING_WALL in east_rec.grading.source_ids
    assert len(tower_rec.grading.stilt_cells) > 0
    assert SOURCE_ID_STILTS in tower_rec.grading.source_ids

    # 橋（河川横断）・橋脚・欄干・アプローチ階段・舗装・街灯が自動生成されていること
    rn = result.road_network
    assert len(rn.bridge_cells) > 0, "河川横断橋が生成されていません"
    assert len(rn.bridge_pier_cells) > 0, "橋台/橋脚が生成されていません"
    assert len(rn.railing_cells) > 0, "橋欄干が生成されていません"
    assert len(rn.stair_cells) > 0, "アプローチ階段が生成されていません"
    assert len(rn.paving_cells) > 0, "平坦舗装が生成されていません"
    assert len(rn.lantern_positions) > 0, "街灯が生成されていません"

    # 橋脚の最下端が自然固体地盤へ根入れ・接地し、階段直下に固体支持があること（浮遊ゼロ）
    pier_cols: dict[tuple[int, int], list[int]] = {}
    for p in rn.bridge_pier_cells:
        pier_cols.setdefault((p.x, p.z), []).append(p.y)
    for (px, pz), ys in pier_cols.items():
        bot_y = min(ys)
        assert bot_y <= result.natural_surface.height_at(px, pz)
        below = result.volume.get(Vec3(px, bot_y - 1, pz))
        assert below is not None and below.id != "minecraft:air"
    for sp in rn.stair_cells:
        below = result.volume.get(Vec3(sp.x, sp.y - 1, sp.z))
        assert below is not None and below.id not in ("minecraft:air", "minecraft:water")

    # AutoStateLinker により橋欄干の接続プロパティが解決されていること
    assert any(
        (st := result.volume.get(rp)) is not None
        and any(st.get(d) in ("low", "tall") for d in ("north", "south", "east", "west"))
        for rp in rn.railing_cells
    ), "橋欄干の AutoStateLinker 接続が確認できません"

    # 階層 sourceId が記録されていること
    assert any(sid.endswith(".paving") and sid.startswith("site.road.") for sid in rn.source_ids)
    assert any(sid.endswith(".stairs") and sid.startswith("site.road.") for sid in rn.source_ids)
    assert any(sid.endswith(".bridge") and sid.startswith("site.road.") for sid in rn.source_ids)
    assert any(sid.endswith(".lantern") and sid.startswith("site.road.") for sid in rn.source_ids)

    # 統合検証: 造成・棟間重複・セットバック・道路クリアランス・橋/階段経由の全棟玄関＆上階到達 100%・接触・生存 0 エラー
    report = verify_terrain_district_fusion(result, min_setback=2, allow_vertical_movement=True)
    assert report.violations == (), (
        "予期しない統合検証違反: "
        + "; ".join(f"{v.code}@{v.bounds}: {v.message}" for v in report.violations)
    )
    assert report.passed is True
    assert report.error_count == 0

    # 見張り塔の上階ターゲットが実際に検証対象へ含まれていること
    assert len(tower_rec.building.upper_targets) >= 1


def test_fusion_determinism_and_overhanging_tree_auto_carve() -> None:
    """同一入力・同一 seed の決定論的再現性と、道路頭上への張り出し樹木自動伐開を実証する。"""
    terrain1 = _make_river_and_slope_terrain(with_overhanging_tree=True)
    terrain2 = _make_river_and_slope_terrain(with_overhanging_tree=True)

    r1 = compile_terrain_district_fusion(_make_three_building_fusion_spec(terrain1, seed=77))
    r2 = compile_terrain_district_fusion(_make_three_building_fusion_spec(terrain2, seed=77))

    # 決定論的再現性
    assert r1.road_origin == r2.road_origin
    assert r1.road_network.bridge_cells == r2.road_network.bridge_cells
    assert r1.road_network.stair_cells == r2.road_network.stair_cells
    assert r1.road_network.paving_cells == r2.road_network.paving_cells
    assert r1.road_network.cleared_cells == r2.road_network.cleared_cells
    assert len(r1.volume) == len(r2.volume)
    for pos, st in r1.volume:
        assert r2.volume.get(pos) == st
        assert r2.volume.source_id_at(pos) == r1.volume.source_id_at(pos)

    # 道路頭上の張り出し樹木が自動伐開され、クリアランス違反・浮遊エラーともに 0 件であること
    assert len(r1.road_network.cleared_cells) > 0, "張り出し樹木の自動伐開が記録されていません"
    report = verify_terrain_district_fusion(r1, min_setback=2, allow_vertical_movement=True)
    assert report.passed, (
        "樹木伐開後の統合検証が失敗: "
        + "; ".join(f"{v.code}@{v.bounds}: {v.message}" for v in report.violations)
    )


# ---------------------------------------------------------------------------
# 3. 欠陥注入反証テスト（橋床欠落・階段遮断壁・頭上クリアランス侵入）
# ---------------------------------------------------------------------------


def test_defect_injection_bridge_deck_missing_detected() -> None:
    """橋床を 2 マス欠落させると FUSION_ROAD_UNREACHABLE が 100% 検出されること。"""
    terrain = _make_river_and_slope_terrain(with_overhanging_tree=False)
    result = compile_terrain_district_fusion(_make_three_building_fusion_spec(terrain, seed=2026))

    # 東岸ルート上の橋区間の中央 2 ステップを全幅分撤去する
    east_seg = next(s for s in result.road_network.segments if s.road_id == "to_east_guildhall")
    bridge_indices = [i for i, b in enumerate(east_seg.path.is_bridge) if b]
    assert len(bridge_indices) >= 2
    mid = bridge_indices[len(bridge_indices) // 2]
    cut_indices = [mid, min(mid + 1, bridge_indices[-1])]

    for ci in cut_indices:
        cx, cz = east_seg.path.cells[ci]
        ey = east_seg.path.elevations[ci]
        # 幅 3 マス分の橋床・桁を撤去（水面上の歩行路を完全に切断）
        for dz in range(-2, 3):
            for dx in range(-2, 3):
                p = Vec3(cx + dx, ey, cz + dz)
                if p in result.road_network.bridge_cells:
                    result.volume.set(p, _AIR, source_id="test.defect.bridge_cut")

    report = verify_terrain_district_fusion(result, min_setback=2, allow_vertical_movement=True)
    codes = {v.code for v in report.violations}
    assert "FUSION_ROAD_UNREACHABLE" in codes, f"橋床欠落で到達不能が検出されませんでした: {report.violations}"
    assert not report.passed


def test_defect_injection_approach_stair_blocked_wall_detected() -> None:
    """アプローチ階段へ遮断壁を注入すると FUSION_ROAD_UNREACHABLE が 100% 検出されること。"""
    terrain = _make_river_and_slope_terrain(with_overhanging_tree=False)
    result = compile_terrain_district_fusion(_make_three_building_fusion_spec(terrain, seed=2026))

    # 見張り塔の玄関直前アプローチ口に高さ 3 マスの石壁を注入して完全に遮断
    tower_rec = next(r for r in result.buildings if r.plot_id == "river_watchtower")
    gx, gz = tower_rec.approach_goal_xz
    ey = tower_rec.building.entry_anchor.y
    for dy in (0, 1, 2):
        result.volume.set(Vec3(gx, ey + dy, gz), _COBBLESTONE, source_id="test.defect.stair_wall")

    report = verify_terrain_district_fusion(result, min_setback=2, allow_vertical_movement=True)
    codes = {v.code for v in report.violations}
    assert "FUSION_ROAD_UNREACHABLE" in codes, f"階段遮断壁で到達不能が検出されませんでした: {report.violations}"
    assert not report.passed


def test_defect_injection_road_overhead_clearance_intrusion_detected() -> None:
    """道路頭上（クリアランス予約箱内）へ障害物を注入すると FUSION_ROAD_CLEARANCE_INTRUSION が検出されること。"""
    terrain = _make_river_and_slope_terrain(with_overhanging_tree=False)
    result = compile_terrain_district_fusion(_make_three_building_fusion_spec(terrain, seed=2026))

    assert len(result.road_clearances) > 0
    clr = result.road_clearances[len(result.road_clearances) // 2]
    intrusion_pos = Vec3(clr.bounds.min.x, clr.bounds.min.y + 1, clr.bounds.min.z)
    result.volume.set(intrusion_pos, _COBBLESTONE, source_id="test.defect.overhead_block")

    report = verify_terrain_district_fusion(result, min_setback=2, allow_vertical_movement=True)
    codes = {v.code for v in report.violations}
    assert "FUSION_ROAD_CLEARANCE_INTRUSION" in codes, (
        f"道路頭上クリアランス侵入が検出されませんでした: {report.violations}"
    )
    assert not report.passed
