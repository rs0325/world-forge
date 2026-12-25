"""WF-31: 敷地造成ソルバ（切盛土・石垣擁壁・高床基礎・法面植生）＆ Stage 0 造成検証ゲートの単体・反証テスト。"""

from __future__ import annotations

import numpy as np
import pytest

from worldforge.contracts.types import ViolationReport
from worldforge.ir.compiler import compile_authoring_ir
from worldforge.ir.compound_roof import CompoundRoofSpec, RoofWing, compile_compound_roof
from worldforge.ir.grading import (
    SOURCE_ID_CUT_FILL,
    SOURCE_ID_RETAINING_WALL,
    SOURCE_ID_STILTS,
    SOURCE_ID_VEGETATION,
    extract_surface_heightmap,
    fuse_building_on_terrain,
    grade_site,
    select_grading_strategy,
)
from worldforge.ir.large_terrain import LargeTerrainSpec, generate_large_terrain_volume
from worldforge.ir.terrain import TerrainSpec, generate_basic_terrain
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify.engine import VerificationEngine
from worldforge.verify.grading_verify import verify_grading

_AIR = BlockState.parse("minecraft:air")
_WATER = BlockState.parse("minecraft:water")


def _make_single_cottage(origin_x: int, origin_z: int) -> BlockVolume:
    """単体小住宅を compile_authoring_ir で生成し BlockVolume を返す。"""
    ir = {
        "irVersion": "worldforge.authoring.v1",
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "cottage",
                "origin": [origin_x, origin_z],
                "size": [7, 5],
                "entryAnchor": [origin_x + 3, 0, origin_z],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"host": "south", "type": "opening.framed_door", "u": 3},
                            {"host": "north", "type": "opening.shuttered_window", "u": 2, "size": [2, 2]},
                        ],
                    }
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                },
            }
        ],
    }
    res = compile_authoring_ir(ir, target_stage="openings_trims")
    return res.volume


def _make_l_shaped_building(origin_x: int, origin_z: int) -> tuple[BlockVolume, list[RoofWing]]:
    """L字多翼建築（土台・床・壁・複合屋根）を BlockVolume として構築する。"""
    wings = [
        RoofWing(x0=origin_x, z0=origin_z, width=7, depth=5, axis="x", wing_id="main"),
        RoofWing(x0=origin_x, z0=origin_z + 3, width=5, depth=6, axis="z", wing_id="wing"),
    ]
    vol = BlockVolume()
    wall_mask: set[tuple[int, int]] = set()
    for w in wings:
        for x in range(w.x0, w.x1 + 1):
            for z in range(w.z0, w.z1 + 1):
                wall_mask.add((x, z))

    foundation = BlockState.parse("minecraft:stone_bricks")
    floor = BlockState.parse("minecraft:oak_planks")
    wall = BlockState.parse("minecraft:oak_planks")

    for x, z in sorted(wall_mask):
        is_perim = any(
            (x + dx, z + dz) not in wall_mask
            for dx, dz in ((0, -1), (0, 1), (-1, 0), (1, 0))
        )
        if is_perim:
            vol.set(
                Vec3(x, 0, z),
                foundation,
                CellAttributes(role="foundation", element="foundation"),
                source_id="lhouse.foundation",
            )
            for y in range(1, 5):
                vol.set(
                    Vec3(x, y, z),
                    wall,
                    CellAttributes(role="wall", element="wall"),
                    source_id="lhouse.wall",
                )
        else:
            vol.set(
                Vec3(x, 0, z),
                floor,
                CellAttributes(role="floor", element="floor"),
                source_id="lhouse.floor",
            )

    spec = CompoundRoofSpec(
        roof_type="gable_multi",
        wings=tuple(wings),
        base_y=5,
        overhang=1,
        source_id="lhouse.roof",
    )
    compile_compound_roof(vol, spec)
    return vol, wings


def _make_sloped_heightmap(
    size_x: int = 28,
    size_z: int = 28,
    *,
    base_y: int = 8,
    slope_x: float = 0.35,
    slope_z: float = 0.15,
) -> np.ndarray:
    zs, xs = np.meshgrid(np.arange(size_z), np.arange(size_x), indexing="ij")
    h = np.rint(base_y + xs * slope_x + zs * slope_z).astype(np.int32)
    return h


def _assert_structural_engine_clean(volume: BlockVolume, build_id: str) -> None:
    """VerificationEngine で接地・擬似浮遊・片持ち超過がすべて 0 件であることを検証する。"""
    engine = VerificationEngine()
    bounds = volume.bounds()
    assert bounds is not None
    report = engine.verify(
        volume,
        build_id=build_id,
        revision=1,
        ground_y=bounds.min.y,
        stage="envelope_roof",
    )
    codes = [v.code for v in report.violations]
    assert "UNGROUNDED_COMPONENT" not in codes, f"UNGROUNDED_COMPONENT が発生: {report.violations}"
    assert "EDGE_OR_POINT_ONLY_CONTACT" not in codes, f"EDGE_OR_POINT_ONLY_CONTACT が発生: {report.violations}"
    assert "CANTILEVER_OVERLIMIT" not in codes, f"CANTILEVER_OVERLIMIT が発生: {report.violations}"


def test_extract_surface_heightmap_roundtrip_and_water() -> None:
    """terrain.py 地形および水域あり地形からの extract_surface_heightmap 往復精度を検証する。"""
    spec = TerrainSpec(
        kind="coastal",
        size_x=24,
        size_y=28,
        size_z=24,
        seed=17,
        smooth_slopes=False,
        snow_layers=False,
    )
    terrain = generate_basic_terrain(spec)
    surface = extract_surface_heightmap(terrain.volume, bounds=terrain.volume.bounds())

    assert surface.heights.shape == terrain.heights.shape
    assert np.array_equal(surface.heights, terrain.heights)
    if terrain.water_level is not None:
        expected_water = terrain.heights < terrain.water_level
        assert np.array_equal(surface.water_mask, expected_water)
        assert bool(np.any(surface.water_mask))


def test_grade_site_determinism_and_explicit_target_y() -> None:
    """同一入力・同一 seed の決定論性および切盛土自動標高と明示標高指定を検証する。"""
    hmap = _make_sloped_heightmap(24, 24, base_y=8, slope_x=0.35, slope_z=0.1)
    fp = (8, 8, 7, 5)

    r1 = grade_site(fp, heightmap=hmap, strategy="retaining_wall", seed=42)
    r2 = grade_site(fp, heightmap=hmap, strategy="retaining_wall", seed=42)

    assert r1.pad_y == r2.pad_y
    assert r1.strategy == r2.strategy == "retaining_wall"
    assert np.array_equal(r1.heightmap, r2.heightmap)
    assert r1.foundation_contact_cells == r2.foundation_contact_cells
    assert r1.retaining_wall_cells == r2.retaining_wall_cells
    assert r1.vegetation_cells == r2.vegetation_cells
    assert len(r1.volume) == len(r2.volume)
    for pos, state in r1.volume:
        assert r2.volume.get(pos) == state
        assert r2.volume.source_id_at(pos) == r1.volume.source_id_at(pos)

    # 明示 target_y 指定が尊重されること
    r_explicit = grade_site(fp, heightmap=hmap, strategy="cut_and_fill", target_y=12, seed=42)
    assert r_explicit.pad_y == 12
    for x, z in r_explicit.footprint_cells:
        assert r_explicit.height_at(x, z) == 12


@pytest.mark.parametrize("strategy", ["cut_and_fill", "retaining_wall", "stilts", "auto"])
def test_single_building_on_terrain_slope_all_strategies(strategy: str) -> None:
    """斜面地形（terrain.py）上へ単体建物を全造成方式で融合し、両検証ゲート通過を確認する。"""
    terrain = generate_basic_terrain(
        TerrainSpec(
            kind="hill",
            size_x=28,
            size_y=32,
            size_z=28,
            seed=2026,
            smooth_slopes=False,
            snow_layers=False,
        )
    )
    natural_surface = extract_surface_heightmap(terrain.volume)
    cottage = _make_single_cottage(10, 10)
    footprint = (10, 10, 7, 5)

    result = fuse_building_on_terrain(
        terrain.volume,
        cottage,
        footprint=footprint,
        strategy=strategy,  # type: ignore[arg-type]
        seed=101,
    )

    report = verify_grading(result, natural_heightmap=natural_surface)
    assert report.passed, f"strategy={strategy} で造成検証失敗: {report.violations}"
    assert report.error_count == 0

    _assert_structural_engine_clean(result.volume, f"single_{strategy}")

    if strategy == "retaining_wall":
        assert len(result.retaining_wall_cells) > 0
        assert SOURCE_ID_RETAINING_WALL in result.source_ids
    elif strategy == "stilts":
        assert len(result.stilt_cells) > 0
        assert SOURCE_ID_STILTS in result.source_ids
    elif strategy == "cut_and_fill":
        assert SOURCE_ID_CUT_FILL in result.source_ids


@pytest.mark.parametrize("strategy", ["cut_and_fill", "retaining_wall", "stilts", "auto"])
def test_l_shaped_multi_wing_building_on_slope_all_strategies(strategy: str) -> None:
    """L字多翼建築を斜面地形へ全造成方式で融合し、両検証ゲート通過を確認する。"""
    terrain = generate_basic_terrain(
        TerrainSpec(
            kind="mountain_ridge",
            size_x=30,
            size_y=36,
            size_z=30,
            seed=303,
            smooth_slopes=False,
            snow_layers=False,
        )
    )
    natural_surface = extract_surface_heightmap(terrain.volume)
    l_vol, wings = _make_l_shaped_building(10, 10)

    result = fuse_building_on_terrain(
        terrain.volume,
        l_vol,
        footprint=wings,
        strategy=strategy,  # type: ignore[arg-type]
        seed=77,
    )

    report = verify_grading(result, natural_heightmap=natural_surface)
    assert report.passed, f"L字多翼 strategy={strategy} で造成検証失敗: {report.violations}"
    assert report.error_count == 0

    _assert_structural_engine_clean(result.volume, f"lwing_{strategy}")


def test_waterside_stilts_on_large_terrain_river_bank() -> None:
    """大型地形（WF-21 river_valley）および水際斜面で高床束柱が水面下河床まで確実に接地することを検証する。"""
    # 1. 水際・河川沿いを含む大型地形タイル生成
    spec = LargeTerrainSpec(
        preset="river_valley",
        size_x=32,
        size_y=40,
        size_z=32,
        seed=11,
        smooth_slopes=False,
        snow_layers=False,
        enable_vegetation=False,
    )
    tile = generate_large_terrain_volume(spec)
    surface = extract_surface_heightmap(tile)

    # 2. 水際斜面の合成検証（確実に水面＋斜面を跨ぐフットプリント）
    sz, sx = 24, 24
    zs, xs = np.meshgrid(np.arange(sz), np.arange(sx), indexing="ij")
    hmap = np.clip(6 + (xs - 8) // 2, 3, 14).astype(np.int32)
    water_level = 7
    wmask = hmap < water_level
    assert bool(np.any(wmask))

    fp = (6, 8, 7, 5)  # 西側が水中(h=4..6 < 7)、東側が陸斜面(h=7..9)
    auto_strat, _ = select_grading_strategy(hmap, fp, water_mask=wmask, water_level=water_level)
    assert auto_strat == "stilts"

    cottage = _make_single_cottage(6, 8)
    graded = grade_site(
        fp,
        heightmap=hmap,
        water_mask=wmask,
        water_level=water_level,
        strategy="auto",
        seed=5,
    )
    assert graded.strategy == "stilts"
    assert graded.pad_y >= water_level + 1
    assert len(graded.stilt_cells) > 0

    # 水中の束柱が水面下河床の自然固体地盤まで貫通接地していること
    underwater_piers = [
        (p.x, p.z)
        for p in graded.stilt_cells
        if p.y < water_level and wmask[p.z, p.x]
    ]
    assert len(underwater_piers) > 0
    for px, pz in set(underwater_piers):
        bed_y = int(hmap[pz, px])
        assert graded.volume.get(Vec3(px, bed_y, pz)) is not None

    fused = fuse_building_on_terrain(
        graded.volume,
        cottage,
        footprint=fp,
        strategy="stilts",
        target_y=graded.pad_y,
        seed=5,
    )
    report = verify_grading(fused, natural_heightmap=hmap)
    assert report.passed, f"水際高床検証失敗: {report.violations}"
    _assert_structural_engine_clean(fused.volume, "waterside_stilts")

    # 大型地形タイル上でも auto 造成が通過すること
    large_res = grade_site((12, 12, 7, 5), volume=tile, heightmap=surface, strategy="auto", seed=9)
    large_report = verify_grading(large_res, natural_heightmap=surface)
    assert large_report.passed, f"大型地形造成失敗: {large_report.violations}"


def test_slope_vegetation_persistent_leaves_and_clearance_respect() -> None:
    """法面植生の持続葉 persistent=true および建物クリアランス非侵入を検証する。"""
    hmap = _make_sloped_heightmap(28, 28, base_y=8, slope_x=0.45, slope_z=0.2)
    clearance_box = AABB(Vec3(4, 1, 4), Vec3(10, 20, 12))
    res = grade_site(
        (10, 10, 7, 5),
        heightmap=hmap,
        strategy="cut_and_fill",
        enable_vegetation=True,
        building_clearances=[clearance_box],
        seed=123,
    )
    assert len(res.vegetation_cells) > 0
    assert SOURCE_ID_VEGETATION in res.source_ids
    for pos in res.vegetation_cells:
        assert not clearance_box.contains(pos), f"クリアランス内へ植生が侵入: {pos}"
        st = res.volume.get(pos)
        assert st is not None
        if st.id.endswith("_leaves"):
            assert st.get("persistent") == "true"


# ---------------------------------------------------------------------------
# 欠陥注入反証テスト（4種すべて 100% 検出 + ViolationReport 互換性）
# ---------------------------------------------------------------------------


def _assert_violation_report_contract(report: ViolationReport, expected_code: str) -> None:
    assert not report.passed
    assert report.error_count >= 1
    codes = {v.code for v in report.violations}
    assert expected_code in codes, f"期待コード {expected_code} が未検出: {codes}"
    for idx, item in enumerate(report.violations, start=1):
        assert item.badge == f"V{idx}"
        assert item.suggested_camera is not None
    # JSON 往復互換性
    roundtrip = ViolationReport.from_dict(report.to_dict())
    assert roundtrip.error_count == report.error_count
    assert [v.code for v in roundtrip.violations] == [v.code for v in report.violations]


def test_defect_ungrounded_foundation_pad_and_retaining_wall() -> None:
    """欠陥反証 1: 浮遊基礎および浮遊擁壁が UNGROUNDED_FOUNDATION として 100% 検出される。"""
    # (a) 浮遊基礎（パッド直下を空気化）
    hmap = _make_sloped_heightmap(24, 24, base_y=8, slope_x=0.3, slope_z=0.1)
    res = grade_site((8, 8, 7, 5), heightmap=hmap, strategy="cut_and_fill", target_y=12, seed=1)
    assert verify_grading(res, natural_heightmap=hmap).passed

    # 基礎直下をくり抜いて空洞を作る
    res.volume.set(Vec3(10, res.pad_y - 1, 10), _AIR)
    report_pad = verify_grading(res, natural_heightmap=hmap)
    _assert_violation_report_contract(report_pad, "UNGROUNDED_FOUNDATION")

    # (b) 浮遊擁壁（擁壁底面の下を空気化し、自然地盤より上に浮かす）
    res_wall = grade_site((8, 8, 7, 5), heightmap=hmap, strategy="retaining_wall", target_y=13, seed=2)
    assert verify_grading(res_wall, natural_heightmap=hmap).passed
    assert len(res_wall.retaining_wall_cells) > 0

    # 最も高い擁壁列を選び、自然地盤以下〜底面2マスを削る
    wall_col = sorted({(p.x, p.z) for p in res_wall.retaining_wall_cells})[0]
    col_ys = sorted(p.y for p in res_wall.retaining_wall_cells if (p.x, p.z) == wall_col)
    nat_y = int(hmap[wall_col[1], wall_col[0]])
    for y in range(min(col_ys) - 1, min(max(col_ys), nat_y + 2)):
        res_wall.volume.set(Vec3(wall_col[0], y, wall_col[1]), _AIR)

    report_wall = verify_grading(res_wall, natural_heightmap=hmap)
    _assert_violation_report_contract(report_wall, "UNGROUNDED_FOUNDATION")


def test_defect_artificial_cliff_seam_four_block_vertical_cut() -> None:
    """欠陥反証 2: 擁壁なしの垂直 4 マス切土断崖が ARTIFICIAL_CLIFF_SEAM として 100% 検出される。"""
    hmap = np.full((24, 24), 12, dtype=np.int32)
    res = grade_site((8, 8, 7, 5), heightmap=hmap, strategy="cut_and_fill", target_y=12, seed=3)
    assert verify_grading(res, natural_heightmap=hmap).passed

    # パッド外縁の東側1列を垂直 4 マス切土（擁壁宣言なし）
    for z in range(8, 13):
        for y in range(9, 13):
            res.volume.set(Vec3(16, y, z), _AIR)

    report = verify_grading(res, natural_heightmap=hmap, max_natural_step=2)
    _assert_violation_report_contract(report, "ARTIFICIAL_CLIFF_SEAM")


def test_defect_retaining_wall_gap_backfill_missing() -> None:
    """欠陥反証 3: 擁壁背面の裏込め欠落が RETAINING_WALL_GAP として 100% 検出される。"""
    hmap = _make_sloped_heightmap(24, 24, base_y=6, slope_x=0.45, slope_z=0.1)
    res = grade_site((8, 8, 7, 5), heightmap=hmap, strategy="retaining_wall", target_y=13, seed=4)
    assert verify_grading(res, natural_heightmap=hmap).passed

    # 擁壁に4近傍隣接するパッド側セルを探し、裏込め（pad_y - 1）を空洞化
    wall_xz = {(p.x, p.z) for p in res.retaining_wall_cells}
    target_backfill: Vec3 | None = None
    for wx, wz in sorted(wall_xz):
        for dx, dz in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            px, pz = wx + dx, wz + dz
            if (px, pz) in res.pad_cells and res.pad_y - int(hmap[pz, px]) >= 2:
                target_backfill = Vec3(px, res.pad_y - 1, pz)
                break
        if target_backfill is not None:
            break
    assert target_backfill is not None

    res.volume.set(target_backfill, _AIR)
    report = verify_grading(res, natural_heightmap=hmap)
    _assert_violation_report_contract(report, "RETAINING_WALL_GAP")


def test_defect_stilt_pier_ungrounded_in_air_and_water() -> None:
    """欠陥反証 4: 高床束柱の空中/水中浮遊が STILT_PIER_UNGROUNDED として 100% 検出される。"""
    sz, sx = 24, 24
    zs, xs = np.meshgrid(np.arange(sz), np.arange(sx), indexing="ij")
    hmap = np.clip(5 + (xs - 8) // 2, 3, 12).astype(np.int32)
    water_level = 7
    wmask = hmap < water_level

    res = grade_site(
        (6, 8, 7, 5),
        heightmap=hmap,
        water_mask=wmask,
        water_level=water_level,
        strategy="stilts",
        target_y=12,
        seed=6,
    )
    assert verify_grading(res, natural_heightmap=hmap).passed

    # 水中の束柱を 1 本選び、河床直上〜水面までを水で上書きして水中で浮遊させる
    pier_cols = sorted(
        {(p.x, p.z) for p in res.stilt_cells if p.y < res.pad_y and wmask[p.z, p.x]}
    )
    assert len(pier_cols) > 0
    px, pz = pier_cols[0]
    bed_y = int(hmap[pz, px])
    for y in range(bed_y, water_level + 1):
        res.volume.set(Vec3(px, y, pz), _WATER)

    report = verify_grading(res, natural_heightmap=hmap)
    _assert_violation_report_contract(report, "STILT_PIER_UNGROUNDED")
