"""WF-21: 大型地形（水系・侵食谷）と RegionSpool 広域ストリーミング・境界連結検証テスト。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from worldforge.ir.large_terrain import (
    VALID_LARGE_TERRAIN_PRESETS,
    LargeTerrainSpec,
    compute_required_halo,
    evaluate_large_terrain_2d,
    generate_large_terrain_to_spool,
    generate_large_terrain_volume,
    list_large_terrain_presets,
    load_large_terrain_preset,
    verify_tile_boundary_continuity,
)
from worldforge.ir.vegetation import generate_tree
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.spool import RegionSpool, RegionTile
from worldforge.storage.volume import RegionVolume


# ---------------------------------------------------------------------------
# 1. 大型地形プリセット読み込みテスト
# ---------------------------------------------------------------------------


def test_large_terrain_presets_load_all_three() -> None:
    names = list_large_terrain_presets()
    assert set(VALID_LARGE_TERRAIN_PRESETS).issubset(set(names))
    for name in VALID_LARGE_TERRAIN_PRESETS:
        preset = load_large_terrain_preset(name)
        assert preset.name == name
        assert preset.river.half_width > 0.0
        assert preset.river.channel_depth > 0.0
        assert len(preset.river_materials.bed_center.states) >= 2
        assert len(preset.river_materials.bank.states) >= 2


# ---------------------------------------------------------------------------
# 2. 一括生成 vs 64xYx64 タイル分割ストリーミングのビット完全一致（シームゼロ）
# ---------------------------------------------------------------------------


def _assert_spool_equals_volume(spool: RegionSpool, expected: RegionVolume) -> None:
    """RegionSpool の全セルの BlockState（プロパティ含む）と sourceId が RegionVolume と完全一致することを検証する。"""
    bounds = expected.region
    sx, sy, sz = bounds.size.x, bounds.size.y, bounds.size.z

    # expected のローカルインデックスを spool パレットへ写像するのではなく、
    # 直接 BlockState / sourceId 文字列の等価性を高速 LUT で全セル比較する
    exp_pal = [None, *expected.palette]
    exp_to_spool_blk = np.full(len(exp_pal), -1, dtype=np.int64)
    for i, st in enumerate(exp_pal):
        if st in spool.index:
            exp_to_spool_blk[i] = spool.index[st]

    exp_src = expected.source_id_table
    exp_to_spool_src = np.full(len(exp_src), -1, dtype=np.int64)
    for i, sid in enumerate(exp_src):
        if sid in spool.source_index:
            exp_to_spool_src[i] = spool.source_index[sid]

    row_iter = spool.rows()
    src_iter = spool.source_rows()

    for ly in range(sy):
        for lz in range(sz):
            got_blk = next(row_iter)
            got_src = next(src_iter)

            exp_blk_mapped = exp_to_spool_blk[expected._blocks[ly, lz]]
            exp_src_mapped = exp_to_spool_src[expected._source_ids[ly, lz]]

            if not np.array_equal(got_blk, exp_blk_mapped):
                diff_xs = np.flatnonzero(got_blk != exp_blk_mapped)
                lx = int(diff_xs[0])
                pos = Vec3(bounds.min.x + lx, bounds.min.y + ly, bounds.min.z + lz)
                got_st = spool.palette[int(got_blk[lx])]
                exp_st = expected.get(pos)
                pytest.fail(
                    f"ブロック不一致 at {pos}: spool={got_st} != volume={exp_st}"
                )

            if not np.array_equal(got_src, exp_src_mapped):
                diff_xs = np.flatnonzero(got_src != exp_src_mapped)
                lx = int(diff_xs[0])
                pos = Vec3(bounds.min.x + lx, bounds.min.y + ly, bounds.min.z + lz)
                got_sid = spool.resolve_source_id(int(got_src[lx]))
                exp_sid = expected.source_id_at(pos)
                pytest.fail(
                    f"sourceId 不一致 at {pos}: spool={got_sid!r} != volume={exp_sid!r}"
                )


@pytest.mark.parametrize("preset", VALID_LARGE_TERRAIN_PRESETS)
def test_streaming_64x64_tiles_exact_bit_match_with_single_volume(
    tmp_path: Path,
    preset: str,
) -> None:
    """単一領域一括生成と 64xYx64 タイル分割ストリーミングが全セル・全プロパティ・sourceId でビット完全一致すること。"""
    spec = LargeTerrainSpec(
        preset=preset,  # type: ignore[arg-type]
        size_x=128,
        size_y=64,
        size_z=128,
        origin=Vec3(-32, 0, 16),
        seed=202604 + VALID_LARGE_TERRAIN_PRESETS.index(preset),  # type: ignore[arg-type]
        tile_x=64,
        tile_z=64,
        smooth_slopes=True,
        snow_layers=True,
        enable_vegetation=True,
    )

    single_vol = generate_large_terrain_volume(spec)

    spool = RegionSpool(tmp_path / f"{preset}_64.spool", spec.bounds, store_sources=True)
    stats = generate_large_terrain_to_spool(spec, spool)

    assert stats.tile_count == 4
    assert stats.required_halo == compute_required_halo(spec)
    assert stats.written_cells == len(single_vol)
    assert stats.tree_count >= 1

    # 全セル・全プロパティ・sourceId のビット完全一致検証
    _assert_spool_equals_volume(spool, single_vol)

    # タイル境界連結検証も正常通過
    report = verify_tile_boundary_continuity(spool, tile_x=64, tile_z=64)
    assert report.ok, f"{preset} で境界違反が検出されました: {report.issues}"
    assert report.x_boundaries_checked == 1
    assert report.z_boundaries_checked == 1
    assert report.water_discontinuities == 0
    assert report.floating_blocks == 0
    assert report.severed_trees == 0


def test_different_tile_sizes_produce_identical_output(tmp_path: Path) -> None:
    """32x32 タイル分割と 64x64 タイル分割でも同一の生成結果になることを検証する。"""
    base_kwargs = dict(
        preset="river_valley",
        size_x=96,
        size_y=56,
        size_z=96,
        origin=Vec3(10, 0, -20),
        seed=777,
        smooth_slopes=True,
        snow_layers=True,
        enable_vegetation=True,
    )
    spec_single = LargeTerrainSpec(**base_kwargs, tile_x=64, tile_z=64)  # type: ignore[arg-type]
    spec_32 = LargeTerrainSpec(**base_kwargs, tile_x=32, tile_z=32)  # type: ignore[arg-type]

    vol = generate_large_terrain_volume(spec_single)
    spool_32 = RegionSpool(tmp_path / "tiles_32.spool", spec_32.bounds, store_sources=True)
    stats_32 = generate_large_terrain_to_spool(spec_32, spool_32)
    assert stats_32.tile_count == 9
    report = verify_tile_boundary_continuity(spool_32)
    assert report.tile_size == (32, 32)
    assert report.x_boundaries_checked == report.z_boundaries_checked == 2
    _assert_spool_equals_volume(spool_32, vol)


# ---------------------------------------------------------------------------
# 3. 水系・侵食谷・河床地層・河畔植生テスト
# ---------------------------------------------------------------------------


def test_river_valley_erosion_water_continuity_and_riverbed_strata(tmp_path: Path) -> None:
    """侵食谷による標高低下・連続水面充填・河床の砂利/砂/粘土/丸石遷移・河畔植生を検証する。"""
    spec = LargeTerrainSpec(
        preset="river_valley",
        size_x=192,
        size_y=80,
        size_z=192,
        origin=Vec3(0, 0, 0),
        seed=42,
        tile_x=64,
        tile_z=64,
        smooth_slopes=True,
        snow_layers=True,
        enable_vegetation=True,
    )

    # 2D フィールドで侵食谷と河川を確認
    f2d = evaluate_large_terrain_2d(spec, 0, 0, 192, 192)
    assert np.any(f2d.is_river_channel), "192x192 領域内に蛇行河川が含まれること"
    river_h = f2d.float_heights[f2d.is_river_channel]
    river_macro = f2d.macro_heights[f2d.is_river_channel]
    # 河道内では水面より低く、かつマクロ標高より侵食で低下していること
    assert float(river_h.mean()) < float(f2d.water_level)
    assert float(river_h.mean()) < float(river_macro.mean()) - 2.0

    # ストリーミング生成して河床・河岸地層・水面・樹木を検証
    spool = RegionSpool(tmp_path / "river_192.spool", spec.bounds, store_sources=True)
    stats = generate_large_terrain_to_spool(spec, spool)
    assert stats.water_cells > 500
    assert stats.tree_count >= 10

    # パレットに河床・河岸素材（砂利・砂・粘土・丸石）と水・持続葉が含まれること
    pal_ids = {st.id for st in spool.palette if st is not None}
    assert "minecraft:water" in pal_ids
    river_strata_ids = {"minecraft:gravel", "minecraft:sand", "minecraft:clay", "minecraft:cobblestone"}
    assert len(river_strata_ids & pal_ids) >= 3, f"河床地層素材が不足: {pal_ids}"

    # 全ての葉ブロックが persistent=true であること
    for st in spool.palette:
        if st is not None and st.id.endswith("_leaves"):
            assert st.get("persistent") == "true", f"persistent=true 必須: {st}"

    # sourceId に河床・河岸・樹木が含まれること
    src_set = {s for s in spool.source_ids if s is not None}
    assert "terrain.river.bed" in src_set
    assert "terrain.river.bank" in src_set
    assert "terrain.water" in src_set
    assert any(s.startswith("vegetation.tree.") for s in src_set)

    # 境界連結検証が正常通過（水面切断0・浮遊0・分断樹木0）
    report = verify_tile_boundary_continuity(spool, tile_x=64, tile_z=64)
    assert report.ok, f"river_valley 境界違反: {report.issues}"


# ---------------------------------------------------------------------------
# 4. verify_tile_boundary_continuity の人為的欠陥検出テスト
# ---------------------------------------------------------------------------


def _write_two_tiles_spool(
    path: Path,
    left_vol: RegionVolume,
    right_vol: RegionVolume,
) -> RegionSpool:
    bounds = AABB(left_vol.region.min, right_vol.region.max)
    spool = RegionSpool(path, bounds, store_sources=True)
    spool.write(
        [
            RegionTile(core=left_vol.region, volume=left_vol),
            RegionTile(core=right_vol.region, volume=right_vol),
        ]
    )
    return spool


def test_boundary_checker_detects_height_discontinuity(tmp_path: Path) -> None:
    """タイル境界での人為的な高さ断絶を HEIGHT_DISCONTINUITY として検出すること。"""
    left_box = AABB(Vec3(0, 0, 0), Vec3(15, 31, 15))
    right_box = AABB(Vec3(16, 0, 0), Vec3(31, 31, 15))
    left = RegionVolume(left_box)
    right = RegionVolume(right_box)
    stone = BlockState.parse("minecraft:stone")

    # 左タイルは高さ 10、右タイルは高さ 20（段差 10 > 6）
    left.set_box(AABB(Vec3(0, 0, 0), Vec3(15, 10, 15)), (stone,), None, source_id="terrain.strata.rock")
    right.set_box(AABB(Vec3(16, 0, 0), Vec3(31, 20, 15)), (stone,), None, source_id="terrain.strata.rock")

    spool = _write_two_tiles_spool(tmp_path / "height_jump.spool", left, right)
    report = verify_tile_boundary_continuity(spool, tile_x=16, tile_z=16, max_height_jump=6)

    assert not report.ok
    assert report.max_height_delta == 10
    assert any(i.kind == "HEIGHT_DISCONTINUITY" for i in report.issues)


def test_boundary_checker_detects_water_discontinuity(tmp_path: Path) -> None:
    """タイル境界での水面と空気の直接断絶を WATER_DISCONTINUITY として検出すること。"""
    left_box = AABB(Vec3(0, 0, 0), Vec3(15, 23, 15))
    right_box = AABB(Vec3(16, 0, 0), Vec3(31, 23, 15))
    left = RegionVolume(left_box)
    right = RegionVolume(right_box)
    stone = BlockState.parse("minecraft:stone")
    water = BlockState.parse("minecraft:water")

    # 両側とも床は y=0..5、左側だけ y=6..10 に水を充填し右側を空気のままにする
    left.set_box(AABB(Vec3(0, 0, 0), Vec3(15, 5, 15)), (stone,), None, source_id="terrain.strata.rock")
    right.set_box(AABB(Vec3(16, 0, 0), Vec3(31, 5, 15)), (stone,), None, source_id="terrain.strata.rock")
    left.set_box(AABB(Vec3(0, 6, 0), Vec3(15, 10, 15)), (water,), None, source_id="terrain.water")

    spool = _write_two_tiles_spool(tmp_path / "water_cut.spool", left, right)
    report = verify_tile_boundary_continuity(spool, tile_x=16, tile_z=16)

    assert not report.ok
    assert report.water_discontinuities > 0
    assert any(i.kind == "WATER_DISCONTINUITY" for i in report.issues)


def test_boundary_checker_detects_floating_block(tmp_path: Path) -> None:
    """タイル境界近傍の空中浮遊ブロックを FLOATING_BLOCK として検出すること。"""
    left_box = AABB(Vec3(0, 0, 0), Vec3(15, 23, 15))
    right_box = AABB(Vec3(16, 0, 0), Vec3(31, 23, 15))
    left = RegionVolume(left_box)
    right = RegionVolume(right_box)
    stone = BlockState.parse("minecraft:stone")
    slab = BlockState.parse("minecraft:stone_slab[type=bottom]")

    left.set_box(AABB(Vec3(0, 0, 0), Vec3(15, 5, 15)), (stone,), None, source_id="terrain.strata.rock")
    right.set_box(AABB(Vec3(16, 0, 0), Vec3(31, 5, 15)), (stone,), None, source_id="terrain.strata.rock")
    # 境界セルに直下空気の石ブロックと浮遊ハーフを配置
    left.set(Vec3(15, 12, 8), stone, source_id="terrain.strata.rock")
    right.set(Vec3(16, 10, 4), slab, source_id="terrain.surface.slab")

    spool = _write_two_tiles_spool(tmp_path / "floating.spool", left, right)
    report = verify_tile_boundary_continuity(spool, tile_x=16, tile_z=16)

    assert not report.ok
    assert report.floating_blocks >= 2
    assert any(i.kind == "FLOATING_BLOCK" for i in report.issues)


def test_boundary_checker_detects_severed_tree(tmp_path: Path) -> None:
    """タイル境界を跨ぐ樹木が片側タイルで切断された状態を SEVERED_TREE として検出すること。"""
    left_box = AABB(Vec3(0, 0, 0), Vec3(15, 31, 15))
    right_box = AABB(Vec3(16, 0, 0), Vec3(31, 31, 15))
    left = RegionVolume(left_box)
    right = RegionVolume(right_box)
    dirt = BlockState.parse("minecraft:dirt")

    left.set_box(AABB(Vec3(0, 0, 0), Vec3(15, 4, 15)), (dirt,), None, source_id="terrain.strata.subsoil")
    right.set_box(AABB(Vec3(16, 0, 0), Vec3(31, 4, 15)), (dirt,), None, source_id="terrain.strata.subsoil")

    # 境界直上 (x=15, z=8) に木を左側タイルだけにクリップ生成し、右側タイルには描かない
    generate_tree(
        left,  # type: ignore[arg-type]
        Vec3(15, 4, 8),
        "oak",
        seed=1234,
        source_prefix="vegetation.tree.oak.15_8",
        clip_bounds=left_box,
    )

    right.set(Vec3(16, 14, 8), BlockState.of("minecraft:oak_leaves"), source_id="vegetation.tree.oak.other.leaves")
    right.set(Vec3(16, 25, 8), BlockState.of("minecraft:oak_log"), source_id="vegetation.tree.oak.other.trunk")
    spool = _write_two_tiles_spool(tmp_path / "severed_tree.spool", left, right)
    report = verify_tile_boundary_continuity(spool, tile_x=16, tile_z=16)

    assert not report.ok
    assert report.severed_trees >= 1
    assert any(i.kind == "SEVERED_TREE" for i in report.issues)


def test_boundary_trunk_without_crossing_canopy_is_natural(tmp_path):
    left = RegionVolume(AABB(Vec3(0, 0, 0), Vec3(15, 31, 15)))
    right = RegionVolume(AABB(Vec3(16, 0, 0), Vec3(31, 31, 15)))
    for y in range(5):
        left.set(Vec3(15, y, 8), BlockState.of("minecraft:oak_log"), source_id="vegetation.tree.oak.15_8.trunk")
    spool = _write_two_tiles_spool(tmp_path / "natural.spool", left, right)
    assert verify_tile_boundary_continuity(spool, tile_x=16, tile_z=16).ok


def test_boundary_checker_detects_partial_canopy_severance_with_same_tree_id(tmp_path: Path) -> None:
    """同一 tree_id が反対側境界の別高さ（根元）に存在しても、樹冠の部分欠落を SEVERED_TREE として検出すること。"""
    left_box = AABB(Vec3(0, 0, 0), Vec3(15, 31, 15))
    right_box = AABB(Vec3(16, 0, 0), Vec3(31, 31, 15))
    left = RegionVolume(left_box)
    right = RegionVolume(right_box)
    dirt = BlockState.parse("minecraft:dirt")
    leaves = BlockState.of("minecraft:oak_leaves", persistent="true")
    log = BlockState.of("minecraft:oak_log", axis="y")

    left.set_box(AABB(Vec3(0, 0, 0), Vec3(15, 4, 15)), (dirt,), None, source_id="terrain.strata.subsoil")
    right.set_box(AABB(Vec3(16, 0, 0), Vec3(31, 4, 15)), (dirt,), None, source_id="terrain.strata.subsoil")

    prefix = "vegetation.tree.oak.15_8"
    # 低い位置 (y=5..7) では境界両側 (x=15, x=16) に同一 tree_id の根元が存在する
    for y in range(5, 8):
        left.set(Vec3(15, y, 8), log, source_id=f"{prefix}.root")
        right.set(Vec3(16, y, 8), log, source_id=f"{prefix}.root")

    # 上部の樹冠 (y=14..18, z=6..10) は左タイル (x=14, x=15) だけ存在し、右タイル (x=16) で丸ごと欠落
    for y in range(14, 19):
        for z in range(6, 11):
            left.set(Vec3(14, y, z), leaves, source_id=f"{prefix}.leaves")
            left.set(Vec3(15, y, z), leaves, source_id=f"{prefix}.leaves")

    spool = _write_two_tiles_spool(tmp_path / "partial_severed_tree.spool", left, right)
    report = verify_tile_boundary_continuity(spool, tile_x=16, tile_z=16)

    assert not report.ok
    assert report.severed_trees >= 1
    assert any(i.kind == "SEVERED_TREE" for i in report.issues)
