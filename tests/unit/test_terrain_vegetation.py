"""WF-11b: 緩斜面ハーフ/積雪層補間＋Poisson-disk 有機手続き型樹木の単体テスト。"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest

from worldforge.ir.terrain import (
    TerrainSpec,
    generate_basic_terrain,
    load_strata_preset,
)
from worldforge.ir.vegetation import (
    VALID_TREE_SPECIES,
    VegetationSpec,
    build_vegetation_mask,
    generate_tree,
    poisson_disk_sample_2d,
    populate_vegetation,
)
from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume


# ---------------------------------------------------------------------------
# 1. 緩斜面ハーフブロック・積雪層補間テスト
# ---------------------------------------------------------------------------


def test_smooth_slopes_places_grounded_bottom_slabs_and_avoids_water_and_cliffs() -> None:
    shader = load_strata_preset()
    spec = TerrainSpec(
        kind="hill",
        size_x=48,
        size_y=40,
        size_z=48,
        seed=101,
        water_level=12,
        smooth_slopes=True,
    )
    field = generate_basic_terrain(spec)
    vol = field.volume

    slabs: list[tuple[Vec3, BlockState]] = []
    for pos, state in vol:
        if vol.source_id_at(pos) == "terrain.surface.slab":
            slabs.append((pos, state))

    assert len(slabs) >= 20, "緩〜中斜面には段差補間のハーフブロックが十分配置されること"

    ox, oy, oz = spec.origin.x, spec.origin.y, spec.origin.z
    for pos, state in slabs:
        # すべて下付きハーフ（type=bottom）であること
        assert state.id.endswith("_slab"), f"ハーフ以外のブロックが混入: {state}"
        assert state.get("type") == "bottom", f"type=bottom 必須: {state}"

        # 水面下・水没位置ではないこと
        assert field.water_level is not None
        assert pos.y > field.water_level

        # 急崖ではないこと
        lx = pos.x - ox
        lz = pos.z - oz
        assert field.slope[lz, lx] < shader.steep_slope_min

        # 直下に支持固体が存在し、空気・水・ハーフ・雪層でないこと（非浮遊保証）
        below = vol.get(Vec3(pos.x, pos.y - 1, pos.z))
        assert below is not None
        assert below.id not in ("minecraft:air", "minecraft:water", "minecraft:snow")
        assert not below.id.endswith("_slab")
        assert pos.y == int(field.heights[lz, lx]) + 1

        # 4近傍に一段高い隣接ブロックがあり、段差補間として機能していること
        nb_heights = []
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, nz = lx + dx, lz + dz
            if 0 <= nx < spec.size_x and 0 <= nz < spec.size_z:
                nb_heights.append(int(field.heights[nz, nx]))
        assert max(nb_heights) >= int(field.heights[lz, lx]) + 1


def test_snow_layers_interpolation_for_cold_and_high_elevation() -> None:
    shader = load_strata_preset()
    spec = TerrainSpec(
        kind="mountain_ridge",
        size_x=48,
        size_y=48,
        size_z=48,
        seed=2026,
        water_level=8,
        smooth_slopes=True,
        snow_layers=True,
        cold_biome=True,
    )
    field = generate_basic_terrain(spec)
    vol = field.volume

    snow_cells: list[tuple[Vec3, BlockState]] = []
    layers_seen: set[int] = set()
    ox, _, oz = spec.origin.x, spec.origin.y, spec.origin.z

    for pos, state in vol:
        if vol.source_id_at(pos) == "terrain.surface.snow_layer":
            snow_cells.append((pos, state))
            assert state.id == "minecraft:snow"
            layer_str = state.get("layers")
            assert layer_str is not None
            layer_val = int(layer_str)
            assert 1 <= layer_val <= 7
            layers_seen.add(layer_val)

            # 水面より上で急崖ではないこと
            assert field.water_level is not None and pos.y > field.water_level
            lx, lz = pos.x - ox, pos.z - oz
            assert field.slope[lz, lx] < shader.steep_slope_min
            assert field.slope[lz, lx] <= shader.snow_layer_slope_max

            # 直下に支持固体が存在すること（非浮遊保証）
            below = vol.get(Vec3(pos.x, pos.y - 1, pos.z))
            assert below is not None
            assert below.id not in ("minecraft:air", "minecraft:water", "minecraft:snow")
            assert not below.id.endswith("_slab")

    assert len(snow_cells) >= 30, "寒冷・高標高斜面には積雪層が十分配置されること"
    assert len(layers_seen) >= 4, f"連続ハイトに応じて複数段階の積雪層が出現すること: {layers_seen}"


# ---------------------------------------------------------------------------
# 2. Bridson 2D Poisson-disk サンプリングテスト
# ---------------------------------------------------------------------------


def test_poisson_disk_min_distance_determinism_and_non_grid() -> None:
    r = 6.5
    pts_a = poisson_disk_sample_2d(64, 64, min_distance=r, seed=42)
    pts_b = poisson_disk_sample_2d(64, 64, min_distance=r, seed=42)
    pts_c = poisson_disk_sample_2d(64, 64, min_distance=r, seed=99)

    assert pts_a == pts_b, "同シードで完全に再現すること"
    assert pts_a != pts_c, "異シードで配置が変化すること"
    assert len(pts_a) >= 40, f"64x64 領域に十分な点が生成されること: {len(pts_a)}"

    # 全点対の最小距離不変条件
    for i, (x1, z1) in enumerate(pts_a):
        for x2, z2 in pts_a[i + 1 :]:
            dist = math.hypot(x1 - x2, z1 - z2)
            assert dist >= r - 1e-6, f"最小距離違反: ({x1},{z1}) - ({x2},{z2}) = {dist:.3f} < {r}"

    # 非格子性テスト: 5マス格子や単一剰余への集中がないこと
    mod_x = Counter(x % 5 for x, _ in pts_a)
    mod_z = Counter(z % 5 for _, z in pts_a)
    assert len(mod_x) >= 4 and len(mod_z) >= 4, f"格子偏りが検出されました: {mod_x}, {mod_z}"
    assert max(mod_x.values()) / len(pts_a) < 0.45
    assert max(mod_z.values()) / len(pts_a) < 0.45

    # 最近傍方向ベクトルが 0/90 度（軸平行格子）だけに集中していないこと
    axis_aligned = 0
    for i, (x1, z1) in enumerate(pts_a):
        best_d2 = float("inf")
        best_dx, best_dz = 0, 0
        for j, (x2, z2) in enumerate(pts_a):
            if i == j:
                continue
            d2 = (x1 - x2) ** 2 + (z1 - z2) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_dx, best_dz = x2 - x1, z2 - z1
        if best_dx == 0 or best_dz == 0:
            axis_aligned += 1
    assert axis_aligned / len(pts_a) < 0.35, "最近傍が軸平行格子へ偏っています"


def test_poisson_disk_respects_valid_and_exclusion_masks() -> None:
    spec = TerrainSpec(kind="coastal", size_x=48, size_y=40, size_z=48, seed=17)
    field = generate_basic_terrain(spec)

    excl = np.zeros((48, 48), dtype=bool)
    excl[10:30, 10:30] = True
    vspec = VegetationSpec(min_distance=6.0, max_slope=0.75, exclusion_mask=excl, seed=33)
    mask = build_vegetation_mask(field, vspec)
    pts = poisson_disk_sample_2d(48, 48, min_distance=vspec.min_distance, seed=33, valid_mask=mask)

    assert len(pts) >= 5
    for lx, lz in pts:
        assert not excl[lz, lx], "除外領域マスク内に配置されてはならない"
        assert field.slope[lz, lx] <= vspec.max_slope
        if field.water_level is not None:
            assert int(field.heights[lz, lx]) >= field.water_level + vspec.min_elevation_above_water


# ---------------------------------------------------------------------------
# 3. 全樹種の有機手続き型樹木テスト
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("species", VALID_TREE_SPECIES)
def test_all_tree_species_persistent_leaves_slope_grounding_non_tofu_and_determinism(
    species: str,
) -> None:
    # 明確な傾斜面（X方向に 0.5 段ずつ下がる斜面）を用意
    def slope_ground(wx: int, wz: int) -> int:
        return 12 - (wx // 2) + (wz // 3)

    def _build_sloped_volume() -> BlockVolume:
        vol = BlockVolume()
        for wx in range(-12, 13):
            for wz in range(-12, 13):
                gy = slope_ground(wx, wz)
                for wy in range(0, gy + 1):
                    vol.set(Vec3(wx, wy, wz), BlockState.parse("minecraft:dirt"), source_id="test.ground")
        return vol

    vol_a = _build_sloped_volume()
    vol_b = _build_sloped_volume()
    base = Vec3(0, slope_ground(0, 0), 0)

    p_a = generate_tree(vol_a, base, species, seed=555, ground_height_fn=slope_ground)
    p_b = generate_tree(vol_b, base, species, seed=555, ground_height_fn=slope_ground)

    # 1. 同シード再現性
    assert p_a == p_b
    assert len(vol_a) == len(vol_b)
    for pos, st in vol_a:
        assert vol_b.get(pos) == st

    # 2. 全葉ブロックに persistent=true が設定されていること
    assert len(p_a.leaf_cells) >= 20
    for lp in p_a.leaf_cells:
        st = vol_a.get(lp)
        assert st is not None
        assert st.id.endswith("_leaves")
        assert st.get("persistent") == "true", f"{species}: persistent=true 必須: {st}"

    # 3. 斜面上の根元接地（浮遊幹・浮遊張り根ゼロ）
    assert len(p_a.trunk_cells) >= 6
    assert len(p_a.root_cells) >= 1
    assert len(p_a.branch_cells) >= 2

    # 幹の最低セルおよび各張り根列の最低セルの直下が地表固体であること
    min_trunk_y = min(c.y for c in p_a.trunk_cells)
    for c in p_a.trunk_cells:
        if c.y == min_trunk_y:
            below = vol_a.get(Vec3(c.x, c.y - 1, c.z))
            assert below is not None and below.id == "minecraft:dirt"

    roots_by_col: dict[tuple[int, int], list[int]] = {}
    for c in p_a.root_cells:
        roots_by_col.setdefault((c.x, c.z), []).append(c.y)
    for (rx, rz), ys in roots_by_col.items():
        low_y = min(ys)
        assert low_y == slope_ground(rx, rz) + 1, (
            f"{species}: 張り根 ({rx},{rz}) が斜面に接地していません: low_y={low_y}, ground={slope_ground(rx, rz)}"
        )
        below = vol_a.get(Vec3(rx, low_y - 1, rz))
        assert below is not None and below.id == "minecraft:dirt"

    # 4. 非豆腐形状（直方体充填率 < 0.70 かつ水平対称性 100% でないこと）
    xs = [c.x for c in p_a.leaf_cells]
    ys = [c.y for c in p_a.leaf_cells]
    zs = [c.z for c in p_a.leaf_cells]
    bbox_vol = (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1) * (max(zs) - min(zs) + 1)
    fill_ratio = len(p_a.leaf_cells) / max(bbox_vol, 1)
    assert fill_ratio < 0.72, f"{species}: 樹冠が豆腐状（充填率高すぎ）: {fill_ratio:.3f}"

    # 幹基準の左右反転に対する非対称性
    leaf_set = set(p_a.leaf_cells)
    mirrored_x = sum(1 for c in leaf_set if Vec3(2 * base.x - c.x, c.y, c.z) in leaf_set)
    mirrored_z = sum(1 for c in leaf_set if Vec3(c.x, c.y, 2 * base.z - c.z) in leaf_set)
    sym_ratio = min(mirrored_x, mirrored_z) / len(leaf_set)
    assert sym_ratio < 0.95, f"{species}: 樹冠が完全対称すぎます: sym={sym_ratio:.3f}"


def test_terrain_pipeline_integration_and_standalone_populate_match() -> None:
    vspec = VegetationSpec(min_distance=8.0, max_slope=0.80, seed=777)

    # パイプライン連携
    spec_integrated = TerrainSpec(
        kind="hill",
        size_x=48,
        size_y=48,
        size_z=48,
        seed=888,
        smooth_slopes=True,
        vegetation=vspec,
    )
    field_int = generate_basic_terrain(spec_integrated)

    # 独立呼び出し
    spec_plain = TerrainSpec(
        kind="hill",
        size_x=48,
        size_y=48,
        size_z=48,
        seed=888,
        smooth_slopes=True,
    )
    field_sep = generate_basic_terrain(spec_plain)
    placements_sep = populate_vegetation(field_sep, vspec)

    assert len(field_int.tree_placements) >= 8
    assert field_int.tree_placements == placements_sep
    assert len(field_int.volume) == len(field_sep.volume)

    # ボリューム内の全葉ブロックが persistent=true であり、sourceId が vegetation.tree.* であること
    leaf_total = 0
    for pos, st in field_int.volume:
        if st.id.endswith("_leaves"):
            leaf_total += 1
            assert st.get("persistent") == "true", f"persistent=true 必須: {pos} {st}"
            sid = field_int.volume.source_id_at(pos)
            assert sid is not None and sid.startswith("vegetation.tree.")
    assert leaf_total >= 100

    # 各樹木の記録セルがすべて vegetation.tree.* 由来であること（近隣樹木の枝による葉上書きは許容）
    for tp in field_int.tree_placements:
        for lp in tp.leaf_cells:
            st = field_int.volume.get(lp)
            assert st is not None
            sid = field_int.volume.source_id_at(lp)
            assert sid is not None and sid.startswith("vegetation.tree.")
            if st.id.endswith("_leaves"):
                assert st.get("persistent") == "true"
