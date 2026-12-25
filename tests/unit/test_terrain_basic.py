"""WF-11a: 基本ハイトフィールド地形＋傾斜・高度連動地層シェーダの単体テスト。"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from worldforge.ir.terrain import (
    VALID_TERRAIN_KINDS,
    StrataShaderConfig,
    TerrainSpec,
    fbm_2d,
    fbm_3d,
    generate_basic_terrain,
    load_strata_preset,
)
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.render.scene import export_scene
from worldforge.storage import (
    DEFAULT_DATA_VERSION,
    export_litematic,
    export_schem,
    read_schematic,
)


def test_default_preset_loads_and_rejects_forbidden_blocks(tmp_path: Path) -> None:
    shader = load_strata_preset()
    assert isinstance(shader, StrataShaderConfig)
    assert 6.0 <= shader.wavelength <= 14.0
    assert len(shader.cliff_bands) >= 2

    # 危険ブロック (infested_*) を含むプリセットは拒否される
    bad_path = tmp_path / "bad_shader.json"
    default_path = Path(__file__).resolve().parents[2] / "data" / "shaders" / "terrain_default.json"
    raw = json.loads(default_path.read_text(encoding="utf-8"))
    raw["materials"]["cliff_bands"][0][0][0] = "minecraft:infested_stone"
    bad_path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(WorldForgeError, match="使用禁止"):
        load_strata_preset(bad_path)


def test_noise_and_terrain_determinism_and_seed_variation() -> None:
    xs = np.arange(16, dtype=np.float32)
    gx, gz = np.meshgrid(xs, xs)
    assert np.array_equal(fbm_2d(gx, gz, seed=42), fbm_2d(gx, gz, seed=42))
    assert not np.array_equal(fbm_2d(gx, gz, seed=42), fbm_2d(gx, gz, seed=99))

    y3, z3, x3 = np.meshgrid(xs[:8], xs[:8], xs[:8], indexing="ij")
    assert np.array_equal(fbm_3d(x3, y3, z3, seed=7), fbm_3d(x3, y3, z3, seed=7))
    assert not np.array_equal(fbm_3d(x3, y3, z3, seed=7), fbm_3d(x3, y3, z3, seed=8))

    spec_a = TerrainSpec(kind="mountain_ridge", size_x=32, size_y=40, size_z=32, seed=12345)
    spec_b = TerrainSpec(kind="mountain_ridge", size_x=32, size_y=40, size_z=32, seed=12345)
    spec_c = TerrainSpec(kind="mountain_ridge", size_x=32, size_y=40, size_z=32, seed=54321)

    t1 = generate_basic_terrain(spec_a)
    t2 = generate_basic_terrain(spec_b)
    t3 = generate_basic_terrain(spec_c)

    assert np.array_equal(t1.heights, t2.heights)
    assert np.array_equal(t1.slope, t2.slope)
    assert t1.water_level == t2.water_level
    assert len(t1.volume) == len(t2.volume)
    for pos, state in t1.volume:
        assert t2.volume.get(pos) == state
        assert t2.volume.source_id_at(pos) == t1.volume.source_id_at(pos)

    assert not np.array_equal(t1.heights, t3.heights)


@pytest.mark.parametrize("kind", VALID_TERRAIN_KINDS)
def test_all_terrain_kinds_grounded_with_immutable_source_ids(kind: str) -> None:
    origin = Vec3(10, -4, -12)
    spec = TerrainSpec(kind=kind, size_x=28, size_y=36, size_z=28, origin=origin, seed=77)
    field = generate_basic_terrain(spec)

    assert field.heights.shape == (28, 28)
    assert field.heights.dtype == np.int32
    assert field.slope.shape == (28, 28)
    assert field.slope.dtype == np.float32

    vol = field.volume
    assert len(vol) > 0

    # 全セルに不変 sourceId が付与され、危険・異世界ブロックが0件であること
    forbidden = ("infested_", "netherrack", "end_stone", "blackstone", "command_block")
    for pos, state in vol:
        sid = vol.source_id_at(pos)
        assert sid is not None and sid.startswith("terrain.")
        assert not any(tok in state.id for tok in forbidden)

    # 全 (x, z) 列で最下層 bedrock から heights[z, x] まで垂直に穴なく接地していること
    for lz in range(spec.size_z):
        for lx in range(spec.size_x):
            wx = origin.x + lx
            wz = origin.z + lz
            top_y = int(field.heights[lz, lx])
            assert vol.get(Vec3(wx, origin.y, wz)).id == "minecraft:bedrock"
            assert vol.source_id_at(Vec3(wx, origin.y, wz)) == "terrain.bedrock"
            for wy in range(origin.y, top_y + 1):
                st = vol.get(Vec3(wx, wy, wz))
                assert st is not None and st.id != "minecraft:air"
                assert st.id != "minecraft:water"
            if field.water_level is not None and top_y < field.water_level:
                for wy in range(top_y + 1, field.water_level + 1):
                    st = vol.get(Vec3(wx, wy, wz))
                    assert st is not None and st.id == "minecraft:water"
                    assert vol.source_id_at(Vec3(wx, wy, wz)) == "terrain.water"
                above_y = field.water_level + 1
            else:
                above_y = top_y + 1
            if above_y < origin.y + spec.size_y:
                assert vol.get(Vec3(wx, above_y, wz)) is None

    if kind in ("valley", "coastal"):
        assert field.water_level is not None
        assert any(state.id == "minecraft:water" for _, state in vol)


def test_mountain_ridge_cliff_multi_material_cluster_and_spatial_autocorrelation() -> None:
    spec = TerrainSpec(kind="mountain_ridge", size_x=48, size_y=48, size_z=48, seed=2026)
    field = generate_basic_terrain(spec)
    vol = field.volume

    cliff_cells: dict[Vec3, str] = {}
    for pos, state in vol:
        if vol.source_id_at(pos) == "terrain.strata.cliff":
            cliff_cells[pos] = state.id

    assert len(cliff_cells) >= 100, "mountain_ridge には十分な急崖セルが生成されること"

    counts = Counter(cliff_cells.values())
    total = sum(counts.values())
    dominant_ratio = counts.most_common(1)[0][1] / total
    assert dominant_ratio < 0.85, f"単一ブロック比率が高すぎます: {counts}"
    assert len(counts) >= 3, f"複数岩材のクラスタ混色が必要です: {counts}"

    # 隣接する急崖セル対の一致率（空間自己相関）が独立ゴマ塩ランダム期待値より高いこと
    same_pairs = 0
    total_pairs = 0
    neighbors = (Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1))
    for pos, mat in cliff_cells.items():
        for d in neighbors:
            nb = pos + d
            nb_mat = cliff_cells.get(nb)
            if nb_mat is not None:
                total_pairs += 1
                if nb_mat == mat:
                    same_pairs += 1

    assert total_pairs >= 50
    observed_match_rate = same_pairs / total_pairs
    # 独立ランダム配置（ゴマ塩）の期待隣接一致率 sum(p_i^2)
    salt_and_pepper_expected = sum((c / total) ** 2 for c in counts.values())
    assert observed_match_rate > salt_and_pepper_expected + 0.15, (
        f"空間クラスタ自己相関が不足しています: observed={observed_match_rate:.3f}, "
        f"random_expected={salt_and_pepper_expected:.3f}"
    )


def test_terrain_roundtrip_schem_litematic_and_scene(tmp_path: Path) -> None:
    spec = TerrainSpec(kind="coastal", size_x=24, size_y=28, size_z=24, seed=314)
    field = generate_basic_terrain(spec)
    vol = field.volume

    schem_path = tmp_path / "coastal.schem"
    lite_path = tmp_path / "coastal.litematic"
    export_schem(vol, schem_path, origin=spec.origin)
    export_litematic(vol, lite_path, name="WF11aCoastal", author="WorldForgeTest", origin=spec.origin)

    imp_s = read_schematic(schem_path, strict=True)
    imp_l = read_schematic(lite_path, strict=True)

    assert imp_s.data_version == DEFAULT_DATA_VERSION == 5139
    assert imp_l.data_version == DEFAULT_DATA_VERSION == 5139
    assert len(imp_s.volume) == len(vol)
    assert len(imp_l.volume) == len(vol)

    bounds = vol.bounds()
    assert bounds is not None
    for pos, state in vol:
        rel = pos - bounds.min
        assert imp_s.volume.get(rel) == state
        assert imp_l.volume.get(rel) == state

    raw_scene = export_scene(vol)
    scene = json.loads(gzip.decompress(raw_scene))
    assert scene["minecraftVersion"] == "26.4.1"
    assert scene["size"] == bounds.size.to_list()
    exported_sources = {entry["sourceId"] for entry in scene["sources"]}
    assert "terrain.bedrock" in exported_sources
    assert "terrain.water" in exported_sources
    assert len(scene["chunks"]) >= 1
