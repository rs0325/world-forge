"""Milestone 1 Issue #59 単体テスト:
3D Void-and-Cluster Blue Noise ランク場・マイクロ平滑化・異方性スケール・湿潤独立クラスタ・全プリセット移行。
"""

from __future__ import annotations

import ast
from dataclasses import replace
import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest

import worldforge.ir as wf_ir
from worldforge.ir.blue_noise import (
    BLUE_NOISE_3D_RANK_16,
    BLUE_NOISE_3D_SEED,
    BLUE_NOISE_3D_SIGMA,
    BLUE_NOISE_3D_SIZE,
    generate_void_and_cluster_3d_ranks,
    sample_blue_noise_spatial_gaussian,
)
from worldforge.ir.palette_resolver import PaletteIntent, resolve_material_palette
from worldforge.ir.shaders import (
    MaterialLayerRule,
    MaterialShader,
    apply_material_shader,
    load_building_shader_preset,
)
from worldforge.ir.texturing_types import TexturingParams
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import CellAttributes, RegionVolume


def _adjacency_rates(grid: np.ndarray) -> tuple[float, float, float]:
    """2D 配列の全体・X方向・Y方向の隣接一致率 ``(overall, corr_x, corr_y)`` を返す。"""
    same_x = grid[:, :-1] == grid[:, 1:]
    same_y = grid[:-1, :] == grid[1:, :]
    overall = float((np.sum(same_x) + np.sum(same_y)) / (same_x.size + same_y.size))
    return overall, float(np.mean(same_x)), float(np.mean(same_y))


def _make_wall(width: int, height: int, *, block_id: str = "minecraft:stone_bricks") -> RegionVolume:
    vol = RegionVolume(AABB(Vec3(0, 0, 0), Vec3(width - 1, height - 1, 2)))
    st = BlockState.of(block_id)
    for y in range(height):
        for x in range(width):
            vol.set(
                Vec3(x, y, 1),
                st,
                CellAttributes(role="wall", face="south"),
                source_id=f"w.{x}.{y}",
            )
    return vol


def _apply_binary_wall(
    width: int,
    height: int,
    *,
    tex: TexturingParams,
    seed: int = 42,
) -> np.ndarray:
    vol = _make_wall(width, height)
    shader = MaterialShader(
        name="bn_test",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.65),
                    ("minecraft:andesite", 0.35),
                ),
                texturing=tex,
            ),
        ),
    )
    apply_material_shader(vol, shader, seed=seed)
    return np.array(
        [
            [1 if vol.get(Vec3(x, y, 1)).id == "minecraft:andesite" else 0 for x in range(width)]  # type: ignore[union-attr]
            for y in range(height)
        ],
        dtype=np.int32,
    )


# ---------------------------------------------------------------------------
# 1. 8 KiB 全単射ランク表・純 NumPy 決定論的生成一致・scipy 非依存
# ---------------------------------------------------------------------------


def test_blue_noise_rank_table_bijective_8kib_deterministic_and_no_scipy() -> None:
    assert wf_ir.BLUE_NOISE_3D_RANK_16 is BLUE_NOISE_3D_RANK_16
    assert wf_ir.generate_void_and_cluster_3d_ranks is generate_void_and_cluster_3d_ranks
    assert wf_ir.sample_blue_noise_spatial_gaussian is sample_blue_noise_spatial_gaussian

    assert BLUE_NOISE_3D_RANK_16.shape == (16, 16, 16)
    assert BLUE_NOISE_3D_RANK_16.dtype == np.uint16
    assert BLUE_NOISE_3D_RANK_16.nbytes == 8192
    assert BLUE_NOISE_3D_RANK_16.flags.writeable is False

    flat = BLUE_NOISE_3D_RANK_16.ravel()
    assert int(flat.min()) == 0
    assert int(flat.max()) == 4095
    assert np.unique(flat).size == 4096

    regenerated = generate_void_and_cluster_3d_ranks(
        size=BLUE_NOISE_3D_SIZE,
        sigma=BLUE_NOISE_3D_SIGMA,
        seed=BLUE_NOISE_3D_SEED,
    )
    assert regenerated.dtype == np.uint16
    assert np.array_equal(regenerated, BLUE_NOISE_3D_RANK_16)

    # blue_noise.py が scipy に一切依存していないことを AST レベルで保証
    bn_path = Path(__file__).resolve().parents[2] / "python" / "worldforge" / "ir" / "blue_noise.py"
    tree = ast.parse(bn_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "scipy" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "scipy"


# ---------------------------------------------------------------------------
# 2. c=0.0 低分散・近傍反発・16 マス周期非反復
# ---------------------------------------------------------------------------


def test_blue_noise_c0_low_variance_repulsion_and_non_periodic() -> None:
    # 原ランク表の標準正規場自体が負の最近傍相関（近傍反発）を持つこと
    from worldforge.ir.blue_noise import _Z0_TABLE, _torus_neighbor_correlations

    rho1, rho2, _ = _torus_neighbor_correlations(_Z0_TABLE)
    assert rho1 < -0.04, f"3D Blue Noise テーブルは負の最近傍相関を持つべき: rho1={rho1:.4f}"
    assert rho2 < -0.04, f"3D Blue Noise テーブルは負の対角近傍相関を持つべき: rho2={rho2:.4f}"

    # 3D 4x4x4 窓での局所密度標準偏差がホワイトノイズ理論値より有意に低いこと
    wy3 = np.arange(16, dtype=np.int64)[:, None, None]
    wz3 = np.arange(16, dtype=np.int64)[None, :, None]
    wx3 = np.arange(16, dtype=np.int64)[None, None, :]
    z3 = sample_blue_noise_spatial_gaussian(
        wx3, wy3, wz3, cluster_strength=0.0, cluster_size=4.0, seed=42
    )
    g3 = (z3 >= np.quantile(z3, 0.65)).astype(np.float64)
    w3_std = float(
        np.lib.stride_tricks.sliding_window_view(g3, (4, 4, 4)).mean(axis=(3, 4, 5)).std()
    )
    white_3d_theory = float(np.sqrt(0.35 * 0.65 / 64.0))
    assert w3_std < white_3d_theory * 0.85, (
        f"3D c=0.0 はホワイトノイズより有意に低分散であるべき: c0={w3_std:.4f}, white={white_3d_theory:.4f}"
    )

    # 2D 壁面の複数シード平均 5x5 窓標準偏差もホワイトノイズ理論値を下回ること
    stds_2d: list[float] = []
    grid_c0: np.ndarray | None = None
    for s in (1, 7, 13, 29, 42, 77, 101, 202):
        g = _apply_binary_wall(
            48,
            24,
            tex=TexturingParams(mix_intensity=0.35, cluster_strength=0.0, cluster_size=4.0),
            seed=s,
        )
        if grid_c0 is None:
            grid_c0 = g
        w5 = np.lib.stride_tricks.sliding_window_view(g.astype(np.float64), (5, 5)).mean(
            axis=(2, 3)
        )
        stds_2d.append(float(w5.std()))
    white_2d_theory = float(np.sqrt(0.35 * 0.65 / 25.0))
    assert float(np.mean(stds_2d)) < white_2d_theory, (
        f"2D c=0.0 平均局所分散がホワイトノイズ未満であるべき: mean={np.mean(stds_2d):.4f}, white={white_2d_theory:.4f}"
    )

    # 16 マス周期非反復（共変位相ワープにより 16 マスシフトで一致しない）
    assert grid_c0 is not None
    shift16_match = float(np.mean(grid_c0[:, :-16] == grid_c0[:, 16:]))
    assert shift16_match < 0.75, f"16 マス周期反復が残存しています: {shift16_match:.3f}"


# ---------------------------------------------------------------------------
# 3. c=0.30, size=4.0 マイクロパッチ形成 & c ∈ [0, 1] 自己相関厳密単調増加
# ---------------------------------------------------------------------------


def test_micro_patch_formation_and_monotonic_autocorrelation() -> None:
    c_values = (0.0, 0.20, 0.35, 0.65, 1.0)
    corrs: list[float] = []
    for c_val in c_values:
        grid = _apply_binary_wall(
            44,
            22,
            tex=TexturingParams(mix_intensity=0.35, cluster_strength=c_val, cluster_size=8.0),
            seed=101,
        )
        overall, _, _ = _adjacency_rates(grid)
        corrs.append(overall)

    for i in range(len(corrs) - 1):
        assert corrs[i] < corrs[i + 1], (
            f"c の増加に対して自己相関が厳密単調増加すべき: c={c_values}, corrs={corrs}"
        )
    assert corrs[-1] - corrs[0] >= 0.25, (
        f"corr(1.0) - corr(0.0) >= 0.25 を満たす必要があります: diff={corrs[-1] - corrs[0]:.4f}"
    )

    # 既定マイクロパッチ (c=0.30, size=4.0) の品質検証
    grid_mp = _apply_binary_wall(
        48,
        24,
        tex=TexturingParams(mix_intensity=0.35, cluster_strength=0.30, cluster_size=4.0),
        seed=42,
    )
    mp_corr, _, _ = _adjacency_rates(grid_mp)
    rng = np.random.default_rng(12345)
    flat = grid_mp.ravel().copy()
    rng.shuffle(flat)
    white_corr, _, _ = _adjacency_rates(flat.reshape(grid_mp.shape))
    assert mp_corr - white_corr >= 0.06, f"マイクロパッチ相関不足: mp={mp_corr:.3f}, white={white_corr:.3f}"

    w5_mp = np.lib.stride_tricks.sliding_window_view(grid_mp.astype(np.float64), (5, 5)).mean(
        axis=(2, 3)
    )
    assert float(w5_mp.std()) <= 0.16, f"過大ブロブ発生: std5={w5_mp.std():.3f}"

    # c >= 1.0 かつ cluster_size <= 1.0 は cluster_size < 1.0 および任意の anisotropy でも厳密ゼロ定数場
    wy = np.arange(6, dtype=np.int64)[:, None, None]
    wz = np.zeros((1, 1, 1), dtype=np.int64)
    wx = np.arange(8, dtype=np.int64)[None, None, :]
    for length, aniso in (
        (1.0, (1.0, 1.0, 1.0)),
        (0.8, (1.0, 1.0, 1.0)),
        (1.0, (2.0, 1.0, 1.0)),
        (0.5, (1.5, 0.85, 1.5)),
    ):
        z_const = sample_blue_noise_spatial_gaussian(
            wx, wy, wz, cluster_strength=1.0, cluster_size=length, seed=42, anisotropy=aniso
        )
        assert np.all(z_const == 0.0), f"定数ゼロ場違反: L={length}, aniso={aniso}"


def test_trilinear_variance_compensation_exact_at_cell_center_and_exact_cache_key() -> None:
    from worldforge.ir.blue_noise import _get_blended_table

    # c=0.0 (alpha=0.0) の補間中心 (0.5, 0.5, 0.5) での分散補償が厳密に分散 1.0 を回復すること
    z_tbl, r1_0, r1_1, r1_2, r2_01, r2_02, r2_12, r3 = _get_blended_table(0.0)
    idx = np.arange(16, dtype=np.int64)
    i0, i1, i2 = np.meshgrid(idx, idx, idx, indexing="ij")
    j0 = (i0 + 1) & 15
    j1 = (i1 + 1) & 15
    j2 = (i2 + 1) & 15
    z_center = 0.125 * (
        z_tbl[i0, i1, i2]
        + z_tbl[i0, i1, j2]
        + z_tbl[i0, j1, i2]
        + z_tbl[i0, j1, j2]
        + z_tbl[j0, i1, i2]
        + z_tbl[j0, i1, j2]
        + z_tbl[j0, j1, i2]
        + z_tbl[j0, j1, j2]
    )
    # f = (0.5, 0.5, 0.5) では s = 0.5, p = 0.5
    v_tri = (
        0.125
        + 0.125 * (r1_0 + r1_1 + r1_2)
        + 0.125 * (r2_01 + r2_02 + r2_12)
        + 0.125 * r3
    )
    assert 0.0 < v_tri < 0.15
    z_comp = z_center / np.sqrt(max(1e-6, v_tri))
    assert float(np.var(z_comp)) == pytest.approx(1.0, abs=1e-9)

    # キャッシュキーが丸め衝突を起こさないこと
    t_a = _get_blended_table(0.5)[0]
    t_b = _get_blended_table(0.5 + 1e-10)[0]
    assert t_a is not t_b
    assert not np.array_equal(t_a, t_b)


# ---------------------------------------------------------------------------
# 4. anisotropy による軸方向相関伸長とバリデーション
# ---------------------------------------------------------------------------


def test_anisotropy_directional_correlation_and_validation() -> None:
    grid_horiz = _apply_binary_wall(
        48,
        24,
        tex=TexturingParams(
            mix_intensity=0.35,
            cluster_strength=0.30,
            cluster_size=4.0,
            anisotropy=(1.8, 0.75, 1.8),
        ),
        seed=42,
    )
    _, hx, hy = _adjacency_rates(grid_horiz)
    assert hx > hy + 0.08, f"水平異方性で corr_x > corr_y であるべき: hx={hx:.3f}, hy={hy:.3f}"

    grid_vert = _apply_binary_wall(
        48,
        24,
        tex=TexturingParams(
            mix_intensity=0.35,
            cluster_strength=0.30,
            cluster_size=4.0,
            anisotropy=(0.75, 1.8, 0.75),
        ),
        seed=42,
    )
    _, vx, vy = _adjacency_rates(grid_vert)
    assert vy > vx + 0.08, f"垂直異方性で corr_y > corr_x であるべき: vx={vx:.3f}, vy={vy:.3f}"

    # バリデーション（bool・明示 None・非正・非有限・長さ不正をすべて拒否）
    with pytest.raises(ValueError, match="anisotropy"):
        TexturingParams(anisotropy=(0.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="anisotropy"):
        TexturingParams(anisotropy=(1.0, -0.5, 1.0))
    with pytest.raises(ValueError, match="anisotropy"):
        TexturingParams(anisotropy=(float("nan"), 1.0, 1.0))
    with pytest.raises(ValueError, match="bool"):
        TexturingParams(anisotropy=(True, 1.0, 1.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="None"):
        TexturingParams(anisotropy=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="anisotropy"):
        TexturingParams.from_dict({"anisotropy": [1.0, 1.0]})
    with pytest.raises(ValueError, match="None"):
        TexturingParams.from_dict({"anisotropy": None})
    with pytest.raises(ValueError, match="bool"):
        TexturingParams.from_dict({"anisotropy": [True, 1.0, 1.0]})

    # to_dict / from_dict 往復
    p = TexturingParams(anisotropy=(1.5, 0.85, 1.5))
    d = p.to_dict()
    assert d["anisotropy"] == [1.5, 0.85, 1.5]
    assert TexturingParams.from_dict(d) == p
    assert "anisotropy" not in TexturingParams().to_dict()

    # with_auto_cluster_strength 後の無関係 replace では未明示を維持し、cluster_strength 変更時のみ明示昇格
    p_auto = TexturingParams().with_auto_cluster_strength(0.20)
    assert p_auto.cluster_strength == pytest.approx(0.20)
    assert p_auto.cluster_strength_explicit is False

    p_auto_size = replace(p_auto, cluster_size=5.0)
    assert p_auto_size.cluster_strength == pytest.approx(0.20)
    assert p_auto_size.cluster_size == pytest.approx(5.0)
    assert p_auto_size.cluster_strength_explicit is False

    p_auto_promoted = replace(p_auto, cluster_strength=0.90)
    assert p_auto_promoted.cluster_strength == pytest.approx(0.90)
    assert p_auto_promoted.cluster_strength_explicit is True

    p_auto_promoted_default = replace(p_auto, cluster_strength=0.30)
    assert p_auto_promoted_default.cluster_strength == pytest.approx(0.30)
    assert p_auto_promoted_default.cluster_strength_explicit is True

    # to_dict -> from_dict: 自動クランプ値は辞書へ保持され、未明示既定値は省略されて未明示のまま往復
    d_auto = p_auto.to_dict()
    assert d_auto["clusterStrength"] == pytest.approx(0.20)
    assert TexturingParams.from_dict(d_auto).cluster_strength == pytest.approx(0.20)
    d_def = TexturingParams().to_dict()
    assert "clusterStrength" not in d_def
    assert TexturingParams.from_dict(d_def).cluster_strength_explicit is False


# ---------------------------------------------------------------------------
# 5. damp_layers 独立有機クラスタ維持
# ---------------------------------------------------------------------------


def test_damp_layers_maintain_organic_clusters_independently_of_micro_patch() -> None:
    bounds = AABB(Vec3(0, 0, 0), Vec3(47, 15, 2))
    vol = RegionVolume(bounds)
    for y in range(16):
        for x in range(48):
            vol.set(
                Vec3(x, y, 1),
                BlockState.of("minecraft:cobblestone"),
                CellAttributes(role="wall", face="south"),
            )

    # 通常層は c=0.25 のマイクロパッチだが、damp_layers は c_damp >= 0.70, L_damp >= 7.0 で有機塊を保つ
    shader = MaterialShader(
        name="damp_organic_test",
        rules=(
            MaterialLayerRule(
                name="damp_wall",
                target_blocks=("minecraft:cobblestone",),
                base_layers=(("minecraft:cobblestone", 1.0),),
                damp_layers=(
                    ("minecraft:mossy_cobblestone", 0.80),
                    ("minecraft:cobblestone", 0.20),
                ),
                ground_damp_weight=0.85,
                ground_damp_height=16,
                texturing=TexturingParams(cluster_strength=0.25, cluster_size=3.5),
            ),
        ),
    )
    apply_material_shader(vol, shader, seed=42, ground_height=0)
    moss_grid = np.array(
        [
            [1 if vol.get(Vec3(x, y, 1)).id == "minecraft:mossy_cobblestone" else 0 for x in range(48)]  # type: ignore[union-attr]
            for y in range(16)
        ],
        dtype=np.int32,
    )
    moss_rate = float(moss_grid.mean())
    assert 0.25 <= moss_rate <= 0.60
    moss_corr, _, _ = _adjacency_rates(moss_grid)

    rng = np.random.default_rng(55)
    flat = moss_grid.ravel().copy()
    rng.shuffle(flat)
    white_corr, _, _ = _adjacency_rates(flat.reshape(moss_grid.shape))
    assert moss_corr - white_corr >= 0.20, (
        f"damp_layers 苔塊の自己相関が低すぎます: moss={moss_corr:.3f}, white={white_corr:.3f}"
    )

    # 同一ルール内に通常変化層（マイクロパッチ c=0.30）と damp_layers（独立クラスタ c_damp>=0.70）が混在
    bounds_mix = AABB(Vec3(0, 0, 0), Vec3(47, 23, 2))
    vol_mix = RegionVolume(bounds_mix)
    for y in range(24):
        for x in range(48):
            vol_mix.set(
                Vec3(x, y, 1),
                BlockState.of("minecraft:stone_bricks"),
                CellAttributes(role="wall", face="south"),
            )
    shader_mix = MaterialShader(
        name="mixed_normal_and_damp",
        rules=(
            MaterialLayerRule(
                name="mixed_wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.55),
                    ("minecraft:cracked_stone_bricks", 0.45),
                ),
                damp_layers=(("minecraft:mossy_stone_bricks", 1.0),),
                ground_damp_weight=0.90,
                ground_damp_height=10,
                texturing=TexturingParams(cluster_strength=0.30, cluster_size=4.0),
            ),
        ),
    )
    apply_material_shader(vol_mix, shader_mix, seed=42, ground_height=0)

    # 上部乾燥帯 (y=12..23): 通常変化層が過大ブロブなしでマイクロパッチ分散していること
    dry_grid = np.array(
        [
            [
                1 if vol_mix.get(Vec3(x, y, 1)).id == "minecraft:cracked_stone_bricks" else 0  # type: ignore[union-attr]
                for x in range(48)
            ]
            for y in range(12, 24)
        ],
        dtype=np.int32,
    )
    dry_moss = sum(
        1
        for y in range(12, 24)
        for x in range(48)
        if vol_mix.get(Vec3(x, y, 1)).id == "minecraft:mossy_stone_bricks"  # type: ignore[union-attr]
    )
    assert dry_moss == 0
    w5_dry = np.lib.stride_tricks.sliding_window_view(dry_grid.astype(np.float64), (5, 5)).mean(
        axis=(2, 3)
    )
    assert float(w5_dry.std()) <= 0.16, f"通常変化層が過大ブロブ化しています: std5={w5_dry.std():.3f}"

    # 下部湿潤帯 (y=0..9): 苔がホワイトノイズを有意に上回る有機塊を形成すること
    damp_moss_grid = np.array(
        [
            [
                1 if vol_mix.get(Vec3(x, y, 1)).id == "minecraft:mossy_stone_bricks" else 0  # type: ignore[union-attr]
                for x in range(48)
            ]
            for y in range(0, 10)
        ],
        dtype=np.int32,
    )
    assert float(damp_moss_grid.mean()) >= 0.15
    damp_moss_corr, _, _ = _adjacency_rates(damp_moss_grid)
    rng_m = np.random.default_rng(99)
    flat_m = damp_moss_grid.ravel().copy()
    rng_m.shuffle(flat_m)
    damp_white_corr, _, _ = _adjacency_rates(flat_m.reshape(damp_moss_grid.shape))
    assert damp_moss_corr - damp_white_corr >= 0.10, (
        f"混在ルール内の damp_layers 苔塊相関不足: moss={damp_moss_corr:.3f}, white={damp_white_corr:.3f}"
    )


# ---------------------------------------------------------------------------
# 6. 全内蔵プリセット移行 & authoring_ir.schema.json & PaletteIntent 既定化
# ---------------------------------------------------------------------------


def test_all_building_presets_migrated_and_schema_valid() -> None:
    expected_specs: dict[str, dict[str, tuple[float, float, tuple[float, float, float]]]] = {
        "medieval_stone": {
            "stone_brick_masonry": (0.30, 4.0, (1.5, 0.85, 1.5)),
            "rough_stone_masonry": (0.32, 4.0, (1.2, 1.0, 1.2)),
        },
        "timber_cottage": {
            "timber_planks": (0.28, 4.0, (1.8, 0.8, 1.8)),
            "timber_foundation_brick": (0.30, 4.0, (1.5, 0.85, 1.5)),
            "timber_foundation_rough": (0.32, 4.0, (1.0, 1.0, 1.0)),
        },
        "japanese_plaster_cedar": {
            "shikkui_plaster": (0.22, 3.5, (1.0, 1.0, 1.0)),
            "cedar_woodwork": (0.28, 4.0, (1.8, 0.8, 1.8)),
        },
        "ancient_castle_weathering": {
            "castle_stone_brick_wall": (0.34, 4.5, (1.5, 0.85, 1.5)),
            "castle_deepslate_brick_wall": (0.34, 4.5, (1.5, 0.85, 1.5)),
            "castle_rough_foundation": (0.35, 4.5, (1.0, 1.0, 1.0)),
        },
    }

    for preset_name, rules_expected in expected_specs.items():
        shader, _ = load_building_shader_preset(preset_name)
        rules_by_name = {r.name: r for r in shader.rules}
        assert set(rules_by_name.keys()) == set(rules_expected.keys())
        for rname, (cs, cz, aniso) in rules_expected.items():
            tex = rules_by_name[rname].texturing
            assert tex is not None, f"{preset_name}.{rname} に texturing が未設定"
            assert tex.cluster_strength == pytest.approx(cs)
            assert tex.cluster_size == pytest.approx(cz)
            assert tex.anisotropy == pytest.approx(aniso)

    copper_shader, _ = load_building_shader_preset("copper_roof")
    assert all(r.copper_oxidation is not None and r.texturing is None for r in copper_shader.rules)

    # authoring_ir.schema.json 検証
    schema_path = (
        Path(__file__).resolve().parents[2] / "data" / "schemas" / "authoring_ir.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    tp_props = schema["$defs"]["TexturingParams"]["properties"]
    assert tp_props["clusterStrength"]["default"] == 0.30
    assert tp_props["cluster_strength"]["default"] == 0.30
    assert tp_props["clusterSize"]["default"] == 4.0
    assert tp_props["cluster_size"]["default"] == 4.0
    assert tp_props["anisotropy"]["default"] == [1.0, 1.0, 1.0]

    valid_ir = {
        "irVersion": "worldforge.authoring.v1",
        "palette": {
            "theme": "medieval",
            "texturing": {
                "clusterStrength": 0.30,
                "clusterSize": 4.0,
                "anisotropy": [1.5, 0.85, 1.5],
            },
        },
        "buildings": [
            {
                "id": "b1",
                "origin": [0, 0],
                "size": [7, 7],
                "facing": "south",
                "stories": [{"id": "s1", "height": 4}],
            }
        ],
    }
    jsonschema.validate(instance=valid_ir, schema=schema)

    invalid_ir = json.loads(json.dumps(valid_ir))
    invalid_ir["palette"]["texturing"]["anisotropy"] = [1.5, 0.0, 1.5]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=invalid_ir, schema=schema)

    # PaletteIntent 未指定時の動的シェーダ全面マイクロパッチ既定化（銅は除外）
    coastal_pal = resolve_material_palette(PaletteIntent(theme="coastal", weathering=0.4))
    coastal_shader = coastal_pal.to_material_shader()
    for rule in coastal_shader.rules:
        if rule.copper_oxidation is not None:
            assert rule.texturing is None
        else:
            assert rule.texturing is not None
            assert rule.texturing.cluster_size == 4.0
            assert 0.08 <= rule.texturing.cluster_strength <= 0.30
            assert rule.texturing.cluster_strength_explicit is False
