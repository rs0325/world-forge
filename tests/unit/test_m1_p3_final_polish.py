"""Milestone 1 Issue #46 (M1 P3 最終品質仕上げ) ユニット＆回帰テスト。

6 項目の確定設計を検証する:
1. ResolvedPalette.to_material_shader() の環境層 (damp_layers/top_layers) と TexturingParams 統合
2. 有効許容差 AttributeTolerance の ResolvedSlot -> MaterialLayerRule -> inspect_shader_mixing 共有
3. verify/texturing.py への実効 seed / seed_offset / rule_index / water_distances 伝播
4. 因果局所性制御 confine_to_gradient (False: 全体比率優先+Upsilon_causal / True: G>0限定+診断+m_feasible*)
5. 純 NumPy 3 軸分離 O(N) 二乗ユークリッド距離変換 (Meijster/Felzenszwalb) と L1/Euclidean 分離
6. verify <-> ir 循環 import 解消と worldforge.ir 公開 API 整理
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import jsonschema
import numpy as np
import pytest

import worldforge.ir as wf_ir
from worldforge.ir.distance_fields import (
    compute_boundary_distances,
    compute_euclidean_distance_field,
    compute_gradient_potential,
    compute_opening_distances,
    compute_pillar_distances,
    compute_squared_edt_3d,
    compute_water_distances,
)
from worldforge.ir.palette_resolver import (
    PaletteIntent,
    SlotIntent,
    resolve_material_palette,
)
from worldforge.ir.shaders import (
    MaterialLayerRule,
    MaterialShader,
    apply_material_shader,
    compute_rule_ratio_thresholds,
    inspect_shader_mixing,
    shader_required_halo,
)
from worldforge.ir.texturing_types import (
    CAUSAL_GRADIENT_KINDS,
    AttributeTolerance,
    GradientDirectionSpec,
    SurfaceScaleContext,
    TexturingParams,
)
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.spool import RegionTile
from worldforge.storage.volume import CellAttributes, RegionVolume
from worldforge.verify.texturing import evaluate_texturing_quality


def _make_wall(
    width: int,
    height: int,
    *,
    block_id: str = "minecraft:stone_bricks",
    role: str = "wall",
    face: str | None = "south",
    z: int = 1,
    z_depth: int = 3,
) -> RegionVolume:
    bounds = AABB(Vec3(0, 0, 0), Vec3(width - 1, height - 1, z_depth - 1))
    vol = RegionVolume(bounds)
    st = BlockState.parse(block_id)
    for y in range(height):
        for x in range(width):
            vol.set(
                Vec3(x, y, z),
                st,
                CellAttributes(role=role, element="facade", face=face),
                source_id=f"w.{x}.{y}",
            )
    return vol


def _snapshot(vol: RegionVolume, core: AABB) -> dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]]:
    out: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
    for y in range(core.min.y, core.max.y + 1):
        for z in range(core.min.z, core.max.z + 1):
            for x in range(core.min.x, core.max.x + 1):
                p = Vec3(x, y, z)
                out[p] = (vol.get(p), vol.attributes(p), vol.source_id_at(p))
    return out


def _apply_tiled(
    base_vol: RegionVolume,
    shader: MaterialShader,
    *,
    split_x: int,
    seed: int = 123,
    ground_height: int | None = None,
    use_shared_thresholds: bool = True,
) -> tuple[dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]], list[dict]]:
    world_bounds = base_vol.region
    halo = shader_required_halo(shader)
    thresholds = (
        compute_rule_ratio_thresholds(
            base_vol, shader, seed=seed, ground_height=ground_height
        )
        if use_shared_thresholds
        else None
    )
    cores = [
        AABB(world_bounds.min, Vec3(split_x - 1, world_bounds.max.y, world_bounds.max.z)),
        AABB(Vec3(split_x, world_bounds.min.y, world_bounds.min.z), world_bounds.max),
    ]
    merged: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
    all_diags: list[dict] = []
    for core in cores:
        expanded = AABB(
            Vec3(
                max(world_bounds.min.x, core.min.x - halo),
                max(world_bounds.min.y, core.min.y - halo),
                max(world_bounds.min.z, core.min.z - halo),
            ),
            Vec3(
                min(world_bounds.max.x, core.max.x + halo),
                min(world_bounds.max.y, core.max.y + halo),
                min(world_bounds.max.z, core.max.z + halo),
            ),
        )
        tile_vol = base_vol.crop(expanded)
        tile = RegionTile(core=core, volume=tile_vol, world_bounds=world_bounds)
        rep = apply_material_shader(
            tile,
            shader,
            seed=seed,
            ground_height=ground_height,
            ratio_thresholds=thresholds,
        )
        all_diags.extend(rep.diagnostics)
        merged.update(_snapshot(tile_vol, core))
    return merged, all_diags


# ---------------------------------------------------------------------------
# 1. 環境層 (damp_layers / top_layers) の TexturingParams 新経路統合
# ---------------------------------------------------------------------------


def test_texturing_env_layers_ground_water_top_and_region_tile_bit_exact() -> None:
    vol_mono = _make_wall(16, 12, block_id="minecraft:stone_bricks", z=2, z_depth=4)
    # 水源を (0..3, y=0, z=1) に配置
    for x in range(4):
        vol_mono.set(Vec3(x, 0, 1), BlockState.of("minecraft:water"))
    vol_tile_src = vol_mono.crop(vol_mono.region)

    tex = TexturingParams(mix_intensity=0.35, cluster_strength=0.7, cluster_size=6.0)
    shader = MaterialShader(
        name="env_tex_test",
        rules=(
            MaterialLayerRule(
                name="wall_env",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.7),
                    ("minecraft:andesite", 0.3),
                ),
                damp_layers=(
                    ("minecraft:mossy_stone_bricks", 0.75),
                    ("minecraft:stone_bricks", 0.25),
                ),
                top_layers=(
                    ("minecraft:cracked_stone_bricks", 0.75),
                    ("minecraft:stone_bricks", 0.25),
                ),
                ground_damp_weight=0.80,
                ground_damp_height=3,
                water_weight=0.85,
                water_radius=4,
                top_exposure_weight=0.80,
                texturing=tex,
            ),
        ),
    )

    apply_material_shader(vol_mono, shader, seed=42, ground_height=0)
    mono_snap = _snapshot(vol_mono, vol_mono.region)

    # Stage 1 全体比率保証
    total_wall = 16 * 12
    non_primary = sum(
        1
        for y in range(12)
        for x in range(16)
        if vol_mono.get(Vec3(x, y, 2)).id != "minecraft:stone_bricks"  # type: ignore[union-attr]
    )
    assert abs(non_primary / total_wall - 0.35) <= 1.0 / (2.0 * total_wall) + 1e-9

    # 接地・水際近傍 (y <= 2) に damp_layers (mossy_stone_bricks) が集中し、高所 (y >= 4) には出ない
    mossy_low = sum(
        1
        for y in range(3)
        for x in range(16)
        if vol_mono.get(Vec3(x, y, 2)).id == "minecraft:mossy_stone_bricks"  # type: ignore[union-attr]
    )
    mossy_high = sum(
        1
        for y in range(5, 11)
        for x in range(16)
        if vol_mono.get(Vec3(x, y, 2)).id == "minecraft:mossy_stone_bricks"  # type: ignore[union-attr]
    )
    assert mossy_low > 0
    assert mossy_high == 0

    # 最上段 (y == 11, 上面露出) に top_layers (cracked_stone_bricks) が出現し、中間段には出ない
    cracked_top = sum(
        1
        for x in range(16)
        if vol_mono.get(Vec3(x, 11, 2)).id == "minecraft:cracked_stone_bricks"  # type: ignore[union-attr]
    )
    cracked_mid = sum(
        1
        for y in range(4, 10)
        for x in range(16)
        if vol_mono.get(Vec3(x, y, 2)).id == "minecraft:cracked_stone_bricks"  # type: ignore[union-attr]
    )
    assert cracked_top > 0
    assert cracked_mid == 0

    # RegionTile + 共有しきい値再生で 100% ビット完全一致
    tiled_snap, _ = _apply_tiled(vol_tile_src, shader, split_x=8, seed=42, ground_height=0)
    assert tiled_snap == mono_snap

    # 単一パスストリーミングも異なるタイル分割間で 100% ビット完全一致
    stream_a, _ = _apply_tiled(
        vol_tile_src, shader, split_x=6, seed=42, ground_height=0, use_shared_thresholds=False
    )
    stream_b, _ = _apply_tiled(
        vol_tile_src, shader, split_x=11, seed=42, ground_height=0, use_shared_thresholds=False
    )
    assert stream_a == stream_b


def test_texturing_primary_only_base_layers_with_env_layers_not_short_circuited() -> None:
    vol = _make_wall(12, 8, block_id="minecraft:stone_bricks")
    shader = MaterialShader(
        name="env_only_var",
        rules=(
            MaterialLayerRule(
                name="wall_env_only",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(("minecraft:stone_bricks", 1.0),),
                damp_layers=(
                    ("minecraft:mossy_stone_bricks", 0.72),
                    ("minecraft:stone_bricks", 0.28),
                ),
                ground_damp_weight=0.75,
                ground_damp_height=3,
                texturing=TexturingParams(mix_intensity=0.25),
            ),
        ),
    )
    rep = apply_material_shader(vol, shader, seed=7, ground_height=0)
    assert not any(d.get("code") == "MIX_NO_VARIATIONS_AVAILABLE" for d in rep.diagnostics)
    mossy = sum(
        1
        for y in range(8)
        for x in range(12)
        if vol.get(Vec3(x, y, 1)).id == "minecraft:mossy_stone_bricks"  # type: ignore[union-attr]
    )
    assert mossy == int(math.floor(0.25 * 96 + 0.5))


# ---------------------------------------------------------------------------
# 2. 有効許容差 AttributeTolerance の共有
# ---------------------------------------------------------------------------


def test_attribute_tolerance_shared_from_palette_to_inspect_shader_mixing() -> None:
    intent = PaletteIntent(
        theme="medieval",
        weathering=0.45,
        wall=SlotIntent(
            fixed_block="minecraft:stone_bricks",
            surface_scale=SurfaceScaleContext(short_side=12.0, long_side=24.0, viewing_distance=24.0),
        ),
    )
    resolved = resolve_material_palette(intent)
    assert resolved.wall.resolved_tolerance is not None

    shader = resolved.to_material_shader()
    wall_rule = next(r for r in shader.rules if r.name == "wall_material")
    assert wall_rule.mixing_tolerance == resolved.wall.resolved_tolerance

    # from_dict / to_dict ラウンドトリップ
    rule_dict = wall_rule.to_dict()
    assert "mixing_tolerance" in rule_dict
    restored = MaterialLayerRule.from_dict(rule_dict)
    assert restored.mixing_tolerance == wall_rule.mixing_tolerance

    # 選出時と同じ有効許容差が inspect_shader_mixing へ引き継がれ、誤警告が出ない
    notices = inspect_shader_mixing(shader)
    assert notices == ()

    # より厳しい許容差を明示指定した場合は警告が検出され、緩い許容差では警告が消える
    strict_tol = AttributeTolerance.from_scalar(0.0)
    loose_tol = AttributeTolerance.from_scalar(1.0)
    borderline_layers = (
        ("minecraft:stone_bricks", 0.7),
        ("minecraft:tuff", 0.3),
    )
    strict_shader = MaterialShader(
        name="strict_test",
        rules=(
            MaterialLayerRule(
                name="strict_wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=borderline_layers,
                mixing_tolerance=strict_tol,
            ),
        ),
    )
    loose_shader = MaterialShader(
        name="loose_test",
        rules=(
            MaterialLayerRule(
                name="loose_wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=borderline_layers,
                mixing_tolerance=loose_tol,
            ),
        ),
    )
    assert len(inspect_shader_mixing(strict_shader)) >= 1
    assert inspect_shader_mixing(loose_shader) == ()


# ---------------------------------------------------------------------------
# 3. verify/texturing.py への実効 seed / seed_offset / rule_index / water_distances 伝播
# ---------------------------------------------------------------------------


def test_verify_texturing_propagates_effective_seed_and_water_distances() -> None:
    vol = _make_wall(16, 12, block_id="minecraft:stone_bricks", z=2, z_depth=4)
    for x in range(16):
        vol.set(Vec3(x, 0, 1), BlockState.of("minecraft:water"))

    tex = TexturingParams(
        mix_intensity=0.30,
        cluster_strength=0.65,
        cluster_size=6.0,
        gradient_strength=0.75,
        gradient_length=5.0,
        gradient_direction=GradientDirectionSpec(kind="water_distance"),
        gradient_wave_strength=0.4,
        gradient_wave_length=6.0,
    )
    shader = MaterialShader(
        name="wave_water",
        seed_offset=19,
        rules=(
            MaterialLayerRule(
                name="dummy_other",
                target_blocks=("minecraft:oak_planks",),
                base_layers=(("minecraft:oak_planks", 1.0),),
            ),
            MaterialLayerRule(
                name="wall_water",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.70),
                    ("minecraft:mossy_stone_bricks", 0.30),
                ),
                texturing=tex,
            ),
        ),
    )
    apply_material_shader(vol, shader, seed=55)
    w_dist = compute_water_distances(vol, 8, metric="euclidean")
    assert w_dist is not None

    report = evaluate_texturing_quality(
        vol,
        primary_block="minecraft:stone_bricks",
        texturing=tex,
        target_roles=("wall",),
        seed=55,
        seed_offset=19,
        rule_index=1,
        water_distances=w_dist,
    )
    assert report.evaluated_cells == 16 * 12
    assert report.mixing_ratio_score == pytest.approx(1.0)
    assert report.local_density_score >= 0.70


# ---------------------------------------------------------------------------
# 4. 因果局所性制御 confine_to_gradient + Upsilon_causal
# ---------------------------------------------------------------------------


def test_confine_to_gradient_schema_default_and_strict_mode() -> None:
    assert "ground_distance" in CAUSAL_GRADIENT_KINDS
    assert "water_distance" in CAUSAL_GRADIENT_KINDS
    assert "vertical" not in CAUSAL_GRADIENT_KINDS

    # JSON パース (snake_case / camelCase) + Schema 検証
    p_snake = TexturingParams.from_dict({"confine_to_gradient": True})
    p_camel = TexturingParams.from_dict({"confineToGradient": True})
    assert p_snake.confine_to_gradient is True
    assert p_camel.confine_to_gradient is True
    assert p_snake.to_dict()["confineToGradient"] is True

    schema_path = (
        Path(__file__).resolve().parents[2] / "data" / "schemas" / "authoring_ir.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(
        instance={
            "irVersion": "worldforge.authoring.v1",
            "palette": {
                "theme": "medieval",
                "texturing": {
                    "mixIntensity": 0.35,
                    "gradientStrength": 0.8,
                    "gradientLength": 3.0,
                    "gradientDirection": "ground_distance",
                    "confineToGradient": True,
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
        },
        schema=schema,
    )

    # 4a. confine_to_gradient=False (全体比率優先 + Upsilon_causal による mossy 漏れ抑制)
    vol_default = _make_wall(16, 12, block_id="minecraft:stone_bricks")
    tex_default = TexturingParams(
        mix_intensity=0.40,
        cluster_strength=0.6,
        cluster_size=6.0,
        gradient_strength=0.80,
        gradient_length=3.0,
        gradient_direction=GradientDirectionSpec(kind="ground_distance"),
        confine_to_gradient=False,
    )
    sh_default = MaterialShader(
        name="causal_default",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.60),
                    ("minecraft:cracked_stone_bricks", 0.20),
                    ("minecraft:mossy_stone_bricks", 0.20),
                ),
                texturing=tex_default,
            ),
        ),
    )
    apply_material_shader(vol_default, sh_default, seed=11, ground_height=0)
    # G > 0 は y in {0, 1, 2} (25% = 48 cells), G == 0 は y >= 3 (144 cells)
    mossy_g_pos = sum(
        1
        for y in range(3)
        for x in range(16)
        if vol_default.get(Vec3(x, y, 1)).id == "minecraft:mossy_stone_bricks"  # type: ignore[union-attr]
    )
    mossy_g_zero = sum(
        1
        for y in range(3, 12)
        for x in range(16)
        if vol_default.get(Vec3(x, y, 1)).id == "minecraft:mossy_stone_bricks"  # type: ignore[union-attr]
    )
    # 強因果素材 mossy はほぼすべて G > 0 内に収まる
    assert mossy_g_pos > mossy_g_zero * 5

    # 4b. confine_to_gradient=True (G > 0 限定 + MIX_CAPPED_BY_CAUSAL_SUPPORT + m_feasible* + RegionTile 100% 一致)
    vol_strict = _make_wall(16, 12, block_id="minecraft:stone_bricks")
    vol_strict_src = vol_strict.crop(vol_strict.region)
    tex_strict = TexturingParams(
        mix_intensity=0.40,  # 要求 40% > サポート 25% (3/12)
        cluster_strength=0.6,
        cluster_size=6.0,
        gradient_strength=0.80,
        gradient_length=3.0,
        gradient_direction=GradientDirectionSpec(kind="ground_distance"),
        confine_to_gradient=True,
    )
    sh_strict = MaterialShader(
        name="causal_strict",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.60),
                    ("minecraft:cracked_stone_bricks", 0.20),
                    ("minecraft:mossy_stone_bricks", 0.20),
                ),
                texturing=tex_strict,
            ),
        ),
    )
    rep_mono = apply_material_shader(vol_strict, sh_strict, seed=11, ground_height=0)
    assert any(d.get("code") == "MIX_CAPPED_BY_CAUSAL_SUPPORT" for d in rep_mono.diagnostics)

    # G == 0 (y >= 3) には非主材が 1 セルも配置されない
    for y in range(3, 12):
        for x in range(16):
            assert vol_strict.get(Vec3(x, y, 1)).id == "minecraft:stone_bricks"  # type: ignore[union-attr]

    # evaluate_texturing_quality は m_feasible* = 0.25 で評価して mixing_ratio_score == 1.0
    q_rep = evaluate_texturing_quality(
        vol_strict,
        primary_block="minecraft:stone_bricks",
        texturing=tex_strict,
        ground_height=0,
        seed=11,
    )
    assert q_rep.actual_mix_ratio == pytest.approx(0.25)
    assert q_rep.mixing_ratio_score == pytest.approx(1.0)

    # RegionTile + 共有しきい値再生で 100% ビット完全一致＆診断発行
    tiled_snap, tiled_diags = _apply_tiled(
        vol_strict_src, sh_strict, split_x=7, seed=11, ground_height=0, use_shared_thresholds=True
    )
    assert tiled_snap == _snapshot(vol_strict, vol_strict.region)
    assert any(d.get("code") == "MIX_CAPPED_BY_CAUSAL_SUPPORT" for d in tiled_diags)

    # 単一パスストリーミングでも G == 0 に非主材が出ず、分割不変
    stream_a, _ = _apply_tiled(
        vol_strict_src, sh_strict, split_x=5, seed=11, ground_height=0, use_shared_thresholds=False
    )
    stream_b, _ = _apply_tiled(
        vol_strict_src, sh_strict, split_x=11, seed=11, ground_height=0, use_shared_thresholds=False
    )
    assert stream_a == stream_b
    for y in range(3, 12):
        for x in range(16):
            st, _, _ = stream_a[Vec3(x, y, 1)]
            assert st is not None and st.id == "minecraft:stone_bricks"


# ---------------------------------------------------------------------------
# 5. 純 NumPy 3 軸分離 O(N) 二乗ユークリッド距離変換 & L1/Euclidean 分離
# ---------------------------------------------------------------------------


def test_squared_edt_3d_exact_zero_error_against_bruteforce() -> None:
    rng = np.random.default_rng(2026)
    shape = (9, 10, 11)
    sources = rng.random(shape) < 0.04
    sources[2, 3, 4] = True
    radius = 5
    sq_limit = (radius + 1) ** 2

    edt_sq = compute_squared_edt_3d(sources, radius)
    assert edt_sq is not None
    assert edt_sq.dtype == np.int64

    # ブルートフォース厳密解と比較して誤差 0 を確認
    seed_pts = np.argwhere(sources)
    grid_y, grid_z, grid_x = np.indices(shape, dtype=np.int64)
    brute = np.full(shape, sq_limit, dtype=np.int64)
    for sy, sz, sx in seed_pts:
        d2 = (grid_y - sy) ** 2 + (grid_z - sz) ** 2 + (grid_x - sx) ** 2
        np.minimum(brute, d2, out=brute)

    assert np.array_equal(edt_sq, brute)

    euclid = compute_euclidean_distance_field(sources, radius)
    assert euclid is not None
    assert euclid.dtype == np.float32
    assert np.allclose(euclid, np.sqrt(brute.astype(np.float64)).astype(np.float32), atol=1e-6)


def test_euclidean_distance_eliminates_diamond_anisotropy_and_preserves_l1_default() -> None:
    vol = _make_wall(15, 15, block_id="minecraft:stone_bricks", z=1, z_depth=3)
    # 中央 (7, 7, 1) に窓ガラス（開口シード）と柱・水も配置して各 metric を検証
    vol.set(Vec3(7, 7, 1), BlockState.of("minecraft:glass_pane"), CellAttributes(role="window", face="south"))

    d_l1 = compute_opening_distances(vol, 6, metric="l1")
    d_euc = compute_opening_distances(vol, 6, metric="euclidean")
    assert d_l1 is not None and d_euc is not None

    # 既定 metric は "l1"
    d_default = compute_opening_distances(vol, 6)
    assert d_default is not None and np.array_equal(d_default, d_l1)

    # 軸上 (4, 0) は両方 4、斜め (3, 3) は L1=6 に対し Euclidean=sqrt(18)≈4.2426（45°ひし形異方性解消）
    assert int(d_l1[7, 1, 11]) == 4
    assert float(d_euc[7, 1, 11]) == pytest.approx(4.0, abs=1e-5)
    assert int(d_l1[10, 1, 10]) == 6
    assert float(d_euc[10, 1, 10]) == pytest.approx(math.sqrt(18.0), abs=1e-5)

    # water / pillar / boundary も metric="euclidean" をサポート
    vol.set(Vec3(0, 0, 0), BlockState.of("minecraft:water"))
    vol.set(Vec3(0, 5, 1), BlockState.of("minecraft:oak_log[axis=y]"), CellAttributes(role="pillar"))
    assert compute_water_distances(vol, 4, metric="euclidean") is not None
    assert compute_pillar_distances(vol, 4, metric="euclidean") is not None
    assert compute_boundary_distances(vol, 4, world_bounds=vol.region, metric="euclidean") is not None

    # compute_gradient_potential の opening_distance は Euclidean を使用し、斜め (3, 3) が G > 0 になる
    g = compute_gradient_potential(
        GradientDirectionSpec(kind="opening_distance"),
        vol,
        vol.region,
        vol.region,
        gradient_length=5.0,
    )
    assert float(g[10, 1, 10]) == pytest.approx(1.0 - math.sqrt(18.0) / 5.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 6. verify <-> ir 循環 import 解消 & worldforge.ir 公開 API 整理
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_name",
    ["worldforge.verify.cantilever", "worldforge.verify.texturing"],
)
def test_verify_modules_importable_in_fresh_subprocess_without_circular_import(
    module_name: str,
) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{module_name} import failed:\n{proc.stderr}"


def test_ir_public_exports_and_all_consistency() -> None:
    expected_symbols = (
        "CAUSAL_GRADIENT_KINDS",
        "TexturingParams",
        "GradientDirectionSpec",
        "SurfaceScaleContext",
        "AttributeTolerance",
        "MaterialFreedomProfile",
        "VisualProfile",
        "resolve_visual_profile",
        "compute_information_scalar",
        "DirectionalAccentAdjustment",
        "compute_directional_accent_adjustment",
        "compute_rule_ratio_thresholds",
        "compute_squared_edt_3d",
        "compute_euclidean_distance_field",
        "canonical_side_appearance_id",
        "inspect_shader_mixing",
        "MixingNotice",
    )
    for sym in expected_symbols:
        assert hasattr(wf_ir, sym), f"worldforge.ir に {sym} が公開されていません"
        assert sym in wf_ir.__all__, f"worldforge.ir.__all__ に {sym} が含まれていません"


# ---------------------------------------------------------------------------
# 7. Astra 重点監査 指摘 4 件の回帰テスト
# ---------------------------------------------------------------------------


def test_audit_env_layers_never_leak_to_zero_env_cells_across_all_modes() -> None:
    # 7a. 主材単独 base_layers + 湿潤材のみ (12x8=96 セル, ground_damp_height=1 -> 接地 12 セル < 目標 24 セル)
    vol_mono = _make_wall(12, 8, block_id="minecraft:stone_bricks")
    vol_src = vol_mono.crop(vol_mono.region)
    shader_env_only = MaterialShader(
        name="audit_env_only_no_leak",
        rules=(
            MaterialLayerRule(
                name="wall_damp_only",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(("minecraft:stone_bricks", 1.0),),
                damp_layers=(
                    ("minecraft:mossy_stone_bricks", 0.72),
                    ("minecraft:stone_bricks", 0.28),
                ),
                ground_damp_weight=0.75,
                ground_damp_height=1,
                texturing=TexturingParams(mix_intensity=0.25),
            ),
        ),
    )

    apply_material_shader(vol_mono, shader_env_only, seed=17, ground_height=0)
    mono_snap = _snapshot(vol_mono, vol_mono.region)
    tiled_snap, _ = _apply_tiled(
        vol_src, shader_env_only, split_x=6, seed=17, ground_height=0, use_shared_thresholds=True
    )
    stream_snap, _ = _apply_tiled(
        vol_src, shader_env_only, split_x=6, seed=17, ground_height=0, use_shared_thresholds=False
    )
    assert tiled_snap == mono_snap

    for mode_name, snap in (
        ("monolithic", mono_snap),
        ("shared_thresholds", tiled_snap),
        ("streaming", stream_snap),
    ):
        damp_in_ground = sum(
            1
            for x in range(12)
            if snap[Vec3(x, 0, 1)][0] is not None
            and snap[Vec3(x, 0, 1)][0].id == "minecraft:mossy_stone_bricks"  # type: ignore[union-attr]
        )
        damp_in_dry = sum(
            1
            for y in range(1, 8)
            for x in range(12)
            if snap[Vec3(x, y, 1)][0] is not None
            and snap[Vec3(x, y, 1)][0].id == "minecraft:mossy_stone_bricks"  # type: ignore[union-attr]
        )
        assert damp_in_ground > 0, f"{mode_name}: 接地層に湿潤材が配置されていません"
        assert damp_in_dry == 0, f"{mode_name}: damp_env==0 の乾燥セルへ {damp_in_dry} 件漏れました"

    # 7b. 通常変化材 (andesite) + 湿潤専用材 (mossy_stone_bricks) 併用時も乾燥セルへ漏れない
    vol_mix = _make_wall(12, 8, block_id="minecraft:stone_bricks")
    vol_mix_src = vol_mix.crop(vol_mix.region)
    shader_mixed = MaterialShader(
        name="audit_base_plus_env_no_leak",
        rules=(
            MaterialLayerRule(
                name="wall_mixed",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.65),
                    ("minecraft:andesite", 0.35),
                ),
                damp_layers=(
                    ("minecraft:mossy_stone_bricks", 0.75),
                    ("minecraft:stone_bricks", 0.25),
                ),
                ground_damp_weight=0.80,
                ground_damp_height=1,
                texturing=TexturingParams(mix_intensity=0.35),
            ),
        ),
    )
    apply_material_shader(vol_mix, shader_mixed, seed=23, ground_height=0)
    mix_mono_snap = _snapshot(vol_mix, vol_mix.region)
    mix_tiled_snap, _ = _apply_tiled(
        vol_mix_src, shader_mixed, split_x=5, seed=23, ground_height=0, use_shared_thresholds=True
    )
    mix_stream_snap, _ = _apply_tiled(
        vol_mix_src, shader_mixed, split_x=5, seed=23, ground_height=0, use_shared_thresholds=False
    )
    assert mix_tiled_snap == mix_mono_snap
    for mode_name, snap in (
        ("monolithic", mix_mono_snap),
        ("shared_thresholds", mix_tiled_snap),
        ("streaming", mix_stream_snap),
    ):
        leaked = sum(
            1
            for y in range(1, 8)
            for x in range(12)
            if snap[Vec3(x, y, 1)][0] is not None
            and snap[Vec3(x, y, 1)][0].id == "minecraft:mossy_stone_bricks"  # type: ignore[union-attr]
        )
        assert leaked == 0, f"{mode_name}: 併用時に湿潤専用材が乾燥セルへ {leaked} 件漏れました"


def test_audit_mix_capped_by_causal_support_distinguishes_material_constraint() -> None:
    # 10x6=60 セルのうち下部 2 段 (20 セル) は full ブロック、上部 4 段 (40 セル) は階段ブロック。
    # 変化材 minecraft:cracked_stone_bricks は階段バリアントを持たないため配置可能は 20 セルのみ。
    # 7a. 全セル G > 0 (gradient_length=20.0) の場合は素材制約不足であり、因果クリップ診断は出さない。
    vol_mat = RegionVolume(AABB(Vec3(0, 0, 0), Vec3(9, 5, 2)))
    for y in range(6):
        for x in range(10):
            st = (
                BlockState.of("minecraft:stone_bricks")
                if y < 2
                else BlockState.parse("minecraft:stone_brick_stairs[facing=north,half=bottom,shape=straight]")
            )
            vol_mat.set(Vec3(x, y, 1), st, CellAttributes(role="wall", face="south"))

    tex_all_g_pos = TexturingParams(
        mix_intensity=0.50,  # 目標 30 セル > 素材配置可能 20 セル
        gradient_strength=0.80,
        gradient_length=20.0,  # 全 60 セルが G > 0
        gradient_direction=GradientDirectionSpec(kind="ground_distance"),
        confine_to_gradient=True,
    )
    sh_mat = MaterialShader(
        name="mat_constrained_only",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.50),
                    ("minecraft:cracked_stone_bricks", 0.50),
                ),
                match_family_shapes=True,
                texturing=tex_all_g_pos,
            ),
        ),
    )
    rep_mat = apply_material_shader(vol_mat, sh_mat, seed=5, ground_height=0)
    assert not any(d.get("code") == "MIX_CAPPED_BY_CAUSAL_SUPPORT" for d in rep_mat.diagnostics)

    # 7b. gradient_length=1.0 にすると G > 0 は y==0 (10 セル) のみとなり、
    #     素材配置可能 20 セルより因果サポート 10 セルが厳しいため診断が正しく記録される。
    vol_causal = RegionVolume(AABB(Vec3(0, 0, 0), Vec3(9, 5, 2)))
    for y in range(6):
        for x in range(10):
            st = (
                BlockState.of("minecraft:stone_bricks")
                if y < 2
                else BlockState.parse("minecraft:stone_brick_stairs[facing=north,half=bottom,shape=straight]")
            )
            vol_causal.set(Vec3(x, y, 1), st, CellAttributes(role="wall", face="south"))
    sh_causal = MaterialShader(
        name="causal_actually_capped",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.50),
                    ("minecraft:cracked_stone_bricks", 0.50),
                ),
                match_family_shapes=True,
                texturing=TexturingParams(
                    mix_intensity=0.50,
                    gradient_strength=0.80,
                    gradient_length=1.0,
                    gradient_direction=GradientDirectionSpec(kind="ground_distance"),
                    confine_to_gradient=True,
                ),
            ),
        ),
    )
    rep_causal = apply_material_shader(vol_causal, sh_causal, seed=5, ground_height=0)
    assert any(d.get("code") == "MIX_CAPPED_BY_CAUSAL_SUPPORT" for d in rep_causal.diagnostics)


def test_audit_sparse_ground_height_mapping_does_not_raise_key_error() -> None:
    vol_mono = _make_wall(12, 8, block_id="minecraft:stone_bricks", z=2, z_depth=4)
    for x in range(12):
        vol_mono.set(Vec3(x, 0, 1), BlockState.of("minecraft:water"))
    vol_src = vol_mono.crop(vol_mono.region)

    shader = MaterialShader(
        name="sparse_gh_water_only",
        rules=(
            MaterialLayerRule(
                name="wall_water_damp",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.70),
                    ("minecraft:andesite", 0.30),
                ),
                damp_layers=(
                    ("minecraft:mossy_stone_bricks", 0.80),
                    ("minecraft:stone_bricks", 0.20),
                ),
                ground_damp_weight=0.0,
                ground_damp_height=0,
                water_weight=0.85,
                water_radius=4,
                texturing=TexturingParams(mix_intensity=0.35),
            ),
        ),
    )
    sparse_gh: dict[tuple[int, int], int] = {}
    apply_material_shader(vol_mono, shader, seed=31, ground_height=sparse_gh)
    tiled_snap, _ = _apply_tiled(
        vol_src, shader, split_x=6, seed=31, ground_height=sparse_gh, use_shared_thresholds=True
    )
    assert tiled_snap == _snapshot(vol_mono, vol_mono.region)
    mossy_near_water = sum(
        1
        for y in range(4)
        for x in range(12)
        if vol_mono.get(Vec3(x, y, 2)).id == "minecraft:mossy_stone_bricks"  # type: ignore[union-attr]
    )
    assert mossy_near_water > 0


@pytest.mark.parametrize("huge_radius", [3_037_000_499, 10**12])
def test_audit_squared_edt_3d_handles_huge_radius_without_int64_overflow(
    huge_radius: int,
) -> None:
    sources = np.zeros((4, 5, 6), dtype=bool)
    sources[1, 2, 3] = True

    edt_sq = compute_squared_edt_3d(sources, huge_radius)
    assert edt_sq is not None
    assert edt_sq.dtype == np.int64
    assert int(edt_sq[1, 2, 3]) == 0
    assert int(edt_sq[0, 0, 0]) == 1 + 4 + 9
    assert int(edt_sq[3, 4, 5]) == 4 + 4 + 4

    euclid = compute_euclidean_distance_field(sources, huge_radius)
    assert euclid is not None
    assert float(euclid[0, 0, 0]) == pytest.approx(math.sqrt(14.0), abs=1e-5)
    assert float(euclid[3, 4, 5]) == pytest.approx(math.sqrt(12.0), abs=1e-5)
