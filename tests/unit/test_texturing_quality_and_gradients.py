"""Milestone 1 Issue #41 ユニットテスト:
10パラメータ分散/クラスタ連続統合・共通距離場グラデーション・7評価エンジン。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from worldforge.ir.compiler import compile_authoring_ir
from worldforge.ir.distance_fields import (
    compute_gradient_potential,
    required_gradient_halo,
)
from worldforge.ir.schema import ClearanceReservation
from worldforge.ir.shaders import (
    MaterialLayerRule,
    MaterialShader,
    apply_material_shader,
    compute_rule_ratio_thresholds,
    shader_required_halo,
)
from worldforge.ir.texturing_types import (
    GRADIENT_DIRECTION_KINDS,
    GradientDirectionSpec,
    TexturingParams,
)
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.spool import RegionTile
from worldforge.storage.volume import BlockVolume, CellAttributes, RegionVolume
from worldforge.verify.texturing import TexturingQualityReport, evaluate_texturing_quality


def _adjacency_match_rate(grid: np.ndarray) -> float:
    same_x = grid[:, :-1] == grid[:, 1:]
    same_y = grid[:-1, :] == grid[1:, :]
    return float((np.sum(same_x) + np.sum(same_y)) / (same_x.size + same_y.size))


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


def _snapshot_cells(
    vol: RegionVolume, core: AABB
) -> dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]]:
    out: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
    for y in range(core.min.y, core.max.y + 1):
        for z in range(core.min.z, core.max.z + 1):
            for x in range(core.min.x, core.max.x + 1):
                pos = Vec3(x, y, z)
                out[pos] = (vol.get(pos), vol.attributes(pos), vol.source_id_at(pos))
    return out


# ---------------------------------------------------------------------------
# 1. 10 パラメータ JSON パース（snake_case / camelCase / ショートハンド / JSON Schema）
# ---------------------------------------------------------------------------


def test_texturing_params_parsing_snake_camel_shorthand_and_schema() -> None:
    # snake_case + 文字列ショートハンド
    raw_snake = {
        "mix_intensity": 0.35,
        "cluster_strength": 0.6,
        "cluster_size": 7.0,
        "gradient_strength": 0.5,
        "gradient_length": 5.0,
        "gradient_direction": "ground_distance",
        "gradient_wave_strength": 0.25,
        "gradient_wave_length": 9.0,
        "material_diversity": 3,
        "attribute_tolerance": 0.55,
    }
    p_snake = TexturingParams.from_dict(raw_snake)
    assert p_snake.mix_intensity == pytest.approx(0.35)
    assert p_snake.cluster_strength == pytest.approx(0.6)
    assert p_snake.cluster_size == pytest.approx(7.0)
    assert p_snake.gradient_strength == pytest.approx(0.5)
    assert p_snake.gradient_length == pytest.approx(5.0)
    assert p_snake.gradient_direction == GradientDirectionSpec(kind="ground_distance")
    assert p_snake.gradient_wave_strength == pytest.approx(0.25)
    assert p_snake.gradient_wave_length == pytest.approx(9.0)
    assert p_snake.material_diversity == 3
    assert p_snake.resolved_tolerance() is not None

    # camelCase + ベクトル [dx, dy, dz] ショートハンド
    raw_camel = {
        "mixIntensity": 0.25,
        "clusterStrength": 0.8,
        "clusterSize": 10.0,
        "gradientStrength": 0.4,
        "gradientLength": 8.0,
        "gradientDirection": [1.0, 2.0, 0.0],
        "gradientWaveStrength": 0.3,
        "gradientWaveLength": 6.0,
        "materialDiversity": 2,
        "attributeTolerance": {"scalar": 0.6},
    }
    p_camel = TexturingParams.from_dict(raw_camel)
    assert p_camel.mix_intensity == pytest.approx(0.25)
    assert p_camel.gradient_direction.kind == "vector"
    assert p_camel.gradient_direction.vector == (1.0, 2.0, 0.0)

    # MaterialShader.from_dict での texturing パース
    shader = MaterialShader.from_dict(
        {
            "name": "tex_parse",
            "rules": [
                {
                    "name": "wall",
                    "target_blocks": ["minecraft:stone_bricks"],
                    "base_layers": [
                        ["minecraft:stone_bricks", 0.7],
                        ["minecraft:cracked_stone_bricks", 0.3],
                    ],
                    "texturing": raw_camel,
                }
            ],
        }
    )
    assert shader.rules[0].texturing == p_camel

    # authoring_ir.schema.json 検証（palette.texturing / surfaceScale）
    schema_path = (
        Path(__file__).resolve().parents[2] / "data" / "schemas" / "authoring_ir.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    sample_ir = {
        "irVersion": "worldforge.authoring.v1",
        "palette": {
            "theme": "medieval",
            "texturing": raw_camel,
            "surfaceScale": {"shortSide": 6, "longSide": 12, "viewingDistance": 16},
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
    jsonschema.validate(instance=sample_ir, schema=schema)


# ---------------------------------------------------------------------------
# 2. 9 種 gradient_direction + 波変調 + invert + boundary_distance halo (R+1) + compiler clearances
# ---------------------------------------------------------------------------


def test_all_nine_gradient_directions_wave_invert_and_halo() -> None:
    assert len(GRADIENT_DIRECTION_KINDS) == 9

    # 座標純関数型は halo=0、ボクセルシード型は R、boundary_distance は R+1
    for kind in ("vertical", "horizontal", "radial", "vector", "ground_distance"):
        tex = TexturingParams(
            gradient_strength=0.6,
            gradient_length=5.0,
            gradient_direction=GradientDirectionSpec(kind=kind),  # type: ignore[arg-type]
            gradient_wave_strength=0.2,
        )
        assert required_gradient_halo(tex) == 0

    for kind in ("water_distance", "opening_distance", "pillar_distance"):
        tex = TexturingParams(
            gradient_strength=0.6,
            gradient_length=5.0,
            gradient_direction=GradientDirectionSpec(kind=kind),  # type: ignore[arg-type]
            gradient_wave_strength=0.2,
        )
        expected_r = math.ceil(5.0 * 1.2)
        assert required_gradient_halo(tex) == expected_r

    tex_bnd = TexturingParams(
        gradient_strength=0.6,
        gradient_length=5.0,
        gradient_direction=GradientDirectionSpec(kind="boundary_distance"),
        gradient_wave_strength=0.2,
    )
    assert required_gradient_halo(tex_bnd) == math.ceil(5.0 * 1.2) + 1

    # shader_required_halo への自動反映
    sh_bnd = MaterialShader(
        name="bnd_halo",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.7),
                    ("minecraft:andesite", 0.3),
                ),
                texturing=tex_bnd,
            ),
        ),
    )
    assert shader_required_halo(sh_bnd) == math.ceil(5.0 * 1.2) + 1

    # 複合テストボリューム（壁 + 水 + 窓ガラス + 柱 + 異ロール基礎）
    bounds = AABB(Vec3(0, 0, 0), Vec3(15, 9, 4))
    vol = RegionVolume(bounds)
    for y in range(1, 9):
        for x in range(1, 15):
            vol.set(
                Vec3(x, y, 2),
                BlockState.of("minecraft:stone_bricks"),
                CellAttributes(role="wall", face="south"),
            )
    # 基礎（異ロール）
    for x in range(1, 15):
        vol.set(Vec3(x, 0, 2), BlockState.of("minecraft:cobblestone"), CellAttributes(role="foundation", face="south"))
    # 水源（x=1..3, y=0, z=1）
    for x in range(1, 4):
        vol.set(Vec3(x, 0, 1), BlockState.of("minecraft:water"))
    # 柱（x=1, y=1..8, z=2）
    for y in range(1, 9):
        vol.set(Vec3(1, y, 2), BlockState.of("minecraft:oak_log[axis=y]"), CellAttributes(role="pillar", element="pillar"))
    # 開口フォールバック用ガラス（x=8, y=4..5, z=2）
    vol.set(Vec3(8, 4, 2), BlockState.of("minecraft:glass_pane"), CellAttributes(role="window"))
    vol.set(Vec3(8, 5, 2), BlockState.of("minecraft:glass_pane"), CellAttributes(role="window"))

    # 各 9 種グラデーションがシード近傍で高く遠方で低い（invert で反転）ことを検証
    # 1. vertical
    g_vert = compute_gradient_potential(
        GradientDirectionSpec(kind="vertical"), vol, bounds, bounds, gradient_length=8.0
    )
    assert float(g_vert[0, 2, 5]) > float(g_vert[8, 2, 5])
    g_vert_inv = compute_gradient_potential(
        GradientDirectionSpec(kind="vertical", invert=True), vol, bounds, bounds, gradient_length=8.0
    )
    assert np.allclose(g_vert + g_vert_inv, 1.0, atol=1e-5)

    # 2. horizontal (north/south -> x, east/west -> z)
    vol.set(Vec3(14, 4, 3), BlockState.of("minecraft:stone_bricks"), CellAttributes(role="wall", face="east"))
    g_horiz = compute_gradient_potential(
        GradientDirectionSpec(kind="horizontal"), vol, bounds, bounds, gradient_length=10.0
    )
    assert float(g_horiz[4, 2, 1]) > float(g_horiz[4, 2, 10])
    # east 面は z 座標依存
    assert float(g_horiz[4, 3, 14]) == pytest.approx(1.0 - 3.0 / 10.0, abs=1e-5)

    # 3. radial
    g_rad = compute_gradient_potential(
        GradientDirectionSpec(kind="radial", center=(8.0, 4.0, 2.0)), vol, bounds, bounds, gradient_length=6.0
    )
    assert float(g_rad[4, 2, 8]) == pytest.approx(1.0, abs=1e-5)
    assert float(g_rad[4, 2, 2]) < float(g_rad[4, 2, 8])

    # 4. vector
    g_vec = compute_gradient_potential(
        GradientDirectionSpec(kind="vector", vector=(1.0, 1.0, 0.0)), vol, bounds, bounds, gradient_length=10.0
    )
    assert float(g_vec[0, 2, 0]) > float(g_vec[8, 2, 14])

    # 5. ground_distance
    g_gnd = compute_gradient_potential(
        GradientDirectionSpec(kind="ground_distance"), vol, bounds, bounds, gradient_length=5.0, ground_height=1
    )
    assert float(g_gnd[1, 2, 5]) == pytest.approx(1.0, abs=1e-5)
    assert float(g_gnd[6, 2, 5]) == pytest.approx(0.0, abs=1e-5)

    # 6. water_distance
    g_wat = compute_gradient_potential(
        GradientDirectionSpec(kind="water_distance"), vol, bounds, bounds, gradient_length=6.0
    )
    assert float(g_wat[1, 2, 2]) > float(g_wat[8, 2, 14])

    # 7. opening_distance（フォールバック & ClearanceReservation 明示）
    g_open_fb = compute_gradient_potential(
        GradientDirectionSpec(kind="opening_distance"), vol, bounds, bounds, gradient_length=5.0
    )
    assert float(g_open_fb[4, 2, 7]) > float(g_open_fb[4, 2, 2])
    clr = ClearanceReservation(owner_id="win1", kind="opening", bounds=AABB(Vec3(12, 4, 2), Vec3(12, 5, 2)))
    g_open_clr = compute_gradient_potential(
        GradientDirectionSpec(kind="opening_distance"), vol, bounds, bounds, gradient_length=5.0, clearances=(clr,)
    )
    assert float(g_open_clr[4, 2, 11]) > float(g_open_clr[4, 2, 4])

    # 8. pillar_distance
    g_pil = compute_gradient_potential(
        GradientDirectionSpec(kind="pillar_distance"), vol, bounds, bounds, gradient_length=6.0
    )
    assert float(g_pil[4, 2, 2]) > float(g_pil[4, 2, 12])

    # 9. boundary_distance
    g_bnd = compute_gradient_potential(
        GradientDirectionSpec(kind="boundary_distance"), vol, bounds, bounds, gradient_length=4.0
    )
    # 基礎隣接 (y=1) / 上端 (y=8) が壁面内部 (y=4, x=11: 窓 x=8・柱 x=1・端から離れた点) より高いポテンシャル
    assert float(g_bnd[1, 2, 11]) > float(g_bnd[4, 2, 11])
    assert float(g_bnd[8, 2, 11]) > float(g_bnd[4, 2, 11])

    # 波変調（wave_strength > 0 で同一高さ内でも空間変動が生じる）
    g_wave = compute_gradient_potential(
        GradientDirectionSpec(kind="vertical"),
        vol,
        bounds,
        bounds,
        gradient_length=6.0,
        wave_strength=0.45,
        wave_length=5.0,
        seed=42,
    )
    row_vals = g_wave[3, 2, :]
    assert float(row_vals.max() - row_vals.min()) > 0.05


def test_compiler_passes_clearances_to_opening_distance_shader() -> None:
    ir = {
        "irVersion": "worldforge.authoring.v1",
        "style": "medieval_cottage",
        "materialShader": {
            "name": "opening_grad_test",
            "seed": 7,
            "rules": [
                {
                    "name": "wall_around_openings",
                    "target_roles": ["wall"],
                    "base_layers": [
                        ["minecraft:stone_bricks", 0.70],
                        ["minecraft:cracked_stone_bricks", 0.30],
                    ],
                    "texturing": {
                        "mix_intensity": 0.30,
                        "cluster_strength": 0.4,
                        "gradient_strength": 0.85,
                        "gradient_length": 4.0,
                        "gradient_direction": "opening_distance",
                    },
                }
            ],
        },
        "buildings": [
            {
                "id": "house",
                "origin": [0, 0],
                "size": [11, 9],
                "facing": "south",
                "roles": {"wall": "minecraft:stone_bricks"},
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                            {"host": "south", "type": "opening.recessed_window", "u": 2, "v": 2},
                        ],
                    }
                ],
            }
        ],
    }
    res = compile_authoring_ir(ir)
    assert any(
        c.kind == "opening" or c.kind.startswith(("door_", "window_")) for c in res.clearances
    )
    wall_cells = [
        (pos, st)
        for pos, st in res.volume
        if res.volume.attributes(pos).role == "wall" and st.id in ("minecraft:stone_bricks", "minecraft:cracked_stone_bricks")
    ]
    assert len(wall_cells) > 20
    cracked = [p for p, st in wall_cells if st.id == "minecraft:cracked_stone_bricks"]
    assert abs(len(cracked) / len(wall_cells) - 0.30) <= 1.0 / (2.0 * len(wall_cells)) + 1e-9


# ---------------------------------------------------------------------------
# 3. cluster_strength 単調増加 + グラデーション共存 + g_s=1.0 人工帯防止
# ---------------------------------------------------------------------------


def test_cluster_strength_monotonic_autocorrelation_and_no_artificial_bands() -> None:
    corrs: list[float] = []
    for c_val in (0.0, 0.5, 1.0):
        vol = _make_wall(36, 18)
        shader = MaterialShader(
            name=f"cluster_{c_val}",
            rules=(
                MaterialLayerRule(
                    name="wall",
                    target_blocks=("minecraft:stone_bricks",),
                    base_layers=(
                        ("minecraft:stone_bricks", 0.65),
                        ("minecraft:andesite", 0.35),
                    ),
                    texturing=TexturingParams(
                        mix_intensity=0.35,
                        cluster_strength=c_val,
                        cluster_size=8.0,
                        gradient_strength=0.0,
                    ),
                ),
            ),
        )
        apply_material_shader(vol, shader, seed=101)
        grid = np.array(
            [
                [1 if vol.get(Vec3(x, y, 1)).id == "minecraft:andesite" else 0 for x in range(36)]  # type: ignore[union-attr]
                for y in range(18)
            ],
            dtype=np.int32,
        )
        corrs.append(_adjacency_match_rate(grid))

    assert corrs[0] < corrs[1] < corrs[2], f"空間自己相関が単調増加すべき: {corrs}"
    assert corrs[2] - corrs[0] >= 0.25

    # g_s = 1.0（垂直勾配）で同一高さ行のタイブレークが座標順の人工帯（左端だけ偏る等）を作らないこと
    vol_gs1 = _make_wall(40, 10)
    shader_gs1 = MaterialShader(
        name="gs1_tiebreak",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.65),
                    ("minecraft:andesite", 0.35),
                ),
                texturing=TexturingParams(
                    mix_intensity=0.35,
                    cluster_strength=0.0,
                    gradient_strength=1.0,
                    gradient_length=10.0,
                    gradient_direction=GradientDirectionSpec(kind="vertical"),
                ),
            ),
        ),
    )
    apply_material_shader(vol_gs1, shader_gs1, seed=77)
    # 境界行 y=3（0..2 が 120 セル、目標 140 セルなので y=3 に 20 セル配分）
    boundary_row = [
        1 if vol_gs1.get(Vec3(x, 3, 1)).id == "minecraft:andesite" else 0  # type: ignore[union-attr]
        for x in range(40)
    ]
    assert sum(boundary_row) == 20
    # 座標順の人工帯なら先頭20個がすべて1・後半20個がすべて0になる。ジッタにより左右両側に分散すること。
    left_half = sum(boundary_row[:20])
    right_half = sum(boundary_row[20:])
    assert left_half > 2 and right_half > 2, f"座標順の人工帯が発生: left={left_half}, right={right_half}"


# ---------------------------------------------------------------------------
# 4. 厳密比率保証・木口ガード後比率維持・K==1 診断・RegionTile ビット完全一致
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("c_val", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("g_s", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("seed", [1, 42])
def test_monolithic_exact_ratio_guarantee_across_params(c_val: float, g_s: float, seed: int) -> None:
    vol = _make_wall(21, 11)  # N = 231 (奇数で端数あり)
    n = 21 * 11
    m_target = 0.33
    shader = MaterialShader(
        name="exact_ratio",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.67),
                    ("minecraft:cracked_stone_bricks", 0.20),
                    ("minecraft:andesite", 0.13),
                ),
                texturing=TexturingParams(
                    mix_intensity=m_target,
                    cluster_strength=c_val,
                    cluster_size=6.0,
                    gradient_strength=g_s,
                    gradient_length=6.0,
                    gradient_direction=GradientDirectionSpec(kind="vertical"),
                ),
            ),
        ),
    )
    apply_material_shader(vol, shader, seed=seed)
    non_prim = sum(
        1
        for y in range(11)
        for x in range(21)
        if vol.get(Vec3(x, y, 1)).id != "minecraft:stone_bricks"  # type: ignore[union-attr]
    )
    m_hat = non_prim / float(n)
    assert abs(m_hat - m_target) <= 1.0 / (2.0 * n) + 1e-12


def test_ratio_preserved_after_end_grain_guard_and_k1_diagnostic() -> None:
    # 1. 完全版 BlockIndex: 木口ガードで左右端 (x=0, x=19) は stripped_oak_wood へ直接昇格し木口非露出かつ全体比率 0.30 厳密維持
    vol = _make_wall(20, 10, block_id="minecraft:oak_planks", face="south")
    n = 200
    shader = MaterialShader(
        name="wood_guard_ratio",
        rules=(
            MaterialLayerRule(
                name="wood_wall",
                target_blocks=("minecraft:oak_planks",),
                base_layers=(
                    ("minecraft:oak_planks", 0.70),
                    ("minecraft:stripped_oak_log", 0.30),
                ),
                texturing=TexturingParams(
                    mix_intensity=0.30,
                    cluster_strength=0.7,
                    cluster_size=6.0,
                ),
            ),
        ),
    )
    apply_material_shader(vol, shader, seed=19)
    non_prim = 0
    for y in range(10):
        for x in range(20):
            st = vol.get(Vec3(x, y, 1))
            assert st is not None
            if x in (0, 19):
                # 端面が空気露出するため木口材 stripped_oak_log は配置されない（oak_planks または stripped_oak_wood）
                assert st.id in ("minecraft:oak_planks", "minecraft:stripped_oak_wood")
            if st.id != "minecraft:oak_planks":
                assert st.get("axis") == "x"
                non_prim += 1
    assert abs(non_prim / float(n) - 0.30) <= 1.0 / (2.0 * n) + 1e-12

    # 2. 6 面同質材不在の stripped_bamboo_block: 左右端は元板材を維持しつつ全体比率 0.30 を厳密維持
    vol_bamboo = _make_wall(20, 10, block_id="minecraft:bamboo_planks", face="south")
    shader_bamboo = MaterialShader(
        name="bamboo_guard_ratio",
        rules=(
            MaterialLayerRule(
                name="bamboo_wall",
                target_blocks=("minecraft:bamboo_planks",),
                base_layers=(
                    ("minecraft:bamboo_planks", 0.70),
                    ("minecraft:stripped_bamboo_block", 0.30),
                ),
                texturing=TexturingParams(
                    mix_intensity=0.30,
                    cluster_strength=0.7,
                    cluster_size=6.0,
                ),
            ),
        ),
    )
    apply_material_shader(vol_bamboo, shader_bamboo, seed=19)
    non_prim_bamboo = 0
    for y in range(10):
        for x in range(20):
            st = vol_bamboo.get(Vec3(x, y, 1))
            assert st is not None
            if x in (0, 19):
                assert st.id == "minecraft:bamboo_planks"
            if st.id != "minecraft:bamboo_planks":
                assert st.get("axis") == "x"
                non_prim_bamboo += 1
    assert abs(non_prim_bamboo / float(n) - 0.30) <= 1.0 / (2.0 * n) + 1e-12

    # K == 1 かつ mix_intensity > 0 -> 変化材ゼロ＋診断通知 MIX_NO_VARIATIONS_AVAILABLE
    vol_k1 = _make_wall(10, 6)
    shader_k1 = MaterialShader(
        name="k1_only",
        rules=(
            MaterialLayerRule(
                name="single",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(("minecraft:stone_bricks", 1.0),),
                texturing=TexturingParams(mix_intensity=0.40),
            ),
        ),
    )
    report = apply_material_shader(vol_k1, shader_k1, seed=5)
    assert report.replaced_cells == 0
    assert any(d.get("code") == "MIX_NO_VARIATIONS_AVAILABLE" for d in report.diagnostics)


def test_region_tile_bit_exact_for_ratio_thresholds_and_single_pass_streaming() -> None:
    def _build_scene() -> RegionVolume:
        vol = _make_wall(20, 12, z=2, z_depth=5)
        for x in range(20):
            vol.set(Vec3(x, 0, 2), BlockState.of("minecraft:cobblestone"), CellAttributes(role="foundation", face="south"))
        return vol

    shader = MaterialShader(
        name="tile_texturing",
        rules=(
            MaterialLayerRule(
                name="wall_bnd",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.65),
                    ("minecraft:cracked_stone_bricks", 0.20),
                    ("minecraft:andesite", 0.15),
                ),
                texturing=TexturingParams(
                    mix_intensity=0.35,
                    cluster_strength=0.65,
                    cluster_size=7.0,
                    gradient_strength=0.55,
                    gradient_length=4.0,
                    gradient_direction=GradientDirectionSpec(kind="boundary_distance"),
                    gradient_wave_strength=0.25,
                    gradient_wave_length=6.0,
                ),
            ),
        ),
    )
    halo = shader_required_halo(shader)
    assert halo == math.ceil(4.0 * 1.25) + 1

    # 1. ratio_thresholds 共有時: 一括とタイル分割がビット完全一致＋厳密比率
    mono = _build_scene()
    bounds = mono.region
    thresholds = compute_rule_ratio_thresholds(mono, shader, seed=2026)
    assert "wall_bnd" in thresholds

    apply_material_shader(
        RegionTile(bounds, mono, bounds),
        shader,
        seed=2026,
        ratio_thresholds=thresholds,
    )
    expected = _snapshot_cells(mono, bounds)

    tiled_merged: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
    for y0 in range(0, 12, 6):
        y1 = min(y0 + 5, 11)
        for x0 in range(0, 20, 7):
            x1 = min(x0 + 6, 19)
            core = AABB(Vec3(x0, y0, 0), Vec3(x1, y1, 4))
            padded = AABB(
                Vec3.max(core.min - Vec3(halo, halo, halo), bounds.min),
                Vec3.min(core.max + Vec3(halo, halo, halo), bounds.max),
            )
            sub = _build_scene().crop(padded)
            apply_material_shader(
                RegionTile(core, sub, bounds),
                shader,
                seed=2026,
                ratio_thresholds=thresholds,
            )
            tiled_merged.update(_snapshot_cells(sub, core))
    assert tiled_merged == expected

    # 2. 単一パス RegionTile ストリーミング: 異なるタイル分割（2x2 vs 3x2）でビット完全一致
    def _run_streaming(step_x: int, step_y: int) -> dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]]:
        merged: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
        for y0 in range(0, 12, step_y):
            y1 = min(y0 + step_y - 1, 11)
            for x0 in range(0, 20, step_x):
                x1 = min(x0 + step_x - 1, 19)
                core = AABB(Vec3(x0, y0, 0), Vec3(x1, y1, 4))
                padded = AABB(
                    Vec3.max(core.min - Vec3(halo, halo, halo), bounds.min),
                    Vec3.min(core.max + Vec3(halo, halo, halo), bounds.max),
                )
                sub = _build_scene().crop(padded)
                apply_material_shader(RegionTile(core, sub, bounds), shader, seed=2026)
                merged.update(_snapshot_cells(sub, core))
        return merged

    assert _run_streaming(10, 6) == _run_streaming(7, 4)


# ---------------------------------------------------------------------------
# 5. 7 評価機能エンジン（正例 & 全 7 項目の意図的反証フィクスチャ）
# ---------------------------------------------------------------------------


def test_seven_metrics_positive_case_passes_with_high_scores() -> None:
    vol = _make_wall(24, 14)
    tex = TexturingParams(
        mix_intensity=0.28,
        cluster_strength=0.75,
        cluster_size=8.0,
        gradient_strength=0.0,
    )
    shader = MaterialShader(
        name="good_stone",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.72),
                    ("minecraft:cracked_stone_bricks", 0.16),
                    ("minecraft:andesite", 0.12),
                ),
                texturing=tex,
            ),
        ),
    )
    apply_material_shader(vol, shader, seed=42)
    report: TexturingQualityReport = evaluate_texturing_quality(
        vol,
        primary_block="minecraft:stone_bricks",
        texturing=tex,
        target_weights={
            "minecraft:stone_bricks": 0.72,
            "minecraft:cracked_stone_bricks": 0.16,
            "minecraft:andesite": 0.12,
        },
        viewing_distance=16.0,
    )
    assert report.passed is True, f"正例が不合格になりました: {report.to_dict()}"
    assert report.overall_score >= 0.85
    assert report.mixing_ratio_score >= 0.95
    assert report.local_density_score >= 0.80
    assert report.isolation_score >= 0.75
    assert report.multi_resolution_score >= 0.80
    assert report.boundary_score >= 0.85
    assert report.primary_dominance_score >= 0.85
    assert report.correlation_adjusted_score >= 0.80
    assert report.correlation_discount > 0.0


def test_seven_metrics_falsification_fixtures() -> None:
    # (1) 混合比率逸脱 + TV 距離
    vol_ratio = _make_wall(20, 10)
    for y in range(10):
        for x in range(15):  # 75% を変化材に
            vol_ratio.set(Vec3(x, y, 1), BlockState.of("minecraft:andesite"), CellAttributes(role="wall"))
    rep_ratio = evaluate_texturing_quality(
        vol_ratio,
        primary_block="minecraft:stone_bricks",
        texturing=TexturingParams(mix_intensity=0.25),
        target_weights={"minecraft:stone_bricks": 0.75, "minecraft:andesite": 0.25},
    )
    assert rep_ratio.passed is False
    assert rep_ratio.mixing_ratio_score < 0.30
    assert rep_ratio.total_variation_distance is not None and rep_ratio.total_variation_distance > 0.45

    # (2) 局所集中ホットスポット（全体比率 0.25 だが左上に 100% 集中）
    vol_hs = _make_wall(20, 10)
    for y in range(5):
        for x in range(10):
            vol_hs.set(Vec3(x, y, 1), BlockState.of("minecraft:andesite"), CellAttributes(role="wall"))
    rep_hs = evaluate_texturing_quality(
        vol_hs,
        primary_block="minecraft:stone_bricks",
        texturing=TexturingParams(mix_intensity=0.25, cluster_strength=0.1, cluster_size=4.0),
    )
    assert len(rep_hs.hotspots) > 0
    assert rep_hs.local_density_score < 0.65

    # (3) 孤立ブロック: c=0 微差材は許容 / c=0 高コントラスト単独異物は検出 / c=1 孤立も検出
    vol_iso_subtle = _make_wall(16, 10)
    for y in range(0, 10, 2):
        for x in range(0, 16, 2):
            vol_iso_subtle.set(Vec3(x, y, 1), BlockState.of("minecraft:andesite"), CellAttributes(role="wall"))
    rep_iso_c0_subtle = evaluate_texturing_quality(
        vol_iso_subtle,
        primary_block="minecraft:stone_bricks",
        texturing=TexturingParams(mix_intensity=0.25, cluster_strength=0.0),
    )
    assert rep_iso_c0_subtle.isolation_score >= 0.95

    vol_iso_outlier = _make_wall(16, 10)
    for y in range(0, 10, 2):
        for x in range(0, 16, 2):
            vol_iso_outlier.set(Vec3(x, y, 1), BlockState.of("minecraft:obsidian"), CellAttributes(role="wall"))
    rep_iso_c0_outlier = evaluate_texturing_quality(
        vol_iso_outlier,
        primary_block="minecraft:stone_bricks",
        texturing=TexturingParams(mix_intensity=0.25, cluster_strength=0.0),
    )
    assert rep_iso_c0_outlier.isolation_score < 0.70

    rep_iso_c1 = evaluate_texturing_quality(
        vol_iso_subtle,
        primary_block="minecraft:stone_bricks",
        texturing=TexturingParams(mix_intensity=0.25, cluster_strength=1.0),
    )
    assert rep_iso_c1.isolation_score < 0.30

    # (4) 遠景斑点（短辺 2 の細長い面でも 2x2 / 2x4 ダウンサンプルで検出）
    vol_mottle = _make_wall(16, 2)
    for y in range(2):
        for x in range(16):
            if (x // 4) % 2 == 0:
                vol_mottle.set(Vec3(x, y, 1), BlockState.of("minecraft:snow_block"), CellAttributes(role="wall"))
            else:
                vol_mottle.set(Vec3(x, y, 1), BlockState.of("minecraft:obsidian"), CellAttributes(role="wall"))
    rep_mottle = evaluate_texturing_quality(
        vol_mottle,
        primary_block="minecraft:snow_block",
        viewing_distance=24.0,
    )
    assert rep_mottle.multi_resolution_score < 0.45

    # (5) 境界評価: 年輪木口露出 + 異種木目直交 + 同一 ID 異軸衝突
    vol_bnd = _make_wall(12, 6, block_id="minecraft:oak_planks")
    # 端に axis=x の oak_log（端面が空気露出 -> 年輪木口露出）
    vol_bnd.set(Vec3(0, 2, 1), BlockState.parse("minecraft:oak_log[axis=x]"), CellAttributes(role="wall"))
    # 内側に axis=y の oak_log（oak_planks と木目直交＋隣接 axis=x と同 ID 異軸衝突）
    vol_bnd.set(Vec3(5, 2, 1), BlockState.parse("minecraft:oak_log[axis=y]"), CellAttributes(role="wall"))
    vol_bnd.set(Vec3(6, 2, 1), BlockState.parse("minecraft:oak_log[axis=x]"), CellAttributes(role="wall"))
    rep_bnd = evaluate_texturing_quality(vol_bnd, primary_block="minecraft:oak_planks")
    assert len(rep_bnd.end_grain_exposed_cells) >= 1
    assert rep_bnd.grain_conflict_edges >= 2
    assert rep_bnd.passed is False
    assert rep_bnd.boundary_score < 0.90

    # (6) 主材質支配性: 喪失反証 vs m=0.50 実現可能支配性の正例
    vol_lost = _make_wall(20, 10)
    for y in range(10):
        for x in range(14):  # 70% を高コントラスト異材へ置換 -> 主材質喪失
            vol_lost.set(Vec3(x, y, 1), BlockState.of("minecraft:deepslate_bricks"), CellAttributes(role="wall"))
    rep_lost = evaluate_texturing_quality(
        vol_lost,
        primary_block="minecraft:stone_bricks",
        texturing=TexturingParams(mix_intensity=0.30),
    )
    assert rep_lost.primary_dominance_score < 0.60

    # m=0.50 の 2 素材指定時: 比率厳守と矛盾せず実現可能な支配性として高スコア合格
    vol_m50 = _make_wall(20, 10)
    tex_m50 = TexturingParams(mix_intensity=0.50, cluster_strength=0.75, cluster_size=8.0)
    sh_m50 = MaterialShader(
        name="m50_ok",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.50),
                    ("minecraft:cracked_stone_bricks", 0.50),
                ),
                texturing=tex_m50,
            ),
        ),
    )
    apply_material_shader(vol_m50, sh_m50, seed=12)
    rep_m50 = evaluate_texturing_quality(
        vol_m50,
        primary_block="minecraft:stone_bricks",
        texturing=tex_m50,
    )
    assert rep_m50.passed is True, f"m=0.50 正例が不合格: {rep_m50.to_dict()}"
    assert rep_m50.primary_dominance_score >= 0.85

    # (7) 相関補正: 複数仕上げ属性が同時に異なるペアで correlation_discount > 0
    vol_corr = _make_wall(12, 6, block_id="minecraft:stone_bricks")
    for y in range(6):
        for x in range(6, 12):
            vol_corr.set(Vec3(x, y, 1), BlockState.of("minecraft:cobblestone"), CellAttributes(role="wall"))
    rep_corr = evaluate_texturing_quality(vol_corr, primary_block="minecraft:stone_bricks")
    assert rep_corr.correlation_discount > 0.0
    assert 0.0 <= rep_corr.correlation_adjusted_score <= 1.0


# ---------------------------------------------------------------------------
# 6. Astra 重点監査 7 件の回帰テスト
# ---------------------------------------------------------------------------


def test_regression_1_ratio_thresholds_tiled_matches_monolithic_with_wood_guard_and_structural_axis() -> None:
    """指摘1回帰: 木口ガード・構造軸保護が効く壁面でも compute_rule_ratio_thresholds + RegionTile 分割が一括とビット完全一致＆厳密比率。"""
    def _build_wood_scene() -> RegionVolume:
        vol = _make_wall(18, 10, block_id="minecraft:oak_planks", face="south", z=1, z_depth=3)
        # 一部に構造軸柱ロールを配置（構造軸保護対象）
        for y in range(10):
            vol.set(
                Vec3(9, y, 1),
                BlockState.parse("minecraft:oak_planks"),
                CellAttributes(role="pillar", element="pillar", face="south"),
                source_id=f"pillar.{y}",
            )
        return vol

    shader = MaterialShader(
        name="wood_guard_tiled",
        rules=(
            MaterialLayerRule(
                name="wood_wall",
                target_blocks=("minecraft:oak_planks",),
                base_layers=(
                    ("minecraft:oak_planks", 0.65),
                    ("minecraft:stripped_oak_log", 0.20),
                    ("minecraft:stripped_oak_wood", 0.15),
                ),
                texturing=TexturingParams(
                    mix_intensity=0.35,
                    cluster_strength=0.6,
                    cluster_size=6.0,
                ),
            ),
        ),
    )
    halo = shader_required_halo(shader)
    assert halo >= 1

    mono = _build_wood_scene()
    bounds = mono.region
    thresholds = compute_rule_ratio_thresholds(mono, shader, seed=31)
    apply_material_shader(RegionTile(bounds, mono, bounds), shader, seed=31)
    expected = _snapshot_cells(mono, bounds)

    # 厳密比率確認
    n = 18 * 10
    non_prim = sum(
        1
        for y in range(10)
        for x in range(18)
        if mono.get(Vec3(x, y, 1)).id != "minecraft:oak_planks"  # type: ignore[union-attr]
    )
    assert abs(non_prim / float(n) - 0.35) <= 1.0 / (2.0 * n) + 1e-12

    # タイル分割適用が ratio_thresholds 共有で一括とビット完全一致
    merged: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
    for y0 in range(0, 10, 5):
        y1 = min(y0 + 4, 9)
        for x0 in range(0, 18, 6):
            x1 = min(x0 + 5, 17)
            core = AABB(Vec3(x0, y0, 0), Vec3(x1, y1, 2))
            padded = AABB(
                Vec3.max(core.min - Vec3(halo, halo, halo), bounds.min),
                Vec3.min(core.max + Vec3(halo, halo, halo), bounds.max),
            )
            sub = _build_wood_scene().crop(padded)
            apply_material_shader(
                RegionTile(core, sub, bounds),
                shader,
                seed=31,
                ratio_thresholds=thresholds,
            )
            merged.update(_snapshot_cells(sub, core))
    assert merged == expected


def test_regression_2_multi_material_wood_guard_exact_counts_and_deficit_redistribution() -> None:
    """指摘2回帰: 複数木材バリエーション（木口制約あり＋非互換候補混入）でも実素材 ID 基準の目標個数と総混合比率を維持する。"""
    # 幅 12 × 高さ 8 = 96 セル。x=0, x=11 の 16 セルは端面露出で stripped_oak_log 不可
    vol = _make_wall(12, 8, block_id="minecraft:oak_planks", face="south")
    n = 96
    shader = MaterialShader(
        name="multi_wood_exact",
        rules=(
            MaterialLayerRule(
                name="wood_multi",
                target_blocks=("minecraft:oak_planks",),
                base_layers=(
                    ("minecraft:oak_planks", 0.50),
                    ("minecraft:stripped_oak_log", 0.25),
                    ("minecraft:stripped_oak_wood", 0.15),
                    ("minecraft:oak_wood", 0.10),
                ),
                texturing=TexturingParams(
                    mix_intensity=0.50,
                    cluster_strength=0.7,
                    cluster_size=6.0,
                ),
            ),
        ),
    )
    apply_material_shader(vol, shader, seed=55)
    counts: dict[str, int] = {}
    for y in range(8):
        for x in range(12):
            st = vol.get(Vec3(x, y, 1))
            assert st is not None
            if x in (0, 11):
                assert st.id != "minecraft:stripped_oak_log"
            counts[st.id] = counts.get(st.id, 0) + 1

    # 目標個数: total_var = 48 -> log=24, stripped_wood=14, oak_wood=10（最大剰余法）
    assert counts.get("minecraft:stripped_oak_log", 0) == 24
    assert counts.get("minecraft:stripped_oak_wood", 0) == 14
    assert counts.get("minecraft:oak_wood", 0) == 10
    non_prim = n - counts.get("minecraft:oak_planks", 0)
    assert abs(non_prim / float(n) - 0.50) <= 1.0 / (2.0 * n) + 1e-12

    # 制約が強すぎて stripped_oak_log が目標未満しか置けない極細壁（幅 3 × 高さ 10 = 30 セル、内側 10 セルのみ log 可）
    vol_narrow = _make_wall(3, 10, block_id="minecraft:oak_planks", face="south")
    sh_narrow = MaterialShader(
        name="narrow_redistribute",
        rules=(
            MaterialLayerRule(
                name="wood_narrow",
                target_blocks=("minecraft:oak_planks",),
                base_layers=(
                    ("minecraft:oak_planks", 0.40),
                    ("minecraft:stripped_oak_log", 0.45),  # 目標 14 だが配置可能は最大 10
                    ("minecraft:stripped_oak_wood", 0.15),  # 不足 4 を再配分で吸収
                ),
                texturing=TexturingParams(mix_intensity=0.60, cluster_strength=0.5),
            ),
        ),
    )
    apply_material_shader(vol_narrow, sh_narrow, seed=8)
    narrow_counts: dict[str, int] = {}
    inner_non_primary = 0
    for y in range(10):
        for x in range(3):
            st = vol_narrow.get(Vec3(x, y, 1))
            assert st is not None
            if x in (0, 2):
                assert st.id != "minecraft:stripped_oak_log"
            elif st.id != "minecraft:oak_planks":
                inner_non_primary += 1
                assert st.id == "minecraft:stripped_oak_log"
            narrow_counts[st.id] = narrow_counts.get(st.id, 0) + 1
    assert narrow_counts.get("minecraft:oak_planks", 0) == 12
    assert narrow_counts.get("minecraft:stripped_oak_log", 0) == inner_non_primary
    assert 1 <= narrow_counts.get("minecraft:stripped_oak_log", 0) <= 10
    assert narrow_counts.get("minecraft:stripped_oak_wood", 0) == 18 - inner_non_primary
    assert narrow_counts.get("minecraft:stripped_oak_wood", 0) > 4


def test_regression_3_constant_tied_latent_field_strict_ratio_monolithic_and_tiled() -> None:
    """指摘3回帰: cluster_strength=1.0, cluster_size=1.0, gradient_strength=0.0 の定数同値場でも厳密比率＆タイル完全一致。"""
    shader = MaterialShader(
        name="tied_constant",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.65),
                    ("minecraft:cracked_stone_bricks", 0.20),
                    ("minecraft:andesite", 0.15),
                ),
                texturing=TexturingParams(
                    mix_intensity=0.35,
                    cluster_strength=1.0,
                    cluster_size=1.0,
                    gradient_strength=0.0,
                ),
            ),
        ),
    )
    mono = _make_wall(16, 10)
    bounds = mono.region
    n = 160
    thresholds = compute_rule_ratio_thresholds(mono, shader, seed=123)
    apply_material_shader(RegionTile(bounds, mono, bounds), shader, seed=123)
    expected = _snapshot_cells(mono, bounds)

    non_prim = sum(
        1
        for y in range(10)
        for x in range(16)
        if mono.get(Vec3(x, y, 1)).id != "minecraft:stone_bricks"  # type: ignore[union-attr]
    )
    assert abs(non_prim / float(n) - 0.35) <= 1.0 / (2.0 * n) + 1e-12

    merged: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
    for y0 in range(0, 10, 5):
        y1 = min(y0 + 4, 9)
        for x0 in range(0, 16, 8):
            x1 = min(x0 + 7, 15)
            core = AABB(Vec3(x0, y0, 0), Vec3(x1, y1, 2))
            sub = _make_wall(16, 10).crop(core)
            apply_material_shader(
                RegionTile(core, sub, bounds),
                shader,
                seed=123,
                ratio_thresholds=thresholds,
            )
            merged.update(_snapshot_cells(sub, core))
    assert merged == expected


def test_regression_4_copper_oxidation_with_all_rules_having_texturing() -> None:
    """指摘4回帰: 全ルールに texturing が設定され銅酸化ルールを含む場合でも例外なく適用できること。"""
    from worldforge.ir.shaders import CopperOxidationRule

    vol = _make_wall(10, 6)
    for x in range(10):
        vol.set(Vec3(x, 5, 1), BlockState.of("minecraft:copper_block"), CellAttributes(role="roof"))

    shader = MaterialShader(
        name="copper_plus_texturing",
        rules=(
            MaterialLayerRule(
                name="roof_copper",
                target_blocks=("minecraft:copper_block",),
                copper_oxidation=CopperOxidationRule(intensity=0.6, waxed=True),
                texturing=TexturingParams(mix_intensity=0.3),
            ),
            MaterialLayerRule(
                name="wall_stone",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.70),
                    ("minecraft:andesite", 0.30),
                ),
                texturing=TexturingParams(mix_intensity=0.30, cluster_strength=0.6),
            ),
        ),
    )
    report = apply_material_shader(vol, shader, seed=42)
    assert report.evaluated_cells == 60
    assert report.replaced_cells > 0


def test_regression_5_palette_resolver_propagates_texturing_params_to_shader() -> None:
    """指摘5回帰: PaletteIntent / SlotIntent の TexturingParams が生成 MaterialLayerRule.texturing へ伝播すること。"""
    from worldforge.ir.palette_resolver import PaletteIntent, SlotIntent, resolve_material_palette

    wall_tex = TexturingParams(
        mix_intensity=0.32,
        cluster_strength=0.65,
        cluster_size=9.0,
        gradient_strength=0.45,
        gradient_length=5.0,
        gradient_direction=GradientDirectionSpec(kind="ground_distance"),
    )
    global_tex = TexturingParams(mix_intensity=0.20, cluster_strength=0.80)

    resolved = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            texturing=global_tex,
            wall=SlotIntent(texturing=wall_tex),
        )
    )
    shader = resolved.to_material_shader()
    rules_by_name = {r.name: r for r in shader.rules}
    assert rules_by_name["wall_material"].texturing == wall_tex
    assert rules_by_name["foundation_material"].texturing == global_tex
    assert rules_by_name["roof_material"].texturing == global_tex

    # texturing 未指定時は非銅全ルールへ既定マイクロパッチ TexturingParams を自動付与する
    default_resolved = resolve_material_palette(PaletteIntent(theme="medieval"))
    default_shader = default_resolved.to_material_shader()
    for rule in default_shader.rules:
        if rule.copper_oxidation is not None:
            assert rule.texturing is None
        else:
            assert rule.texturing is not None
            assert rule.texturing.cluster_size == 4.0
            assert 0.08 <= rule.texturing.cluster_strength <= 0.30
            assert rule.texturing.cluster_strength_explicit is False


def test_regression_6_l_corner_wall_plane_split_and_non_pow2_edge_blotch_detection() -> None:
    """指摘6回帰: L字コーナー壁が各面 intact に評価され合格すること＋非2の累乗(15x9)端数エッジの斑点が検出されること。"""
    # L字コーナー壁: 北面 (z=1, x=1..12, y=0..7) + 東面 (x=12, z=2..12, y=0..7)
    bounds = AABB(Vec3(0, 0, 0), Vec3(13, 8, 13))
    vol_l = RegionVolume(bounds)
    for y in range(8):
        for x in range(1, 13):
            vol_l.set(
                Vec3(x, y, 1),
                BlockState.of("minecraft:stone_bricks"),
                CellAttributes(role="wall", face="north"),
            )
        for z in range(2, 13):
            vol_l.set(
                Vec3(12, y, z),
                BlockState.of("minecraft:stone_bricks"),
                CellAttributes(role="wall", face="east"),
            )

    tex_l = TexturingParams(mix_intensity=0.25, cluster_strength=0.80, cluster_size=7.0)
    sh_l = MaterialShader(
        name="l_corner",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.75),
                    ("minecraft:cracked_stone_bricks", 0.15),
                    ("minecraft:andesite", 0.10),
                ),
                texturing=tex_l,
            ),
        ),
    )
    apply_material_shader(vol_l, sh_l, seed=42)
    rep_l = evaluate_texturing_quality(
        vol_l,
        primary_block="minecraft:stone_bricks",
        params=tex_l,
    )
    assert rep_l.details["planeCount"] == 2
    assert rep_l.passed is True, f"正常L字壁が不合格: {rep_l.to_dict()}"
    assert rep_l.overall_score >= 0.85

    # 非 2 の累乗寸法 (15x9) の端数エッジ (x=14, y=8) に高コントラスト斑点を配置
    vol_clean = _make_wall(15, 9, block_id="minecraft:stone_bricks")
    vol_edge_blotch = _make_wall(15, 9, block_id="minecraft:stone_bricks")
    for y in range(9):
        vol_edge_blotch.set(Vec3(14, y, 1), BlockState.of("minecraft:obsidian"), CellAttributes(role="wall"))
    for x in range(15):
        vol_edge_blotch.set(Vec3(x, 8, 1), BlockState.of("minecraft:obsidian"), CellAttributes(role="wall"))

    rep_clean = evaluate_texturing_quality(vol_clean, primary_block="minecraft:stone_bricks", viewing_distance=24.0)
    rep_edge = evaluate_texturing_quality(vol_edge_blotch, primary_block="minecraft:stone_bricks", viewing_distance=24.0)
    assert rep_edge.details["farScore"] < rep_clean.details["farScore"] - 0.10
    assert rep_edge.multi_resolution_score < rep_clean.multi_resolution_score - 0.10


def test_regression_7_auto_gradient_expected_density_without_explicit_prob_map() -> None:
    """指摘7回帰: gradient_strength=0.8 の垂直/地面グラデーション壁を expected_non_primary_prob=None で高スコア合格させる。"""
    for kind in ("vertical", "ground_distance"):
        vol = _make_wall(24, 12, block_id="minecraft:stone_bricks")
        tex = TexturingParams(
            mix_intensity=0.35,
            cluster_strength=0.65,
            cluster_size=7.0,
            gradient_strength=0.80,
            gradient_length=8.0,
            gradient_direction=GradientDirectionSpec(kind=kind),  # type: ignore[arg-type]
        )
        shader = MaterialShader(
            name=f"grad_{kind}",
            rules=(
                MaterialLayerRule(
                    name="wall",
                    target_blocks=("minecraft:stone_bricks",),
                    base_layers=(
                        ("minecraft:stone_bricks", 0.65),
                        ("minecraft:cracked_stone_bricks", 0.20),
                        ("minecraft:andesite", 0.15),
                    ),
                    texturing=tex,
                ),
            ),
        )
        apply_material_shader(vol, shader, seed=42, ground_height=0)
        rep = evaluate_texturing_quality(
            vol,
            primary_block="minecraft:stone_bricks",
            params=tex,
            expected_non_primary_prob=None,
            ground_height=0,
        )
        assert rep.passed is True, f"{kind} グラデーション壁が不合格: {rep.to_dict()}"
        assert rep.local_density_score >= 0.80
        assert rep.multi_resolution_score >= 0.80
        assert rep.overall_score >= 0.85
