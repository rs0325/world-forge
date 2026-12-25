"""C1 単体テスト: 両端支持アーチ・合掌屋根・螺旋階段の精密除外と負例回帰防止・B1/B4 接地支持アンカー。"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from worldforge.ir import AUTHORING_IR_VERSION, compile_authoring_ir
from worldforge.ir.compound_roof import CompoundRoofSpec, RoofWing, compile_compound_roof
from worldforge.ir.primitives import generate_arch, generate_spiral_stairs
from worldforge.model import BlockState, Vec3
from worldforge.storage import BlockVolume
from worldforge.verify import analyze_cantilever, detect_cantilever_and_column_violations


def _build_shell_for_wings(
    wings: Sequence[RoofWing],
    *,
    ground_y: int = 0,
    wall_height: int = 4,
) -> BlockVolume:
    """内部柱なしの外壁・基礎・床シェルを BlockVolume へ構築する。"""
    vol = BlockVolume()
    footprint: set[tuple[int, int]] = set()
    for w in wings:
        for x in range(w.x0, w.x1 + 1):
            for z in range(w.z0, w.z1 + 1):
                footprint.add((x, z))

    foundation = BlockState.parse("minecraft:stone_bricks")
    wall = BlockState.parse("minecraft:oak_planks")
    floor = BlockState.parse("minecraft:oak_planks")

    for x, z in sorted(footprint):
        is_perimeter = any(
            (x + dx, z + dz) not in footprint
            for dx, dz in ((0, -1), (0, 1), (-1, 0), (1, 0))
        )
        if is_perimeter:
            vol.set(Vec3(x, ground_y, z), foundation, source_id="b.foundation")
            for y in range(ground_y + 1, ground_y + wall_height + 1):
                vol.set(Vec3(x, y, z), wall, source_id="b.walls")
        else:
            vol.set(Vec3(x, ground_y, z), floor, source_id="b.floor")
    return vol


# ---------------------------------------------------------------------------
# 1. 正常除外テスト: 両端支持アーチ・柱なし屋根・radius=2 螺旋階段
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch_type", ["semicircular", "pointed", "segmental"])
@pytest.mark.parametrize("span", [7, 9, 11, 13])
@pytest.mark.parametrize("normal", ["south", "east"])
def test_bilateral_arch_spans_7_to_13_zero_cantilever_violations(
    arch_type: str,
    span: int,
    normal: str,
) -> None:
    """スパン 7〜13 の両端支持アーチ（3種・X/Z両軸）が CANTILEVER_OVERLIMIT 0 件になり、元の distances は保持される。"""
    vol = BlockVolume()
    height = max(4, (span + 1) // 2 + 1)
    res = generate_arch(
        vol,
        Vec3(0, 0, 0),
        span=span,
        height=height,
        arch_type=arch_type,
        normal=normal,
        spring_height=1,
        source_id="hall.arch",
    )
    assert res.placed_cells

    analysis = analyze_cantilever(vol, ground_y=0)
    # 既存の distances 配列計算自体は不変（スパン >= 7 では中央付近が 3.0 超）
    assert float(analysis.distances.max()) > 3.0
    assert analysis.overlimit_cells == ()
    assert detect_cantilever_and_column_violations(vol, ground_y=0) == []


@pytest.mark.parametrize("span_z", [9, 11, 13])
def test_pillarless_gable_roof_spans_9_to_13_zero_cantilever_violations(span_z: int) -> None:
    """スパン 9〜13 の柱なし切妻屋根（IR コンパイル経由）が CANTILEVER_OVERLIMIT 0 件になる。"""
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "hall",
                "size": [13, span_z],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"host": "south", "type": "opening.framed_door", "u": 6},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    compiled = compile_authoring_ir(ir, target_stage="envelope_roof")
    viols = detect_cantilever_and_column_violations(
        compiled.volume,
        ground_y=0,
        normalized_ir=compiled.normalized_ir,
    )
    cantilever_viols = [v for v in viols if v.code == "CANTILEVER_OVERLIMIT"]
    assert cantilever_viols == []


@pytest.mark.parametrize("roof_type", ["hip", "irimoya"])
@pytest.mark.parametrize("span", [9, 11, 13])
def test_pillarless_hip_and_irimoya_roofs_spans_9_to_13_zero_violations(
    roof_type: str,
    span: int,
) -> None:
    """スパン 9〜13 の柱なし寄棟・入母屋屋根が CANTILEVER_OVERLIMIT 0 件になる。"""
    wings = (RoofWing(x0=0, z0=0, width=span + 3, depth=span, axis="x"),)
    vol = _build_shell_for_wings(wings, ground_y=0, wall_height=4)
    spec = CompoundRoofSpec(
        roof_type=roof_type,
        wings=wings,
        base_y=5,
        overhang=1,
        source_id="b.roof",
    )
    compile_compound_roof(vol, spec)

    analysis = analyze_cantilever(vol, ground_y=0)
    assert float(analysis.distances.max()) > 3.0
    assert analysis.overlimit_cells == ()
    assert detect_cantilever_and_column_violations(vol, ground_y=0) == []


@pytest.mark.parametrize("wing_span", [9, 11, 13])
def test_pillarless_l_shaped_roof_spans_9_to_13_zero_violations(wing_span: int) -> None:
    """スパン 9〜13 の柱なし L 字複合屋根が CANTILEVER_OVERLIMIT 0 件になる。"""
    w1 = RoofWing(x0=0, z0=0, width=wing_span + 4, depth=wing_span, axis="x")
    w2 = RoofWing(x0=0, z0=0, width=wing_span, depth=wing_span + 4, axis="z")
    wings = (w1, w2)
    vol = _build_shell_for_wings(wings, ground_y=0, wall_height=4)
    spec = CompoundRoofSpec(
        roof_type="gable_multi",
        wings=wings,
        base_y=5,
        overhang=1,
        source_id="b.roof",
    )
    compile_compound_roof(vol, spec)

    analysis = analyze_cantilever(vol, ground_y=0)
    assert float(analysis.distances.max()) > 3.0
    assert analysis.overlimit_cells == ()
    assert detect_cantilever_and_column_violations(vol, ground_y=0) == []


@pytest.mark.parametrize("clockwise", [True, False])
@pytest.mark.parametrize("handrail", [False, True])
def test_spiral_stairs_radius_2_zero_cantilever_violations(
    clockwise: bool,
    handrail: bool,
) -> None:
    """radius=2 の中心柱螺旋階段（手すり有無双方）が CANTILEVER_OVERLIMIT 0 件になる。"""
    vol = BlockVolume()
    generate_spiral_stairs(
        vol,
        Vec3(0, 0, 0),
        height=6,
        radius=2,
        clockwise=clockwise,
        handrail=handrail,
        source_id="tower.spiral_stairs",
    )

    analysis = analyze_cantilever(vol, ground_y=0)
    # 既存の Dijkstra 距離は (2, y, 2) で 4.0 を保持していること
    assert float(analysis.distances.max()) == pytest.approx(4.0)
    assert analysis.overlimit_cells == ()
    assert detect_cantilever_and_column_violations(vol, ground_y=0) == []


# ---------------------------------------------------------------------------
# 2. B1/B4 接地支持アンカー認識テスト
# ---------------------------------------------------------------------------


def test_b1_b4_grounded_supports_recognized_as_anchors_with_normalized_ir() -> None:
    """normalized_ir 指定時に B1 外フレーム柱礎・B4 基壇・煙突・副ボリュームが接地アンカーとして認識される。"""
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "manor",
                "size": [7, 7],
                "stories": [{"id": "s1", "height": 4}],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    compiled = compile_authoring_ir(ir, target_stage="structural_frame")
    vol = compiled.volume
    stone = BlockState.parse("minecraft:stone_bricks")
    log_y = BlockState.parse("minecraft:oak_log[axis=y]")

    # B1 外フレーム柱礎 (w=+1 の位置、y=0 接地) とその上の柱
    vol.set(Vec3(0, 0, -1), stone, source_id="manor.frame.base")
    vol.set(Vec3(0, 1, -1), log_y, source_id="manor.frame.pillars")
    vol.set(Vec3(0, 2, -1), log_y, source_id="manor.frame.pillars")

    # B4 接地基壇・接地煙突・接地ポーチ/下屋 (すべて y=0 接地)
    vol.set(Vec3(8, 0, 0), stone, source_id="manor.plinth")
    vol.set(Vec3(8, 0, 3), stone, source_id="manor.chimney.main")
    vol.set(Vec3(8, 1, 3), stone, source_id="manor.chimney.main")
    vol.set(Vec3(8, 0, 6), stone, source_id="manor.mass.porch")
    vol.set(Vec3(8, 1, 6), log_y, source_id="manor.mass.porch")

    analysis = analyze_cantilever(vol, ground_y=0, normalized_ir=compiled.normalized_ir)
    for pos in (
        Vec3(0, 0, -1),
        Vec3(0, 2, -1),
        Vec3(8, 0, 0),
        Vec3(8, 1, 3),
        Vec3(8, 1, 6),
    ):
        assert float(analysis.distances[analysis.pos_to_index[pos]]) == pytest.approx(0.0)
    assert detect_cantilever_and_column_violations(
        vol, ground_y=0, normalized_ir=compiled.normalized_ir
    ) == []


# ---------------------------------------------------------------------------
# 3. 厳格な負例テスト（回帰防止）
# ---------------------------------------------------------------------------


def test_negative_4_block_cantilever_beam_still_detected() -> None:
    """4 マス片持ち梁は確実に CANTILEVER_OVERLIMIT として検出される。"""
    vol = BlockVolume()
    stone = BlockState.parse("minecraft:stone_bricks")
    oak = BlockState.parse("minecraft:oak_planks")
    for y in range(4):
        vol.set(Vec3(0, y, 0), stone, source_id="wall.pillar")
    for x in range(1, 5):
        vol.set(Vec3(x, 3, 0), oak, source_id="beam.cantilever")

    viols = detect_cantilever_and_column_violations(vol, ground_y=0)
    assert len(viols) == 1
    assert viols[0].code == "CANTILEVER_OVERLIMIT"
    assert viols[0].cells == (Vec3(4, 3, 0),)


def test_negative_3_block_floating_eave_still_detected() -> None:
    """3 マス浮遊軒はフットプリント外・軒トークン双方で確実に CANTILEVER_OVERLIMIT 検出される。"""
    vol = BlockVolume()
    stone = BlockState.parse("minecraft:stone_bricks")
    oak = BlockState.parse("minecraft:oak_planks")
    for y in range(5):
        vol.set(Vec3(0, y, 0), stone, source_id="house.s1.walls.west")
    for x in range(1, 4):
        vol.set(Vec3(x, 4, 0), oak, source_id="house.roof.eave")

    viols = detect_cantilever_and_column_violations(vol, ground_y=0)
    assert len(viols) == 1
    assert viols[0].code == "CANTILEVER_OVERLIMIT"
    assert viols[0].source_id == "house.roof.eave"
    assert viols[0].cells == (Vec3(3, 4, 0),)


def test_negative_one_sided_half_arch_still_detected() -> None:
    """片側支持のみのアーチ（反対側の脚を欠落させた半アーチ）は確実に CANTILEVER_OVERLIMIT 検出される。"""
    full_vol = BlockVolume()
    generate_arch(
        full_vol,
        Vec3(0, 0, 0),
        span=9,
        height=6,
        arch_type="semicircular",
        normal="south",
        spring_height=1,
        source_id="broken.arch",
    )

    # 右側の脚 (x >= 5) をすべて除去して片側支持のみの半アーチにする
    half_vol = BlockVolume()
    for pos, state in full_vol:
        if pos.x <= 4:
            half_vol.set(pos, state, source_id=full_vol.source_id_at(pos))

    viols = detect_cantilever_and_column_violations(half_vol, ground_y=0)
    cantilever_viols = [v for v in viols if v.code == "CANTILEVER_OVERLIMIT"]
    assert len(cantilever_viols) == 1
    assert cantilever_viols[0].source_id == "broken.arch"
    assert any(c.x == 4 for c in cantilever_viols[0].cells)


def test_negative_center_pillar_5x5_flat_cantilever_floor_still_detected() -> None:
    """中心柱から 5×5 に広がる通常の水平片持ち床（角 (±2, ±2)・距離 4）は確実に CANTILEVER_OVERLIMIT 検出される。"""
    vol = BlockVolume()
    stone = BlockState.parse("minecraft:stone_bricks")
    planks = BlockState.parse("minecraft:oak_planks")

    # 中心柱 (0, 0..5, 0)
    for y in range(6):
        vol.set(Vec3(0, y, 0), stone, source_id="platform.flat")

    # y=3 に中心柱から 5×5 (-2..2, -2..2) の水平片持ち床を展開
    for dx in range(-2, 3):
        for dz in range(-2, 3):
            if dx == 0 and dz == 0:
                continue
            vol.set(Vec3(dx, 3, dz), planks, source_id="platform.flat")

    viols = detect_cantilever_and_column_violations(vol, ground_y=0)
    assert len(viols) == 1
    assert viols[0].code == "CANTILEVER_OVERLIMIT"
    assert viols[0].source_id == "platform.flat"
    expected_corners = {
        Vec3(-2, 3, -2),
        Vec3(-2, 3, 2),
        Vec3(2, 3, -2),
        Vec3(2, 3, 2),
    }
    assert set(viols[0].cells) == expected_corners


def test_negative_5x5_flat_floor_with_token_stairs_still_detected() -> None:
    """同一 sourceId にダミー階段を数段添えても、5×5 全面平坦床の角 (±2, ±2) は除外されず検出される。"""
    vol = BlockVolume()
    stone = BlockState.parse("minecraft:stone_bricks")
    planks = BlockState.parse("minecraft:oak_planks")
    stair_e = BlockState.parse("minecraft:oak_stairs[facing=east,half=bottom,shape=straight]")
    stair_s = BlockState.parse("minecraft:oak_stairs[facing=south,half=bottom,shape=straight]")

    for y in range(6):
        vol.set(Vec3(0, y, 0), stone, source_id="platform.mixed")
    # 異なる高さ・方位にダミー階段を添える
    vol.set(Vec3(1, 1, 0), stair_e, source_id="platform.mixed")
    vol.set(Vec3(0, 2, 1), stair_s, source_id="platform.mixed")

    # y=3 は 5×5 全面平坦床
    for dx in range(-2, 3):
        for dz in range(-2, 3):
            if dx == 0 and dz == 0:
                continue
            vol.set(Vec3(dx, 3, dz), planks, source_id="platform.mixed")

    viols = detect_cantilever_and_column_violations(vol, ground_y=0)
    assert len(viols) == 1
    assert viols[0].code == "CANTILEVER_OVERLIMIT"
    assert {
        Vec3(-2, 3, -2),
        Vec3(-2, 3, 2),
        Vec3(2, 3, -2),
        Vec3(2, 3, 2),
    }.issubset(set(viols[0].cells))


def test_negative_unsupported_hanging_column_still_detected_with_ir() -> None:
    """無支持吊り柱は normalized_ir ありでも UNSUPPORTED_COLUMN として確実に検出される。"""
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "house",
                "size": [7, 7],
                "stories": [{"id": "s1", "height": 4}],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    compiled = compile_authoring_ir(ir, target_stage="structural_frame")
    vol = compiled.volume
    log_y = BlockState.parse("minecraft:oak_log[axis=y]")
    oak = BlockState.parse("minecraft:oak_planks")

    # 梁からぶら下がる無支持柱 (y=2..3、直下 y=1 が空気)
    vol.set(Vec3(1, 4, 3), oak, source_id="house.s1.beam")
    vol.set(Vec3(2, 4, 3), oak, source_id="house.s1.beam")
    vol.set(Vec3(2, 3, 3), log_y, source_id="house.s1.hanging_column")
    vol.set(Vec3(2, 2, 3), log_y, source_id="house.s1.hanging_column")

    viols = detect_cantilever_and_column_violations(
        vol, ground_y=0, normalized_ir=compiled.normalized_ir
    )
    col_viols = [v for v in viols if v.code == "UNSUPPORTED_COLUMN"]
    assert len(col_viols) == 1
    assert col_viols[0].source_id == "house.s1.hanging_column"
    assert set(col_viols[0].cells) == {Vec3(2, 2, 3), Vec3(2, 3, 3)}


def test_negative_flat_beam_with_single_block_on_top_is_not_arch() -> None:
    """両端支持された平梁の中央に 1 ブロック乗せただけの負例はアーチとして免除されず検出される。"""
    vol = BlockVolume()
    stone = BlockState.parse("minecraft:stone_bricks")
    planks = BlockState.parse("minecraft:oak_planks")

    # 左右柱 x=0, x=11 (y=0..3) と平梁 x=1..10 (y=3)
    for y in range(4):
        vol.set(Vec3(0, y, 0), stone, source_id="beam.pillar")
        vol.set(Vec3(11, y, 0), stone, source_id="beam.pillar")
    for x in range(1, 11):
        vol.set(Vec3(x, 3, 0), planks, source_id="beam.flat")
    # 中央に 1 ブロックだけ載せても真のアーチ曲線ではない
    vol.set(Vec3(5, 4, 0), planks, source_id="beam.flat")

    viols = detect_cantilever_and_column_violations(vol, ground_y=0)
    assert len(viols) == 1
    assert viols[0].code == "CANTILEVER_OVERLIMIT"
    assert viols[0].source_id == "beam.flat"
    assert {Vec3(4, 3, 0), Vec3(5, 3, 0), Vec3(6, 3, 0), Vec3(7, 3, 0)}.issubset(set(viols[0].cells))


def test_negative_spiral_with_unrelated_protrusion_still_detected() -> None:
    """中心柱周囲に無関係な階段・張り出しを置いた負例は螺旋階段として免除されず検出される。"""
    vol = BlockVolume()
    stone = BlockState.parse("minecraft:stone_bricks")
    planks = BlockState.parse("minecraft:oak_planks")
    stair_e = BlockState.parse("minecraft:oak_stairs[facing=east,half=bottom,shape=straight]")
    stair_w = BlockState.parse("minecraft:oak_stairs[facing=west,half=bottom,shape=straight]")

    # 中心柱 (0, 0..5, 0)
    for y in range(6):
        vol.set(Vec3(0, y, 0), stone, source_id="fake.spiral")
    # 180° 飛びの無関係な階段（連続 CW/CCW 回転ではない）
    vol.set(Vec3(0, 1, -1), stair_e, source_id="fake.spiral")
    vol.set(Vec3(0, 2, 1), stair_w, source_id="fake.spiral")
    # y=2 に南西角 (-2, 2, 2) まで張り出す片持ち棚（マンハッタン距離 4）
    for pos in (
        Vec3(-1, 2, 0),
        Vec3(-2, 2, 0),
        Vec3(-2, 2, 1),
        Vec3(-2, 2, 2),
    ):
        vol.set(pos, planks, source_id="fake.spiral")

    viols = detect_cantilever_and_column_violations(vol, ground_y=0)
    assert len(viols) == 1
    assert viols[0].code == "CANTILEVER_OVERLIMIT"
    assert viols[0].source_id == "fake.spiral"
    assert Vec3(-2, 2, 2) in set(viols[0].cells)
