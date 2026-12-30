"""WF-13b ユニットテスト: 大型単体建築部品・幾何プリミティブ・AutoStateLinker 統合検証。"""

from __future__ import annotations

from pathlib import Path

import pytest

from worldforge.blockdata.index import default_block_index
from worldforge.ir.auto_state import AutoStateLinker, apply_auto_state
from worldforge.ir.normalizer import make_horizontal_frame, make_wall_frame
from worldforge.ir.parts import compile_part, resolve_part_template
from worldforge.ir.primitives import (
    CylinderOpening,
    expand_large_building_part,
    generate_arch,
    generate_cylinder_wall,
    generate_disc_floor,
    generate_spiral_stairs,
    generate_stairs,
)
from worldforge.ir.schema import NormalizedPart, load_parts_catalog
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes, RegionVolume
from worldforge.verify.engine import VerificationEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
LARGE_BUILDING_CATALOG = REPO_ROOT / "data" / "parts" / "large_building.json"

REQUIRED_LARGE_PARTS: tuple[str, ...] = (
    "opening.arch_window",
    "opening.portico_entry",
    "opening.engawa_bay",
    "joint.column_base",
    "joint.knee_brace",
    "eave.rafter_tails",
    "trim.belt_course_mitered",
    "prop.bookshelf_wall",
    "prop.dining_table_set",
    "prop.wall_lantern",
    "prop.planter_box",
    "prop.lantern_chandelier",
)


# ---------------------------------------------------------------------------
# 1. 円筒塔（円筒壁＋円盤床＋螺旋階段）と VerificationEngine 統合検証
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("thickness", [1, 2])
def test_cylinder_tower_with_disc_floors_and_spiral_stairs_passes_verification(
    thickness: int,
) -> None:
    """円筒壁＋円盤床＋螺旋階段＋屋上蓋の石造円筒塔がピンホール0・擬似浮遊0・接地連結合格となること。"""
    vol = BlockVolume()
    center = Vec3(0, 0, 0)
    outer_radius = 5

    # 1階床（基礎接地）
    floor1 = generate_disc_floor(
        vol,
        center=Vec3(0, 0, 0),
        radius=outer_radius,
        block="minecraft:stone_bricks",
        source_id="tower.floor_1",
    )
    assert len(floor1.placed_cells) > 0

    # 連続円筒壁 (y=1..9)
    wall = generate_cylinder_wall(
        vol,
        center=Vec3(0, 1, 0),
        outer_radius=outer_radius,
        thickness=thickness,
        height=9,
        block="minecraft:stone_bricks",
        source_id="tower.wall",
    )
    assert len(wall.placed_cells) > 0

    # 2階円盤床（中央の螺旋階段吹抜け r<2.3 を開口）
    floor2 = generate_disc_floor(
        vol,
        center=Vec3(0, 5, 0),
        radius=outer_radius - thickness,
        inner_hole_radius=2.3,
        block="minecraft:oak_planks",
        source_id="tower.floor_2",
    )
    assert len(floor2.placed_cells) > 0
    assert len(floor2.carved_cells) > 0

    # 屋上円盤蓋 (y=10) で外皮を閉じてピンホール検証を有効化
    generate_disc_floor(
        vol,
        center=Vec3(0, 10, 0),
        radius=outer_radius,
        block="minecraft:stone_bricks",
        source_id="tower.roof_cap",
    )

    # 中心柱付き螺旋階段 (y=1..5) + 屋上円盤蓋の鉛直支持のため中心柱を y=9 まで延長
    stairs = generate_spiral_stairs(
        vol,
        center=Vec3(0, 1, 0),
        height=5,
        radius=1,
        clockwise=True,
        pillar_block="minecraft:stone_bricks",
        stair_block="minecraft:oak_stairs",
        landing_block="minecraft:oak_planks",
        source_id="tower.spiral_stairs",
        headroom=3,
    )
    vol.set(Vec3(0, 9, 0), BlockState.of("minecraft:stone_bricks"), source_id="tower.spiral_stairs")
    assert len(stairs.placed_cells) > 0
    assert len(stairs.carved_cells) > 0

    # sourceId が付与されていること
    assert vol.source_id_at(Vec3(0, 1, 0)) == "tower.spiral_stairs"
    assert vol.source_id_at(Vec3(outer_radius, 2, 0)) == "tower.wall"

    report = VerificationEngine().verify(
        vol,
        build_id=f"stone_tower_t{thickness}",
        revision=1,
        ground_y=0,
    )
    codes = [v.code for v in report.violations]
    assert "ENVELOPE_GAP" not in codes, f"ピンホール検出: {report.violations}"
    assert "EDGE_OR_POINT_ONLY_CONTACT" not in codes, f"擬似浮遊検出: {report.violations}"
    assert "UNGROUNDED_COMPONENT" not in codes, f"非接地成分検出: {report.violations}"
    assert report.violations == ()


def test_cylinder_wall_openings_carve_air_with_source_id() -> None:
    """円筒壁の開口指定が指定方向・高さのセルを air で carve し sourceId を保持すること。"""
    vol = BlockVolume()
    res = generate_cylinder_wall(
        vol,
        center=Vec3(0, 0, 0),
        outer_radius=4,
        thickness=1,
        height=5,
        block="minecraft:stone_bricks",
        source_id="tower.wall_with_door",
        openings=(CylinderOpening(y_start=1, y_end=2, direction="south", width=1),),
    )
    assert len(res.carved_cells) >= 2
    for pos in res.carved_cells:
        assert vol.get(pos) == BlockState.of("minecraft:air")
        assert vol.source_id_at(pos) == "tower.wall_with_door"
        assert pos.y in (1, 2)
        assert pos.z > 0


# ---------------------------------------------------------------------------
# 2. 面接触アーチ（半円・尖頭・欠円）の面接触と開口 carve 検証
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch_type", ["semicircular", "pointed", "segmental"])
@pytest.mark.parametrize("normal", ["south", "north", "east", "west"])
def test_arch_face_contact_and_opening_carve(arch_type: str, normal: str) -> None:
    """半円・尖頭・欠円アーチが擬似浮遊0・接地連結合格かつ内側開口を自動 carve すること。"""
    vol = BlockVolume()
    # 事前に壁を埋めておき、内側開口が確実に carve されることを検証
    for x in range(-8, 9):
        for y in range(0, 8):
            for z in range(-8, 9):
                if abs(x) <= 7 and abs(z) <= 7 and y == 0:
                    vol.set(Vec3(x, y, z), BlockState.of("minecraft:stone"), source_id="ground")

    res = generate_arch(
        vol,
        origin=Vec3(0, 1, 0),
        span=7,
        height=5,
        thickness=2,
        arch_type=arch_type,
        normal=normal,
        block="minecraft:stone_bricks",
        source_id=f"arch.{arch_type}.{normal}",
        spring_height=1,
        carve_opening=True,
    )
    assert len(res.placed_cells) > 0
    assert len(res.carved_cells) > 0
    assert len(res.clearances) == 1

    for pos in res.carved_cells:
        assert vol.get(pos) == BlockState.of("minecraft:air")
        assert vol.source_id_at(pos) == f"arch.{arch_type}.{normal}"
    for pos in res.placed_cells:
        assert vol.get(pos) == BlockState.of("minecraft:stone_bricks")
        assert vol.source_id_at(pos) == f"arch.{arch_type}.{normal}"

    report = VerificationEngine().verify(
        vol,
        build_id=f"arch_{arch_type}_{normal}",
        revision=1,
        ground_y=0,
    )
    codes = [v.code for v in report.violations]
    assert "EDGE_OR_POINT_ONLY_CONTACT" not in codes
    assert "UNGROUNDED_COMPONENT" not in codes


def test_arch_profiles_differ_between_semicircular_pointed_and_segmental() -> None:
    """半円・尖頭・欠円の3種で開口プロファイルが異なること。"""
    profiles: dict[str, set[Vec3]] = {}
    for arch_type in ("semicircular", "pointed", "segmental"):
        vol = BlockVolume()
        res = generate_arch(
            vol,
            origin=Vec3(0, 0, 0),
            span=9,
            height=6,
            thickness=1,
            arch_type=arch_type,
            normal="south",
            source_id=f"arch.{arch_type}",
        )
        profiles[arch_type] = set(res.carved_cells)

    assert profiles["semicircular"] != profiles["pointed"]
    assert profiles["semicircular"] != profiles["segmental"]
    assert profiles["pointed"] != profiles["segmental"]


# ---------------------------------------------------------------------------
# 3. 直線・L字階段 / 螺旋階段の頭上 3 マス自動 carve 検証
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout,turn", [("straight", "right"), ("l_shaped", "right"), ("l_shaped", "left")])
def test_straight_and_l_shaped_stairs_headroom_clearance(layout: str, turn: str) -> None:
    """直線・L字階段が既存ソリッド空間を貫通して頭上 3 マスを自動 carve し接地合格すること。"""
    vol = BlockVolume()
    # 周囲を石で埋めた状態で階段を掘り抜く
    for x in range(-2, 12):
        for y in range(0, 12):
            for z in range(-6, 12):
                vol.set(Vec3(x, y, z), BlockState.of("minecraft:stone"), source_id="mass")

    res = generate_stairs(
        vol,
        start=Vec3(0, 1, 2),
        direction="east",
        height=6,
        width=2,
        layout=layout,
        turn=turn,
        stair_block="minecraft:oak_stairs",
        landing_block="minecraft:oak_planks",
        source_id=f"stairs.{layout}.{turn}",
        headroom=3,
    )
    assert len(res.placed_cells) > 0
    assert len(res.carved_cells) > 0
    if layout == "l_shaped":
        assert len(res.landing_cells) == 4  # 2x2 踊り場

    # すべての段（stairs）および踊り場の直上 1..3 マスが air であること
    for pos in res.placed_cells:
        st = vol.get(pos)
        assert st is not None
        if st.id == "minecraft:oak_stairs" or pos in res.landing_cells:
            if st.id == "minecraft:oak_stairs":
                assert st.get("half") == "bottom"
            for dy in (1, 2, 3):
                above = Vec3(pos.x, pos.y + dy, pos.z)
                assert vol.get(above) == BlockState.of("minecraft:air"), (
                    f"頭上クリアランス不足: step={pos}, above={above}, state={vol.get(above)}"
                )
                assert vol.source_id_at(above) == f"stairs.{layout}.{turn}"

    # 単独階段（石塊なし）での物理検証
    clean_vol = BlockVolume()
    generate_stairs(
        clean_vol,
        start=Vec3(0, 0, 0),
        direction="east",
        height=6,
        width=2,
        layout=layout,
        turn=turn,
        source_id=f"stairs.clean.{layout}",
        headroom=3,
    )
    report = VerificationEngine().verify(clean_vol, build_id=f"stairs_{layout}", revision=1, ground_y=0)
    codes = [v.code for v in report.violations]
    assert "EDGE_OR_POINT_ONLY_CONTACT" not in codes
    assert "UNGROUNDED_COMPONENT" not in codes


@pytest.mark.parametrize("clockwise", [True, False])
@pytest.mark.parametrize("radius", [1, 2])
def test_spiral_stairs_headroom_and_contact(clockwise: bool, radius: int) -> None:
    """螺旋階段（時計回り・反時計回り・半径1/2）が全段直上 3 マスを確保し、中心柱と面接触すること。"""
    vol = BlockVolume()
    # 事前にソリッド空間を敷く
    lim = radius + 2
    for x in range(-lim, lim + 1):
        for y in range(0, 14):
            for z in range(-lim, lim + 1):
                vol.set(Vec3(x, y, z), BlockState.of("minecraft:stone"), source_id="mass")

    res = generate_spiral_stairs(
        vol,
        center=Vec3(0, 1, 0),
        height=8,
        radius=radius,
        clockwise=clockwise,
        source_id="stairs.spiral",
        headroom=3,
    )
    assert len(res.landing_cells) == 8 * radius * radius

    # 各段・踊り場の直上 1..3 マスが air であること
    for pos in res.placed_cells:
        if pos.x == 0 and pos.z == 0:
            continue  # 中心柱
        st = vol.get(pos)
        assert st is not None
        if st.id == "minecraft:oak_stairs":
            assert st.get("half") == "bottom"
        for dy in (1, 2, 3):
            above = Vec3(pos.x, pos.y + dy, pos.z)
            assert vol.get(above) == BlockState.of("minecraft:air"), (
                f"螺旋階段の頭上クリアランス不足: step={pos}, above={above}, state={vol.get(above)}"
            )

    # 単独螺旋階段で擬似浮遊 0・接地連結合格を検証
    clean = BlockVolume()
    generate_spiral_stairs(
        clean,
        center=Vec3(0, 0, 0),
        height=6,
        radius=radius,
        clockwise=clockwise,
        source_id="stairs.spiral.clean",
        headroom=3,
    )
    report = VerificationEngine().verify(clean, build_id=f"spiral_r{radius}", revision=1, ground_y=0)
    codes = [v.code for v in report.violations]
    assert "EDGE_OR_POINT_ONLY_CONTACT" not in codes
    assert "UNGROUNDED_COMPONENT" not in codes


# ---------------------------------------------------------------------------
# 4. AutoStateLinker 接続互換表統合・決定論性・sourceId 保持検証
# ---------------------------------------------------------------------------


def test_auto_state_fence_wood_vs_nether_and_exceptions() -> None:
    """木製フェンスとネザーレンガフェンスの非接続、固体壁接続、例外ブロック非接続を検証する。"""
    vol = BlockVolume()
    # (0,0,0) oak_fence -- (1,0,0) oak_fence -- (2,0,0) nether_brick_fence -- (3,0,0) nether_brick_fence
    vol.set(Vec3(0, 0, 0), BlockState.of("minecraft:oak_fence"), source_id="fence.oak.1")
    vol.set(Vec3(1, 0, 0), BlockState.of("minecraft:oak_fence"), source_id="fence.oak.2")
    vol.set(Vec3(2, 0, 0), BlockState.of("minecraft:nether_brick_fence"), source_id="fence.nether.1")
    vol.set(Vec3(3, 0, 0), BlockState.of("minecraft:nether_brick_fence"), source_id="fence.nether.2")
    # 固体壁と接続例外（barrier, carved_pumpkin, oak_leaves）
    vol.set(Vec3(0, 0, -1), BlockState.of("minecraft:stone_bricks"), source_id="solid.north")
    vol.set(Vec3(0, 0, 1), BlockState.of("minecraft:barrier"), source_id="exc.barrier")
    vol.set(Vec3(1, 0, 1), BlockState.of("minecraft:carved_pumpkin"), source_id="exc.pumpkin")
    vol.set(Vec3(1, 0, -1), BlockState.of("minecraft:oak_leaves", persistent="false"), source_id="exc.leaves")

    result = apply_auto_state(vol)
    assert result.connections_updated >= 4
    assert result.leaves_updated == 1

    oak1 = vol.get(Vec3(0, 0, 0))
    oak2 = vol.get(Vec3(1, 0, 0))
    nether1 = vol.get(Vec3(2, 0, 0))
    nether2 = vol.get(Vec3(3, 0, 0))
    assert oak1 is not None and oak2 is not None and nether1 is not None and nether2 is not None

    # oak1: north=stone_bricks(true), east=oak2(true), south=barrier(false), west=air(false)
    assert oak1.get("north") == "true"
    assert oak1.get("east") == "true"
    assert oak1.get("south") == "false"
    assert oak1.get("west") == "false"

    # oak2: west=oak1(true), east=nether1(false!), north=leaves(false), south=pumpkin(false)
    assert oak2.get("west") == "true"
    assert oak2.get("east") == "false"
    assert oak2.get("north") == "false"
    assert oak2.get("south") == "false"

    # nether1: west=oak2(false!), east=nether2(true)
    assert nether1.get("west") == "false"
    assert nether1.get("east") == "true"
    assert nether2.get("west") == "true"

    # 葉は persistent=true 強制
    leaves = vol.get(Vec3(1, 0, -1))
    assert leaves is not None and leaves.get("persistent") == "true"

    # sourceId 完全保持
    assert vol.source_id_at(Vec3(0, 0, 0)) == "fence.oak.1"
    assert vol.source_id_at(Vec3(2, 0, 0)) == "fence.nether.1"
    assert vol.source_id_at(Vec3(1, 0, -1)) == "exc.leaves"


def test_auto_state_wall_low_tall_up_and_fence_gate_in_wall() -> None:
    """wall の low/tall/up 判定および fence_gate の in_wall 自動設定を検証する。"""
    vol = BlockVolume()
    # 東西直線壁 (0..2, 0, 0)
    vol.set(Vec3(0, 0, 0), BlockState.of("minecraft:cobblestone_wall"), source_id="w.0")
    vol.set(Vec3(1, 0, 0), BlockState.of("minecraft:cobblestone_wall"), source_id="w.1")
    vol.set(Vec3(2, 0, 0), BlockState.of("minecraft:cobblestone_wall"), source_id="w.2")

    # 直線壁の上に 2段目直線壁を載せる (x=10..12)
    for x in (10, 11, 12):
        vol.set(Vec3(x, 0, 0), BlockState.of("minecraft:cobblestone_wall"), source_id=f"w2.b.{x}")
        vol.set(Vec3(x, 1, 0), BlockState.of("minecraft:cobblestone_wall"), source_id=f"w2.t.{x}")

    # 直線壁の上に松明を載せる (x=20..22, 上に torch at x=21)
    for x in (20, 21, 22):
        vol.set(Vec3(x, 0, 0), BlockState.of("minecraft:cobblestone_wall"), source_id=f"wt.{x}")
    vol.set(Vec3(21, 1, 0), BlockState.of("minecraft:torch"), source_id="wt.torch")

    # L字コーナー壁 (0, 0, 5) - (1, 0, 5) - (1, 0, 6)
    vol.set(Vec3(0, 0, 5), BlockState.of("minecraft:cobblestone_wall"), source_id="wc.a")
    vol.set(Vec3(1, 0, 5), BlockState.of("minecraft:cobblestone_wall"), source_id="wc.corner")
    vol.set(Vec3(1, 0, 6), BlockState.of("minecraft:cobblestone_wall"), source_id="wc.b")

    # フェンスゲート: 壁に挟まれたゲート (facing=north -> 東西に壁) vs 独立ゲート
    vol.set(Vec3(0, 0, 10), BlockState.of("minecraft:cobblestone_wall"), source_id="fg.w1")
    vol.set(
        Vec3(1, 0, 10),
        BlockState.of("minecraft:oak_fence_gate", facing="north", in_wall="false", open="false"),
        source_id="fg.in_wall",
    )
    vol.set(Vec3(2, 0, 10), BlockState.of("minecraft:cobblestone_wall"), source_id="fg.w2")
    vol.set(
        Vec3(5, 0, 10),
        BlockState.of("minecraft:oak_fence_gate", facing="north", in_wall="true", open="false"),
        source_id="fg.alone",
    )

    apply_auto_state(vol)

    # 直線壁中央: low + up=false、端点: low + up=true
    w_mid = vol.get(Vec3(1, 0, 0))
    w_end = vol.get(Vec3(0, 0, 0))
    assert w_mid is not None and w_end is not None
    assert w_mid.get("west") == "low" and w_mid.get("east") == "low" and w_mid.get("up") == "false"
    assert w_end.get("east") == "low" and w_end.get("west") == "none" and w_end.get("up") == "true"

    # 2段積み直線壁の下段中央: tall + up=false
    w2_mid = vol.get(Vec3(11, 0, 0))
    assert w2_mid is not None
    assert w2_mid.get("west") == "tall" and w2_mid.get("east") == "tall" and w2_mid.get("up") == "false"

    # 直線壁の上に松明: 中央柱支持のため up=true
    wt_mid = vol.get(Vec3(21, 0, 0))
    assert wt_mid is not None and wt_mid.get("up") == "true"

    # L字コーナー: up=true
    wc = vol.get(Vec3(1, 0, 5))
    assert wc is not None and wc.get("west") == "low" and wc.get("south") == "low" and wc.get("up") == "true"

    # フェンスゲート in_wall
    fg_in = vol.get(Vec3(1, 0, 10))
    fg_alone = vol.get(Vec3(5, 0, 10))
    assert fg_in is not None and fg_in.get("in_wall") == "true"
    assert fg_alone is not None and fg_alone.get("in_wall") == "false"
    assert vol.source_id_at(Vec3(1, 0, 10)) == "fg.in_wall"


_COPPER_STAGES = ("", "exposed_", "weathered_", "oxidized_")
_COPPER_PREFIXES = tuple(wax + stage for wax in ("", "waxed_") for stage in _COPPER_STAGES)


@pytest.mark.parametrize("prefix", _COPPER_PREFIXES)
def test_auto_state_copper_bars_connect_to_glass_panes(prefix):
    index = default_block_index("26.4.1")
    bars = f"minecraft:{prefix}copper_bars"
    assert index.get(bars).shape == "pane"
    vol = BlockVolume()
    vol.set(Vec3(0, 0, 0), BlockState.of(bars), source_id="bars")
    vol.set(Vec3(1, 0, 0), BlockState.of("minecraft:glass_pane"), source_id="pane")
    vol.set(Vec3(0, 0, 1), BlockState.of(bars), source_id="bars")
    apply_auto_state(vol)
    corner = vol.get(Vec3(0, 0, 0))
    assert (corner.get("east"), corner.get("south")) == ("true", "true")
    assert vol.get(Vec3(1, 0, 0)).get("west") == "true"
    assert vol.get(Vec3(0, 0, 1)).get("north") == "true"
    assert apply_auto_state(vol).modified_cells == 0


@pytest.mark.parametrize("block", (
    "iron_chain", *(f"{prefix}copper_chain" for prefix in _COPPER_PREFIXES),
    *(f"{prefix}lightning_rod" for prefix in _COPPER_PREFIXES),
))
def test_auto_state_wall_keeps_center_post_under_chain_or_lightning_rod(block):
    index = default_block_index("26.4.1")
    block_id = f"minecraft:{block}"
    assert index.get(block_id) is not None
    vol = BlockVolume()
    for x in (-1, 0, 1):
        vol.set(Vec3(x, 0, 0), BlockState.of("minecraft:cobblestone_wall"), source_id="wall")
    vol.set(Vec3(0, 1, 0), BlockState.of(block_id), source_id="support")
    apply_auto_state(vol)
    wall = vol.get(Vec3(0, 0, 0))
    assert (wall.get("west"), wall.get("east"), wall.get("up")) == ("low", "low", "true")
    assert apply_auto_state(vol).modified_cells == 0


def test_auto_state_stairs_shapes_all_five_variants() -> None:
    """階段の straight / inner_left / inner_right / outer_left / outer_right をすべて検証する。"""
    vol = BlockVolume()
    # outer_right: 対象 (0,0,0) facing=north, 前方 (0,0,-1) facing=east (CW)
    vol.set(Vec3(0, 0, 0), BlockState.of("minecraft:oak_stairs", facing="north", half="bottom"), source_id="s.or")
    vol.set(Vec3(0, 0, -1), BlockState.of("minecraft:oak_stairs", facing="east", half="bottom"), source_id="s.or.f")

    # outer_left: 対象 (4,0,0) facing=north, 前方 (4,0,-1) facing=west (CCW)
    vol.set(Vec3(4, 0, 0), BlockState.of("minecraft:oak_stairs", facing="north", half="bottom"), source_id="s.ol")
    vol.set(Vec3(4, 0, -1), BlockState.of("minecraft:oak_stairs", facing="west", half="bottom"), source_id="s.ol.f")

    # inner_right: 対象 (8,0,0) facing=north, 後方 (8,0,1) facing=east (CW)
    vol.set(Vec3(8, 0, 0), BlockState.of("minecraft:oak_stairs", facing="north", half="bottom"), source_id="s.ir")
    vol.set(Vec3(8, 0, 1), BlockState.of("minecraft:oak_stairs", facing="east", half="bottom"), source_id="s.ir.b")

    # inner_left: 対象 (12,0,0) facing=north, 後方 (12,0,1) facing=west (CCW)
    vol.set(Vec3(12, 0, 0), BlockState.of("minecraft:oak_stairs", facing="north", half="bottom"), source_id="s.il")
    vol.set(Vec3(12, 0, 1), BlockState.of("minecraft:oak_stairs", facing="west", half="bottom"), source_id="s.il.b")

    # half 不一致は straight のまま
    vol.set(Vec3(16, 0, 0), BlockState.of("minecraft:oak_stairs", facing="north", half="bottom"), source_id="s.mm")
    vol.set(Vec3(16, 0, -1), BlockState.of("minecraft:oak_stairs", facing="east", half="top"), source_id="s.mm.f")

    res = apply_auto_state(vol)
    assert res.stairs_updated >= 4

    assert vol.get(Vec3(0, 0, 0)).get("shape") == "outer_right"  # type: ignore[union-attr]
    assert vol.get(Vec3(4, 0, 0)).get("shape") == "outer_left"  # type: ignore[union-attr]
    assert vol.get(Vec3(8, 0, 0)).get("shape") == "inner_right"  # type: ignore[union-attr]
    assert vol.get(Vec3(12, 0, 0)).get("shape") == "inner_left"  # type: ignore[union-attr]
    assert vol.get(Vec3(16, 0, 0)).get("shape") == "straight"  # type: ignore[union-attr]
    assert vol.source_id_at(Vec3(0, 0, 0)) == "s.or"


def test_auto_state_double_chest_and_idempotence_and_region_halo() -> None:
    """ダブルチェストの向き整合・異種非連結・冪等性・RegionVolume halo 一致・sourceId 保持を検証する。"""
    vol = BlockVolume()
    # facing=north: 西側が left、東側が right (CW(north)=east)
    vol.set(
        Vec3(0, 0, 0),
        BlockState.of("minecraft:chest", facing="north", type="single"),
        CellAttributes(role="storage"),
        source_id="chest.n.west",
    )
    vol.set(
        Vec3(1, 0, 0),
        BlockState.of("minecraft:chest", facing="north", type="single"),
        CellAttributes(role="storage"),
        source_id="chest.n.east",
    )
    # 異種隣接 (chest vs trapped_chest) は single のまま
    vol.set(Vec3(4, 0, 0), BlockState.of("minecraft:chest", facing="south", type="single"), source_id="chest.mix.1")
    vol.set(Vec3(5, 0, 0), BlockState.of("minecraft:trapped_chest", facing="south", type="single"), source_id="chest.mix.2")

    # 3連チェスト: 座標昇順で先頭2個がペア、3個目は single
    vol.set(Vec3(10, 0, 0), BlockState.of("minecraft:chest", facing="north", type="single"), source_id="chest.t.1")
    vol.set(Vec3(11, 0, 0), BlockState.of("minecraft:chest", facing="north", type="single"), source_id="chest.t.2")
    vol.set(Vec3(12, 0, 0), BlockState.of("minecraft:chest", facing="north", type="single"), source_id="chest.t.3")

    # 鉄格子・板ガラス相互接続
    vol.set(Vec3(0, 0, 4), BlockState.of("minecraft:iron_bars"), source_id="bars.1")
    vol.set(Vec3(1, 0, 4), BlockState.of("minecraft:glass_pane"), source_id="pane.1")

    res1 = apply_auto_state(vol)
    assert res1.chests_updated == 4

    c_west = vol.get(Vec3(0, 0, 0))
    c_east = vol.get(Vec3(1, 0, 0))
    assert c_west is not None and c_east is not None
    assert c_west.get("type") == "left"
    assert c_east.get("type") == "right"
    assert vol.source_id_at(Vec3(0, 0, 0)) == "chest.n.west"
    assert vol.attributes(Vec3(0, 0, 0)).role == "storage"

    assert vol.get(Vec3(10, 0, 0)).get("type") == "left"  # type: ignore[union-attr]
    assert vol.get(Vec3(11, 0, 0)).get("type") == "right"  # type: ignore[union-attr]
    assert vol.get(Vec3(12, 0, 0)).get("type") == "single"  # type: ignore[union-attr]

    assert vol.get(Vec3(4, 0, 0)).get("type") == "single"  # type: ignore[union-attr]
    assert vol.get(Vec3(5, 0, 0)).get("type") == "single"  # type: ignore[union-attr]

    assert vol.get(Vec3(0, 0, 4)).get("east") == "true"  # type: ignore[union-attr]
    assert vol.get(Vec3(1, 0, 4)).get("west") == "true"  # type: ignore[union-attr]

    # 冪等性: 2回目の適用は変更0件
    res2 = apply_auto_state(vol)
    assert res2.modified_cells == 0

    # RegionVolume + halo_source でも境界隣接ブロックを参照して正しく解決
    halo = BlockVolume()
    halo.set(Vec3(0, 0, 0), BlockState.of("minecraft:oak_fence"), source_id="r.f0")
    halo.set(Vec3(1, 0, 0), BlockState.of("minecraft:oak_fence"), source_id="r.f1")
    region = RegionVolume(AABB(Vec3(0, 0, 0), Vec3(0, 0, 0)))
    region.set(Vec3(0, 0, 0), BlockState.of("minecraft:oak_fence"), source_id="r.f0")

    AutoStateLinker().apply(region, halo_source=halo)
    rf0 = region.get(Vec3(0, 0, 0))
    assert rf0 is not None and rf0.get("east") == "true"
    assert region.source_id_at(Vec3(0, 0, 0)) == "r.f0"


# ---------------------------------------------------------------------------
# 5. data/parts/large_building.json 全部品ロード・検証・展開・縮退検証
# ---------------------------------------------------------------------------


def test_large_building_catalog_load_validate_expand_and_degrade() -> None:
    """large_building.json の必須12部品が ir/parts.py でロード・検証・展開・縮退できること。"""
    catalog = load_parts_catalog(LARGE_BUILDING_CATALOG)
    assert catalog["catalogVersion"] == "worldforge.parts.v1"
    parts_table = catalog["parts"]

    for part_type in REQUIRED_LARGE_PARTS:
        assert part_type in parts_table, f"必須部品が欠落しています: {part_type}"

    # 構造支持部品に structural: true が明示されていること
    assert parts_table["joint.column_base"]["structural"] is True
    assert parts_table["joint.knee_brace"]["structural"] is True

    style_roles = catalog["styles"]["japanese_hall"]["roles"]

    # 全部品を ir/parts.py の compile_part および primitives.expand_large_building_part で展開検証
    for idx, part_type in enumerate(REQUIRED_LARGE_PARTS):
        spec = parts_table[part_type]
        host = spec["allowedHosts"][0]
        def_w, def_h = spec["defaultSize"]
        part = NormalizedPart(
            source_id=f"test.large.{idx}",
            host=host,
            part_type=part_type,
            u=1,
            v=1,
            w=0,
            size=(int(def_w), int(def_h)),
            roles=dict(style_roles),
            props={},
            structural=bool(spec["structural"]),
            stage=str(spec["stage"]),
        )
        if host in ("north", "south", "east", "west"):
            frame = make_wall_frame(host, (0, 0), (11, 11), 1)
            host_span = (9, 6)
        else:
            frame = make_horizontal_frame(host, "south", (0, 0), (11, 11), 1 if host == "floor" else 5)
            host_span = (9, 9)

        # ir/parts.py そのままの compile_part でロード・解決・展開できること
        vol_std = BlockVolume()
        _clearances, notices = compile_part(vol_std, part, frame, host_span, catalog)
        assert notices == []
        assert len(vol_std) > 0, f"{part_type} が ir/parts.py でブロックを展開しませんでした"

        # primitives.py 側の大型建築専用展開でも展開・sourceId 保持できること
        vol_rich = BlockVolume()
        expand_large_building_part(vol_rich, part, frame, (int(def_w), int(def_h)), u0=2, v0=1, w0=0)
        assert len(vol_rich) > 0, f"{part_type} が expand_large_building_part で展開されませんでした"
        for pos, _ in vol_rich:
            assert vol_rich.source_id_at(pos) == f"test.large.{idx}"

    # 縮退テスト: 幅不足時に fallbackChain に従って決定論的に縮退すること
    narrow_arch = NormalizedPart(
        source_id="test.degrade.arch",
        host="south",
        part_type="opening.arch_window",
        u=0,
        v=0,
        w=0,
        size=(3, 4),
        roles=dict(style_roles),
        props={},
        structural=False,
        stage="openings_trims",
    )
    chosen, eff_size, deg_notices = resolve_part_template(narrow_arch, (2, 3), catalog)
    assert chosen == "opening.recessed_window"
    assert eff_size == (2, 3)
    assert len(deg_notices) == 1 and deg_notices[0].code == "PART_DEGRADED"

    slit_chosen, _, slit_notices = resolve_part_template(narrow_arch, (1, 2), catalog)
    assert slit_chosen == "opening.slit_window"
    assert len(slit_notices) == 1 and slit_notices[0].code == "PART_DEGRADED"

    narrow_portico = NormalizedPart(
        source_id="test.degrade.portico",
        host="south",
        part_type="opening.portico_entry",
        u=0,
        v=0,
        w=0,
        size=(3, 4),
        roles=dict(style_roles),
        props={},
        structural=False,
        stage="openings_trims",
    )
    portico_chosen, _, portico_notices = resolve_part_template(narrow_portico, (1, 3), catalog)
    assert portico_chosen == "opening.framed_door"
    assert len(portico_notices) == 1 and portico_notices[0].code == "PART_DEGRADED"
