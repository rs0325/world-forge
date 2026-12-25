"""WF-14a: 16x16 面接触・擬似浮遊・csgraph 接地連結・二段外皮ピンホール・クリアランス検証エンジンの単体テスト。"""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from worldforge.contracts import (
    BlockPhysicalShape,
    ViolationReport,
    load_small_house_fixture,
)
from worldforge.model import AABB, BlockState, Vec3
from worldforge.storage import BlockVolume
from worldforge.verify import (
    ClearanceReservation,
    VerificationEngine,
    analyze_connectivity,
    analyze_contacts,
    detect_clearance_intrusions,
    detect_edge_or_point_only_contacts,
    detect_envelope_pinholes,
    detect_ungrounded_components,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "small_house"


# ---------------------------------------------------------------------------
# 1. 共通小住宅 fixture（正常・欠陥）の両面ゲートテスト
# ---------------------------------------------------------------------------


def test_normal_small_house_zero_false_positives() -> None:
    """正常 fixture (normal_small_house.json) で全検査 error 0 件・passed=True となる。"""
    fixture = load_small_house_fixture(FIXTURE_DIR / "normal_small_house.json")
    engine = VerificationEngine()
    report = engine.verify(
        fixture.volume,
        build_id=fixture.name,
        revision=1,
        clearances=fixture.door_clearances,
    )

    assert report.passed is True
    assert report.error_count == 0
    assert report.warning_count == 0
    assert report.notice_count == 0
    assert report.violations == ()

    # 接地連結成分は単一、吊下げランタン・鎧戸・板ガラスもすべて正規接触
    contacts = analyze_contacts(fixture.volume)
    assert contacts.contact_pixels6.dtype == np.uint16
    assert contacts.pseudo_floating == ()

    conn = analyze_connectivity(fixture.volume, contact_analysis=contacts)
    assert conn.num_components == 1
    assert conn.ungrounded_components == ()

    # RegionVolume 入力でも同一結果
    region_vol = fixture.volume.crop(fixture.bounds)
    region_report = engine.verify(
        region_vol,
        build_id=fixture.name,
        revision=1,
        clearances=fixture.door_clearances,
    )
    assert region_report.passed is True
    assert region_report.violations == ()


def test_defective_small_house_detects_all_four_defects_with_cameras() -> None:
    """欠陥 fixture (defective_small_house.json) の 4 種欠陥すべてを 100% 検出し、sourceId と SuggestedCamera が付く。"""
    fixture = load_small_house_fixture(FIXTURE_DIR / "defective_small_house.json")
    engine = VerificationEngine()
    report = engine.verify(
        fixture.volume,
        build_id=fixture.name,
        revision=1,
        clearances=fixture.door_clearances,
    )

    assert report.passed is False
    assert report.error_count == 4
    assert len(report.violations) == 4
    assert [v.badge for v in report.violations] == ["V1", "V2", "V3", "V4"]
    assert [v.code for v in report.violations] == [
        "UNGROUNDED_COMPONENT",
        "EDGE_OR_POINT_ONLY_CONTACT",
        "ENVELOPE_GAP",
        "CLEARANCE_INTRUSION",
    ]
    assert all(v.severity == "error" for v in report.violations)
    assert all(v.suggested_camera is not None for v in report.violations)

    v1, v2, v3, v4 = report.violations

    # V1: 空中浮遊ブロック塊 (2..3, 11, 3)
    assert v1.cells == (Vec3(2, 11, 3), Vec3(3, 11, 3))
    assert v1.bounds == AABB(Vec3(2, 11, 3), Vec3(3, 11, 3))
    assert v1.source_id == "cottage.defect.floating_cluster_1"
    assert v1.suggested_camera is not None
    assert v1.suggested_camera.clip_box is None

    # V2: 斜め辺接触のみの擬似浮遊軒階段 (10, 5, 8)
    assert v2.cells == (Vec3(10, 5, 8),)
    assert v2.bounds == AABB(Vec3(10, 5, 8), Vec3(10, 5, 8))
    assert v2.source_id == "cottage.defect.pseudo_floating_eave_1"
    assert v2.suggested_camera is not None
    assert v2.suggested_camera.clip_box is None

    # V3: 屋根裏打ち欠落ピンホール (4, 6, 5)
    assert v3.cells == (Vec3(4, 6, 5),)
    assert v3.bounds == AABB(Vec3(4, 6, 5), Vec3(4, 6, 5))
    assert v3.source_id == "cottage.roof.backing"
    assert v3.suggested_camera is not None

    # V4: 扉内側クリアランス侵入 (4, 1, 5)
    assert v4.cells == (Vec3(4, 1, 5),)
    assert v4.bounds == AABB(Vec3(4, 1, 5), Vec3(4, 1, 5))
    assert v4.source_id == "cottage.defect.door_intrusion_1"
    assert v4.suggested_camera is not None
    assert v4.suggested_camera.clip_box is not None
    assert v4.suggested_camera.clip_box.contains(Vec3(4, 1, 5))

    # JSON 契約往復整合
    assert ViolationReport.from_dict(report.to_dict()) == report


# ---------------------------------------------------------------------------
# 2. 反証エッジケース: 背中合わせ階段の非連結判定
# ---------------------------------------------------------------------------


def test_back_to_back_stairs_are_disconnected() -> None:
    """隣接しているが接触画素数 0px の背中合わせ階段ペア（水平・鉛直）は非連結と判定される。"""
    stair_w_bottom = BlockState.parse(
        "minecraft:oak_stairs[facing=west,half=bottom,shape=straight]"
    )
    stair_e_top = BlockState.parse(
        "minecraft:oak_stairs[facing=east,half=top,shape=straight]"
    )

    # ケース A: 鉛直対向 (y=0 の下階段直上に y=1 の上階段、接触 0px)
    vol_vert = BlockVolume()
    vol_vert.set(Vec3(0, 0, 0), stair_w_bottom, source_id="stairs.base")
    vol_vert.set(Vec3(0, 1, 0), stair_e_top, source_id="stairs.top")

    conn_vert = analyze_connectivity(vol_vert, ground_y=0)
    assert conn_vert.num_components == 2
    assert len(conn_vert.ungrounded_components) == 1
    assert conn_vert.ungrounded_components[0] == (Vec3(0, 1, 0),)

    ungrounded = detect_ungrounded_components(vol_vert, ground_y=0)
    assert len(ungrounded) == 1
    assert ungrounded[0].code == "UNGROUNDED_COMPONENT"
    assert ungrounded[0].source_id == "stairs.top"

    # ケース B: 水平対向 (柱の上に載った階段に隣接する背中合わせ階段、接触 0px)
    vol_horiz = BlockVolume()
    vol_horiz.set(Vec3(0, 0, 0), BlockState.parse("minecraft:stone_bricks"), source_id="pillar")
    vol_horiz.set(Vec3(0, 1, 0), stair_w_bottom, source_id="stairs.west")
    vol_horiz.set(Vec3(1, 1, 0), stair_e_top, source_id="stairs.east")

    conn_horiz = analyze_connectivity(vol_horiz, ground_y=0)
    assert conn_horiz.num_components == 2
    assert len(conn_horiz.ungrounded_components) == 1
    assert conn_horiz.ungrounded_components[0] == (Vec3(1, 1, 0),)


# ---------------------------------------------------------------------------
# 3. 反証エッジケース: 奇数幅・偶数幅の裏打ち切妻屋根と部分ブロック貫通
# ---------------------------------------------------------------------------


def _build_backed_gable_house(*, width_z: int, length_x: int = 7) -> BlockVolume:
    """奇数幅・偶数幅の双方で裏打ち階段を備えた完全閉鎖切妻小住宅を構築する。"""
    vol = BlockVolume()
    planks = BlockState.parse("minecraft:oak_planks")
    stone = BlockState.parse("minecraft:stone_bricks")
    slope_n = BlockState.parse("minecraft:spruce_stairs[facing=south,half=bottom,shape=straight]")
    slope_s = BlockState.parse("minecraft:spruce_stairs[facing=north,half=bottom,shape=straight]")
    back_n = BlockState.parse("minecraft:spruce_stairs[facing=north,half=top,shape=straight]")
    back_s = BlockState.parse("minecraft:spruce_stairs[facing=south,half=top,shape=straight]")
    ridge_slab = BlockState.parse("minecraft:spruce_slab[type=bottom]")

    # 基礎・床 (y=0) と壁 (y=1..3)
    for x in range(length_x):
        for z in range(width_z):
            vol.set(Vec3(x, 0, z), stone, source_id="house.floor")
            if x in (0, length_x - 1) or z in (0, width_z - 1):
                for y in range(1, 4):
                    vol.set(Vec3(x, y, z), planks, source_id="house.walls")

    # 切妻屋根 (y=4 開始、両端から中央へ 1 マスずつ登る)
    steps = (width_z - 1) // 2
    for step in range(steps):
        y = 4 + step
        zn = step
        zs = width_z - 1 - step
        for x in range(length_x):
            vol.set(Vec3(x, y, zn), slope_n, source_id="house.roof.slope")
            vol.set(Vec3(x, y, zs), slope_s, source_id="house.roof.slope")
            if step > 0:
                if x in (0, length_x - 1):
                    vol.set(Vec3(x, y - 1, zn), planks, source_id="house.gable")
                    vol.set(Vec3(x, y - 1, zs), planks, source_id="house.gable")
                else:
                    vol.set(Vec3(x, y - 1, zn), back_n, source_id="house.roof.backing")
                    vol.set(Vec3(x, y - 1, zs), back_s, source_id="house.roof.backing")
        # 妻壁内部の充填
        for z in range(zn + 1, zs):
            vol.set(Vec3(0, y, z), planks, source_id="house.gable")
            vol.set(Vec3(length_x - 1, y, z), planks, source_id="house.gable")

    # 棟部（奇数幅: 中央 1 列、偶数幅: 中央 2 列対向階段＋裏打ち）
    ridge_y = 4 + steps
    if width_z % 2 == 1:
        zm = width_z // 2
        for x in range(length_x):
            vol.set(Vec3(x, ridge_y - 1, zm), planks, source_id="house.roof.ridge")
            vol.set(Vec3(x, ridge_y, zm), ridge_slab, source_id="house.roof.ridge")
    else:
        zn = width_z // 2 - 1
        zs = width_z // 2
        for x in range(length_x):
            vol.set(Vec3(x, ridge_y, zn), slope_n, source_id="house.roof.ridge")
            vol.set(Vec3(x, ridge_y, zs), slope_s, source_id="house.roof.ridge")
            if x in (0, length_x - 1):
                vol.set(Vec3(x, ridge_y - 1, zn), planks, source_id="house.gable")
                vol.set(Vec3(x, ridge_y - 1, zs), planks, source_id="house.gable")
            else:
                vol.set(Vec3(x, ridge_y - 1, zn), back_n, source_id="house.roof.backing")
                vol.set(Vec3(x, ridge_y - 1, zs), back_s, source_id="house.roof.backing")

    return vol


@pytest.mark.parametrize("width_z", [7, 8])
def test_backed_gable_roof_odd_and_even_widths_zero_pinholes(width_z: int) -> None:
    """正常な裏打ち切妻屋根（奇数幅=7・偶数幅=8）でピンホール誤検出 0 件となる。"""
    vol = _build_backed_gable_house(width_z=width_z)
    report = VerificationEngine().verify(vol, build_id=f"gable_w{width_z}", revision=1)
    assert report.passed is True
    assert report.violations == ()


def test_even_width_gable_roof_detects_missing_backing_pinhole() -> None:
    """偶数幅切妻屋根で裏打ち階段を 1 箇所欠落させると ENVELOPE_GAP を正確に検出する。"""
    base = _build_backed_gable_house(width_z=8)
    missing = Vec3(3, 5, 5)  # 3段目南側裏打ち階段 (y=5, z=5)
    assert base.source_id_at(missing) == "house.roof.backing"
    vol = BlockVolume()
    for pos, state in base:
        if pos == missing:
            continue
        vol.set(pos, state, source_id=base.source_id_at(pos))

    gaps = detect_envelope_pinholes(vol)
    assert len(gaps) == 1
    assert gaps[0].code == "ENVELOPE_GAP"
    assert gaps[0].cells == (missing,)
    assert gaps[0].source_id == "house.roof.backing"


def test_partial_block_subvoxel_pinhole_in_wall() -> None:
    """外壁の一部をハーフブロックに置換した局所 16x16x16 サブボクセル貫通を ENVELOPE_GAP として検出する。"""
    vol = BlockVolume()
    planks = BlockState.parse("minecraft:oak_planks")
    for x in range(5):
        for z in range(5):
            for y in range(4):
                if y in (0, 3) or x in (0, 4) or z in (0, 4):
                    vol.set(Vec3(x, y, z), planks, source_id="box.shell")

    gap_pos = Vec3(2, 2, 4)
    vol.set(gap_pos, BlockState.parse("minecraft:oak_slab[type=bottom]"), source_id="box.wall_gap")

    gaps = detect_envelope_pinholes(vol)
    assert len(gaps) == 1
    assert gaps[0].code == "ENVELOPE_GAP"
    assert gaps[0].cells == (gap_pos,)
    assert gaps[0].source_id == "box.wall_gap"


# ---------------------------------------------------------------------------
# 4. 正規支持・クリアランス拡張点テスト
# ---------------------------------------------------------------------------


def test_canonical_support_lantern_torch_and_fence() -> None:
    """吊下げランタン (4px)・松明 (4px)・フェンス横桟 (12px) の正規支持が誤検出されない。"""
    vol = BlockVolume()
    stone = BlockState.parse("minecraft:stone_bricks")
    for y in range(4):
        vol.set(Vec3(0, y, 0), stone, source_id="pillar")
    vol.set(Vec3(1, 3, 0), stone, source_id="beam")
    vol.set(Vec3(1, 2, 0), BlockState.parse("minecraft:lantern[hanging=true]"), source_id="lantern")
    vol.set(Vec3(0, 4, 0), BlockState.parse("minecraft:torch"), source_id="torch")
    vol.set(
        Vec3(1, 0, 0),
        BlockState.parse("minecraft:oak_fence[east=true,north=false,south=false,west=false]"),
        source_id="fence.1",
    )
    vol.set(
        Vec3(2, 0, 0),
        BlockState.parse("minecraft:oak_fence[east=false,north=false,south=false,west=true]"),
        source_id="fence.2",
    )
    # 浮遊フェンスを fence.2 の上ではなく横桟のみ接続でテスト
    vol.set(
        Vec3(2, 1, 0),
        BlockState.parse("minecraft:oak_fence[east=true,north=false,south=false,west=false]"),
        source_id="fence.post",
    )
    vol.set(
        Vec3(3, 1, 0),
        BlockState.parse("minecraft:oak_fence[east=false,north=false,south=false,west=true]"),
        source_id="fence.cantilever",
    )

    assert detect_edge_or_point_only_contacts(vol, ground_y=0) == []
    assert detect_ungrounded_components(vol, ground_y=0) == []


def test_clearance_tuple_door_exclusion_and_physical_shape_hook() -> None:
    """(owner_id, kind, AABB) 形式・扉セル除外・開状態 PhysicalShape 拡張点を検証する。"""
    vol = BlockVolume()
    door = BlockState.parse("minecraft:oak_door[facing=north,half=lower,hinge=left,open=false]")
    carpet = BlockState.parse("minecraft:white_carpet")
    cobble = BlockState.parse("minecraft:cobblestone")
    vol.set(Vec3(0, 1, 0), door, source_id="entry.door")
    vol.set(Vec3(0, 1, 1), carpet, source_id="entry.rug")
    vol.set(Vec3(0, 1, 2), cobble, source_id="entry.blocker")

    # 扉セル自身は除外、カーペットは開状態衝突箱が空なら除外可能
    phys = {
        carpet.to_string(): BlockPhysicalShape(
            state_key=carpet.to_string(),
            sturdy_faces=(False, False, False, False, False, False),
            collision_boxes24=((0, 0, 0, 24, 2, 24),),
            open_collision_boxes24=(),
        )
    }
    reservations = [
        ("entry.door", "door_swing", AABB(Vec3(0, 1, 0), Vec3(0, 1, 2))),
        ClearanceReservation(bounds=AABB(Vec3(5, 1, 5), Vec3(5, 2, 5)), owner_id="unused", kind="hall"),
    ]
    violations = detect_clearance_intrusions(vol, reservations, physical_shapes=phys)
    assert len(violations) == 1
    assert violations[0].code == "CLEARANCE_INTRUSION"
    assert violations[0].cells == (Vec3(0, 1, 2),)
    assert violations[0].source_id == "entry.blocker"
    assert "entry.door" in violations[0].message


# ---------------------------------------------------------------------------
# 5. 性能・メモリ実測テスト（小住宅規模）
# ---------------------------------------------------------------------------


def test_small_house_verification_performance_and_memory() -> None:
    """小住宅規模での検証実行時間・ピークメモリが妥当範囲内であることを確認する。"""
    fixture = load_small_house_fixture(FIXTURE_DIR / "defective_small_house.json")
    engine = VerificationEngine()

    tracemalloc.start()
    t0 = time.perf_counter()
    report = engine.verify(
        fixture.volume,
        build_id=fixture.name,
        revision=1,
        clearances=fixture.door_clearances,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert report.error_count == 4
    assert elapsed_ms < 2000.0
    assert peak_bytes < 64 * 1024 * 1024


def test_diagonal_full_cubes_not_flagged_as_envelope_gap() -> None:
    """#5: フルキューブ同士の対角接触（角柱なしの壁角等）が ENVELOPE_GAP と誤検出されない。"""
    vol = BlockVolume()
    planks = BlockState.parse("minecraft:oak_planks")
    # 5x4x5 の閉鎖箱から 4 隅の垂直角柱 (x in {0,4} and z in {0,4}, y=1..2) を抜いた対角壁接触形状
    for x in range(5):
        for z in range(5):
            for y in range(4):
                is_corner_pillar = x in (0, 4) and z in (0, 4) and y in (1, 2)
                if is_corner_pillar:
                    continue
                if y in (0, 3) or x in (0, 4) or z in (0, 4):
                    vol.set(Vec3(x, y, z), planks, source_id="box.shell")

    gaps = detect_envelope_pinholes(vol)
    assert gaps == []


def test_ir_assisted_envelope_gap_detects_full_wall_hole_and_skips_early_stages() -> None:
    """#6: 外壁の完全1セル欠落による外気浸水を envelope_roof 以降で検出し、初期 Stage では誤検出しない。"""
    from worldforge.ir import AUTHORING_IR_VERSION, compile_authoring_ir

    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "cottage",
                "size": [7, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"host": "south", "type": "opening.framed_door", "u": 3},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }

    # 1. 未完成 Stage (structural_frame) では外壁未生成だが ENVELOPE_GAP を誤検出しない
    frame_res = compile_authoring_ir(ir, target_stage="structural_frame")
    frame_gaps = detect_envelope_pinholes(
        frame_res.volume,
        normalized_ir=frame_res.normalized_ir,
        stage="structural_frame",
    )
    assert frame_gaps == []

    # 2. 完成済み外皮 (props_weathering) は扉開口を含めて ENVELOPE_GAP 0 件
    full_res = compile_authoring_ir(ir, target_stage="props_weathering")
    engine = VerificationEngine()
    clean_report = engine.verify(
        full_res.volume,
        build_id="clean_ir",
        revision=1,
        ground_y=0,
        normalized_ir=full_res.normalized_ir,
        stage="props_weathering",
    )
    assert clean_report.passed is True
    assert clean_report.error_count == 0

    # 3. 外壁に1セルの完全な穴を空けると外気が室内へ侵入するが、IR 併用で確実に ENVELOPE_GAP を検出
    hole_pos = Vec3(2, 2, 6)
    holed_vol = BlockVolume()
    for pos, state in full_res.volume:
        if pos == hole_pos:
            continue
        holed_vol.set(pos, state, source_id=full_res.volume.source_id_at(pos))

    holed_report = engine.verify(
        holed_vol,
        build_id="holed_ir",
        revision=1,
        ground_y=0,
        normalized_ir=full_res.normalized_ir,
        stage="envelope_roof",
    )
    gap_items = [v for v in holed_report.violations if v.code == "ENVELOPE_GAP"]
    assert len(gap_items) == 1
    assert hole_pos in gap_items[0].cells
