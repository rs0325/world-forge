"""WF-23 単体テスト: District 街区コンパイラ・街区検証・M2 垂直移動（はしご/足場）拡張。"""

from __future__ import annotations

import pytest

from worldforge.ir.compound_roof import RoofWing
from worldforge.ir.district import (
    CompoundBuildingConfig,
    DistrictBuildingSpec,
    DistrictSpec,
    PlazaSpec,
    PlotSpec,
    StreetSegment,
    VerticalAccessSpec,
    compile_district,
)
from worldforge.ir.schema import AUTHORING_IR_VERSION
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.district_verify import verify_district
from worldforge.verify.traversal import (
    analyze_traversal,
    detect_traversal_unreachable,
    verify_traversal,
)


def _cottage_authoring_ir(*, building_id: str = "cottage", width: int = 9, depth: int = 7) -> dict:
    parts: list[dict] = [
        {"host": "south", "type": "opening.framed_door", "u": width // 2},
    ]
    if width >= 9:
        parts.append({"host": "south", "type": "opening.shuttered_window", "u": 2, "size": [2, 2]})
    else:
        parts.append({"host": "east", "type": "opening.slit_window", "u": depth // 2, "size": [1, 2]})
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": building_id,
                "size": [width, depth],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": parts,
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }


def _build_full_district_spec(*, palette: dict[str, str] | None = None) -> DistrictSpec:
    """大通り・脇道・広場・街灯＋コテージ・L字複合屋根棟・はしご見張り塔・入母屋足場塔の 4 棟街区。"""
    return DistrictSpec(
        district_id="old_quarter",
        ground_y=0,
        palette=palette
        or {
            "wall": "minecraft:birch_planks",
            "gable_wall": "minecraft:birch_planks",
            "roof_stairs": "minecraft:spruce_stairs",
            "roof_backing": "minecraft:spruce_stairs",
            "roof_backing_full": "minecraft:spruce_planks",
            "roof_valley_backing": "minecraft:spruce_planks",
            "roof_ridge_cap": "minecraft:spruce_slab",
            "street_pavement": "minecraft:cobblestone",
            "plaza_pavement": "minecraft:polished_andesite",
        },
        streets=(
            StreetSegment(
                street_id="main_ave",
                start=(0, 14),
                end=(44, 14),
                width=3,
                kind="avenue",
                clearance_height=4,
                curb=True,
                lantern_spacing=10,
                lantern_sides=("left", "right"),
            ),
            StreetSegment(
                street_id="north_lane",
                start=(20, 0),
                end=(20, 11),
                width=3,
                kind="side_street",
                clearance_height=4,
                curb=True,
                lantern_spacing=8,
                lantern_sides=("left",),
            ),
        ),
        plazas=(
            PlazaSpec(
                plaza_id="central_square",
                origin=(18, 12),
                size=(7, 7),
                clearance_height=4,
                curb=True,
                corner_lanterns=True,
            ),
        ),
        plots=(
            # 1. 通常コテージ (compile_authoring_ir)
            PlotSpec(
                plot_id="north_west",
                origin=(2, 2),
                size=(9, 7),
                facing="south",
                building=DistrictBuildingSpec(
                    building_id="cottage_a",
                    kind="authoring_ir",
                    authoring_ir=_cottage_authoring_ir(building_id="cottage"),
                ),
            ),
            # 2. WF-22 L字複合屋根棟 (compile_compound_roof: gable_multi)
            PlotSpec(
                plot_id="north_east",
                origin=(27, 1),
                size=(9, 10),
                facing="south",
                building=DistrictBuildingSpec(
                    building_id="l_guildhall",
                    kind="compound_roof",
                    compound=CompoundBuildingConfig(
                        roof_type="gable_multi",
                        wings=(
                            RoofWing(x0=0, z0=0, width=9, depth=6, axis="x", wing_id="main"),
                            RoofWing(x0=0, z0=6, width=5, depth=4, axis="z", wing_id="side"),
                        ),
                        wall_height=4,
                        stories=1,
                        overhang=1,
                        door_face="south",
                    ),
                ),
            ),
            # 3. 2階建てはしご付き見張り塔 (compound_roof: hip + ladder)
            PlotSpec(
                plot_id="south_west",
                origin=(4, 21),
                size=(7, 7),
                facing="north",
                building=DistrictBuildingSpec(
                    building_id="watchtower_ladder",
                    kind="compound_roof",
                    compound=CompoundBuildingConfig(
                        roof_type="hip",
                        wings=(RoofWing(x0=0, z0=0, width=7, depth=7, wing_id="tower"),),
                        wall_height=4,
                        stories=2,
                        overhang=1,
                        door_face="north",
                    ),
                    vertical_access=(
                        VerticalAccessSpec(
                            kind="ladder",
                            position=(3, 5),
                            y_start=1,
                            y_end=4,
                            facing="north",
                            upper_target_offset=(0, 1, -1),
                        ),
                    ),
                ),
            ),
            # 4. 2階建て入母屋・足場付き塔 (compound_roof: irimoya + scaffolding)
            PlotSpec(
                plot_id="south_east",
                origin=(28, 21),
                size=(9, 7),
                facing="north",
                building=DistrictBuildingSpec(
                    building_id="watchtower_scaffold",
                    kind="compound_roof",
                    compound=CompoundBuildingConfig(
                        roof_type="irimoya",
                        wings=(RoofWing(x0=0, z0=0, width=9, depth=7, axis="x", wing_id="tower"),),
                        wall_height=4,
                        stories=2,
                        overhang=1,
                        axis="x",
                        irimoya_hip_height=2,
                        door_face="north",
                    ),
                    vertical_access=(
                        VerticalAccessSpec(
                            kind="scaffolding",
                            position=(4, 4),
                            y_start=1,
                            y_end=4,
                            upper_target_offset=(1, 1, 0),
                        ),
                    ),
                ),
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 1. 複数棟街区コンパイル・パレット統制・sourceId一意性・総合検証合格テスト
# ---------------------------------------------------------------------------


def test_multi_building_district_compiles_cleanly_and_passes_verification() -> None:
    """4棟街区（コテージ＋L字複合屋根＋はしご塔＋入母屋足場塔）が検証エラー0件で合格する。"""
    spec = _build_full_district_spec()
    result = compile_district(spec)

    # 検証エラー 0 件
    report = verify_district(result, min_setback=2, allow_vertical_movement=True)
    assert report.violations == (), (
        "予期しない街区検証違反: "
        + "; ".join(f"{v.code}@{v.bounds}: {v.message}" for v in report.violations)
    )
    assert report.passed is True

    # 道路・広場・街灯・アプローチが生成されていること
    assert len(result.street_cells) > 0
    assert len(result.plaza_cells) == 7 * 7
    assert len(result.lantern_positions) >= 4
    assert len(result.approach_cells) > 0

    # 全棟に階層的 sourceId が付与され、棟間で sourceId 衝突がゼロであること
    assert len(result.buildings) == 4
    seen_building_sids: set[str] = set()
    for b in result.buildings:
        expected_prefix = f"district.old_quarter.plot.{b.plot_id}."
        b_sids = {
            result.volume.source_id_at(pos)
            for pos in b.occupied_cells
            if result.volume.source_id_at(pos) is not None
        }
        assert len(b_sids) > 0
        assert all(sid.startswith(expected_prefix) for sid in b_sids)
        assert seen_building_sids.isdisjoint(b_sids)
        seen_building_sids.update(b_sids)

    assert any(sid.startswith("district.old_quarter.street.") for sid in result.source_ids)
    assert any(sid.startswith("district.old_quarter.plaza.") for sid in result.source_ids)

    # 街区パレット統制: 指定した壁材 (birch_planks) と屋根材 (spruce_stairs) が全棟に適用されていること
    for b in result.buildings:
        block_ids = {
            result.volume.get(pos).id  # type: ignore[union-attr]
            for pos in b.occupied_cells
            if result.volume.get(pos) is not None
        }
        assert "minecraft:birch_planks" in block_ids
        assert "minecraft:spruce_stairs" in block_ids

    # M1 互換確認: allow_vertical_movement=False でははしご/足場塔の上階ターゲットが到達不能になる
    report_m1 = verify_district(result, min_setback=2, allow_vertical_movement=False)
    m1_codes = [v.code for v in report_m1.violations]
    assert "DISTRICT_ENTRY_UNREACHABLE" in m1_codes


def test_district_compilation_is_deterministic_and_rejects_duplicate_ids() -> None:
    """同一 DistrictSpec の再コンパイルが決定論的に完全一致し、重複 ID を拒否すること。"""
    spec = _build_full_district_spec()
    r1 = compile_district(spec)
    r2 = compile_district(spec)

    assert len(r1.volume) == len(r2.volume)
    assert r1.source_ids == r2.source_ids
    assert r1.lantern_positions == r2.lantern_positions
    for pos, st in r1.volume:
        assert r2.volume.get(pos) == st
        assert r2.volume.source_id_at(pos) == r1.volume.source_id_at(pos)

    with pytest.raises(WorldForgeError, match="重複する plot_id"):
        compile_district(
            DistrictSpec(
                district_id="dup",
                plots=(spec.plots[0], spec.plots[0]),
            )
        )


# ---------------------------------------------------------------------------
# 2. 街区欠陥反証テスト（重複・セットバック・道路クリアランス・到達不能）
# ---------------------------------------------------------------------------


def test_district_detects_building_overlap() -> None:
    """2 棟の占有/軒先が重なる配置を BUILDING_OVERLAP として検出する。"""
    spec = DistrictSpec(
        district_id="overlap_test",
        streets=(StreetSegment("ave", (0, 12), (24, 12), width=3, lantern_spacing=0),),
        plots=(
            PlotSpec(
                plot_id="p1",
                origin=(2, 2),
                size=(7, 7),
                building=DistrictBuildingSpec("b1", "authoring_ir", _cottage_authoring_ir(width=7, depth=7)),
            ),
            PlotSpec(
                plot_id="p2",
                origin=(6, 2),
                size=(7, 7),
                building=DistrictBuildingSpec("b2", "authoring_ir", _cottage_authoring_ir(width=7, depth=7)),
            ),
        ),
    )
    res = compile_district(spec)
    report = verify_district(res, min_setback=2)
    codes = {v.code for v in report.violations}
    assert "BUILDING_OVERLAP" in codes


def test_district_detects_setback_violation() -> None:
    """重複はないが軒先間隔が min_setback (2) 未満の 2 棟を SETBACK_VIOLATION として検出する。"""
    # p1: x=2..8 (overhang 1 -> envelope x=1..9)
    # p2: x=12..18 (overhang 1 -> envelope x=11..19) -> 空きセルは x=10 の 1 マスのみ < 2
    spec = DistrictSpec(
        district_id="setback_test",
        streets=(StreetSegment("ave", (0, 12), (24, 12), width=3, lantern_spacing=0),),
        plots=(
            PlotSpec(
                plot_id="p1",
                origin=(2, 2),
                size=(7, 7),
                building=DistrictBuildingSpec("b1", "authoring_ir", _cottage_authoring_ir(width=7, depth=7)),
            ),
            PlotSpec(
                plot_id="p2",
                origin=(12, 2),
                size=(7, 7),
                building=DistrictBuildingSpec("b2", "authoring_ir", _cottage_authoring_ir(width=7, depth=7)),
            ),
        ),
    )
    res = compile_district(spec)
    report = verify_district(res, min_setback=2)
    codes = {v.code for v in report.violations}
    assert "SETBACK_VIOLATION" in codes
    assert "BUILDING_OVERLAP" not in codes


def test_district_detects_street_clearance_intrusion() -> None:
    """道路頭上クリアランス（y=1..4）へ張り出した障害物を STREET_CLEARANCE_INTRUSION として検出する。"""
    spec = DistrictSpec(
        district_id="clearance_test",
        streets=(StreetSegment("ave", (0, 12), (20, 12), width=3, clearance_height=4, lantern_spacing=0),),
        plots=(
            PlotSpec(
                plot_id="p1",
                origin=(4, 2),
                size=(7, 7),
                building=DistrictBuildingSpec("b1", "authoring_ir", _cottage_authoring_ir(width=7, depth=7)),
            ),
        ),
    )
    res = compile_district(spec)
    # 道路上空 (x=10, y=3, z=12) へ低い張り出しブロックを挿入
    res.volume.set(
        Vec3(10, 3, 12),
        BlockState.parse("minecraft:oak_planks"),
        source_id="district.clearance_test.plot.p1.low_eave",
    )
    report = verify_district(res, min_setback=2)
    intrusion_viols = [v for v in report.violations if v.code == "STREET_CLEARANCE_INTRUSION"]
    assert len(intrusion_viols) == 1
    assert Vec3(10, 3, 12) in intrusion_viols[0].cells


def test_district_detects_unreachable_building_when_alley_blocked() -> None:
    """路地を壁で封鎖した場合に奥の棟玄関が DISTRICT_ENTRY_UNREACHABLE として検出される。"""
    spec = DistrictSpec(
        district_id="blocked_alley_test",
        road_origin=Vec3(2, 1, 15),
        streets=(
            StreetSegment("main_ave", (0, 14), (24, 14), width=3, lantern_spacing=0),
            StreetSegment("side_alley", (16, 4), (16, 13), width=2, kind="alley", lantern_spacing=0),
        ),
        plots=(
            PlotSpec(
                plot_id="front",
                origin=(2, 2),
                size=(7, 7),
                facing="south",
                building=DistrictBuildingSpec("b_front", "authoring_ir", _cottage_authoring_ir(width=7, depth=7)),
            ),
            PlotSpec(
                plot_id="back",
                origin=(20, 2),
                size=(7, 7),
                facing="west",
                building=DistrictBuildingSpec(
                    "b_back",
                    "compound_roof",
                    compound=CompoundBuildingConfig(
                        roof_type="hip",
                        wings=(RoofWing(0, 0, 7, 7),),
                        door_face="west",
                    ),
                ),
            ),
        ),
    )
    res = compile_district(spec)
    # まず正常状態では全棟到達可能
    assert verify_district(res, min_setback=2).passed is True

    # 路地＋両側縁石 (x=15..18, z=10, y=1..2) を石壁で封鎖
    stone = BlockState.parse("minecraft:stone_bricks")
    for x in range(15, 19):
        for y in (1, 2):
            res.volume.set(Vec3(x, y, 10), stone, source_id="district.blocked_alley_test.barricade")

    report = verify_district(res, min_setback=2)
    unreach = [v for v in report.violations if v.code == "DISTRICT_ENTRY_UNREACHABLE"]
    assert len(unreach) >= 1
    assert any("back" in v.message for v in unreach)


# ---------------------------------------------------------------------------
# 3. M2 垂直移動テスト（はしご・足場・天井閉塞・M1 非通過互換）
# ---------------------------------------------------------------------------


def _build_ladder_tower_volume(*, block_ceiling: bool = False, top_slab: bool = False) -> BlockVolume:
    """1階床 -> はしご (x=1, y=1..3, z=0) -> 2階床 (x=2, y=3, z=0) の垂直移動テストボリューム。"""
    vol = BlockVolume()
    stone = BlockState.parse("minecraft:stone_bricks")
    for x in range(3):
        vol.set(Vec3(x, 0, 0), stone, source_id="f1")
    for y in range(1, 4):
        vol.set(Vec3(2, y, 0), stone, source_id="wall")
        vol.set(Vec3(1, y, 0), BlockState.parse("minecraft:ladder[facing=west]"), source_id="ladder")
    if top_slab:
        vol.set(Vec3(2, 4, 0), BlockState.parse("minecraft:oak_slab[type=bottom]"), source_id="f2_slab")
    else:
        vol.set(Vec3(3, 3, 0), stone, source_id="f2")
    if block_ceiling:
        # はしご上端直上 (1, 4, 0) を固体天井で閉塞 -> 身体高さ 1.8 マスが確保できず昇降遮断
        vol.set(Vec3(1, 4, 0), stone, source_id="low_ceiling")
    return vol


def test_ladder_vertical_traversal_pass_ceiling_block_and_m1_compat() -> None:
    """はしご昇降合格（床・ハーフ乗降り）、天井閉塞遮断、および M1 非通過互換を検証する。"""
    vol_ok = _build_ladder_tower_volume(block_ceiling=False)
    entry = Vec3(0, 1, 0)
    target = Vec3(3, 4, 0)

    # M2 (allow_vertical_movement=True): はしごで 2階床へ到達合格
    assert verify_traversal(vol_ok, entry_anchor=entry, targets=(target,), allow_vertical_movement=True) == []
    analysis = analyze_traversal(vol_ok, entry_anchor=entry, targets=(target,), allow_vertical_movement=True)
    assert analysis.unreachable_targets == ()
    assert Vec3(3, 3, 0) in analysis.reachable_support_cells

    # 上端からの隣接下ハーフブロック (dy=+0.5) への乗降り合格
    vol_slab = _build_ladder_tower_volume(block_ceiling=False, top_slab=True)
    assert verify_traversal(vol_slab, entry_anchor=entry, targets=(Vec3(2, 5, 0),), allow_vertical_movement=True) == []

    # 天井閉塞はしご: 頭上クリアランス不足で遮断
    vol_blocked = _build_ladder_tower_volume(block_ceiling=True)
    viols_blocked = verify_traversal(vol_blocked, entry_anchor=entry, targets=(target,), allow_vertical_movement=True)
    assert len(viols_blocked) == 1
    assert viols_blocked[0].code == "TRAVERSAL_UNREACHABLE"

    # M1 後方互換 (既定 allow_vertical_movement=False): はしごは非通過
    viols_m1 = verify_traversal(vol_ok, entry_anchor=entry, targets=(target,))
    assert len(viols_m1) == 1
    assert viols_m1[0].code == "TRAVERSAL_UNREACHABLE"
    assert len(detect_traversal_unreachable(vol_ok, entry_anchor=entry, targets=(target,))) == 1


def test_scaffolding_vertical_traversal_pass_blocked_and_m1_compat() -> None:
    """足場柱昇降（中間階＋最上階乗降り）合格、遮断失敗、および M1 非通過互換を検証する。"""
    vol = BlockVolume()
    stone = BlockState.parse("minecraft:stone_bricks")
    scaff = BlockState.parse("minecraft:scaffolding")

    # 1階床 (y=0)
    for x in range(3):
        vol.set(Vec3(x, 0, 0), stone, source_id="f1")
    # 足場柱 (x=1, y=1..6, z=0)
    for y in range(1, 7):
        vol.set(Vec3(1, y, 0), scaff, source_id="scaffolding")
    # 中間階床 (y=2, x=2..3) & 最上階床 (y=6, x=2..3)
    for x in (2, 3):
        vol.set(Vec3(x, 2, 0), stone, source_id="f2")
        vol.set(Vec3(x, 6, 0), stone, source_id="f3")

    entry = Vec3(0, 1, 0)
    targets = (Vec3(3, 3, 0), Vec3(3, 7, 0))

    # M2 (allow_vertical_movement=True): 中間階・最上階とも到達合格
    assert verify_traversal(vol, entry_anchor=entry, targets=targets, allow_vertical_movement=True) == []

    # M1 後方互換 (既定 allow_vertical_movement=False): 足場非通過
    viols_m1 = verify_traversal(vol, entry_anchor=entry, targets=targets)
    assert len(viols_m1) == 2

    # 足場柱途中 (x=1, y=5, z=0) を固体ブロックで遮断 -> 中間階 (y=3..4.8) は到達可、最上階は到達不能
    vol.set(Vec3(1, 5, 0), stone, source_id="blocker")
    viols_blocked = verify_traversal(vol, entry_anchor=entry, targets=targets, allow_vertical_movement=True)
    assert len(viols_blocked) == 1
    assert viols_blocked[0].cells == (Vec3(3, 7, 0),)


@pytest.mark.parametrize("back", ["air", "glass", "oak_slab[type=bottom]"])
def test_invalid_ladder_support(back):
    vol = _build_ladder_tower_volume()
    for y in range(1, 4):
        vol.set(Vec3(2, y, 0), BlockState.parse("minecraft:" + back))
    analysis = analyze_traversal(vol, entry_anchor=Vec3(0, 1, 0), allow_vertical_movement=True)
    assert Vec3(1, 2, 0) not in analysis.reachable_support_cells


def test_scaffolding_needs_grounded_column_within_six():
    vol = BlockVolume()
    for x in range(8):
        vol.set(Vec3(x, 1, 0), BlockState.of("minecraft:scaffolding"))
    for supported, x in ((False, 6), (True, 6), (False, 7)):
        if supported:
            vol.set(Vec3(0, 0, 0), BlockState.of("minecraft:stone"))
        result = analyze_traversal(vol, entry_anchor=Vec3(x, 2, 0), allow_vertical_movement=True)
        assert bool(result.start_nodes) == supported


def test_district_uses_occupied_cells_inside_concavity():
    from dataclasses import replace
    from worldforge.model.vec import AABB
    from worldforge.verify.district_verify import detect_building_overlap_and_setback

    a, b = compile_district(_build_full_district_spec()).buildings[:2]
    cells = frozenset(Vec3(x, 0, z) for x in range(12) for z in range(12) if x < 3 or z < 3)
    a = replace(a, occupied_cells=cells, envelope_bounds=AABB.from_points(cells))
    for start, expected in ((5, []), (4, ["SETBACK_VIOLATION"]), (2, ["BUILDING_OVERLAP"])):
        cells = frozenset(Vec3(x, 0, z) for x in range(start, 10) for z in range(6, 10))
        b = replace(b, occupied_cells=cells, envelope_bounds=AABB.from_points(cells))
        assert [item.code for item in detect_building_overlap_and_setback((a, b))] == expected


@pytest.mark.parametrize("enforce", [True, False])
def test_palette_enforcement_includes_story_and_roof(enforce):
    from dataclasses import replace

    spec = _build_full_district_spec()
    building = spec.plots[0].building.authoring_ir["buildings"][0]
    building["roles"] = {"foundation": "minecraft:gold_block"}
    building["stories"][0]["roles"] = {"wall": "minecraft:diamond_block"}
    building["roof"]["roles"] = {"roof_stairs": "minecraft:birch_stairs"}
    result = compile_district(replace(spec, enforce_palette=enforce))
    ids = {result.volume.get(pos).id for pos in result.buildings[0].occupied_cells}
    for block in ("gold_block", "diamond_block", "birch_stairs"):
        assert ("minecraft:" + block in ids) == (not enforce)
