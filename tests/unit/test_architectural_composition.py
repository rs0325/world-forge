"""建築コンポジション層（B1〜B4: 奥行きフレーム・プロポーション・OKLab対比・副棟/基壇/煙突）の単体テスト。"""

from __future__ import annotations

from dataclasses import replace

import pytest

from worldforge.ir.compiler import _building_outline, compile_authoring_ir
from worldforge.ir.composition import (
    ChimneySpec,
    CompositionSpec,
    PlinthSpec,
    SecondaryMassSpec,
    apply_and_check_proportions,
    build_layered_exterior_frame,
    check_material_contrast,
    compile_building_masses_and_chimneys,
    recommended_roof_overhang,
    resolve_composition_spec,
)
from worldforge.ir.schema import (
    AUTHORING_IR_VERSION,
    NormalizedBuilding,
    NormalizedIR,
    NormalizedPart,
    NormalizedRoof,
    NormalizedStory,
    load_parts_catalog,
)
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.verify.engine import VerificationEngine


def _make_two_story_ir() -> dict:
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "manor",
                "origin": [0, 0],
                "baseY": 0,
                "size": [11, 7],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {
                                "id": "entry_door",
                                "host": "south",
                                "type": "opening.framed_door",
                                "u": 5,
                                "v": 0,
                            },
                            {
                                "id": "s1_win_east",
                                "host": "east",
                                "type": "opening.shuttered_window",
                                "u": 2,
                                "v": 0,
                                "size": [3, 3],
                            },
                        ],
                    },
                    {
                        "id": "s2",
                        "height": 5,
                        "parts": [
                            {
                                "id": "s2_win_south",
                                "host": "south",
                                "type": "opening.shuttered_window",
                                "u": 4,
                                "v": 0,
                                "size": [3, 3],
                            },
                        ],
                    },
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                },
            }
        ],
    }


def _compile_with_b4(
    *,
    plinth: PlinthSpec | None = None,
    secondary_masses: tuple[SecondaryMassSpec, ...] = (),
    chimneys: tuple[ChimneySpec, ...] = (),
    size: tuple[int, int] = (11, 9),
    include_door: bool = True,
):
    parts = (
        [{"id": "door_1", "host": "south", "type": "opening.framed_door", "u": size[0] // 2, "v": 0}]
        if include_door
        else []
    )
    ir_dict = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "house",
                "origin": [0, 0],
                "baseY": 0,
                "size": list(size),
                "facing": "south",
                "stories": [{"id": "s1", "height": 5, "parts": parts}],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    compiled = compile_authoring_ir(ir_dict)
    base_building = compiled.normalized_ir.buildings[0]
    building = replace(
        base_building,
        plinth=plinth,
        secondary_masses=secondary_masses,
        chimneys=chimneys,
    )
    c_s1, n_s1 = compile_building_masses_and_chimneys(
        compiled.volume, building, stage_filter="structural_frame"
    )
    c_s2, n_s2 = compile_building_masses_and_chimneys(
        compiled.volume, building, stage_filter="envelope_roof"
    )
    updated_ir = replace(compiled.normalized_ir, buildings=(building,))
    return (
        compiled.volume,
        updated_ir,
        building,
        (*compiled.clearances, *c_s1, *c_s2),
        (*compiled.notices, *n_s1, *n_s2),
    )


# ---------------------------------------------------------------------------
# プリセット解決・屋根オーバーハング連動
# ---------------------------------------------------------------------------


def test_resolve_composition_spec_presets_and_validation() -> None:
    assert resolve_composition_spec(None) is None
    assert resolve_composition_spec("none") is None

    standard = resolve_composition_spec("standard")
    assert standard is not None
    assert standard.enabled is True
    assert standard.depth_layering is False
    assert standard.auto_size_openings is False
    assert standard.auto_align_openings is False

    layered = resolve_composition_spec("layered")
    assert layered is not None
    assert layered.enabled is True
    assert layered.depth_layering is True
    assert layered.auto_size_openings is True
    assert layered.auto_align_openings is True

    from_map = resolve_composition_spec({"enabled": True, "depthLayering": True, "baySpacing": 3})
    assert from_map == CompositionSpec(enabled=True, depth_layering=True, bay_spacing=3)
    assert resolve_composition_spec(from_map) is from_map

    with pytest.raises(WorldForgeError):
        resolve_composition_spec("invalid_preset")


def test_recommended_roof_overhang_scales_with_depth_layering() -> None:
    compiled = compile_authoring_ir(_make_two_story_ir())
    building = compiled.normalized_ir.buildings[0]

    assert recommended_roof_overhang(building) == 1

    layered_building = replace(building, composition=resolve_composition_spec("layered"))
    assert recommended_roof_overhang(layered_building) == 2

    wide_overhang = replace(
        layered_building,
        roof=replace(layered_building.roof, overhang=3),  # type: ignore[arg-type]
    )
    assert recommended_roof_overhang(wide_overhang) == 3


# ---------------------------------------------------------------------------
# B1: 立面奥行きレイヤリング
# ---------------------------------------------------------------------------


def test_b1_layered_exterior_frame_grounding_clearance_and_verification() -> None:
    compiled = compile_authoring_ir(_make_two_story_ir())
    building = compiled.normalized_ir.buildings[0]
    outline = _building_outline(building)

    # depth_layering=False のときは無操作
    disabled_spec = CompositionSpec(enabled=True, depth_layering=False)
    assert build_layered_exterior_frame(compiled.volume, building, outline, disabled_spec) == set()

    # w=0 の既存セルを記録して破壊されないことを確認
    w0_snapshot = {
        pos: compiled.volume.get(pos)
        for (x, z), faces in outline.items()
        if faces
        for y in range(building.base_y, building.stories[-1].base_y + building.stories[-1].height + 1)
        for pos in (Vec3(x, y, z),)
    }

    spec = resolve_composition_spec("layered")
    assert spec is not None
    struct_ids = build_layered_exterior_frame(compiled.volume, building, outline, spec)
    assert f"{building.source_id}.foundation" in struct_ids
    assert f"{building.source_id}.frame.pillars" in struct_ids
    assert f"{building.source_id}.frame.beams" in struct_ids

    # w=0 外皮が一切壊れていないこと
    for pos, before_state in w0_snapshot.items():
        assert compiled.volume.get(pos) == before_state

    # w=+1 外フレーム柱が配置され、直下 y == base_y に foundation 礎石が連続接地していること
    pillar_positions = [
        pos
        for pos, _state in compiled.volume
        if compiled.volume.source_id_at(pos) == f"{building.source_id}.frame.pillars"
    ]
    assert len(pillar_positions) > 0
    pillar_xz = {(p.x, p.z) for p in pillar_positions}
    for px, pz in pillar_xz:
        base_pos = Vec3(px, building.base_y, pz)
        assert compiled.volume.get(base_pos) is not None
        assert compiled.volume.source_id_at(base_pos) == f"{building.source_id}.foundation"

    # 階間胴差し梁が w=+1 に配置されていること
    beam_positions = [
        pos
        for pos, _state in compiled.volume
        if compiled.volume.source_id_at(pos) == f"{building.source_id}.frame.beams"
    ]
    assert len(beam_positions) > 0

    # VerificationEngine でピンホール・クリアランス・柱支持・片持ちエラー 0 件
    engine = VerificationEngine()
    report = engine.verify(
        compiled.volume,
        build_id="test_b1",
        revision=1,
        normalized_ir=compiled.normalized_ir,
        clearances=[(c.owner_id, c.kind, c.bounds) for c in compiled.clearances],
        structural_source_ids=compiled.structural_source_ids | struct_ids,
        traversal_targets=(),
    )
    error_codes = [v.code for v in report.violations if v.severity == "error"]
    assert error_codes == []


# ---------------------------------------------------------------------------
# B2: プロポーション・スケール規則
# ---------------------------------------------------------------------------


def test_b2_auto_size_and_auto_align_openings() -> None:
    catalog = load_parts_catalog()
    spec = CompositionSpec(
        enabled=True,
        auto_size_openings=True,
        auto_align_openings=True,
    )

    # 1階: 南面に u=2, size=(4, 4) 相当の窓、2階: size=None, u=None の窓
    building = NormalizedBuilding(
        id="villa",
        source_id="villa",
        origin=(0, 0),
        base_y=0,
        size=(11, 9),
        facing="south",
        entry_anchor=Vec3(5, 1, 8),
        roles={"wall": "minecraft:stone_bricks"},
        stories=(
            NormalizedStory(
                id="s1",
                source_id="villa.s1",
                base_y=0,
                height=5,
                roles={},
                parts=(
                    NormalizedPart(
                        source_id="villa.s1.win_1",
                        host="south",
                        part_type="opening.shuttered_window",
                        u=2,
                        v=0,
                        w=0,
                        size=None,
                        roles={},
                        props={},
                        structural=False,
                        stage="openings_trims",
                    ),
                ),
            ),
            NormalizedStory(
                id="s2",
                source_id="villa.s2",
                base_y=5,
                height=5,
                roles={},
                parts=(
                    NormalizedPart(
                        source_id="villa.s2.win_1",
                        host="south",
                        part_type="opening.shuttered_window",
                        u=None,
                        v=0,
                        w=0,
                        size=None,
                        roles={},
                        props={},
                        structural=False,
                        stage="openings_trims",
                    ),
                ),
            ),
        ),
        roof=None,
    )

    updated, notices = apply_and_check_proportions(building, spec, catalog)
    p1 = updated.stories[0].parts[0]
    p2 = updated.stories[1].parts[0]

    # wall_height=4, face_width=11 -> 推奨寸法 (5, 4) が自動適用される
    assert p1.size == (5, 4)
    assert p2.size == (5, 4)
    # 2階 u=None が 1階同面開口中心 (u=2, w=5) へ垂直整列される
    assert p2.u == 2
    assert [n.code for n in notices] == []


def test_b2_detects_all_four_proportion_notices() -> None:
    catalog = load_parts_catalog()
    spec = CompositionSpec(
        enabled=True,
        auto_size_openings=False,
        auto_align_openings=False,
        max_opening_ratio=0.45,
    )

    building = NormalizedBuilding(
        id="diag_house",
        source_id="diag_house",
        origin=(0, 0),
        base_y=0,
        size=(9, 7),
        facing="south",
        entry_anchor=Vec3(4, 1, 6),
        roles={},
        stories=(
            NormalizedStory(
                id="s1",
                source_id="diag_house.s1",
                base_y=0,
                height=5,
                roles={},
                parts=(
                    # 9x4 広壁に極小 3x3 窓（PROPORTION_WINDOW_SCALE）
                    NormalizedPart(
                        source_id="diag_house.s1.win_small",
                        host="south",
                        part_type="opening.shuttered_window",
                        u=1,
                        v=0,
                        w=0,
                        size=(3, 3),
                        roles={},
                        props={},
                        structural=False,
                        stage="openings_trims",
                    ),
                    # 南面へさらに大開口を追加して開口率 > 0.45（PROPORTION_OPENING_RATIO）
                    NormalizedPart(
                        source_id="diag_house.s1.win_wide",
                        host="south",
                        part_type="opening.recessed_window",
                        u=4,
                        v=0,
                        w=0,
                        size=(4, 4),
                        roles={},
                        props={},
                        structural=False,
                        stage="openings_trims",
                    ),
                ),
            ),
            NormalizedStory(
                id="s2",
                source_id="diag_house.s2",
                base_y=5,
                height=5,
                roles={},
                parts=(
                    # 1階開口中心 (2.5, 6.0) から 2 マス以上ずれた配置（PROPORTION_VERTICAL_MISALIGNMENT）
                    NormalizedPart(
                        source_id="diag_house.s2.win_offset",
                        host="south",
                        part_type="opening.recessed_window",
                        u=3,
                        v=0,
                        w=0,
                        size=(3, 4),
                        roles={},
                        props={},
                        structural=False,
                        stage="openings_trims",
                    ),
                ),
            ),
        ),
        roof=NormalizedRoof(
            source_id="diag_house.roof",
            roof_type="gable",
            axis="x",
            overhang=1,
            backing=True,
            base_y=10,
            roles={},
            # 主棟幅 9 に対して幅 6（> 50%）かつ高過大（PROPORTION_DORMER_DOMINANCE）
            dormers=({"dormerId": "huge_dormer", "face": "south", "centerU": 4, "width": 6, "windowHeight": 4},),
        ),
    )

    _, notices = apply_and_check_proportions(building, spec, catalog)
    codes = {n.code for n in notices}
    assert "PROPORTION_WINDOW_SCALE" in codes
    assert "PROPORTION_VERTICAL_MISALIGNMENT" in codes
    assert "PROPORTION_DORMER_DOMINANCE" in codes
    assert "PROPORTION_OPENING_RATIO" in codes


# ---------------------------------------------------------------------------
# B3: OKLab 明度・知覚コントラスト診断
# ---------------------------------------------------------------------------


def test_b3_material_contrast_detects_same_tone_and_passes_contrasting_palette() -> None:
    spec = CompositionSpec(enabled=True, min_delta_l=0.08, min_delta_e=0.10)

    low_contrast_building = NormalizedBuilding(
        id="spruce_box",
        source_id="spruce_box",
        origin=(0, 0),
        base_y=0,
        size=(9, 7),
        facing="south",
        entry_anchor=Vec3(4, 1, 6),
        roles={
            "wall": "minecraft:spruce_planks",
            "trim_stairs": "minecraft:spruce_stairs",
            "door": "minecraft:spruce_door",
            "pillar": "minecraft:spruce_log",
            "gable_wall": "minecraft:spruce_planks",
            "roof_stairs": "minecraft:spruce_stairs",
        },
        stories=(
            NormalizedStory(id="s1", source_id="spruce_box.s1", base_y=0, height=4, roles={}),
        ),
        roof=NormalizedRoof(
            source_id="spruce_box.roof",
            roof_type="gable",
            axis="x",
            overhang=1,
            backing=True,
            base_y=4,
            roles={"gable_wall": "minecraft:spruce_planks", "roof_stairs": "minecraft:spruce_stairs"},
        ),
    )

    low_notices = check_material_contrast(low_contrast_building, spec)
    low_sources = {n.source_id for n in low_notices}
    assert all(n.code == "LOW_MATERIAL_CONTRAST" for n in low_notices)
    assert "spruce_box.roles.door" in low_sources
    assert "spruce_box.roles.trim_stairs" in low_sources
    assert "spruce_box.roles.roof_stairs" in low_sources
    # 同形状対比候補が提案テキストに含まれること
    door_notice = next(n for n in low_notices if n.source_id == "spruce_box.roles.door")
    assert "_door" in door_notice.message
    trim_notice = next(n for n in low_notices if n.source_id == "spruce_box.roles.trim_stairs")
    assert "_stairs" in trim_notice.message

    # 石壁 × トウヒ枠/扉/柱/屋根 の高コントラスト構成は 0 件
    high_contrast_building = replace(
        low_contrast_building,
        id="stone_villa",
        source_id="stone_villa",
        roles={
            "wall": "minecraft:stone_bricks",
            "trim_stairs": "minecraft:spruce_stairs",
            "door": "minecraft:spruce_door",
            "pillar": "minecraft:spruce_log",
            "gable_wall": "minecraft:white_concrete",
            "roof_stairs": "minecraft:spruce_stairs",
        },
        roof=replace(
            low_contrast_building.roof,  # type: ignore[arg-type]
            source_id="stone_villa.roof",
            roles={"gable_wall": "minecraft:white_concrete", "roof_stairs": "minecraft:spruce_stairs"},
        ),
    )
    high_notices = check_material_contrast(high_contrast_building, spec)
    assert high_notices == []


# ---------------------------------------------------------------------------
# B4: 基壇・副ボリューム（下屋・ポーチ・出窓ベイ）・煙突
# ---------------------------------------------------------------------------


def test_b4_plinth_water_table_and_entry_step_clearance() -> None:
    volume, ir, building, clearances, _ = _compile_with_b4(
        plinth=PlinthSpec(height=1, water_table=True, role="foundation"),
        size=(9, 7),
    )

    # 玄関前面（entry_anchor + south）には door_step スラブが置かれ、直上の door_exterior は空いている
    entry_front_base = Vec3(building.entry_anchor.x, building.base_y, building.entry_anchor.z + 1)
    step_state = volume.get(entry_front_base)
    assert step_state is not None
    assert step_state.id.endswith("_slab")
    assert volume.source_id_at(entry_front_base) == f"{building.source_id}.foundation"
    assert volume.get(entry_front_base + Vec3(0, 1, 0)) is None

    # 玄関以外の外周 w=+1 には水切り階段が置かれ、foundation sourceId で接地している
    side_plinth_pos = Vec3(building.origin[0] + 1, building.base_y, building.origin[1] - 1)
    side_state = volume.get(side_plinth_pos)
    assert side_state is not None
    assert side_state.id.endswith("_stairs")
    assert volume.source_id_at(side_plinth_pos) == f"{building.source_id}.foundation"

    report = VerificationEngine().verify(
        volume,
        build_id="test_b4_plinth",
        revision=1,
        normalized_ir=ir,
        clearances=[(c.owner_id, c.kind, c.bounds) for c in clearances],
    )
    assert [v.code for v in report.violations if v.severity == "error"] == []


def test_b4_secondary_masses_and_chimneys_pass_verification() -> None:
    masses = (
        SecondaryMassSpec(
            id="east_lean",
            kind="lean_to",
            attach_face="east",
            width=5,
            depth=2,
            u_offset=2,
            height=3,
            roof_pitch="shallow",
        ),
        SecondaryMassSpec(
            id="south_porch",
            kind="porch",
            attach_face="south",
            width=3,
            depth=2,
            u_offset=4,
            height=3,
        ),
        SecondaryMassSpec(
            id="west_bay",
            kind="bay_projection",
            attach_face="west",
            width=3,
            depth=1,
            u_offset=3,
            height=3,
        ),
    )
    chimneys = (
        ChimneySpec(id="north_flue", face="north", u=5, width=1, top_offset=2, role="foundation"),
        ChimneySpec(id="core_flue", face="interior", u=3, width=1, top_offset=2, role="foundation"),
    )

    volume, ir, building, clearances, _ = _compile_with_b4(
        secondary_masses=masses,
        chimneys=chimneys,
        size=(11, 9),
        include_door=True,
    )

    # sourceId 付与と煙突頂部高さの確認
    source_ids = {volume.source_id_at(pos) for pos, _ in volume}
    assert f"{building.source_id}.mass.east_lean" in source_ids
    assert f"{building.source_id}.mass.east_lean.roof" in source_ids
    assert f"{building.source_id}.mass.south_porch" in source_ids
    assert f"{building.source_id}.mass.south_porch.roof" in source_ids
    assert f"{building.source_id}.mass.west_bay" in source_ids
    assert f"{building.source_id}.mass.west_bay.roof" in source_ids
    assert f"{building.source_id}.chimney.north_flue" in source_ids
    assert f"{building.source_id}.chimney.core_flue" in source_ids

    # ポーチのクリアランス予約が返されること
    assert any(c.kind == "porch_entry" for c in clearances)

    # 煙突は y == base_y に foundation 接地し、屋根頂点より高く立ち上がること
    north_flue_cells = [
        pos
        for pos, _ in volume
        if volume.source_id_at(pos) == f"{building.source_id}.chimney.north_flue"
    ]
    assert north_flue_cells
    fx, fz = north_flue_cells[0].x, north_flue_cells[0].z
    assert volume.source_id_at(Vec3(fx, building.base_y, fz)) == f"{building.source_id}.foundation"
    max_flue_y = max(p.y for p in north_flue_cells)
    assert max_flue_y > building.roof.base_y + 4  # type: ignore[union-attr]

    # VerificationEngine 全チェック（接地・面接触・片持ち・柱支持・ピンホール・クリアランス）エラー 0 件
    report = VerificationEngine().verify(
        volume,
        build_id="test_b4_masses",
        revision=1,
        normalized_ir=ir,
        clearances=[(c.owner_id, c.kind, c.bounds) for c in clearances],
    )
    errors = [(v.code, v.source_id, v.message) for v in report.violations if v.severity == "error"]
    assert errors == []


def test_b4_validation_porch_min_height_bay_depth_and_lean_to_steep() -> None:
    """ポーチ最小高さ3・出窓奥行<=2・幅>=3検証、および下屋 steep 2:1 勾配・実屋根準拠煙突高さを確認する。"""
    from worldforge.ir.normalizer import normalize_authoring_ir

    # 1. porch height=2 は拒否されること
    with pytest.raises(WorldForgeError):
        _compile_with_b4(
            secondary_masses=(
                SecondaryMassSpec(
                    id="low_porch", kind="porch", attach_face="south", width=3, depth=2, height=2
                ),
            )
        )

    # 2. bay_projection depth=3 は暗黙クランプせず拒否されること
    with pytest.raises(WorldForgeError):
        _compile_with_b4(
            secondary_masses=(
                SecondaryMassSpec(
                    id="deep_bay", kind="bay_projection", attach_face="west", width=3, depth=3, height=3
                ),
            )
        )

    # 3. width=2 は暗黙に 3 へ書き換えず拒否されること
    with pytest.raises(WorldForgeError):
        _compile_with_b4(
            secondary_masses=(
                SecondaryMassSpec(
                    id="narrow_lean", kind="lean_to", attach_face="east", width=2, depth=2, height=3
                ),
            )
        )

    # 4. roof.profile='upturned' 別名は廃止され拒否されること
    ir_upturned = _make_two_story_ir()
    ir_upturned["buildings"][0]["roof"]["profile"] = "upturned"
    with pytest.raises(WorldForgeError):
        normalize_authoring_ir(ir_upturned)

    # 5. lean_to の roof_pitch='steep' は standard より高く 2:1 勾配で展開されること
    vol_std, _, b_std, _, _ = _compile_with_b4(
        secondary_masses=(
            SecondaryMassSpec(
                id="lean_std", kind="lean_to", attach_face="east", width=3, depth=3, height=3, roof_pitch="standard"
            ),
        )
    )
    vol_steep, _, b_steep, _, _ = _compile_with_b4(
        secondary_masses=(
            SecondaryMassSpec(
                id="lean_steep", kind="lean_to", attach_face="east", width=3, depth=3, height=3, roof_pitch="steep"
            ),
        )
    )
    max_y_std = max(
        p.y for p, _ in vol_std if vol_std.source_id_at(p) == f"{b_std.source_id}.mass.lean_std.roof"
    )
    max_y_steep = max(
        p.y for p, _ in vol_steep if vol_steep.source_id_at(p) == f"{b_steep.source_id}.mass.lean_steep.roof"
    )
    assert max_y_steep > max_y_std

    # 6. 煙突頂部は急勾配屋根の実際の最高点 + top_offset を確実に上回ること
    steep_ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "steep_house",
                "size": [9, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [{"host": "south", "type": "opening.framed_door", "u": 4}],
                    }
                ],
                "chimneys": [
                    {"id": "flue", "face": "north", "u": 4, "width": 1, "topOffset": 2}
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "pitch": "steep"},
            }
        ],
    }
    compiled_steep = compile_authoring_ir(steep_ir)
    roof_peak = max(
        p.y
        for p, _ in compiled_steep.volume
        if (compiled_steep.volume.source_id_at(p) or "").startswith("steep_house.roof")
    )
    chimney_peak = max(
        p.y
        for p, _ in compiled_steep.volume
        if compiled_steep.volume.source_id_at(p) == "steep_house.chimney.flue"
    )
    assert chimney_peak == roof_peak + 2
