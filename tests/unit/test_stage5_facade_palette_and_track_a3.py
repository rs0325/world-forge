"""Issue #27 (Wave 4B / Milestone 6): 段階5 建築面 + Authoring IR palette 配線 + Track A-3 自動試験。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from worldforge.ir.compiler import compile_authoring_ir, patch_part
from worldforge.ir.composition import (
    BuildingFacadeEvaluation,
    evaluate_building_facades,
)
from worldforge.ir.normalizer import normalize_authoring_ir
from worldforge.ir.palette_resolver import (
    MaterialPaletteResolver,
    PaletteIntent,
    SlotIntent,
)
from worldforge.ir.schema import AUTHORING_IR_VERSION, NormalizedIR
from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes

_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "schemas" / "authoring_ir.schema.json"
)


def _load_schema() -> dict[str, Any]:
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


def _stone_medieval_palette_dict(*, weathering: float = 0.55) -> dict[str, Any]:
    return {
        "theme": "medieval",
        "weathering": weathering,
        "wall": {
            "fixedBlock": "minecraft:stone_bricks",
            "material": "stone",
            "texture": "brick",
        },
        "roof": {
            "material": "wood",
            "texture": "planks",
        },
        "foundation": {
            "fixedBlock": "minecraft:cobblestone",
            "material": "stone",
        },
        "floor": {
            "fixedBlock": "minecraft:oak_planks",
            "material": "wood",
        },
        "maxVariations": 2,
        "wavelength": 8.0,
        "seedOffset": 7,
    }


def _base_cottage_ir(
    *,
    palette: dict[str, Any] | None = None,
    decoration_density: float | None = None,
    roles: dict[str, str] | None = None,
    material_shader: dict[str, Any] | str | None = None,
    roof: dict[str, Any] | None = None,
    size: list[int] | None = None,
) -> dict[str, Any]:
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b1",
                "size": size or [11, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {
                                "id": "door_s",
                                "host": "south",
                                "type": "opening.framed_door",
                                "u": (size[0] if size else 11) // 2,
                                "v": 0,
                            },
                            {
                                "id": "win_n",
                                "host": "north",
                                "type": "opening.shuttered_window",
                                "u": 2,
                                "v": 1,
                                "size": [3, 3],
                            },
                        ],
                    }
                ],
                "roof": roof or {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    if palette is not None:
        ir["palette"] = palette
    if decoration_density is not None:
        ir["decorationDensity"] = decoration_density
    if roles is not None:
        ir["roles"] = roles
    if material_shader is not None:
        ir["materialShader"] = material_shader
    return ir


def _snapshot_volume(volume: BlockVolume) -> dict[Vec3, tuple[BlockState, str | None, CellAttributes]]:
    return {
        pos: (state, volume.source_id_at(pos), volume.attributes(pos))
        for pos, state in volume
    }


# ---------------------------------------------------------------------------
# 1. PaletteIntent 往復シリアライズ・スキーマ検証・ロール優先順位・Stage 4 シェーダ配線
# ---------------------------------------------------------------------------


def test_palette_intent_roundtrip_and_schema_validation() -> None:
    slot_full = SlotIntent(
        color="gray",
        oklab=(0.55, 0.01, -0.02),
        material="stone",
        sub_material="deepslate",
        texture="brick",
        processing_level=0.80,
        roughness=0.25,
        regularity=0.75,
        degradation="clean",
        fixed_block="minecraft:stone_bricks",
        required_family_shapes=("stairs", "slab"),
    )
    assert SlotIntent.from_dict(slot_full.to_dict()) == slot_full

    slot_empty_shapes = SlotIntent(fixed_block="minecraft:spruce_planks", required_family_shapes=())
    assert SlotIntent.from_dict(slot_empty_shapes.to_dict()) == slot_empty_shapes
    assert slot_empty_shapes.to_dict()["requiredFamilyShapes"] == []

    slot_default = SlotIntent()
    assert slot_default.to_dict() == {}
    assert SlotIntent.from_dict(slot_default.to_dict()) == slot_default

    intent = PaletteIntent(
        theme="gothic",
        weathering=0.45,
        allow_fantasy=False,
        wall=slot_full,
        roof=slot_empty_shapes,
        max_variations=3,
        wavelength=9.5,
        seed_offset=13,
    )
    serialized = intent.to_dict()
    assert PaletteIntent.from_dict(serialized) == intent
    assert "foundation" not in serialized
    assert "floor" not in serialized
    assert "decor" not in serialized

    schema = _load_schema()
    ir_with_palette = _base_cottage_ir(palette=_stone_medieval_palette_dict())
    ir_with_palette["buildings"][0]["palette"] = serialized
    jsonschema.validate(ir_with_palette, schema)

    # スキーマ違反（wavelength 範囲外・未知キー）を拒否
    bad_ir = _base_cottage_ir(palette={"theme": "medieval", "wavelength": 99.0})
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad_ir, schema)

    bad_extra = _base_cottage_ir(palette={"theme": "medieval", "unknownField": 1})
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad_extra, schema)


def test_role_priority_style_lt_palette_lt_explicit_and_building_override() -> None:
    root_palette = _stone_medieval_palette_dict()
    b2_palette = {
        "theme": "gothic",
        "weathering": 0.40,
        "wall": {"fixedBlock": "minecraft:deepslate_bricks"},
        "roof": {"fixedBlock": "minecraft:dark_oak_planks", "requiredFamilyShapes": []},
    }
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "palette": root_palette,
        "roles": {
            "floor": "minecraft:birch_planks",
        },
        "buildings": [
            {
                "id": "b1",
                "origin": [0, 0],
                "size": [9, 7],
                "facing": "south",
                "stories": [{"id": "s1", "height": 4, "parts": []}],
            },
            {
                "id": "b2",
                "origin": [16, 0],
                "size": [9, 7],
                "facing": "south",
                "palette": b2_palette,
                "roles": {"door": "minecraft:spruce_door"},
                "stories": [{"id": "s1", "height": 4, "parts": []}],
            },
        ],
    }
    norm = normalize_authoring_ir(ir)
    b1, b2 = norm.buildings

    # style 既定 (oak_planks) < root palette (stone_bricks)
    assert b1.roles["wall"] == "minecraft:stone_bricks"
    # root palette (oak_planks) < 明示 roles 上書き (birch_planks)
    assert b1.roles["floor"] == "minecraft:birch_planks"
    # 棟別 building.palette はルート palette より優先
    assert b2.roles["wall"] == "minecraft:deepslate_bricks"
    # 明示 roles 上書き（root / building）は building.palette より優先
    assert b2.roles["floor"] == "minecraft:birch_planks"
    assert b2.roles["door"] == "minecraft:spruce_door"

    # NormalizedIR.to_dict() 経由の再正規化・再コンパイルでも root / building palette が脱落しない
    dumped = norm.to_dict()
    assert "palette" in dumped
    assert "palette" not in dumped["buildings"][0]
    assert "palette" in dumped["buildings"][1]
    renorm = normalize_authoring_ir(dumped)
    assert renorm.palette == norm.palette
    assert renorm.buildings[0].palette is None
    assert renorm.buildings[1].palette == norm.buildings[1].palette


def test_stage4_shader_priority_and_density_blend_and_patch_part_repro() -> None:
    palette = _stone_medieval_palette_dict(weathering=0.75)

    # ② palette 由来シェーダが有効になり、石レンガ外壁に変化材質（苔/ひび石レンガ等）が混色される
    ir_palette_only = _base_cottage_ir(palette=palette, size=[15, 9])
    res_pal = compile_authoring_ir(ir_palette_only)
    wall_ids_pal = {
        state.id
        for pos, state in res_pal.volume
        if res_pal.volume.attributes(pos).role == "wall"
    }
    assert "minecraft:stone_bricks" in wall_ids_pal
    assert len(wall_ids_pal) >= 2, f"palette 由来シェーダによる混色が発生していません: {wall_ids_pal}"

    # ① 明示 materialShader が ② palette 由来シェーダより優先される
    explicit_shader = {
        "name": "explicit_override",
        "seed": 1,
        "noise": {"wavelength": 6.0, "octaves": 2},
        "rules": [
            {
                "name": "force_cracked",
                "target_roles": ["wall"],
                "target_blocks": ["minecraft:stone_bricks"],
                "base_layers": [["minecraft:cracked_stone_bricks", 1.0]],
            }
        ],
    }
    ir_explicit = _base_cottage_ir(palette=palette, material_shader=explicit_shader, size=[15, 9])
    res_exp = compile_authoring_ir(ir_explicit)
    wall_ids_exp = {
        state.id
        for pos, state in res_exp.volume
        if res_exp.volume.attributes(pos).role == "wall"
    }
    assert wall_ids_exp == {"minecraft:cracked_stone_bricks"}

    # ③ palette=None かつ decorationDensity=1.0 時は既存テーマプリセットシェーダが適用される
    res_preset = compile_authoring_ir(_base_cottage_ir(palette=None, decoration_density=1.0, size=[15, 9]))
    wall_ids_preset = {
        state.id
        for pos, state in res_preset.volume
        if res_preset.volume.attributes(pos).role == "wall"
    }
    assert "minecraft:oak_planks" in wall_ids_preset
    assert "minecraft:stone_bricks" not in wall_ids_preset

    # decorationDensity 指定時は空間ブレンド連動（d=0.0 では混色 0、d=1.0 では混色あり）
    res_d0 = compile_authoring_ir(_base_cottage_ir(palette=palette, decoration_density=0.0, size=[15, 9]))
    wall_ids_d0 = {
        state.id
        for pos, state in res_d0.volume
        if res_d0.volume.attributes(pos).role == "wall"
    }
    assert wall_ids_d0 == {"minecraft:stone_bricks"}

    res_d1 = compile_authoring_ir(_base_cottage_ir(palette=palette, decoration_density=1.0, size=[15, 9]))
    wall_ids_d1 = {
        state.id
        for pos, state in res_d1.volume
        if res_d1.volume.attributes(pos).role == "wall"
    }
    assert len(wall_ids_d1) >= 2

    # NormalizedIR.to_dict() 再コンパイルで同一ボリューム・ロール・locked_stair_positions を再現
    recompiled = compile_authoring_ir(res_d1.normalized_ir.to_dict())
    assert _snapshot_volume(recompiled.volume) == _snapshot_volume(res_d1.volume)
    assert recompiled.locked_stair_positions == res_d1.locked_stair_positions
    assert recompiled.normalized_ir.palette == res_d1.normalized_ir.palette

    # patch_part 再構築経路でも同じ変更を生 IR へ反映した結果と完全一致する（座標・ブロック・シェーダ・ロック座標）
    patched_ir = patch_part(res_d1.normalized_ir, "b1.s1.win_n", {"u": 3})
    assert patched_ir.palette == res_d1.normalized_ir.palette
    res_patched = compile_authoring_ir(patched_ir)

    raw_modified_ir = _base_cottage_ir(palette=palette, decoration_density=1.0, size=[15, 9])
    raw_modified_ir["buildings"][0]["stories"][0]["parts"][1]["u"] = 3
    res_raw_modified = compile_authoring_ir(raw_modified_ir)

    assert _snapshot_volume(res_patched.volume) == _snapshot_volume(res_raw_modified.volume)
    assert res_patched.locked_stair_positions == res_raw_modified.locked_stair_positions
    assert res_patched.normalized_ir.buildings[0].roles == res_raw_modified.normalized_ir.buildings[0].roles


def test_palette_preserves_structural_symmetry_with_world_asymmetric_mixing() -> None:
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "palette": _stone_medieval_palette_dict(weathering=0.75),
        "defs": {
            "win": {"type": "opening.shuttered_window", "size": [3, 3]},
        },
        "buildings": [
            {
                "id": "sym",
                "origin": [0, 0],
                "size": [15, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 7, "v": 0},
                        ],
                        "ops": [
                            {
                                "op": "mirror",
                                "axis": "u",
                                "at": "center",
                                "target": {
                                    "op": "instance",
                                    "ref": "win",
                                    "id": "front_win",
                                    "host": "south",
                                    "u": 2,
                                    "v": 1,
                                },
                            }
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    res = compile_authoring_ir(ir)
    vol = res.volume
    # 南壁 (z=8) の左右対称ペアで構造ロール一致かつ混色ブロック非対称ペアが少なくとも 1 つ存在
    asym_material_pairs = 0
    for y in range(1, 5):
        for x in range(1, 7):
            mx = 14 - x
            p_l, p_r = Vec3(x, y, 8), Vec3(mx, y, 8)
            role_l, role_r = vol.attributes(p_l).role, vol.attributes(p_r).role
            assert role_l == role_r, f"構造ロールが左右非対称です: {p_l}={role_l} vs {p_r}={role_r}"
            if role_l == "wall":
                st_l, st_r = vol.get(p_l), vol.get(p_r)
                assert st_l is not None and st_r is not None
                if st_l.id != st_r.id:
                    asym_material_pairs += 1
    assert asym_material_pairs >= 1


# ---------------------------------------------------------------------------
# 2. ファサード統合評価 API（陽性: 複合屋根・ドーマー・破風・異素材対比 + 陰性 4 種）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("roof_type", "roof_extra"),
    [
        (
            "gable_multi",
            {
                "wings": [
                    {"origin": [0, 0], "size": [15, 9], "axis": "x"},
                    {"origin": [4, -4], "size": [7, 5], "axis": "z"},
                ],
                "dormers": [{"id": "d1", "face": "south", "centerU": 7, "width": 3, "windowHeight": 2}],
            },
        ),
        (
            "hip",
            {
                "dormers": [{"id": "d1", "face": "south", "centerU": 7, "width": 3, "windowHeight": 2}],
            },
        ),
        (
            "irimoya",
            {
                "irimoyaHipHeight": 2,
                "dormers": [{"id": "d1", "face": "south", "centerU": 7, "width": 3, "windowHeight": 2}],
            },
        ),
    ],
)
def test_facade_evaluation_positive_compound_roofs_with_palette_and_ops(
    roof_type: str,
    roof_extra: dict[str, Any],
) -> None:
    roof_cfg: dict[str, Any] = {
        "type": roof_type,
        "axis": "x",
        "overhang": 1,
        "backing": True,
        "parts": [
            {"id": "barge_e", "host": "east", "type": "eave.backed_bargeboard", "u": 4},
        ],
        **roof_extra,
    }
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "palette": _stone_medieval_palette_dict(weathering=0.45),
        "roles": {
            # 石壁 x 暗色木枠/柱 x 暗色屋根の意図した異素材対比
            "pillar": "minecraft:dark_oak_log",
            "beam": "minecraft:dark_oak_log",
            "trim_stairs": "minecraft:dark_oak_stairs",
            "door": "minecraft:dark_oak_door",
            "roof_stairs": "minecraft:dark_oak_stairs",
            "roof_backing": "minecraft:dark_oak_stairs",
            "roof_ridge_cap": "minecraft:dark_oak_slab",
        },
        "defs": {
            "win": {"type": "opening.shuttered_window", "size": [3, 3]},
        },
        "buildings": [
            {
                "id": "manor",
                "origin": [0, 0],
                "size": [15, 9],
                "facing": "south",
                "composition": "standard",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "entry", "host": "south", "type": "opening.framed_door", "u": 7, "v": 0},
                        ],
                        "ops": [
                            {
                                "op": "mirror",
                                "axis": "u",
                                "at": "center",
                                "target": {
                                    "op": "repeat",
                                    "direction": "u",
                                    "count": 2,
                                    "step": 3,
                                    "target": {
                                        "op": "instance",
                                        "ref": "win",
                                        "id": "s_win",
                                        "host": "south",
                                        "u": 1,
                                        "v": 1,
                                    },
                                },
                            },
                            {
                                "op": "mirror",
                                "axis": "u",
                                "at": "center",
                                "overrides": [{"side": "right", "omit": True}],
                                "target": {
                                    "id": "one_point_lantern",
                                    "host": "south",
                                    "type": "prop.wall_lantern",
                                    "u": 0,
                                    "v": 2,
                                },
                            },
                            {
                                "op": "mirror",
                                "axis": "u",
                                "at": "center",
                                "variations": [{"side": "right", "roles": {"corbel": "minecraft:spruce_stairs"}}],
                                "target": {
                                    "id": "cap",
                                    "host": "south",
                                    "type": "joint.column_capital",
                                    "u": 0,
                                    "v": 3,
                                },
                            },
                        ],
                    }
                ],
                "roof": roof_cfg,
            }
        ],
    }

    compiled = compile_authoring_ir(ir)
    ev: BuildingFacadeEvaluation = evaluate_building_facades(
        compiled.volume, compiled.normalized_ir.buildings[0]
    )
    assert ev.roof_type == roof_type
    assert ev.passed is True, f"陽性ファサードが不合格: {[n.to_dict() for n in ev.notices]}"
    assert ev.dormers_ok is True
    assert ev.bargeboard_detected is True
    assert ev.asymmetric_props_ok is True
    reported_layers = {m.role for m in ev.role_mixing_reports}
    assert "s1.wall" in reported_layers
    assert "roof" in reported_layers
    assert all(m.compatible for m in ev.role_mixing_reports), (
        f"部位間異素材対比で誤拒否が発生しました: {[m.to_dict() for m in ev.role_mixing_reports]}"
    )


def test_facade_evaluation_negative_low_contrast() -> None:
    # 全主要部位をほぼ同明度のオーク材に統一した単調ファサード
    ir = _base_cottage_ir(
        roles={
            "wall": "minecraft:oak_planks",
            "gable_wall": "minecraft:oak_planks",
            "pillar": "minecraft:oak_planks",
            "trim_stairs": "minecraft:oak_stairs",
            "door": "minecraft:oak_door",
            "roof_stairs": "minecraft:oak_stairs",
            "roof_backing": "minecraft:oak_stairs",
        }
    )
    compiled = compile_authoring_ir(ir)
    ev = evaluate_building_facades(compiled.volume, compiled.normalized_ir.buildings[0])
    assert ev.passed is False
    codes = {n.code for n in ev.notices}
    assert "FACADE_LOW_CONTRAST" in codes


def test_facade_evaluation_negative_excessive_opening_ratio() -> None:
    ir = _base_cottage_ir(
        roles={
            "wall": "minecraft:stone_bricks",
            "gable_wall": "minecraft:stone_bricks",
            "pillar": "minecraft:dark_oak_log",
            "trim_stairs": "minecraft:dark_oak_stairs",
            "door": "minecraft:dark_oak_door",
            "roof_stairs": "minecraft:dark_oak_stairs",
        },
        size=[9, 7],
    )
    # 南壁（内側幅 7 x 高さ 4 = 28 マス）に大開口＋扉を並べて実開口率 > 0.45 (14/28=0.50) にする
    ir["buildings"][0]["stories"][0]["parts"] = [
        {"id": "w1", "host": "south", "type": "opening.recessed_window", "u": 1, "v": 0, "size": [3, 4]},
        {"id": "d1", "host": "south", "type": "opening.framed_door", "u": 4, "v": 0},
        {"id": "w2", "host": "south", "type": "opening.recessed_window", "u": 5, "v": 0, "size": [3, 4]},
    ]
    compiled = compile_authoring_ir(ir)
    ev = evaluate_building_facades(compiled.volume, compiled.normalized_ir.buildings[0])
    assert ev.passed is False
    codes = {n.code for n in ev.notices}
    assert "FACADE_OPENING_RATIO_EXCEEDED" in codes
    south_ev = next(e for e in ev.elevations if e.face == "south")
    assert south_ev.opening_ratio_ok is False
    assert south_ev.opening_ratio > 0.45


def test_facade_evaluation_negative_mixed_processing_level_in_same_wall_layer() -> None:
    ir = _base_cottage_ir(
        roles={
            "wall": "minecraft:stone_bricks",
            "gable_wall": "minecraft:stone_bricks",
            "pillar": "minecraft:dark_oak_log",
            "trim_stairs": "minecraft:dark_oak_stairs",
            "door": "minecraft:dark_oak_door",
            "roof_stairs": "minecraft:dark_oak_stairs",
        },
        material_shader={
            "name": "bad_mixed_processing",
            "seed": 3,
            "noise": {"wavelength": 6.0, "octaves": 2},
            "rules": [
                {
                    "name": "bad_wall_mix",
                    "target_roles": ["wall"],
                    "target_blocks": ["minecraft:stone_bricks"],
                    "base_layers": [
                        ["minecraft:stone_bricks", 0.34],
                        ["minecraft:cobblestone", 0.33],
                        ["minecraft:andesite", 0.33],
                    ],
                }
            ],
        },
    )
    compiled = compile_authoring_ir(ir)
    ev = evaluate_building_facades(compiled.volume, compiled.normalized_ir.buildings[0])
    assert ev.passed is False
    codes = {n.code for n in ev.notices}
    assert "FACADE_LAYER_MIXING_INCOMPATIBLE" in codes
    wall_mix = next(m for m in ev.role_mixing_reports if m.role == "s1.wall")
    assert wall_mix.compatible is False
    assert any("processing_level_mismatch" in reasons for _, _, reasons in wall_mix.incompatible_pairs)


def test_facade_evaluation_negative_oversized_dormer() -> None:
    ir = _base_cottage_ir(
        roles={
            "wall": "minecraft:stone_bricks",
            "gable_wall": "minecraft:stone_bricks",
            "pillar": "minecraft:dark_oak_log",
            "trim_stairs": "minecraft:dark_oak_stairs",
            "door": "minecraft:dark_oak_door",
            "roof_stairs": "minecraft:dark_oak_stairs",
        },
        size=[11, 9],
        roof={
            "type": "gable_multi",
            "axis": "x",
            "overhang": 1,
            "backing": True,
            "dormers": [
                {"id": "huge_d", "face": "south", "centerU": 5, "width": 7, "windowHeight": 2}
            ],
        },
    )
    compiled = compile_authoring_ir(ir)
    ev = evaluate_building_facades(compiled.volume, compiled.normalized_ir.buildings[0])
    assert ev.passed is False
    assert ev.dormers_ok is False
    codes = {n.code for n in ev.notices}
    assert "FACADE_DORMER_OVERSIZED" in codes


# ---------------------------------------------------------------------------
# 3. 並行 Track A-3: 無地壁面ベイ自動割付・小物統合二重配置ゼロ・不干渉・永続 IR 非改変・後方互換
# ---------------------------------------------------------------------------


def test_track_a3_plain_wall_symmetric_bays_one_point_props_and_non_interference() -> None:
    # south: 明示 door、north: secondaryMass (lean_to)、east: chimney、west: 完全無地壁面
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "decorationDensity": 0.45,
        "buildings": [
            {
                "id": "a3",
                "origin": [0, 0],
                "size": [11, 11],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "door_s", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                        ],
                    }
                ],
                "secondaryMasses": [
                    {"id": "shed_n", "kind": "lean_to", "attachFace": "north", "width": 5, "depth": 2}
                ],
                "chimneys": [
                    {"id": "chim_e", "face": "east", "u": 5, "width": 1, "topOffset": 2}
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }

    norm_before = normalize_authoring_ir(ir)
    compiled = compile_authoring_ir(ir)

    # 永続 IR（NormalizedIR / NormalizedBuilding.parts / next_part_seq）が改変されないこと
    assert compiled.normalized_ir.buildings[0].stories[0].parts == norm_before.buildings[0].stories[0].parts
    assert compiled.normalized_ir.next_part_seq == norm_before.next_part_seq
    assert compiled.normalized_ir.to_dict() == norm_before.to_dict()

    vol = compiled.volume
    ox, oz = 0, 0
    bw, bd = 11, 11
    plain_bay_positions = [
        pos for pos, _ in vol if vol.source_id_at(pos) == "a3.decor.plain_bay"
    ]
    assert plain_bay_positions, "無地壁面 (west) に Track A-3 ベイ自動割付が生成されていません"

    # west 面 (x == ox - 1) のみに生成され、south/north/east には完全不干渉であること
    for pos in plain_bay_positions:
        assert pos.x == ox - 1, f"非無地壁面側へ plain_bay が漏れています: {pos}"

    # 対称性検証: west 面 (z in 1..9, 中心 z=5) に対して z と (10 - z) が完全対称であること
    west_bay_zs = {pos.z for pos in plain_bay_positions}
    assert all((bd - 1 - z) in west_bay_zs for z in west_bay_zs), (
        f"無地壁面のベイ割付が左右対称ではありません: {sorted(west_bay_zs)}"
    )

    # 無地壁面 (west) のランタンは片側ワンポイント 1 箇所のみ・プランターと二重配置ゼロ
    west_lantern_cols = {
        (pos.x, pos.z)
        for pos, st in vol
        if vol.source_id_at(pos) == "a3.decor.wall_lantern"
        and pos.x == ox - 1
        and st.id in ("minecraft:lantern", "minecraft:soul_lantern")
    }
    west_planter_cols = {
        (pos.x, pos.z)
        for pos, _ in vol
        if vol.source_id_at(pos) == "a3.decor.planter_box" and pos.x == ox - 1
    }
    assert len(west_lantern_cols) == 1, f"無地壁面のランタンが二重配置されています: {west_lantern_cols}"
    assert west_lantern_cols.isdisjoint(west_planter_cols)
    assert len(west_planter_cols) == 2, f"無地壁面のプランター実在が確認できません: {west_planter_cols}"


# ---------------------------------------------------------------------------
# 4. Astra 重点監査指摘（1〜8）の回帰テスト
# ---------------------------------------------------------------------------


def test_dotted_building_id_shader_ownership_isolation() -> None:
    """指摘1: ドット含み棟ID (house.a) へ正確にシェーダ適用され、house へ誤混入しないこと。"""
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "house",
                "origin": [0, 0],
                "size": [9, 7],
                "facing": "south",
                "decorationDensity": 0.0,
                "roles": {"wall": "minecraft:stone_bricks"},
                "stories": [{"id": "s1", "height": 4, "parts": []}],
            },
            {
                "id": "house.a",
                "origin": [20, 0],
                "size": [15, 9],
                "facing": "south",
                "palette": _stone_medieval_palette_dict(weathering=0.75),
                "stories": [{"id": "s1", "height": 4, "parts": []}],
            },
        ],
    }
    res = compile_authoring_ir(ir)
    vol = res.volume
    house_wall_ids = {
        st.id
        for pos, st in vol
        if (sid := vol.source_id_at(pos)) is not None
        and sid.startswith("house.s1.")
        and vol.attributes(pos).role == "wall"
    }
    house_a_wall_ids = {
        st.id
        for pos, st in vol
        if (sid := vol.source_id_at(pos)) is not None
        and sid.startswith("house.a.s1.")
        and vol.attributes(pos).role == "wall"
    }
    assert house_wall_ids == {"minecraft:stone_bricks"}
    assert len(house_a_wall_ids) >= 2


def test_per_story_wall_materials_not_false_rejected_and_compound_roof_layer_checked() -> None:
    """指摘2: 階別異素材（1階石レンガ×2階オーク板材）は誤拒否せず、複合屋根ロール内異加工度混在は検出。"""
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "roles": {
            "pillar": "minecraft:dark_oak_log",
            "beam": "minecraft:dark_oak_log",
            "trim_stairs": "minecraft:dark_oak_stairs",
            "door": "minecraft:dark_oak_door",
            "gable_wall": "minecraft:oak_planks",
            "roof_stairs": "minecraft:dark_oak_stairs",
            "roof_backing": "minecraft:dark_oak_stairs",
            "roof_ridge_cap": "minecraft:dark_oak_slab",
        },
        "buildings": [
            {
                "id": "two_story",
                "origin": [0, 0],
                "size": [11, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "roles": {"wall": "minecraft:stone_bricks"},
                        "parts": [
                            {"id": "d", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0}
                        ],
                    },
                    {
                        "id": "s2",
                        "height": 4,
                        "roles": {"wall": "minecraft:oak_planks"},
                        "parts": [],
                    },
                ],
                "roof": {"type": "hip", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    res = compile_authoring_ir(ir)
    ev = evaluate_building_facades(res.volume, res.normalized_ir.buildings[0])
    layers = {m.role: m for m in ev.role_mixing_reports}
    assert "s1.wall" in layers and layers["s1.wall"].compatible is True
    assert "s2.wall" in layers and layers["s2.wall"].compatible is True
    assert "roof" in layers and layers["roof"].compatible is True
    assert ev.passed is True

    # 複合屋根の roof_stairs セルへ異加工度ブロックを強制混在させると確実に検出されること
    roof_pos = next(
        pos
        for pos, _ in res.volume
        if res.volume.attributes(pos).role in ("roof_stairs", "roof_hip")
    )
    res.volume.set(
        roof_pos,
        BlockState.parse("minecraft:cobblestone_stairs[facing=north,half=bottom,shape=straight]"),
        res.volume.attributes(roof_pos),
        source_id=res.volume.source_id_at(roof_pos),
    )
    ev_bad = evaluate_building_facades(res.volume, res.normalized_ir.buildings[0])
    roof_layer = next(m for m in ev_bad.role_mixing_reports if m.role == "roof")
    assert roof_layer.compatible is False
    assert "FACADE_LAYER_MIXING_INCOMPATIBLE" in {n.code for n in ev_bad.notices}


def test_l_shape_opening_ratio_excludes_recess_and_separates_story_vs_overall() -> None:
    """指摘3: L字建物の凹みを開口扱いせず、階別上限と立面全体開口率を分離評価すること。"""
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "roles": {
            "wall": "minecraft:stone_bricks",
            "gable_wall": "minecraft:stone_bricks",
            "pillar": "minecraft:dark_oak_log",
            "trim_stairs": "minecraft:dark_oak_stairs",
            "door": "minecraft:dark_oak_door",
            "roof_stairs": "minecraft:dark_oak_stairs",
        },
        "buildings": [
            {
                "id": "lshape",
                "origin": [0, 0],
                "size": [11, 7],
                "facing": "south",
                "stories": [
                    {"id": "s1", "height": 4, "parts": []},
                    {"id": "s2", "height": 4, "parts": []},
                ],
                "roof": {
                    "type": "gable_multi",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                    "wings": [
                        {"origin": [0, 0], "size": [11, 7], "axis": "x"},
                        {"origin": [0, -4], "size": [5, 5], "axis": "z"},
                    ],
                },
            }
        ],
    }
    res = compile_authoring_ir(ir)
    ev = evaluate_building_facades(res.volume, res.normalized_ir.buildings[0])
    for elev in ev.elevations:
        assert elev.opening_ratio == 0.0, f"開口なし L 字建物 {elev.face} 面の開口率が 0 ではありません: {elev}"
        assert elev.max_story_opening_ratio == 0.0
        assert elev.opening_ratio_ok is True

    # 1階南面のみ大開口を配置し、全体開口率 <= 0.45 でも 1階超過を検出すること
    ir_one_story = _base_cottage_ir(
        roles={
            "wall": "minecraft:stone_bricks",
            "gable_wall": "minecraft:stone_bricks",
            "pillar": "minecraft:dark_oak_log",
            "trim_stairs": "minecraft:dark_oak_stairs",
            "door": "minecraft:dark_oak_door",
            "roof_stairs": "minecraft:dark_oak_stairs",
        },
        size=[9, 7],
    )
    ir_one_story["buildings"][0]["stories"] = [
        {
            "id": "s1",
            "height": 5,
            "parts": [
                {"id": "w1", "host": "south", "type": "opening.recessed_window", "u": 1, "v": 0, "size": [3, 4]},
                {"id": "d1", "host": "south", "type": "opening.framed_door", "u": 4, "v": 0},
                {"id": "w2", "host": "south", "type": "opening.recessed_window", "u": 5, "v": 0, "size": [3, 4]},
            ],
        },
        {"id": "s2", "height": 5, "parts": []},
    ]
    res2 = compile_authoring_ir(ir_one_story)
    ev2 = evaluate_building_facades(res2.volume, res2.normalized_ir.buildings[0])
    south_ev = next(e for e in ev2.elevations if e.face == "south")
    assert south_ev.opening_ratio < 0.45
    assert south_ev.max_story_opening_ratio > 0.45
    assert south_ev.opening_ratio_ok is False


def test_oversized_dormer_detected_against_small_wing_and_main_roof_height() -> None:
    """指摘4: 小 wing 幅超過とドーマー自身を除外した母屋屋根高さ超過を確実に検出すること。"""
    # 主 wing は幅 15 だが、北に張り出す小 wing (origin=[4,-6], size=[5,7]) の西面 (depth=7) に幅 5 のドーマー
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "roles": {
            "wall": "minecraft:stone_bricks",
            "gable_wall": "minecraft:stone_bricks",
            "pillar": "minecraft:dark_oak_log",
            "trim_stairs": "minecraft:dark_oak_stairs",
            "door": "minecraft:dark_oak_door",
            "roof_stairs": "minecraft:dark_oak_stairs",
        },
        "buildings": [
            {
                "id": "small_wing_b",
                "origin": [0, 0],
                "size": [15, 9],
                "facing": "south",
                "stories": [{"id": "s1", "height": 4, "parts": []}],
                "roof": {
                    "type": "gable_multi",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                    "wings": [
                        {"origin": [0, 0], "size": [15, 11], "axis": "x"},
                        {"origin": [3, -6], "size": [9, 7], "axis": "z"},
                    ],
                    "dormers": [
                        {
                            "id": "small_wing_d",
                            "face": "west",
                            "centerU": -3,
                            "frontCoord": 3,
                            "width": 5,
                            "windowHeight": 1,
                        }
                    ],
                },
            }
        ],
    }
    res = compile_authoring_ir(ir)
    ev = evaluate_building_facades(res.volume, res.normalized_ir.buildings[0])
    assert ev.dormers_ok is False
    assert "FACADE_DORMER_OVERSIZED" in {n.code for n in ev.notices}


def test_track_a3_excludes_roof_parts_faces_and_commits_mirror_bays_atomically() -> None:
    """指摘5 & 6: building.roof.parts の対象面を無地壁面から除外し、鏡像ベイは片側干渉時に両側抑止。"""
    # 指摘5: west は roof.parts (gable) の対象 -> plain_bay が配置されないこと
    ir_roof_part: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "decorationDensity": 0.45,
        "buildings": [
            {
                "id": "rp_b",
                "origin": [0, 0],
                "size": [11, 11],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "d_s", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                            {"id": "w_n", "host": "north", "type": "opening.recessed_window", "u": 4, "v": 1},
                        ],
                    }
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                    "parts": [
                        {"id": "gable_barge", "host": "gable", "type": "eave.backed_bargeboard"},
                    ],
                },
            }
        ],
    }
    res_rp = compile_authoring_ir(ir_roof_part)
    plain_bays = [
        pos for pos, _ in res_rp.volume if res_rp.volume.source_id_at(pos) == "rp_b.decor.plain_bay"
    ]
    assert plain_bays == [], f"roof.parts(gable) 対象面に plain_bay が配置されました: {plain_bays}"

    # 指摘6: 無地壁面 (west, z=1..9, 鏡像ペア z=1 と z=9) の片側 (z=1) に障害物を置くと両側とも抑止されること
    from worldforge.ir.compiler import _building_outline
    from worldforge.ir.decoration import (
        apply_building_decorations,
        evaluate_building_decoration,
        resolve_building_decoration_profile,
    )

    ir_mirror: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "mb",
                "origin": [0, 0],
                "size": [11, 11],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "d_s", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                            {"id": "w_n", "host": "north", "type": "opening.recessed_window", "u": 4, "v": 1},
                            {"id": "w_e", "host": "east", "type": "opening.recessed_window", "u": 4, "v": 1},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    base_res = compile_authoring_ir(ir_mirror)
    b = base_res.normalized_ir.buildings[0]
    # west 面の片側ベイ位置 (x=-1, y=1, z=1) を塞いで鏡像ペア (z=1, z=9) の片側のみ干渉させる
    base_res.volume.set(Vec3(-1, 1, 1), BlockState.parse("minecraft:stone"), source_id="external.blocker")
    profile = resolve_building_decoration_profile("medieval_cottage")
    resolved = evaluate_building_decoration(profile, 0.45)
    apply_building_decorations(
        base_res.volume,
        b,
        _building_outline(b),
        resolved,
        base_res.clearances,
    )
    west_bay_zs = {
        pos.z
        for pos, _ in base_res.volume
        if base_res.volume.source_id_at(pos) == "mb.decor.plain_bay" and pos.x == -1
    }
    assert 1 not in west_bay_zs
    assert 9 not in west_bay_zs, f"片側干渉した鏡像ペアの反対側が非対称に残りました: {sorted(west_bay_zs)}"
    assert all((10 - z) in west_bay_zs for z in west_bay_zs)


def test_bargeboard_real_placement_prop_support_and_upper_story_low_contrast() -> None:
    """指摘7 & 8: 破風実配置確認・浮遊小物ペア検出・上階のみの低コントラスト検出。"""
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "roles": {
            "wall": "minecraft:stone_bricks",
            "gable_wall": "minecraft:stone_bricks",
            "pillar": "minecraft:dark_oak_log",
            "beam": "minecraft:dark_oak_log",
            "trim_stairs": "minecraft:dark_oak_stairs",
            "door": "minecraft:dark_oak_door",
            "roof_stairs": "minecraft:dark_oak_stairs",
            "roof_backing": "minecraft:dark_oak_stairs",
        },
        "buildings": [
            {
                "id": "upper_lc",
                "origin": [0, 0],
                "size": [11, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"id": "d", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0}
                        ],
                    },
                    {
                        "id": "s2",
                        "height": 4,
                        # 上階だけ暗色木壁にして dark_oak 系柱/トリム/屋根と低コントラストにする
                        "roles": {"wall": "minecraft:dark_oak_planks"},
                        "parts": [],
                    },
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                    "parts": [
                        {"id": "barge_e", "host": "east", "type": "eave.backed_bargeboard", "u": 4},
                    ],
                },
            }
        ],
    }
    res = compile_authoring_ir(ir)
    building = res.normalized_ir.buildings[0]

    # 指摘8: 上階 s2 の低コントラストが検出されること
    ev = evaluate_building_facades(res.volume, building)
    assert ev.passed is False
    assert ev.bargeboard_detected is True
    assert any(
        n.code == "FACADE_LOW_CONTRAST" and "s2" in n.message for n in ev.notices
    ), f"上階 s2 の低コントラストが検出されていません: {[n.to_dict() for n in ev.notices]}"

    # 指摘7a: 破風実セルを削除すると IR 宣言があっても bargeboard_detected=False になること
    for pos, _ in list(res.volume):
        sid = res.volume.source_id_at(pos)
        if sid is not None and ("barge_e" in sid or ".bargeboard" in sid):
            res.volume.set(pos, BlockState.parse("minecraft:air"))

    # 指摘7b: 空中に浮いた 2 セル組の小物（フェンス+吊りランタンのみ）は相互支持で誤合格せず検出されること
    res.volume.set(
        Vec3(5, 3, 12),
        BlockState.parse("minecraft:oak_fence"),
        source_id="upper_lc.decor.wall_lantern",
    )
    res.volume.set(
        Vec3(5, 2, 12),
        BlockState.parse("minecraft:lantern[hanging=true]"),
        source_id="upper_lc.decor.wall_lantern",
    )
    ev2 = evaluate_building_facades(res.volume, building)
    assert ev2.bargeboard_detected is False
    assert ev2.asymmetric_props_ok is False
    assert "FACADE_ASYMMETRIC_PROP_INVALID" in {n.code for n in ev2.notices}


def test_none_palette_and_none_density_full_backward_compatibility() -> None:
    ir = _base_cottage_ir(palette=None, decoration_density=None)
    compiled = compile_authoring_ir(ir)
    dumped = compiled.normalized_ir.to_dict()
    assert "palette" not in dumped
    assert "palette" not in dumped["buildings"][0]
    assert "decorationDensity" not in dumped
    assert "decorationDensity" not in dumped["buildings"][0]
    # 自動装飾セルが 0 個であること
    decor_cells = [
        pos for pos, _ in compiled.volume if ".decor." in (compiled.volume.source_id_at(pos) or "")
    ]
    assert decor_cells == []
