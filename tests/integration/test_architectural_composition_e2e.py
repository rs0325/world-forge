"""Wave 3 / Track 6: 建築コンポジション・屋根勾配・部品統合配線の総合 E2E テスト。"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema

from worldforge.ir import (
    AUTHORING_IR_VERSION,
    ChimneySpec,
    CompositionSpec,
    PlinthSpec,
    SecondaryMassSpec,
    compile_authoring_ir,
    patch_part,
    recommended_roof_overhang,
)
from worldforge.model.vec import Vec3
from worldforge.verify.engine import VerificationEngine

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "data" / "schemas" / "authoring_ir.schema.json"


def _validate_authoring_ir(ir_dict: dict) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=ir_dict, schema=schema)


def _verify_zero_errors(compiled, *, build_id: str) -> None:
    engine = VerificationEngine()
    report = engine.verify(
        compiled.volume,
        build_id=build_id,
        revision=1,
        normalized_ir=compiled.normalized_ir,
        clearances=[(c.owner_id, c.kind, c.bounds) for c in compiled.clearances],
        entry_anchor=compiled.entry_anchor,
        structural_source_ids=compiled.structural_source_ids,
        traversal_targets=compiled.traversal_targets,
    )
    errors = [v for v in report.violations if v.severity == "error"]
    assert errors == [], f"Stage 0-4 エラーが発生しました: {[(e.code, e.source_id, e.message) for e in errors]}"


def test_layered_two_story_manor_e2e_zero_errors() -> None:
    """コンポジション有効 2 階建て洋館（基壇・副棟3種・煙突・幅広扉・自動窓整列・階段・急勾配屋根）が全 Stage エラー 0 件。"""
    ir_dict = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "grand_hall",
        "buildings": [
            {
                "id": "manor",
                "origin": [0, 0],
                "baseY": 0,
                "size": [15, 7],
                "facing": "south",
                "composition": "layered",
                "plinth": {
                    "height": 1,
                    "waterTable": True,
                    "role": "foundation",
                },
                "secondaryMasses": [
                    {
                        "id": "north_lean_to",
                        "kind": "lean_to",
                        "attachFace": "north",
                        "width": 5,
                        "depth": 2,
                        "uOffset": 5,
                        "height": 4,
                        "roofPitch": "shallow",
                    },
                    {
                        "id": "east_bay",
                        "kind": "bay_projection",
                        "attachFace": "east",
                        "width": 3,
                        "depth": 1,
                        "uOffset": 2,
                        "height": 4,
                    },
                    {
                        "id": "west_porch",
                        "kind": "porch",
                        "attachFace": "west",
                        "width": 3,
                        "depth": 2,
                        "uOffset": 2,
                        "height": 4,
                    },
                ],
                "chimneys": [
                    {
                        "id": "main_chimney",
                        "face": "north",
                        "u": 2,
                        "width": 1,
                        "topOffset": 2,
                        "role": "foundation",
                    }
                ],
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {
                                "id": "main_entry",
                                "host": "south",
                                "type": "opening.framed_door",
                                "u": 6,
                                "v": 0,
                                "size": [3, 3],
                            },
                            {
                                "id": "s1_win_left",
                                "host": "south",
                                "type": "opening.shuttered_window",
                                "u": 1,
                                "v": 0,
                            },
                            {
                                "id": "s1_win_right",
                                "host": "south",
                                "type": "opening.arch_window",
                                "u": 10,
                                "v": 0,
                                "size": [3, 4],
                            },
                            {
                                "id": "dining",
                                "host": "floor",
                                "type": "prop.dining_table_set",
                                "u": 9,
                                "v": 2,
                                "size": [3, 3],
                            },
                            {
                                "id": "hearth",
                                "host": "floor",
                                "type": "prop.hearth_assembly",
                                "u": 3,
                                "v": 5,
                                "props": {"flueHeight": 2},
                            },
                            {
                                "id": "main_stairs",
                                "host": "floor",
                                "type": "circulation.stairs",
                                "u": 2,
                                "v": 2,
                                "props": {
                                    "direction": "east",
                                    "handrail": True,
                                    "openUnder": True,
                                },
                            },
                        ],
                    },
                    {
                        "id": "s2",
                        "height": 5,
                        "parts": [
                            {
                                "id": "s2_win_left",
                                "host": "south",
                                "type": "opening.shuttered_window",
                                "v": 0,
                            },
                            {
                                "id": "s2_win_right",
                                "host": "south",
                                "type": "opening.arch_window",
                                "u": 10,
                                "v": 0,
                                "size": [3, 4],
                            },
                        ],
                    },
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                    "pitch": "standard",
                    "profile": "linear",
                    "ridgeStyle": "auto",
                    "dormers": [
                        {
                            "id": "south_dormer",
                            "face": "south",
                            "centerU": 7,
                            "width": 3,
                            "windowHeight": 2,
                        }
                    ],
                },
            }
        ],
    }

    _validate_authoring_ir(ir_dict)
    compiled = compile_authoring_ir(ir_dict)
    building = compiled.normalized_ir.buildings[0]

    # 正規化フィールドと幅広 framed_door の entry_anchor（扉中心 u=6+1=7）
    assert isinstance(building.composition, CompositionSpec)
    assert building.composition.enabled is True
    assert building.composition.depth_layering is True
    assert isinstance(building.plinth, PlinthSpec)
    assert len(building.secondary_masses) == 3
    assert all(isinstance(m, SecondaryMassSpec) for m in building.secondary_masses)
    assert len(building.chimneys) == 1
    assert isinstance(building.chimneys[0], ChimneySpec)
    assert building.roof is not None
    assert building.roof.pitch == "standard"
    assert len(building.roof.dormers) == 1
    assert recommended_roof_overhang(building) == 2
    assert compiled.entry_anchor == Vec3(7, 1, 6)

    # B2 自動窓サイズ・垂直整列が反映されていること
    s1_win = next(p for p in building.stories[0].parts if p.id == "s1_win_left")
    s2_win = next(p for p in building.stories[1].parts if p.id == "s2_win_left")
    assert s1_win.size is not None and s1_win.size[0] >= 4
    assert s2_win.size is not None and s2_win.size[0] >= 4
    assert s2_win.u is not None

    # B1 外フレーム sourceId が構造支持集合に含まれていること
    assert f"{building.source_id}.frame.pillars" in compiled.structural_source_ids
    assert f"{building.source_id}.frame.beams" in compiled.structural_source_ids

    # patch_part 後も新フィールドが保持されること
    patched_ir = patch_part(compiled.normalized_ir, "manor.s2.s2_win_right", {"size": [3, 4]})
    patched_b = patched_ir.buildings[0]
    assert patched_b.composition == building.composition
    assert patched_b.plinth == building.plinth
    assert patched_b.secondary_masses == building.secondary_masses
    assert patched_b.chimneys == building.chimneys
    assert patched_b.roof is not None and patched_b.roof.pitch == "standard"

    # Stage 0-4 検証エラー 0 件
    _verify_zero_errors(compiled, build_id="e2e_layered_manor")


def test_japanese_curved_irimoya_e2e_zero_errors() -> None:
    """和風反り入母屋屋根（irimoya + profile=curved + engawa_bay + ridge_finial + hip_corner_trim）がエラー 0 件。"""
    ir_dict = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "japanese_hall",
        "buildings": [
            {
                "id": "shoin",
                "origin": [0, 0],
                "baseY": 0,
                "size": [13, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {
                                "id": "entry",
                                "host": "south",
                                "type": "opening.framed_door",
                                "u": 2,
                                "v": 0,
                            },
                            {
                                "id": "engawa",
                                "host": "south",
                                "type": "opening.engawa_bay",
                                "u": 6,
                                "v": 0,
                                "size": [5, 3],
                            },
                        ],
                    }
                ],
                "roof": {
                    "type": "irimoya",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                    "profile": "curved",
                    "ridgeStyle": "auto",
                    "irimoyaHipHeight": 2,
                    "parts": [
                        {
                            "id": "finial",
                            "host": "gable",
                            "type": "trim.ridge_finial",
                            "u": 4,
                        },
                        {
                            "id": "hip_trim_sw",
                            "host": "south",
                            "type": "eave.hip_corner_trim",
                            "u": 0,
                        },
                        {
                            "id": "hip_trim_se",
                            "host": "south",
                            "type": "eave.hip_corner_trim",
                            "u": 12,
                        },
                    ],
                },
            }
        ],
    }

    _validate_authoring_ir(ir_dict)
    compiled = compile_authoring_ir(ir_dict)
    building = compiled.normalized_ir.buildings[0]
    assert building.roof is not None
    assert building.roof.roof_type == "irimoya"
    assert building.roof.profile == "curved"

    _verify_zero_errors(compiled, build_id="e2e_japanese_irimoya")


def test_material_contrast_notice_low_vs_high_palette() -> None:
    """同色壁×扉では LOW_MATERIAL_CONTRAST が発火し、高対比パレットでは 0 件になること。"""
    low_contrast_ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "flat_house",
                "size": [9, 7],
                "composition": "standard",
                "roles": {
                    "wall": "minecraft:spruce_planks",
                    "door": "minecraft:spruce_door",
                    "trim_stairs": "minecraft:spruce_stairs",
                    "pillar": "minecraft:spruce_log",
                },
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 4}
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    _validate_authoring_ir(low_contrast_ir)
    low_res = compile_authoring_ir(low_contrast_ir)
    low_codes = [n for n in low_res.notices if n.code == "LOW_MATERIAL_CONTRAST"]
    assert any(n.source_id == "flat_house.roles.door" for n in low_codes)

    high_contrast_ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "japanese_hall",
        "buildings": [
            {
                "id": "crisp_house",
                "size": [9, 7],
                "composition": "standard",
                "roles": {
                    "wall": "minecraft:white_concrete",
                    "gable_wall": "minecraft:white_concrete",
                    "door": "minecraft:dark_oak_door",
                    "trim_stairs": "minecraft:dark_oak_stairs",
                    "pillar": "minecraft:dark_oak_log",
                    "roof_stairs": "minecraft:deepslate_tile_stairs",
                },
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 4}
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    _validate_authoring_ir(high_contrast_ir)
    high_res = compile_authoring_ir(high_contrast_ir)
    high_codes = [n for n in high_res.notices if n.code == "LOW_MATERIAL_CONTRAST"]
    assert high_codes == []
