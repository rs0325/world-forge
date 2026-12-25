"""WorldForge IR スキーマ契約拡張（屋根勾配・建築コンポジション）の単体テスト。"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from worldforge.ir.schema import (
    AUTHORING_IR_VERSION,
    NORMALIZED_IR_VERSION,
    ChimneySpec,
    CompositionSpec,
    NormalizedBuilding,
    NormalizedIR,
    NormalizedRoof,
    NormalizedStory,
    PlinthSpec,
    SecondaryMassSpec,
)
from worldforge.model.vec import Vec3

_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "schemas" / "authoring_ir.schema.json"
)


def _load_schema() -> dict[str, Any]:
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


def _minimal_authoring_ir() -> dict[str, Any]:
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "buildings": [
            {
                "id": "cottage",
                "size": [9, 7],
                "stories": [{"id": "s1", "height": 4}],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }


def _legacy_normalized_roof_dict() -> dict[str, Any]:
    return {
        "sourceId": "cottage.roof",
        "type": "gable",
        "axis": "x",
        "overhang": 1,
        "backing": True,
        "baseY": 5,
        "roles": {"roof_stairs": "spruce_stairs"},
        "parts": [],
    }


def _legacy_normalized_building_dict() -> dict[str, Any]:
    return {
        "id": "cottage",
        "sourceId": "cottage",
        "origin": [0, 0],
        "baseY": 0,
        "size": [9, 7],
        "facing": "south",
        "entryAnchor": [4, 1, 6],
        "roles": {"wall": "oak_planks"},
        "stories": [
            {
                "id": "s1",
                "sourceId": "cottage.s1",
                "baseY": 1,
                "height": 4,
                "roles": {},
                "parts": [],
            }
        ],
        "roof": _legacy_normalized_roof_dict(),
    }


def test_normalized_roof_default_backward_compatibility() -> None:
    """既存 NormalizedRoof JSON が既定値で復元でき、to_dict が既存キー構成と完全一致する。"""
    legacy = _legacy_normalized_roof_dict()
    roof = NormalizedRoof.from_dict(legacy)

    assert roof.pitch == "standard"
    assert roof.profile == "linear"
    assert roof.ridge_style == "auto"
    assert roof.to_dict() == legacy


def test_normalized_roof_extended_fields_roundtrip() -> None:
    """NormalizedRoof の pitch / profile / ridge_style が to_dict / from_dict で往復一致する。"""
    roof = NormalizedRoof(
        source_id="manor.roof",
        roof_type="hip",
        axis="z",
        overhang=2,
        backing=True,
        base_y=9,
        roles={"roof_stairs": "deepslate_tile_stairs"},
        pitch="steep",
        profile="curved",
        ridge_style="compact_slab",
    )
    serialized = roof.to_dict()
    assert serialized["pitch"] == "steep"
    assert serialized["profile"] == "curved"
    assert serialized["ridgeStyle"] == "compact_slab"

    restored = NormalizedRoof.from_dict(serialized)
    assert restored == roof


def test_normalized_building_default_backward_compatibility() -> None:
    """既存 NormalizedBuilding JSON が既定値で復元でき、to_dict が既存キー構成と完全一致する。"""
    legacy = _legacy_normalized_building_dict()
    building = NormalizedBuilding.from_dict(legacy)

    assert building.composition is None
    assert building.plinth is None
    assert building.secondary_masses == ()
    assert building.chimneys == ()
    assert building.to_dict() == legacy


def test_composition_and_mass_specs_roundtrip_inside_normalized_ir() -> None:
    """CompositionSpec / PlinthSpec / SecondaryMassSpec / ChimneySpec の往復直列化が一致する。"""
    comp = CompositionSpec(
        enabled=True,
        depth_layering=True,
        bay_spacing=3,
        auto_size_openings=True,
        auto_align_openings=True,
        min_delta_l=0.10,
        min_delta_e=0.12,
        max_opening_ratio=0.40,
    )
    plinth = PlinthSpec(height=2, water_table=True, role="stone_foundation")
    masses = (
        SecondaryMassSpec(
            id="east_lean",
            kind="lean_to",
            attach_face="east",
            width=5,
            depth=3,
            u_offset=1,
            height=3,
            roof_pitch="shallow",
        ),
        SecondaryMassSpec(
            id="south_porch",
            kind="porch",
            attach_face="south",
            width=3,
            depth=2,
        ),
    )
    chimneys = (
        ChimneySpec(
            id="main_flue",
            face="north",
            u=4,
            width=2,
            top_offset=3,
            role="cobble_chimney",
        ),
        ChimneySpec(id="hearth_flue", face="interior"),
    )

    building = NormalizedBuilding(
        id="manor",
        source_id="manor",
        origin=(0, 0),
        base_y=0,
        size=(13, 9),
        facing="south",
        entry_anchor=Vec3(6, 1, 8),
        roles={"wall": "oak_planks"},
        stories=(
            NormalizedStory(
                id="s1",
                source_id="manor.s1",
                base_y=1,
                height=4,
                roles={},
            ),
        ),
        roof=NormalizedRoof(
            source_id="manor.roof",
            roof_type="gable",
            axis="x",
            overhang=1,
            backing=True,
            base_y=5,
            roles={},
            pitch="shallow",
            profile="curved",
            ridge_style="beam_and_cap",
        ),
        composition=comp,
        plinth=plinth,
        secondary_masses=masses,
        chimneys=chimneys,
    )
    ir = NormalizedIR(
        ir_version=NORMALIZED_IR_VERSION,
        style="medieval_cottage",
        site={},
        district={},
        roles={},
        buildings=(building,),
    )

    serialized = ir.to_dict()
    restored = NormalizedIR.from_dict(serialized)
    assert restored == ir

    b_dict = serialized["buildings"][0]
    assert b_dict["composition"]["depthLayering"] is True
    assert b_dict["composition"]["minDeltaL"] == pytest.approx(0.10)
    assert b_dict["composition"]["minDeltaE"] == pytest.approx(0.12)
    assert b_dict["plinth"] == {"height": 2, "waterTable": True, "role": "stone_foundation"}
    assert b_dict["secondaryMasses"][0]["attachFace"] == "east"
    assert b_dict["secondaryMasses"][0]["uOffset"] == 1
    assert b_dict["chimneys"][0]["topOffset"] == 3


def test_composition_spec_omits_unused_auto_contrast_field() -> None:
    """重点監査反映: CompositionSpec に未使用の auto_contrast フィールドが存在しないこと。"""
    field_names = {f.name for f in fields(CompositionSpec)}
    assert "auto_contrast" not in field_names
    assert {"min_delta_l", "min_delta_e"}.issubset(field_names)


def test_authoring_schema_accepts_all_valid_extensions() -> None:
    """authoring_ir.schema.json が屋根・翼・コンポジション・基壇・副棟・煙突の正常入力を受理する。"""
    schema = _load_schema()

    # 既存最小 IR の後方互換
    jsonschema.validate(_minimal_authoring_ir(), schema)

    # 全新フィールド網羅（composition オブジェクト形式）
    extended_ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "manor",
                "size": [13, 9],
                "stories": [{"id": "s1", "height": 4}],
                "roof": {
                    "type": "gable_multi",
                    "axis": "x",
                    "overhang": 1,
                    "pitch": "steep",
                    "profile": "curved",
                    "ridgeStyle": "compact_slab",
                    "wings": [
                        {"origin": [0, 0], "size": [13, 9], "axis": "x", "pitch": "steep"},
                        {"x0": 0, "z0": 9, "width": 5, "depth": 5, "axis": "z", "pitch": "shallow"},
                    ],
                },
                "composition": {
                    "enabled": True,
                    "depthLayering": True,
                    "baySpacing": 4,
                    "autoSizeOpenings": True,
                    "autoAlignOpenings": True,
                    "minDeltaL": 0.08,
                    "minDeltaE": 0.10,
                    "maxOpeningRatio": 0.45,
                },
                "plinth": {
                    "height": 1,
                    "waterTable": True,
                    "role": "foundation",
                },
                "secondaryMasses": [
                    {
                        "id": "east_wing",
                        "kind": "lean_to",
                        "attachFace": "east",
                        "width": 5,
                        "depth": 2,
                        "uOffset": 2,
                        "height": 3,
                        "roofPitch": "shallow",
                    },
                    {
                        "id": "front_bay",
                        "kind": "bay_projection",
                        "attachFace": "south",
                        "width": 3,
                        "depth": 1,
                    },
                ],
                "chimneys": [
                    {
                        "id": "north_chimney",
                        "face": "north",
                        "u": 6,
                        "width": 1,
                        "topOffset": 2,
                        "role": "foundation",
                    },
                    {
                        "id": "core_chimney",
                        "face": "interior",
                    },
                ],
            }
        ],
    }
    jsonschema.validate(extended_ir, schema)

    # composition プリセット短縮記法
    for preset in ("none", "standard", "layered"):
        ir = _minimal_authoring_ir()
        ir["buildings"][0]["composition"] = preset
        jsonschema.validate(ir, schema)


@pytest.mark.parametrize(
    ("mutator_desc", "patch"),
    [
        ("roof.profile=upturned は禁止", lambda ir: ir["buildings"][0]["roof"].update({"profile": "upturned"})),
        ("roof.pitch 不正値", lambda ir: ir["buildings"][0]["roof"].update({"pitch": "flat"})),
        ("roof.ridgeStyle 不正値", lambda ir: ir["buildings"][0]["roof"].update({"ridgeStyle": "tall_beam"})),
        ("roof.unknown フィールド拒否", lambda ir: ir["buildings"][0]["roof"].update({"extraRoofKey": True})),
        (
            "wing.pitch 不正値",
            lambda ir: ir["buildings"][0]["roof"].update(
                {"wings": [{"origin": [0, 0], "size": [5, 5], "pitch": "extreme"}]}
            ),
        ),
        (
            "composition.autoContrast は廃止済み",
            lambda ir: ir["buildings"][0].update({"composition": {"enabled": True, "autoContrast": True}}),
        ),
        (
            "composition.baySpacing 範囲外",
            lambda ir: ir["buildings"][0].update({"composition": {"baySpacing": 2}}),
        ),
        (
            "composition 不正プリセット名",
            lambda ir: ir["buildings"][0].update({"composition": "ultra_fancy"}),
        ),
        (
            "plinth.height 0 以下拒否",
            lambda ir: ir["buildings"][0].update({"plinth": {"height": 0}}),
        ),
        (
            "plinth 未知プロパティ拒否",
            lambda ir: ir["buildings"][0].update({"plinth": {"unknownKey": 1}}),
        ),
        (
            "secondaryMasses.kind 不正値",
            lambda ir: ir["buildings"][0].update(
                {
                    "secondaryMasses": [
                        {"id": "m1", "kind": "tower", "attachFace": "north", "width": 3}
                    ]
                }
            ),
        ),
        (
            "secondaryMasses 必須キー欠落",
            lambda ir: ir["buildings"][0].update(
                {"secondaryMasses": [{"id": "m1", "kind": "porch", "width": 3}]}
            ),
        ),
        (
            "chimneys.face 不正値",
            lambda ir: ir["buildings"][0].update({"chimneys": [{"id": "c1", "face": "up"}]}),
        ),
        (
            "chimneys.width 0 以下拒否",
            lambda ir: ir["buildings"][0].update({"chimneys": [{"id": "c1", "width": 0}]}),
        ),
        (
            "building 未知プロパティ拒否",
            lambda ir: ir["buildings"][0].update({"unknownBuildingProp": 123}),
        ),
    ],
)
def test_authoring_schema_rejects_invalid_values(mutator_desc: str, patch) -> None:
    """不正な値・廃止フィールド・未知プロパティが jsonschema.validate で確実に拒否される。"""
    schema = _load_schema()
    ir = _minimal_authoring_ir()
    patch(ir)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(ir, schema)
