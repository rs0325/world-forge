"""箱型外皮を生成しない基本形状建築のコンパイルと検証。"""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from worldforge.ir.compiler import compile_authoring_ir, patch_part
from worldforge.ir.normalizer import normalize_authoring_ir
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.verify.engine import VerificationEngine


def _part(kind, *, w, **props):
    return {"id": kind, "type": f"shape.{kind}", "host": "floor", "u": 5, "v": 5, "w": w, "props": props}


def _building(*, dome=True, opening=False):
    wall = _part("cylinder_wall", w=0, outer_radius=3, height=4)
    if opening:
        wall["props"]["openings"] = [{"direction": "east", "y_start": 0, "y_end": 1, "width": 1}]
    cover = (
        _part("revolved_shell", w=4, radii=[3, 3, 2, 2, 1, 0], smooth_profile=False)
        if dome else _part("disc_floor", w=4, radius=3) | {"id": "cover"}
    )
    return {
        "id": "tower", "envelope": "none", "roof": {"type": "none"},
        "origin": [10, -9], "baseY": 20, "size": [11, 11],
        "stories": [{"id": "ground", "height": 5, "parts": [
            _part("disc_floor", w=-1, radius=3), wall, cover,
        ]}],
    }


def _ir(building, **fields):
    return json.loads(json.dumps({
        "irVersion": "worldforge.authoring.v1", "buildings": [building], **fields,
    }))


def _verify(result):
    return VerificationEngine().verify(
        result.volume, build_id="tower", revision=1, clearances=result.clearances,
        normalized_ir=result.normalized_ir, stage=result.stage,
        entry_anchor=result.entry_anchor, traversal_targets=result.traversal_targets,
        structural_source_ids=result.structural_source_ids,
    ).violations


@pytest.mark.parametrize("dome", [False, True])
def test_round_buildings_compile_and_pass_all_verification(dome):
    result = compile_authoring_ir(_ir(_building(dome=dome)))
    expected = {"disc_floor", "cylinder_wall", "revolved_shell" if dome else "cover"}
    assert {result.volume.source_id_at(pos) for pos, _ in result.volume} == {
        f"tower.ground.{part}" for part in expected
    }
    assert result.volume.source_id_at(Vec3(15, 20, -4)) == "tower.ground.disc_floor"
    assert _verify(result) == ()


@pytest.mark.parametrize("opening", [False, True])
@pytest.mark.parametrize("block", ["minecraft:air", "minecraft:oak_fence"])
def test_damaged_wall_is_detected(opening, block):
    result = compile_authoring_ir(_ir(_building(opening=opening)))
    assert _verify(result) == ()
    hole = Vec3(13, 22, -5)
    assert result.volume.source_id_at(hole) == "tower.ground.cylinder_wall"
    result.volume.set(hole, BlockState.parse(block), source_id="tower.ground.cylinder_wall")
    assert any(
        violation.code == "ENVELOPE_GAP" and hole in violation.cells
        for violation in _verify(result)
    )


@pytest.mark.parametrize("opening", [False, True])
def test_partial_floor_block_leaks_between_interior_and_exterior(opening):
    result = compile_authoring_ir(_ir(_building(opening=opening)))
    assert _verify(result) == ()
    hole = Vec3(15, 20, -4)
    result.volume.set(
        hole, BlockState.parse("minecraft:oak_fence"), source_id="tower.ground.disc_floor",
    )
    assert any(
        violation.code == "ENVELOPE_GAP" and hole in violation.cells
        for violation in _verify(result)
    )


@pytest.mark.parametrize("opening", [False, True])
@pytest.mark.parametrize("dome", [False, True])
def test_gap_between_authored_wall_and_cover_is_detected(opening, dome):
    building = _building(dome=dome, opening=opening)
    building["stories"][0]["parts"][1]["props"]["height"] = 3
    result = compile_authoring_ir(_ir(building))
    gap = Vec3(13, 24, -5)
    assert any(violation.code == "ENVELOPE_GAP" and gap in violation.cells for violation in _verify(result))


def test_missing_internal_floor_cell_does_not_leak():
    building = _building()
    building["stories"][0]["parts"].append(_part("disc_floor", w=2, radius=1) | {"id": "shelf"})
    result = compile_authoring_ir(_ir(building))
    hole = Vec3(15, 23, -4)
    assert result.volume.source_id_at(hole) == "tower.ground.shelf"
    result.volume.set(hole, BlockState.parse("minecraft:air"))
    assert all(violation.code != "ENVELOPE_GAP" for violation in _verify(result))


def test_missing_outer_wall_cell_does_not_leak_through_intact_backing():
    result = compile_authoring_ir(_ir(_building()))
    result.volume.set(Vec3(12, 22, -4), BlockState.parse("minecraft:air"))
    assert all(violation.code != "ENVELOPE_GAP" for violation in _verify(result))


def test_floating_building_is_detected_without_explicit_ground():
    building = _building()
    for part in building["stories"][0]["parts"]:
        part["w"] += 2
    result = compile_authoring_ir(_ir(building))
    assert "UNGROUNDED_COMPONENT" in {violation.code for violation in _verify(result)}


def test_envelope_and_roof_syntax_and_defaults():
    path = Path(__file__).resolve().parents[2] / "data" / "schemas" / "authoring_ir.schema.json"
    validator = Draft202012Validator(json.loads(path.read_text(encoding="utf-8")))
    validator.validate(_ir(_building()))
    for change, field in [
        ({"roof": None}, "roof"), ({"roof": {}}, "roof.type"),
        ({"roof": {"type": "none", "overhang": 1}}, "roof"),
        ({"envelope": "cylinder"}, "envelope"),
    ]:
        ir = _ir(_building() | change)
        assert not validator.is_valid(ir)
        with pytest.raises(WorldForgeError, match=field):
            normalize_authoring_ir(ir)
    building = _building()
    del building["envelope"], building["roof"]
    default = normalize_authoring_ir(_ir(building)).buildings[0]
    assert default.envelope == "box"
    assert default.roof.roof_type == "gable"

    normalized = normalize_authoring_ir(_ir(_building()))
    data = normalized.to_dict()
    assert data["buildings"][0]["roof"] == {"type": "none"}
    assert normalize_authoring_ir(data) == normalized
    data["buildings"][0]["roof"] = None
    with pytest.raises(WorldForgeError, match="roof"):
        normalize_authoring_ir(data)


def test_authored_entry_and_clearance_are_preserved():
    building = _building() | {"entryAnchor": [15, 21, -4]}
    building["stories"][0]["parts"].append(
        _part("arch", w=-1, span=5, height=4, thickness=1) | {"u": 1, "v": 0}
    )
    result = compile_authoring_ir(_ir(building))
    assert result.entry_anchor == Vec3(15, 21, -4)
    assert any(reservation.owner_id == "tower.ground.arch" for reservation in result.clearances)
    roundtrip = compile_authoring_ir(result.normalized_ir.to_dict())
    assert roundtrip.entry_anchor == result.entry_anchor
    assert roundtrip.clearances == result.clearances


def test_box_and_roof_can_be_disabled_independently():
    building = _building()
    building["stories"][0]["parts"] = []
    box = compile_authoring_ir(_ir(building | {"envelope": "box"}))
    assert box.volume.source_id_at(Vec3(10, 20, -9)) == "tower.foundation"
    assert all(".roof" not in box.volume.source_id_at(pos) for pos, _ in box.volume)
    assert all(violation.code != "ENVELOPE_GAP" for violation in _verify(box))
    hole = Vec3(15, 22, -9)
    box.volume.set(hole, BlockState.parse("minecraft:air"))
    assert any(violation.code == "ENVELOPE_GAP" and hole in violation.cells for violation in _verify(box))
    del building["roof"]
    roof = compile_authoring_ir(_ir(building))
    sources = {roof.volume.source_id_at(pos) for pos, _ in roof.volume}
    assert sources and all(source.startswith("tower.roof.") for source in sources)


@pytest.mark.parametrize("block", ["minecraft:air", "minecraft:oak_fence"])
def test_open_top_box_still_checks_its_walls(block):
    building = _building() | {"envelope": "box", "entryAnchor": [15, 21, -4]}
    building["stories"][0]["parts"] = []
    result = compile_authoring_ir(_ir(building))
    assert _verify(result) == ()
    hole = Vec3(15, 22, -9)
    result.volume.set(hole, BlockState.parse(block), source_id="tower.ground.walls.north")
    assert any(violation.code == "ENVELOPE_GAP" and hole in violation.cells for violation in _verify(result))


def test_open_top_box_checks_gaps_below_remaining_blocks():
    building = _building() | {"envelope": "box"}
    building["stories"][0]["parts"] = []
    result = compile_authoring_ir(_ir(building))
    for pos, _ in list(result.volume):
        if pos.y < 23:
            result.volume.set(pos, BlockState.parse("minecraft:air"))
    assert any(
        violation.code == "ENVELOPE_GAP" and Vec3(15, 20, -4) in violation.cells
        for violation in _verify(result)
    )


def test_mixed_buildings_verify_traversal_from_the_box_entry():
    tower = _building()
    box = {
        "id": "house", "origin": [30, -9], "baseY": 20, "size": [11, 11],
        "stories": [{"id": "ground", "height": 5}],
    }
    ir = _ir(tower)
    ir["buildings"].append(box)
    result = compile_authoring_ir(ir)
    assert result.entry_anchor == Vec3(35, 21, 1)
    assert result.traversal_targets == (Vec3(35, 21, -4),)
    for violations in (
        _verify(result),
        VerificationEngine().verify(
            result.volume, build_id="mixed", revision=1, normalized_ir=result.normalized_ir,
        ).violations,
    ):
        assert [violation.cells for violation in violations if violation.code == "TRAVERSAL_UNREACHABLE"] == [
            (Vec3(35, 21, -4),),
        ]


def test_palette_shader_ops_and_patch_on_authored_floor():
    building = _building()
    story = building["stories"][0]
    story["parts"] = []
    story["ops"] = [{
        "op": "mirror", "axis": "x", "at": 15, "keepOriginal": True,
        "target": _part("disc_floor", w=-1, radius=2) | {"u": 2},
    }]
    ir = _ir(
        building,
        palette={"theme": "classical", "floor": {"fixedBlock": "minecraft:stone_bricks"}},
        materialShader={"seed": 123, "rules": [{
            "target_roles": ["floor"],
            "base_layers": [["minecraft:stone_bricks", 0.5], ["minecraft:cracked_stone_bricks", 0.5]],
        }]},
    )
    before = compile_authoring_ir(ir, target_stage="structural_frame")
    assert {state.id for _, state in before.volume} == {"minecraft:stone_bricks"}
    result = compile_authoring_ir(ir)
    assert {state.id for _, state in result.volume} == {
        "minecraft:stone_bricks", "minecraft:cracked_stone_bricks",
    }
    source_ids = [part.source_id for part in result.normalized_ir.buildings[0].stories[0].parts]
    assert len(source_ids) == 2
    updated = compile_authoring_ir(patch_part(
        result.normalized_ir.to_dict(), source_ids[0], {"props": {"radius": 1}},
    ))
    assert updated.normalized_ir.buildings[0].envelope == "none"
    assert updated.normalized_ir.buildings[0].roof is None
    assert sum(updated.volume.source_id_at(pos) == source_ids[0] for pos, _ in updated.volume) == 5
    assert sum(updated.volume.source_id_at(pos) == source_ids[1] for pos, _ in updated.volume) == 13


def test_auto_connections_reach_authored_parts():
    building = _building()
    floor = _part("disc_floor", w=-1, radius=1, block="minecraft:oak_fence")
    building["stories"][0]["parts"] = [floor]
    result = compile_authoring_ir(_ir(building))
    assert result.volume.get(Vec3(15, 20, -4)).get("east") == "true"
    assert result.volume.get(Vec3(16, 20, -4)).get("west") == "true"
