"""トラップドアの動力状態と、意匠開口に対する裏面基礎を検証する。"""

import pytest

from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import BoxField, CurveSweepField, CylinderField, SphereShellField, UnionField
from worldforge.ir.shape_solver import SolverRules, VoxelShapeSolver, _trapdoor_backing_face
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify.engine import VerificationEngine

_ORIGIN = Vec3(0, 0, 0)
_SOURCE = "shape"
_OPEN = BoxField((0, 0, 13 / 16), (1, 1, 1))
_BOTTOM = BoxField((0, 0, 0), (1, 3 / 16, 1))
_TOP = BoxField((0, 13 / 16, 0), (1, 1, 1))


def _thin_wall(width=0.66):
    path = {"type": "arc", "center": [0, 1.25, 0], "radius": 3.4,
            "start_angle_deg": 180, "sweep_angle_deg": 180}
    return CurveSweepField(path, {"type": "rect", "width": width, "height": 2.5})


@pytest.mark.parametrize("block, supplied, shape, count", [
    ("oak_planks", "oak_trapdoor[powered=true]", "trapdoor", 16),
    ("copper_block", "copper_trapdoor[powered=true]", "trapdoor", 16),
    ("oak_planks", "oak_fence_gate[powered=true]", "fence_gate", 8),
])
def test_powered_is_normalized_even_for_supplied_states(block, supplied, shape, count):
    solver = VoxelShapeSolver()
    supplied = BlockState.parse(supplied)
    for states in (solver._palette(block, (supplied,)), solver._palette(supplied, ())):
        matching = [state for state in states if solver.index.get(state.id).shape == shape]
        assert len(matching) == count
        assert all(state.get("powered") == "false" for state in matching)


@pytest.mark.parametrize("scene", ["sphere", "dome", "wall", "survival_wall"])
def test_generated_wood_states_are_unpowered(scene):
    if scene == "sphere":
        field = SphereShellField((.5, 6.5, .5), 6, 1)
    elif scene == "dome":
        field = SphereShellField((.5, 0, .5), 6, 1, y_min=0)
    else:
        field = _thin_wall()
    solver = VoxelShapeSolver(constraints=PlacementConstraints(survival_state_only=scene == "survival_wall"))
    volume = BlockVolume()
    solver.solve(field, volume, "spruce_planks", source_id=_SOURCE,
                 palette=("spruce_trapdoor[powered=true]", "spruce_fence_gate[powered=true]",
                          "copper_trapdoor[powered=true]"))
    states = [state for _, state in volume if solver.index.get(state.id).shape in ("trapdoor", "fence_gate")]
    assert states
    assert all(state.get("powered") == "false" for state in states)


def test_iron_trapdoor_open_and_powered_agree():
    solver = VoxelShapeSolver()
    states = [state for state in solver._palette("iron_trapdoor[powered=true]", ())
              if state.id == "minecraft:iron_trapdoor"]
    assert len(states) == 16
    assert all(state.get("open") == state.get("powered") for state in states)
    normal = VoxelShapeSolver(constraints=PlacementConstraints(normal_placement_only=True))
    assert all(normal._allows(state, {}) == (state.get("open") == "false") for state in states)
    volume = BlockVolume()
    solver.solve(_OPEN, volume, "iron_trapdoor", source_id=_SOURCE)
    assert volume.get(_ORIGIN).get("open") == volume.get(_ORIGIN).get("powered") == "true"


@pytest.mark.parametrize("block", ["oak_planks", "cherry_planks", "bamboo_planks", "poplar_planks", "copper_block"])
@pytest.mark.parametrize("backing", [None, "stone"])
def test_family_cutout_trapdoor_requires_backing(block, backing):
    solver = VoxelShapeSolver()
    volume = BlockVolume()
    if backing:
        volume.set(DIRECTIONS["south"], BlockState.parse(backing), source_id="host")
    solver.solve(_OPEN, volume, block, source_id=_SOURCE, require_placement=True)
    trapdoor = BlockState.parse(solver.index.get(BlockState.parse(block).id).family_variants["trapdoor"])
    trapdoor_id = solver.constraints.copper_variant(trapdoor, solver.index).id
    placed = volume.get(_ORIGIN)
    assert (placed is not None and placed.id == trapdoor_id) == (backing is not None)


@pytest.mark.parametrize("field, face, backing, allowed", [
    (_OPEN, "south", "stone_brick_stairs[facing=south,half=bottom,shape=straight]", False),
    (_OPEN, "south", "stone_brick_stairs[facing=north,half=bottom,shape=straight]", True),
    (_OPEN, "south", "stone_brick_stairs[facing=east,half=bottom,shape=straight]", False),
    (_TOP, "up", "stone_brick_stairs[facing=east,half=bottom,shape=straight]", True),
    (_BOTTOM, "down", "stone_brick_slab[type=top]", True),
    (_BOTTOM, "down", "stone_brick_slab[type=bottom]", False),
    (_OPEN, "south", "glass", False),
    (_OPEN, "south", "oak_trapdoor[facing=south,open=true]", False),
])
def test_backing_uses_the_visual_contact_face(field, face, backing, allowed):
    volume = BlockVolume()
    volume.set(DIRECTIONS[face], BlockState.parse(backing), source_id="host")
    VoxelShapeSolver().solve(field, volume, "oak_planks", source_id=_SOURCE)
    placed = volume.get(_ORIGIN)
    assert (placed is not None and placed.id == "minecraft:oak_trapdoor") == allowed
    if allowed:
        assert _trapdoor_backing_face(placed) == face


@pytest.mark.parametrize("block, options", [
    ("oak_planks", {"role": "window"}),
    ("oak_planks", {"role": "shutter"}),
    ("oak_planks", {"role": "grille"}),
    ("oak_trapdoor", {}),
    ("oak_planks", {"palette": ("oak_trapdoor",)}),
    ("oak_planks", {"role": "wall", "role_blocks": {"wall": "oak_trapdoor"}}),
])
def test_role_or_explicit_material_allows_unbacked_trapdoor(block, options):
    volume = BlockVolume()
    VoxelShapeSolver().solve(_OPEN, volume, block, source_id=_SOURCE, **options)
    assert volume.get(_ORIGIN).id == "minecraft:oak_trapdoor"


@pytest.mark.parametrize("trapdoor", ["copper_trapdoor", "waxed_copper_trapdoor"])
@pytest.mark.parametrize("degrading", [False, True])
@pytest.mark.parametrize("source", ["block", "palette", "role_blocks"])
def test_explicit_copper_trapdoor_uses_the_normalized_candidate_id(trapdoor, degrading, source):
    solver = VoxelShapeSolver(constraints=PlacementConstraints(use_degrading_blocks=degrading))
    block, options = "copper_block", {}
    if source == "block":
        block = trapdoor
    elif source == "palette":
        options["palette"] = (trapdoor,)
    else:
        options["role_blocks"] = {"wall": trapdoor}
    volume = BlockVolume()
    solver.solve(_OPEN, volume, block, source_id=_SOURCE, role="wall", **options)
    expected = "minecraft:copper_trapdoor" if degrading else "minecraft:waxed_copper_trapdoor"
    assert volume.get(_ORIGIN).id == expected


def test_explicit_ids_follow_the_selected_role_pool():
    wall = BoxField((0, 0, 13 / 16), (1, 1, 1))
    wall.role = "wall"
    shared = BoxField((3, 0, 13 / 16), (4, 1, 1))
    volume = BlockVolume()
    VoxelShapeSolver().solve(
        UnionField(wall, shared), volume, "oak_planks", source_id=_SOURCE, role="trim",
        palette=("oak_trapdoor",), role_blocks={"wall": "oak_planks"},
    )
    placed = volume.get(_ORIGIN)
    assert placed is None or placed.id != "minecraft:oak_trapdoor"
    assert volume.get(Vec3(3, 0, 0)).id == "minecraft:oak_trapdoor"


def test_carve_does_not_use_explicit_ids_from_the_shared_pool():
    volume = BlockVolume()
    volume.set(_ORIGIN, BlockState.parse("oak_planks"), source_id=_SOURCE)
    carve = BoxField((0, 0, 0), (1, 1, 13 / 16))
    VoxelShapeSolver().solve(
        carve, volume, "oak_planks", source_id=_SOURCE, palette=("oak_trapdoor",), carve_only=True,
    )
    placed = volume.get(_ORIGIN)
    assert placed is None or placed.id != "minecraft:oak_trapdoor"


@pytest.mark.parametrize("role", [None, "wall"])
def test_existing_powered_trapdoor_can_be_retained(role):
    volume = BlockVolume()
    state = BlockState.parse("oak_trapdoor[facing=north,half=bottom,open=true,powered=true,waterlogged=false]")
    volume.set(_ORIGIN, state, source_id=_SOURCE)
    VoxelShapeSolver().solve(_OPEN, volume, "oak_planks", source_id=_SOURCE, role=role)
    assert volume.get(_ORIGIN) == state


@pytest.mark.parametrize("make_field", [
    pytest.param(_thin_wall, id="curved-0.66"),
    pytest.param(lambda: _thin_wall(1.0), id="curved-1.0"),
    pytest.param(lambda: CylinderField((0.5, 1.25, 0.5), 2.3, 2.5), id="cylinder"),
])
@pytest.mark.parametrize("wood", ["spruce", "bamboo"])
def test_extrusion_cap_follows_the_full_block_footprint(make_field, wood):
    volume = BlockVolume()
    solver = VoxelShapeSolver()
    result = solver.solve(make_field(), volume, f"{wood}_planks", source_id=_SOURCE)
    layers = [{(pos.x, pos.z): state for pos, state in volume if pos.y == y} for y in range(3)]
    assert layers[0]
    assert layers[0] == layers[1]
    assert layers[1].keys() == layers[2].keys()
    assert {state.id for state in layers[1].values()} == {f"minecraft:{wood}_planks"}
    assert {(state.id, state.get("type")) for state in layers[2].values()} == {
        (f"minecraft:{wood}_slab", "bottom"),
    }
    assert result.neighborhood_energy_delta <= 0
    violations = VerificationEngine().verify(volume, build_id=_SOURCE, revision=1, ground_y=0).violations
    assert not {"ENVELOPE_GAP", "UNGROUNDED_COMPONENT", "EDGE_OR_POINT_ONLY_CONTACT"} & {
        violation.code for violation in violations
    }


def test_extrusion_cap_uses_full_blocks_when_slabs_are_denied_and_keeps_reserved_cells():
    field = BoxField((0, 0, 0), (3, 2.5, 1))
    volume = BlockVolume()
    reserved = Vec3(0, 2, 0)
    volume.set(reserved, BlockState.parse("air"), CellAttributes(reserved=True))
    protected = Vec3(1, 2, 0)
    decoration = BlockState.parse("stone_brick_slab[type=double]")
    volume.set(protected, decoration, source_id="decoration")
    solver = VoxelShapeSolver(constraints=PlacementConstraints(
        denied_blocks=frozenset({"minecraft:spruce_slab"}),
    ))
    solver.solve(field, volume, "spruce_planks", source_id=_SOURCE)
    assert volume.get(reserved).id == "minecraft:air"
    assert volume.attributes(reserved).reserved
    assert volume.get(protected) == decoration
    assert volume.source_id_at(protected) == "decoration"
    assert volume.get(Vec3(2, 2, 0)).id == "minecraft:spruce_planks"


def test_inset_cap_is_not_extended_across_the_lower_footprint():
    field = UnionField(BoxField((0, 0, 0), (1, 2, 1)), BoxField((0, 2, 0), (0.25, 2.5, 1)))
    volume = BlockVolume()
    VoxelShapeSolver().solve(field, volume, "stone_bricks", source_id=_SOURCE)
    assert volume.get(Vec3(0, 1, 0)).id == "minecraft:stone_bricks"
    assert volume.get(Vec3(0, 2, 0)) is None


def test_only_backing_rule_can_be_disabled_for_an_unbacked_bamboo_trapdoor():
    solver = VoxelShapeSolver(rules=SolverRules(require_cutout_trapdoor_backing=False))
    without_backing, defaults = BlockVolume(), BlockVolume()
    solver.solve(_OPEN, without_backing, "bamboo_planks", source_id=_SOURCE)
    solver.solve(_OPEN, defaults, "bamboo_planks", source_id=_SOURCE, rules=SolverRules())
    assert without_backing.get(_ORIGIN).id == "minecraft:bamboo_trapdoor"
    assert without_backing.get(_ORIGIN).get("open") == "true"
    placed = defaults.get(_ORIGIN)
    assert placed is None or placed.id != "minecraft:bamboo_trapdoor"


def test_carve_cannot_create_unbacked_trapdoor_after_removing_base():
    volume = BlockVolume()
    for pos in (_ORIGIN, DIRECTIONS["south"]):
        volume.set(pos, BlockState.parse("oak_planks"), source_id=_SOURCE)
    carve = BoxField((0, 0, 0), (1, 1, 29 / 16))
    VoxelShapeSolver().solve(carve, volume, "oak_planks", source_id=_SOURCE, carve_only=True)
    assert all(state.id != "minecraft:oak_trapdoor" for _, state in volume)
