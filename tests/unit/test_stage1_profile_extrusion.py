"""断面押し出しの折点・軸・構造接触を座標ごとに検証する。"""

import pytest

from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.ir.compiler import _apply_auto_connections
from worldforge.ir.primitives import SectionContactNotice, extrude_profile_section
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes, RegionVolume
from worldforge.verify import VerificationEngine


_CARDINALS = ("east", "south", "west", "north")
_SECTION = (
    (0, 0, "oak_log"),
    (0, 1, "oak_fence"),
    (-1, 2, "stone_brick_stairs[facing=south,half=top]"),
    (1, 2, "stone_brick_stairs[facing=north,half=top]"),
)

# 東向きで始める各パスの折点階段と柵。閉ループは始終点の継ぎ目も含む。
_PATHS = (
    (((0, 0), (5, 0)), (), (), False),
    (
        ((0, 0), (5, 0), (5, 5)),
        ((6, -1, "south", "outer_right"), (4, 1, "north", "inner_right")),
        ((5, 0, "west", "south"),),
        False,
    ),
    (
        ((0, 0), (5, 0), (5, -5)),
        ((4, -1, "south", "inner_left"), (6, 1, "north", "outer_left")),
        ((5, 0, "west", "north"),),
        False,
    ),
    (
        ((0, 0), (5, 0), (5, 5), (10, 5)),
        (
            (6, -1, "south", "outer_right"), (4, 1, "north", "inner_right"),
            (6, 4, "west", "inner_left"), (4, 6, "east", "outer_left"),
        ),
        ((5, 0, "west", "south"), (5, 5, "north", "east")),
        False,
    ),
    (
        ((0, 0), (5, 0), (5, 5), (0, 5)),
        (
            (6, -1, "south", "outer_right"), (4, 1, "north", "inner_right"),
            (6, 6, "west", "outer_right"), (4, 4, "east", "inner_right"),
        ),
        ((5, 0, "west", "south"), (5, 5, "north", "west")),
        False,
    ),
    (
        ((0, 0), (5, 0), (5, 5), (0, 5)),
        (
            (6, -1, "south", "outer_right"), (4, 1, "north", "inner_right"),
            (6, 6, "west", "outer_right"), (4, 4, "east", "inner_right"),
            (-1, 6, "north", "outer_right"), (1, 4, "south", "inner_right"),
            (-1, -1, "east", "outer_right"), (1, 1, "west", "inner_right"),
        ),
        ((5, 0, "west", "south"), (5, 5, "north", "west"),
         (0, 5, "east", "north"), (0, 0, "south", "east")),
        True,
    ),
)


@pytest.mark.parametrize("turns", range(4), ids=_CARDINALS)
@pytest.mark.parametrize(
    ("points", "stairs", "fences", "closed"), _PATHS,
    ids=("straight", "right", "left", "crank", "u", "loop"),
)
def test_miter_cornice_and_compiler_connections(turns, points, stairs, fences, closed) -> None:
    def pos(x: int, y: int, z: int) -> Vec3:
        rx, rz = ((x, z), (-z, x), (-x, -z), (z, -x))[turns]
        return Vec3(rx, y, rz)

    def facing(name: str) -> str:
        return _CARDINALS[(_CARDINALS.index(name) + turns) % 4]

    path = [pos(x, 0, z) for x, z in points]
    local, compiled = BlockVolume(), BlockVolume()
    result = extrude_profile_section(local, _SECTION, path=path, closed_loop=closed)
    deferred = extrude_profile_section(compiled, _SECTION, path=path, closed_loop=closed, auto_connect=False)
    assert deferred == result
    assert compiled.get(pos(2, 1, 0)) == BlockState.of("oak_fence")
    _apply_auto_connections(compiled, get_default_physical_shape_registry())
    assert dict(local) == dict(compiled)
    assert all(local.source_id_at(p) == compiled.source_id_at(p) == result.source_id for p in result.placed_cells)

    assert {
        p: (state.get("facing"), state.get("half"), state.get("shape"))
        for p, state in local
        if state.id.endswith("_stairs") and state.get("shape") != "straight"
    } == {pos(x, 2, z): (facing(face), "top", shape) for x, z, face, shape in stairs}
    for z, face in ((-1, "south"), (1, "north")):
        assert local.get(pos(2, 2, z)) == BlockState.of(
            "stone_brick_stairs", facing=facing(face), half="top", shape="straight",
        )
    assert local.get(pos(2, 0, 0)) == BlockState.of("oak_log", axis="x" if turns % 2 == 0 else "z")
    for x, z, a, b in fences:
        fence = local.get(pos(x, 1, z))
        assert fence is not None
        assert {d for d in _CARDINALS if fence.get(d) == "true"} == {facing(a), facing(b)}
        assert local.get(pos(x, 0, z)).id == "minecraft:oak_wood"
    if not closed:
        assert local.get(path[0]).id == "minecraft:oak_wood"
        assert local.get(path[-1]).id == "minecraft:oak_wood"


@pytest.mark.parametrize("block", ("oak_fence", "cobblestone_wall", "glass_pane"))
@pytest.mark.parametrize("regional", (False, True))
def test_corner_links_only_update_placed_cells(block, regional) -> None:
    bounds = AABB(Vec3(0, 0, 0), Vec3(4, 0, 4))
    volume = RegionVolume(bounds) if regional else BlockVolume()
    unrelated = Vec3(3, 0, 1)
    existing = BlockState.of(block, east="none" if block.endswith("_wall") else "false")
    attributes = CellAttributes(reserved=True)
    volume.set(unrelated, existing, attributes, source_id="existing")
    corner = Vec3(4, 0, 0)
    result = extrude_profile_section(
        volume, ((0, 0, block),), path=(bounds.min, corner, bounds.max),
    )
    assert unrelated not in result.placed_cells
    assert volume.get(unrelated) == existing
    assert volume.attributes(unrelated) == attributes
    assert volume.source_id_at(unrelated) == "existing"
    state = volume.get(corner)
    assert state is not None
    connected, disconnected = ("low", "none") if block.endswith("_wall") else ("true", "false")
    assert (state.get("west"), state.get("south")) == (connected, connected)
    assert (state.get("east"), state.get("north")) == (disconnected, disconnected)
    assert volume.get(Vec3(3, 0, 0)).get("south") == connected


def test_trimmed_miter_without_incoming_stairs_stays_straight() -> None:
    volume = BlockVolume()
    extrude_profile_section(
        volume, ((2, 0, "stone_brick_stairs[facing=north,half=top]"),),
        path=(Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 0, 5)),
    )
    stair = BlockState.of("stone_brick_stairs", facing="east", half="top", shape="straight")
    assert dict(volume) == {Vec3(-1, 0, z): stair for z in range(2, 6)}


def test_trimmed_miter_without_outgoing_stairs_stays_straight() -> None:
    volume = BlockVolume()
    extrude_profile_section(
        volume, ((1, 0, "stone_brick_stairs[facing=north,half=top]"),),
        path=(Vec3(0, 0, 0), Vec3(5, 0, 0), Vec3(5, 0, 1)),
    )
    stair = BlockState.of("stone_brick_stairs", facing="north", half="top", shape="straight")
    assert dict(volume) == {Vec3(x, 0, 1): stair for x in range(5)}


def test_explicit_and_automatic_axes_with_covered_and_exposed_ends() -> None:
    volume = BlockVolume()
    volume.set(Vec3(0, 0, -1), BlockState.of("stone_bricks"))
    result = extrude_profile_section(
        volume,
        ((0, 0, "oak_log"), (2, 0, "minecraft:oak_log[axis=y]"),
         (4, 0, "oak_log[axis=x]"), (6, 0, "quartz_pillar")),
        origin=Vec3(0, 0, 0), direction="south", length=4,
    )
    assert volume.get(Vec3(0, 0, 0)) == BlockState.of("oak_log", axis="z")
    assert volume.get(Vec3(0, 0, 3)) == BlockState.of("oak_wood", axis="z")
    for z in range(4):
        assert volume.get(Vec3(-2, 0, z)) == BlockState.of("oak_log", axis="y")
        assert volume.get(Vec3(-4, 0, z)) == BlockState.of("oak_log", axis="x")
        assert volume.get(Vec3(-6, 0, z)) == BlockState.of("quartz_pillar", axis="z")
    assert result.notices == ()


def test_single_slice_uses_axis_resolution_and_auto_connection() -> None:
    volume = BlockVolume()
    result = extrude_profile_section(
        volume, ((0, 0, "oak_log"), (0, 1, "oak_fence"), (1, 1, "oak_fence")),
        origin=Vec3(0, 0, 0), length=1,
    )
    assert result.notices == ()
    assert volume.get(Vec3(0, 0, 0)) == BlockState.of("oak_wood", axis="x")
    assert volume.get(Vec3(0, 1, 0)).get("south") == "true"
    assert volume.get(Vec3(0, 1, 1)).get("north") == "true"


def test_zero_pixel_section_notice_and_external_support() -> None:
    volume = BlockVolume()
    stone = BlockState.of("stone_bricks")
    bottom = BlockState.of("stone_brick_slab", type="bottom")
    top = BlockState.of("stone_brick_slab", type="top")
    result = extrude_profile_section(
        volume, ((0, 0, stone), (0, 1, bottom), (1, 1, top)),
        origin=Vec3(0, 0, 0), length=2, auto_connect=False,
    )
    assert len(result.placed_cells) == 6
    assert result.notices == (SectionContactNotice(((0, 1), (1, 1))),)
    assert "0px" in result.notices[0].reason

    engine = VerificationEngine()
    floating = engine.verify(volume, build_id="unsupported", revision=1, ground_y=0)
    assert [set(item.cells) for item in floating.violations if item.code == "UNGROUNDED_COMPONENT"] == [
        {Vec3(0, 1, 1), Vec3(1, 1, 1)},
    ]
    for x in (0, 1):
        volume.set(Vec3(x, 0, 2), stone)
        volume.set(Vec3(x, 1, 2), stone)
    supported = engine.verify(volume, build_id="supported", revision=1, ground_y=0)
    assert not any(item.code == "UNGROUNDED_COMPONENT" for item in supported.violations)

    contact = extrude_profile_section(
        BlockVolume(), ((0, 0, bottom), (1, 0, bottom)),
        origin=Vec3(0, 0, 0), length=2,
    )
    assert contact.notices == ()
