"""M3 サブ段階1の共通配置と評価契約を検証する。"""

from dataclasses import replace

import pytest

from worldforge.blockdata.index import default_block_index
from worldforge.ir import AutoStateLinker, StagingStep, stage_decor
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.normalizer import make_wall_frame
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes, RegionVolume
from worldforge.verify import DecorExpectation, evaluate_standalone_ornament

STONE = BlockState.of("stone")
BRICKS = BlockState.of("bricks")
AIR = BlockState.of("air")
FRAME = make_wall_frame("south", (0, 0), (0, 0), 0)


def _put(volume, uvw, state, **kwargs):
    volume.set(FRAME.to_world(*uvw), state, **kwargs)


def _get(volume, uvw):
    return volume.get(FRAME.to_world(*uvw))


def _snapshot(volume):
    return ({pos: (state, volume.attributes(pos), volume.source_id_at(pos)) for pos, state in volume},
            volume.palette, volume.source_id_table)


@pytest.fixture
def wall():
    volume = BlockVolume()
    for u in range(10):
        _put(volume, (u, 0, 0), STONE, source_id="host")
    return volume


@pytest.mark.parametrize("kind", [BlockVolume, RegionVolume])
def test_merge_preserves_arbitrary_block_states_and_metadata(kind):
    world = kind() if kind is BlockVolume else kind(AABB(Vec3(-6, -6, -6), Vec3(6, 6, 6)))
    top = BlockState.parse("stone_slab[type=top,waterlogged=true]")
    bottom = BlockState.parse("stone_slab[type=bottom,waterlogged=false]")
    trapdoor = BlockState.parse("oak_trapdoor[facing=east,half=bottom,open=false,powered=false,waterlogged=true]")
    fence = BlockState.parse("oak_fence[waterlogged=true]")
    attrs = CellAttributes(role="wall", element="detail")
    for u in range(5):
        _put(world, (u, -1, 0), STONE)
        _put(world, (u, 0, -1), STONE)
    _put(world, (0, 0, 0), AIR, attributes=attrs)
    steps = (
        StagingStep("first", {(0, 0, 0): top, (1, 0, 0): bottom, (2, 0, 0): trapdoor}),
        StagingStep("detail", {(0, 0, 0): top, (3, 0, 0): fence, (4, 0, 0): BRICKS}),
    )

    result = stage_decor(world, FRAME, steps)

    assert result.failure is None
    assert len(result.changed) == 5
    assert _get(world, (0, 0, 0)) == top
    assert _get(world, (1, 0, 0)) == bottom
    assert _get(world, (2, 0, 0)) == trapdoor
    assert _get(world, (3, 0, 0)).get("waterlogged") == "true"
    assert world.attributes(FRAME.to_world(0, 0, 0)) == attrs


@pytest.mark.parametrize(("mode", "required", "expected"), [
    ("error", False, "step_conflict"),
    ("replace", True, "required_step_lost"),
    ("replace", False, None),
    ("preserve_existing", False, None),
])
def test_merge_conflicts_and_required_contributions_are_atomic(wall, mode, required, expected):
    first = StagingStep("base", {(1, 0, 1): BRICKS, (2, 0, 1): BRICKS}, required=required)
    second = StagingStep("overlay", {(1, 0, 1): STONE, (3, 0, 1): BRICKS}, merge_mode=mode)
    before = _snapshot(wall)

    result = stage_decor(wall, FRAME, [first, second])

    if expected:
        assert result.changed == ()
        assert result.failure.code == expected
        assert result.failure.step_id == ("base" if expected == "required_step_lost" else "overlay")
        assert result.failure.local_uvw == (1, 0, 1)
        assert result.failure.detail
        assert _snapshot(wall) == before
    else:
        assert result.failure is None
        assert _get(wall, (1, 0, 1)) == (STONE if mode == "replace" else BRICKS)
        assert _get(wall, (3, 0, 1)) == BRICKS


def test_required_preserve_fails_if_every_cell_is_skipped(wall):
    result = stage_decor(wall, FRAME, [StagingStep("fill", {(1, 0, 0): BRICKS}, "preserve_existing")])
    assert (result.failure.code, result.failure.local_uvw) == ("required_step_lost", (1, 0, 0))
    assert _get(wall, (1, 0, 0)) == STONE


@pytest.mark.parametrize("opaque", [False, True])
def test_wall_cut_requires_backing_after_replacement(wall, opaque):
    pos = (1, 0, 0)
    before = _snapshot(wall)
    cut = StagingStep("cut", {pos: AIR}, "carve", required=False)
    final = BRICKS if opaque else BlockState.of("stone_slab", type="bottom")
    cover = StagingStep("cover", {pos: final}, "replace", require_backing=False)

    result = stage_decor(wall, FRAME, [cut, cover])

    if opaque:
        assert result.failure is None and _get(wall, pos) == BRICKS
    else:
        assert (result.failure.step_id, result.failure.code, result.failure.local_uvw) == (
            "cut", "backing_breached", (1, 0, -1),
        )
        assert result.changed == () and _snapshot(wall) == before


def test_staging_callback_runs_only_after_support_check(wall):
    calls = []
    before = _snapshot(wall)
    rejected = stage_decor(
        wall, FRAME, [StagingStep("floating", {(1, 0, 4): BRICKS})],
        on_staged=lambda *args: calls.append(args),
    )
    assert rejected.failure.code == "support"
    assert calls == [] and _snapshot(wall) == before

    def inspect(before, staged, bounds, positions):
        pos = FRAME.to_world(1, 0, 1)
        assert before.get(pos) is None and wall.get(pos) is None
        assert bounds.contains(pos) and pos in positions
        calls.append(staged.get(pos))

    result = stage_decor(wall, FRAME, [StagingStep("supported", {(1, 0, 1): BRICKS})], on_staged=inspect)
    assert result.failure is None and calls == [BRICKS] and _get(wall, (1, 0, 1)) == BRICKS


@pytest.mark.parametrize("has_replacement", [False, True])
def test_carve_rechecks_previous_layers_backing(wall, has_replacement):
    _put(wall, (1, 0, -1), STONE)
    if has_replacement:
        _put(wall, (1, 0, -2), STONE)
    hollow = StagingStep("recess", {(1, 0, 0): AIR}, "carve", required_host_thickness=2)
    facing = StagingStep("backing", {(1, 0, -1): BRICKS}, required=False, backing_cells=((1, 0, -1),))
    deepen = StagingStep("deepen", {(1, 0, -1): AIR}, "carve", require_backing=False)
    before = _snapshot(wall)

    result = stage_decor(wall, FRAME, [hollow, facing, deepen])

    if has_replacement:
        assert result.failure is None
        assert _get(wall, (1, 0, 0)) == _get(wall, (1, 0, -1)) == AIR
        assert _get(wall, (1, 0, -2)) == STONE
    else:
        assert result.failure.code == "backing_breached"
        assert result.failure.step_id == "deepen"
        assert result.failure.local_uvw == (1, 0, -2)
        assert _snapshot(wall) == before


def test_host_thickness_and_carve_input_are_checked(wall):
    before = _snapshot(wall)
    cut = StagingStep("recess", {(1, 0, 0): AIR}, "carve", required_host_thickness=2)
    assert stage_decor(wall, FRAME, [cut]).failure.code == "host_thickness"
    assert stage_decor(wall, FRAME, [replace(cut, cells={(1, 0, 0): BRICKS})]).failure.code == "invalid_carve"
    assert _snapshot(wall) == before


@pytest.mark.parametrize("ring_margin", [1, 2])
def test_linker_resolves_full_ring_using_real_neighbors_and_preserves_metadata(wall, ring_margin):
    wall_state = BlockState.parse("cobblestone_wall[waterlogged=true]")
    attrs = CellAttributes(element="host-wall")
    for uvw in ((1, 0, 1), (2, 0, 1), (3, 0, 1), (2, 1, 1), (3, 1, 1)):
        _put(wall, uvw, wall_state, attributes=attrs, source_id="old-wall")
    expected = BlockVolume()
    for pos, state in wall:
        expected.set(pos, state)
    _put(expected, (0, 0, 1), BRICKS)
    AutoStateLinker().apply(expected)

    result = stage_decor(wall, FRAME, [StagingStep("edge", {(0, 0, 1): BRICKS})], ring_margin=ring_margin)

    assert result.failure is None
    outer = FRAME.to_world(2, 0, 1)
    assert (outer in result.changed) == (ring_margin == 2)
    assert wall.get(outer) == (expected.get(outer) if ring_margin == 2 else wall_state)
    near = FRAME.to_world(1, 0, 1)
    assert wall.get(near) == expected.get(near)
    assert wall.attributes(outer) == attrs
    assert wall.source_id_at(outer) == "old-wall"
    assert _get(wall, (3, 0, 1)) == wall_state


def test_stair_lock_guards_writes_and_checks_real_corner(wall):
    frame = make_wall_frame("north", (8, 4), (0, 0), 0)
    first, neighbor = (1, 0, 0), (1, 0, -1)
    for uvw in (first, neighbor):
        wall.set(frame.to_world(uvw[0], -1, uvw[2]), STONE)
    stair = BlockState.parse("stone_brick_stairs[facing=south,half=bottom,shape=outer_left]")
    locked = StagingStep("corner", {first: stair}, lock_stairs=True)
    before = _snapshot(wall)

    mismatch = stage_decor(wall, frame, [locked])
    assert (mismatch.failure.code, mismatch.failure.local_uvw) == ("stair_connection_mismatch", first)
    assert _snapshot(wall) == before
    overwrite = StagingStep("cover", {first: BRICKS}, "replace")
    assert stage_decor(wall, frame, [locked, overwrite]).failure.code == "step_conflict"
    turn = StagingStep("turn", {neighbor: BlockState.parse("stone_brick_stairs[facing=east,half=bottom]")})
    result = stage_decor(wall, frame, [locked, turn])
    assert result.failure is None
    assert wall.get(frame.to_world(*first)) == stair


@pytest.mark.parametrize("cover", ["air", "glass"])
def test_newly_exposed_wood_is_covered_even_behind_glass(wall, cover):
    log = (1, -1, 0)
    _put(wall, log, BlockState.parse("oak_log[axis=y]"), source_id="original")
    step = StagingStep("opening", {(1, 0, 0): BlockState.of(cover)}, require_backing=False)

    result = stage_decor(wall, FRAME, [step])

    assert result.failure is None
    assert _get(wall, log) == BlockState.parse("oak_wood[axis=y]")
    assert wall.source_id_at(FRAME.to_world(*log)) == "original"


@pytest.mark.parametrize(("state", "code"), [
    ("stone_slab[type=double]", "double_slab"),
    ("oak_trapdoor[half=top]", "trapdoor_backing"),
    ("copper_block", "constraints"),
    ("bedrock", "constraints"),
    ("stone_brick_stairs[shape=invalid]", "constraints"),
    ("glass_pane", "support"),
])
def test_safety_failure_cannot_apply_any_part(wall, state, code):
    _put(wall, (3, 1, 0), STONE)
    before = _snapshot(wall)
    step = StagingStep("details", {(0, 0, 1): BRICKS, (3, 2, 0): BlockState.parse(state)})

    result = stage_decor(wall, FRAME, [step])

    assert result.failure.code == code
    assert (result.failure.step_id, result.failure.local_uvw) == ("details", (3, 2, 0))
    assert _snapshot(wall) == before


def test_support_bfs_accepts_exactly_sixteen_pixels_and_follows_two_layers(wall):
    vertical_chain = BlockState.parse("iron_chain[axis=y]")
    result = stage_decor(wall, FRAME, [
        StagingStep("foot", {(0, 1, 0): vertical_chain}),
        StagingStep("extension", {(0, 2, 0): vertical_chain}),
    ])

    assert result.failure is None
    assert _get(wall, (0, 1, 0)) == _get(wall, (0, 2, 0)) == vertical_chain


@pytest.mark.parametrize("protected", ["bounds", "clearance", "reservation", "neighbor"])
def test_write_protection_covers_primary_and_automatic_changes(wall, protected):
    pos = FRAME.to_world(1, 0, 1)
    edit = StagingStep("edge", {(1, 0, 1): BRICKS, (2, 0, 1): BRICKS})
    boxes = ()
    if protected == "bounds":
        wall = wall.crop(AABB.from_points(wall.positions()))
    elif protected == "reservation":
        wall.set(pos, AIR, CellAttributes(reserved="walkway"))
    elif protected == "neighbor":
        reserved = FRAME.to_world(0, 0, 1)
        wall.set(reserved, BlockState.of("oak_fence"), CellAttributes(reserved="fence"))
    else:
        boxes = (AABB(pos, pos),)
    before = _snapshot(wall)

    result = stage_decor(wall, FRAME, [edit], clearances=boxes)

    assert result.failure.code == ("bounds" if protected == "bounds" else "clearance")
    assert _snapshot(wall) == before


@pytest.mark.parametrize("count", [1, 10])
def test_coverage_is_task_specific_and_legacy_diagnostics_remain(wall, count):
    baseline = wall.crop(AABB.from_points(wall.positions()))
    for u in range(count):
        _put(wall, (u, 0, 1), BRICKS)
    index = default_block_index()

    legacy = evaluate_standalone_ornament(baseline, wall, index, frame=FRAME)
    summary = evaluate_standalone_ornament(baseline, wall, index, frame=FRAME, include_signatures=False)
    targeted = evaluate_standalone_ornament(
        baseline, wall, index, frame=FRAME, expectation=DecorExpectation(coverage_range=(0.12, 0.88)),
    )

    assert legacy.safety_passed and legacy.task_passed is None
    assert summary == replace(legacy, shape_signature=None, material_signature=None)
    assert "coverage_out_of_range" in legacy.violations
    assert targeted.safety_passed and not targeted.task_passed
    assert targeted.task_violations == ("coverage_out_of_range",)


def test_task_checks_depth_continuity_symmetry_blank_and_edit_scope(wall):
    before = wall.crop(AABB.from_points(wall.positions()))
    _put(wall, (0, 0, 1), BlockState.parse("stone_slab[type=bottom]"))
    _put(wall, (1, 0, 1), BRICKS)
    _put(wall, (1, 0, 2), BRICKS)
    _put(wall, (9, 0, 0), STONE, source_id="edited-host")
    expectation = DecorExpectation(
        depth_levels=(2, 2), symmetry="asymmetric_left", max_isolated_ratio=0,
        continuous_lines=(((0, 0), (1, 0)),), blank_cells=(Vec3(3, 0, 1),),
        edit_region=AABB(Vec3(0, 0, 1), Vec3(1, 0, 2)),
    )

    report = evaluate_standalone_ornament(before, wall, default_block_index(), frame=FRAME, expectation=expectation)

    assert report.depth_level_count == 2
    assert report.centroid_offset < 0
    assert report.task_violations == ("outside_edit_changed",)
    unmet = replace(expectation, depth_levels=(3, 3), symmetry="asymmetric_right",
                    continuous_lines=(((0, 0), (1, 0), (2, 0)),), blank_cells=(Vec3(0, 0, 1),))
    report = evaluate_standalone_ornament(before, wall, default_block_index(), frame=FRAME, expectation=unmet)
    assert set(report.task_violations) == {
        "depth_levels", "centroid_offset", "discontinuous_line", "blank_occupied", "outside_edit_changed",
    }


def test_task_thresholds_can_reject_shallow_isolated_inlay_without_safety_failure(wall):
    before = wall.crop(AABB.from_points(wall.positions()))
    _put(wall, (1, 0, 0), BRICKS)
    expectation = DecorExpectation(
        min_depth_change_ratio=0.1, min_shadow_edge_ratio=0.1, min_inlay_contrast=1.0,
        max_isolated_ratio=0, symmetry="mirror",
    )

    report = evaluate_standalone_ornament(before, wall, default_block_index(), frame=FRAME, expectation=expectation)

    assert report.safety_passed and not report.task_passed
    assert set(report.task_violations) == {
        "depth_change_ratio", "shadow_edge_ratio", "insufficient_inlay_contrast", "isolated_cells", "mirror_symmetry",
    }


def test_evaluation_detects_failure_side_effects_forbidden_states_and_pinhole(wall):
    baseline = wall.crop(AABB.from_points(wall.positions()))
    rolled_back = evaluate_standalone_ornament(baseline, wall, default_block_index(), placement_failed=True)
    assert rolled_back.safety_passed
    _put(wall, (0, 0, 0), AIR)
    _put(wall, (1, 0, 1), BRICKS)
    _put(wall, (9, 0, 0), STONE, source_id="changed")
    reserved = FRAME.to_world(9, 0, 0)
    report = evaluate_standalone_ornament(
        baseline, wall, default_block_index(), frame=FRAME, sealed_support=True,
        region=AABB(Vec3(0, 0, 0), Vec3(1, 0, 1)), clearances=(AABB(reserved, reserved),),
        constraints=PlacementConstraints(denied_blocks=frozenset({BRICKS.id})), placement_failed=True,
    )

    assert not report.safety_passed and report.task_passed is None
    assert set(report.safety_violations) == {"pinhole", "placement_constraints", "protected_region", "partial_apply"}
