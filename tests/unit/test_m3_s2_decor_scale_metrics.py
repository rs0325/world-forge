"""寸法適応の合格例と、形を引き伸ばすだけでは解消できない破綻を検証する。"""

from dataclasses import replace

import pytest

from worldforge.blockdata.index import default_block_index
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify import DecorExpectation, evaluate_decor_edit_scope, evaluate_standalone_ornament
from worldforge.verify.decor_metrics import summarize_decor_metrics

_STONE = BlockState.of("minecraft:stone_bricks")


@pytest.fixture(scope="module")
def index():
    return default_block_index()


def _nearest(rows, width, height):
    return tuple(
        tuple(rows[v * len(rows) // height][u * len(rows[0]) // width] for u in range(width))
        for v in range(height)
    )


def _report(index, rows, expectation, *, details=None):
    before, after = BlockVolume(), BlockVolume()
    for v, row in enumerate(rows):
        for u, depth in enumerate(row):
            pos = Vec3(u, v, 0)
            before.set(pos, _STONE)
            after.set(pos, _STONE)
            for w in range(1, int(depth) + 1):
                pos = Vec3(u, v, w)
                after.set(pos, _STONE if details is None else details.get(pos, _STONE))
    region = AABB.of(Vec3(0, 0, 0), Vec3(len(rows[0]) - 1, len(rows) - 1, 2))
    return evaluate_standalone_ornament(
        before, after, index, region=region, expectation=expectation, include_signatures=False,
    )


@pytest.mark.parametrize(("width", "row", "count"), [
    (8, "10100101", 4),
    (16, "1010101001010101", 8),
])
def test_teeth_keep_unit_width_and_repeat_by_size(index, width, row, count):
    expectation = DecorExpectation(row_run_constraints=((0, 1, 1, 1, count, count),))
    assert _report(index, (row,), expectation).task_passed
    if width == 16:
        stretched = _nearest(("10100101",), width, 1)
        assert _report(index, stretched, expectation).task_violations == ("row_run_constraints",)


@pytest.mark.parametrize(("row", "limits"), [
    ("110011", (1, 1, 2, 2)),
    ("100000", (1, 1, 2, None)),
    ("101010", (1, 1, None, 2)),
    ("100100", (2, None, 2, 2)),
])
def test_run_bounds_check_length_and_count_independently(index, row, limits):
    expectation = DecorExpectation(row_run_constraints=((0, None, *limits),))
    assert _report(index, (row,), expectation).task_violations == ("row_run_constraints",)


def test_capital_crown_keeps_one_row_when_tall(index):
    expectation = DecorExpectation(col_run_constraints=((2, 2, 1, 1, 1, 1),))
    short = ("00100", "11111", "22222")
    tall = ("00100", "00100", "00100", "11111", "11111", "22222")
    assert _report(index, short, expectation).task_passed
    assert _report(index, tall, expectation).task_passed
    assert _report(index, _nearest(short, 5, 6), expectation).task_violations == ("col_run_constraints",)


@pytest.mark.parametrize("crown", ["22122", "02222"])
def test_capital_crown_covers_each_tray_column(index, crown):
    row_order = DecorExpectation(front_depth_order=(0, 1))
    expectation = replace(row_order, columnwise_front_depth_order=((1, 0),))
    assert _report(index, ("22222", "22222"), expectation).task_passed
    assert _report(index, ("22222", crown), row_order).task_passed
    assert _report(index, ("22222", crown), expectation).task_violations == ("columnwise_front_depth_order",)


def test_columnwise_depth_checks_actual_visual_coverage(index):
    expectation = DecorExpectation(front_depth_order=(0, 1), columnwise_front_depth_order=((1, 0),))
    slab = BlockState.of("minecraft:stone_brick_slab", type="bottom")
    rows = ("222", "222")
    assert _report(index, rows, expectation, details={Vec3(1, 1, 2): slab}).task_passed
    fence = BlockState.of("minecraft:oak_fence")
    report = _report(index, rows, expectation, details={Vec3(1, 1, 2): fence})
    assert report.task_violations == ("columnwise_front_depth_order",)


@pytest.mark.parametrize(("middle", "thick", "limits"), [
    ("10001", "11011", (1, 1, 2, 2)),
    ("10101", "10111", (1, 1, 3, 3)),
])
def test_frame_border_and_lattice_bar_keep_unit_thickness(index, middle, thick, limits):
    expectation = DecorExpectation(row_run_constraints=((2, 1, *limits),))
    assert _report(index, ("11111", middle, middle, middle, "11111"), expectation).task_passed
    report = _report(index, ("11111", middle, thick, middle, "11111"), expectation)
    assert report.task_violations == ("row_run_constraints",)


@pytest.mark.parametrize(("width", "height"), [(12, 9), (13, 8), (6, 5), (5, 6)])
@pytest.mark.parametrize(("du", "dv", "violation"), [
    (1, 0, "mirror_symmetry"),
    (0, 1, "vertical_mirror_symmetry"),
])
def test_mixed_parity_mirror_axes_are_independent(index, width, height, du, dv, violation):
    def centered(shift_u, shift_v):
        return tuple(
            tuple(int(abs(2 * (u - shift_u) + 1 - width) <= 1
                      and abs(2 * (v - shift_v) + 1 - height) <= 1) for u in range(width))
            for v in range(height)
        )

    expectation = DecorExpectation(symmetry="mirror", vertical_symmetry="mirror")
    report = _report(index, centered(0, 0), expectation)
    assert report.task_passed
    assert report.mirror_symmetry_error == report.vertical_mirror_symmetry_error == 0
    report = _report(index, centered(du, dv), expectation)
    assert report.task_violations == (violation,)
    assert report.mirror_symmetry_error == float(du)
    assert report.vertical_mirror_symmetry_error == float(dv)
    summary = summarize_decor_metrics(report)
    assert summary["mirror_symmetry_error"] == float(du)
    assert summary["vertical_mirror_symmetry_error"] == float(dv)
    if dv:
        tolerant = replace(expectation, max_vertical_mirror_error=1.0)
        assert _report(index, centered(du, dv), tolerant).task_passed


def test_small_frame_keeps_center_blank(index):
    expectation = DecorExpectation(blank_cells=(Vec3(2, 2, 1),))
    assert _report(index, ("11111", "10001", "10001", "10001", "11111"), expectation).task_passed
    report = _report(index, ("11111", "10001", "10101", "10001", "11111"), expectation)
    assert report.task_violations == ("blank_occupied",)


def test_small_lattice_bar_reaches_outer_ring(index):
    expectation = DecorExpectation(continuous_lines=(tuple((2, v) for v in range(5)),))
    assert _report(index, ("11111", "10101", "10101", "10101", "11111"), expectation).task_passed
    report = _report(index, ("11111", "10101", "10101", "10001", "11111"), expectation)
    assert report.task_violations == ("discontinuous_line",)


def test_curved_arch_requires_stairs_and_slabs(index):
    stair_pos, slab_pos = Vec3(1, 1, 1), Vec3(2, 2, 1)
    expectation = DecorExpectation(required_stair_cells=(stair_pos,), min_subvoxel_cells=2)
    rows = ("10001", "01010", "00100")
    details = {
        stair_pos: BlockState.of("minecraft:stone_brick_stairs", facing="east", half="bottom"),
        slab_pos: BlockState.of("minecraft:stone_brick_slab", type="bottom"),
    }
    assert _report(index, rows, expectation, details=details).task_passed
    assert _report(index, rows, expectation, details={stair_pos: details[stair_pos]}).task_violations == (
        "insufficient_subvoxel_cells",
    )
    assert _report(index, rows, expectation).task_violations == (
        "required_stair_missing", "insufficient_subvoxel_cells",
    )


@pytest.mark.parametrize(("paused", "changed", "outside", "passed"), [
    (True, 0, [], True),
    (True, 1, [], False),
    (True, 1, [[3, 0, 1]], False),
    (False, 2, [], True),
    (False, 0, [], False),
    (False, 1, [], False),
    (False, 2, [[3, 0, 1]], False),
])
def test_edit_scope_distinguishes_paused_and_active_steps(paused, changed, outside, passed):
    assert evaluate_decor_edit_scope(changed, outside, min_edit_cells=2, expected_paused=paused) is passed
