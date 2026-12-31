"""装飾単体の良例と、基準を外れた配置・疑似多様性を検証する。"""

from random import Random

import numpy as np
import pytest

from worldforge.blockdata.index import default_block_index
from worldforge.contracts.types import FACE_INDEX, BlockVisualShape
from worldforge.ir.normalizer import make_wall_frame
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify import (
    compute_ornament_diversity,
    evaluate_standalone_ornament,
    is_valid_structural_contact,
    strict_face_contact_support,
)


@pytest.fixture(scope="module")
def index():
    return default_block_index()


def _wall(*, backing=False):
    before, after = BlockVolume(), BlockVolume()
    for x in range(8):
        for y in range(6):
            for z in (-1, 0) if backing else (0,):
                for volume in (before, after):
                    volume.set(Vec3(x, y, z), BlockState.of("minecraft:stone_bricks"))
    return before, after


def _set(volume, x, y, z, state, **properties):
    volume.set(Vec3(x, y, z), BlockState.of(f"minecraft:{state}", **properties))


@pytest.mark.parametrize("design", ["cornice", "panel", "vertical_rib", "corbel", "inlay"])
def test_valid_ornaments(index, design):
    before, after = _wall(backing=True)
    options = {"symmetry": "mirror", "sealed_support": True}
    if design == "cornice":
        for x in range(1, 7):
            _set(after, x, 4, 1, "stone_brick_stairs", facing="north", half="top")
    elif design == "panel":
        for x in range(2, 6):
            for y in range(1, 4):
                _set(after, x, y, 0, "stone_brick_stairs", facing="north", half="bottom")
    elif design == "vertical_rib":
        options["groove_orientation"] = "vertical"
        for x, facing in ((2, "west"), (5, "east")):
            for y in range(6):
                _set(after, x, y, 0, "stone_brick_stairs", facing=facing, half="bottom")
    elif design == "corbel":
        for x in range(2, 6):
            _set(after, x, 3, 1, "stone_bricks")
            _set(after, x, 4, 1, "stone_bricks")
            _set(after, x, 4, 2, "stone_brick_stairs", facing="north", half="bottom")
    else:
        for x in range(2, 6):
            for y in range(1, 3):
                _set(after, x, y, 0, "quartz_block")

    report = evaluate_standalone_ornament(before, after, index, **options)
    assert report.violations == ()
    assert report.mirror_symmetry_error == 0
    if design == "inlay":
        assert report.depth_change_ratio == report.depth_stddev_px == 0
        assert report.flat_inlay_contrast_oklab > 0.04
        assert report.flat_inlay_regularity_diff is not None
        assert report.flat_inlay_directionality_diff is not None
    else:
        assert report.depth_change_ratio > 0
        assert report.depth_stddev_px > 0
        if design != "vertical_rib":
            assert report.stepped_shadow_edge_ratio > 0
    if design == "vertical_rib":
        assert report.groove_orientation_score > 0.5


def test_unchanged_full_coverage_and_isolated_full_block(index):
    before, after = _wall(backing=True)
    unchanged = evaluate_standalone_ornament(before, after, index)
    assert unchanged.depth_stddev_px == unchanged.coverage_ratio == 0
    assert "unchanged" in unchanged.violations

    for x in range(8):
        for y in range(6):
            _set(after, x, y, 0, "quartz_block")
    solid = evaluate_standalone_ornament(before, after, index)
    assert solid.coverage_ratio == 1
    assert "coverage_out_of_range" in solid.violations

    before, after = _wall()
    _set(after, 3, 3, 1, "stone_bricks")
    pimple = evaluate_standalone_ornament(before, after, index, central_focus=(3, 3))
    assert pimple.solid_pimple_only
    assert "solid_pimple_only" in pimple.violations
    assert pimple.isolated_cell_ratio == 0
    _set(after, 3, 3, 2, "stone_bricks")
    assert not evaluate_standalone_ornament(before, after, index).solid_pimple_only


def test_scattered_color_noise(index):
    before, after = _wall()
    points = Random(39).sample([(x, y) for x in range(0, 8, 2) for y in range(0, 6, 2)], 8)
    for x, y in points:
        _set(after, x, y, 0, "quartz_block")
    report = evaluate_standalone_ornament(before, after, index, central_focus=points[0])
    assert report.isolated_cell_ratio == 1
    assert "isolated_cells" in report.violations
    assert "coverage_out_of_range" not in report.violations


@pytest.mark.parametrize("pixels", [0, 15, 16])
def test_support_boundary_does_not_use_fence_exception(pixels):
    wall_pos, fence_pos, tip_pos = Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(2, 0, 0)
    wall, fence, tip = (
        BlockState.of("minecraft:stone_bricks"),
        BlockState.of("minecraft:oak_fence", west="true"),
        BlockState.of("minecraft:quartz_block"),
    )
    volume = BlockVolume()
    for pos, state in ((wall_pos, wall), (fence_pos, fence), (tip_pos, tip)):
        volume.set(pos, state)
    west, east = FACE_INDEX["west"], FACE_INDEX["east"]
    fence_faces = np.zeros((6, 4), dtype=np.uint64)
    fence_faces[west, 0] = (1 << pixels) - 1
    fence_faces[east, 0] = 65535
    wall_faces = np.full((6, 4), np.iinfo(np.uint64).max, dtype=np.uint64)
    shapes = {state: BlockVisualShape(state.id, faces, ()) for state, faces in (
        (wall, wall_faces), (fence, fence_faces), (tip, wall_faces)
    )}

    class ContactIndex:
        def visual_shape(self, state):
            return shapes[state]

    if pixels:
        assert is_valid_structural_contact(fence, shapes[fence], "west", wall, shapes[wall]) == (True, pixels)
    placed = (tip_pos, fence_pos)
    expected = (fence_pos, tip_pos) if pixels < 16 else ()
    assert strict_face_contact_support(volume, placed, (wall_pos,), ContactIndex()) == expected
    assert strict_face_contact_support(volume, placed, (wall_pos, fence_pos), ContactIndex()) == expected
    assert strict_face_contact_support(volume, placed, placed, ContactIndex()) == (fence_pos, tip_pos)


def test_horizontal_steps_fail_vertical_intent(index):
    before, after = _wall(backing=True)
    for x in range(8):
        for y in (2, 4):
            _set(after, x, y, 0, "stone_brick_stairs", facing="north", half="bottom")
    report = evaluate_standalone_ornament(before, after, index, groove_orientation="vertical")
    assert report.groove_orientation_score == 0
    assert "groove_orientation" in report.violations


def test_placement_constraints(index):
    before, after = _wall()
    _set(after, 1, 2, 1, "oak_log", axis="z")
    _set(after, 2, 2, 1, "stone_brick_slab", type="double")
    _set(after, 3, 2, 1, "stone_brick_wall", north="low", up="true")
    _set(after, 4, 2, 1, "exposed_cut_copper")
    _set(after, 6, 3, 1, "oak_trapdoor", half="bottom", open="false")
    report = evaluate_standalone_ornament(before, after, index)
    assert report.end_grain_exposed_count == 1
    assert report.auto_double_slab_count == 1
    assert report.non_explicit_connected_count == 1
    assert report.non_waxed_copper_count == 1
    assert report.unbacked_cutout_trapdoor_count == 1
    assert {"end_grain_exposed", "auto_double_slab", "non_explicit_connected",
            "non_waxed_copper", "unbacked_cutout_trapdoor"} <= set(report.strict_constraint_violations)

    _set(after, 4, 2, 1, "waxed_exposed_cut_copper")
    _set(after, 6, 2, 1, "stone_bricks")
    corrected = evaluate_standalone_ornament(
        before, after, index, explicit_coords=(Vec3(2, 2, 1), Vec3(3, 2, 1)),
    )
    assert corrected.auto_double_slab_count == corrected.non_explicit_connected_count == 0
    assert corrected.non_waxed_copper_count == corrected.unbacked_cutout_trapdoor_count == 0


def test_sealed_support_detects_partial_and_complete_openings(index):
    before, after = _wall()
    for x in (2, 3):
        _set(after, x, 2, 0, "stone_brick_slab", type="top")
    _set(after, 4, 2, 0, "air")
    assert evaluate_standalone_ornament(before, after, index).pinhole_count == 0
    sealed = evaluate_standalone_ornament(before, after, index, sealed_support=True)
    assert sealed.pinhole_count == 3
    assert "pinhole" in sealed.strict_constraint_violations
    for x in (2, 3, 4):
        _set(after, x, 2, 1, "stone_bricks")
    assert evaluate_standalone_ornament(before, after, index, sealed_support=True).pinhole_count == 0


def test_sealed_support_finds_staggered_path_between_columns(index):
    before, after = _wall(backing=True)
    _set(after, 3, 2, 0, "air")
    # 一方の列の前面を塞いでも、隣の列との間で奥行き方向の空隙がつながる。
    _set(after, 2, 2, 0, "stone_brick_slab", type="top")
    _set(after, 2, 2, -1, "stone_brick_slab", type="bottom")
    _set(after, 3, 2, -1, "stone_brick_slab", type="bottom")
    report = evaluate_standalone_ornament(before, after, index, sealed_support=True)
    assert report.pinhole_count == 2


def test_symmetry_and_asymmetry_expectations(index):
    before, after = _wall()
    for x in (2, 3, 4, 5):
        _set(after, x, 2, 0, "stone_brick_stairs", facing="north", half="bottom")
    balanced = evaluate_standalone_ornament(before, after, index, symmetry="asymmetric")
    assert balanced.mirror_symmetry_error == 0
    assert "insufficient_asymmetry" in balanced.violations
    _set(after, 2, 2, 0, "stone_brick_stairs", facing="north", half="top")
    broken = evaluate_standalone_ornament(before, after, index, symmetry="mirror")
    assert broken.mirror_symmetry_error >= 0.15
    assert "mirror_symmetry" in broken.violations


def test_slab_depth_is_full_length_in_rotated_frame(index):
    before, after = BlockVolume(), BlockVolume()
    frame = make_wall_frame("north", (10, 20), (1, 1), 30)
    before.set(frame.origin, BlockState.of("minecraft:stone_bricks"))
    after.set(frame.origin, BlockState.of("minecraft:stone_bricks"))
    after.set(frame.to_world(0, 0, 1), BlockState.of("minecraft:stone_brick_slab", type="bottom"))
    region = AABB(Vec3(0, 0, 0), Vec3(0, 0, 1))
    report = evaluate_standalone_ornament(before, after, index, frame=frame, region=region)
    assert report.depth_change_ratio == 0.5
    assert report.depth_stddev_px == 8
    assert report.stepped_shadow_edge_ratio == 0
    assert {mask for _, _, mask, _ in report.shape_signature.columns} == {65535}


def test_diversity_ignores_translation_reflection_and_material(index):
    def candidate(x, y, *, reflected=False, material="stone_brick", different=False):
        before, after = _wall()
        step = -1 if reflected else 1
        _set(after, x, y, 1, f"{material}_stairs", facing="west" if reflected else "east",
             half="top" if different else "bottom")
        second = "stone_bricks" if material == "stone_brick" else "deepslate_bricks"
        after.set(Vec3(x + step, y, 1), BlockState.of(f"minecraft:{second}"), CellAttributes(role=material))
        return evaluate_standalone_ornament(before, after, index)

    original = candidate(1, 1)
    duplicates = (candidate(4, 3), candidate(5, 1, reflected=True), candidate(1, 1, material="deepslate_brick"))
    assert original.material_signature != duplicates[-1].material_signature
    repeated = compute_ornament_diversity((original, *duplicates))
    assert repeated.unique_shape_count == 1
    assert repeated.mean_pairwise_jaccard == 0
    assert repeated.min_nonzero_jaccard is None
    assert len(repeated.per_pair) == 6
    assert all(distance == 0 for _, _, distance in repeated.per_pair)

    distinct = compute_ornament_diversity((original, *duplicates, candidate(1, 1, different=True)))
    assert distinct.unique_shape_count == 2
    assert 0 < distinct.mean_pairwise_jaccard < distinct.min_nonzero_jaccard
