"""幾何学模様の配置、対称性、密度と多様性を検証する。"""

from __future__ import annotations

from dataclasses import replace

import pytest

from worldforge.blockdata.index import default_block_index
from worldforge.contracts.types import FACE_INDEX
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.ornament import DecorIntent, OrnamentSpec, place_ornament, synthesize_ornament
from worldforge.ir.ornament_pattern import PATTERN_MOTIFS
from worldforge.ir.palette_resolver import compute_mixing_compatibility
from worldforge.ir.schema import LocalFrame
from worldforge.model.block import BlockState
from worldforge.model.transform import Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.decor_metrics import (
    OrnamentMetricsReport,
    compute_ornament_diversity,
    evaluate_standalone_ornament,
    strict_face_contact_support,
)

_MODES = ("flat_inlay", "bas_relief", "carved")
_DENSITIES = (0.25, 0.55, 0.85)
_FRAME = LocalFrame("south", Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1), Transform.identity())
_STRICT = PlacementConstraints(
    survival_obtainable_only=True, survival_constructible_only=True,
    normal_placement_only=True, survival_state_only=True, respect_physics=True,
)


def _measure(
    spec: OrnamentSpec, wall: str = "stone_bricks", accent: str = "polished_tuff",
) -> OrnamentMetricsReport:
    width, height = spec.nominal_size
    index = default_block_index()
    base = BlockState.of(wall)
    baseline, decorated = BlockVolume(), BlockVolume()
    for u in range(width):
        for v in range(height):
            for w in range(-2, 1):
                pos = _FRAME.to_world(u, v, w)
                baseline.set(pos, base)
                decorated.set(pos, base)
    mode = dict(spec.metadata)["relief_mode"]
    roles = {"accent": accent} if mode == "flat_inlay" else None
    result = place_ornament(decorated, _FRAME, spec, roles=roles, constraints=_STRICT, index=index)
    assert result.failure is None
    hosts = {pos for pos, _ in baseline} - set(result.placed_cells) - set(result.carved_cells)
    assert not strict_face_contact_support(decorated, result.placed_cells, hosts, index, min_contact_pixels=16)
    if mode == "flat_inlay":
        assert all(c.dw == 0 and c.role in ("accent", "secondary") for c in spec.cells)
    if mode == "carved":
        assert not result.carved_cells
        assert spec.required_host_thickness == 2
        backs = {(c.du, c.dv): c for c in spec.cells if c.is_backing}
        assert backs.keys() == {(c.du, c.dv) for c in spec.cells if c.dw == 0}
        assert all(c.dw == 0 and c.shape == "stairs" and c.role in {"trim", "secondary"}
                   for c in spec.cells if not c.is_backing)
        for cell in backs.values():
            assert (cell.dw, cell.shape, cell.role) == (-1, "full", "secondary")
            state = decorated.get(_FRAME.to_world(cell.du, cell.dv, cell.dw))
            assert state.id != base.id
            record = index.get(state.id)
            assert not record.translucent and not record.has_cutout
            shape = index.visual_shape(state)
            assert all(shape.face_pixel_count(face) == 256 for face in FACE_INDEX)
    return evaluate_standalone_ornament(
        baseline, decorated, index, frame=_FRAME,
        region=AABB(Vec3(0, 0, -2), Vec3(width - 1, height - 1, 2)),
        sealed_support=True,
    )


def _assert_quality(report: OrnamentMetricsReport, mode: str) -> None:
    assert not report.strict_constraint_violations
    assert not report.unsupported_cells
    assert report.auto_double_slab_count == report.non_explicit_connected_count == report.pinhole_count == 0
    assert not report.solid_pimple_only
    assert report.isolated_cell_ratio <= 0.08
    assert 0.12 <= report.coverage_ratio <= 0.88
    if mode == "flat_inlay":
        assert report.depth_change_ratio == 0
        assert (report.flat_inlay_contrast_oklab or 0) >= 0.04 or max(
            report.flat_inlay_regularity_diff or 0, report.flat_inlay_directionality_diff or 0,
        ) >= 0.15
    else:
        assert report.depth_change_ratio > 0
        assert report.stepped_shadow_edge_ratio > 0


@pytest.mark.parametrize("motif", PATTERN_MOTIFS)
@pytest.mark.parametrize("mode", _MODES)
def test_pattern_seed_and_density_sweep(motif, mode):
    signatures = []
    for seed in range(16):
        intent = DecorIntent("pattern", motif, relief_mode=mode, seed=seed)
        masks = []
        primary = []
        density_signatures = []
        for density in _DENSITIES:
            spec = synthesize_ornament(replace(intent, density=density))
            report = _measure(spec)
            _assert_quality(report, mode)
            masks.append({(c.du, c.dv) for c in spec.cells})
            primary.append({c for c in spec.cells if c.is_primary})
            density_signatures.append(report.shape_signature)
            if motif in ("rosette", "lattice"):
                points = masks[-1]
                width, height = spec.nominal_size
                assert {(width - 1 - u, v) for u, v in points} == points
                assert {(u, height - 1 - v) for u, v in points} == points
                assert any((u, v) not in points for u in range(1, width - 1) for v in range(1, height - 1))
                assert report.mirror_symmetry_error == 0.0
            if density == 0.55:
                signatures.append(report.shape_signature)
        assert primary[0] == primary[1] == primary[2], (motif, mode, seed)
        assert masks[0] <= masks[1] <= masks[2] and masks[0] < masks[2], (motif, mode, seed)
        if mode == "bas_relief":
            assert len(set(density_signatures)) == len(_DENSITIES), (motif, seed)
    assert compute_ornament_diversity(signatures).unique_shape_count >= 6


@pytest.mark.parametrize("motif", PATTERN_MOTIFS)
@pytest.mark.parametrize("mode", _MODES)
def test_pattern_mirror_and_handedness(motif, mode):
    intent = DecorIntent("pattern", motif, relief_mode=mode, seed=5)
    mirrored = synthesize_ornament(replace(intent, symmetry="mirror"))
    assert _measure(mirrored).mirror_symmetry_error == 0.0
    left = synthesize_ornament(replace(intent, symmetry="asymmetric_left"))
    right = synthesize_ornament(replace(intent, symmetry="asymmetric_right"))
    width, _ = left.nominal_size
    assert {replace(c, du=width - 1 - c.du) for c in left.cells} == set(right.cells)
    assert _measure(left).mirror_symmetry_error >= 0.15
    assert _measure(right).mirror_symmetry_error >= 0.15


@pytest.mark.parametrize(("wall", "accent"), (
    ("stone_bricks", "polished_tuff"),
    ("oak_planks", "stripped_oak_log"),
    ("deepslate_bricks", "polished_deepslate"),
    ("waxed_weathered_cut_copper", "waxed_oxidized_cut_copper"),
    ("terracotta", "sandstone"),
))
def test_pattern_materials(wall, accent):
    index = default_block_index()
    for mode in _MODES:
        base = "sandstone" if wall == "terracotta" and mode == "flat_inlay" else wall
        inlay = "smooth_sandstone" if base == "sandstone" else accent
        spec = synthesize_ornament(DecorIntent("pattern", "lattice", relief_mode=mode, seed=4))
        report = _measure(spec, base, inlay)
        _assert_quality(report, mode)
        assert report.end_grain_exposed_count == report.non_waxed_copper_count == 0
        if mode == "flat_inlay":
            foreground = {block for _, _, _, block, _ in report.material_signature.cells}
            assert all(compute_mixing_compatibility(base, block, index, face="south").compatible for block in foreground)
            if wall == "oak_planks":
                assert foreground <= {"minecraft:stripped_oak_log", "minecraft:stripped_oak_wood"}
        elif wall == "terracotta":
            shaped = {block for _, _, _, block, role in report.material_signature.cells
                      if block and role == "secondary" and block.endswith("_stairs")}
            assert shaped
            for block in shaped:
                full = index.get(block).family_variants["full"]
                assert compute_mixing_compatibility(wall, full, index, face="south").compatible


def test_pattern_auto_and_normalized_flat_inlay_alias():
    motifs, modes = set(), set()
    for seed in range(16):
        intent = DecorIntent("pattern", seed=seed)
        spec = synthesize_ornament(intent)
        assert spec == synthesize_ornament(intent)
        modes.add(dict(spec.metadata)["relief_mode"])
        flat = synthesize_ornament(replace(intent, relief_mode="flat_inlay"))
        alias = synthesize_ornament(replace(intent, motif="flat_inlay"))
        assert flat == alias
        assert dict(flat.metadata)["depth"] == 0
        motifs.add(dict(flat.metadata)["motif"])
    assert motifs == set(PATTERN_MOTIFS)
    assert modes == set(_MODES)


@pytest.mark.parametrize("motif", PATTERN_MOTIFS)
def test_pattern_auto_mode_is_independent_of_density(motif):
    for seed in range(16):
        intent = DecorIntent("pattern", motif, seed=seed)
        assert len({dict(synthesize_ornament(replace(intent, density=d)).metadata)["relief_mode"]
                    for d in _DENSITIES}) == 1


def test_pattern_rotations_and_glide():
    rosette = synthesize_ornament(DecorIntent("pattern", "rosette", size=(7, 7), seed=3))
    assert dict(rosette.metadata)["symmetry"] == "dihedral"
    petals = {(cell.du, cell.dv) for cell in rosette.cells}
    assert {(6 - v, u) for u, v in petals} == petals
    assert {(6 - u, v) for u, v in petals} == petals
    assert len(petals) < 0.85 * 49

    band = synthesize_ornament(DecorIntent("pattern", "frieze", size=(12, 7), symmetry="glide", seed=5))
    points = {(cell.du, cell.dv) for cell in band.cells}
    assert any(
        all(((u, v) in points) == (((u + shift) % 12, 6 - v) in points)
            for u in range(12) for v in range(7))
        for shift in (2, 3)
    )
