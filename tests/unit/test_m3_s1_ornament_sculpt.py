"""立体彫刻を配置し、自然接続後の形状・支持・素材を検証する。"""

from __future__ import annotations

from dataclasses import replace

import pytest

from worldforge.blockdata.index import default_block_index, is_functional_block
from worldforge.ir.ornament import (
    DecorIntent,
    deterministic_rng,
    get_ornament_generator,
    place_ornament,
    synthesize_ornament,
)
from worldforge.ir.ornament_sculpt import SCULPT_MOTIFS, generate_sculpt_ornament
from worldforge.ir.palette_resolver import compute_mixing_compatibility, is_non_architectural_palette_candidate
from worldforge.ir.schema import LocalFrame
from worldforge.model.block import BlockState
from worldforge.model.transform import Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.decor_metrics import compute_ornament_diversity, evaluate_standalone_ornament

_FRAME = LocalFrame("south", Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1), Transform.identity())
_DENSITIES = (0.25, 0.55, 0.85)


def _measure(spec, material="stone_bricks"):
    idx = default_block_index()
    baseline, volume = BlockVolume(), BlockVolume()
    host = BlockState.of(material)
    width, height = spec.nominal_size
    for u in range(width):
        for v in range(height):
            pos = _FRAME.to_world(u, v, 0)
            baseline.set(pos, host)
            volume.set(pos, host)
    result = place_ornament(volume, _FRAME, spec, index=idx)
    assert result.failure is None
    assert len(result.placed_cells) == len(spec.cells)
    report = evaluate_standalone_ornament(
        baseline, volume, idx, frame=_FRAME,
        region=AABB(Vec3(0, 0, 0), Vec3(width - 1, height - 1, 2)),
        symmetry="asymmetric" if spec.intent.motif == "scroll" else "mirror",
        sealed_support=True,
    )
    assert not report.strict_constraint_violations
    assert not report.unsupported_cells
    assert report.auto_double_slab_count == report.non_explicit_connected_count == 0
    assert not report.solid_pimple_only
    assert report.isolated_cell_ratio == 0
    assert report.depth_change_ratio > 0
    assert report.stepped_shadow_edge_ratio > 0
    if spec.intent.motif == "scroll":
        assert report.mirror_symmetry_error >= 0.15
    else:
        assert report.mirror_symmetry_error == 0
    return report


@pytest.mark.parametrize("motif", SCULPT_MOTIFS)
def test_sculpt_seed_and_density_sweep(motif):
    signatures = []
    for seed in range(16):
        intent = DecorIntent("sculpt", motif, seed=seed)
        primary = None
        previous_detail = None
        previous_shadow = 0.0
        initial_shadow = None
        for density in _DENSITIES:
            spec = synthesize_ornament(replace(intent, density=density))
            report = _measure(spec)
            contour = {cell for cell in spec.cells if cell.is_primary}
            if primary is None:
                primary = contour
            assert contour == primary
            detail = set(spec.cells) - contour
            if previous_detail is not None:
                assert previous_detail < detail
            else:
                initial_shadow = report.stepped_shadow_edge_ratio
            assert previous_shadow <= report.stepped_shadow_edge_ratio
            assert all(cell.dw == 2 for cell in detail)
            previous_detail = detail
            previous_shadow = report.stepped_shadow_edge_ratio
            if density == 0.55:
                signatures.append(report.shape_signature)
        assert previous_shadow > initial_shadow
    assert compute_ornament_diversity(signatures).unique_shape_count >= 6


@pytest.mark.parametrize(("motif", "size"), (
    ("blind_arch", (11, 9)), ("corbel", (5, 5)), ("bracket", (5, 5)),
    ("crest", (11, 7)), ("rosette", (9, 9)), ("scroll", (11, 7)),
))
def test_architectural_sculpt_profiles(motif, size):
    width, height = size
    signatures = set()
    for seed in range(16):
        intent = DecorIntent("sculpt", motif, seed=seed, size=size)
        primary = None
        previous = set()
        for density in _DENSITIES:
            spec = synthesize_ornament(replace(intent, density=density))
            assert all(c.dw >= 1 for c in spec.cells)
            contour = {c for c in spec.cells if c.is_primary}
            if primary is None:
                primary = contour
            assert contour == primary
            detail = set(spec.cells) - contour
            assert previous < detail
            previous = detail
            report = _measure(spec)
            assert report.pinhole_count == report.end_grain_exposed_count == 0
            if density == 0.55:
                shape = report.shape_signature
                mirrored = tuple(sorted((shape.width_px - 1 - u, v, solid, cut)
                                        for u, v, solid, cut in shape.columns))
                signatures.add(hash(min(shape.columns, mirrored)))
                del shape, mirrored
            del report

            if motif == "blind_arch":
                assert not any(2 <= c.du < width - 2 and c.dv < height // 2 for c in spec.cells)
                assert any(c.dv == height - 1 and c.role == "accent" for c in spec.cells)
            elif motif in ("corbel", "bracket"):
                cap = {c.du for c in contour if c.dv == height - 1 and c.dw == 2 and c.shape == "full"}
                assert cap == set(range(width))
                assert max(c.dw for c in spec.cells if c.dv == 0) == 1
            elif motif == "crest":
                assert {c.du for c in contour if c.dv == 0 and c.shape == "full"} == set(range(width))
                assert {c.du for c in contour if c.dv == height - 1} == {width // 2}
            elif motif == "rosette":
                assert any(c.du == width // 2 and c.dv == height // 2 and c.dw == 2 and c.role == "accent"
                           for c in contour)
    assert len(signatures) >= 6


def test_architectural_crest_supported_by_parapet_cap():
    spec = synthesize_ornament(DecorIntent("sculpt", "crest", seed=4, size=(11, 7), density=0.85))
    volume = BlockVolume()
    for u in range(11):
        volume.set(_FRAME.to_world(u, 0, 0), BlockState.of("stone_bricks"))
    assert place_ornament(volume, _FRAME, spec).failure is None


def test_auto_registration_and_selection():
    assert get_ornament_generator("sculpt") is generate_sculpt_ornament
    for seed in range(16):
        motif = deterministic_rng("sculpt.motif", seed).choice(SCULPT_MOTIFS)
        spec = synthesize_ornament(DecorIntent("sculpt", seed=seed))
        assert spec == synthesize_ornament(
            DecorIntent("sculpt", motif, seed=seed, size=spec.nominal_size)
        )
        assert spec.nominal_size == (5, 4)


@pytest.mark.parametrize("symmetry", ("auto", "mirror", "rotational"))
@pytest.mark.parametrize("size", ((3, 3), (4, 4), (5, 5), (7, 6)))
def test_blind_arch_preserves_open_center(symmetry, size):
    for seed in range(16):
        for density in _DENSITIES:
            spec = synthesize_ornament(DecorIntent("sculpt", "blind_arch", symmetry=symmetry,
                                                  seed=seed, density=density, size=size))
            width, height = spec.nominal_size
            interior_row = height // 2 if symmetry == "rotational" else min(height // 2, height - 3)
            assert not any(c.du == width // 2 and c.dv == interior_row for c in spec.cells)
            assert {c.du for c in spec.cells if c.du in (0, width - 1) and c.dw == 1} == {0, width - 1}
            assert any(c.du == width // 2 and c.dv == height - 1 for c in spec.cells)


def test_crest_has_a_central_peak_and_two_stepped_wings():
    for seed in range(16):
        spec = synthesize_ornament(DecorIntent("sculpt", "crest", seed=seed))
        peaks = [max(c.dv for c in spec.cells if c.du == u) for u in range(5)]
        assert peaks == peaks[::-1]
        assert peaks[2] > peaks[0] > peaks[1]


@pytest.mark.parametrize("motif", SCULPT_MOTIFS)
def test_sculpt_respects_explicit_depth_and_size(motif):
    spec = synthesize_ornament(DecorIntent("sculpt", motif, size=(5, 4), depth=1, seed=4))
    assert spec.nominal_size == (5, 4)
    assert spec.local_bounds[2] == (1, 1)
    _measure(spec)


@pytest.mark.parametrize(("motif", "symmetry"), (
    ("unknown", "auto"), ("corbel", "asymmetric_left"), ("scroll", "mirror"), ("crest", "glide"),
))
def test_invalid_sculpt_intent(motif, symmetry):
    with pytest.raises(ValueError, match=motif):
        synthesize_ornament(DecorIntent("sculpt", motif, symmetry=symmetry))


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize("size", (None, (11, 7)))
def test_scroll_handedness_after_linking(seed, size):
    intent = DecorIntent("sculpt", "scroll", density=0.85, seed=seed, size=size)
    left = _measure(synthesize_ornament(intent)).shape_signature
    right = _measure(synthesize_ornament(replace(intent, symmetry="asymmetric_right"))).shape_signature
    assert right.columns == tuple(sorted((left.width_px - 1 - u, v, solid, cut)
                                         for u, v, solid, cut in left.columns))


@pytest.mark.parametrize("motif", SCULPT_MOTIFS[:-1])
@pytest.mark.parametrize("symmetry", ("mirror", "rotational"))
def test_sculpt_explicit_symmetry(motif, symmetry):
    spec = synthesize_ornament(DecorIntent("sculpt", motif, symmetry=symmetry, density=0.85, seed=4))
    shape = _measure(spec).shape_signature
    if symmetry == "rotational":
        height_px = 16 * (spec.local_bounds[1][1] - spec.local_bounds[1][0] + 1)
        assert shape.columns == tuple(sorted((shape.width_px - 1 - u, height_px - 1 - v, solid, cut)
                                             for u, v, solid, cut in shape.columns))


@pytest.mark.parametrize("material", (
    "stone_bricks", "stripped_oak_log", "deepslate_bricks", "waxed_weathered_cut_copper", "sandstone", "terracotta",
))
@pytest.mark.parametrize("size", (None, (11, 7)))
def test_sculpt_material_harmony(material, size):
    idx = default_block_index()
    spec = synthesize_ornament(DecorIntent("sculpt", "crest", seed=4, size=size))
    report = _measure(spec, material)
    assert report.end_grain_exposed_count == report.non_waxed_copper_count == 0
    if material == "terracotta":
        assert report.strict_constraint_violations == report.unsupported_cells == ()
    shaped = set()
    for block_id in {row[3] for row in report.material_signature.cells}:
        record = idx.get(block_id)
        full = record.family_variants.get("full", block_id)
        if material == "terracotta":
            base = idx.get(full)
            assert record.shape in {"full", "stairs", "slab"}
            assert base.material in {"stone", "brick"}
            assert not is_functional_block(full)
            assert not is_non_architectural_palette_candidate(base)
        else:
            assert compute_mixing_compatibility(f"minecraft:{material}", full, idx, face="south").compatible
        if record.shape != "full":
            shaped.add(full)
    assert shaped
    if material == "sandstone" and size is None:
        assert shaped == {"minecraft:sandstone"}
