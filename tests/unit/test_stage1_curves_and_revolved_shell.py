"""アーチの半マス輪郭と回転殻の接続・気密を検証する。"""

from collections import Counter
from itertools import product

import pytest

from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.ir.compiler import _apply_auto_connections
from worldforge.ir.primitives import generate_arch, generate_revolved_shell
from worldforge.model.block import BlockState
from worldforge.model.transform import Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.contact import is_air_state
from worldforge.verify.engine import VerificationEngine


def _intrados_profile(volume: BlockVolume, span: int) -> tuple[int, ...]:
    """左右半マスの開口高さを半マス単位で返す。"""
    profile = []
    for x in range(span):
        y = 0
        while is_air_state(state := volume.get(Vec3(x, y, 0))):
            y += 1
        floor = 2 * y
        if state.get("type") == "top":
            profile.extend((floor + 1, floor + 1))
        elif state.get("half") == "top":
            profile.extend((floor, floor + 1) if state.get("facing") == "west" else (floor + 1, floor))
        else:
            profile.extend((floor, floor))
    return tuple(profile)


@pytest.mark.parametrize("span", (6, 7, 10, 11))
def test_arch_intrados_profiles_and_clearance(span: int) -> None:
    profiles = set()
    for kind in ("semicircular", "pointed", "segmental"):
        volume = BlockVolume()
        result = generate_arch(
            volume, Vec3(0, 0, 0), span, span // 2 + 2,
            spring_height=1, thickness=2, arch_type=kind, smooth_intrados=True,
        )
        front = {pos: volume.get(pos) for pos in result.placed_cells if pos.z == 0}
        assert any(state.get("half") == "top" for state in front.values())
        slab_columns = {pos.x for pos, state in front.items() if state.get("type") == "top"}
        assert slab_columns <= {(span - 1) // 2, span // 2}
        profiles.add(tuple(
            sum(pos.x == x and pos.z == 0 for pos in result.carved_cells)
            + sum(
                0.5 if state.get("type") == "top" else 0.25
                for pos, state in front.items()
                if pos.x == x and (state.get("type") == "top" or state.get("half") == "top")
            )
            for x in range(span)
        ))
        bounds, = (reservation.bounds for reservation in result.clearances)
        assert bounds.size.z == 2
        assert not any(bounds.contains(pos) for pos in result.placed_cells)
        assert sum(bounds.contains(pos) for pos in result.carved_cells) == bounds.volume
    assert len(profiles) == 3


@pytest.mark.parametrize("span", (6, 7))
def test_low_arch_intrados_separates_profiles(span: int) -> None:
    profiles = set()
    for kind in ("semicircular", "pointed", "segmental"):
        volume = BlockVolume()
        result = generate_arch(volume, Vec3(0, 0, 0), span, 3, arch_type=kind, smooth_intrados=True)
        profiles.add(_intrados_profile(volume, span))
        bounds, = (reservation.bounds for reservation in result.clearances)
        assert not any(bounds.contains(pos) for pos in result.placed_cells)
        assert sum(bounds.contains(pos) for pos in result.carved_cells) == bounds.volume
    assert len(profiles) == 3


@pytest.mark.parametrize("kind", ("semicircular", "pointed", "segmental"))
def test_low_arch_intrados_rises_monotonically_to_crown(kind: str) -> None:
    volume = BlockVolume()
    generate_arch(volume, Vec3(0, 0, 0), 11, 2, arch_type=kind, smooth_intrados=True)
    profile = _intrados_profile(volume, 11)
    assert profile == profile[::-1]
    assert list(profile[:11]) == sorted(profile[:11])


def test_arch_extrados_is_opt_in_and_independent_of_spandrel() -> None:
    def arch(**kwargs):
        volume = BlockVolume()
        result = generate_arch(volume, Vec3(0, 0, 0), 7, 5, **kwargs)
        return {pos: volume.get(pos) for pos in result.placed_cells}

    baseline = arch()
    assert baseline == arch(smooth_extrados=False)
    smoothed = arch(smooth_extrados=True)
    assert all(smoothed[pos] == state for pos, state in baseline.items())
    trim = [state for pos, state in smoothed.items() if pos not in baseline]
    assert any(state.id.endswith("_stairs") and state.get("half") == "bottom" for state in trim)
    assert any(state.id.endswith("_slab") and state.get("type") == "bottom" for state in trim)
    assert arch(include_spandrel=True) == arch(include_spandrel=True, smooth_extrados=True)


def test_odd_arch_uses_one_crown_slab() -> None:
    volume = BlockVolume()
    result = generate_arch(
        volume, Vec3(0, 0, 0), 7, 12, arch_type="pointed", smooth_intrados=True,
    )
    slabs = [pos for pos in result.placed_cells if volume.get(pos).get("type") == "top"]
    assert slabs == [Vec3(3, 11, 0)]


@pytest.mark.parametrize("radii", ((9, 9, 8.5, 8, 7, 6, 5, 3, 0), (0, 3, 5, 6, 7, 8, 8.5, 9, 9)))
def test_revolved_miters_rotate_and_match_compiler_connections(radii: tuple[float, ...]) -> None:
    foreign = Vec3(9, 3, 9)
    foreign_state = BlockState.of("minecraft:oak_stairs", facing="east", half="bottom", shape="outer_left")
    volumes = []
    for auto_connect in (True, False):
        volume = BlockVolume()
        volume.set(foreign, foreign_state, source_id="foreign")
        result = generate_revolved_shell(
            volume, Vec3(0, 0, 0), len(radii), radii, auto_connect=auto_connect,
            cap_top=True, cap_bottom=True,
        )
        assert AABB.from_points(result.placed_cells).contains(foreign)
        assert foreign not in result.placed_cells
        assert volume.get(foreign) == foreign_state
        assert volume.source_id_at(foreign) == "foreign"
        if not auto_connect:
            _apply_auto_connections(volume, get_default_physical_shape_registry())
        volumes.append({pos: volume.get(pos) for pos in result.placed_cells})

    automatic, compiled = volumes
    assert automatic == compiled
    stairs = [state for state in automatic.values() if state.id.endswith("_stairs")]
    facings = Counter(state.get("facing") for state in stairs)
    assert set(facings) == {"east", "north", "south", "west"}
    assert len(set(facings.values())) == 1
    assert any(state.get("shape").startswith("outer_") for state in stairs)
    assert any(state.get("shape").startswith("inner_") for state in stairs)
    rotation = Transform.rotation(90, Vec3(0, 0, 0))
    assert {rotation.apply(pos): rotation.apply_state(state) for pos, state in automatic.items()} == automatic


@pytest.mark.parametrize(
    ("radii", "thickness", "cap_bottom", "cap_top", "last_air"),
    (
        ((6, 6, 5, 4, 2, 1), 1, True, True, 4),
        ((6, 6, 4, 2, 1, 0), 1, True, False, 3),
        ((5, 5, 2, 2), 1, True, True, 2),
        ((7, 7, 4, 3, 2), 2, True, True, 3),
        ((0, 1, 2, 4, 6, 6), 1, False, True, 4),
    ),
)
@pytest.mark.parametrize("smooth", (False, True))
def test_revolved_cavity_preserves_full_block_envelope(radii, thickness, cap_bottom, cap_top, last_air, smooth):
    volume = BlockVolume()
    result = generate_revolved_shell(
        volume, Vec3(0, 0, 0), len(radii), radii, thickness=thickness,
        cap_top=cap_top, cap_bottom=cap_bottom, smooth_profile=smooth,
    )
    assert is_air_state(volume.get(Vec3(0, last_air, 0)))
    assert volume.get(Vec3(0, last_air + 1, 0)).id == "minecraft:stone_bricks"

    radius_limit = int(max(radii))
    disc_cells = {
        Vec3(x, y, z)
        for y, radius in enumerate(radii)
        for x, z in product(range(-radius_limit, radius_limit + 1), repeat=2)
        if x * x + z * z <= radius * radius
    }
    cavity = disc_cells - set(result.placed_cells)
    assert Vec3(0, last_air, 0) in cavity
    if cap_bottom:
        assert all(pos.y > 0 for pos in cavity)
    if cap_top:
        assert all(pos.y < len(radii) - 1 for pos in cavity)
    neighbors = [
        Vec3(*offset) for offset in product((-1, 0, 1), repeat=3)
        if sum(map(abs, offset)) in (1, 2)
    ]
    assert all(pos + delta in disc_cells for pos in cavity for delta in neighbors)
    assert all(volume.get(pos).id == "minecraft:stone_bricks" for pos in disc_cells - cavity)
    report = VerificationEngine().verify(volume, build_id="revolved_shell", revision=1, ground_y=0)
    assert not {item.code for item in report.violations} & {
        "ENVELOPE_GAP", "EDGE_OR_POINT_ONLY_CONTACT", "UNGROUNDED_COMPONENT",
    }
