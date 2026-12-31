"""連結ストロークと離散対称性による幾何学模様の生成。"""

from __future__ import annotations

from random import Random
from typing import Literal

from worldforge.ir.ornament import (
    DecorIntent,
    OrnamentCell,
    OrnamentSpec,
    deterministic_rng,
    register_ornament_generator,
)

PATTERN_MOTIFS = ("frieze", "lattice", "rosette", "chevron", "meander")

_AUTO_SYMMETRIES = {
    "frieze": ("glide", "glide", "mirror"),
    "lattice": ("dihedral",),
    "rosette": ("dihedral",),
    "chevron": ("mirror", "asymmetric_left", "asymmetric_right"),
    "meander": ("glide", "rotational", "mirror"),
}
_NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))

# 左下から中央までの線画。# は主線、+ は線につながる細部、. は壁の余白。
_OPEN_QUADRANTS = {
    "rosette": (
        ("..##", ".##+", "##.+"),
        ("..##", "###.", "#.++"),
        (".###", ".#.+", "##++"),
        (".+##", ".##.", "##++"),
        ("..##", ".##+", "+#.+"),
        (".###", "##.+", ".#.+"),
    ),
    "lattice": (
        ("###.", "#.+.", "###+"),
        ("##+.", ".#.+", ".###"),
        (".###", ".#.+", "+###"),
        ("###.", "#.#.", "+##+"),
        ("##+.", "#.+#", "##+#"),
        ("##+.", "#.#.", "###+"),
    ),
}

type _Point = tuple[int, int]


def _stroke(vertices: tuple[_Point, ...]) -> tuple[_Point, ...]:
    """折れ線を4近傍でつながる段差に量子化する。"""
    cells = [vertices[0]]
    for (u, v), (end_u, end_v) in zip(vertices, vertices[1:]):
        length = max(abs(end_u - u), abs(end_v - v))
        for step in range(1, length + 1):
            x = u + round((end_u - u) * step / length)
            y = v + round((end_v - v) * step / length)
            cells.append((x, v + round((end_v - v) * (step - 1) / length)))
            cells.append((x, y))
    return tuple(dict.fromkeys(cells))


def _vertices(motif: str, ku: int, kv: int, rng: Random) -> tuple[_Point, ...]:
    right, top = ku - 1, kv - 1
    elbow = rng.randrange(ku)
    row = rng.randrange(kv)
    rise = rng.randint(1, max(1, top // 2))
    if motif == "frieze":
        band = (top + rng.randrange(2)) // 2
        return ((0, band), (elbow, band), (elbow, min(top, band + rise)), (right, min(top, band + rise)))
    if motif == "lattice":
        return ((0, row), (right, top - row), (right, min(top, top - row + rise)))
    if motif == "rosette":
        root = max(0, top - rng.randrange(2))
        tip = rng.randrange(max(1, kv - 1))
        return ((right, top), (right, root), (elbow, tip), (max(0, elbow - 1), tip))
    if motif == "chevron":
        foot = min(row, top // 2)
        return ((0, foot), (elbow // 2, foot), (right, min(top, foot + rise + 1)))
    middle = min(row, top)
    lower = max(0, middle - rise)
    return ((0, middle), (elbow, middle), (elbow, lower), (right, lower), (right, min(top, middle + 1)))


def _connected_cells(points: set[_Point]) -> set[_Point]:
    return {(u, v) for u, v in points if any((u + du, v + dv) in points for du, dv in _NEIGHBORS)}


def _open_strokes(
    motif: str, size: tuple[int, int], density: float, rng: Random,
) -> tuple[set[_Point], set[_Point]]:
    width, height = size
    square = motif == "rosette" and width == height
    quadrant = rng.choice(_OPEN_QUADRANTS[motif])
    ku, kv = (width + 1) // 2, (height + 1) // 2
    marks = {
        (u, v): quadrant[round(2 * v / (kv - 1))][round(3 * u / (ku - 1))]
        for u in range(ku) for v in range(kv)
    }

    def orbit(u: int, v: int) -> set[_Point]:
        return {
            (x, y) for p, q in (((u, v), (v, u)) if square else ((u, v),))
            for x in (p, width - 1 - p) for y in (q, height - 1 - q)
        }

    primary = set().union(*(orbit(*p) for p, mark in marks.items() if mark == "#"))
    points = primary.copy()
    candidates = {p for p, mark in marks.items() if mark == "+"}
    additions = []
    while candidates:
        adjacent = sorted(p for p in candidates if any(
            (p[0] + du, p[1] + dv) in points for du, dv in _NEIGHBORS
        ))
        if not adjacent:
            break
        p = rng.choice(adjacent)
        candidates.remove(p)
        cells = orbit(*p) - points
        if cells and len(points | cells) <= round(width * height * 0.80):
            additions.append(cells)
            points.update(cells)
    return primary, primary.union(*additions[:round(len(additions) * density)])


def _ornament_strokes(
    motif: str, symmetry: str, size: tuple[int, int], density: float, rng: Random,
) -> tuple[set[_Point], set[_Point]]:
    width, height = size
    if symmetry == "dihedral" and motif in _OPEN_QUADRANTS and width >= 7 and height >= 5:
        return _open_strokes(motif, size, density, rng)
    ku, kv = width, height
    side = min(size)
    square = motif == "rosette" and symmetry == "dihedral" and (width - height) % 2 == 0
    period = 2 * rng.randint(2, 3) if width >= 4 else 2
    phase = rng.randrange(period)
    if square:
        ku = kv = (side + 1) // 2
    elif symmetry == "glide" and width >= 2:
        ku = period // 2
    elif symmetry.startswith("asymmetric"):
        ku = max(1, (width + 1) * 3 // 5)
    elif symmetry in ("mirror", "rotational", "dihedral"):
        ku = (width + 1) // 2
        if symmetry == "dihedral":
            kv = (height + 1) // 2

    def expand(u: int, v: int) -> set[_Point]:
        if square:
            ox, oy = (width - side) // 2, (height - side) // 2
            return {(ox + x, oy + y) for p, q in ((u, v), (v, u))
                    for x in (p, side - 1 - p) for y in (q, side - 1 - q)}
        if symmetry == "glide" and width >= 2:
            return {(x, v if (x + phase) % period == u else height - 1 - v)
                    for x in range(width) if (x + phase) % ku == u}
        if symmetry == "asymmetric_right":
            return {(width - 1 - u, v)}
        points = {(u, v)}
        if symmetry in ("mirror", "dihedral"):
            points.add((width - 1 - u, v))
        if symmetry in ("rotational", "dihedral"):
            points.add((width - 1 - u, height - 1 - v))
        if symmetry == "dihedral":
            points.add((u, height - 1 - v))
        return points

    orbits = {(u, v): expand(u, v) for u in range(ku) for v in range(kv)}
    area = side * side if square else width * height
    budget = max(1, min(area - 1, round(area * 0.83)))
    # ロゼットは対称に広がる先端の余白を確保する。
    core_budget = max(1, budget - 4) if square else budget
    stroke: set[_Point] = set()
    primary: set[_Point] = set()
    for p in _stroke(_vertices(motif, ku, kv, rng)):
        if primary and len(primary | orbits[p]) > core_budget:
            break
        stroke.add(p)
        primary.update(orbits[p])
    # 既存の線につながる対称軌道だけを順に加え、高密度でも主線を残す。
    candidates = sorted(orbits.keys() - stroke)
    rng.shuffle(candidates)
    candidates.sort(key=lambda p: min(abs(p[0] - u) + abs(p[1] - v) for u, v in stroke))
    available = primary.copy()
    additions = []
    for u, v in candidates:
        extension = orbits[u, v] - available
        if not extension or len(available) + len(extension) > budget:
            continue
        if any((u + du, v + dv) in stroke for du, dv in _NEIGHBORS):
            stroke.add((u, v))
            available.update(extension)
            additions.append(extension)
    points = primary.union(*additions[:round(len(additions) * density)])
    # 帯の切れ端に残る1マスを除く。反復そのものの周期は変えない。
    if symmetry == "glide":
        primary = _connected_cells(primary)
        points = _connected_cells(points) or points
    return primary & points, points


def generate_pattern_ornament(intent: DecorIntent) -> OrnamentSpec:
    """正規化済みの意図から、幾何学模様と支持に必要なセルを生成する。"""
    assert intent.size is not None
    motif = intent.motif
    if motif in ("auto", "flat_inlay"):
        motif = deterministic_rng("pattern.motif", intent.seed).choice(PATTERN_MOTIFS)
    if motif not in PATTERN_MOTIFS:
        raise ValueError(f"pattern で使えないモチーフです: {motif!r}")
    rng = deterministic_rng(f"pattern.{motif}", intent.seed)
    auto_symmetry = rng.choice(_AUTO_SYMMETRIES[motif])
    symmetry = auto_symmetry if intent.symmetry == "auto" else intent.symmetry
    mode = intent.relief_mode
    if mode == "auto":
        draw = rng.random()
        if draw < 1 / 3 and intent.depth is None:
            mode = "flat_inlay"
        else:
            mode = "bas_relief" if draw < 2 / 3 else "carved"
    depth = {"flat_inlay": 0, "carved": 1}.get(mode)
    if depth is None:
        depth = intent.depth or rng.randint(1, 2)
    primary, points = _ornament_strokes(motif, symmetry, intent.size, intent.density,
                                      deterministic_rng(f"pattern.stroke.{motif}", intent.seed))
    width, height = intent.size
    cells: list[OrnamentCell] = []
    anchors = []
    for u, v in sorted(points):
        main = (u, v) in primary
        half: Literal["bottom", "top"] = "bottom" if 2 * v <= height - 1 else "top"
        if mode == "flat_inlay":
            cells.append(OrnamentCell(u, v, 0, "full", "accent", is_primary=main))
            anchors.append((u, v, -1))
        elif mode == "bas_relief":
            reach = depth if main else 1
            if reach == 2:
                cells.append(OrnamentCell(u, v, 1, "full", "secondary"))
            cells.append(OrnamentCell(u, v, reach, "stairs", "secondary", "back", half, is_primary=main))
            anchors.append((u, v, 0))
        else:
            if symmetry in ("dihedral", "mirror") and 2 * u != width - 1 and 0 < v < height - 1 and v % 2 == 0:
                facing = "left" if 2 * u < width - 1 else "right"
            else:
                facing = "back"
            cells.append(OrnamentCell(u, v, -1, "full", "secondary", is_backing=True, is_primary=main))
            cells.append(OrnamentCell(u, v, 0, "stairs", "secondary", facing, half, is_primary=main))
            anchors.append((u, v, -1))

    u, v, w = zip(*((cell.du, cell.dv, cell.dw) for cell in cells))
    return OrnamentSpec(
        intent, intent.size, ((min(u), max(u)), (min(v), max(v)), (min(w), max(w))),
        0, depth + 1 if mode == "carved" else 1, tuple(anchors), tuple(cells),
        (("motif", motif), ("symmetry", symmetry), ("relief_mode", mode), ("depth", depth)),
    )


register_ornament_generator("pattern", generate_pattern_ornament)
