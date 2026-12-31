"""断面スイープとレリーフの装飾文法。"""

from __future__ import annotations

from typing import Literal

from worldforge.ir.ornament import (
    DecorIntent,
    OrnamentCell,
    OrnamentSpec,
    deterministic_rng,
    register_ornament_generator,
)


def _bevel(
    u: int, v: int, w: int, half: Literal["top", "bottom"],
    *, slab: bool = False, primary: bool = True, facing: Literal["front", "back"] = "back",
) -> OrnamentCell:
    shape = ("slab_top" if half == "top" else "slab_bottom") if slab else "stairs"
    return OrnamentCell(u, v, w, shape, "trim", None if slab else facing, half, is_primary=primary)


def _spec(
    intent: DecorIntent,
    cells: list[OrnamentCell],
    thickness: int,
    metadata: tuple[tuple[str, str | int], ...] = (),
) -> OrnamentSpec:
    assert intent.size is not None
    u, v, w = zip(*((cell.du, cell.dv, cell.dw) for cell in cells))
    anchors = tuple(sorted({(cell.du, cell.dv, -1 if cell.dw <= 0 else 0)
                            for cell in cells if cell.shape != "air"}))
    return OrnamentSpec(
        intent, intent.size, ((min(u), max(u)), (min(v), max(v)), (min(w), max(w))),
        0, thickness, anchors, tuple(cells), metadata,
    )


def _sweep_index(u: int, width: int, symmetry: str) -> int:
    if symmetry in ("auto", "mirror"):
        return min(u, width - 1 - u)
    if symmetry == "asymmetric_right":
        return width - 1 - u
    return u


def generate_profile(intent: DecorIntent) -> OrnamentSpec:
    """全幅のモールディングを通し、歯飾りと面取りを対称な単位で加える。"""
    assert intent.size is not None
    width, height = intent.size
    rng = deterministic_rng(f"profile.{intent.motif}", intent.seed)
    rhythm = rng.choice(("continuous", "dentil", "spaced")) if intent.rhythm == "auto" else intent.rhythm
    period = rng.randint(2, 4)
    phase = rng.randrange(period)
    depth = intent.depth or 2
    slab = rng.choice((False, True))
    motif = intent.motif
    cells: list[OrnamentCell] = []
    details: dict[int, list[OrnamentCell]] = {}
    for v in range(height):
        lower = 2 * v < height - 1
        upper = 2 * v > height - 1
        half: Literal["bottom", "top"] = "top" if lower else "bottom"
        solid = (
            (motif == "overhang" and not lower)
            or (motif == "plinth" and not upper)
            or (motif in ("cyma", "torus_band") and not (lower or upper))
        )
        for u in range(width):
            sweep = _sweep_index(u, width, intent.symmetry)
            if intent.symmetry == "rotational" and v >= height / 2:
                sweep = width - 1 - u
            elif intent.symmetry == "glide":
                sweep += v
            facing = "front" if motif == "cyma" and upper else "back"
            cells.append(OrnamentCell(u, v, 1, "full", "trim") if solid else _bevel(u, v, 1, half, facing=facing))
            if depth == 1:
                continue
            ledge = (motif == "overhang" and v == height - 1) or (motif == "plinth" and v == 0)
            if ledge:
                cells.append(_bevel(u, v, 2, "bottom" if motif == "overhang" else "top", slab=True))
            elif motif != "torus_band" or v in (0, height - 1):
                detail = (
                    OrnamentCell(u, v, 2, "full", "trim", is_primary=False)
                    if motif == "torus_band" and not (lower or upper)
                    else _bevel(u, v, 2, half, slab=slab, primary=False)
                )
                details.setdefault(sweep, []).append(detail)
    count = int(len(details) * intent.density + 0.5)
    tooth_width = 2 if rhythm == "dentil" and period == 4 else 1
    order = sorted(details, key=lambda u: (
        (u + phase) % period // tooth_width if rhythm != "continuous" else 0,
        abs(width - 1 - 2 * u) if rhythm != "spaced" else u,
    ))
    for sweep in order[:count]:
        cells.extend(details[sweep])
    return _spec(intent, cells, 1, (("rhythm", rhythm), ("period", period)))


def generate_relief(intent: DecorIntent) -> OrnamentSpec:
    """外枠、区画、彫り込みを組み合わせてパネルを生成する。"""
    assert intent.size is not None
    width, height = intent.size
    motif = intent.motif
    rng = deterministic_rng(f"relief.{motif}", intent.seed)
    depth = intent.depth or rng.randint(1, 2)
    period = rng.randint(2, 4)
    carved = intent.relief_mode == "carved" or (
        intent.relief_mode == "auto" and motif in ("recessed", "coffered", "fluted", "boss_niche")
    )
    wide = rng.choice((False, True))
    crossbar = rng.choice((False, True))
    boss_width = int(wide and width >= 7)
    boss_height = int(crossbar and height >= (5 if motif == "raised" else 7))
    if motif == "raised" and width >= 5:
        boss_width += 1
    high_density = intent.density >= 2 / 3
    cells: list[OrnamentCell] = []
    details: dict[tuple[int, int], list[OrnamentCell]] = {}
    has_carving = False
    for v in range(height):
        row = 2 * v - height + 1
        for u in range(width):
            edge_u = min(u, width - 1 - u)
            edge_v = min(v, height - 1 - v)
            rim = min(edge_u, edge_v) == 0
            sweep = _sweep_index(u, width, intent.symmetry)
            if intent.symmetry == "rotational" and v >= height / 2:
                sweep = width - 1 - u
            elif intent.symmetry == "glide":
                sweep += v
            center_u = abs(2 * u - width + 1)
            boss = center_u <= 2 * boss_width + 1 and abs(row) <= 2 * boss_height + 1
            sideways = 2 * sweep - width + 1
            mullion = abs(sideways) < 2 if not wide or width < 7 else 2 <= abs(sideways) <= 3
            transom = crossbar and abs(row) < 2
            groove = min(sweep, width - 1 - sweep) % 2 == 1
            panel = {
                "recessed": True,
                "raised": not boss if carved else boss,
                "coffered": not (mullion or transom),
                "fluted": groove,
                "boss_niche": not boss,
            }[motif]
            if not rim and panel and carved:
                has_carving = True
                pocket_depth = 1 if motif == "recessed" and min(edge_u, edge_v) == 1 else depth
                cells.append(OrnamentCell(u, v, -pocket_depth, "full", "secondary", is_backing=True))
                cells.extend(OrnamentCell(u, v, w, "air", "wall") for w in range(1 - pocket_depth, 0))
                shoulder = motif == "recessed" and edge_v == 1 and row != 0
                if shoulder and high_density:
                    cells.append(_bevel(u, v, 0, "top" if row < 0 else "bottom", primary=False))
                else:
                    cells.append(OrnamentCell(u, v, 0, "air", "wall", is_primary=not shoulder))
                continue
            role = "secondary" if not rim and (panel or motif == "raised") else "trim"
            cells.append(OrnamentCell(u, v, 0, "full", role))
            raised = not rim and boss and motif in ("raised", "boss_niche")
            if raised:
                cells.append(OrnamentCell(u, v, 1, "full", "accent"))
                if motif == "raised" and depth == 2 and high_density and width >= 5 and center_u <= 2 and abs(row) < 2:
                    cells.append(OrnamentCell(u, v, 2, "full", "trim", is_primary=False))
                continue
            if edge_v == 0 or (rim and wide) or (not panel and not carved):
                if row == 0:
                    continue
                half = "bottom" if row > 0 else "top"
                details.setdefault((edge_u, edge_v), []).append(
                    _bevel(u, v, 1, half, slab=wide, primary=False,
                           facing="front" if motif == "raised" and period == 4 else "back"))
    order = sorted(details, key=lambda p: (p[1], abs(p[0] - (period - 2)), p[0]))
    for key in order[:round(len(order) * intent.density)]:
        cells.extend(details[key])
    metadata = (("groove_axis", "vertical"), ("period", 2)) if motif == "fluted" else (("period", period),)
    return _spec(intent, cells, depth + 1 if has_carving else 1, metadata)


register_ornament_generator("profile", generate_profile)
register_ornament_generator("relief", generate_relief)
