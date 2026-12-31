"""断面スイープとレリーフの装飾文法。"""

from __future__ import annotations

from worldforge.ir.ornament import (
    DecorIntent,
    OrnamentCell,
    OrnamentSpec,
    deterministic_rng,
    register_ornament_generator,
)
from worldforge.ir.primitives import eval_curve_profile

_CURVES = {
    "overhang": "concave",
    "plinth": "convex",
    "cyma": "segmental",
    "torus_band": "semicircular",
}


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
    if symmetry == "mirror":
        return min(u, width - 1 - u)
    if symmetry == "asymmetric_right":
        return width - 1 - u
    return u


def generate_profile(intent: DecorIntent) -> OrnamentSpec:
    """曲線断面を掃引し、主輪郭を保ったまま密度に応じて細部を加える。"""
    assert intent.size is not None
    width, height = intent.size
    rng = deterministic_rng(f"profile.{intent.motif}", intent.seed)
    power = rng.uniform(1.1, 3.4)
    sagitta = rng.uniform(0.25, 0.85)
    rhythm = rng.choice(("continuous", "dentil", "spaced")) if intent.rhythm == "auto" else intent.rhythm
    period = rng.randint(2, 4)
    phase = rng.randrange(period)
    depth = intent.depth if intent.depth is not None else rng.randint(1, 2)
    bias = rng.uniform(-0.25, 0.55)
    cells: list[OrnamentCell] = []
    details: dict[int, list[OrnamentCell]] = {}
    for v in range(height):
        reach = []
        for sample in (0.25, 0.75):
            t = (v + sample) / height
            if intent.motif == "overhang":
                t = 1 - t
            elif intent.motif == "torus_band":
                t = abs(2 * t - 1)
            elif intent.motif == "cyma":
                t = 2 * t if t < 0.5 else 2 - 2 * t
            curve = eval_curve_profile(t, _CURVES[intent.motif], power=power, sagitta=sagitta)
            reach.append(min(depth, max(0.0, depth * curve + bias)))
        if max(reach) < 0.5:
            reach[reach.index(max(reach))] = 0.5
        for u in range(width):
            sweep = _sweep_index(u, width, intent.symmetry)
            if intent.symmetry == "rotational" and v >= height / 2:
                sweep = width - 1 - u
            elif intent.symmetry == "glide":
                sweep += v
            tooth = (sweep + phase) % period < (2 if rhythm == "dentil" and period == 4 else 1)
            if rhythm == "spaced" and v > 0 and not tooth:
                continue
            lower, upper = reach
            if rhythm == "dentil" and v == 0:
                if tooth:
                    lower, upper = max(lower, 0.75), max(upper, 0.75)
                else:
                    lower, upper = 0.5, 0.0
            for w in range(1, depth + 1):
                front = w - 0.5
                bottom_fills = lower >= front
                top_fills = upper >= front
                if not (bottom_fills or top_fills):
                    continue
                detail = (
                    (rhythm == "dentil" and height > 1 and v == 0 and not tooth)
                    or (rhythm == "spaced" and v > 0)
                    or (rhythm == "continuous" and w > 1)
                )
                target = details.setdefault(sweep, []) if detail else cells
                if bottom_fills and top_fills:
                    target.append(OrnamentCell(u, v, w, "full", "trim", is_primary=not detail))
                else:
                    half = "bottom" if bottom_fills else "top"
                    # ハーフは高さ方向の片側を占め、奥行きは常に1マス。
                    if min(lower, upper) >= w - 0.75:
                        target.append(OrnamentCell(u, v, w, "stairs", "trim", "back", half, is_primary=not detail))
                    else:
                        shape = "slab_bottom" if bottom_fills else "slab_top"
                        target.append(OrnamentCell(u, v, w, shape, "trim", half=half, is_primary=not detail))
    count = int(len(details) * intent.density + 0.5)
    for sweep in sorted(details)[:count]:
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
    phase = rng.randrange(period)
    axis = rng.choice(("vertical", "horizontal"))
    carved = intent.relief_mode == "carved" or (
        intent.relief_mode == "auto" and motif in ("recessed", "coffered", "fluted", "boss_niche")
    )
    inset = rng.choice((0, 1))
    boss_width = rng.randint(0, max(0, (width - 4) // 2))
    boss_height = rng.randint(0, max(0, (height - 3) // 2))
    cells: list[OrnamentCell] = []
    detail: list[OrnamentCell] = []
    has_carving = False
    for v in range(height):
        for u in range(width):
            edge_u = min(u, width - 1 - u)
            edge_v = min(v, height - 1 - v)
            rim = min(edge_u, edge_v) == 0
            sweep = _sweep_index(u, width, intent.symmetry)
            if intent.symmetry == "rotational" and v >= height / 2:
                sweep = width - 1 - u
            elif intent.symmetry == "glide":
                sweep += v
            boss = abs(2 * u - width + 1) <= 2 * boss_width + 1 and abs(2 * v - height + 1) <= 2 * boss_height + 1
            band = (sweep + phase) % period == 0
            flute_position = v if axis == "horizontal" else sweep
            flute = (flute_position + phase) % period
            panel = {
                "recessed": edge_u > inset or edge_v > 1,
                "raised": not boss and (band or edge_v > inset),
                "coffered": not band and (v + phase) % period != 0,
                "fluted": flute != 0,
                "boss_niche": not boss,
            }[motif]
            if not rim and panel and carved:
                has_carving = True
                cells.append(OrnamentCell(u, v, -depth, "full", "wall", is_backing=True))
                for w in range(-depth + 1, 1):
                    if motif == "fluted" and axis == "horizontal" and w == 0:
                        half = "bottom" if (flute_position // period + flute) % 2 else "top"
                        cells.append(OrnamentCell(u, v, w, "stairs", "secondary", "back", half))
                    else:
                        cells.append(OrnamentCell(u, v, w, "air", "wall"))
                continue
            if carved:
                role = "trim" if rim else "secondary"
                cells.append(OrnamentCell(u, v, 0, "full", role))
                if not rim and motif == "boss_niche" and boss:
                    cells.append(OrnamentCell(u, v, 1, "full", "accent"))
                elif rim or band:
                    detail.append(OrnamentCell(u, v, 1, "slab_bottom", "accent", is_primary=False))
            elif rim or not panel or motif == "fluted":
                if motif == "fluted" and not rim and not panel:
                    facing = "back" if axis == "horizontal" else ("left" if flute_position % 2 else "right")
                    half = "top" if axis == "horizontal" and flute_position % 2 else "bottom"
                    cells.append(OrnamentCell(u, v, 1, "stairs", "secondary", facing, half))
                elif not panel or rim:
                    span = depth if not rim and boss else 1
                    for w in range(1, span + 1):
                        cells.append(OrnamentCell(u, v, w, "full", "trim" if rim else "secondary"))
                    detail.append(OrnamentCell(u, v, span + 1, "slab_top", "accent", is_primary=False))
            else:
                detail.append(OrnamentCell(u, v, 1, "slab_bottom", "accent", is_primary=False))
    rng.shuffle(detail)
    # 同じモチーフとシードの密度を上げると、主輪郭を保ったまま飾りが追加される。
    if not carved and intent.depth is not None:
        detail = [cell for cell in detail if cell.dw <= depth]
    cells.extend(detail[:round(len(detail) * intent.density)])
    metadata = (("groove_axis", axis), ("period", period)) if motif == "fluted" else (("period", period),)
    return _spec(intent, cells, depth + 1 if has_carving else 1, metadata)


register_ornament_generator("profile", generate_profile)
register_ornament_generator("relief", generate_relief)
