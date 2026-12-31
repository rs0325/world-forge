"""曲線と距離場から、壁面に取り付ける立体彫刻を生成する。"""

from __future__ import annotations

from dataclasses import replace
from math import hypot, pi, sin

from worldforge.ir.ornament import (
    DecorIntent,
    OrnamentCell,
    OrnamentSpec,
    deterministic_rng,
    register_ornament_generator,
)
from worldforge.ir.primitives import eval_curve_profile, sample_curve_profile_2d

SCULPT_MOTIFS = ("corbel", "bracket", "crest", "blind_arch", "rosette", "scroll")


def _field(
    intent: DecorIntent, width: int, height: int,
) -> tuple[tuple[float, ...], ...]:
    rng = deterministic_rng(f"sculpt.{intent.motif}", intent.seed)
    power = rng.uniform(0.8, 3.0)
    bias = rng.uniform(-0.12, 0.12)
    phase = rng.random()
    motif = intent.motif
    profile = rng.choice(("linear", "convex", "concave", "segmental"))
    rotational = intent.symmetry == "rotational"
    keystone_spring = max(height - 2, height // 2 + 1) if rotational else height - 2
    arch = ()
    if motif == "blind_arch":
        curve = sample_curve_profile_2d(
            width, height - 2, rng.choice(("semicircular", "pointed", "segmental")),
            sagitta=0.25 + 0.65 * phase,
        )
        arch = tuple(
            height - 1 if abs(2 * u - width + 1) < 2
            else min(height - 1, max(
                keystone_spring if abs(2 * u - width + 1) < 4 else 1,
                1 + round(curve[min(u, width - 1 - u)] + bias * 3),
            ))
            for u in range(width)
        )
    ray_u, ray_v = rng.uniform(0.50, 1.05), rng.uniform(0.50, 1.05)

    def reach(u: int, v: int) -> float:
        x = (2 * u + 1 - width) / width
        y = (2 * v + 1 - height) / height
        t = (v + 0.5) / height
        if motif == "corbel":
            taper = eval_curve_profile(1 - t, profile, power=power)
            return 1.04 + 0.86 * taper - abs(x) * (0.36 + phase * (1 - t)) + bias
        if motif == "bracket":
            arm = 1.72 - (0.45 + phase * 0.78) * abs(x) - 2.2 * (height - 1 - v) / height
            brace = 1.5 - abs(x) * (1.0 + phase) - (0.42 + bias) * t
            foot = 1.60 - (0.26 + phase * 1.03) * abs(x) - 2.2 * t
            return max(arm, brace, foot)
        if motif == "crest":
            edge = min(u, width - 1 - u)
            valley = round((height - 3) * (0.12 + 0.48 * phase))
            if abs(2 * u - width + 1) < 2:
                summit = height - 1
            elif edge == max(0, (width - 5) // 4):
                summit = min(height - 2, valley + 1 + (power > 2.2))
            else:
                summit = valley
            if v > summit:
                return 0.0
            if v == summit:
                return 0.74 + phase * 0.54 + bias / 2
            return 1.40 + bias - abs(x) * (0.15 + phase / 4)
        if motif == "blind_arch":
            crown = arch[u]
            spring = min(arch[max(0, u - 1)], arch[min(width - 1, u + 1)], crown)
            center = abs(2 * u - width + 1) < 2
            edge = min(u, width - 1 - u)
            if center:
                spring = max(spring, keystone_spring)
            if rotational and edge == 0 and v > crown:
                return 1.10 + bias
            if not center and edge == 1 and v == 0 and power > 1.7:
                return 0.75 + phase * 0.26
            if v > crown or (edge > 0 and v < max(1, spring)):
                return 0.0
            if v == crown:
                return 0.96 + phase * 0.29 + bias + (0.40 if center else 0.0)
            return 1.16 + phase / 3 + bias - 0.08 * v
        if motif == "rosette":
            radius = (1 - phase) * (abs(x) + abs(y)) + phase * max(abs(x), abs(y))
            petal = eval_curve_profile(radius, profile, power=power)
            boss = eval_curve_profile(max(abs(x), abs(y)), "convex", power=2)
            flute = eval_curve_profile(min(abs(x), abs(y)) * 3.2, "linear")
            ray = (ray_u if abs(x) > abs(y) else ray_v) * flute - 0.12 * radius + bias
            return max(0.32 + 1.46 * petal + bias, 2.4 * boss - 0.88 + bias, ray)

        center_y = 0.23 + bias
        curl = hypot(x + 0.47, y - center_y)
        ring = 1.57 - (2.2 + phase) * abs(curl - (0.31 + bias))
        spine = center_y - 0.58 * (x + 0.47) + (0.25 + bias) * x * x
        wing = 1.24 - 0.23 * x - (1.6 + phase) * abs(y - spine)
        return max(ring if x < 0.1 else 0, wing)

    # 回転指定では上下にも同じ輪郭を展開する。
    return tuple(
        tuple(reach(u, max(v, height - 1 - v) if rotational else v)
              for u in range(width))
        for v in range(height)
    )


def _section(
    field: tuple[tuple[float, ...], ...], u: int, v: int, intent: DecorIntent,
) -> tuple[OrnamentCell, OrnamentCell | None]:
    height, width = len(field), len(field[0])
    reach = field[v][u]
    slope_v = field[min(height - 1, v + 1)][u] - field[max(0, v - 1)][u]
    slope_u = field[v][min(width - 1, u + 1)] - field[v][max(0, u - 1)]
    half = "top" if slope_v > 0 else "bottom"
    centered = intent.symmetry == "rotational" and 2 * v == height - 1
    if intent.symmetry == "rotational":
        # 回転軸の両側で、階段やスラブの上下も反転する。
        upper = 2 * v > height - 1
        half = "top" if slope_v > 0 or (slope_v == 0 and upper) else "bottom"
    facing = "back"
    if intent.motif in ("rosette", "crest", "blind_arch") and abs(slope_u) > abs(slope_v) + 0.18:
        facing = "right" if slope_u > 0 else "left"
    if intent.symmetry == "asymmetric_right":
        u = width - 1 - u
    solid_threshold = 1.29 if intent.depth == 1 else 0.95
    if reach >= solid_threshold or centered:
        base = OrnamentCell(u, v, 1, "full", "trim")
    elif reach >= 0.80:
        base = OrnamentCell(u, v, 1, "stairs", "trim", facing, half)
    else:
        shape = "slab_top" if half == "top" else "slab_bottom"
        base = OrnamentCell(u, v, 1, shape, "trim", half=half)

    if intent.depth == 1 or reach < 0.95:
        return base, None
    if centered:
        return base, OrnamentCell(u, v, 2, "full", "trim", is_primary=False)
    # 階段が隅形状に変わっても、フルブロックの下地とは半面以上で接する。
    return base, OrnamentCell(u, v, 2, "stairs", "trim", "back", half, is_primary=False)


def _architectural_sculpt(intent: DecorIntent, width: int, height: int) -> list[OrnamentCell]:
    motif = intent.motif
    rng = deterministic_rng(f"sculpt.{motif}.section", intent.seed)
    curve = rng.choice(("semicircular", "pointed", "segmental"))
    power = rng.uniform(1.25, 2.75)
    sagitta = rng.uniform(0.35, 0.8)
    spring = height // 2 - 1
    crown = ()
    if motif == "blind_arch":
        arch = sample_curve_profile_2d(width - 2, height - 1 - spring, curve, power=power, sagitta=sagitta)
        crown = tuple(
            height - 1 if abs(2 * u - width + 1) <= 1 else spring + arch[min(max(u - 1, 0), width - 3)]
            for u in range(width)
        )
    rotational = intent.symmetry == "rotational"
    cells = []
    details: dict[tuple[int, int], list[OrnamentCell]] = {}
    for v in range(height):
        row = max(v, height - 1 - v) if rotational and motif != "rosette" else v
        t = row / (height - 1)
        y = (2 * row - height + 1) / (height - 1)
        for u in range(width):
            edge = min(u, width - 1 - u)
            x = (2 * u - width + 1) / (width - 1)
            center = abs(2 * u - width + 1) <= 1
            role = "trim"
            bevel = False
            ledge = False
            upper = row > (height - 1) / 2
            if motif == "blind_arch":
                pilaster = edge <= 1 and row <= spring + 1
                inner = max(spring + 1, min(crown[max(u - 1, 0)], crown[u], crown[min(u + 1, width - 1)]) - 1)
                if not pilaster and not inner <= row <= crown[u]:
                    continue
                if center and row >= height - 2:
                    role = "accent"
                ledge = (pilaster and row in (0, spring + 1) and edge == 0) or (center and row == height - 1)
                bevel = row == inner and not pilaster and role == "trim"
                upper = True
            elif motif in ("corbel", "bracket"):
                if motif == "corbel":
                    span = (0.9 + sagitta) * t ** power
                else:
                    span = max(0.0, t - 0.18) * (1.1 + sagitta) + 0.14 * (1 - t)
                limit = min((width - 1) / 2, (width - 1) * span / 2 + 0.55)
                if row < height - 1 and not center and abs(u - (width - 1) / 2) > limit:
                    continue
                ledge = row == height - 1
                bevel = not ledge and (not center or row == 0)
                upper = True
            elif motif == "crest":
                middle = (width - 1) // 2
                secondary_peak = min(1 + int(sagitta > 0.6), middle - 3)
                shoulder = secondary_peak + 1
                valley = max(1, round(height * 0.18))
                pinnacle = valley + round((height - 1 - valley) * max(0, edge - shoulder) / (middle - shoulder))
                wing = valley + max(0, 1 + int(power > 1.75) - abs(edge - secondary_peak))
                ridge = max(pinnacle, wing)
                if row > ridge:
                    continue
                role = "accent" if center and row >= height - 2 else "trim"
                bevel = row == ridge and role == "trim"
                upper = False
            elif motif == "rosette":
                major, minor = sorted((abs(x), abs(y)), reverse=True)
                radius = major + (0.30 + sagitta / 4) * minor
                hub = major <= 0.28
                rim = 0.94 - sagitta / 5 <= radius <= 1.18 - sagitta / 7
                petal = radius < 0.78 and (
                    minor <= 0.14 or major - minor <= (0.14 + power / 36)
                )
                if not (hub or rim or petal):
                    continue
                role = "accent" if hub else "trim"
                ledge = hub and center and y == 0
                bevel = not hub and (rim or radius > 0.5)
            else:
                offset = 0.12 + sagitta / 4
                curl = hypot((x + 0.56) * 1.1, (y - offset) * 0.8)
                hub = curl <= 0.19
                rim = x < 0 and 0.25 <= curl <= 0.45 + sagitta / 10
                spine = offset - (0.33 + sagitta / 2) * sin(pi * (x + 0.55))
                wing = x >= -0.55 and abs(y - spine) <= 0.19 + 0.12 * (1 - x)
                if not (hub or rim or wing):
                    continue
                role = "accent" if hub else "trim"
                ledge = hub
                bevel = not hub and abs(y - spine) > 0.15
                upper = y < spine

            uu = width - 1 - u if intent.symmetry == "asymmetric_right" else u
            if rotational:
                upper = (v > (height - 1) / 2) == upper if motif != "rosette" else v > (height - 1) / 2
                bevel = bevel and 2 * v != height - 1
            half = "top" if upper else "bottom"
            shape = "stairs" if bevel else "full"
            cells.append(OrnamentCell(uu, v, 1, shape, role, "back" if bevel else None, half if bevel else None))
            if intent.depth == 1:
                continue
            if ledge:
                cells.append(OrnamentCell(uu, v, 2, "full", role))
                continue
            if motif in ("corbel", "bracket") and row == 0:
                continue
            key_u = u if motif == "scroll" else edge
            key_v = min(v, height - 1 - v) if rotational else v
            detail = (OrnamentCell(uu, v, 2, "full", role, is_primary=False)
                      if rotational and 2 * v == height - 1
                      else OrnamentCell(uu, v, 2, "stairs", role, "back", half, is_primary=False))
            details.setdefault((key_u, key_v), []).append(detail)
    order = sorted(details)
    rng.shuffle(order)
    for key in order[:round(len(order) * intent.density)]:
        cells.extend(details[key])
    return cells


def generate_sculpt_ornament(intent: DecorIntent) -> OrnamentSpec:
    """正規化済みの要求から支持面を削らない立体彫刻を生成する。

    幅・高さは各3マス以上。未知のモチーフやモチーフに合わない対称性は ValueError とする。
    """
    motif = intent.motif
    size = intent.size
    if motif == "auto":
        motif = deterministic_rng("sculpt.motif", intent.seed).choice(SCULPT_MOTIFS)
    if motif not in SCULPT_MOTIFS:
        raise ValueError(f"sculpt で使えないモチーフです: {motif!r}")
    symmetry = intent.symmetry
    if motif == "scroll":
        if symmetry == "auto":
            symmetry = "asymmetric_left"
        if symmetry not in ("asymmetric_left", "asymmetric_right"):
            raise ValueError("scroll の対称性には asymmetric_left または asymmetric_right が必要です")
    else:
        if symmetry == "auto":
            symmetry = "rotational" if motif == "rosette" else "mirror"
        if symmetry not in ("mirror", "rotational"):
            raise ValueError(f"{motif} の対称性には mirror または rotational が必要です")
    if size is None:
        size = (3, 3) if motif in ("corbel", "bracket") else (5, 5)
    width, height = size
    if width < 3 or height < 3:
        raise ValueError("sculpt の幅と高さには各3マス以上が必要です")
    intent = replace(intent, motif=motif, symmetry=symmetry, size=size)
    architectural = width >= 5 and height >= 5 and (
        motif in ("corbel", "bracket")
        or (width >= 9 and (motif == "crest" or height >= 7))
    )
    cells = (_architectural_sculpt(intent, width, height) if architectural
             else _compact_sculpt(intent, width, height))
    u, v, w = zip(*((cell.du, cell.dv, cell.dw) for cell in cells))
    anchors = tuple(sorted((cell.du, cell.dv, 0) for cell in cells if cell.dw == 1))
    return OrnamentSpec(
        intent, size, ((min(u), max(u)), (min(v), max(v)), (1, max(w))),
        0, 1, anchors, tuple(cells),
    )


def _compact_sculpt(intent: DecorIntent, width: int, height: int) -> list[OrnamentCell]:
    motif, symmetry = intent.motif, intent.symmetry
    field = _field(intent, width, height)
    cells = []
    detail_groups: dict[tuple[int, int], list[OrnamentCell]] = {}
    for v, row in enumerate(field):
        for u, reach in enumerate(row):
            if reach < 0.57:
                continue
            base, detail = _section(field, u, v, intent)
            cells.append(base)
            if detail is not None:
                key_u = u if motif == "scroll" else min(u, width - 1 - u)
                key_v = min(v, height - 1 - v) if symmetry == "rotational" else v
                detail_groups.setdefault((key_u, key_v), []).append(detail)

    # 回転軸上のフルブロックより先に、その上下の階段を積む。
    detail = sorted(
        detail_groups,
        key=lambda p: (symmetry == "rotational" and 2 * p[1] == height - 1,
                       motif == "rosette" and 2 * p[0] < width - 2,
                       -field[p[1]][p[0]], p[1], p[0]),
    )
    for key in detail[:round(len(detail) * intent.density)]:
        cells.extend(detail_groups[key])
    return cells


register_ornament_generator("sculpt", generate_sculpt_ornament)
