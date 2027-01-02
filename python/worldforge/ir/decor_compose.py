"""局所座標上の離散装飾と連続幾何を合成し、一括で安全配置する。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain
from typing import Any

import numpy as np

from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.decor_adaptation import (
    BoxFitError,
    centered_rhythm,
    evaluate_params,
    matches_size,
    pattern_axis,
    resolve_box,
    rim_cells,
    substitute_geometry,
)
from worldforge.ir.decor_staging import (
    LocalUVW,
    StagingFailure,
    StagingGeometry,
    StagingResult,
    StagingStep,
    _effective_rules,
    _variant,
    resolve_ornament_palette,
    stage_decor,
)
from worldforge.ir.geometry_field import TransformedField, build_geometry_field, geometry_material_roles
from worldforge.ir.schema import (
    ClearanceReservation,
    DecorParamsError,
    LocalFrame,
    validate_basic_decor_props,
    validate_resolved_decor_geometry,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import Volume


class DecorComposeError(WorldForgeError):
    """コンパイラの例外に元の配置診断を保持する。"""

    def __init__(self, source_id: str, failure: StagingFailure) -> None:
        self.source_id = source_id
        self.failure = failure
        super().__init__(f"{source_id} の装飾工程 {failure.step_id} {failure.local_uvw} "
                         f"({failure.code}) の配置に失敗しました。{failure.detail}")


@dataclass(frozen=True, slots=True)
class _Cell:
    role: str = "trim"
    kind: str = "full"
    block: str | None = None
    properties: tuple[tuple[str, str], ...] = ()


_CUT = _Cell(kind="air")


@dataclass(slots=True)
class _Plan:
    cells: dict[LocalUVW, _Cell] = field(default_factory=dict)
    backing_surfaces: set[LocalUVW] = field(default_factory=set)


def _offset(step: Mapping[str, Any]) -> LocalUVW:
    return step.get("u0", 0), step.get("v0", 0), step.get("w0", 0)


def _relief(step: Mapping[str, Any], size: tuple[int, int]) -> _Plan:
    u0, v0, w0 = _offset(step)
    width, height = step.get("width", size[0]), step.get("height", size[1])
    plan = _Plan()
    role = step.get("role", "trim")
    if step.get("mode") == "shadow_groove":
        for v in range(height):
            half = "top" if height > 1 and v >= height // 2 else "bottom"
            cell = _Cell(role, "stairs", step.get("block"), (("facing", "north"), ("half", half)))
            for u in range(width):
                uvw = u0 + u, v0 + v, w0
                plan.cells[uvw] = cell
                plan.backing_surfaces.add(uvw)
        return plan

    previous = 0
    for layer in step["layers"]:
        depth = layer["depth"]
        if abs(depth) <= abs(previous) or depth * previous < 0:
            raise WorldForgeError("layers の深さは符号を揃え、絶対値の小さい順に指定してください")
        inset_u, inset_v = layer.get("inset", (0, 0))
        span_u, span_v = width - 2 * inset_u, height - 2 * inset_v
        if min(span_u, span_v) < 1:
            raise WorldForgeError("layers のインセット後に幅と高さが必要です")
        border = layer.get("border")
        cell = _CUT if depth < 0 else _Cell(layer.get("role", role), block=layer.get("block", step.get("block")))
        for v in range(span_v):
            for u in range(span_u):
                if border is not None and min(u, v, span_u - u - 1, span_v - v - 1) >= border:
                    continue
                x, y = u0 + inset_u + u, v0 + inset_v + v
                if previous and (x, y, w0 + previous + (previous < 0)) not in plan.cells:
                    raise WorldForgeError("各段の領域は直前の段に収まる必要があります")
                for level in range(abs(previous), abs(depth)):
                    w = w0 - level if depth < 0 else w0 + level + 1
                    plan.cells[x, y, w] = cell
        previous = depth
    if previous < 0:
        plan.backing_surfaces = {(u, v, w) for u, v, w in plan.cells if (u, v, w - 1) not in plan.cells}
    return plan


def _rhythm(step: Mapping[str, Any]) -> tuple[int, set[int]]:
    if "rhythm_mask" in step:
        mask = step["rhythm_mask"]
        return len(mask), {i for i, ch in enumerate(mask) if ch == "#"}
    period = step.get("period", 1)
    offsets = set(step.get("active_offsets", (0,)))
    if max(offsets) >= period:
        raise WorldForgeError("active_offsets の各値は period 未満が必要です")
    return period, offsets


def _sweep_path(step: Mapping[str, Any], size: tuple[int, int], inset: int) -> Iterable[tuple[int, int]]:
    """断面のオフセットを適用した通過点。折れ線の角では出方向を使う。"""
    kind = step.get("path_kind", "line")
    width, height = step.get("width", size[0]), step.get("height", size[1])
    if kind == "line":
        yield from ((u, inset) for u in range(width))
        return
    if kind == "rect_frame":
        width, height = width - 2 * inset, height - 2 * inset
        if min(width, height) < 1:
            raise WorldForgeError("断面を掃引する矩形枠に幅と高さが必要です")
        if min(width, height) == 1:
            yield from ((u + inset, v + inset) for v in range(height) for u in range(width))
            return
        points = [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1), (0, 0)]
    else:
        points = list(map(tuple, step["path"]))
        if kind == "closed_loop" and points[-1] != points[0]:
            points.append(points[0])
    for (u, v), (end_u, end_v) in zip(points, points[1:]):
        du, dv = end_u - u, end_v - v
        if (du == 0) == (dv == 0):
            raise WorldForgeError("path の各区間は U または V に沿う正の長さが必要です")
        length = abs(du) + abs(dv)
        tu, tv = du // length, dv // length
        if kind == "rect_frame":
            yield from ((u + i * tu + inset, v + i * tv + inset) for i in range(length))
        else:
            yield from ((u + i * tu - tv * inset, v + i * tv + tu * inset) for i in range(length))
    if kind == "polyline":
        yield end_u - tv * inset, end_v + tu * inset


def _sweep(step: Mapping[str, Any], size: tuple[int, int]) -> _Plan:
    u0, v0, w0 = _offset(step)
    period, active = _rhythm(step)
    plan = _Plan()
    for elem in step["profile"]:
        kind = elem.get("kind", "full")
        props = ()
        if kind == "stairs":
            props = (("facing", elem.get("facing", "north")), ("half", elem.get("half", "bottom")))
        elif kind == "slab":
            props = (("type", elem.get("half", "bottom")),)
        cell = _Cell(elem.get("role", "trim"), kind, elem.get("block"), props)
        path = _sweep_path(step, size, elem.get("dv", 0))
        centered = step.get("rhythm_align") == "center"
        if centered:
            path = tuple(path)
            points = centered_rhythm(len(path), period, active)
            if not points:
                raise BoxFitError("profile の周期が掃引経路に収まりません")
        else:
            points = active
        for i, (u, v) in enumerate(path):
            if (i if centered else i % period) not in points:
                continue
            uvw = u0 + u, v0 + v, w0 + elem["dw"]
            if uvw in plan.cells and plan.cells[uvw] != cell:
                raise WorldForgeError(f"profile の掃引がセル {uvw} で異なる仕上げを指定しています")
            plan.cells[uvw] = cell
    return plan


def _symmetric_points(u: int, v: int, width: int, height: int, symmetry: str) -> Iterable[tuple[int, int]]:
    yield u, v
    if symmetry in ("mirror_u", "dihedral_d2", "dihedral_d4"):
        yield width - 1 - u, v
    if symmetry in ("mirror_v", "dihedral_d2", "dihedral_d4"):
        yield u, height - 1 - v
    if symmetry in ("dihedral_d2", "dihedral_d4"):
        yield width - 1 - u, height - 1 - v
    if symmetry == "dihedral_d4":
        yield from _symmetric_points(v, u, width, height, "dihedral_d2")
    if symmetry == "glide":
        yield (u + width // 2) % width, height - 1 - v


def _check_symmetry(width: int, height: int, symmetry: str) -> None:
    if symmetry == "dihedral_d4" and width != height:
        raise WorldForgeError("dihedral_d4 には正方形の範囲が必要です")
    if symmetry == "glide" and width > 1 and width % 2:
        raise WorldForgeError("glide には偶数幅または幅 1 が必要です")


def _pattern(step: Mapping[str, Any], size: tuple[int, int]) -> _Plan:
    u0, v0, w0 = _offset(step)
    rows = step["mask"]
    width, height = len(rows[0]), len(rows)
    if any(len(row) != width for row in rows):
        raise WorldForgeError("mask の全行は同じ幅が必要です")
    symmetry = step.get("symmetry", "none")
    _check_symmetry(width, height, symmetry)
    roles = {"#": "accent", "+": "secondary", **step.get("symbols", {})}
    symbols: dict[tuple[int, int], str] = {}
    for v, row in enumerate(rows):
        for u, symbol in enumerate(row):
            if symbol == ".":
                continue
            if symbol not in roles:
                raise WorldForgeError(f"mask の記号 {symbol!r} に素材ロールがありません")
            for point in _symmetric_points(u, v, width, height, symmetry):
                role = roles[symbol]
                if symbols.setdefault(point, role) != role:
                    raise WorldForgeError(f"mask の対称展開が {point} で異なる素材を指定しています")
    fit = step.get("fit", "fixed")
    target_w, target_h = step.get("width", size[0]), step.get("height", size[1])
    if fit != "fixed":
        us = tuple(pattern_axis(width, target_w, fit, step.get("align_u", "start"), step.get("slice_u", (0, 0))))
        vs = pattern_axis(height, target_h, fit, step.get("align_v", "start"), step.get("slice_v", (0, 0)))
        symbols = {(u, v): symbols[x, y] for v, y in vs for u, x in us if (x, y) in symbols}
    elif "box" in step and (width > target_w or height > target_h):
        raise BoxFitError("fixed のマスクが box に収まりません")
    mode, depth = step.get("mode", "flat_inlay"), step.get("depth", 1)
    depths = {"flat_inlay": range(1), "bas_relief": range(1, depth + 1), "carved": range(0, -depth, -1)}
    cells = {(u0 + u, v0 + v, w0 + w): _CUT if mode == "carved" else _Cell(role)
             for (u, v), role in symbols.items() for w in depths[mode]}
    backing_surfaces = {(u0 + u, v0 + v, w0 + 1 - depth) for u, v in symbols} if mode == "carved" else set()
    return _Plan(cells, backing_surfaces)


def _sculpt(step: Mapping[str, Any], size: tuple[int, int]) -> _Plan:
    u0, v0, w0 = _offset(step)
    plan = _Plan()
    cells = (rim_cells(step["rim"], step.get("width", size[0]), step.get("height", size[1]))
             if "rim" in step else step["cells"])
    for cell in cells:
        uvw = u0 + cell["du"], v0 + cell["dv"], w0 + cell["dw"]
        if uvw in plan.cells:
            raise WorldForgeError(f"cells の座標 {uvw} が重複しています")
        kind = cell["kind"]
        props = {}
        if kind in ("stairs", "trapdoor"):
            props.update(facing=cell.get("facing", "north"), half=cell.get("half", "bottom"))
        if kind == "stairs" and "shape" in cell:
            props["shape"] = cell["shape"]
        if kind == "trapdoor":
            props["open"] = "true" if cell.get("open", False) else "false"
        if kind == "slab":
            props["type"] = cell.get("slab_type", "bottom")
        plan.cells[uvw] = _Cell(cell.get("role", "trim"), kind, cell.get("block"), tuple(props.items()))
    return plan


_OPERATIONS = {"relief_recess": _relief, "profile_sweep": _sweep, "surface_pattern": _pattern, "stair_sculpt": _sculpt}
_GEOMETRY_VARIANTS = {"stairs": "allow_stairs", "slab": "allow_slabs", "trapdoor": "allow_trapdoors",
                      "wall": "allow_walls", "fence": "allow_fences"}


def _local_geometry(step: Mapping[str, Any], frame: LocalFrame) -> TransformedField:
    field = build_geometry_field(step["geometry"])
    if "box" in step and field.bounds is not None:
        low, high = field.bounds.min, field.bounds.max
        if low.x < 0 or low.y < 0 or high.x >= step["width"] or high.y >= step["height"]:
            raise BoxFitError("局所幾何が box に収まりません")
    matrix = np.asarray([tuple(axis) for axis in (frame.u_axis, frame.v_axis, frame.w_axis)]).T
    # 負方向の軸でも、局所セルの中心を対応するワールドセルの中心に合わせる。
    origin = np.asarray(tuple(frame.to_world(*_offset(step)))) + (1 - matrix.sum(axis=1)) / 2
    return TransformedField(field, matrix, tuple(origin))


def build_regular_decor_steps(
    spec: Mapping[str, Any], size: tuple[int, int] = (7, 5),
) -> list[dict[str, Any]]:
    """形状・寸法・深さ上限から、編集可能な安定 ID を持つ工程を生成する。

    段の幅が足りない場合は収まる段だけを使う。周期は突出する部分に適用し、
    休符の位置にも平面の下地を残す。周期付き横帯では外側の最前面だけに周期を適用する。
    size は外周を含む (幅, 高さ)。
    """
    validate_basic_decor_props("decor.compose", {"auto_regular": dict(spec)}, "auto_regular")
    width, height = size
    shape = spec["shape"]
    symmetry = spec.get("symmetry", "none")
    _check_symmetry(width, height, symmetry)
    period, active = _rhythm(spec)

    def distance(u: int, v: int) -> int:
        du, dv = min(u, width - u - 1), min(v, height - v - 1)
        if shape == "horizontal_band":
            return dv
        if shape == "vertical_band":
            return du
        if shape == "panel_grid":
            return min(du, dv, abs(u - (width - 1) // 2), abs(v - (height - 1) // 2),
                       abs(u - width // 2), abs(v - height // 2))
        return min(du, dv)

    declared_tiers = spec.get("tiers", 1)
    tiers = declared_tiers
    adapted_core = "min_core" in spec and shape != "panel_grid"
    if adapted_core:
        span = height if shape == "horizontal_band" else width if shape == "vertical_band" else min(size)
        tiers = min(tiers, (span - spec["min_core"]) // 2)
        if tiers < 1:
            return []
    recess = spec.get("max_recess", 0)
    protrusion = spec.get("max_protrusion", 1)
    role = spec.get("role", "trim")
    accent = spec.get("accent_role", "accent")
    rhythmic_band = shape == "horizontal_band" and period > 1 and protrusion > 0
    centered = spec.get("rhythm_align") == "center"
    rhythm = centered_rhythm(height if shape == "vertical_band" else width, period, active) if centered else active
    groups: dict[tuple[int, bool], set[tuple[int, int]]] = defaultdict(set)
    for v in range(height):
        for u in range(width):
            orbit = tuple(_symmetric_points(u, v, width, height, symmetry))
            tier = min(distance(x, y) for x, y in orbit)
            if tier >= tiers:
                if recess:
                    groups[tiers, False].add((u, v))
                continue
            positions = (y if shape == "vertical_band" else x for x, y in orbit)
            rhythmic = any((pos if centered else pos % period) in rhythm for pos in positions)
            if rhythmic_band:
                groups[tier, False].add((u, v))
                if tier == 0 and rhythmic:
                    groups[tier, True].add((u, v))
            else:
                groups[tier, rhythmic and bool(protrusion)].add((u, v))

    usable_tiers = 1 + max((tier for tier, _ in groups if tier < tiers), default=0)
    steps = []
    for (tier, raised), points in sorted(groups.items()):
        mask = ["".join("#" if (u, v) in points else "." for u in range(width)) for v in range(height)]
        if tier == tiers:
            steps.append(dict(id="recess", op="surface_pattern", mode="carved", depth=recess, auto_backing=True,
                              merge_mode="carve", mask=mask))
            continue
        step = dict(id=f"tier-{tier + 1}-{'raised' if raised else 'inlay'}", op="surface_pattern", mask=mask,
                    symbols={"#": accent if not raised or tier % 2 == 0 else role})
        divisor = declared_tiers if adapted_core else usable_tiers
        depth = (protrusion * (usable_tiers - tier) + divisor - 1) // divisor
        if rhythmic_band:
            if raised:
                step.update(mode="bas_relief", w0=depth - 1)
            elif tier > 0 or depth > 1:
                step.update(id=f"tier-{tier + 1}-base", mode="bas_relief",
                            depth=depth if tier > 0 else depth - 1,
                            symbols={"#": role if tier % 2 else accent})
            elif adapted_core and protrusion > 1:
                step["id"] = "tier-1-base"
        elif raised:
            step.update(mode="bas_relief", depth=depth)
        steps.append(step)
    return steps


def _regular_step_ids(spec: Mapping[str, Any]) -> set[str]:
    period, active = _rhythm(spec)
    tiers = spec.get("tiers", 1)
    protrusion = spec.get("max_protrusion", 1)
    ids = {"recess"} if spec.get("max_recess", 0) else set()
    if spec["shape"] == "horizontal_band" and period > 1 and protrusion:
        ids.update(f"tier-{tier}-base" for tier in range(2, tiers + 1))
        ids.update(("tier-1-raised", "tier-1-base" if protrusion > 1 else "tier-1-inlay"))
    else:
        if protrusion:
            ids.update(f"tier-{tier}-raised" for tier in range(1, tiers + 1))
        if not protrusion or len(active) < period or (period > 1 and spec.get("rhythm_align") == "center"):
            ids.update(f"tier-{tier}-inlay" for tier in range(1, tiers + 1))
    return ids


def _size_too_small(source_id: str, size: tuple[int, int]) -> DecorComposeError:
    return DecorComposeError(source_id, StagingFailure("decor.compose", None, "size_too_small",
                                                        f"寸法 {size[0]}×{size[1]} では装飾が成立しません"))


def _expand_steps(props: Mapping[str, Any], size: tuple[int, int], source_id: str) -> list[Mapping[str, Any]]:
    regular = props.get("auto_regular")
    steps = build_regular_decor_steps(regular, size) if regular is not None else props["steps"]
    edits = props.get("step_edits", {})
    if edits:
        declared = _regular_step_ids(regular) if regular is not None else {step["id"] for step in steps}
        missing = edits.keys() - declared
        if missing:
            raise DecorComposeError(source_id, StagingFailure(min(missing), None, "unknown_step",
                                                               "編集対象の工程がありません"))
    expanded = []
    for step in steps:
        step_id = step["id"]
        try:
            if (edit := edits.get(step_id)) is not None:
                replacement = edit.get("replace_with")
                step = ({"id": step_id, **replacement} if replacement is not None else {**step, **edit["patch"]})
                if step["id"] != step_id:
                    raise WorldForgeError("差し替える工程の id は変更できません")
                validate_basic_decor_props("decor.compose", {"steps": [step]}, source_id)
            if not matches_size(step.get("when", {}), size):
                continue
            for variant in step.get("size_variants", ()):
                if matches_size(variant["when"], size):
                    step = {**step, **variant["patch"]}
                    validate_basic_decor_props("decor.compose", {"steps": [step]}, source_id)
                    break
        except WorldForgeError as error:
            raise DecorComposeError(source_id, StagingFailure(step_id, None, "invalid_step", str(error))) from error
        expanded.append(step)
    if not expanded:
        raise _size_too_small(source_id, size)
    return expanded


def place_decor_compose(
    volume: Volume,
    frame: LocalFrame,
    props: Mapping[str, Any],
    *,
    size: tuple[int, int] = (7, 5),
    roles: Mapping[str, str] | None = None,
    clearances: Sequence[ClearanceReservation | AABB] = (),
    constraints: PlacementConstraints | None = None,
    index: BlockIndex | None = None,
    host_coords: Iterable[Vec3] | None = None,
    source_id: str = "decor.compose",
    locked_positions: Iterable[Vec3] = (),
    on_staged: Callable[[Volume, Volume, AABB, Collection[Vec3]], None] | None = None,
) -> StagingResult:
    """指定工程と ID 単位の編集を展開し、単一のステージングで反映する。

    局所 +W が突出方向。失敗は工程 ID と局所座標を持ち、施工先は変更されない。
    構文が無効な場合は WorldForgeError を送出する。
    on_staged は配置検査に合格した局所差分を反映前に確認するために使う。
    """
    try:
        validate_basic_decor_props("decor.compose", props, source_id)
    except DecorParamsError as error:
        return StagingResult(failure=StagingFailure("decor.compose", None, "invalid_step", str(error)))
    if not matches_size({"min_size": props.get("min_size", ())}, size):
        return StagingResult(failure=_size_too_small(source_id, size).failure)
    try:
        steps = _expand_steps(props, size, source_id)
    except DecorComposeError as error:
        return StagingResult(failure=error.failure)
    except WorldForgeError as error:
        return StagingResult(failure=StagingFailure("auto_regular" if "auto_regular" in props else "step_edits",
                                                    None, "invalid_step", str(error)))
    definitions = props.get("params", {})
    try:
        params = evaluate_params(definitions, size) if definitions else {}
    except WorldForgeError as error:
        return StagingResult(failure=StagingFailure("decor.compose", None, "invalid_step", str(error)))
    idx = index if index is not None else default_block_index()
    rules = _effective_rules(constraints)
    inherited = roles or {}
    materials = {**inherited, **{key: inherited.get(value, value) for key, value in props.get("roles", {}).items()}}
    plans = []
    geometry_plans: dict[str, tuple[TransformedField, tuple[str, ...]]] = {}
    shapes_by_role: dict[str, set[str]] = defaultdict(set)
    role_origins = {}
    for step in steps:
        try:
            if "box" in step:
                step = resolve_box(step, size)
            if step["op"] == "local_geometry":
                values = evaluate_params({**definitions, **step["params"]}, size) if "params" in step else params
                geometry = substitute_geometry(step["geometry"], values)
                if geometry != step["geometry"]:
                    validate_resolved_decor_geometry(geometry, source_id)
                    step = {**step, "geometry": geometry}
                used_roles = geometry_material_roles(step["geometry"], step.get("role", "trim"))
                geometry_plans[step["id"]] = _local_geometry(step, frame), used_roles
                if step.get("merge_mode") != "carve" and not step.get("carve_only", False):
                    for role in used_roles:
                        shapes_by_role[role].add("full")
                        role_origins.setdefault(role, (step["id"], None))
                plans.append((step, _Plan(), None))
                continue
            plan = _OPERATIONS[step["op"]](step, size)
            if "box" in step:
                u0, v0, _ = _offset(step)
                if any(not (u0 <= u < u0 + step["width"] and v0 <= v < v0 + step["height"])
                       for u, v, _ in plan.cells):
                    raise BoxFitError("工程のセルが box に収まりません")
        except BoxFitError as error:
            if not step.get("required", True):
                continue
            return StagingResult(failure=StagingFailure(step["id"], None, "invalid_step", str(error)))
        except WorldForgeError as error:
            return StagingResult(failure=StagingFailure(step["id"], None, "invalid_step", str(error)))
        backing = None
        if (plan.backing_surfaces and step.get("require_backing", True)
                and step.get("auto_backing", step["op"] == "relief_recess")):
            backing = _Cell(step.get("backing_role", "wall"), block=step.get("backing_block"))
        for uvw, cell in chain(plan.cells.items(), ((None, backing),)):
            if cell is not None and cell != _CUT and cell.block is None:
                shapes_by_role[cell.role].add(cell.kind)
                role_origins.setdefault(cell.role, (step["id"], uvw))
        plans.append((step, plan, backing))

    if not plans:
        return StagingResult(failure=_size_too_small(source_id, size).failure)
    palette = {}
    for role, kinds in shapes_by_role.items():
        try:
            palette.update(resolve_ornament_palette({role: kinds}, roles=materials, index=idx, constraints=rules))
        except (ValueError, WorldForgeError) as error:
            step_id, uvw = role_origins[role]
            return StagingResult(failure=StagingFailure(step_id, uvw, "palette", str(error)))
    resolved: dict[_Cell, BlockState] = {_CUT: BlockState.of("air")}

    def state_for(cell: _Cell) -> BlockState:
        if cell not in resolved:
            if cell.block is None:
                base = palette[cell.role, cell.kind]
            else:
                base = _variant(BlockState.parse(cell.block), cell.kind, idx)
                if base is None:
                    raise WorldForgeError(f"素材 {cell.block} に {cell.kind} の派生がありません")
            properties = {**dict(base.properties), **dict(cell.properties)}
            resolved[cell] = frame.transform_state(rules.copper_variant(BlockState.of(base.id, **properties), idx))
        return resolved[cell]

    staged = []
    for step, plan, backing in plans:
        step_id = step["id"]
        uvw = None
        try:
            cells = {}
            for uvw, cell in plan.cells.items():
                cells[uvw] = state_for(cell)
            require_backing = step.get("require_backing", True)
            geometry = None
            if step_id in geometry_plans:
                shape, used_roles = geometry_plans[step_id]
                role = step.get("role", "trim")
                carve = step.get("merge_mode") == "carve" or step.get("carve_only", False)
                connectors = frozenset(kind for kind in ("wall", "fence") if step.get(_GEOMETRY_VARIANTS[kind], False))
                excluded = frozenset(kind for kind, option in _GEOMETRY_VARIANTS.items()
                                     if not step.get(option, kind not in ("wall", "fence")))
                role_blocks = {} if carve else {key: frame.transform_state(palette[key, "full"]) for key in used_roles}
                block = role_blocks.pop(role, None) or next(iter(role_blocks.values()), resolved[_CUT])
                geometry = StagingGeometry(shape, block, role, role_blocks, carve,
                                           step.get("preserve_host", not carve), excluded, connectors)
            uvw = None
            staged.append(StagingStep(step_id, cells, merge_mode=step.get("merge_mode", "error"),
                                      required=step.get("required", True), lock_stairs=step.get("lock_stairs", False),
                                      require_backing=require_backing, backing_surfaces=plan.backing_surfaces,
                                      backing_block=state_for(backing) if backing is not None else None,
                                      geometry=geometry))
        except (ValueError, WorldForgeError) as error:
            return StagingResult(failure=StagingFailure(step_id, uvw, "invalid_step", str(error)))

    return stage_decor(volume, frame, staged, clearances=clearances, constraints=constraints, index=idx,
                       host_coords=host_coords, source_id=source_id, locked_positions=locked_positions,
                       on_staged=on_staged)
