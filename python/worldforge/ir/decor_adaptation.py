"""装飾の寸法条件と局所座標の展開。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from graphlib import CycleError, TopologicalSorter
from math import ceil, floor, isfinite
from typing import Any

from worldforge.model.errors import WorldForgeError


class BoxFitError(WorldForgeError):
    """工程が利用可能な範囲に収まらない。"""


def matches_size(condition: Mapping[str, Any], size: tuple[int, int]) -> bool:
    return (
        all(limit is None or span >= limit for span, limit in zip(size, condition.get("min_size", ())))
        and all(limit is None or span <= limit for span, limit in zip(size, condition.get("max_size", ())))
    )


def resolve_box(step: Mapping[str, Any], size: tuple[int, int]) -> dict[str, Any]:
    box = step["box"]
    inset = box.get("inset", 0)
    left, bottom, right, top = (inset,) * 4 if isinstance(inset, int) else inset
    resolved = dict(step)
    for axis, dimension, total, start, end in (
        ("u", "width", size[0], left, right),
        ("v", "height", size[1], bottom, top),
    ):
        available = total - start - end
        initial = step.get(dimension, available)
        limit = box.get(f"max_{dimension}", max(available, initial))
        cap = min(available, limit)
        span = min(initial, limit)
        parity = box.get(f"parity_{axis}", "keep")
        if parity != "keep" and (available - span) % 2:
            span += 1 if parity == "expand" else -1
        spare = available - span
        align = box.get(f"align_{axis}", "center")
        offset = step.get(f"{axis}0", 0) + {"start": 0, "center": spare // 2, "end": spare}[align]
        if not 1 <= span <= cap or not 0 <= offset <= spare:
            raise BoxFitError(f"box の {axis.upper()} 軸に工程が収まりません")
        resolved[f"{axis}0"] = start + offset
        resolved[dimension] = span
    return resolved


def evaluate_params(definitions: Mapping[str, Any], size: tuple[int, int]) -> dict[str, int | float]:
    dependencies = {
        name: tuple(spec[key][1:] for key in ("min", "max") if isinstance(spec.get(key), str))
        for name, spec in sorted(definitions.items())
    }
    missing = set().union(*dependencies.values()) - definitions.keys()
    if missing:
        raise WorldForgeError(f"未定義の params 参照です: {min(missing)}")
    try:
        order = tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as error:
        raise WorldForgeError("params の参照が循環しています") from error

    width, height = size
    values: dict[str, int | float] = {}
    for name in order:
        spec = definitions[name]
        low, high = spec.get("min", -float("inf")), spec.get("max", float("inf"))
        low = values[low[1:]] if isinstance(low, str) else low
        high = values[high[1:]] if isinstance(high, str) else high
        try:
            value = spec.get("w", 0) * width + spec.get("h", 0) * height + spec.get("add", 0)
            finite = isfinite(value) and all(isfinite(spec[key]) for key in ("min", "max")
                                            if key in spec and not isinstance(spec[key], str))
        except OverflowError:
            finite = False
        if not finite or low > high:
            raise WorldForgeError(f"params.{name} の値または上下限が無効です")
        value = min(high, max(low, value))
        parity = spec.get("parity", "keep")
        if parity != "keep":
            remainder = {"odd": 1, "even": 0, "match_w": width % 2, "match_h": height % 2}[parity]
            below = 2 * floor((value - remainder) // 2) + remainder
            above = below + 2
            near = [candidate for candidate in (below, above) if low <= candidate <= high]
            if not near:
                raise WorldForgeError(f"params.{name} の偶奇を上下限内で揃えられません")
            value = min(near, key=lambda candidate: (abs(candidate - value), candidate))
        values[name] = int(value) if isinstance(value, float) and value.is_integer() else value
    return values


def substitute_geometry(node: Any, values: Mapping[str, int | float]) -> Any:
    if isinstance(node, Mapping):
        # role は幾何の中で自由な文字列を取る。
        return {key: value if key == "role" else substitute_geometry(value, values) for key, value in node.items()}
    if isinstance(node, list):
        return [substitute_geometry(value, values) for value in node]
    if isinstance(node, str) and node.startswith("$"):
        name = node[1:]
        if name not in values:
            raise WorldForgeError(f"geometry に未定義の params 参照があります: {name}")
        return values[name]
    return node


def centered_rhythm(length: int, period: int, active: set[int]) -> set[int]:
    first, last = min(active), max(active)
    span = last - first + 1
    offsets = {value - first for value in active}
    if length < span:
        return set()
    count = 1 + (length - span) // period
    spare = length - span - (count - 1) * period
    if spare % 2 and period % 2 and count > 1:
        count -= 1
        spare += period
    if spare % 2 == 0:
        return {spare // 2 + index * period + value for index in range(count) for value in offsets}

    # 中央で反転する両側の列を、通常の歯間隔より広い隙間で離す。
    pairs = count // 2
    if pairs == 0:
        return set()
    margin = (length - span - (2 * pairs - 1) * period - 1) // 2
    left = {margin + index * period + value for index in range(pairs) for value in offsets}
    return left | {length - 1 - value for value in left}


def pattern_axis(source: int, target: int, fit: str, align: str,
                 slices: tuple[int, int] | list[int]) -> Iterable[tuple[int, int]]:
    if fit == "nine_slice":
        start, end = slices
        repeat = source - start - end
        if repeat < 1:
            raise WorldForgeError("nine_slice の元マスクに中央領域が必要です")
        if target < start + end:
            raise BoxFitError("nine_slice の固定端が配置範囲に収まりません")
        for index in range(target):
            if index < start:
                yield index, index
            elif index >= target - end:
                yield index, source - (target - index)
            else:
                yield index, start + (index - start) % repeat
    else:
        count, spare = divmod(target, source)
        if align == "center" and spare % 2 and source % 2:
            count -= 1
            spare += source
        if count < 1 or (align == "center" and spare % 2):
            raise BoxFitError("tile の整数反復が指定の配置範囲に収まりません")
        origin = spare // 2 if align == "center" else 0
        yield from ((origin + index, index % source) for index in range(count * source))


def rim_cells(rim: Mapping[str, Any], width: int, height: int) -> Iterable[dict[str, Any]]:
    corners = rim.get("corners", "horizontal")
    for axis, first, last, length, extent in (
        ("horizontal", "bottom", "top", width, height),
        ("vertical", "left", "right", height, width),
    ):
        ends = ((first, 0), (last, extent - 1)) if extent > 1 else ((first, 0),)
        margin = 0 if corners == axis else 1
        for edge, fixed in ends:
            for index in range(margin, length - margin):
                u, v = (index, fixed) if axis == "horizontal" else (fixed, index)
                yield dict(du=u, dv=v, dw=rim["dw"], kind="stairs", **rim.get(edge, {}))
