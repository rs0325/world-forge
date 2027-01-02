"""装飾単体の正面形状・支持・素材・多様性を測る独立検証。"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import ceil, dist, floor
from statistics import mean, pstdev
from typing import TYPE_CHECKING, Literal

from worldforge.blockdata.classification import copper_oxidation_stage
from worldforge.blockdata.index import BlockIndex
from worldforge.contracts.types import OPPOSITE_FACE
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.decor_staging import (
    _effective_rules,
    _neighbors,
    _protected,
    _trapdoor_backed,
    strict_face_contact_support,
)
from worldforge.ir.micro_ops import _extract_clearance_boxes
from worldforge.ir.orientation import compute_end_face_discord, is_six_face_uniform
from worldforge.ir.palette_resolver import oriented_directionality_diff, resolve_visual_profile
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import Volume
from worldforge.verify.contact import VisualShapeCache, is_air_state

if TYPE_CHECKING:
    from worldforge.ir.schema import ClearanceReservation, LocalFrame

_CONNECTED_SUFFIXES = ("_wall", "_fence", "_bars", "_pane", "_chain")
_AXES = (Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1))
_NEIGHBORS_2D = ((1, 0), (-1, 0), (0, 1), (0, -1))
_NEIGHBORS_8 = tuple(
    (du, dv) for du in (-1, 0, 1) for dv in (-1, 0, 1) if du or dv
)
type _Pixel = tuple[int, int]
type _ShapeColumn = tuple[int, int, int, int]
type _Projection = dict[_Pixel, tuple[int, float, Vec3]]
type _RunConstraint = tuple[int, int | None, int | None, int | None, int | None, int | None]


@dataclass(frozen=True, slots=True)
class OrnamentShapeSignature:
    """変化セルの局所原点を揃えた 1px 列。各列は (u, v, 配置後の占有, 除去された占有)。

    奥行きビットの最上位が正面深度を表す。幅は左・右端の変化セル間の画素数。
    """

    width_px: int
    columns: tuple[_ShapeColumn, ...]


@dataclass(frozen=True, slots=True)
class OrnamentMaterialSignature:
    """変化セルの (u, v, w, ブロック ID, 素材ロール)。座標は局所原点からの相対値。"""

    cells: tuple[tuple[int, int, int, str | None, str | None], ...]


@dataclass(frozen=True, slots=True)
class DecorExpectation:
    """課題固有の合格条件。範囲の両端を含み、None の条件は評価しない。

    深度段数は変更された画素が持つ正面深度差の種類数。重心偏りは局所 u 方向の幅に対する比率。
    continuous_lines は変化を要求する局所 (u, v) セルの連続列。
    blank_cells と required_occupied_cells は局所座標で指定する。
    required_stair_cells は階段を要求する局所座標。min_subvoxel_cells は配置した階段とハーフの最小数。
    front_depth_order は局所 v 座標の組で、後の行の最大前面深度が先の行以上であることを要求する。
    columnwise_front_depth_order の各組は (上の v, 下の v)。下の行で変更後の形状がある
    水平画素列ごとに、上の行の被覆と下の行以上の前面深度を要求する。
    ラン条件は (行または列の局所座標, 局所 w, 最小長, 最大長, 最小本数, 最大本数)。
    局所 w が None の場合は、全層の配置・置換セルを正面に重ねて数える。
    """

    coverage_range: tuple[float, float] | None = None
    depth_levels: tuple[int, int] | None = None
    min_depth_change_ratio: float | None = None
    min_shadow_edge_ratio: float | None = None
    max_isolated_ratio: float | None = None
    symmetry: Literal["mirror", "asymmetric", "asymmetric_left", "asymmetric_right"] | None = None
    max_mirror_error: float = 0.0
    min_asymmetry: float = 0.15
    min_centroid_offset: float = 0.05
    min_inlay_contrast: float | None = None
    continuous_lines: tuple[tuple[tuple[int, int], ...], ...] = ()
    blank_cells: tuple[Vec3, ...] = ()
    edit_region: AABB | None = None
    required_occupied_cells: tuple[Vec3, ...] = ()
    required_stair_cells: tuple[Vec3, ...] = ()
    min_subvoxel_cells: int | None = None
    front_depth_order: tuple[int, int] | None = None
    columnwise_front_depth_order: tuple[tuple[int, int], ...] = ()
    vertical_symmetry: Literal["mirror"] | None = None
    max_vertical_mirror_error: float = 0.0
    row_run_constraints: tuple[_RunConstraint, ...] = ()
    col_run_constraints: tuple[_RunConstraint, ...] = ()


@dataclass(frozen=True, slots=True)
class OrnamentMetricsReport:
    """正面形状と配置の実測値、判定理由、および多様性比較用の署名。"""

    depth_change_ratio: float
    depth_stddev_px: float
    stepped_shadow_edge_ratio: float
    coverage_ratio: float
    solid_pimple_only: bool
    flat_inlay_contrast_oklab: float | None
    flat_inlay_regularity_diff: float | None
    flat_inlay_directionality_diff: float | None
    isolated_cell_ratio: float
    mirror_symmetry_error: float
    groove_orientation_score: float
    unsupported_cells: tuple[Vec3, ...]
    auto_double_slab_count: int
    non_explicit_connected_count: int
    unbacked_cutout_trapdoor_count: int
    non_waxed_copper_count: int
    end_grain_exposed_count: int
    pinhole_count: int
    strict_constraint_violations: tuple[str, ...]
    quality_violations: tuple[str, ...]
    shape_signature: OrnamentShapeSignature | None
    material_signature: OrnamentMaterialSignature | None
    task_violations: tuple[str, ...] = ()
    depth_level_count: int = 0
    centroid_offset: float = 0.0
    task_evaluated: bool = False
    vertical_mirror_symmetry_error: float = 0.0

    @property
    def safety_violations(self) -> tuple[str, ...]:
        """必須安全条件の違反コードを返す。"""
        return self.strict_constraint_violations

    @property
    def safety_passed(self) -> bool:
        return not self.safety_violations

    @property
    def task_passed(self) -> bool | None:
        return not self.task_violations if self.task_evaluated else None

    @property
    def violations(self) -> tuple[str, ...]:
        """品質・厳格配置の全判定理由を返す。"""
        return self.quality_violations + self.strict_constraint_violations


def summarize_decor_metrics(report: OrnamentMetricsReport) -> dict:
    """画像を扱う呼び出し元に、形状データを除いた JSON 用の測定値を返す。"""
    return {
        "safety_passed": report.safety_passed,
        "safety_violations": list(report.safety_violations),
        "task_passed": report.task_passed,
        "task_violations": list(report.task_violations),
        "quality_violations": list(report.quality_violations),
        "coverage_ratio": report.coverage_ratio,
        "depth_level_count": report.depth_level_count,
        "depth_change_ratio": report.depth_change_ratio,
        "depth_stddev_px": report.depth_stddev_px,
        "stepped_shadow_edge_ratio": report.stepped_shadow_edge_ratio,
        "mirror_symmetry_error": report.mirror_symmetry_error,
        "vertical_mirror_symmetry_error": report.vertical_mirror_symmetry_error,
        "centroid_offset": report.centroid_offset,
        "isolated_cell_ratio": report.isolated_cell_ratio,
        "flat_inlay_contrast_oklab": report.flat_inlay_contrast_oklab,
        "flat_inlay_regularity_diff": report.flat_inlay_regularity_diff,
        "flat_inlay_directionality_diff": report.flat_inlay_directionality_diff,
        "pinhole_count": report.pinhole_count,
    }


def evaluate_decor_edit_scope(
    changed_cells: int,
    outside_region: Sequence[Sequence[int]],
    *,
    min_edit_cells: int = 1,
    expected_paused: bool = False,
) -> bool:
    """変更セル数と範囲外の局所座標から、単一工程の編集が合格かを返す。

    休止工程は変更ゼロ、有効工程は min_edit_cells 以上を要求する。
    どちらの工程でも範囲外の変更があれば不合格とする。
    """
    if outside_region:
        return False
    return changed_cells == 0 if expected_paused else changed_cells >= min_edit_cells


@dataclass(frozen=True, slots=True)
class OrnamentDiversityReport:
    """多様性統計。per_pair は入力順の (候補番号, 候補番号, 距離)。"""

    unique_shape_count: int
    mean_pairwise_jaccard: float
    min_nonzero_jaccard: float | None
    per_pair: tuple[tuple[int, int, float], ...]


def _project(
    cells: dict[Vec3, BlockState],
    local: dict[Vec3, Vec3],
    axes: tuple[Vec3, Vec3, Vec3],
    origin: Vec3,
    shapes: VisualShapeCache,
) -> _Projection:
    """視覚ボックスを正面画素列に投影し、占有・実前面深度・最前面セルを保持する。"""
    axis_order = tuple(next(i for i, sign in enumerate(axis) if sign) for axis in axes)
    signs = tuple(axis[i] for axis, i in zip(axes, axis_order, strict=True))
    result: _Projection = {}
    for pos, state in cells.items():
        u, v, w = (local[pos] - origin) * 16
        for box in shapes.get(state).vis_boxes16:
            lo, hi = box[:3], box[3:]
            spans = tuple(
                (lo[i], hi[i]) if sign > 0 else (16 - hi[i], 16 - lo[i])
                for i, sign in zip(axis_order, signs, strict=True)
            )
            (u0, u1), (v0, v1), (w0, w1) = spans
            start = w + floor(w0 + 1e-6)
            end = w + ceil(w1 - 1e-6)
            mask = ((1 << (end - start)) - 1) << start
            depth = w + w1
            for px in range(u + floor(u0 + 1e-6), u + ceil(u1 - 1e-6)):
                for py in range(v + floor(v0 + 1e-6), v + ceil(v1 - 1e-6)):
                    key = (px, py)
                    previous = result.get(key)
                    if previous is None:
                        result[key] = (mask, depth, pos)
                    else:
                        bits, front, owner = previous
                        result[key] = (bits | mask, depth, pos) if depth > front else (bits | mask, front, owner)
    return result


def _depth(field: _Projection, key: _Pixel) -> float:
    column = field.get(key)
    return column[1] if column is not None else 0.0


def _shape_columns(before: _Projection, after: _Projection) -> Iterable[_ShapeColumn]:
    for u, v in before.keys() | after.keys():
        old = before[(u, v)][0] if (u, v) in before else 0
        new = after[(u, v)][0] if (u, v) in after else 0
        yield u, v, new, old & ~new


def _jaccard(
    a: dict[_Pixel, tuple[int, int]], b: dict[_Pixel, tuple[int, int]]
) -> float:
    different = total = 0
    for key in a.keys() | b.keys():
        for left, right in zip(a.get(key, (0, 0)), b.get(key, (0, 0)), strict=True):
            different += (left ^ right).bit_count()
            total += (left | right).bit_count()
    return different / total if total else 0.0


def _mirror_error(shape: dict[_Pixel, tuple[int, int]], size: int, axis: int) -> float:
    occupied = overlap = 0
    for (u, v), (new, removed) in shape.items():
        reflected = (size - 1 - u, v) if axis == 0 else (u, size - 1 - v)
        other_new, other_removed = shape.get(reflected, (0, 0))
        occupied += new.bit_count() + removed.bit_count()
        overlap += (new & other_new).bit_count() + (removed & other_removed).bit_count()
    union = 2 * occupied - overlap
    return (union - overlap) / union if union else 0.0


def _columnwise_front_depth_reversed(
    pairs: tuple[tuple[int, int], ...], after: _Projection, changed_after: _Projection, origin_v: int,
) -> bool:
    rows = {row: {} for pair in pairs for row in pair}
    for (u, v), (_, depth, _) in after.items():
        row = rows.get(v // 16 + origin_v)
        if row is not None:
            row[u] = max(depth, row.get(u, 0.0))

    lower_columns = {below: set() for _, below in pairs}
    for u, v in changed_after:
        columns = lower_columns.get(v // 16 + origin_v)
        if columns is not None:
            columns.add(u)
    return any(
        u not in rows[above] or rows[above][u] + 1e-6 < rows[below][u]
        for above, below in pairs for u in lower_columns[below]
    )


def _runs_outside_limits(cells: Sequence[Vec3], constraints: tuple[_RunConstraint, ...], axis: int) -> bool:
    for index, layer, min_run, max_run, min_count, max_count in constraints:
        positions = sorted({pos[axis] for pos in cells
                            if pos[1 - axis] == index and (layer is None or pos.z == layer)})
        runs: list[int] = []
        for i, pos in enumerate(positions):
            if i and pos == positions[i - 1] + 1:
                runs[-1] += 1
            else:
                runs.append(1)
        count = len(runs)
        if ((min_count is not None and count < min_count)
                or (max_count is not None and count > max_count)
                or any((min_run is not None and run < min_run) or (max_run is not None and run > max_run)
                       for run in runs)):
            return True
    return False


def compute_ornament_diversity(
    candidates: Sequence[OrnamentShapeSignature | OrnamentMetricsReport],
) -> OrnamentDiversityReport:
    """全候補ペアの直接・左右鏡映 Jaccard 距離の小さい方を返す。"""
    signatures = [
        candidate.shape_signature if isinstance(candidate, OrnamentMetricsReport) else candidate
        for candidate in candidates
    ]
    if any(signature is None for signature in signatures):
        raise ValueError("多様性の計測には形状署名が必要です")
    direct = [{(u, v): (new, cut) for u, v, new, cut in sig.columns} for sig in signatures]
    mirrored = [
        {(sig.width_px - 1 - u, v): (new, cut) for u, v, new, cut in sig.columns}
        for sig in signatures
    ]
    duplicates = set()
    pairs = []
    for i, j in combinations(range(len(signatures)), 2):
        distance = min(_jaccard(direct[i], direct[j]), _jaccard(direct[i], mirrored[j]))
        if distance == 0:
            duplicates.add(j)
        pairs.append((i, j, distance))
    nonzero = [distance for _, _, distance in pairs if distance > 0]
    return OrnamentDiversityReport(
        len(signatures) - len(duplicates),
        mean(distance for _, _, distance in pairs) if pairs else 0.0,
        min(nonzero, default=None),
        tuple(pairs),
    )


def _pinhole_count(before: _Projection, after: _Projection) -> int:
    """基準壁の厚み内で正面から背面まで連結する空隙を背面セル単位で数える。"""
    air = {}
    rear = {}
    frontier = deque()
    for key, (solid, _, _) in before.items():
        back_bit = solid & -solid
        front_bit = 1 << (solid.bit_length() - 1)
        span = (front_bit << 1) - back_bit
        remaining = after[key][0] if key in after else 0
        voids = span & ~remaining
        if voids:
            air[key] = voids
            if voids & back_bit and not remaining & (back_bit - 1):
                rear[key] = back_bit
            if voids & front_bit and remaining < front_bit:
                frontier.append((key, front_bit))

    leaks = set()
    while frontier:
        key, mask = frontier.popleft()
        available = air.get(key, 0)
        reached = mask & available
        if not reached:
            continue
        while True:
            expanded = reached | ((reached << 1 | reached >> 1) & available)
            if expanded == reached:
                break
            reached = expanded
        air[key] ^= reached
        u, v = key
        if reached & rear.get(key, 0):
            leaks.add((u // 16, v // 16))
        for du, dv in _NEIGHBORS_2D:
            adjacent = (u + du, v + dv)
            if reached & air.get(adjacent, 0):
                frontier.append((adjacent, reached))
    return len(leaks)


def _face_covered(
    volume: Volume, pos: Vec3, face: str, index: BlockIndex, shapes: VisualShapeCache
) -> bool:
    state = volume.get(pos + DIRECTIONS[face])
    if is_air_state(state):
        return False
    record = index.get(state.id)
    return (
        record is not None and not record.translucent and not record.has_cutout
        and shapes.get(state).face_pixel_count(OPPOSITE_FACE[face]) == 256
    )


def _strict_counts(
    volume: Volume,
    baseline: Volume,
    placed: dict[Vec3, BlockState],
    changed: set[Vec3],
    explicit: set[Vec3],
    index: BlockIndex,
    shapes: VisualShapeCache,
) -> tuple[int, int, int, int, int]:
    double = connected = unbacked = copper = end_grain = 0
    for pos, state in placed.items():
        name = state.id.partition(":")[2]
        if pos not in explicit:
            double += name.endswith("_slab") and state.get("type") == "double"
            previous = baseline.get(pos)
            if previous is None or previous.id != state.id:
                connected += name.endswith(_CONNECTED_SUFFIXES) or name == "chain"
        oxidation = copper_oxidation_stage(state.id)
        copper += oxidation is not None and not oxidation[1]
        record = index.get(state.id)
        if record is not None and record.shape == "trapdoor" and record.has_cutout:
            resolved = state.with_defaults(record.default_properties)
            if resolved.get("facing") in DIRECTIONS:
                unbacked += not _trapdoor_backed(resolved, _neighbors(volume, pos), index)

    # 彫り込みで周囲の既存材の木口が新たに見える場合も数える。
    affected = changed | {pos + delta for pos in changed for delta in DIRECTIONS.values()}
    for pos in affected:
        state = volume.get(pos)
        if is_air_state(state):
            continue
        record = index.get(state.id)
        if record is None or not ("axis" in record.properties or "axis" in record.default_properties):
            continue
        if is_six_face_uniform(state.id, index):
            continue
        axis = state.get("axis") or record.default_properties.get("axis") or "y"
        faces = ("west", "east") if axis == "x" else ("north", "south") if axis == "z" else ("down", "up")
        if any(
            not _face_covered(volume, pos, face, index, shapes)
            and (pos in placed or _face_covered(baseline, pos, face, index, shapes))
            for face in faces
        ) and compute_end_face_discord(state.id, index) > 0:
            end_grain += 1
    return double, connected, unbacked, copper, end_grain


def _inlay_contrast(
    before: _Projection,
    after: _Projection,
    baseline: dict[Vec3, BlockState],
    decorated: dict[Vec3, BlockState],
    changed: set[Vec3],
    face: str,
    index: BlockIndex,
) -> tuple[float | None, float | None, float | None]:
    materials = Counter(baseline[owner] for _, _, owner in before.values())
    foreground = Counter(decorated[owner] for _, _, owner in after.values() if owner in changed)
    if not materials or not foreground:
        return None, None, None
    background = resolve_visual_profile(materials.most_common(1)[0][0], index, face=face)
    if background is None:
        return None, None, None
    totals = [0.0, 0.0, 0.0]
    color_pixels = texture_pixels = 0
    for state, pixels in foreground.items():
        profile = resolve_visual_profile(state, index, face=face)
        if profile is None:
            continue
        if background.target_oklab is not None and profile.target_oklab is not None:
            totals[0] += pixels * dist(background.target_oklab, profile.target_oklab)
            color_pixels += pixels
        totals[1] += pixels * abs(background.pattern_regularity - profile.pattern_regularity)
        totals[2] += pixels * oriented_directionality_diff(background, profile)
        texture_pixels += pixels
    return (
        totals[0] / color_pixels if color_pixels else None,
        totals[1] / texture_pixels if texture_pixels else None,
        totals[2] / texture_pixels if texture_pixels else None,
    )


def evaluate_standalone_ornament(
    baseline_volume: Volume,
    decorated_volume: Volume,
    index: BlockIndex,
    *,
    frame: LocalFrame | None = None,
    region: AABB | None = None,
    host_coords: Iterable[Vec3] | None = None,
    explicit_coords: Iterable[Vec3] = (),
    central_focus: tuple[int, int] | None = None,
    symmetry: Literal["mirror", "asymmetric"] | None = None,
    groove_orientation: Literal["vertical", "horizontal"] | None = None,
    sealed_support: bool = False,
    expectation: DecorExpectation | None = None,
    clearances: Sequence[ClearanceReservation | AABB] = (),
    constraints: PlacementConstraints | None = None,
    placement_failed: bool = False,
    include_signatures: bool = True,
) -> OrnamentMetricsReport:
    """基準壁と装飾後を比較する。未指定のフレームは +X/+Y/+Z を (u, v, w) とする。

    region は両端を含む局所セル範囲で、鏡映軸はその幅の中央を通る。w の正方向が外側。
    範囲未指定時は両入力の非空気セル全体を使う。基準壁のない正面画素も深度変化に含める。
    host_coords はワールド座標で、未指定時は変更していない基準セルを支持体とする。
    explicit_coords は明示配置したワールド座標。central_focus は孤立判定から除く局所 (u, v)。
    sealed_support は基準壁が密閉すべき面の場合に指定する。
    clearances はワールド座標。placement_failed は配置が失敗を返したときに指定する。
    include_signatures が False のときは比較用署名を生成せず、各署名を None とする。
    expectation を省略したとき、従来の品質診断は quality_violations と violations から取得できる。
    """
    axes = _AXES if frame is None else (frame.u_axis, frame.v_axis, frame.w_axis)
    world_origin = Vec3(0, 0, 0) if frame is None else frame.origin

    def to_local(pos: Vec3) -> Vec3:
        return Vec3(*(sum(a * b for a, b in zip(axis, pos - world_origin, strict=True)) for axis in axes))

    edit_region = expectation.edit_region if expectation is not None else None
    boxes = _extract_clearance_boxes(clearances)
    protected_change = partial_apply = outside_edit = False
    local = {}
    scoped = []
    for volume, other in ((baseline_volume, decorated_volume), (decorated_volume, baseline_volume)):
        cells = {}
        for pos, state in volume:
            uvw = to_local(pos)
            if (placement_failed or edit_region is not None or boxes
                    or volume.attributes(pos).reserved or other.attributes(pos).reserved):
                if (state != other.get(pos) or volume.attributes(pos) != other.attributes(pos)
                        or volume.source_id_at(pos) != other.source_id_at(pos)):
                    protected_change |= _protected(baseline_volume, pos, boxes)
                    partial_apply |= placement_failed
                    outside_edit |= edit_region is not None and not edit_region.contains(uvw)
            if is_air_state(state):
                continue
            if region is None or region.contains(uvw):
                local[pos] = uvw
                cells[pos] = state
        scoped.append(cells)
    baseline, decorated = scoped
    bounds = region or AABB.from_points(local.values())
    origin = bounds.min if bounds is not None else Vec3(0, 0, 0)
    width_px = 16 * (bounds.max.x - origin.x + 1) if bounds is not None else 0
    height_px = 16 * (bounds.max.y - origin.y + 1) if bounds is not None else 0
    changed = {pos for pos in local if baseline.get(pos) != decorated.get(pos)}
    placed = {pos: decorated[pos] for pos in changed & decorated.keys()}
    cut = {pos: baseline[pos] for pos in changed & baseline.keys()}

    shapes = VisualShapeCache(index.visual_shape)
    before = _project(baseline, local, axes, origin, shapes)
    after = _project(decorated, local, axes, origin, shapes)
    changed_before = _project(cut, local, axes, origin, shapes)
    changed_after = _project(placed, local, axes, origin, shapes)
    effective = before.keys() | after.keys()
    depth_changes = {key for key in effective if abs(_depth(before, key) - _depth(after, key)) > 1e-6}
    shadow_edges = edges = 0
    gradients = [0.0, 0.0]
    for u, v in effective:
        for axis, adjacent in enumerate(((u + 1, v), (u, v + 1))):
            if adjacent not in effective:
                continue
            difference = abs(_depth(after, (u, v)) - _depth(after, adjacent))
            gradients[axis] += difference
            edges += 1
            shadow_edges += 4 <= difference <= 12
    gradient_total = sum(gradients)
    groove_score = gradients[0] / gradient_total if gradient_total else 0.5

    changes_2d = {(local[pos].x, local[pos].y) for pos in changed}
    wall_2d = {(u // 16 + origin.x, v // 16 + origin.y) for u, v in before}
    coverage = len(changes_2d & wall_2d) / len(wall_2d) if wall_2d else 0.0
    tested = changes_2d - {central_focus}
    isolated = sum(
        all((u + du, v + dv) not in changes_2d for du, dv in _NEIGHBORS_8)
        for u, v in tested
    )
    isolated_ratio = isolated / len(tested) if tested else 0.0
    depth_levels = len({round(_depth(after, key) - _depth(before, key), 6)
                        for key in changed_before.keys() | changed_after.keys()})
    width = width_px // 16
    centroid = ((mean(u + 0.5 for u, _ in changes_2d) - origin.x) / width - 0.5
                if changes_2d and width else 0.0)

    protrusions = {
        after[key][2] for key in depth_changes & after.keys()
        if after[key][1] > _depth(before, key) and after[key][2] in placed
    }
    added = placed.keys() - baseline.keys()
    pimple = bool(protrusions) and all(
        all((pos + offset) not in protrusions and (pos + offset) not in added
            for offset in DIRECTIONS.values())
        and (0, 0, 0, 16, 16, 16) in shapes.get(placed[pos]).vis_boxes16
        for pos in protrusions
    )
    shape_pixels = {(u, v): (new, removed) for u, v, new, removed in _shape_columns(changed_before, changed_after)}
    mirror_error = _mirror_error(shape_pixels, width_px, axis=0)
    vertical_mirror_error = _mirror_error(shape_pixels, height_px, axis=1)
    signature = material = None
    change_bounds = AABB.from_points(local[pos] for pos in changed) if include_signatures else None
    if change_bounds is not None:
        du, dv, dw = (change_bounds.min - origin) * 16
        sig_width = (change_bounds.max.x - change_bounds.min.x + 1) * 16
        signature = OrnamentShapeSignature(sig_width, tuple(
            (u - du, v - dv, new >> dw, removed >> dw)
            for (u, v), (new, removed) in sorted(shape_pixels.items())
        ))
        material = OrnamentMaterialSignature(tuple(
            (*tuple(local[pos] - change_bounds.min),
             placed[pos].id if pos in placed else None,
             decorated_volume.attributes(pos).role if pos in placed else None)
            for pos in sorted(changed, key=lambda point: tuple(local[point]))
        ))
    elif include_signatures:
        signature = OrnamentShapeSignature(0, ())
        material = OrnamentMaterialSignature(())

    contrast = regularity = directionality = None
    if changed and not depth_changes:
        face = next(face for face, delta in DIRECTIONS.items() if delta == axes[2])
        contrast, regularity, directionality = _inlay_contrast(
            before, after, baseline, decorated, changed, face, index
        )
    if host_coords is None:
        neighbors = {pos + offset for pos in placed for offset in DIRECTIONS.values()}
        host_coords = {
            pos for pos in neighbors - changed
            if not is_air_state(baseline_volume.get(pos))
            and baseline_volume.get(pos) == decorated_volume.get(pos)
        }
    unsupported = strict_face_contact_support(decorated_volume, placed, host_coords, index)
    double, connected, unbacked, copper, grain = _strict_counts(
        decorated_volume, baseline_volume, placed, changed, set(explicit_coords), index, shapes
    )
    pinholes = _pinhole_count(before, after) if sealed_support else 0
    rules = _effective_rules(constraints)
    rejected = any(
        not rules.allows_candidate(state, index, neighbors=_neighbors(decorated_volume, pos))
        for pos, state in placed.items()
    )
    for pos in {pos + delta for pos in changed for delta in DIRECTIONS.values()} - changed:
        state = decorated_volume.get(pos)
        if is_air_state(state) or state != baseline_volume.get(pos):
            continue
        before_neighbors = _neighbors(baseline_volume, pos)
        after_neighbors = _neighbors(decorated_volume, pos)
        rejected |= (rules.allows_candidate(state, index, neighbors=before_neighbors)
                     and not rules.allows_candidate(state, index, neighbors=after_neighbors))
        record = index.get(state.id)
        if record is not None and record.shape == "trapdoor" and record.has_cutout:
            resolved = state.with_defaults(record.default_properties)
            if resolved.get("facing") in DIRECTIONS:
                unbacked += (_trapdoor_backed(resolved, before_neighbors, index)
                             and not _trapdoor_backed(resolved, after_neighbors, index))
    strict = tuple(code for code, count in (
        ("unsupported_cells", len(unsupported)),
        ("auto_double_slab", double),
        ("non_explicit_connected", connected),
        ("unbacked_cutout_trapdoor", unbacked),
        ("non_waxed_copper", copper),
        ("end_grain_exposed", grain),
        ("pinhole", pinholes),
        ("placement_constraints", rejected),
        ("protected_region", protected_change),
        ("partial_apply", partial_apply),
    ) if count)
    quality = tuple(code for code, invalid in (
        ("unchanged", not changed),
        ("coverage_out_of_range", not 0.12 <= coverage <= 0.88),
        ("solid_pimple_only", pimple),
        ("isolated_cells", isolated_ratio > 0.25),
        ("insufficient_inlay_contrast", bool(changed) and not depth_changes
         and (contrast or 0) < 0.04 and max(regularity or 0, directionality or 0) < 0.15),
        ("mirror_symmetry", symmetry == "mirror" and mirror_error > 0),
        ("insufficient_asymmetry", symmetry == "asymmetric" and mirror_error < 0.15),
        ("groove_orientation", (groove_orientation == "vertical" and groove_score <= 0.5)
         or (groove_orientation == "horizontal" and groove_score >= 0.5)),
    ) if invalid)
    task = ()
    if expectation is not None:
        def outside(value: float, limits: tuple[float, float] | None) -> bool:
            return limits is not None and not limits[0] <= value <= limits[1]

        def below(value: float, minimum: float | None) -> bool:
            return minimum is not None and value < minimum

        missing_line = any(
            any(cell not in changes_2d for cell in line)
            or any(abs(u - x) + abs(v - y) != 1 for (u, v), (x, y) in zip(line, line[1:]))
            for line in expectation.continuous_lines
        )
        def state_at(pos: Vec3):
            return decorated_volume.get(frame.to_world(*pos) if frame is not None else pos)

        occupied_blank = any(not is_air_state(state_at(pos)) for pos in expectation.blank_cells)
        missing_occupied = any(is_air_state(state_at(pos)) for pos in expectation.required_occupied_cells)
        missing_stairs = any(
            (state := state_at(pos)) is None or not state.id.endswith("_stairs")
            for pos in expectation.required_stair_cells
        )
        subvoxel_cells = sum(
            state.id.endswith("_stairs") or (state.id.endswith("_slab") and state.get("type") != "double")
            for state in placed.values()
        ) if expectation.min_subvoxel_cells is not None else 0
        front_depth_reversed = False
        if expectation.front_depth_order is not None:
            lower, upper = (
                max((depth for (_, v), (_, depth, _) in after.items() if v // 16 + origin.y == row), default=0)
                for row in expectation.front_depth_order
            )
            front_depth_reversed = upper < lower
        columnwise_depth_reversed = bool(expectation.columnwise_front_depth_order) and (
            _columnwise_front_depth_reversed(expectation.columnwise_front_depth_order, after, changed_after, origin.y)
        )
        placed_local = [local[pos] for pos in placed] if (
            expectation.row_run_constraints or expectation.col_run_constraints
        ) else []
        mode = expectation.symmetry
        task = tuple(code for code, invalid in (
            ("coverage_out_of_range", outside(coverage, expectation.coverage_range)),
            ("depth_levels", outside(depth_levels, expectation.depth_levels)),
            ("depth_change_ratio", below(len(depth_changes) / len(effective) if effective else 0.0,
                                         expectation.min_depth_change_ratio)),
            ("shadow_edge_ratio", below(shadow_edges / edges if edges else 0.0, expectation.min_shadow_edge_ratio)),
            ("isolated_cells", expectation.max_isolated_ratio is not None
             and isolated_ratio > expectation.max_isolated_ratio),
            ("mirror_symmetry", mode == "mirror" and mirror_error > expectation.max_mirror_error),
            ("vertical_mirror_symmetry", expectation.vertical_symmetry == "mirror"
             and vertical_mirror_error > expectation.max_vertical_mirror_error),
            ("insufficient_asymmetry", mode in ("asymmetric", "asymmetric_left", "asymmetric_right")
             and mirror_error < expectation.min_asymmetry),
            ("centroid_offset", (mode == "asymmetric_left" and -centroid < expectation.min_centroid_offset)
             or (mode == "asymmetric_right" and centroid < expectation.min_centroid_offset)),
            ("insufficient_inlay_contrast", below(contrast or 0.0, expectation.min_inlay_contrast)),
            ("discontinuous_line", missing_line),
            ("blank_occupied", occupied_blank),
            ("required_cell_empty", missing_occupied),
            ("required_stair_missing", missing_stairs),
            ("insufficient_subvoxel_cells", below(subvoxel_cells, expectation.min_subvoxel_cells)),
            ("front_depth_reversed", front_depth_reversed),
            ("columnwise_front_depth_order", columnwise_depth_reversed),
            ("row_run_constraints", _runs_outside_limits(placed_local, expectation.row_run_constraints, axis=0)),
            ("col_run_constraints", _runs_outside_limits(placed_local, expectation.col_run_constraints, axis=1)),
            ("outside_edit_changed", outside_edit),
        ) if invalid)
        quality = task
    return OrnamentMetricsReport(
        depth_change_ratio=len(depth_changes) / len(effective) if effective else 0.0,
        depth_stddev_px=pstdev(_depth(after, key) for key in effective) if effective else 0.0,
        stepped_shadow_edge_ratio=shadow_edges / edges if edges else 0.0,
        coverage_ratio=coverage,
        solid_pimple_only=pimple,
        flat_inlay_contrast_oklab=contrast,
        flat_inlay_regularity_diff=regularity,
        flat_inlay_directionality_diff=directionality,
        isolated_cell_ratio=isolated_ratio,
        mirror_symmetry_error=mirror_error,
        groove_orientation_score=groove_score,
        unsupported_cells=unsupported,
        auto_double_slab_count=double,
        non_explicit_connected_count=connected,
        unbacked_cutout_trapdoor_count=unbacked,
        non_waxed_copper_count=copper,
        end_grain_exposed_count=grain,
        pinhole_count=pinholes,
        strict_constraint_violations=strict,
        quality_violations=quality,
        shape_signature=signature,
        material_signature=material,
        task_violations=task,
        depth_level_count=depth_levels,
        centroid_offset=centroid,
        task_evaluated=expectation is not None,
        vertical_mirror_symmetry_error=vertical_mirror_error,
    )
