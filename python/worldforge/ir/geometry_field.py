"""セル座標で評価する連続占有場と 16³ 中心サンプリング。"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from functools import reduce
from itertools import product
from typing import Any

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.ndimage import label, minimum_position
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from worldforge.blockdata.geometry import pack_occupancy16
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AXES, AABB, Vec3

Point = tuple[float, float, float]

_MIRRORS = ("mirror_x", "mirror_y", "mirror_z")
_SPHERE_SYMMETRIES = _MIRRORS + ("rot90_x", "rot90_y", "rot90_z")
_GRADIENT_STEP = 1e-5
_y, _z, _x = (np.indices((16, 16, 16), dtype=np.float64) + 0.5) / 16
_CELL_CENTERS = np.stack((_x.ravel(), _y.ravel(), _z.ravel()), axis=1)


def _cell_bounds(lo: np.ndarray, hi: np.ndarray) -> AABB:
    return AABB(
        Vec3(*(math.floor(v) for v in lo)),
        Vec3(*(math.ceil(v) - 1 for v in hi)),
    )


def _unit_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


def _centered_difference(evaluate: Callable[[np.ndarray], np.ndarray], points: np.ndarray) -> np.ndarray:
    return np.column_stack([
        evaluate(points + offset) - evaluate(points - offset)
        for offset in np.eye(3) * _GRADIENT_STEP
    ])


def _normal_distance(signed: np.ndarray, differences: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(differences, axis=1) / (2 * _GRADIENT_STEP)
    return np.divide(signed, norm, out=signed.copy(), where=norm > 1e-8)


class GeometryField(ABC):
    """ワールド座標 (X, Y, Z) の float64[N, 3] を評価する占有場。

    bounds は形状の広がりを覆う両端込みのセル範囲。
    lipschitz_bound が None の場合は中心値による安全な枝刈りを保証しない。
    対称変換は形状の中心または回転軸を基準とする。
    """

    bounds: AABB | None
    lipschitz_bound: float | None = None
    is_closed_shell: bool = False
    symmetry_transforms: tuple[str, ...] = ()
    role: str | None = None
    extent: tuple[np.ndarray, np.ndarray] | None = None
    _offset_uses_signed = False

    def material_roles(self, points: np.ndarray, default: str) -> np.ndarray:
        """各評価点の材質ロールを返す。未指定なら親から継承する。"""
        return np.full(len(points), self.role or default, dtype=object)

    def cavity_extent(self) -> tuple[np.ndarray, np.ndarray] | None:
        """保護空洞全体を含む連続座標の箱を返す。"""
        return _extent(self) if self.is_closed_shell else None

    def _positive_extent(self, level: float) -> tuple[np.ndarray, np.ndarray] | None:
        box = _extent(self)
        if box is None:
            return None
        pad = math.sqrt(3) * level
        return box[0] - pad, box[1] + pad

    @abstractmethod
    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        """各点の占有符号を返す。負が内部、0 が境界、正が外部。"""

    def eval_normal(self, points: np.ndarray) -> np.ndarray:
        """占有場の増加方向を単位化する。中心差分がゼロの点ではゼロベクトルを返す。"""
        return _unit_vectors(_centered_difference(self.eval_signed, points))

    def _offset_distance(self, points: np.ndarray, signed: np.ndarray) -> np.ndarray:
        if self._offset_uses_signed:
            return signed
        return _normal_distance(signed, _centered_difference(self.eval_signed, points))

    def protected_interior_points(self) -> tuple[Point, ...]:
        """保護する内部空洞の代表点を返す。"""
        return ()

    def eval_interior_cavity(self, points: np.ndarray) -> np.ndarray | None:
        """保護空洞の内部を負、境界を 0、外側を正で返す。保護空洞がなければ None。"""
        return None


def sample_cell_occupancy_mask(field: GeometryField, pos: Vec3) -> tuple[np.ndarray, int]:
    """指定セル内の 4096 中心を評価し、符号が負の点の uint64[64] と占有数を返す。"""
    occupied = field.eval_signed(_CELL_CENTERS + pos.to_list()) < 0.0
    return pack_occupancy16(occupied.reshape(16, 16, 16)), int(np.count_nonzero(occupied))


class SphereField(GeometryField):
    """中心と正の半径で定義する中実球。"""

    lipschitz_bound = 1.0
    _offset_uses_signed = True
    symmetry_transforms = _SPHERE_SYMMETRIES

    def __init__(self, center: Point, radius: float) -> None:
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("球の半径は有限の正数である必要があります")
        self._center = np.asarray(center, dtype=np.float64)
        self._radius = radius
        self.bounds = _cell_bounds(self._center - radius, self._center + radius)
        self.extent = self._center - radius, self._center + radius

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        return np.linalg.norm(points - self._center, axis=1) - self._radius

    def eval_normal(self, points: np.ndarray) -> np.ndarray:
        return _unit_vectors(points - self._center)


class EllipsoidShellField(GeometryField):
    """各半軸の外半径と内半径を指定する閉鎖殻。

    thickness を指定すると各半軸からその値を引く。y_min はワールド Y 座標。
    下端で切断された場合は、同じ厚み（内外半径指定時は Y 半径差）の底面で空洞を閉じる。
    """

    lipschitz_bound = 1.0
    is_closed_shell = True

    def __init__(
        self,
        center: Point,
        outer_radii: Point,
        thickness: float | None = None,
        *,
        inner_radii: Point | None = None,
        y_min: float | None = None,
    ) -> None:
        if (thickness is None) == (inner_radii is None):
            raise ValueError("thickness または inner_radii の一方を指定してください")
        self._center = np.asarray(center, dtype=np.float64)
        self._outer = np.array(outer_radii, dtype=np.float64)
        self._inner = (
            np.array(inner_radii, dtype=np.float64)
            if inner_radii is not None else self._outer - thickness
        )
        if not np.all(np.isfinite(self._outer) & (0 < self._inner) & (self._inner < self._outer)):
            raise ValueError("各半軸は 0 < 内半径 < 外半径を満たす必要があります")
        self._outer_scale = float(self._outer.min())
        self._inner_scale = float(self._inner.min())
        self._outer_weights = self._outer_scale / self._outer
        self._inner_weights = self._inner_scale / self._inner
        lo, hi = self._center - self._outer, self._center + self._outer
        self._clip = y_min if y_min is not None and y_min > lo[1] else None
        cavity_y = self._center[1]
        if self._clip is not None:
            lo[1] = self._clip
            self._floor = self._clip + (self._outer[1] - self._inner[1])
            top = self._center[1] + self._inner[1]
            if self._floor >= top:
                raise ValueError("クリップ後の殻に内部空洞が残りません")
            if self._floor >= cavity_y:
                cavity_y = (self._floor + top) / 2
        self.bounds = _cell_bounds(lo, hi)
        self.extent = lo, hi
        self._seed = (float(self._center[0]), float(cavity_y), float(self._center[2]))
        self.symmetry_transforms = tuple(
            name for name in _MIRRORS if name != "mirror_y" or self._clip is None
        ) + tuple(
            f"rot90_{axis}"
            for axis, (a, b) in zip(AXES, ((1, 2), (0, 2), (0, 1)), strict=True)
            if (self._clip is None or axis == "y")
            and self._outer[a] == self._outer[b] and self._inner[a] == self._inner[b]
        )

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        outer = np.linalg.norm((points - self._center) * self._outer_weights, axis=1) - self._outer_scale
        if self._clip is not None:
            outer = np.maximum(outer, self._clip - points[:, 1])
        return np.maximum(outer, -self.eval_interior_cavity(points))

    def eval_normal(self, points: np.ndarray) -> np.ndarray:
        delta = points - self._center
        outer = delta * self._outer_weights
        inner = delta * self._inner_weights
        outer_dist = np.linalg.norm(outer, axis=1) - self._outer_scale
        inner_dist = np.linalg.norm(inner, axis=1) - self._inner_scale
        outer *= self._outer_weights
        inner *= self._inner_weights
        if self._clip is not None:
            clip_dist = self._clip - points[:, 1]
            floor_dist = self._floor - points[:, 1]
            outer[clip_dist > outer_dist] = (0, -1, 0)
            inner[floor_dist > inner_dist] = (0, -1, 0)
            outer_dist = np.maximum(outer_dist, clip_dist)
            inner_dist = np.maximum(inner_dist, floor_dist)
        return _unit_vectors(np.where((-inner_dist > outer_dist)[:, None], -inner, outer))

    def protected_interior_points(self) -> tuple[Point, ...]:
        return (self._seed,)

    def cavity_extent(self) -> tuple[np.ndarray, np.ndarray]:
        lo = self._center - self._inner
        if self._clip is not None:
            lo[1] = self._floor
        return lo, self._center + self._inner

    def _positive_extent(self, level: float) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.extent
        pad = level / self._outer_weights
        return lo - pad, hi + pad

    def eval_interior_cavity(self, points: np.ndarray) -> np.ndarray:
        inner = np.linalg.norm((points - self._center) * self._inner_weights, axis=1) - self._inner_scale
        if self._clip is not None:
            inner = np.maximum(inner, self._floor - points[:, 1])
        return inner


class SphereShellField(EllipsoidShellField):
    """等方球殻。下端クリップを指定すると底面付きドームになる。"""

    def __init__(
        self,
        center: Point,
        outer_radius: float,
        thickness: float | None = None,
        *,
        inner_radius: float | None = None,
        y_min: float | None = None,
    ) -> None:
        super().__init__(
            center,
            (outer_radius,) * 3,
            thickness,
            inner_radii=(inner_radius,) * 3 if inner_radius is not None else None,
            y_min=y_min,
        )


class BoxField(GeometryField):
    """連続座標の最小・最大頂点で定義する軸平行直方体。"""

    lipschitz_bound = 1.0
    _offset_uses_signed = True

    def __init__(self, minimum: Point, maximum: Point) -> None:
        lo, hi = np.asarray(minimum, dtype=np.float64), np.asarray(maximum, dtype=np.float64)
        if not np.all(hi > lo):
            raise ValueError("直方体の各軸で最大座標は最小座標より大きい必要があります")
        self.bounds = _cell_bounds(lo, hi)
        self.extent = lo, hi
        self._center = (lo + hi) / 2
        self._half = (hi - lo) / 2
        self.symmetry_transforms = _MIRRORS + tuple(
            f"rot90_{axis}"
            for axis, (a, b) in zip(AXES, ((1, 2), (0, 2), (0, 1)), strict=True)
            if self._half[a] == self._half[b]
        )

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        delta = np.abs(points - self._center) - self._half
        return np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(delta.max(axis=1), 0)

    def eval_normal(self, points: np.ndarray) -> np.ndarray:
        offset = points - self._center
        delta = np.abs(offset) - self._half
        maximum = delta.max(axis=1, keepdims=True)
        gradient = np.where(maximum > 0, np.maximum(delta, 0), delta == maximum)
        return _unit_vectors(gradient * np.sign(offset))


class CylinderField(GeometryField):
    """中心・半径・全高で定義する有限円筒。内半径が正の場合は両端の開いた円筒。"""

    lipschitz_bound = 1.0
    _offset_uses_signed = True

    def __init__(
        self, center: Point, radius: float, height: float, *, axis: str = "y",
        inner_radius: float = 0.0,
    ) -> None:
        if not (0 <= inner_radius < radius and height > 0):
            raise ValueError("円筒は 0 <= 内半径 < 外半径、かつ正の高さが必要です")
        self._axis = AXES.index(axis)
        self._radial_axes = tuple(i for i in range(3) if i != self._axis)
        self._center = np.asarray(center, dtype=np.float64)
        self._radius = radius
        self._inner_radius = inner_radius
        self._half_height = height / 2
        extent = np.full(3, radius, dtype=np.float64)
        extent[self._axis] = self._half_height
        self.bounds = _cell_bounds(self._center - extent, self._center + extent)
        self.extent = self._center - extent, self._center + extent
        self.symmetry_transforms = _MIRRORS + (f"rot90_{axis}",)

    def _radial_and_cap(self, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        radial = np.linalg.norm(delta[:, self._radial_axes], axis=1)
        return radial, np.abs(delta[:, self._axis]) - self._half_height

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        radial, cap = self._radial_and_cap(points - self._center)
        side = radial - self._radius
        if self._inner_radius:
            side = np.maximum(side, self._inner_radius - radial)
        return np.maximum(side, cap)

    def eval_normal(self, points: np.ndarray) -> np.ndarray:
        delta = points - self._center
        radial, cap = self._radial_and_cap(delta)
        side = radial - self._radius
        axis_sign = np.sign(delta[:, self._axis])
        delta[:, self._axis] = 0
        if self._inner_radius:
            inner = self._inner_radius - radial
            delta[inner > side] *= -1
            side = np.maximum(side, inner)
        use_cap = cap > side
        delta[use_cap] = 0
        delta[use_cap, self._axis] = axis_sign[use_cap]
        return _unit_vectors(delta)


class RevolvedField(GeometryField):
    """Y 軸まわりの回転体。

    回転軸には center の X と Z を使う。radii はワールド座標 y_min..y_max に
    等間隔で配置して線形補間する。profile はワールド Y
    座標の配列から半径を返す連続関数で、全区間を覆う max_radius が必要。
    thickness は軸に垂直な方向の殻厚。closed_shell では同じ厚さの端面を設ける。
    離散プロファイルでは各閉鎖空洞に代表点を生成し、cavity_y は対応する空洞の
    代表点を指定する。解析プロファイルでは cavity_y または高さの中点を使う。
    """

    symmetry_transforms = ("mirror_x", "mirror_z", "rot90_y")

    def __init__(
        self,
        center: Point,
        y_min: float,
        y_max: float,
        radii: Sequence[float] | np.ndarray | None = None,
        *,
        profile: Callable[[np.ndarray], np.ndarray] | None = None,
        max_radius: float | None = None,
        thickness: float | None = None,
        closed_shell: bool = False,
        cavity_y: float | None = None,
    ) -> None:
        if not y_min < y_max or (radii is None) == (profile is None):
            raise ValueError("正の高さと、radii または profile の一方が必要です")
        if radii is not None:
            samples = np.array(radii, dtype=np.float64)
            if samples.ndim != 1 or len(samples) < 2 or not np.all(np.isfinite(samples) & (samples >= 0)):
                raise ValueError("radii は有限の非負半径を 2 点以上必要とします")
            heights = np.linspace(y_min, y_max, len(samples))
            self._profile = lambda y: np.interp(y, heights, samples)
            max_radius = float(samples.max())
            slope = float(np.max(np.abs(np.diff(samples) / np.diff(heights))))
            self.lipschitz_bound = math.hypot(1.0, slope)
            if np.array_equal(samples, samples[::-1]):
                self.symmetry_transforms += ("mirror_y",)
        else:
            self._profile = profile
        if max_radius is None or max_radius <= 0 or not math.isfinite(max_radius):
            raise ValueError("回転体の最大半径は有限の正数である必要があります")
        if thickness is not None and not 0 < thickness < max_radius:
            raise ValueError("殻厚は正で最大半径より小さい必要があります")
        x, _, z = center
        self._axis_center = np.array((x, z), dtype=np.float64)
        self._y_min, self._y_max = y_min, y_max
        self._thickness = thickness
        self.is_closed_shell = closed_shell
        self.extent = (
            np.array((x - max_radius, y_min, z - max_radius)),
            np.array((x + max_radius, y_max, z + max_radius)),
        )
        self.bounds = _cell_bounds(*self.extent)
        self._seeds: tuple[Point, ...] = ()
        if closed_shell:
            if thickness is None or y_max - y_min <= 2 * thickness:
                raise ValueError("閉鎖殻には上下の端面と空洞を収める厚さが必要です")
            if radii is None:
                seed_heights = (cavity_y if cavity_y is not None else (y_min + y_max) / 2,)
            else:
                seed_heights = self._sampled_cavities(heights, thickness, cavity_y)
            seeds = tuple((x, y, z) for y in seed_heights)
            if not seeds or not np.all(self.eval_interior_cavity(np.array(seeds)) < 0):
                raise ValueError("cavity_y は閉鎖殻の空洞内に指定してください")
            self._seeds = seeds

    def _sampled_cavities(
        self, heights: np.ndarray, thickness: float, cavity_y: float | None
    ) -> tuple[float, ...]:
        lo, hi = self._y_min + thickness, self._y_max - thickness
        knots = np.unique(np.clip(heights, lo, hi))
        clearance = self._profile(knots) - thickness
        crossing = (clearance[:-1] > 0) != (clearance[1:] > 0)
        left, right = clearance[:-1][crossing], clearance[1:][crossing]
        roots = knots[:-1][crossing] - left * np.diff(knots)[crossing] / (right - left)
        edges = np.unique(np.concatenate(([lo, hi], roots)))
        midpoints = (edges[:-1] + edges[1:]) / 2
        in_cavity = self._profile(midpoints) > thickness
        if cavity_y is not None:
            selected = in_cavity & (edges[:-1] < cavity_y) & (cavity_y < edges[1:])
            if not np.any(selected):
                raise ValueError("cavity_y は閉鎖殻の空洞内に指定してください")
            midpoints[selected] = cavity_y
        return tuple(float(y) for y in midpoints[in_cavity])

    def _radial_delta(self, points: np.ndarray) -> np.ndarray:
        radial = np.linalg.norm(points[:, (0, 2)] - self._axis_center, axis=1)
        return radial - self._profile(np.clip(points[:, 1], self._y_min, self._y_max))

    def _end_distance(self, y: np.ndarray) -> np.ndarray:
        return np.maximum(self._y_min - y, y - self._y_max)

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        delta = self._radial_delta(points)
        ends = self._end_distance(points[:, 1])
        if self._thickness is None:
            return np.maximum(delta, ends)
        inner = delta + self._thickness
        if self.is_closed_shell:
            inner = np.maximum(inner, ends + self._thickness)
        return np.maximum(np.maximum(delta, ends), -inner)

    def protected_interior_points(self) -> tuple[Point, ...]:
        return self._seeds

    def eval_interior_cavity(self, points: np.ndarray) -> np.ndarray | None:
        if not self.is_closed_shell:
            return None
        return np.maximum(
            self._radial_delta(points), self._end_distance(points[:, 1])
        ) + self._thickness


def _extent(field: GeometryField) -> tuple[np.ndarray, np.ndarray] | None:
    if field.extent is not None:
        return field.extent
    if field.bounds is None:
        return None
    return np.array(tuple(field.bounds.min)), np.array(tuple(field.bounds.max)) + 1


def _merge_extents(extents: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray] | None:
    if not extents:
        return None
    return np.minimum.reduce([lo for lo, _ in extents]), np.maximum.reduce([hi for _, hi in extents])


def _disjoint(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> bool:
    return bool(np.any((a[1] < b[0]) | (b[1] < a[0])))


def _contains_box(field: GeometryField, box: tuple[np.ndarray, np.ndarray], depth: int = 6) -> bool:
    """Lipschitz 上界で箱が場の内部に収まることを証明する。"""
    bound = field.lipschitz_bound
    if bound is None:
        return False
    lo, hi = box
    middle = (lo + hi) / 2
    value = field.eval_signed(middle[None, :])[0]
    if value + bound * np.linalg.norm(hi - middle) < 0:
        return True
    if value >= 0 or depth == 0:
        return False
    axis = int(np.argmax(hi - lo))
    a, b = lo.copy(), hi.copy()
    a[axis] = b[axis] = middle[axis]
    return _contains_box(field, (lo, b), depth - 1) and _contains_box(field, (a, hi), depth - 1)


class _BinaryField(GeometryField):
    _minimum = False
    _right_sign = 1

    def __init__(self, left: GeometryField, right: GeometryField, *, role: str | None = None) -> None:
        self.left, self.right, self.role = left, right, role
        a, b = left.lipschitz_bound, right.lipschitz_bound
        self.lipschitz_bound = max(a, b) if a is not None and b is not None else None
        self._cavities: list[GeometryField] = []

    def _set_extent(self, extent: tuple[np.ndarray, np.ndarray] | None) -> None:
        self.extent = extent
        self.bounds = _cell_bounds(*extent) if extent is not None else None
        self.is_closed_shell = bool(self._cavities) and self.bounds is not None

    def _values(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.left.eval_signed(points), self._right_sign * self.right.eval_signed(points)

    def _positive_extent(self, level: float) -> tuple[np.ndarray, np.ndarray] | None:
        left = self.left._positive_extent(level)
        if self._right_sign < 0:
            return left
        right = self.right._positive_extent(level)
        if self._minimum:
            return _merge_extents([box for box in (left, right) if box is not None])
        if left is None or right is None:
            return None
        lo, hi = np.maximum(left[0], right[0]), np.minimum(left[1], right[1])
        return (lo, hi) if np.all(lo <= hi) else None

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        a, b = self._values(points)
        return np.minimum(a, b) if self._minimum else np.maximum(a, b)

    def eval_normal(self, points: np.ndarray) -> np.ndarray:
        a, b = self._values(points)
        use_left = a <= b if self._minimum else a >= b
        normals = np.empty_like(points, dtype=np.float64)
        normals[use_left] = self.left.eval_normal(points[use_left])
        normals[~use_left] = self._right_sign * self.right.eval_normal(points[~use_left])
        return normals

    def material_roles(self, points: np.ndarray, default: str) -> np.ndarray:
        default = self.role or default
        if self._right_sign < 0:
            return self.left.material_roles(points, default)
        left, right = self._values(points)
        use_left = (left <= 0) | (left <= right)
        roles = np.empty(len(points), dtype=object)
        roles[use_left] = self.left.material_roles(points[use_left], default)
        roles[~use_left] = self.right.material_roles(points[~use_left], default)
        return roles

    def protected_interior_points(self) -> tuple[Point, ...]:
        return tuple(point for field in self._cavities for point in field.protected_interior_points())

    def cavity_extent(self) -> tuple[np.ndarray, np.ndarray] | None:
        return _merge_extents([box for f in self._cavities if (box := f.cavity_extent()) is not None])

    def eval_interior_cavity(self, points: np.ndarray) -> np.ndarray | None:
        if self._cavities:
            return np.minimum.reduce([field.eval_interior_cavity(points) for field in self._cavities])
        return None


class UnionField(_BinaryField):
    """2 つの場を和集合にし、重なる材質は左側を優先する。"""

    _minimum = True

    def __init__(self, left: GeometryField, right: GeometryField, *, role: str | None = None) -> None:
        super().__init__(left, right, role=role)
        a, b = _extent(left), _extent(right)
        self._offset_uses_signed = left._offset_uses_signed and right._offset_uses_signed
        self._cavities = [
            field for field, other in ((left, b), (right, a))
            if (box := field.cavity_extent()) is not None and (other is None or _disjoint(box, other))
        ]
        self._set_extent(_merge_extents([box for box in (a, b) if box is not None]))

    def _offset_distance(self, points: np.ndarray, signed: np.ndarray) -> np.ndarray:
        # 共有境界で min の勾配を差分すると、両側の勾配が相殺される。
        distances = []
        for child in (self.left, self.right):
            values = child.eval_signed(points)
            inside = values < 0
            if not child._offset_uses_signed and np.any(inside):
                values = values.copy()
                values[inside] = child._offset_distance(points[inside], values[inside])
            distances.append(values)
        return np.minimum(*distances)


class DifferenceField(_BinaryField):
    """左側から右側を除き、切削面には左側のロールを使う。"""

    _right_sign = -1

    def __init__(self, left: GeometryField, right: GeometryField, *, role: str | None = None) -> None:
        super().__init__(left, right, role=role)
        cut = _extent(right)
        cavity = left.cavity_extent()
        if cavity is not None and (cut is None or _disjoint(cavity, cut)):
            self._cavities.append(left)
        self._set_extent(_extent(left))
        self._cut_seed: Point | None = None
        if cut is not None and _contains_box(left, cut):
            cell = Vec3(*(math.floor(coordinate) for coordinate in (cut[0] + cut[1]) / 2))
            _, occupied = sample_cell_occupancy_mask(right, cell)
            if occupied == len(_CELL_CENTERS):
                self._cut_seed = tuple(coordinate + 0.5 for coordinate in cell)
                self.is_closed_shell = True

    def protected_interior_points(self) -> tuple[Point, ...]:
        seeds = super().protected_interior_points()
        return (*seeds, self._cut_seed) if self._cut_seed is not None else seeds

    def cavity_extent(self) -> tuple[np.ndarray, np.ndarray] | None:
        base = super().cavity_extent()
        cut = _extent(self.right) if self._cut_seed is not None else None
        return _merge_extents([box for box in (base, cut) if box is not None])

    def eval_interior_cavity(self, points: np.ndarray) -> np.ndarray | None:
        base = super().eval_interior_cavity(points)
        if self._cut_seed is None:
            return base
        cut = self.right.eval_signed(points)
        return cut if base is None else np.minimum(base, cut)


class IntersectionField(_BinaryField):
    """両方の場に含まれる領域を返す。空交差の bounds は None。"""

    def __init__(self, left: GeometryField, right: GeometryField, *, role: str | None = None) -> None:
        super().__init__(left, right, role=role)
        a, b = _extent(left), _extent(right)
        if a is None or b is None:
            self._set_extent(None)
            return
        lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
        if np.any(lo >= hi):
            self._set_extent(None)
            return
        self._cavities = [
            field for field, other in ((left, right), (right, left))
            if (box := field.cavity_extent()) is not None and _contains_box(other, box)
        ]
        self._set_extent((lo, hi))


def _ellipse_distance(points: np.ndarray, radii: np.ndarray) -> np.ndarray:
    if np.all(radii[:, 0] == radii[:, 1]):
        return np.linalg.norm(points, axis=1) - radii[:, 0]
    order = np.argsort(-radii, axis=1)
    a, b = np.take_along_axis(radii, order, axis=1).T
    x, y = np.take_along_axis(np.abs(points), order, axis=1).T
    ratio = a / b
    x, y = x / a, y / b
    r = ratio ** 2
    signed = x * x + y * y - 1
    lo = np.maximum(y - 1, -1 + np.finfo(float).eps)
    hi = np.maximum(0, np.hypot(r * x, y) - 1)
    for _ in range(36):
        middle = (lo + hi) / 2
        outside = np.hypot(r * x / (middle + r), y / (middle + 1)) > 1
        lo, hi = np.where(outside, middle, lo), np.where(outside, hi, middle)
    root = (lo + hi) / 2
    near_x, near_y = r * x / (root + r), y / (root + 1)
    axis = y == 0
    axis_x = np.minimum(np.divide(r * x, r - 1, out=np.ones_like(x), where=r > 1), 1)
    near_x[axis] = axis_x[axis]
    near_y[axis] = np.sqrt(1 - axis_x[axis] ** 2)
    return np.where(signed < 0, -1, 1) * np.hypot(a * (near_x - x), b * (near_y - y))


def _cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _polygon_distance(points: np.ndarray, vertices: np.ndarray, scale: np.ndarray) -> np.ndarray:
    winding = np.zeros(len(points), dtype=int)
    squared = np.full(len(points), np.inf)
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0), strict=True):
        start, edge = a * scale, (b - a) * scale
        delta = points - start
        fraction = np.clip(np.sum(delta * edge, axis=1) / np.sum(edge * edge, axis=-1), 0, 1)
        residual = delta - fraction[:, None] * edge
        squared = np.minimum(squared, np.sum(residual * residual, axis=1))
        cross = _cross2(edge, delta)
        if a[1] < b[1]:
            winding += (delta[:, 1] >= 0) & (delta[:, 1] < edge[..., 1]) & (cross > 0)
        elif a[1] > b[1]:
            winding -= (delta[:, 1] < 0) & (delta[:, 1] >= edge[..., 1]) & (cross < 0)
    return np.where(winding != 0, -1, 1) * np.sqrt(squared)


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    if np.any(np.maximum(a, b) < np.minimum(c, d)) or np.any(np.maximum(c, d) < np.minimum(a, b)):
        return False
    return bool(
        _cross2(b - a, c - a) * _cross2(b - a, d - a) <= 0
        and _cross2(d - c, a - c) * _cross2(d - c, b - c) <= 0
    )


def _refine_interior(
    distance: Callable[[np.ndarray], np.ndarray], lower: np.ndarray, upper: np.ndarray,
    *, lipschitz: float | None = 1.0, resolution: float = 1 / 64,
) -> tuple[np.ndarray, float] | None:
    has_volume = np.all(lower < upper, axis=1)
    lower, upper = lower[has_volume], upper[has_volume]
    while len(lower):
        center = (lower + upper) / 2
        values = distance(center)
        i = int(values.argmin())
        if values[i] < 0:
            return center[i], float(values[i])
        half = (upper - lower) / 2
        refine = half.max(axis=1) > resolution
        if lipschitz is not None:
            refine &= values < lipschitz * np.linalg.norm(half, axis=1)
        lower, upper, center, half = lower[refine], upper[refine], center[refine], half[refine]
        rows = np.arange(len(lower))
        axes = half.argmax(axis=1)
        left_end, right_start = upper.copy(), lower.copy()
        left_end[rows, axes] = right_start[rows, axes] = center[rows, axes]
        lower, upper = np.concatenate((lower, right_start)), np.concatenate((left_end, upper))
    return None


class _Profile:
    def __init__(self, spec: Mapping[str, Any]) -> None:
        self.kind = spec["type"]
        self.vertices = None
        if self.kind in ("circle", "regular_polygon"):
            radius = float(spec["radius"])
            self.size = np.array((radius, radius))
        elif self.kind == "ellipse":
            self.size = np.asarray(spec["radii"], dtype=float)
        elif self.kind in ("rect", "arch_profile"):
            self.size = np.array((spec["width"], spec["height"]), dtype=float) / 2
        elif self.kind == "polygon":
            self.vertices = np.asarray(spec["vertices"], dtype=float)
            if self.vertices.ndim != 2 or self.vertices.shape[1] != 2 or len(self.vertices) < 3:
                raise ValueError("polygon には 3 点以上の 2D 頂点が必要です")
            self.size = np.max(np.abs(self.vertices), axis=0)
        else:
            raise ValueError(f"未知の断面です: {self.kind}")
        if self.size.shape != (2,) or not np.all(np.isfinite(self.size) & (self.size > 0)):
            raise ValueError("断面の寸法は有限の正数が必要です")
        if self.kind == "regular_polygon":
            sides = spec["sides"]
            if type(sides) is not int or sides < 3:
                raise ValueError("regular_polygon の sides は 3 以上の整数が必要です")
            angles = np.arange(sides) * (2 * np.pi / sides)
            self.vertices = self.size * np.column_stack((np.cos(angles), np.sin(angles)))
        elif self.kind == "polygon":
            self._validate_polygon()
        elif self.kind == "arch_profile":
            self.rise = float(spec.get("rise", self.size[1]))
            if not 0 < self.rise <= 2 * self.size[1]:
                raise ValueError("arch_profile の rise は正で height 以下が必要です")
        self.minimum, self.maximum = (
            (-self.size, self.size) if self.vertices is None
            else (self.vertices.min(axis=0), self.vertices.max(axis=0))
        )

    def _validate_polygon(self) -> None:
        vertices = self.vertices
        n = len(vertices)
        if len(set(map(tuple, vertices))) != n:
            raise ValueError("polygon に重複した頂点があります")
        for i in range(n):
            a, b = vertices[i], vertices[(i + 1) % n]
            previous = vertices[i - 1] - a
            if _cross2(previous, b - a) == 0 and previous @ (b - a) > 0:
                raise ValueError("polygon に重なる辺があります")
            for j in range(i + 2, n - (i == 0)):
                c, d = vertices[j], vertices[(j + 1) % n]
                if _segments_intersect(a, b, c, d):
                    raise ValueError("polygon の辺が自己交差しています")
        if np.sum(_cross2(vertices, np.roll(vertices, -1, axis=0))) == 0:
            raise ValueError("polygon の面積が 0 です")

    def signed(self, points: np.ndarray, scale: np.ndarray) -> np.ndarray:
        size = self.size * scale
        if self.vertices is not None:
            return _polygon_distance(points, self.vertices, scale)
        if self.kind in ("circle", "ellipse"):
            return _ellipse_distance(points, size)
        if self.kind == "rect":
            delta = np.abs(points) - size
            return np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(delta.max(axis=1), 0)
        x, y = points.T
        half_width, half_height = size.T
        rise = self.rise * scale[:, 1]
        spring = half_height - rise
        arch = _ellipse_distance(np.column_stack((x, np.maximum(y - spring, 0))),
                                 np.column_stack((half_width, rise)))
        side = np.hypot(np.abs(x) - half_width, y - np.clip(y, -half_height, spring))
        bottom = np.hypot(np.maximum(np.abs(x) - half_width, 0), y + half_height)
        distance = np.minimum(np.where(y >= spring, np.abs(arch), side), bottom)
        return np.where((arch < 0) & (y > -half_height), -distance, distance)


class LoftField(GeometryField):
    """直線軸に沿って断面・倍率・ねじれ（度）・断面内オフセットを補間する。

    キーの t は 0 から 1 までの厳密な昇順。断面は (u, v) 原点基準で、
    up は v 軸の基準方向。殻厚は断面内と軸方向端面にセル単位で適用する。

    stepped_twist=True は両端の Y が整数の鉛直柱（多角形・矩形・円）に適用する。キーは両端の
    2 点とし、断面・倍率・オフセットは共通とする。外周の移動量が 1 段につき
    0.75 ブロック以下になることを目安に、高さに収まる整数区画へ配分する。
    始端区画と終端区画には各キーの角度を使い、高さ 1 では始端の角度を使う。
    円などの回転対称な断面では基礎形状だけでねじれを表現できない。
    その場合の表面装飾による表現はマイルストーン 3 で扱う。
    """

    def __init__(
        self, start: Point, end: Point, keyframes: Sequence[Mapping[str, Any]], *,
        interpolation: str = "linear", up: Point | None = None,
        shell_thickness: float | None = None, closed_ends: bool = True, stepped_twist: bool = False,
    ) -> None:
        try:
            self._initialize(start, end, keyframes, interpolation, up, shell_thickness, closed_ends, stepped_twist)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise WorldForgeError(f"loft の入力が不正です: {exc}") from exc

    def _initialize(
        self, start: Point, end: Point, keyframes: Sequence[Mapping[str, Any]],
        interpolation: str, up: Point | None, thickness: float | None, closed_ends: bool, stepped_twist: bool,
    ) -> None:
        if len(keyframes) < 2:
            raise ValueError("キーフレームは 2 点以上が必要です")
        self._ts = np.array([frame["t"] for frame in keyframes], dtype=float)
        if self._ts[0] != 0 or self._ts[-1] != 1 or not np.all(np.diff(self._ts) > 0):
            raise ValueError("キーフレームの t は 0 から 1 まで厳密な昇順が必要です")
        self._profiles = [_Profile(frame["profile"]) for frame in keyframes]
        if any(len(frame.get("scale", (1, 1))) != 2 or len(frame.get("offset", (0, 0))) != 2
               for frame in keyframes):
            raise ValueError("scale と offset はそれぞれ 2 要素が必要です")
        self._values = np.array([
            (*frame.get("scale", (1, 1)), frame.get("twist_deg", 0), *frame.get("offset", (0, 0)))
            for frame in keyframes
        ], dtype=float)
        if (self._values.shape != (len(keyframes), 5) or not np.all(np.isfinite(self._values))
            or np.any(self._values[:, :2] <= 0)):
            raise ValueError("scale は正の 2 要素、offset は 2 要素、twist_deg は有限数が必要です")
        if interpolation not in ("linear", "cubic"):
            raise ValueError("interpolation は linear または cubic が必要です")
        self._curve = PchipInterpolator(self._ts, self._values, axis=0) if interpolation == "cubic" else None
        ends = np.array((start, end), dtype=float)
        if ends.shape != (2, 3) or not np.all(np.isfinite(ends)):
            raise ValueError("start と end は有限の 3D 座標が必要です")
        self._start, finish = ends
        axis = finish - self._start
        self._length = float(np.linalg.norm(axis))
        if not 0 < self._length < math.inf:
            raise ValueError("軸の長さは有限の正数が必要です")
        self._axis = axis / self._length
        reference = np.eye(3)[2 if abs(self._axis[1]) > 0.9 else 1] if up is None else np.asarray(up, dtype=float)
        right = np.cross(self._axis, reference)
        norm = np.linalg.norm(right)
        if reference.shape != (3,) or not 0 < norm < math.inf:
            raise ValueError("up は軸と平行でない有限の 3D ベクトルが必要です")
        self._u = right / norm
        self._v = np.cross(self._u, self._axis)
        radii = [np.linalg.norm(profile.size) for profile in self._profiles]
        scales = self._values[:, :2].max(axis=1)
        radius = max(max(radii[i:i + 2]) * max(scales[i:i + 2]) for i in range(len(radii) - 1))
        self._twist_layers = None
        if stepped_twist:
            if axis[0] != 0 or axis[2] != 0 or np.any(ends[:, 1] != np.floor(ends[:, 1])):
                raise ValueError("stepped_twist には両端の Y が整数の鉛直軸が必要です")
            profile = self._profiles[0]
            other = self._profiles[1]
            if (len(keyframes) != 2 or (profile.vertices is None and profile.kind not in ("rect", "circle"))
                or profile.kind != other.kind or not np.array_equal(profile.size, other.size)
                or not np.array_equal(profile.vertices, other.vertices)
                or not np.array_equal(self._values[0, [0, 1, 3, 4]], self._values[1, [0, 1, 3, 4]])):
                raise ValueError("stepped_twist には同じ断面・倍率・オフセットの両端キーが必要です")
            scale = self._values[0, :2]
            if profile.vertices is not None:
                radius = float(np.linalg.norm(profile.vertices * scale, axis=1).max())
            elif profile.kind == "rect":
                radius = float(np.linalg.norm(profile.size * scale))
            else:
                radius = float(np.max(profile.size * scale))
            first, last = map(math.radians, self._values[:, 2])
            intervals = math.ceil(min(self._length - 1, radius * abs(last - first) / 0.75))
            self._twist_layers = intervals + 1
        offset = self._values[:, 3:]
        u_shifts, v_shifts = offset[:, :1] * self._u, offset[:, 1:] * self._v
        extent = radius * np.hypot(self._u, self._v)
        self.extent = (
            ends.min(axis=0) + u_shifts.min(axis=0) + v_shifts.min(axis=0) - extent,
            ends.max(axis=0) + u_shifts.max(axis=0) + v_shifts.max(axis=0) + extent,
        )
        self.bounds = _cell_bounds(*self.extent)
        self._thickness = thickness
        self.is_closed_shell = thickness is not None and closed_ends
        self._seeds: tuple[Point, ...] = ()
        if thickness is not None:
            if not math.isfinite(thickness) or thickness <= 0 or (closed_ends and 2 * thickness >= self._length):
                raise ValueError("shell_thickness は有限の正数で、閉鎖端面の間に空洞が必要です")
            self._seeds = self._cavity_seeds()
            if not self._seeds:
                raise ValueError("shell_thickness を適用すると内部空洞が残りません")

    def _parameters(self, t: np.ndarray, height: np.ndarray) -> np.ndarray:
        if self._twist_layers is not None:
            y = np.clip(np.floor(height), 0, self._length - 1)
            layer = np.floor(y * self._twist_layers / self._length)
            weight = layer / max(self._twist_layers - 1, 1)
            params = np.repeat(self._values[:1], len(t), axis=0)
            params[:, 2] = (1 - weight) * self._values[0, 2] + weight * self._values[1, 2]
            return params
        if self._curve is not None:
            return self._curve(t)
        return np.column_stack([np.interp(t, self._ts, column) for column in self._values.T])

    def _cavity_seeds(self) -> tuple[Point, ...]:
        knots = self._ts * self._length
        if self.is_closed_shell:
            knots = np.unique(np.clip(knots, self._thickness, self._length - self._thickness))
        heights = np.unique(np.concatenate([np.linspace(a, b, 9) for a, b in zip(knots, knots[1:])]))
        u, v = np.meshgrid(np.linspace(0, 1, 25), np.linspace(0, 1, 25))
        grid = np.column_stack((u.ravel(), v.ravel()))
        t = heights / self._length
        intervals = np.clip(np.searchsorted(self._ts, t, side="right") - 1, 0, len(self._ts) - 2)
        seeds = []
        best = 0.0
        for height, i, params in zip(heights, intervals, self._parameters(t, heights), strict=True):
            profiles = self._profiles[i:i + 2]
            lower = np.array([profile.minimum for profile in profiles]) * params[:2]
            upper = np.array([profile.maximum for profile in profiles]) * params[:2]
            local = np.concatenate([lo + grid * (hi - lo) for lo, hi in zip(lower, upper, strict=True)])
            angle = math.radians(params[2])
            c, s = math.cos(angle), math.sin(angle)

            def to_world(section: np.ndarray) -> np.ndarray:
                x, y = section.T
                return (
                    self._start + height * self._axis
                    + (x * c - y * s + params[3])[:, None] * self._u
                    + (x * s + y * c + params[4])[:, None] * self._v
                )

            points = to_world(local)
            inner = self._inner_distance(points)
            i = int(inner.argmin())
            point, value = points[i], inner[i]
            if value >= 0 and (not self.is_closed_shell or self._thickness < height < self._length - self._thickness):
                refined = _refine_interior(
                    lambda section: self._inner_distance(to_world(section)),
                    lower + self._thickness, upper - self._thickness,
                )
                if refined is not None:
                    local_point, value = refined
                    point = to_world(local_point[None, :])[0]
            if value < best:
                best = value
                seed = tuple(point)
            elif value >= 0 and best < 0:
                seeds.append(seed)
                best = 0.0
        if best < 0:
            seeds.append(seed)
        return tuple(seeds)

    def _distances(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        delta = points - self._start
        height = np.sum(delta * self._axis, axis=1)
        t = np.clip(height / self._length, 0, 1)
        params = self._parameters(t, height)
        x = np.sum(delta * self._u, axis=1) - params[:, 3]
        y = np.sum(delta * self._v, axis=1) - params[:, 4]
        angle = np.deg2rad(params[:, 2])
        cos, sin = np.cos(angle), np.sin(angle)
        local = np.column_stack((x * cos + y * sin, y * cos - x * sin))
        ends = np.maximum(-height, height - self._length)
        if self._twist_layers is not None:
            return self._profiles[0].signed(local, params[:, :2]), ends
        intervals = np.clip(np.searchsorted(self._ts, t, side="right") - 1, 0, len(self._ts) - 2)
        side = np.empty(len(points))
        for i in np.unique(intervals):
            active = intervals == i
            weight = (t[active] - self._ts[i]) / (self._ts[i + 1] - self._ts[i])
            if self._curve is not None:
                weight = weight ** 2 * (3 - 2 * weight)
            sample, scale = local[active], params[active, :2]
            a = self._profiles[i].signed(sample, scale)
            b = self._profiles[i + 1].signed(sample, scale)
            side[active] = a + weight * (b - a)
        return side, ends

    def _inner_distance(self, points: np.ndarray) -> np.ndarray:
        side, ends = self._distances(points)
        return (np.maximum(side, ends) if self.is_closed_shell else side) + self._thickness

    def _offset_distance(self, points: np.ndarray, signed: np.ndarray) -> np.ndarray:
        if self._thickness is not None:
            return super()._offset_distance(points, signed)
        side, ends = self._distances(points)
        differences = _centered_difference(lambda sample: self._distances(sample)[0], points)
        return np.maximum(_normal_distance(side, differences), ends)

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        side, ends = self._distances(points)
        outer = np.maximum(side, ends)
        if self._thickness is None:
            return outer
        inner = (outer if self.is_closed_shell else side) + self._thickness
        return np.maximum(outer, -inner)

    def protected_interior_points(self) -> tuple[Point, ...]:
        return self._seeds if self.is_closed_shell else ()

    def eval_interior_cavity(self, points: np.ndarray) -> np.ndarray | None:
        return self._inner_distance(points) if self.is_closed_shell else None


class TransformedField(GeometryField):
    """直交変換を逆写像して連続場、ロール、保護空洞を評価する。"""

    def __init__(self, field: GeometryField, matrix: np.ndarray, origin: Point) -> None:
        self._field, self._matrix, self._origin = field, matrix, np.asarray(origin)
        self.extent = self._move_extent(_extent(field))
        self.bounds = _cell_bounds(*self.extent) if self.extent is not None else None
        self.lipschitz_bound = field.lipschitz_bound
        self._offset_uses_signed = field._offset_uses_signed
        self.is_closed_shell = field.is_closed_shell
        transforms = []
        for name in field.symmetry_transforms:
            kind, separator, axis = name.partition("_")
            if axis in AXES:
                direction = np.abs(matrix[:, AXES.index(axis)])
                i = int(direction.argmax())
                if np.allclose(direction, np.eye(3)[i], atol=1e-12, rtol=0):
                    transforms.append(kind + separator + AXES[i])
        self.symmetry_transforms = tuple(transforms)

    def _move_extent(
        self, box: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if box is None:
            return None
        lo, hi = box
        center = (lo + hi) / 2 @ self._matrix.T + self._origin
        radius = (hi - lo) / 2 @ np.abs(self._matrix.T)
        return center - radius, center + radius

    def _local(self, points: np.ndarray) -> np.ndarray:
        return (points - self._origin) @ self._matrix

    def _positive_extent(self, level: float) -> tuple[np.ndarray, np.ndarray] | None:
        return self._move_extent(self._field._positive_extent(level))

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        return self._field.eval_signed(self._local(points))

    def _offset_distance(self, points: np.ndarray, signed: np.ndarray) -> np.ndarray:
        return self._field._offset_distance(self._local(points), signed)

    def eval_normal(self, points: np.ndarray) -> np.ndarray:
        return self._field.eval_normal(self._local(points)) @ self._matrix.T

    def material_roles(self, points: np.ndarray, default: str) -> np.ndarray:
        return self._field.material_roles(self._local(points), self.role or default)

    def protected_interior_points(self) -> tuple[Point, ...]:
        return tuple(tuple(np.asarray(point) @ self._matrix.T + self._origin)
                     for point in self._field.protected_interior_points())

    def cavity_extent(self) -> tuple[np.ndarray, np.ndarray] | None:
        return self._move_extent(self._field.cavity_extent())

    def eval_interior_cavity(self, points: np.ndarray) -> np.ndarray | None:
        return self._field.eval_interior_cavity(self._local(points))


class TransformField(TransformedField):
    """度数の yaw (Y)、pitch (X)、roll (Z)、または軸角で子を剛体変換する。

    Euler 角は roll、pitch、yaw の順に適用する。translation は回転前の座標系で指定する。
    """

    def __init__(
        self, child: GeometryField, *, yaw: float = 0, pitch: float = 0, roll: float = 0,
        axis: Point | None = None, angle_deg: float | None = None,
        matrix: Sequence[Sequence[float]] | None = None, pivot: Point = (0, 0, 0),
        translation: Point = (0, 0, 0),
    ) -> None:
        center, shift = np.asarray(pivot, dtype=float), np.asarray(translation, dtype=float)
        if center.shape != (3,) or shift.shape != (3,) or not np.isfinite([center, shift]).all():
            raise WorldForgeError("transform の pivot と translation は有限の 3D 座標が必要です")
        axis_angle = axis is not None or angle_deg is not None
        if sum((matrix is not None, axis_angle, bool(yaw or pitch or roll))) > 1:
            raise WorldForgeError("transform の回転は Euler 角、軸角、行列のいずれかで指定してください")
        if matrix is not None:
            rotation = np.asarray(matrix, dtype=float)
            if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-10, rtol=0)
                or not math.isclose(float(np.linalg.det(rotation)), 1, abs_tol=1e-10)):
                raise WorldForgeError("transform の matrix は 3×3 の回転行列が必要です")
        elif axis_angle:
            direction = np.asarray(axis, dtype=float)
            length = np.linalg.norm(direction)
            if (direction.shape != (3,) or not 0 < length < math.inf
                or angle_deg is None or not math.isfinite(angle_deg)):
                raise WorldForgeError("transform の axis と angle_deg が不正です")
            rotation = Rotation.from_rotvec(direction / length * math.radians(angle_deg)).as_matrix()
        else:
            if not np.isfinite([yaw, pitch, roll]).all():
                raise WorldForgeError("transform の回転角は有限数が必要です")
            rotation = Rotation.from_euler("YXZ", [yaw, pitch, roll], degrees=True).as_matrix()
        rotation = rotation.round(15)
        super().__init__(child, rotation, tuple(center + rotation @ (shift - center)))


class Polygon2DOffsetField(GeometryField):
    """輪郭と穴の符号付き距離を offset だけ移動し、center から両側へ押し出す。

    頂点は押出軸を除いた座標軸順の相対座標。正の offset は占有領域を広げる。
    """

    lipschitz_bound = 1.0

    def __init__(
        self, vertices: Sequence[Sequence[float]], height: float, *, offset: float = 0,
        holes: Sequence[Sequence[Sequence[float]]] = (), axis: str = "y",
        center: Point = (0, 0, 0),
    ) -> None:
        try:
            self._rings = []
            self._center = np.asarray(center, dtype=float)
            self._axis = AXES.index(axis)
            self._plane = tuple(i for i in range(3) if i != self._axis)
            if (self._center.shape != (3,) or not np.isfinite(self._center).all()
                or not math.isfinite(offset) or not 0 < height < math.inf):
                raise ValueError("center、offset と正の height に有限数が必要です")
            self._offset, self._half = offset, height / 2
            self._offset_uses_signed = offset == 0
            for ring in (vertices, *holes):
                points = np.asarray(ring, dtype=float)
                if len(points) > 3 and np.array_equal(points[0], points[-1]):
                    points = points[:-1]
                points = _Profile({"type": "polygon", "vertices": points}).vertices
                self._rings.append(points)
            outer, *inner = self._rings
            for i, ring in enumerate(inner):
                if _polygon_distance(ring[:1], outer, np.ones(2))[0] >= 0:
                    raise ValueError("穴は外周の内部に必要です")
                for other in (outer, *inner[:i]):
                    if any(
                        _segments_intersect(a, b, c, d)
                        for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=True)
                        for c, d in zip(other, np.roll(other, -1, axis=0), strict=True)
                    ):
                        raise ValueError("外周または穴の辺が交差しています")
                    if other is not outer and (
                        _polygon_distance(ring[:1], other, np.ones(2))[0] < 0
                        or _polygon_distance(other[:1], ring, np.ones(2))[0] < 0
                    ):
                        raise ValueError("穴の内部が重なっています")
            lo, hi = outer.min(axis=0) - offset, outer.max(axis=0) + offset
            if np.any(lo >= hi) or (offset < 0 and not self._erosion_survives(lo, hi)):
                raise ValueError("offset により輪郭の占有領域が消滅しました")
        except (TypeError, ValueError, OverflowError) as exc:
            raise WorldForgeError(f"polygon_offset の入力が不正です: {exc}") from exc
        self.extent = self._center - self._half, self._center + self._half
        self.extent[0][list(self._plane)] = self._center[list(self._plane)] + lo
        self.extent[1][list(self._plane)] = self._center[list(self._plane)] + hi
        self.bounds = _cell_bounds(*self.extent)

    def _section(self, points: np.ndarray) -> np.ndarray:
        outer, *holes = self._rings
        signed = _polygon_distance(points, outer, np.ones(2))
        for hole in holes:
            signed = np.maximum(signed, -_polygon_distance(points, hole, np.ones(2)))
        return signed - self._offset

    def _erosion_survives(self, lo: np.ndarray, hi: np.ndarray) -> bool:
        if self._section(((lo + hi) / 2)[None, :])[0] < 0:
            return True
        # 浸食境界は辺に平行な線分と頂点を中心とする円弧からなる。
        # 交点で切った各区間の占有側を調べ、細い島と幅ゼロの残骸を区別する。
        radius = -self._offset
        vertices = np.concatenate(self._rings)
        edges = np.concatenate([np.roll(ring, -1, axis=0) - ring for ring in self._rings])
        lengths = np.linalg.norm(edges, axis=1)
        direction = edges / lengths[:, None]
        normals = np.column_stack((-direction[:, 1], direction[:, 0]))
        starts = np.concatenate((vertices + radius * normals, vertices - radius * normals))
        directions = np.tile(direction, (2, 1))
        normals = np.concatenate((normals, -normals))

        def has_material(points: np.ndarray, inward: np.ndarray) -> bool:
            tolerance = np.spacing(max(radius, float(np.max(np.abs(vertices))))) * 16
            active = np.abs(self._section(points)) <= tolerance
            points, inward = points[active], inward[active]
            step = radius / 16
            while len(points) and step > tolerance:
                if np.any(self._section(points + step * inward) < -tolerance):
                    return True
                step /= 16
            return False

        for start, tangent, normal, length in zip(starts, directions, normals, np.tile(lengths, 2), strict=True):
            cross = _cross2(tangent, directions)
            active = cross != 0
            line_hits = _cross2(starts[active] - start, directions[active]) / cross[active]
            delta = vertices - start
            projected, height = delta @ tangent, _cross2(tangent, delta)
            active = np.abs(height) <= radius
            gap = np.sqrt(np.maximum(radius ** 2 - height[active] ** 2, 0))
            cuts = np.unique(np.clip(np.r_[0, length, line_hits, projected[active] - gap, projected[active] + gap],
                                     0, length))
            mid = (cuts[:-1] + cuts[1:]) / 2
            points = start + mid[:, None] * tangent
            if has_material(points, np.broadcast_to(normal, points.shape)):
                return True
        for center in vertices:
            delta = vertices - center
            distance = np.linalg.norm(delta, axis=1)
            active = (distance > 0) & (distance <= 2 * radius)
            angles = np.arctan2(delta[active, 1], delta[active, 0])
            spread = np.arccos(np.clip(distance[active] / (2 * radius), 0, 1))
            height = np.sum((starts - center) * normals, axis=1)
            active = np.abs(height) <= radius
            angles_line = np.arctan2(normals[active, 1], normals[active, 0])
            spread_line = np.arccos(np.clip(height[active] / radius, -1, 1))
            cuts = np.unique(np.r_[0, 2 * np.pi, np.mod(
                np.r_[angles - spread, angles + spread, angles_line - spread_line, angles_line + spread_line],
                2 * np.pi,
            )])
            mid = (cuts[:-1] + cuts[1:]) / 2
            radial = np.column_stack((np.cos(mid), np.sin(mid)))
            if has_material(center + radius * radial, radial):
                return True
        return False

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        delta = points - self._center
        side = self._section(delta[:, self._plane])
        cap = np.abs(delta[:, self._axis]) - self._half
        return np.hypot(np.maximum(side, 0), np.maximum(cap, 0)) + np.minimum(np.maximum(side, cap), 0)


class OffsetShellField(GeometryField):
    """子の内側に殻を作り、適応細分化で検出した空洞ごとに代表点を保持する。

    内部距離が厳密でない場は勾配ノルムで距離を一次補正する。
    """

    def __init__(self, child: GeometryField, thickness: float) -> None:
        if not 0 < thickness < math.inf:
            raise WorldForgeError("offset_shell の thickness は有限の正数が必要です")
        self._child, self._thickness = child, thickness
        self.extent, self.bounds = _extent(child), child.bounds
        if child._offset_uses_signed:
            self.lipschitz_bound = child.lipschitz_bound
        self.symmetry_transforms = child.symmetry_transforms
        seeds, regions = [], []
        for field in self._search_fields(child):
            box = _extent(field)
            if box is None:
                continue
            lo, hi = box
            if self.lipschitz_bound:
                inset = thickness / self.lipschitz_bound
                lo, hi = lo + inset, hi - inset
            if np.all(lo < hi):
                found = self._find_seeds(field, lo, hi)
                if found:
                    seeds.extend(found)
                    regions.append((lo, hi))
        self._seeds = tuple(seeds)
        self._cavity_bounds = _merge_extents(regions)
        self.is_closed_shell = bool(self._seeds)

    @staticmethod
    def _search_fields(field: GeometryField) -> Sequence[GeometryField]:
        if type(field) is UnionField:
            left, right = _extent(field.left), _extent(field.right)
            if left is not None and right is not None and _disjoint(left, right):
                return (*OffsetShellField._search_fields(field.left), *OffsetShellField._search_fields(field.right))
        return (field,)

    def _inner(
        self, points: np.ndarray, field: GeometryField, signed: np.ndarray,
    ) -> np.ndarray:
        inner = signed + self._thickness
        if not field._offset_uses_signed:
            inside = signed < 0
            if np.any(inside):
                inner[inside] = field._offset_distance(points[inside], signed[inside]) + self._thickness
        return inner

    def _positive_extent(self, level: float) -> tuple[np.ndarray, np.ndarray] | None:
        return self._child._positive_extent(level)

    def _find_seeds(self, field: GeometryField, lo: np.ndarray, hi: np.ndarray) -> tuple[Point, ...]:
        if type(field) in (BoxField, SphereField):
            center = ((lo + hi) / 2)[None, :]
            return (tuple(center[0]),) if field.eval_signed(center)[0] < -self._thickness else ()
        bound = field.lipschitz_bound
        if bound is None:
            return self._sample_cavities(field, lo, hi)
        uses_signed = field._offset_uses_signed
        size = hi - lo
        resolution = 1 / (32 if uses_signed else 4)
        indices = np.zeros((1, 3), dtype=int)
        divisions = [(1, 1, 1)]
        leaves: list[tuple[int, int, int, int]] = []
        samples, distances = [], []
        while len(indices):
            centers = lo + (indices + 0.5) * size
            signed = field.eval_signed(centers)
            reach = bound * np.linalg.norm(size) / 2
            interior = signed + reach < -self._thickness * max(1, bound)
            exterior = signed - reach >= (-self._thickness if uses_signed else 0)
            last = size.max() <= resolution
            selected = ~exterior if last else interior
            if np.any(selected):
                centers = centers[selected]
                inner = self._inner(centers, field, signed[selected])
                inside = inner < 0
                leaves.extend((len(divisions) - 1, *idx) for idx in indices[selected][inside].tolist())
                samples.append(centers[inside])
                distances.append(inner[inside])
            if last:
                break
            factors = (size > resolution).astype(int) + 1
            offsets = np.array(list(product(*(range(factor) for factor in factors))))
            indices = (indices[~(interior | exterior), None, :] * factors + offsets).reshape(-1, 3)
            size /= factors
            divisions.append(tuple(count * int(factor) for count, factor in zip(divisions[-1], factors)))
        if not leaves:
            return ()
        components = self._cavity_components(leaves, divisions)
        points, inner = np.concatenate(samples), np.concatenate(distances)
        best = {}
        for i, component in enumerate(components):
            if component not in best or inner[i] < inner[best[component]]:
                best[component] = i
        return tuple(tuple(points[i]) for i in best.values())

    def _sample_cavities(self, field: GeometryField, lo: np.ndarray, hi: np.ndarray) -> tuple[Point, ...]:
        # 上界なしでは枝刈りできないため、格子の評価点と差分用の配列を分割する。
        shape = tuple(np.ceil(4 * (hi - lo)).astype(int))
        step = (hi - lo) / shape
        inner = np.empty(math.prod(shape))
        for start in range(0, len(inner), 16384):
            end = min(start + 16384, len(inner))
            indices = np.column_stack(np.unravel_index(np.arange(start, end), shape))
            points = lo + (indices + 0.5) * step
            inner[start:end] = self._inner(points, field, field.eval_signed(points))
        inner = inner.reshape(shape)
        components, count = label(inner < 0)
        if not count:
            return ()
        positions = minimum_position(inner, components, np.arange(1, count + 1))
        return tuple(tuple(lo + (np.array(index) + 0.5) * step) for index in positions)

    @staticmethod
    def _cavity_components(
        leaves: Sequence[tuple[int, int, int, int]], divisions: Sequence[tuple[int, int, int]],
    ) -> np.ndarray:
        # 細分化の深さが異なる葉も、面を共有する隣接箱として連結する。
        positions = {key: i for i, key in enumerate(leaves)}
        rows, cols = [], []
        for i, (depth, x, y, z) in enumerate(leaves):
            for axis in range(3):
                for step in (-1, 1):
                    neighbor = [x, y, z]
                    neighbor[axis] += step
                    if not 0 <= neighbor[axis] < divisions[depth][axis]:
                        continue
                    a, b, c = neighbor
                    for level in range(depth, -1, -1):
                        j = positions.get((level, a, b, c))
                        if j is not None:
                            rows.append(i)
                            cols.append(j)
                            break
                        if level:
                            nx, ny, nz = divisions[level]
                            px, py, pz = divisions[level - 1]
                            a, b, c = a * px // nx, b * py // ny, c * pz // nz
        adjacency = coo_array((np.ones(len(rows), dtype=bool), (rows, cols)),
                              shape=(len(leaves), len(leaves))).tocsr()
        return connected_components(adjacency, directed=False)[1]

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        outer = self._child.eval_signed(points)
        return np.maximum(outer, -self._inner(points, self._child, outer))

    def material_roles(self, points: np.ndarray, default: str) -> np.ndarray:
        return self._child.material_roles(points, self.role or default)

    def protected_interior_points(self) -> tuple[Point, ...]:
        return self._seeds

    def cavity_extent(self) -> tuple[np.ndarray, np.ndarray] | None:
        return self._cavity_bounds

    def eval_interior_cavity(self, points: np.ndarray) -> np.ndarray | None:
        if not self.is_closed_shell:
            return None
        return self._inner(points, self._child, self._child.eval_signed(points))


class SmoothUnionField(UnionField):
    """幅 k の多項式で和集合の接合部を丸める。"""

    _reach = 0.25

    def __init__(self, left: GeometryField, right: GeometryField, k: float, *, role: str | None = None) -> None:
        if not 0 < k < math.inf:
            raise WorldForgeError("接合の k は有限の正数が必要です")
        self.k = k
        super().__init__(left, right, role=role)
        self._offset_uses_signed = False
        self._cavities = [
            field for field in self._cavities
            if (other := (right if field is left else left)._positive_extent(k)) is None
            or _disjoint(field.cavity_extent(), other)
        ]
        self._set_extent(self._positive_extent(0))

    def _positive_extent(self, level: float) -> tuple[np.ndarray, np.ndarray] | None:
        # 接合で符号が変わる点は、少なくとも片方の場の正の等値面内にある。
        return super()._positive_extent(level + self._reach * self.k)

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        a, b = self._values(points)
        weight = np.maximum(1 - np.abs(a - b) / self.k, 0)
        return np.minimum(a, b) - 0.25 * self.k * weight ** 2

    eval_normal = GeometryField.eval_normal
    _offset_distance = GeometryField._offset_distance


class ChamferUnionField(SmoothUnionField):
    """幅 k の斜面で和集合の接合部を面取りする。"""

    _reach = 0.5

    def __init__(self, left: GeometryField, right: GeometryField, k: float, *, role: str | None = None) -> None:
        super().__init__(left, right, k, role=role)
        if self.lipschitz_bound is not None:
            self.lipschitz_bound *= math.sqrt(2)

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        a, b = self._values(points)
        return np.minimum(np.minimum(a, b), (a + b - self.k) / math.sqrt(2))


def _rounded_polyline(points: np.ndarray, closed: bool, radius: float) -> np.ndarray:
    if radius == 0:
        return np.vstack((points, points[0])) if closed else points
    rounded = []
    for i, point in enumerate(points):
        if not closed and i in (0, len(points) - 1):
            rounded.append(point[None, :])
            continue
        before, after = points[i - 1] - point, points[(i + 1) % len(points)] - point
        a, b = np.linalg.norm(before), np.linalg.norm(after)
        before, after = before / a, after / b
        angle = math.acos(np.clip(before @ after, -1, 1))
        if angle > math.pi - 1e-7:
            rounded.append(point[None, :])
            continue
        if angle < 1e-7:
            raise ValueError("fillet_radius を適用する角で経路が逆向きに重なっています")
        tangent = min(radius / math.tan(angle / 2), 0.49 * min(a, b))
        start, end = point + tangent * before, point + tangent * after
        center = point + tangent * (before + after) / (1 + before @ after)
        turn = math.pi - angle
        normal = np.cross(-before, after)
        normal /= np.linalg.norm(normal)
        angles = np.linspace(0, turn, math.ceil(turn / (math.pi / 60)) + 1)
        arc = center + Rotation.from_rotvec(angles[:, None] * normal).apply(start - center)
        arc[-1] = end
        rounded.append(arc)
    result = np.concatenate(rounded)
    return np.vstack((result, result[0])) if closed else result


def _sample_sweep_path(path: Mapping[str, Any], closed: bool) -> np.ndarray:
    kind = path["type"]
    if kind in ("arc", "helix"):
        center = np.asarray(path["center"], dtype=float)
        axis = np.array(path.get("axis", (0, 1, 0)), dtype=float)
        start = float(path.get("start_angle_deg", 0))
        angle = float(path.get("sweep_angle_deg", 360))
        radius, pitch = float(path["radius"]), float(path.get("pitch", 0))
        if (axis.shape != (3,) or center.shape != (3,) or not np.isfinite([axis, center]).all()
            or not np.isfinite([start, angle, radius, pitch]).all()
            or not 0 < np.linalg.norm(axis) < math.inf or radius <= 0 or angle == 0):
            raise ValueError("円弧と螺旋には有限の軸、中心、角度、高さと正の半径が必要です")
        if closed and (abs(angle) != 360 or pitch != 0):
            raise ValueError("閉経路の円弧と螺旋は一周し、pitch が 0 である必要があります")
        axis /= np.linalg.norm(axis)
        reference = np.eye(3)[int(np.argmin(np.abs(axis)))]
        u = reference - (reference @ axis) * axis
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        t = np.linspace(0, 1, max(2, math.ceil(abs(angle) / 3)) + 1)
        theta = np.deg2rad(start + angle * t)
        points = center + radius * (np.cos(theta)[:, None] * u + np.sin(theta)[:, None] * v)
        points += (pitch * angle / 360 * t)[:, None] * axis
        if closed:
            points[-1] = points[0]
        return points

    points = np.asarray(path["points"], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("経路には有限の 3D 座標が 2 点以上必要です")
    if kind == "spline" and path.get("spline", "catmull_rom") == "cubic_bezier":
        if len(points) < 4 or (len(points) - 1) % 3 or (closed and not np.array_equal(points[0], points[-1])):
            raise ValueError("cubic_bezier は 3n+1 点と、閉経路では同じ始終点が必要です")
        t = np.linspace(0, 1, 33)[:, None]
        weights = np.concatenate(((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3), axis=1)
        spans = [weights @ points[i:i + 4] for i in range(0, len(points) - 1, 3)]
        return np.concatenate([*(span[:-1] for span in spans), spans[-1][-1:]])
    if closed and np.array_equal(points[0], points[-1]):
        points = points[:-1]
    if closed and len(points) < 3:
        raise ValueError("閉経路には異なる 3 点以上が必要です")
    segments = np.diff(np.vstack((points, points[0])) if closed else points, axis=0)
    if np.any(np.linalg.norm(segments, axis=1) == 0):
        raise ValueError("経路の連続する点は異なる必要があります")
    if kind == "polyline":
        radius = float(path.get("fillet_radius", 0))
        if not 0 <= radius < math.inf:
            raise ValueError("fillet_radius は有限の非負数が必要です")
        return _rounded_polyline(points, closed, radius)
    if kind != "spline" or path.get("spline", "catmull_rom") != "catmull_rom":
        raise ValueError("経路の種別が不正です")
    if closed:
        tangent = (segments + np.roll(segments, 1, axis=0)) / 2
        points, tangent = np.vstack((points, points[0])), np.vstack((tangent, tangent[0]))
    else:
        tangent = np.vstack((segments[0], (segments[1:] + segments[:-1]) / 2, segments[-1]))
    knots = np.arange(len(points))
    curve = CubicHermiteSpline(knots, points, tangent)
    return curve(np.linspace(0, knots[-1], knots[-1] * 32 + 1))


class CurveSweepField(GeometryField):
    """弧長比 t に沿って断面を展開する。scale と twist_deg は線形補間する。

    閉経路では端点の倍率とねじれを一致させる。螺旋の pitch は一周あたりの軸方向変位。
    円弧の開始方向は回転軸に最も垂直なワールド軸を回転平面へ射影して求める。
    """

    _HORIZONTAL_EPSILON = 1e-12

    # upright はワールド Y を上とし、鉛直接線の近傍だけ方位を補間する。
    def __init__(
        self, path: Mapping[str, Any], profile: Mapping[str, Any], *, closed: bool = False,
        up: Point | None = None, scale: Sequence[float] = (1, 1), twist_deg: float = 0,
        keyframes: Sequence[Mapping[str, Any]] = (), frame_mode: str = "transport",
    ) -> None:
        try:
            self._initialize(path, profile, closed, up, scale, twist_deg, keyframes, frame_mode)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise WorldForgeError(f"curve_sweep の入力が不正です: {exc}") from exc

    def _initialize(
        self, path: Mapping[str, Any], profile: Mapping[str, Any], closed: bool, up: Point | None,
        scale: Sequence[float], twist_deg: float, keyframes: Sequence[Mapping[str, Any]],
        frame_mode: str,
    ) -> None:
        self._points = _sample_sweep_path(path, closed)
        self._closed = closed
        self._edges = np.diff(self._points, axis=0)
        lengths = np.linalg.norm(self._edges, axis=1)
        if not np.all(np.isfinite(lengths) & (lengths > 0)):
            raise ValueError("経路の区間長は有限の正数が必要です")
        self._lengths = lengths
        self._arc_lengths = np.r_[0, np.cumsum(lengths)]
        self._total_length = float(self._arc_lengths[-1])
        if not math.isfinite(self._total_length):
            raise ValueError("経路の全長は有限の正数が必要です")
        self._arc = self._arc_lengths / self._total_length
        directions = self._edges / lengths[:, None]
        ends = directions[0], directions[-1]
        if closed:
            ends = (directions[0] + directions[-1],) * 2
        tangents = np.vstack((ends[0], directions[:-1] + directions[1:], ends[1]))
        if np.any(np.linalg.norm(tangents, axis=1) < 1e-10):
            raise ValueError("経路の折返しには方向を定められる曲がり角が必要です")
        self._tangents = _unit_vectors(tangents)
        if frame_mode not in ("transport", "upright"):
            raise ValueError("frame_mode は transport または upright を指定してください")
        self._upright = self._vertical_intervals() if frame_mode == "upright" else ()
        self._u = self._transport(up, closed) if frame_mode == "transport" else None
        self._profile = _Profile(profile)
        frames = keyframes or ({"t": 0}, {"t": 1})
        self._keys = np.array([key["t"] for key in frames], dtype=float)
        self._params = np.array([
            (*key.get("scale", scale), key.get("twist_deg", twist_deg)) for key in frames
        ], dtype=float)
        if (self._keys[0] != 0 or self._keys[-1] != 1 or not np.all(np.diff(self._keys) > 0)
            or self._params.shape != (len(frames), 3) or not np.isfinite(self._params).all()
            or np.any(self._params[:, :2] <= 0)):
            raise ValueError("t は 0 から 1 の昇順で、scale は正の 2 要素、twist_deg は有限数が必要です")
        if closed and (not np.array_equal(self._params[0, :2], self._params[-1, :2])
                       or not math.isclose(math.remainder(self._params[-1, 2] - self._params[0, 2], 360), 0)):
            raise ValueError("閉経路の始終点で scale と twist_deg を一致させてください")
        self._offset_uses_signed = (
            not closed and np.all(directions == directions[0])
            and np.all(self._params == self._params[0])
        )
        if self._offset_uses_signed:
            self.lipschitz_bound = 1.0
        self._radius = float(np.linalg.norm(self._profile.size * self._params[:, :2].max(axis=0)))
        self._segment_lo = np.minimum(self._points[:-1], self._points[1:])
        self._segment_hi = np.maximum(self._points[:-1], self._points[1:])
        self._vertices = cKDTree(self._points)
        self.extent = self._points.min(axis=0) - self._radius, self._points.max(axis=0) + self._radius
        self.bounds = _cell_bounds(*self.extent)

    def _transport(self, up: Point | None, closed: bool) -> np.ndarray:
        tangent = self._tangents
        reference = np.eye(3)[1 if abs(tangent[0, 1]) < 0.9 else 2] if up is None else np.asarray(up, float)
        if reference.shape != (3,) or not np.isfinite(reference).all():
            raise ValueError("up は有限の 3D ベクトルが必要です")
        initial = np.cross(tangent[0], reference)
        norm = np.linalg.norm(initial)
        if not 0 < norm < math.inf:
            raise ValueError("up は経路の始点接線と平行にできません")
        u = np.empty_like(tangent)
        u[0] = initial / norm
        cross = np.cross(tangent[:-1], tangent[1:])
        sine = np.linalg.norm(cross, axis=1)
        cosine = np.sum(tangent[:-1] * tangent[1:], axis=1)
        rotations = Rotation.from_rotvec(_unit_vectors(cross) * np.arctan2(sine, cosine)[:, None])
        for i, rotation in enumerate(rotations):
            u[i + 1] = rotation.apply(u[i])
        if closed:
            angle = math.atan2(tangent[0] @ np.cross(u[-1], u[0]), u[-1] @ u[0])
            u = Rotation.from_rotvec(tangent * (angle * self._arc)[:, None]).apply(u)
        return u

    def _vertical_intervals(self) -> tuple[tuple[float, float, float, float], ...]:
        # 方位が途切れる区間のみ、その前後の方位角をつなぐ。
        horizontal = self._tangents[:, (0, 2)]
        epsilon = self._HORIZONTAL_EPSILON
        intervals: list[tuple[float, float, bool]] = []
        for i, (start, end) in enumerate(zip(horizontal[:-1], horizontal[1:], strict=True)):
            delta = end - start
            squared = delta @ delta
            middle = -(start @ delta) / squared if squared > 0 else 0.0
            clearance = 0.05**2 - np.sum((start + middle * delta)**2)
            if clearance <= 0:
                continue
            half = math.sqrt(clearance / squared) if squared > 0 else math.inf
            lo, hi = i + max(0.0, middle - half), i + min(1.0, middle + half)
            if lo >= hi:
                continue
            vertical = np.linalg.norm(start + np.clip(middle, 0, 1) * delta) <= epsilon
            if intervals and intervals[-1][1] == lo:
                intervals[-1] = intervals[-1][0], hi, intervals[-1][2] or vertical
            else:
                intervals.append((lo, hi, vertical))
        length = len(horizontal) - 1
        if self._closed and len(intervals) > 1 and intervals[0][0] == 0 and intervals[-1][1] == length:
            first, last = intervals[0], intervals[-1]
            intervals = [*intervals[1:-1], (last[0], length + first[1], last[2] or first[2])]

        knots = np.arange(len(horizontal))
        result = []
        for lo, hi, vertical in intervals:
            if not vertical:
                continue
            right = hi if hi <= length else hi - length
            positions = np.r_[lo, knots[(knots > lo) & (knots < hi)], right]
            directions = np.column_stack([np.interp(positions, knots, v) for v in horizontal.T])
            valid = directions[np.linalg.norm(directions, axis=1) > epsilon]
            if len(valid):
                a = math.atan2(valid[0, 1], valid[0, 0])
                b = math.atan2(valid[-1, 1], valid[-1, 0])
            else:
                a = b = 0.0
            result.append((lo, hi, a, math.remainder(b - a, math.tau)))
        return tuple(result)

    def _section_u(self, tangent: np.ndarray, segments: np.ndarray, f: np.ndarray) -> np.ndarray:
        if self._u is not None:
            return (1 - f) * self._u[segments] + f * self._u[segments + 1]
        u = np.cross(tangent, (0, 1, 0))
        position = segments + f[:, 0]
        for lo, hi, angle, turn in self._upright:
            arc = position
            if hi > len(self._edges):
                arc = np.where(position < lo, position + len(self._edges), position)
            selected = (arc >= lo) & (arc <= hi)
            if abs(turn) <= self._HORIZONTAL_EPSILON:
                selected &= np.hypot(u[:, 0], u[:, 2]) <= self._HORIZONTAL_EPSILON
            t = (arc[selected] - lo) / (hi - lo)
            heading = angle + turn * t * t * (3 - 2 * t)
            u[selected, 0] = -np.sin(heading)
            u[selected, 2] = np.cos(heading)
        return u

    def _section(self, points: np.ndarray, segments: np.ndarray, fractions: np.ndarray) -> np.ndarray:
        f = fractions[:, None]
        tangent = _unit_vectors((1 - f) * self._tangents[segments] + f * self._tangents[segments + 1])
        u = self._section_u(tangent, segments, f)
        u = _unit_vectors(u - np.sum(u * tangent, axis=1, keepdims=True) * tangent)
        v = np.cross(u, tangent)
        t = self._arc[segments] + fractions * self._lengths[segments] / self._total_length
        params = np.column_stack([np.interp(t, self._keys, values) for values in self._params.T])
        angle = np.deg2rad(params[:, 2])
        cos, sin = np.cos(angle), np.sin(angle)
        delta = points - self._points[segments] - f * self._edges[segments]
        x, y = np.sum(delta * u, axis=1), np.sum(delta * v, axis=1)
        return self._profile.signed(np.column_stack((x * cos + y * sin, y * cos - x * sin)), params[:, :2])

    def _segment_candidates(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # 頂点までの距離を上界として、半径外でも最近傍線分と同距離の候補を残す。
        _, vertex = self._vertices.query(batch)
        distance = np.linalg.norm(batch - self._points[vertex], axis=1)
        pad = np.maximum(self._radius, distance)
        pad += 8 * np.spacing(np.abs(batch).max(axis=1) + pad)
        lo, hi = batch - pad[:, None], batch + pad[:, None]
        local = np.flatnonzero(np.all(
            (self._segment_lo <= hi.max(axis=0)) & (self._segment_hi >= lo.min(axis=0)), axis=1,
        ))
        a, b = self._segment_lo[local], self._segment_hi[local]
        candidates = (lo[:, 0, None] <= b[:, 0]) & (hi[:, 0, None] >= a[:, 0])
        for axis in (1, 2):
            candidates &= (lo[:, axis, None] <= b[:, axis]) & (hi[:, axis, None] >= a[:, axis])
        rows, columns = np.nonzero(candidates)
        segments = local[columns]
        left = batch[rows] - self._points[segments]
        edge = self._edges[segments]
        chord = np.clip(np.einsum("ij,ij->i", left, edge) / self._lengths[segments] ** 2, 0, 1)
        distance = np.linalg.norm(left - chord[:, None] * edge, axis=1)
        nearest = np.full(len(batch), np.inf)
        np.minimum.at(nearest, rows, distance)
        selected = distance <= np.maximum(self._radius, nearest[rows])
        return rows[selected], segments[selected], chord[selected]

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        values = np.empty(len(points))
        batch_size = max(1, 65536 // len(self._edges))
        for start in range(0, len(points), batch_size):
            batch = points[start:start + batch_size]
            rows, segments, chord = self._segment_candidates(batch)
            left = batch[rows] - self._points[segments]
            edge = self._edges[segments]
            a, b = self._tangents[segments], self._tangents[segments + 1]
            begin = np.sum(left * a, axis=1)
            end = np.sum((left - edge) * b, axis=1)
            # 線形補間した接線と残差が直交する位置を二次方程式で求める。
            linear = np.sum(left * (b - a) - edge * a, axis=1)
            quadratic = -np.sum(edge * (b - a), axis=1)
            slope = -linear + np.sqrt(np.maximum(linear ** 2 - 4 * quadratic * begin, 0))
            fraction = np.divide(2 * begin, slope, out=chord, where=slope > 0)
            fraction = np.where(begin <= 0, 0, np.where(end >= 0, 1, np.clip(fraction, 0, 1)))
            signed = self._section(batch[rows], segments, fraction)
            outside = (begin < 0) | (end > 0)
            signed[outside] = np.maximum(signed[outside], np.maximum(-begin[outside], end[outside]))
            if not self._closed:
                arc = self._arc_lengths[segments] + fraction * self._lengths[segments]
                signed = np.maximum(signed, np.maximum(-arc, arc - self._total_length))
            result = np.full(len(batch), np.inf)
            np.minimum.at(result, rows, signed)
            values[start:start + len(batch)] = result
        return values


class DeformField(GeometryField):
    """子の連続座標を局所変形する。区間と遷移幅はブロック単位、角度は度数。"""

    def __init__(
        self, child: GeometryField, operation: str, *, axis: str = "y",
        t_start: float | None = None, t_end: float | None = None,
        transition: float | None = None, mask: Mapping[str, Any] | None = None,
        amount: float | None = None, angle_deg: float | None = None,
        direction: Point | None = None, pivot: Point | None = None,
    ) -> None:
        self.child = child
        self.operation = operation
        self.axis = AXES.index(axis)
        self.cross = ((self.axis + 1) % 3, (self.axis + 2) % 3)
        box = _extent(child)
        center = (box[0] + box[1]) / 2 if box is not None else np.zeros(3)
        self.mask = dict(mask) if mask is not None else None
        if mask is None:
            if t_start is None or t_end is None:
                raise ValueError("t_start と t_end を指定してください")
            lo, hi = t_start, t_end
            width = (hi - lo) / 2
        else:
            if t_start is not None or t_end is not None:
                raise ValueError("区間と mask は同時に指定できません")
            if mask["type"] == "sphere":
                self.mask_center = np.asarray(mask["center"], dtype=float)
                width = float(mask["radius"])
                self.mask_radius = width
                mask_lo, mask_hi = self.mask_center - width, self.mask_center + width
            elif mask["type"] == "box":
                mask_lo, mask_hi = (np.asarray(mask[key], dtype=float) for key in ("minimum", "maximum"))
                width = float(np.min(mask_hi - mask_lo)) / 2
            else:
                raise ValueError("mask.type は sphere または box を指定してください")
            self.mask_lo, self.mask_hi = mask_lo, mask_hi
            lo, hi = mask_lo[self.axis], mask_hi[self.axis]
            if not np.all(np.isfinite([mask_lo, mask_hi])):
                raise ValueError("mask の範囲は有限である必要があります")
        self.transition = width if transition is None else transition
        if not all(map(math.isfinite, (lo, hi, width, self.transition))) or not 0 < self.transition <= width:
            raise ValueError("区間または mask の範囲と transition が不正です")
        self.start, self.end = lo, hi
        center[self.axis] = lo + (hi - lo) / 2
        self.pivot = center if pivot is None else np.asarray(pivot, dtype=float)
        if not np.all(np.isfinite(self.pivot)):
            raise ValueError("pivot は有限である必要があります")

        if operation in ("taper", "bulge"):
            if amount is None or not math.isfinite(amount) or not -0.95 <= amount <= 19:
                raise ValueError("amount によりスケールが非正または極端になります")
            self.strength = amount
        elif operation in ("twist", "bend"):
            if angle_deg is None or not math.isfinite(angle_deg):
                raise ValueError("有限の angle_deg を指定してください")
            self.strength = math.radians(angle_deg)
        else:
            raise ValueError(f"不明な変形です: {operation}")

        region = (self.mask_lo, self.mask_hi) if mask is not None else box
        radial = 0.0 if region is None else float(np.linalg.norm(
            np.maximum(abs(region[0] - self.pivot), abs(region[1] - self.pivot))[list(self.cross)]
        ))
        gradient = (1.875 if operation == "bend" else 1.5) / self.transition
        if mask is not None and mask["type"] == "box":
            gradient *= math.sqrt(3)
        strength = abs(self.strength)
        self.contraction = 0.0
        pad = np.zeros(3)
        if operation == "bend":
            axis_vector = np.eye(3)[self.axis]
            heading = np.eye(3)[self.cross[0]] if direction is None else np.asarray(direction, dtype=float)
            heading = heading - heading[self.axis] * axis_vector
            length = np.linalg.norm(heading)
            if not math.isfinite(length) or length == 0:
                raise ValueError("direction は曲げ軸と平行にできません")
            self.direction = heading / length
            self.curvature = self.strength / (hi - lo)
            corners = np.array(list(product(*zip(*region)))) if region is not None else self.pivot[None, :]
            self.half_width = float(np.max(abs((corners - self.pivot) @ self.direction)))
            if abs(self.curvature) * self.half_width >= 1:
                raise ValueError("曲げ半径が断面半幅以下になり、折り返しが発生します")
            # 区間マスクでは断面外の変位を滑らかに飽和させ、全空間で逆写像を保証する。
            self.bend_fade = max(0.1, self.half_width * 0.1)
            cross_width = self.half_width + (self.bend_fade if mask is None else 0)
            axial_width = max(abs(lo - self.pivot[self.axis]), abs(hi - self.pivot[self.axis]))
            theta = abs(self.curvature) * axial_width
            axial = np.array((lo, hi)) - self.pivot[self.axis]
            self.bend_chord = self._bend_offset(axial)
            sagitta = strength * (hi - lo) / 8
            displacement = math.hypot(sagitta, axial_width * theta**2 / 6) + cross_width * theta
            self.contraction = (
                math.hypot(strength / 2, theta**2 / 2)
                + abs(self.curvature) * cross_width + theta + gradient * displacement
            )
            pad[:] = displacement
        else:
            if operation == "taper":
                gradient += 1.5 / (hi - lo)
            displacement = radial * strength
            if mask is not None:
                self.contraction = strength + gradient * displacement
            elif strength + gradient * displacement > 20:
                raise ValueError("変形勾配が大きすぎます。角度・倍率または遷移幅を調整してください")
            pad[list(self.cross)] = displacement
        if self.contraction >= 0.9:
            raise ValueError("変形勾配が大きすぎてヤコビアンの反転を排除できません")
        self.pad = pad
        self.extent = self._move_extent(box)
        self.bounds = None if self.extent is None else _cell_bounds(*self.extent)
        self.is_closed_shell = child.is_closed_shell

    def _smooth(self, value: np.ndarray) -> np.ndarray:
        t = np.clip(value, 0, 1)
        if self.operation == "bend":
            return t**3 * (10 + t * (-15 + 6 * t))
        return t * t * (3 - 2 * t)

    def _weight(self, points: np.ndarray) -> np.ndarray:
        t = points[:, self.axis]
        if self.mask is None:
            edge = np.minimum(t - self.start, self.end - t)
            weight = self._smooth(edge / self.transition)
        elif self.mask["type"] == "sphere":
            edge = self.mask_radius - np.linalg.norm(points - self.mask_center, axis=1)
            weight = self._smooth(edge / self.transition)
        else:
            edge = np.minimum(points - self.mask_lo, self.mask_hi - points)
            weight = self._smooth(edge / self.transition).prod(axis=1)
        if self.operation == "taper":
            weight *= self._smooth((t - self.start) / (self.end - self.start))
        return weight

    def _radial_move(self, points: np.ndarray, weight: np.ndarray, *, inverse: bool) -> np.ndarray:
        result = points.copy()
        a, b = self.cross
        x, y = points[:, a] - self.pivot[a], points[:, b] - self.pivot[b]
        if self.operation == "twist":
            theta = self.strength * weight * (-1 if inverse else 1)
            c, s = np.cos(theta), np.sin(theta)
            x, y = c * x - s * y, s * x + c * y
        else:
            scale = 1 + self.strength * weight
            x, y = (x / scale, y / scale) if inverse else (x * scale, y * scale)
        result[:, a], result[:, b] = x + self.pivot[a], y + self.pivot[b]
        return result

    def _bend_offset(self, axial: np.ndarray) -> np.ndarray:
        theta = self.curvature * axial
        return axial * theta / 2 * np.sinc(theta / (2 * np.pi))**2

    def _displacement(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        weight = self._weight(points)
        delta = np.zeros_like(points)
        active = weight > 0
        if not np.any(active):
            return delta
        local, weight = points[active], weight[active]
        if self.operation != "bend":
            delta[active] = self._radial_move(local, weight, inverse=False) - local
            return delta
        u = local[:, self.axis] - self.pivot[self.axis]
        v = (local - self.pivot) @ self.direction
        if self.mask is None:
            excess = np.maximum(abs(v) - self.half_width, 0)
            v = np.sign(v) * (np.minimum(abs(v), self.half_width) + excess / (1 + excess / self.bend_fade))
        theta = self.curvature * u
        axial = u * (np.sinc(theta / np.pi) - 1) - v * np.sin(theta)
        # 弦を基準にすると中心線の反りが中央で最大になり、端部は窓で滑らかに固定される。
        t = (local[:, self.axis] - self.start) / (self.end - self.start)
        chord = (1 - t) * self.bend_chord[0] + t * self.bend_chord[1]
        sideways = chord - self._bend_offset(u) - 2 * v * np.sin(theta / 2)**2
        moved = sideways[:, None] * self.direction
        moved[:, self.axis] = axial
        delta[active] = weight[:, None] * moved
        return delta

    def _inverse(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        if self.strength == 0:
            return points
        if self.mask is None and self.operation != "bend":
            return self._radial_move(points, self._weight(points), inverse=True)
        restored = points.copy()
        active = np.flatnonzero(self._weight(points) > 0)
        # 変位の Lipschitz 上界から逆写像の誤差を制限する。
        tolerance = (1e-9 * (1 - self.contraction)
                     + 4 * np.spacing(np.max(abs(points), axis=1)))
        for _ in range(512):
            if not len(active):
                return restored
            old = restored[active]
            new = points[active] - self._displacement(old)
            if not np.isfinite(new).all():
                break
            restored[active] = new
            active = active[np.max(abs(new - old), axis=1) > tolerance[active]]
        raise WorldForgeError("変形の逆写像が収束しません")

    def _move_extent(self, extent: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray] | None:
        if extent is None:
            return None
        lo, hi = extent
        if hi[self.axis] <= self.start or lo[self.axis] >= self.end:
            return extent
        pad = self.pad
        if self.mask is None and self.operation != "bend":
            pad = np.zeros(3)
            cross = list(self.cross)
            pad[cross] = abs(self.strength) * np.linalg.norm(
                np.maximum(abs(lo - self.pivot), abs(hi - self.pivot))[cross]
            )
        return lo - pad, hi + pad

    def _positive_extent(self, level: float) -> tuple[np.ndarray, np.ndarray] | None:
        return self._move_extent(self.child._positive_extent(level))

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        return self.child.eval_signed(self._inverse(points))

    def material_roles(self, points: np.ndarray, default: str) -> np.ndarray:
        return self.child.material_roles(self._inverse(points), self.role or default)

    def protected_interior_points(self) -> tuple[Point, ...]:
        points = np.asarray(self.child.protected_interior_points(), dtype=float).reshape(-1, 3)
        return tuple(map(tuple, points + self._displacement(points)))

    def cavity_extent(self) -> tuple[np.ndarray, np.ndarray] | None:
        return self._move_extent(self.child.cavity_extent())

    def eval_interior_cavity(self, points: np.ndarray) -> np.ndarray | None:
        return self.child.eval_interior_cavity(self._inverse(points))


def geometry_material_roles(node: Mapping[str, Any], default: str) -> tuple[str, ...]:
    """幾何木から材質を供給するロールを列挙する。差集合の切削側は対象外。"""
    pending = [(node, default)]
    roles: dict[str, None] = {}
    while pending:
        child, inherited = pending.pop()
        role = child.get("role", inherited)
        children = (child["child"],) if "child" in child else child.get("children", ())
        if children:
            material_children = children[:1] if child["type"] == "difference" else children
            pending.extend((item, role) for item in reversed(material_children))
        else:
            roles[role] = None
    return tuple(roles)


def build_geometry_field(node: Mapping[str, Any]) -> GeometryField:
    """スキーマ検証済みの幾何木を部品の相対座標で連続場へ変換する。"""
    args = dict(node)
    kind, role = args.pop("type"), args.pop("role", None)
    try:
        operations = {
            "union": UnionField, "difference": DifferenceField, "intersection": IntersectionField,
            "smooth_union": SmoothUnionField, "chamfer_union": ChamferUnionField,
        }
        if kind in operations:
            compose = operations[kind]
            options = {"k": args["k"]} if kind in ("smooth_union", "chamfer_union") else {}
            children = (build_geometry_field(child) for child in args["children"])
            return reduce(lambda left, right: compose(left, right, role=role, **options), children)
        if kind in ("offset_shell", "transform", "deform"):
            args["child"] = build_geometry_field(args["child"])
        if kind == "arch":
            width, height, depth = args["width"], args["height"], args["depth"]
            thickness = args.get("thickness")
            if thickness is not None and thickness >= min(width / 2, height):
                raise ValueError("thickness は幅の半分と高さの両方より小さい必要があります")

            def profile(w: float, h: float, z0: float, z1: float, y: float = 0) -> LoftField:
                spec = {"type": "arch_profile", "width": w, "height": h}
                return LoftField((0, y, z0), (0, y, z1),
                                 [{"t": t, "profile": spec} for t in (0, 1)])

            field = profile(width, height, -depth / 2, depth / 2)
            if thickness is not None:
                field = DifferenceField(
                    field, profile(width - 2 * thickness, height, -depth, depth, -thickness), role=role,
                )
        else:
            constructor = {
                "box": BoxField, "sphere": SphereField, "spherical_shell": SphereShellField,
                "cylinder": CylinderField, "revolved": RevolvedField, "loft": LoftField,
                "polygon_offset": Polygon2DOffsetField, "offset_shell": OffsetShellField,
                "curve_sweep": CurveSweepField, "transform": TransformField, "deform": DeformField,
            }[kind]
            field = constructor(**args)
        field.role = role
        return field
    except (TypeError, ValueError, OverflowError) as exc:
        raise WorldForgeError(f"{kind} の入力が不正です: {exc}") from exc
