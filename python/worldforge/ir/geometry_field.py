"""セル座標で評価する連続占有場と 16³ 中心サンプリング。"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from functools import reduce
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator

from worldforge.blockdata.geometry import pack_occupancy16
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AXES, AABB, Vec3

Point = tuple[float, float, float]

_MIRRORS = ("mirror_x", "mirror_y", "mirror_z")
_SPHERE_SYMMETRIES = _MIRRORS + ("rot90_x", "rot90_y", "rot90_z")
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

    def material_roles(self, points: np.ndarray, default: str) -> np.ndarray:
        """各評価点の材質ロールを返す。未指定なら親から継承する。"""
        return np.full(len(points), self.role or default, dtype=object)

    def cavity_extent(self) -> tuple[np.ndarray, np.ndarray] | None:
        """保護空洞全体を含む連続座標の箱を返す。"""
        return _extent(self) if self.is_closed_shell else None

    @abstractmethod
    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        """各点の占有符号を返す。負が内部、0 が境界、正が外部。"""

    def eval_normal(self, points: np.ndarray) -> np.ndarray:
        """占有場の増加方向を単位化する。中心差分がゼロの点ではゼロベクトルを返す。"""
        offsets = np.eye(3) * 1e-5
        gradient = np.column_stack([
            self.eval_signed(points + offset) - self.eval_signed(points - offset)
            for offset in offsets
        ])
        return _unit_vectors(gradient)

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
        self._cavities = [
            field for field, other in ((left, b), (right, a))
            if (box := field.cavity_extent()) is not None and (other is None or _disjoint(box, other))
        ]
        self._set_extent(_merge_extents([box for box in (a, b) if box is not None]))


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
                if np.any(np.maximum(a, b) < np.minimum(c, d)) or np.any(np.maximum(c, d) < np.minimum(a, b)):
                    continue
                if (_cross2(b - a, c - a) * _cross2(b - a, d - a) <= 0
                    and _cross2(d - c, a - c) * _cross2(d - c, b - c) <= 0):
                    raise ValueError("polygon の辺が自己交差しています")
        if np.sum(_cross2(vertices, np.roll(vertices, -1, axis=0))) == 0:
            raise ValueError("polygon の面積が 0 です")

    def signed(self, points: np.ndarray, scale: np.ndarray) -> np.ndarray:
        size = self.size * scale
        if self.vertices is not None:
            x, y = points.T
            inside = np.zeros(len(points), dtype=bool)
            squared = np.full(len(points), np.inf)
            for a, b in zip(self.vertices, np.roll(self.vertices, -1, axis=0), strict=True):
                start, edge = a * scale, (b - a) * scale
                delta = points - start
                fraction = np.clip(np.sum(delta * edge, axis=1) / np.sum(edge * edge, axis=1), 0, 1)
                residual = delta - fraction[:, None] * edge
                squared = np.minimum(squared, np.sum(residual * residual, axis=1))
                if a[1] != b[1]:
                    crosses = (start[:, 1] > y) != ((start[:, 1] + edge[:, 1]) > y)
                    inside ^= crosses & (x < start[:, 0] + (y - start[:, 1]) * edge[:, 0] / edge[:, 1])
            return np.where(inside, -1, 1) * np.sqrt(squared)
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
    """

    def __init__(
        self, start: Point, end: Point, keyframes: Sequence[Mapping[str, Any]], *,
        interpolation: str = "linear", up: Point | None = None,
        shell_thickness: float | None = None, closed_ends: bool = True,
    ) -> None:
        try:
            self._initialize(start, end, keyframes, interpolation, up, shell_thickness, closed_ends)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise WorldForgeError(f"loft の入力が不正です: {exc}") from exc

    def _initialize(
        self, start: Point, end: Point, keyframes: Sequence[Mapping[str, Any]],
        interpolation: str, up: Point | None, thickness: float | None, closed_ends: bool,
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

    def _parameters(self, t: np.ndarray) -> np.ndarray:
        if self._curve is not None:
            return self._curve(t)
        return np.column_stack([np.interp(t, self._ts, column) for column in self._values.T])

    @staticmethod
    def _refine_cavity(
        distance: Callable[[np.ndarray], np.ndarray], lower: np.ndarray, upper: np.ndarray,
    ) -> tuple[np.ndarray, float] | None:
        # 補間断面の距離は 1-Lipschitz。半対角以内に空洞があり得る矩形だけ細分化する。
        has_area = np.all(lower < upper, axis=1)
        lower, upper = lower[has_area], upper[has_area]
        while len(lower):
            center = (lower + upper) / 2
            values = distance(center)
            i = int(values.argmin())
            if values[i] < 0:
                return center[i], float(values[i])
            half = (upper - lower) / 2
            # 16³ 施工サンプル間隔より細かい位置まで調べる。
            refine = (values < np.linalg.norm(half, axis=1)) & (half.max(axis=1) > 1 / 64)
            lower, upper, center, half = lower[refine], upper[refine], center[refine], half[refine]
            rows = np.arange(len(lower))
            axes = half.argmax(axis=1)
            left_end, right_start = upper.copy(), lower.copy()
            left_end[rows, axes] = right_start[rows, axes] = center[rows, axes]
            lower, upper = np.concatenate((lower, right_start)), np.concatenate((left_end, upper))
        return None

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
        for height, i, params in zip(heights, intervals, self._parameters(t), strict=True):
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
                refined = self._refine_cavity(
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
        params = self._parameters(t)
        x = np.sum(delta * self._u, axis=1) - params[:, 3]
        y = np.sum(delta * self._v, axis=1) - params[:, 4]
        angle = np.deg2rad(params[:, 2])
        cos, sin = np.cos(angle), np.sin(angle)
        local = np.column_stack((x * cos + y * sin, y * cos - x * sin))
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
        return side, np.maximum(-height, height - self._length)

    def _inner_distance(self, points: np.ndarray) -> np.ndarray:
        side, ends = self._distances(points)
        return (np.maximum(side, ends) if self.is_closed_shell else side) + self._thickness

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
        self.is_closed_shell = field.is_closed_shell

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

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        return self._field.eval_signed(self._local(points))

    def eval_normal(self, points: np.ndarray) -> np.ndarray:
        return self._field.eval_normal(self._local(points)) @ self._matrix.T

    def material_roles(self, points: np.ndarray, default: str) -> np.ndarray:
        return self._field.material_roles(self._local(points), default)

    def protected_interior_points(self) -> tuple[Point, ...]:
        return tuple(tuple(np.asarray(point) @ self._matrix.T + self._origin)
                     for point in self._field.protected_interior_points())

    def cavity_extent(self) -> tuple[np.ndarray, np.ndarray] | None:
        return self._move_extent(self._field.cavity_extent())

    def eval_interior_cavity(self, points: np.ndarray) -> np.ndarray | None:
        return self._field.eval_interior_cavity(self._local(points))


def build_geometry_field(node: Mapping[str, Any]) -> GeometryField:
    """スキーマ検証済みの幾何木を部品の相対座標で連続場へ変換する。"""
    args = dict(node)
    kind, role = args.pop("type"), args.pop("role", None)
    try:
        if kind in ("union", "difference", "intersection"):
            compose = {"union": UnionField, "difference": DifferenceField, "intersection": IntersectionField}[kind]
            children = (build_geometry_field(child) for child in args["children"])
            return reduce(lambda left, right: compose(left, right, role=role), children)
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
            }[kind]
            field = constructor(**args)
        field.role = role
        return field
    except (TypeError, ValueError, OverflowError) as exc:
        raise WorldForgeError(f"{kind} の入力が不正です: {exc}") from exc
