"""セル座標で評価する連続占有場と 16³ 中心サンプリング。"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

import numpy as np

from worldforge.blockdata.geometry import pack_occupancy16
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

    bounds: AABB
    lipschitz_bound: float | None = None
    is_closed_shell: bool = False
    symmetry_transforms: tuple[str, ...] = ()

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
        self.bounds = _cell_bounds(
            np.array((x - max_radius, y_min, z - max_radius)),
            np.array((x + max_radius, y_max, z + max_radius)),
        )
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
