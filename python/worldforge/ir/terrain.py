"""基本ハイトフィールド地形生成および傾斜・高度連動地層シェーダ（WF-11a）。

純 NumPy ベースの決定論的 2D/3D コヒーレント空間ノイズにより、
非対称な主稜線・副峰・渓谷・海岸などの有機的な基本地形と、
低周波 3D クラスタ混色による地層・岩肌シェーディングを提供する。
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume

if TYPE_CHECKING:
    from worldforge.ir.decoration import ResolvedTerrainDecoration, TerrainDecorationProfile
    from worldforge.ir.vegetation import TreePlacement, VegetationSpec

TerrainKind = Literal["plain", "hill", "mountain_ridge", "valley", "coastal"]

VALID_TERRAIN_KINDS: tuple[TerrainKind, ...] = (
    "plain",
    "hill",
    "mountain_ridge",
    "valley",
    "coastal",
)

# 危険ブロックおよび異世界ブロックを地形プリセットから除外するための禁止語
_FORBIDDEN_BLOCK_TOKENS: tuple[str, ...] = (
    "infested_",
    "netherrack",
    "nether_",
    "soul_sand",
    "soul_soil",
    "blackstone",
    "basalt",
    "crimson_",
    "warped_",
    "end_stone",
    "purpur_",
    "chorus_",
    "shulker_",
    "command_block",
    "structure_block",
    "jigsaw",
    "barrier",
    "tnt",
)

_DEFAULT_PRESET_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "shaders" / "terrain_default.json"
)

# 2D 単位勾配テーブル（8方向）
_GRAD2 = np.array(
    [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [0.70710678, 0.70710678],
        [-0.70710678, 0.70710678],
        [0.70710678, -0.70710678],
        [-0.70710678, -0.70710678],
    ],
    dtype=np.float32,
)

# 3D 勾配テーブル（Perlin 標準12辺ベクトル＋4補助＝16エントリ、2冪マスク対応）
_GRAD3 = np.array(
    [
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 0.0, -1.0],
        [0.0, 1.0, 1.0],
        [0.0, -1.0, 1.0],
        [0.0, 1.0, -1.0],
        [0.0, -1.0, -1.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [0.0, -1.0, 1.0],
        [0.0, -1.0, -1.0],
    ],
    dtype=np.float32,
)


def _permutation_table(seed: int) -> np.ndarray:
    """seed から決定論的に 512 要素の置換テーブル（0..255 の2回連結）を生成する。"""
    rng = np.random.Generator(np.random.PCG64(int(seed) & 0xFFFFFFFFFFFFFFFF))
    base = rng.permutation(256).astype(np.int32)
    return np.concatenate([base, base])


def _fade(t: np.ndarray) -> np.ndarray:
    """Quintic smoothstep: 6t^5 - 15t^4 + 10t^3。"""
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a + t * (b - a)


def gradient_noise_2d(x: np.ndarray, z: np.ndarray, seed: int) -> np.ndarray:
    """純 NumPy による決定論的 2D グラディエントノイズ。出力は概ね [-1, 1] の float32。"""
    perm = _permutation_table(seed)
    xf = np.asarray(x, dtype=np.float32)
    zf = np.asarray(z, dtype=np.float32)

    xi = np.floor(xf).astype(np.int32)
    zi = np.floor(zf).astype(np.int32)
    dx = xf - xi
    dz = zf - zi

    u = _fade(dx)
    v = _fade(dz)

    xi0 = xi & 255
    zi0 = zi & 255
    xi1 = (xi0 + 1) & 255
    zi1 = (zi0 + 1) & 255

    g00 = perm[perm[xi0] + zi0] & 7
    g10 = perm[perm[xi1] + zi0] & 7
    g01 = perm[perm[xi0] + zi1] & 7
    g11 = perm[perm[xi1] + zi1] & 7

    n00 = _GRAD2[g00, 0] * dx + _GRAD2[g00, 1] * dz
    n10 = _GRAD2[g10, 0] * (dx - 1.0) + _GRAD2[g10, 1] * dz
    n01 = _GRAD2[g01, 0] * dx + _GRAD2[g01, 1] * (dz - 1.0)
    n11 = _GRAD2[g11, 0] * (dx - 1.0) + _GRAD2[g11, 1] * (dz - 1.0)

    nx0 = _lerp(n00, n10, u)
    nx1 = _lerp(n01, n11, u)
    return _lerp(nx0, nx1, v).astype(np.float32, copy=False)


def fbm_2d(
    x: np.ndarray,
    z: np.ndarray,
    seed: int,
    *,
    octaves: int = 4,
    wavelength: float = 24.0,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
) -> np.ndarray:
    """2D 複数オクターブ fBm コヒーレントノイズ。概ね [-1, 1] へ正規化した float32 を返す。"""
    if octaves < 1:
        raise WorldForgeError(f"octaves は 1 以上である必要があります: {octaves}")
    if wavelength <= 0.0:
        raise WorldForgeError(f"wavelength は正である必要があります: {wavelength}")

    xf = np.asarray(x, dtype=np.float32)
    zf = np.asarray(z, dtype=np.float32)
    total = np.zeros(np.broadcast_shapes(xf.shape, zf.shape), dtype=np.float32)
    amplitude = 1.0
    frequency = 1.0 / float(wavelength)
    norm = 0.0

    for octave in range(octaves):
        oct_seed = (int(seed) + octave * 0x9E3779B9) & 0xFFFFFFFFFFFFFFFF
        total += amplitude * gradient_noise_2d(xf * frequency, zf * frequency, oct_seed)
        norm += amplitude
        amplitude *= persistence
        frequency *= lacunarity

    return (total / max(norm, 1e-6)).astype(np.float32, copy=False)


def ridged_fbm_2d(
    x: np.ndarray,
    z: np.ndarray,
    seed: int,
    *,
    octaves: int = 3,
    wavelength: float = 28.0,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
) -> np.ndarray:
    """尾根形状に適した 2D リッジ fBm ノイズ。出力は [0, 1] の float32。"""
    if octaves < 1:
        raise WorldForgeError(f"octaves は 1 以上である必要があります: {octaves}")
    if wavelength <= 0.0:
        raise WorldForgeError(f"wavelength は正である必要があります: {wavelength}")

    xf = np.asarray(x, dtype=np.float32)
    zf = np.asarray(z, dtype=np.float32)
    total = np.zeros(np.broadcast_shapes(xf.shape, zf.shape), dtype=np.float32)
    amplitude = 1.0
    frequency = 1.0 / float(wavelength)
    norm = 0.0

    for octave in range(octaves):
        oct_seed = (int(seed) + (octave + 17) * 0xBF58476D) & 0xFFFFFFFFFFFFFFFF
        n = gradient_noise_2d(xf * frequency, zf * frequency, oct_seed)
        ridge = 1.0 - np.abs(n)
        total += amplitude * (ridge * ridge)
        norm += amplitude
        amplitude *= persistence
        frequency *= lacunarity

    return np.clip(total / max(norm, 1e-6), 0.0, 1.0).astype(np.float32, copy=False)


def gradient_noise_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    seed: int,
) -> np.ndarray:
    """純 NumPy による決定論的 3D グラディエントノイズ。出力は概ね [-1, 1] の float32。"""
    perm = _permutation_table(seed)
    xf = np.asarray(x, dtype=np.float32)
    yf = np.asarray(y, dtype=np.float32)
    zf = np.asarray(z, dtype=np.float32)

    xi = np.floor(xf).astype(np.int32)
    yi = np.floor(yf).astype(np.int32)
    zi = np.floor(zf).astype(np.int32)

    dx = xf - xi
    dy = yf - yi
    dz = zf - zi

    u = _fade(dx)
    v = _fade(dy)
    w = _fade(dz)

    xi0 = xi & 255
    yi0 = yi & 255
    zi0 = zi & 255
    xi1 = (xi0 + 1) & 255
    yi1 = (yi0 + 1) & 255
    zi1 = (zi0 + 1) & 255

    p0 = perm[xi0]
    p1 = perm[xi1]
    p00 = perm[p0 + yi0]
    p10 = perm[p1 + yi0]
    p01 = perm[p0 + yi1]
    p11 = perm[p1 + yi1]

    def _dot(h: np.ndarray, ox: np.ndarray, oy: np.ndarray, oz: np.ndarray) -> np.ndarray:
        g = _GRAD3[h & 15]
        return g[..., 0] * ox + g[..., 1] * oy + g[..., 2] * oz

    n000 = _dot(perm[p00 + zi0], dx, dy, dz)
    n100 = _dot(perm[p10 + zi0], dx - 1.0, dy, dz)
    n010 = _dot(perm[p01 + zi0], dx, dy - 1.0, dz)
    n110 = _dot(perm[p11 + zi0], dx - 1.0, dy - 1.0, dz)
    n001 = _dot(perm[p00 + zi1], dx, dy, dz - 1.0)
    n101 = _dot(perm[p10 + zi1], dx - 1.0, dy, dz - 1.0)
    n011 = _dot(perm[p01 + zi1], dx, dy - 1.0, dz - 1.0)
    n111 = _dot(perm[p11 + zi1], dx - 1.0, dy - 1.0, dz - 1.0)

    nx00 = _lerp(n000, n100, u)
    nx10 = _lerp(n010, n110, u)
    nx01 = _lerp(n001, n101, u)
    nx11 = _lerp(n011, n111, u)

    nxy0 = _lerp(nx00, nx10, v)
    nxy1 = _lerp(nx01, nx11, v)
    return _lerp(nxy0, nxy1, w).astype(np.float32, copy=False)


def fbm_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    seed: int,
    *,
    octaves: int = 2,
    wavelength: float = 10.0,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
) -> np.ndarray:
    """3D 低周波 fBm コヒーレントノイズ。概ね [-1, 1] の float32 を返す。"""
    if octaves < 1:
        raise WorldForgeError(f"octaves は 1 以上である必要があります: {octaves}")
    if wavelength <= 0.0:
        raise WorldForgeError(f"wavelength は正である必要があります: {wavelength}")

    xf = np.asarray(x, dtype=np.float32)
    yf = np.asarray(y, dtype=np.float32)
    zf = np.asarray(z, dtype=np.float32)
    total = np.zeros(np.broadcast_shapes(xf.shape, yf.shape, zf.shape), dtype=np.float32)
    amplitude = 1.0
    frequency = 1.0 / float(wavelength)
    norm = 0.0

    for octave in range(octaves):
        oct_seed = (int(seed) + (octave + 53) * 0x94D049BB) & 0xFFFFFFFFFFFFFFFF
        total += amplitude * gradient_noise_3d(
            xf * frequency, yf * frequency, zf * frequency, oct_seed
        )
        norm += amplitude
        amplitude *= persistence
        frequency *= lacunarity

    return (total / max(norm, 1e-6)).astype(np.float32, copy=False)


def _validate_vanilla_block_id(block_spec: str) -> BlockState:
    """MC 26.4.1 バニラ通常ブロックか検証し、危険・異世界ブロックを拒否する。"""
    state = BlockState.parse(block_spec)
    if not state.id.startswith("minecraft:"):
        raise WorldForgeError(f"地形シェーダはバニラ minecraft: ブロックのみ許可します: {state.id}")
    short_name = state.id.removeprefix("minecraft:")
    for token in _FORBIDDEN_BLOCK_TOKENS:
        if token in short_name:
            raise WorldForgeError(f"地形シェーダで使用禁止のブロックです: {state.id}")
    return state


@dataclass(frozen=True, slots=True)
class WeightedPalette:
    """低周波ノイズ値 [0, 1) をブロックへ写像する重み付きパレット。"""

    states: tuple[BlockState, ...]
    cumulative_weights: tuple[float, ...]

    @classmethod
    def from_pairs(cls, pairs: list[list[object]] | tuple[tuple[str, float], ...]) -> WeightedPalette:
        if not pairs:
            raise WorldForgeError("空のパレットは定義できません")
        states: list[BlockState] = []
        weights: list[float] = []
        for entry in pairs:
            if len(entry) != 2:
                raise WorldForgeError(f"パレット要素は [block_id, weight] 形式である必要があります: {entry!r}")
            block_id, weight = str(entry[0]), float(entry[1])
            if weight <= 0.0:
                raise WorldForgeError(f"パレット重みは正である必要があります: {entry!r}")
            states.append(_validate_vanilla_block_id(block_id))
            weights.append(weight)
        total = sum(weights)
        cumulative: list[float] = []
        acc = 0.0
        for w in weights:
            acc += w / total
            cumulative.append(acc)
        cumulative[-1] = 1.0
        return cls(tuple(states), tuple(cumulative))

    def select_indices(self, u: np.ndarray) -> np.ndarray:
        """[0, 1) の配列 ``u`` に対応する ``states`` インデックス（int32）を返す。"""
        if len(self.states) == 1:
            return np.zeros(u.shape, dtype=np.int32)
        thresholds = np.asarray(self.cumulative_weights[:-1], dtype=np.float32)
        return np.searchsorted(thresholds, u, side="right").astype(np.int32)


@dataclass(frozen=True, slots=True)
class StrataShaderConfig:
    """傾斜・高度・3D低周波空間ノイズ連動の地層シェーダ設定。"""

    name: str
    wavelength: float
    octaves: int
    persistence: float
    lacunarity: float
    strata_wavelength: float
    strata_warp_amplitude: float
    band_thickness: float
    gentle_slope_max: float
    steep_slope_min: float
    shoreline_margin: int
    alpine_rock_ratio: float
    snow_line_ratio: float
    subsoil_depth: int
    deep_strata_height: int
    bedrock: BlockState
    water: BlockState
    gentle_surface: WeightedPalette
    subsoil: WeightedPalette
    moderate_surface: WeightedPalette
    cliff_bands: tuple[WeightedPalette, ...]
    deep_strata: WeightedPalette
    shore_surface: WeightedPalette
    underwater_bed: WeightedPalette
    alpine_surface: WeightedPalette
    snow_surface: WeightedPalette
    slab_slope_min: float = 0.15
    slab_slope_max: float = 1.15
    snow_layer_slope_max: float = 1.10
    slope_slab: WeightedPalette = field(
        default_factory=lambda: WeightedPalette.from_pairs(
            [
                ["minecraft:stone_slab[type=bottom]", 0.36],
                ["minecraft:andesite_slab[type=bottom]", 0.30],
                ["minecraft:cobblestone_slab[type=bottom]", 0.18],
                ["minecraft:mossy_cobblestone_slab[type=bottom]", 0.16],
            ]
        )
    )
    shore_slab: WeightedPalette = field(
        default_factory=lambda: WeightedPalette.from_pairs(
            [
                ["minecraft:sandstone_slab[type=bottom]", 0.55],
                ["minecraft:smooth_sandstone_slab[type=bottom]", 0.25],
                ["minecraft:andesite_slab[type=bottom]", 0.20],
            ]
        )
    )
    alpine_slab: WeightedPalette = field(
        default_factory=lambda: WeightedPalette.from_pairs(
            [
                ["minecraft:stone_slab[type=bottom]", 0.42],
                ["minecraft:andesite_slab[type=bottom]", 0.34],
                ["minecraft:cobblestone_slab[type=bottom]", 0.24],
            ]
        )
    )
    decor_flora: WeightedPalette = field(
        default_factory=lambda: WeightedPalette.from_pairs(
            [
                ["minecraft:short_grass", 0.52],
                ["minecraft:fern", 0.20],
                ["minecraft:dandelion", 0.10],
                ["minecraft:poppy", 0.08],
                ["minecraft:oxeye_daisy", 0.05],
                ["minecraft:cornflower", 0.05],
            ]
        )
    )
    decor_pebble: WeightedPalette = field(
        default_factory=lambda: WeightedPalette.from_pairs(
            [
                ["minecraft:stone_slab[type=bottom]", 0.40],
                ["minecraft:andesite_slab[type=bottom]", 0.35],
                ["minecraft:cobblestone_slab[type=bottom]", 0.25],
            ]
        )
    )
    decor_boulder: WeightedPalette = field(
        default_factory=lambda: WeightedPalette.from_pairs(
            [
                ["minecraft:cobblestone", 0.38],
                ["minecraft:andesite", 0.32],
                ["minecraft:mossy_cobblestone", 0.18],
                ["minecraft:stone", 0.12],
            ]
        )
    )
    decoration_profiles: Mapping[str, TerrainDecorationProfile] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (6.0 <= self.wavelength <= 14.0):
            raise WorldForgeError(
                f"3D 空間ノイズ波長は 6..14 マスの範囲である必要があります: {self.wavelength}"
            )
        if self.gentle_slope_max >= self.steep_slope_min:
            raise WorldForgeError("gentle_slope_max は steep_slope_min より小さくする必要があります")
        if self.slab_slope_min < 0.0 or self.slab_slope_min >= self.slab_slope_max:
            raise WorldForgeError("slab_slope_min は 0 以上かつ slab_slope_max 未満である必要があります")
        if not self.cliff_bands:
            raise WorldForgeError("cliff_bands は1層以上必要です")


def load_strata_preset(path: Path | str | None = None) -> StrataShaderConfig:
    """JSON 形式の地層シェーダプリセットを読み込み検証する。"""
    preset_path = _DEFAULT_PRESET_PATH if path is None else Path(path)
    if not preset_path.is_file():
        raise WorldForgeError(f"地層シェーダプリセットが見つかりません: {preset_path}")
    raw = json.loads(preset_path.read_text(encoding="utf-8"))

    noise = raw["noise"]
    thresholds = raw["thresholds"]
    materials = raw["materials"]
    from worldforge.ir.decoration import parse_terrain_decoration_profile

    raw_decor_profiles = raw.get("decorationProfiles", {})
    decor_profiles: dict[str, TerrainDecorationProfile] = {}
    if isinstance(raw_decor_profiles, Mapping):
        for k, v in raw_decor_profiles.items():
            decor_profiles[str(k)] = parse_terrain_decoration_profile(v)

    return StrataShaderConfig(
        name=str(raw.get("name", preset_path.stem)),
        wavelength=float(noise["wavelength"]),
        octaves=int(noise["octaves"]),
        persistence=float(noise["persistence"]),
        lacunarity=float(noise["lacunarity"]),
        strata_wavelength=float(noise["strata_wavelength"]),
        strata_warp_amplitude=float(noise["strata_warp_amplitude"]),
        band_thickness=float(noise["band_thickness"]),
        gentle_slope_max=float(thresholds["gentle_slope_max"]),
        steep_slope_min=float(thresholds["steep_slope_min"]),
        shoreline_margin=int(thresholds["shoreline_margin"]),
        alpine_rock_ratio=float(thresholds["alpine_rock_ratio"]),
        snow_line_ratio=float(thresholds["snow_line_ratio"]),
        subsoil_depth=int(thresholds["subsoil_depth"]),
        deep_strata_height=int(thresholds["deep_strata_height"]),
        bedrock=_validate_vanilla_block_id(str(materials["bedrock"])),
        water=_validate_vanilla_block_id(str(materials["water"])),
        gentle_surface=WeightedPalette.from_pairs(materials["gentle_surface"]),
        subsoil=WeightedPalette.from_pairs(materials["subsoil"]),
        moderate_surface=WeightedPalette.from_pairs(materials["moderate_surface"]),
        cliff_bands=tuple(
            WeightedPalette.from_pairs(band) for band in materials["cliff_bands"]
        ),
        deep_strata=WeightedPalette.from_pairs(materials["deep_strata"]),
        shore_surface=WeightedPalette.from_pairs(materials["shore_surface"]),
        underwater_bed=WeightedPalette.from_pairs(materials["underwater_bed"]),
        alpine_surface=WeightedPalette.from_pairs(materials["alpine_surface"]),
        snow_surface=WeightedPalette.from_pairs(materials["snow_surface"]),
        slab_slope_min=float(thresholds.get("slab_slope_min", 0.15)),
        slab_slope_max=float(thresholds.get("slab_slope_max", 1.15)),
        snow_layer_slope_max=float(thresholds.get("snow_layer_slope_max", 1.10)),
        slope_slab=(
            WeightedPalette.from_pairs(materials["slope_slab"])
            if "slope_slab" in materials
            else WeightedPalette.from_pairs(
                [
                    ["minecraft:stone_slab[type=bottom]", 0.36],
                    ["minecraft:andesite_slab[type=bottom]", 0.30],
                    ["minecraft:cobblestone_slab[type=bottom]", 0.18],
                    ["minecraft:mossy_cobblestone_slab[type=bottom]", 0.16],
                ]
            )
        ),
        shore_slab=(
            WeightedPalette.from_pairs(materials["shore_slab"])
            if "shore_slab" in materials
            else WeightedPalette.from_pairs(
                [
                    ["minecraft:sandstone_slab[type=bottom]", 0.55],
                    ["minecraft:smooth_sandstone_slab[type=bottom]", 0.25],
                    ["minecraft:andesite_slab[type=bottom]", 0.20],
                ]
            )
        ),
        alpine_slab=(
            WeightedPalette.from_pairs(materials["alpine_slab"])
            if "alpine_slab" in materials
            else WeightedPalette.from_pairs(
                [
                    ["minecraft:stone_slab[type=bottom]", 0.42],
                    ["minecraft:andesite_slab[type=bottom]", 0.34],
                    ["minecraft:cobblestone_slab[type=bottom]", 0.24],
                ]
            )
        ),
        decor_flora=(
            WeightedPalette.from_pairs(materials["decor_flora"])
            if "decor_flora" in materials
            else WeightedPalette.from_pairs(
                [
                    ["minecraft:short_grass", 0.52],
                    ["minecraft:fern", 0.20],
                    ["minecraft:dandelion", 0.10],
                    ["minecraft:poppy", 0.08],
                    ["minecraft:oxeye_daisy", 0.05],
                    ["minecraft:cornflower", 0.05],
                ]
            )
        ),
        decor_pebble=(
            WeightedPalette.from_pairs(materials["decor_pebble"])
            if "decor_pebble" in materials
            else WeightedPalette.from_pairs(
                [
                    ["minecraft:stone_slab[type=bottom]", 0.40],
                    ["minecraft:andesite_slab[type=bottom]", 0.35],
                    ["minecraft:cobblestone_slab[type=bottom]", 0.25],
                ]
            )
        ),
        decor_boulder=(
            WeightedPalette.from_pairs(materials["decor_boulder"])
            if "decor_boulder" in materials
            else WeightedPalette.from_pairs(
                [
                    ["minecraft:cobblestone", 0.38],
                    ["minecraft:andesite", 0.32],
                    ["minecraft:mossy_cobblestone", 0.18],
                    ["minecraft:stone", 0.12],
                ]
            )
        ),
        decoration_profiles=decor_profiles,
    )


@dataclass(frozen=True, slots=True)
class TerrainSpec:
    """基本ハイトフィールド地形の生成仕様。"""

    kind: TerrainKind = "hill"
    size_x: int = 64
    size_z: int = 64
    size_y: int = 64
    origin: Vec3 = field(default_factory=lambda: Vec3(0, 0, 0))
    seed: int = 0
    base_height: int | None = None
    relief: float | None = None
    water_level: int | None = None
    shader: StrataShaderConfig | None = None
    smooth_slopes: bool = False
    snow_layers: bool = False
    cold_biome: bool = False
    vegetation: VegetationSpec | None = None
    decoration_density: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in VALID_TERRAIN_KINDS:
            raise WorldForgeError(
                f"未対応の地形種別です: {self.kind!r}（許可: {VALID_TERRAIN_KINDS}）"
            )
        if self.size_x < 4 or self.size_z < 4 or self.size_y < 8:
            raise WorldForgeError(
                f"地形サイズは X>=4, Z>=4, Y>=8 が必要です: ({self.size_x}, {self.size_y}, {self.size_z})"
            )
        if self.decoration_density is not None:
            from worldforge.ir.decoration import validate_decoration_density

            validate_decoration_density(self.decoration_density, "TerrainSpec.decoration_density")


@dataclass(frozen=True, slots=True)
class TerrainField:
    """生成済みハイトフィールド地形（2D 標高・勾配・水域・不変 sourceId 付き BlockVolume）。"""

    spec: TerrainSpec
    heights: np.ndarray  # shape=(size_z, size_x), dtype=int32（ワールド Y）
    slope: np.ndarray  # shape=(size_z, size_x), dtype=float32
    water_level: int | None
    volume: BlockVolume
    float_heights: np.ndarray | None = None
    tree_placements: tuple[TreePlacement, ...] = ()


def _generate_heightfield(spec: TerrainSpec) -> tuple[np.ndarray, int | None]:
    """種別ごとの有機的ハイトフィールド（float32 ワールド Y）と水域高度を算出する。"""
    sx, sz, sy = spec.size_x, spec.size_z, spec.size_y
    ox, oy, oz = spec.origin.x, spec.origin.y, spec.origin.z

    xs = np.arange(sx, dtype=np.float32) + float(ox)
    zs = np.arange(sz, dtype=np.float32) + float(oz)
    gx, gz = np.meshgrid(xs, zs)  # shape=(sz, sx)

    # 正規化座標 [-1, 1]（地形中心基準）
    nx = (np.arange(sx, dtype=np.float32) / max(sx - 1, 1)) * 2.0 - 1.0
    nz = (np.arange(sz, dtype=np.float32) / max(sz - 1, 1)) * 2.0 - 1.0
    unx, unz = np.meshgrid(nx, nz)

    rng = np.random.Generator(np.random.PCG64((int(spec.seed) ^ 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF))
    angle = float(rng.uniform(0.0, math.pi))
    ca, sa = math.cos(angle), math.sin(angle)
    # 主軸（稜線・渓谷・海岸線の方向）へ回転した正規化座標
    rx = unx * ca + unz * sa
    rz = -unx * sa + unz * ca

    span = float(max(sx, sz))
    water_level = spec.water_level

    if spec.kind == "plain":
        base = oy + (int(sy * 0.28) if spec.base_height is None else spec.base_height)
        amp = float(sy * 0.14) if spec.relief is None else float(spec.relief)
        broad = fbm_2d(gx, gz, spec.seed + 11, octaves=3, wavelength=max(16.0, span * 0.55))
        detail = fbm_2d(gx, gz, spec.seed + 23, octaves=2, wavelength=max(8.0, span * 0.2))
        height = base + amp * (0.78 * broad + 0.22 * detail)

    elif spec.kind == "hill":
        base = oy + (int(sy * 0.34) if spec.base_height is None else spec.base_height)
        amp = float(sy * 0.38) if spec.relief is None else float(spec.relief)
        warp_x = fbm_2d(gx, gz, spec.seed + 31, octaves=2, wavelength=max(14.0, span * 0.45)) * 7.0
        warp_z = fbm_2d(gx, gz, spec.seed + 37, octaves=2, wavelength=max(14.0, span * 0.45)) * 7.0
        hills = fbm_2d(gx + warp_x, gz + warp_z, spec.seed + 41, octaves=4, wavelength=max(14.0, span * 0.42))
        knolls = ridged_fbm_2d(gx, gz, spec.seed + 43, octaves=2, wavelength=max(12.0, span * 0.35)) - 0.5
        # 非対称傾斜を加えて単調丘を避ける
        tilt = 0.22 * rx - 0.12 * rz
        height = base + amp * (0.68 * hills + 0.22 * knolls + 0.10 * tilt)

    elif spec.kind == "mountain_ridge":
        base = oy + (int(sy * 0.20) if spec.base_height is None else spec.base_height)
        amp = float(sy * 0.72) if spec.relief is None else float(spec.relief)
        # 主稜線をドメインワープで有機的に蛇行させ、左右非対称の勾配を与える
        ridge_warp = fbm_2d(gx, gz, spec.seed + 59, octaves=2, wavelength=max(16.0, span * 0.5)) * 0.34
        dist = rz - ridge_warp
        asymmetry = np.where(dist >= 0.0, 1.35, 0.80).astype(np.float32)
        main_ridge = np.exp(-((dist * asymmetry) / 0.42) ** 2) * (0.85 + 0.15 * np.cos(rx * 1.9))

        # 副峰（主稜線からオフセットした独立ピーク）
        spur_cx = float(rng.uniform(-0.45, 0.45))
        spur_cz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.55))
        spur_r2 = ((rx - spur_cx) / 0.40) ** 2 + ((rz - spur_cz) / 0.32) ** 2
        secondary_peak = 0.62 * np.exp(-spur_r2)

        # リッジ fBm＋2オクターブ以上 fBm 起伏
        ridged = ridged_fbm_2d(gx, gz, spec.seed + 67, octaves=3, wavelength=max(14.0, span * 0.36))
        fbm_detail = fbm_2d(gx, gz, spec.seed + 71, octaves=3, wavelength=max(10.0, span * 0.24))
        macro = np.maximum(main_ridge, secondary_peak)
        height = base + amp * np.clip(
            0.62 * macro + 0.30 * (ridged * (0.45 + 0.55 * macro)) + 0.12 * fbm_detail,
            0.0,
            1.05,
        )

    elif spec.kind == "valley":
        base = oy + (int(sy * 0.46) if spec.base_height is None else spec.base_height)
        amp = float(sy * 0.46) if spec.relief is None else float(spec.relief)
        meander = fbm_2d(gx, gz, spec.seed + 83, octaves=2, wavelength=max(16.0, span * 0.5)) * 0.30
        dist = np.abs(rz - meander)
        # V字〜U字の渓谷断面（非対称な谷壁と河床）
        wall_scale = np.where((rz - meander) >= 0.0, 0.52, 0.64).astype(np.float32)
        trough = np.clip(dist / wall_scale, 0.0, 1.25)
        valley_profile = np.power(trough, 1.35) - 0.74
        roughness = fbm_2d(gx, gz, spec.seed + 89, octaves=3, wavelength=max(12.0, span * 0.30))
        height = base + amp * (0.78 * valley_profile + 0.22 * roughness)
        if water_level is None:
            water_level = oy + int(sy * 0.28)

    else:  # coastal
        base = oy + (int(sy * 0.30) if spec.base_height is None else spec.base_height)
        amp = float(sy * 0.40) if spec.relief is None else float(spec.relief)
        coast_warp = fbm_2d(gx, gz, spec.seed + 101, octaves=3, wavelength=max(14.0, span * 0.45)) * 0.35
        # rz < 0 側が海域、rz > 0 側が陸域・海岸段丘
        signed_shore = rz + coast_warp
        shelf = np.tanh(signed_shore * 2.2)
        upland_mask = np.clip(signed_shore * 1.4, 0.0, 1.0)
        inland_hills = fbm_2d(gx, gz, spec.seed + 107, octaves=3, wavelength=max(12.0, span * 0.32))
        height = base + amp * (0.55 * shelf + 0.45 * upland_mask * (0.45 + 0.55 * inland_hills))
        if water_level is None:
            water_level = oy + int(sy * 0.28)

    lo = oy + 1
    hi = oy + sy - 1
    clamped = np.clip(height, float(lo), float(hi)).astype(np.float32)
    return clamped, water_level


def _build_volume_with_strata_shader(
    spec: TerrainSpec,
    heights: np.ndarray,
    slope: np.ndarray,
    water_level: int | None,
    shader: StrataShaderConfig,
    *,
    slab_mask: np.ndarray | None = None,
    snow_layer_counts: np.ndarray | None = None,
    resolved_decor: ResolvedTerrainDecoration | None = None,
) -> BlockVolume:
    """傾斜・高度・3D 低周波ノイズに応じて地層シェーダを適用し BlockVolume を構築する。"""
    sx, sz, sy = spec.size_x, spec.size_z, spec.size_y
    ox, oy, oz = spec.origin.x, spec.origin.y, spec.origin.z

    max_y = int(heights.max())
    if water_level is not None:
        max_y = max(max_y, min(water_level, oy + sy - 1))
    has_surface_decor = resolved_decor is not None and (
        resolved_decor.flora_cover_rate > 0.0
        or resolved_decor.pebble_cover_rate > 0.0
        or resolved_decor.boulder_rate > 0.0
    )
    has_overlay = (
        (slab_mask is not None and bool(np.any(slab_mask)))
        or (snow_layer_counts is not None and bool(np.any(snow_layer_counts > 0)))
        or has_surface_decor
    )
    if has_overlay:
        max_y = min(max_y + 1, oy + sy - 1)
    active_sy = max_y - oy + 1

    # 3D ワールド座標グリッド (Y, Z, X)
    y_coords = (np.arange(active_sy, dtype=np.float32) + float(oy))[:, None, None]
    z_coords = (np.arange(sz, dtype=np.float32) + float(oz))[None, :, None]
    x_coords = (np.arange(sx, dtype=np.float32) + float(ox))[None, None, :]

    # 低周波 3D 空間ノイズ（波長 6..14 マス、ゴマ塩独立乱数なし）
    cluster_raw = fbm_3d(
        x_coords,
        y_coords,
        z_coords,
        seed=spec.seed + 1009,
        octaves=shader.octaves,
        wavelength=shader.wavelength,
        persistence=shader.persistence,
        lacunarity=shader.lacunarity,
    )
    # 滑らかな単調写像で [0, 1) に展開し、端の重み素材も塊状に出現させる
    cluster_u = (0.5 * (1.0 + np.tanh(cluster_raw * 2.4))).astype(np.float32)

    # 地層バンドの有機的うねり用 3D 低周波ワープ
    strata_warp = (
        fbm_3d(
            x_coords,
            y_coords * 0.5,
            z_coords,
            seed=spec.seed + 2027,
            octaves=2,
            wavelength=shader.strata_wavelength,
            persistence=0.5,
            lacunarity=2.0,
        )
        * shader.strata_warp_amplitude
    )
    num_bands = len(shader.cliff_bands)
    band_index = np.floor((y_coords - float(oy) + strata_warp) / max(shader.band_thickness, 1.0)).astype(
        np.int32
    ) % num_bands

    # パレット一覧を単一ローカルテーブルへ集約（0=air）
    local_states: list[BlockState] = []
    state_to_idx: dict[BlockState, int] = {}

    def _reg_state(st: BlockState) -> int:
        idx = state_to_idx.get(st)
        if idx is None:
            idx = len(local_states) + 1
            local_states.append(st)
            state_to_idx[st] = idx
        return idx

    def _palette_lut(pal: WeightedPalette) -> np.ndarray:
        return np.array([_reg_state(st) for st in pal.states], dtype=np.uint16)

    bedrock_idx = _reg_state(shader.bedrock)
    water_idx = _reg_state(shader.water)
    gentle_lut = _palette_lut(shader.gentle_surface)
    subsoil_lut = _palette_lut(shader.subsoil)
    moderate_lut = _palette_lut(shader.moderate_surface)
    cliff_luts = [_palette_lut(b) for b in shader.cliff_bands]
    deep_lut = _palette_lut(shader.deep_strata)
    shore_lut = _palette_lut(shader.shore_surface)
    underwater_lut = _palette_lut(shader.underwater_bed)
    alpine_lut = _palette_lut(shader.alpine_surface)
    snow_lut = _palette_lut(shader.snow_surface)
    slope_slab_lut = _palette_lut(shader.slope_slab)
    shore_slab_lut = _palette_lut(shader.shore_slab)
    alpine_slab_lut = _palette_lut(shader.alpine_slab)
    decor_flora_lut = _palette_lut(shader.decor_flora)
    decor_pebble_lut = _palette_lut(shader.decor_pebble)
    decor_boulder_lut = _palette_lut(shader.decor_boulder)
    snow_layer_luts = np.array(
        [0] + [_reg_state(BlockState.of("minecraft:snow", layers=str(n))) for n in range(1, 8)],
        dtype=np.uint16,
    )

    source_names = (
        None,
        "terrain.bedrock",
        "terrain.strata.deep",
        "terrain.strata.rock",
        "terrain.strata.cliff",
        "terrain.strata.subsoil",
        "terrain.surface.grass",
        "terrain.surface.slope",
        "terrain.surface.shore",
        "terrain.surface.alpine",
        "terrain.surface.snow",
        "terrain.water",
        "terrain.surface.slab",
        "terrain.surface.snow_layer",
        "terrain.decor.flora",
        "terrain.decor.pebble",
        "terrain.decor.boulder",
    )
    SRC_BEDROCK = 1
    SRC_DEEP = 2
    SRC_ROCK = 3
    SRC_CLIFF = 4
    SRC_SUBSOIL = 5
    SRC_GRASS = 6
    SRC_SLOPE = 7
    SRC_SHORE = 8
    SRC_ALPINE = 9
    SRC_SNOW = 10
    SRC_WATER = 11
    SRC_SLAB = 12
    SRC_SNOW_LAYER = 13
    SRC_DECOR_FLORA = 14
    SRC_DECOR_PEBBLE = 15
    SRC_DECOR_BOULDER = 16

    blocks = np.zeros((active_sy, sz, sx), dtype=np.uint16)
    sources = np.zeros((active_sy, sz, sx), dtype=np.uint8)

    h_grid = heights[None, :, :]  # (1, Z, X)
    y_int = (np.arange(active_sy, dtype=np.int32) + oy)[:, None, None]
    depth = h_grid - y_int  # 0=地表, >0=地下, <0=空中/水中
    solid = depth >= 0

    slope_3d = np.broadcast_to(slope[None, :, :], (active_sy, sz, sx))
    is_steep = slope_3d >= shader.steep_slope_min
    is_gentle = slope_3d <= shader.gentle_slope_max
    is_moderate = (~is_steep) & (~is_gentle)

    # 正規化高度（地形内での相対標高 [0, 1]）
    h_min = float(heights.min())
    h_max = float(heights.max())
    h_range = max(h_max - h_min, 1.0)
    # 小さな起伏（plain等）で誤って雪線へ到達しないよう、spec.size_y 基準も併用
    norm_y = np.maximum(
        (y_int - float(oy)) / max(float(sy - 1), 1.0),
        0.5 * (y_int - h_min) / h_range,
    )

    effective_snow_ratio = min(shader.snow_line_ratio, 0.25) if spec.cold_biome else shader.snow_line_ratio
    is_alpine = norm_y >= shader.alpine_rock_ratio
    is_snow_band = norm_y >= effective_snow_ratio

    if water_level is not None:
        is_underwater = h_grid < water_level
        is_shore = (~is_underwater) & (h_grid <= water_level + shader.shoreline_margin)
    else:
        is_underwater = np.zeros((1, sz, sx), dtype=bool)
        is_shore = np.zeros((1, sz, sx), dtype=bool)

    # 1. まず全固体を地層バンド（岩盤）で初期化
    for b_idx, band_pal in enumerate(shader.cliff_bands):
        mask = solid & (band_index == b_idx)
        if np.any(mask):
            chosen = cliff_luts[b_idx][band_pal.select_indices(cluster_u[mask])]
            blocks[mask] = chosen
            sources[mask] = SRC_ROCK

    # 2. 深部地層（deepslate 混色）
    deep_mask = solid & (y_int > oy) & (y_int <= oy + shader.deep_strata_height) & (depth >= shader.subsoil_depth)
    if np.any(deep_mask):
        blocks[deep_mask] = deep_lut[shader.deep_strata.select_indices(cluster_u[deep_mask])]
        sources[deep_mask] = SRC_DEEP

    # 3. 急崖露出面および直下（depth <= subsoil_depth）は地層バンドの岩肌クラスタ＋cliff sourceId
    cliff_mask = solid & is_steep & (depth <= shader.subsoil_depth)
    if np.any(cliff_mask):
        sources[cliff_mask] = SRC_CLIFF

    # 4. 表土下層（緩〜中斜面かつ非高所岩稜）
    subsoil_mask = solid & (~is_steep) & (~is_alpine) & (depth >= 1) & (depth <= shader.subsoil_depth)
    if np.any(subsoil_mask):
        blocks[subsoil_mask] = subsoil_lut[shader.subsoil.select_indices(cluster_u[subsoil_mask])]
        sources[subsoil_mask] = SRC_SUBSOIL

    # 5. 地表（depth == 0）の傾斜・高度・水域連動シェーディング
    surface = depth == 0

    # 5a. 緩斜面（既定: grass_block）
    m_grass = surface & is_gentle & (~is_underwater) & (~is_shore) & (~is_alpine)
    if np.any(m_grass):
        blocks[m_grass] = gentle_lut[shader.gentle_surface.select_indices(cluster_u[m_grass])]
        sources[m_grass] = SRC_GRASS

    # 5b. 中斜面（coarse_dirt / stone / andesite / gravel の塊状遷移）
    m_mod = surface & is_moderate & (~is_underwater) & (~is_shore) & (~is_alpine)
    if np.any(m_mod):
        blocks[m_mod] = moderate_lut[shader.moderate_surface.select_indices(cluster_u[m_mod])]
        sources[m_mod] = SRC_SLOPE

    # 5c. 水際・水底（sand / gravel / mud / clay）
    m_shore = surface & is_shore & (~is_steep)
    if np.any(m_shore):
        blocks[m_shore] = shore_lut[shader.shore_surface.select_indices(cluster_u[m_shore])]
        sources[m_shore] = SRC_SHORE

    m_bed = surface & is_underwater
    if np.any(m_bed):
        blocks[m_bed] = underwater_lut[shader.underwater_bed.select_indices(cluster_u[m_bed])]
        sources[m_bed] = SRC_SHORE

    # 5d. 高所岩稜帯（alpine）
    m_alpine = surface & is_alpine & (~is_steep) & (~is_snow_band)
    if np.any(m_alpine):
        blocks[m_alpine] = alpine_lut[shader.alpine_surface.select_indices(cluster_u[m_alpine])]
        sources[m_alpine] = SRC_ALPINE

    # 5e. 積雪帯（緩〜中斜面のみ着雪、急崖は岩肌露出）
    m_snow = surface & is_snow_band & (~is_steep)
    if np.any(m_snow):
        blocks[m_snow] = snow_lut[shader.snow_surface.select_indices(cluster_u[m_snow])]
        sources[m_snow] = SRC_SNOW

    # 6. 最下層岩盤（bedrock、全列接地保証）
    blocks[0, :, :] = bedrock_idx
    sources[0, :, :] = SRC_BEDROCK

    # 7. 水域充填（地表より上〜water_level 以下）
    if water_level is not None and water_level > oy:
        water_mask = (depth < 0) & (y_int <= water_level)
        if np.any(water_mask):
            blocks[water_mask] = water_idx
            sources[water_mask] = SRC_WATER

    # 8. 緩斜面ハーフブロック・寒冷/高標高積雪層補間（直下支持固体・非水没・非急崖を厳格確認）
    if has_overlay:
        top_local = heights - oy
        above_local = top_local + 1
        in_bounds_above = above_local < active_sy
        clamped_above = np.minimum(above_local, active_sy - 1)
        zz_idx, xx_idx = np.meshgrid(
            np.arange(sz, dtype=np.int32), np.arange(sx, dtype=np.int32), indexing="ij"
        )
        support_blocks = blocks[top_local, zz_idx, xx_idx]
        above_blocks = blocks[clamped_above, zz_idx, xx_idx]
        support_sources = sources[top_local, zz_idx, xx_idx]

        # 直下が支持固体（空気・水以外）かつ配置先が空気で水面より上
        valid_support = (
            in_bounds_above
            & (support_blocks != 0)
            & (support_blocks != water_idx)
            & (above_blocks == 0)
            & (slope < shader.steep_slope_min)
        )
        if water_level is not None:
            valid_support &= heights >= water_level

        placed_overlay = np.zeros((sz, sx), dtype=bool)

        # 8a. 積雪層（snow[layers=1..7]）を優先配置
        if snow_layer_counts is not None:
            snow_ok = (
                valid_support
                & (snow_layer_counts >= 1)
                & (snow_layer_counts <= 7)
                & (slope <= shader.snow_layer_slope_max)
            )
            if np.any(snow_ok):
                sz_i, sx_i = np.nonzero(snow_ok)
                ay_i = above_local[sz_i, sx_i]
                layers_i = snow_layer_counts[sz_i, sx_i]
                blocks[ay_i, sz_i, sx_i] = snow_layer_luts[layers_i]
                sources[ay_i, sz_i, sx_i] = SRC_SNOW_LAYER
                placed_overlay[sz_i, sx_i] = True

        # 8b. 緩〜中斜面ハーフブロック（slab[type=bottom]）
        if slab_mask is not None:
            slab_ok = (
                valid_support
                & (~placed_overlay)
                & slab_mask
                & (slope >= shader.slab_slope_min)
                & (slope <= shader.slab_slope_max)
            )
            if np.any(slab_ok):
                sz_i, sx_i = np.nonzero(slab_ok)
                ay_i = above_local[sz_i, sx_i]
                ty_i = top_local[sz_i, sx_i]
                u_vals = cluster_u[ty_i, sz_i, sx_i]
                sup_src = support_sources[sz_i, sx_i]

                chosen_slab = slope_slab_lut[shader.slope_slab.select_indices(u_vals)]
                shore_sel = sup_src == SRC_SHORE
                if np.any(shore_sel):
                    chosen_slab[shore_sel] = shore_slab_lut[
                        shader.shore_slab.select_indices(u_vals[shore_sel])
                    ]
                alpine_sel = sup_src == SRC_ALPINE
                if np.any(alpine_sel):
                    chosen_slab[alpine_sel] = alpine_slab_lut[
                        shader.alpine_slab.select_indices(u_vals[alpine_sel])
                    ]

                blocks[ay_i, sz_i, sx_i] = chosen_slab
                sources[ay_i, sz_i, sx_i] = SRC_SLAB
                placed_overlay[sz_i, sx_i] = True

        # 8c. 密度連動地表装飾（草花・礫スラブ・小露岩、世界座標純関数）
        if has_surface_decor and resolved_decor is not None:
            from worldforge.ir.decoration import compute_surface_decor_masks

            decor_support = valid_support & (~placed_overlay)
            if water_level is not None:
                decor_support &= heights >= water_level + 1
            soil_ids = {
                idx
                for st, idx in state_to_idx.items()
                if st.id.removeprefix("minecraft:")
                in ("grass_block", "dirt", "coarse_dirt", "podzol", "mud", "moss_block")
            }
            is_soil = np.isin(support_blocks, list(soil_ids)) if soil_ids else np.zeros((sz, sx), dtype=bool)
            is_rocky_or_shore = (
                (support_sources == SRC_ALPINE)
                | (support_sources == SRC_SHORE)
                | (support_sources == SRC_SLOPE)
                | (support_sources == SRC_ROCK)
            )
            flora_m, pebble_m, boulder_m, pick_u = compute_surface_decor_masks(
                ox,
                oz,
                sx,
                sz,
                spec.seed,
                valid_support=decor_support,
                is_soil_surface=is_soil,
                is_rocky_or_shore=is_rocky_or_shore,
                flora_rate=resolved_decor.flora_cover_rate,
                pebble_rate=resolved_decor.pebble_cover_rate,
                boulder_rate=resolved_decor.boulder_rate,
            )
            if np.any(boulder_m):
                bz_i, bx_i = np.nonzero(boulder_m)
                by_i = above_local[bz_i, bx_i]
                blocks[by_i, bz_i, bx_i] = decor_boulder_lut[
                    shader.decor_boulder.select_indices(pick_u[bz_i, bx_i])
                ]
                sources[by_i, bz_i, bx_i] = SRC_DECOR_BOULDER
            if np.any(pebble_m):
                pz_i, px_i = np.nonzero(pebble_m)
                py_i = above_local[pz_i, px_i]
                blocks[py_i, pz_i, px_i] = decor_pebble_lut[
                    shader.decor_pebble.select_indices(pick_u[pz_i, px_i])
                ]
                sources[py_i, pz_i, px_i] = SRC_DECOR_PEBBLE
            if np.any(flora_m):
                fz_i, fx_i = np.nonzero(flora_m)
                fy_i = above_local[fz_i, fx_i]
                blocks[fy_i, fz_i, fx_i] = decor_flora_lut[
                    shader.decor_flora.select_indices(pick_u[fz_i, fx_i])
                ]
                sources[fy_i, fz_i, fx_i] = SRC_DECOR_FLORA

    # BlockVolume へ書き込み（不変 sourceId 付与）
    bounds = AABB(
        spec.origin,
        Vec3(ox + sx - 1, oy + sy - 1, oz + sz - 1),
    )
    volume = BlockVolume(write_bounds=bounds)
    intern_names = source_names[1:] if has_surface_decor else source_names[1 : SRC_SNOW_LAYER + 1]
    for src in intern_names:
        volume.intern_source_id(src)

    ys, zs, xs = np.nonzero(blocks)
    b_vals = blocks[ys, zs, xs].tolist()
    s_vals = sources[ys, zs, xs].tolist()
    ys_list = (ys + oy).tolist()
    zs_list = (zs + oz).tolist()
    xs_list = (xs + ox).tolist()

    for x, y, z, b_idx, s_idx in zip(xs_list, ys_list, zs_list, b_vals, s_vals):
        volume.set(
            Vec3(x, y, z),
            local_states[b_idx - 1],
            source_id=source_names[s_idx],
        )

    return volume


def _compute_overlay_masks(
    spec: TerrainSpec,
    float_heights: np.ndarray,
    water_level: int | None,
    shader: StrataShaderConfig,
    *,
    smooth_slopes_override: bool | None = None,
    snow_layers_override: bool | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """連続ハイトフィールドからベース整数高さとハーフ/積雪層補間マスクを算出する。"""
    oy = spec.origin.y
    lo = oy + 1
    hi = oy + spec.size_y - 1
    eff_smooth_slopes = spec.smooth_slopes if smooth_slopes_override is None else smooth_slopes_override
    eff_snow_layers = spec.snow_layers if snow_layers_override is None else snow_layers_override

    if not eff_smooth_slopes and not eff_snow_layers:
        heights = np.clip(np.rint(float_heights).astype(np.int32), lo, hi)
        return heights, None, None

    dz_f, dx_f = np.gradient(float_heights.astype(np.float32))
    slope_f = np.hypot(dx_f, dz_f).astype(np.float32)

    # 基準整数高さ
    if eff_smooth_slopes:
        q2 = np.floor(float_heights * 2.0 + 0.5).astype(np.int32)
        is_half_step = (q2 & 1) == 1
        heights = np.where(is_half_step, (q2 - 1) // 2, q2 // 2).astype(np.int32)
    else:
        is_half_step = np.zeros(float_heights.shape, dtype=bool)
        heights = np.rint(float_heights).astype(np.int32)

    snow_layer_counts: np.ndarray | None = None
    snow_zone = np.zeros(float_heights.shape, dtype=bool)
    if eff_snow_layers:
        h_min = float(float_heights.min())
        h_max = float(float_heights.max())
        h_range = max(h_max - h_min, 1.0)
        surf_norm_y = np.maximum(
            (float_heights - float(oy)) / max(float(spec.size_y - 1), 1.0),
            0.5 * (float_heights - h_min) / h_range,
        )
        effective_snow_ratio = (
            min(shader.snow_line_ratio, 0.25) if spec.cold_biome else shader.snow_line_ratio
        )
        snow_zone = (
            (surf_norm_y >= effective_snow_ratio)
            & (slope_f <= min(shader.snow_layer_slope_max, shader.steep_slope_min - 1e-4))
        )
        if water_level is not None:
            snow_zone &= np.floor(float_heights) >= water_level

        floor_h = np.floor(float_heights).astype(np.int32)
        heights = np.where(snow_zone, floor_h, heights)
        frac = np.clip(float_heights - floor_h.astype(np.float32), 0.0, 0.9999)
        layers = np.clip(np.floor(frac * 8.0).astype(np.int32), 0, 7)
        snow_layer_counts = np.where(snow_zone, layers, 0).astype(np.int32)

    heights = np.clip(heights, lo, hi)

    slab_mask: np.ndarray | None = None
    if eff_smooth_slopes:
        # 4近傍の最大高さを求め、一段高い隣接ブロックの裾野で段差を橋渡しするセルのみハーフ化
        padded = np.pad(heights, ((1, 1), (1, 1)), mode="edge")
        max_nb = np.maximum.reduce(
            [
                padded[:-2, 1:-1],
                padded[2:, 1:-1],
                padded[1:-1, :-2],
                padded[1:-1, 2:],
            ]
        )
        slab_mask = (
            is_half_step
            & (~snow_zone)
            & (max_nb >= heights + 1)
            & (slope_f >= shader.slab_slope_min)
            & (slope_f <= min(shader.slab_slope_max, shader.steep_slope_min - 1e-4))
        )
        if water_level is not None:
            slab_mask &= heights >= water_level

    return heights, slab_mask, snow_layer_counts


def generate_basic_terrain(spec: TerrainSpec) -> TerrainField:
    """仕様 ``spec`` から決定論的に基本ハイトフィールド地形と地層シェーダ適用済み BlockVolume を生成する。"""
    shader = spec.shader if spec.shader is not None else load_strata_preset()
    resolved_decor: ResolvedTerrainDecoration | None = None
    smooth_override: bool | None = None
    snow_override: bool | None = None
    if spec.decoration_density is not None:
        from worldforge.ir.decoration import (
            evaluate_terrain_decoration,
            parse_terrain_decoration_profile,
        )

        profile = shader.decoration_profiles.get(spec.kind) or parse_terrain_decoration_profile(None)
        resolved_decor = evaluate_terrain_decoration(profile, spec.decoration_density)
        smooth_override = resolved_decor.enable_slabs
        snow_override = resolved_decor.enable_snow_layers

    float_heights, water_level = _generate_heightfield(spec)
    heights, slab_mask, snow_layer_counts = _compute_overlay_masks(
        spec,
        float_heights,
        water_level,
        shader,
        smooth_slopes_override=smooth_override,
        snow_layers_override=snow_override,
    )

    dz, dx = np.gradient(heights.astype(np.float32))
    slope = np.hypot(dx, dz).astype(np.float32)

    volume = _build_volume_with_strata_shader(
        spec,
        heights,
        slope,
        water_level,
        shader,
        slab_mask=slab_mask,
        snow_layer_counts=snow_layer_counts,
        resolved_decor=resolved_decor,
    )
    field = TerrainField(
        spec=spec,
        heights=heights,
        slope=slope,
        water_level=water_level,
        volume=volume,
        float_heights=float_heights,
    )

    effective_veg = spec.vegetation
    if resolved_decor is not None:
        from dataclasses import replace as _dc_replace

        from worldforge.ir.vegetation import VegetationSpec

        if not resolved_decor.enable_trees or resolved_decor.tree_min_distance is None:
            effective_veg = None
        elif effective_veg is not None:
            effective_veg = _dc_replace(
                effective_veg, min_distance=max(2.0, resolved_decor.tree_min_distance)
            )
        else:
            effective_veg = VegetationSpec(min_distance=max(2.0, resolved_decor.tree_min_distance))

    if effective_veg is not None:
        from worldforge.ir.vegetation import populate_vegetation

        placements = populate_vegetation(field, effective_veg)
        return TerrainField(
            spec=field.spec,
            heights=field.heights,
            slope=field.slope,
            water_level=field.water_level,
            volume=field.volume,
            float_heights=field.float_heights,
            tree_placements=placements,
        )
    return field
