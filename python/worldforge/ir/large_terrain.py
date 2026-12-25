"""大型地形生成（水系・侵食谷・河床地層・河畔植生）および RegionSpool 広域ストリーミング（WF-21）。

すべてのハイトフィールド・蛇行河川距離場・非対称侵食谷・地層シェーダ・
緩斜面ハーフ/積雪層補間・決定論的チャンク近傍サンプリング樹木配置を
絶対世界座標 ``(x, y, z)`` の純関数として評価し、タイル間に ``required_halo`` を
確保することで、単一領域一括生成と 64xYx64 タイル分割ストリーミング生成の
ビット完全一致（シームゼロ）とピークメモリ 2 GiB 以下を保証する。
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from worldforge.ir.terrain import (
    StrataShaderConfig,
    WeightedPalette,
    fbm_2d,
    fbm_3d,
    load_strata_preset,
    ridged_fbm_2d,
)
from worldforge.ir.vegetation import (
    VALID_TREE_SPECIES,
    TreeSpecies,
    generate_tree,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.spool import RegionSpool, RegionTile, iter_tile_bounds
from worldforge.storage.volume import RegionVolume

LargeTerrainPresetName = Literal["river_valley", "alpine_basin", "coastal_delta"]

VALID_LARGE_TERRAIN_PRESETS: tuple[LargeTerrainPresetName, ...] = (
    "river_valley",
    "alpine_basin",
    "coastal_delta",
)

# generate_tree の幹傾き・枝・樹冠の最大水平半径（安全余裕込み）
TREE_CANOPY_RADIUS = 12

_DEFAULT_LARGE_PRESETS_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "shaders" / "large_terrain_presets.json"
)


def _splitmix64(x: int) -> int:
    """64bit 決定論的ミキサ（世界座標ハッシュ用）。"""
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _hash_cell_2d(seed: int, gx: int, gz: int, salt: int = 0) -> int:
    """世界格子座標 ``(gx, gz)`` から 64bit 決定論ハッシュを算出する。"""
    h = _splitmix64((int(seed) ^ int(salt)) & 0xFFFFFFFFFFFFFFFF)
    h = _splitmix64(h ^ (int(gx) & 0xFFFFFFFFFFFFFFFF))
    h = _splitmix64(h ^ (int(gz) & 0xFFFFFFFFFFFFFFFF))
    return h


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32, copy=False)


def _parse_species_weights(
    raw_pairs: list[list[object]],
) -> tuple[tuple[TreeSpecies, float], ...]:
    if not raw_pairs:
        raise WorldForgeError("樹種重みリストは空にできません")
    items: list[tuple[TreeSpecies, float]] = []
    total = 0.0
    for entry in raw_pairs:
        if len(entry) != 2:
            raise WorldForgeError(f"樹種重みは [species, weight] 形式が必要です: {entry!r}")
        sp = str(entry[0])
        w = float(entry[1])
        if sp not in VALID_TREE_SPECIES:
            raise WorldForgeError(f"未対応の樹種です: {sp!r}")
        if w <= 0.0:
            raise WorldForgeError(f"樹種重みは正である必要があります: {entry!r}")
        items.append((sp, w))  # type: ignore[arg-type]
        total += w
    return tuple((sp, w / total) for sp, w in items)


@dataclass(frozen=True, slots=True)
class MacroTerrainConfig:
    """大陸起伏・山嶺・盆地・海岸のパラメータ。"""

    continental_wavelength: float
    ridge_wavelength: float
    detail_wavelength: float
    warp_wavelength: float
    warp_amplitude: float
    continental_weight: float
    ridge_weight: float
    detail_weight: float
    basin_strength: float
    basin_wavelength: float
    coastal_enabled: bool
    coastal_wavelength: float
    coastal_slope: float


@dataclass(frozen=True, slots=True)
class RiverConfig:
    """蛇行河川・支流・非対称侵食谷のパラメータ。"""

    spacing: float
    meander_wavelength: float
    meander_amplitude: float
    half_width: float
    channel_depth: float
    valley_width_multiplier: float
    bank_width_multiplier: float
    attack_slope_scale: float
    slip_slope_scale: float
    tributary_enabled: bool
    tributary_spacing: float
    tributary_half_width: float
    tributary_depth: float
    delta_flare: float


@dataclass(frozen=True, slots=True)
class RiverMaterialsConfig:
    """河床中心・河床縁・河岸の地層遷移パレット。"""

    bed_center: WeightedPalette
    bed_edge: WeightedPalette
    bank: WeightedPalette
    bank_margin: int


@dataclass(frozen=True, slots=True)
class RiparianVegetationConfig:
    """標高・水分連動の河畔/高地植生パラメータ。"""

    min_distance: float
    max_slope: float
    riparian_width: float
    riparian_species: tuple[tuple[TreeSpecies, float], ...]
    upland_species: tuple[tuple[TreeSpecies, float], ...]
    alpine_species: tuple[tuple[TreeSpecies, float], ...]
    alpine_tree_min_ratio: float
    tree_line_ratio: float


@dataclass(frozen=True, slots=True)
class LargeTerrainPreset:
    """大型地形プリセット定義。"""

    name: str
    description: str
    base_height_ratio: float
    relief_ratio: float
    water_level_ratio: float
    cold_biome: bool
    macro: MacroTerrainConfig
    river: RiverConfig
    river_materials: RiverMaterialsConfig
    vegetation: RiparianVegetationConfig


def list_large_terrain_presets(path: Path | str | None = None) -> tuple[str, ...]:
    """定義済み大型地形プリセット名の一覧を返す。"""
    preset_path = _DEFAULT_LARGE_PRESETS_PATH if path is None else Path(path)
    if not preset_path.is_file():
        raise WorldForgeError(f"大型地形プリセットファイルが見つかりません: {preset_path}")
    raw = json.loads(preset_path.read_text(encoding="utf-8"))
    return tuple(raw.get("presets", {}).keys())


def load_large_terrain_preset(
    name: str,
    path: Path | str | None = None,
) -> LargeTerrainPreset:
    """JSON から指定名の大型地形プリセットを読み込み検証する。"""
    preset_path = _DEFAULT_LARGE_PRESETS_PATH if path is None else Path(path)
    if not preset_path.is_file():
        raise WorldForgeError(f"大型地形プリセットファイルが見つかりません: {preset_path}")
    raw = json.loads(preset_path.read_text(encoding="utf-8"))
    presets = raw.get("presets", {})
    if name not in presets:
        raise WorldForgeError(
            f"未定義の大型地形プリセットです: {name!r}（候補: {tuple(presets.keys())}）"
        )
    p = presets[name]
    m = p["macro"]
    r = p["river"]
    rm = p["river_materials"]
    v = p["vegetation"]

    return LargeTerrainPreset(
        name=name,
        description=str(p.get("description", "")),
        base_height_ratio=float(p["base_height_ratio"]),
        relief_ratio=float(p["relief_ratio"]),
        water_level_ratio=float(p["water_level_ratio"]),
        cold_biome=bool(p["cold_biome"]),
        macro=MacroTerrainConfig(
            continental_wavelength=float(m["continental_wavelength"]),
            ridge_wavelength=float(m["ridge_wavelength"]),
            detail_wavelength=float(m["detail_wavelength"]),
            warp_wavelength=float(m["warp_wavelength"]),
            warp_amplitude=float(m["warp_amplitude"]),
            continental_weight=float(m["continental_weight"]),
            ridge_weight=float(m["ridge_weight"]),
            detail_weight=float(m["detail_weight"]),
            basin_strength=float(m["basin_strength"]),
            basin_wavelength=float(m["basin_wavelength"]),
            coastal_enabled=bool(m["coastal_enabled"]),
            coastal_wavelength=float(m["coastal_wavelength"]),
            coastal_slope=float(m["coastal_slope"]),
        ),
        river=RiverConfig(
            spacing=float(r["spacing"]),
            meander_wavelength=float(r["meander_wavelength"]),
            meander_amplitude=float(r["meander_amplitude"]),
            half_width=float(r["half_width"]),
            channel_depth=float(r["channel_depth"]),
            valley_width_multiplier=float(r["valley_width_multiplier"]),
            bank_width_multiplier=float(r["bank_width_multiplier"]),
            attack_slope_scale=float(r["attack_slope_scale"]),
            slip_slope_scale=float(r["slip_slope_scale"]),
            tributary_enabled=bool(r["tributary_enabled"]),
            tributary_spacing=float(r["tributary_spacing"]),
            tributary_half_width=float(r["tributary_half_width"]),
            tributary_depth=float(r["tributary_depth"]),
            delta_flare=float(r["delta_flare"]),
        ),
        river_materials=RiverMaterialsConfig(
            bed_center=WeightedPalette.from_pairs(rm["bed_center"]),
            bed_edge=WeightedPalette.from_pairs(rm["bed_edge"]),
            bank=WeightedPalette.from_pairs(rm["bank"]),
            bank_margin=int(rm["bank_margin"]),
        ),
        vegetation=RiparianVegetationConfig(
            min_distance=float(v["min_distance"]),
            max_slope=float(v["max_slope"]),
            riparian_width=float(v["riparian_width"]),
            riparian_species=_parse_species_weights(v["riparian_species"]),
            upland_species=_parse_species_weights(v["upland_species"]),
            alpine_species=_parse_species_weights(v["alpine_species"]),
            alpine_tree_min_ratio=float(v["alpine_tree_min_ratio"]),
            tree_line_ratio=float(v["tree_line_ratio"]),
        ),
    )


@dataclass(frozen=True, slots=True)
class LargeTerrainSpec:
    """広域ストリーミング大型地形の生成仕様。"""

    preset: LargeTerrainPresetName = "river_valley"
    size_x: int = 128
    size_y: int = 128
    size_z: int = 128
    origin: Vec3 = field(default_factory=lambda: Vec3(0, 0, 0))
    seed: int = 0
    tile_x: int = 64
    tile_z: int = 64
    water_level: int | None = None
    smooth_slopes: bool = True
    snow_layers: bool = True
    enable_vegetation: bool = True
    cold_biome: bool | None = None
    shader: StrataShaderConfig | None = None
    preset_config: LargeTerrainPreset | None = None

    def __post_init__(self) -> None:
        if self.preset_config is None and self.preset not in VALID_LARGE_TERRAIN_PRESETS:
            raise WorldForgeError(
                f"未対応の大型地形プリセットです: {self.preset!r}（許可: {VALID_LARGE_TERRAIN_PRESETS}）"
            )
        if self.size_x < 16 or self.size_z < 16 or self.size_y < 16:
            raise WorldForgeError(
                f"大型地形サイズは X>=16, Z>=16, Y>=16 が必要です: ({self.size_x}, {self.size_y}, {self.size_z})"
            )
        if self.tile_x < 8 or self.tile_z < 8:
            raise WorldForgeError(
                f"タイルサイズは 8 以上である必要があります: ({self.tile_x}, {self.tile_z})"
            )

    @property
    def bounds(self) -> AABB:
        return AABB(
            self.origin,
            Vec3(
                self.origin.x + self.size_x - 1,
                self.origin.y + self.size_y - 1,
                self.origin.z + self.size_z - 1,
            ),
        )


@dataclass(frozen=True, slots=True)
class LargeTerrain2DField:
    """世界座標ベースで評価された 2D 地形・水系・水分フィールド。"""

    float_heights: np.ndarray  # shape=(sz, sx), float32 ワールド Y
    macro_heights: np.ndarray  # shape=(sz, sx), float32 侵食前マクロ標高
    river_dist: np.ndarray  # shape=(sz, sx), float32 川中心線からの距離
    river_half_width: np.ndarray  # shape=(sz, sx), float32 局所川半幅
    is_river_channel: np.ndarray  # shape=(sz, sx), bool 河道内マスク
    moisture: np.ndarray  # shape=(sz, sx), float32 [0, 1] 河畔水分
    water_level: int


@dataclass(frozen=True, slots=True)
class LargeTerrainStats:
    """RegionSpool への広域ストリーミング生成統計。"""

    bounds: AABB
    tile_count: int
    tile_size: tuple[int, int]
    required_halo: int
    water_level: int
    written_cells: int
    water_cells: int
    tree_count: int


@dataclass(frozen=True, slots=True)
class BoundaryIssue:
    """タイル境界連結・連続性検証で検出された単一違反。"""

    kind: Literal[
        "HEIGHT_DISCONTINUITY",
        "WATER_DISCONTINUITY",
        "FLOATING_BLOCK",
        "SEVERED_TREE",
    ]
    axis: Literal["x", "z"]
    boundary_coord: int
    pos: Vec3
    detail: str


@dataclass(frozen=True, slots=True)
class BoundaryContinuityReport:
    """RegionSpool タイル境界連結検証レポート。"""

    ok: bool
    bounds: AABB
    tile_size: tuple[int, int]
    x_boundaries_checked: int
    z_boundaries_checked: int
    max_height_delta: int
    water_discontinuities: int
    floating_blocks: int
    severed_trees: int
    issues: tuple[BoundaryIssue, ...]


def _resolve_preset(spec: LargeTerrainSpec) -> LargeTerrainPreset:
    if spec.preset_config is not None:
        return spec.preset_config
    return load_large_terrain_preset(spec.preset)


def _resolve_water_level(spec: LargeTerrainSpec, preset: LargeTerrainPreset) -> int:
    if spec.water_level is not None:
        return int(spec.water_level)
    return spec.origin.y + int(round(spec.size_y * preset.water_level_ratio))


def _resolve_cold_biome(spec: LargeTerrainSpec, preset: LargeTerrainPreset) -> bool:
    return preset.cold_biome if spec.cold_biome is None else bool(spec.cold_biome)


def _veg_cell_size(min_distance: float) -> int:
    return max(3, int(math.floor(min_distance * 0.72)))


def compute_required_halo(
    spec: LargeTerrainSpec,
    preset: LargeTerrainPreset | None = None,
) -> int:
    """タイル境界シームゼロ保証に必要な 2D 評価 halo 幅（ブロック数）を返す。"""
    p = _resolve_preset(spec) if preset is None else preset
    # 中心差分勾配 (1) + 4近傍ハーフ補間/整数勾配 (1) = 最小 2 マス
    base_halo = 2
    if not spec.enable_vegetation:
        return base_halo
    min_dist = p.vegetation.min_distance
    cell_size = _veg_cell_size(min_dist)
    # 樹冠到達半径 + 最小距離競合半径 + 格子ジッター余白 + 勾配/張り根余白
    return TREE_CANOPY_RADIUS + int(math.ceil(min_dist)) + cell_size + 2


def evaluate_large_terrain_2d(
    spec: LargeTerrainSpec,
    x0: int,
    z0: int,
    sx: int,
    sz: int,
    *,
    preset: LargeTerrainPreset | None = None,
) -> LargeTerrain2DField:
    """任意の世界座標矩形 ``[x0, x0+sx) x [z0, z0+sz)`` のマクロ地形・水系・侵食谷を純関数評価する。"""
    p = _resolve_preset(spec) if preset is None else preset
    oy = spec.origin.y
    sy = spec.size_y
    water_level = _resolve_water_level(spec, p)

    xs = np.arange(sx, dtype=np.float32) + float(x0)
    zs = np.arange(sz, dtype=np.float32) + float(z0)
    gx, gz = np.meshgrid(xs, zs)  # shape=(sz, sx)

    # シード由来の決定論的方位角（全タイル共通）
    rng = np.random.Generator(
        np.random.PCG64((int(spec.seed) ^ 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF)
    )
    angle = float(rng.uniform(0.0, math.pi))
    ca, sa = math.cos(angle), math.sin(angle)
    # 河川・流域の主座標軸 (u: 流れ方向, v: 横断方向)
    u = gx * ca + gz * sa
    v = -gx * sa + gz * ca

    # 1. マクロ地形（低周波ドメインワーピング＋大陸起伏＋山嶺＋細部）
    mc = p.macro
    warp_x = (
        fbm_2d(gx, gz, spec.seed + 101, octaves=2, wavelength=mc.warp_wavelength)
        * mc.warp_amplitude
    )
    warp_z = (
        fbm_2d(gx, gz, spec.seed + 107, octaves=2, wavelength=mc.warp_wavelength)
        * mc.warp_amplitude
    )
    wx_w = gx + warp_x
    wz_w = gz + warp_z

    continental = fbm_2d(
        wx_w, wz_w, spec.seed + 113, octaves=4, wavelength=mc.continental_wavelength
    )
    ridges = (
        ridged_fbm_2d(
            gx + 0.5 * warp_x,
            gz + 0.5 * warp_z,
            spec.seed + 127,
            octaves=3,
            wavelength=mc.ridge_wavelength,
        )
        * 2.0
        - 1.0
    )
    detail = fbm_2d(gx, gz, spec.seed + 131, octaves=3, wavelength=mc.detail_wavelength)

    macro_norm = (
        mc.continental_weight * continental
        + mc.ridge_weight * ridges
        + mc.detail_weight * detail
    )

    # 盆地成分（alpine_basin 等: 低周波周期ポテンシャルで山嶺に囲まれた盆地を形成）
    if mc.basin_strength > 0.0:
        b_wave = max(mc.basin_wavelength, 32.0)
        bx = np.cos((wx_w / b_wave) * (2.0 * math.pi))
        bz = np.cos((wz_w / b_wave) * (2.0 * math.pi))
        # 盆地中心（bx*bz が正）で低く、周囲の尾根環（負）で高くなる
        basin_factor = -(bx * bz)
        macro_norm = macro_norm + mc.basin_strength * basin_factor

    # 海岸・段丘成分（coastal_delta 等: 世界座標の滑らかな海岸ポテンシャル）
    coast_proximity = np.zeros_like(gx, dtype=np.float32)
    if mc.coastal_enabled:
        c_wave = max(mc.coastal_wavelength, 64.0)
        coast_warp = (
            fbm_2d(gx, gz, spec.seed + 149, octaves=3, wavelength=c_wave * 0.65)
            * (c_wave * 0.28)
        )
        # u 方向（流れ方向）に海域と陸域・海岸段丘を滑らかに配置
        coast_phase = np.sin(((u + coast_warp) / c_wave) * math.pi)
        # 陸域に穏やかな段丘段差を与える
        terrace = np.where(
            coast_phase > 0.05,
            0.12 * np.tanh((coast_phase - 0.35) * 4.5),
            0.0,
        ).astype(np.float32)
        macro_norm = macro_norm * 0.65 + mc.coastal_slope * coast_phase + terrace
        # 河口付近（海岸線に近い低地）ほど 1.0 に近づく
        coast_proximity = np.exp(-((coast_phase - 0.05) / 0.38) ** 2).astype(np.float32)

    base_h = float(oy) + float(sy) * p.base_height_ratio
    relief = float(sy) * p.relief_ratio
    macro_heights = (base_h + relief * macro_norm).astype(np.float32)

    # 2. 蛇行河川・流域ポテンシャル場（世界座標純関数で途切れなく C1 連続）
    rc = p.river
    meander = (
        fbm_2d(gx, gz, spec.seed + 307, octaves=3, wavelength=rc.meander_wavelength)
        * rc.meander_amplitude
    )
    # sin 波のゼロ等高線を川中心線とし、局所距離スケールを spacing / pi に揃える
    main_signed = (
        np.sin(((v + meander) / rc.spacing) * math.pi) * (rc.spacing / math.pi)
    ).astype(np.float32)
    main_dist = np.abs(main_signed)

    # 局所川幅（低周波揺らぎ＋デルタ河口拡幅）
    width_mod = 1.0 + 0.28 * fbm_2d(gx, gz, spec.seed + 311, octaves=2, wavelength=90.0)
    delta_mult = 1.0 + rc.delta_flare * coast_proximity
    main_half_w = np.clip(rc.half_width * width_mod * delta_mult, 3.0, 28.0).astype(
        np.float32
    )
    asym_flip = fbm_2d(
        gx, gz, spec.seed + 347, octaves=2, wavelength=rc.meander_wavelength * 1.1
    )
    asym_sign_mod = np.tanh(asym_flip * 3.0).astype(np.float32)

    def _carve_channel(
        signed_d: np.ndarray,
        abs_d: np.ndarray,
        half_w: np.ndarray,
        depth: float,
    ) -> np.ndarray:
        """単一水路の C1 連続な非対称侵食谷・河床プロファイルを算出する。"""
        # 滑らかな非対称係数（階段関数を避けて谷底での段差を防止）
        asym_t = (0.5 * (1.0 + np.tanh((signed_d * asym_sign_mod) / 8.0))).astype(np.float32)
        asym_scale = rc.slip_slope_scale + (rc.attack_slope_scale - rc.slip_slope_scale) * asym_t
        wall_pow = (1.30 + (0.82 - 1.30) * asym_t).astype(np.float32)

        valley_half_w = half_w * rc.valley_width_multiplier * asym_scale
        bank_outer_w = half_w * rc.bank_width_multiplier

        # 河道内: river_dist == half_w でちょうど water_level - 0.5 に接続
        u_chan = np.clip(abs_d / np.maximum(half_w, 1.0), 0.0, 1.0)
        bed_profile = float(water_level) - 0.5 - max(depth - 0.5, 0.5) * (1.0 - u_chan * u_chan)

        # 河道外: river_dist == half_w の water_level - 0.5 から堤防・谷壁を経て macro_heights へ接続
        bank_t = _smoothstep(
            0.0,
            1.0,
            (abs_d - half_w) / np.maximum(bank_outer_w - half_w, 1.5),
        )
        valley_t = _smoothstep(
            0.0,
            1.0,
            (abs_d - half_w) / np.maximum(valley_half_w - half_w, 3.0),
        )
        valley_blend = np.power(valley_t, wall_pow).astype(np.float32)
        bank_target = np.minimum(
            macro_heights,
            float(water_level) - 0.5 + 3.8 * bank_t,
        )
        eroded_outside = bank_target * (1.0 - valley_blend) + macro_heights * valley_blend
        return np.where(
            abs_d <= half_w,
            np.minimum(macro_heights, bed_profile),
            eroded_outside,
        ).astype(np.float32)

    float_heights = _carve_channel(main_signed, main_dist, main_half_w, rc.channel_depth)
    river_dist = main_dist
    river_half_w = main_half_w

    if rc.tributary_enabled:
        trib_meander = (
            fbm_2d(gx, gz, spec.seed + 331, octaves=3, wavelength=rc.meander_wavelength * 0.8)
            * (rc.meander_amplitude * 0.75)
        )
        trib_signed = (
            np.sin(((u + trib_meander) / rc.tributary_spacing) * math.pi)
            * (rc.tributary_spacing / math.pi)
        ).astype(np.float32)
        trib_dist = np.abs(trib_signed)
        trib_half_w = np.clip(
            rc.tributary_half_width * width_mod * (1.0 + 0.5 * rc.delta_flare * coast_proximity),
            2.5,
            18.0,
        ).astype(np.float32)

        trib_heights = _carve_channel(trib_signed, trib_dist, trib_half_w, rc.tributary_depth)
        # C1 連続な smooth-min で本流と支流の谷を合流（切替線での段差ジャンプを防止）
        smin_k = 2.5
        h_diff = np.maximum(smin_k - np.abs(float_heights - trib_heights), 0.0)
        float_heights = (
            np.minimum(float_heights, trib_heights) - (h_diff * h_diff) / (4.0 * smin_k)
        ).astype(np.float32)

        use_trib = (trib_dist / trib_half_w) < (main_dist / main_half_w)
        river_dist = np.where(use_trib, trib_dist, main_dist).astype(np.float32)
        river_half_w = np.where(use_trib, trib_half_w, main_half_w).astype(np.float32)

    is_river_channel = river_dist <= river_half_w

    lo = float(oy + 1)
    hi = float(oy + sy - 2)
    float_heights = np.clip(float_heights, lo, hi).astype(np.float32)
    macro_heights = np.clip(macro_heights, lo, hi).astype(np.float32)

    # 4. 河畔水分場 [0, 1]
    riparian_w = max(p.vegetation.riparian_width, 4.0)
    elev_above_water = np.maximum(0.0, float_heights - float(water_level))
    moisture = (
        np.exp(-river_dist / riparian_w) * np.exp(-elev_above_water / 14.0)
    ).astype(np.float32)
    moisture = np.clip(moisture, 0.0, 1.0).astype(np.float32)

    return LargeTerrain2DField(
        float_heights=float_heights,
        macro_heights=macro_heights,
        river_dist=river_dist,
        river_half_width=river_half_w,
        is_river_channel=is_river_channel,
        moisture=moisture,
        water_level=water_level,
    )


def _compute_core_overlays_from_halo(
    spec: LargeTerrainSpec,
    field2d: LargeTerrain2DField,
    shader: StrataShaderConfig,
    cold_biome: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """halo >= 2 の 2D フィールドから、margin=1 縮小（内側）の整数標高・勾配・オーバーレイを算出する。

    返却配列はすべて ``field2d`` から上下左右 2 マスずつ削った形状 ``(sz-4, sx-4)`` であり、
    端の片側差分に一切依存しない（100% 世界座標不変）。
    """
    oy = spec.origin.y
    sy = spec.size_y
    lo = oy + 1
    hi = oy + sy - 2
    fh = field2d.float_heights
    water_level = field2d.water_level

    # Step 1: margin=1 内側で中心差分による連続勾配 slope_f を算出
    dx_f = 0.5 * (fh[1:-1, 2:] - fh[1:-1, :-2])
    dz_f = 0.5 * (fh[2:, 1:-1] - fh[:-2, 1:-1])
    slope_f = np.hypot(dx_f, dz_f).astype(np.float32)
    fh_m1 = fh[1:-1, 1:-1]

    if not spec.smooth_slopes and not spec.snow_layers:
        heights_m1 = np.clip(np.rint(fh_m1).astype(np.int32), lo, hi)
        dx_i = 0.5 * (heights_m1[1:-1, 2:].astype(np.float32) - heights_m1[1:-1, :-2].astype(np.float32))
        dz_i = 0.5 * (heights_m1[2:, 1:-1].astype(np.float32) - heights_m1[:-2, 1:-1].astype(np.float32))
        slope_m2 = np.hypot(dx_i, dz_i).astype(np.float32)
        return heights_m1[1:-1, 1:-1], slope_m2, None, None

    if spec.smooth_slopes:
        q2 = np.floor(fh_m1 * 2.0 + 0.5).astype(np.int32)
        is_half_step_m1 = (q2 & 1) == 1
        heights_m1 = np.where(is_half_step_m1, (q2 - 1) // 2, q2 // 2).astype(np.int32)
    else:
        is_half_step_m1 = np.zeros(fh_m1.shape, dtype=bool)
        heights_m1 = np.rint(fh_m1).astype(np.int32)

    snow_layer_counts_m1: np.ndarray | None = None
    snow_zone_m1 = np.zeros(fh_m1.shape, dtype=bool)
    if spec.snow_layers:
        # 絶対 Y 範囲のみから算出（タイルごとの min/max を使わずシームゼロ保証）
        surf_norm_y = (fh_m1 - float(oy)) / max(float(sy - 1), 1.0)
        effective_snow_ratio = (
            min(shader.snow_line_ratio, 0.42) if cold_biome else shader.snow_line_ratio
        )
        snow_zone_m1 = (
            (surf_norm_y >= effective_snow_ratio)
            & (slope_f <= min(shader.snow_layer_slope_max, shader.steep_slope_min - 1e-4))
            & (np.floor(fh_m1) >= water_level)
        )
        floor_h = np.floor(fh_m1).astype(np.int32)
        heights_m1 = np.where(snow_zone_m1, floor_h, heights_m1)
        frac = np.clip(fh_m1 - floor_h.astype(np.float32), 0.0, 0.9999)
        layers = np.clip(np.floor(frac * 8.0).astype(np.int32), 0, 7)
        snow_layer_counts_m1 = np.where(snow_zone_m1, layers, 0).astype(np.int32)

    heights_m1 = np.clip(heights_m1, lo, hi)

    # Step 2: margin=2 内側で 4近傍最大高さと整数勾配を中心差分で算出
    heights_m2 = heights_m1[1:-1, 1:-1]
    dx_i = 0.5 * (heights_m1[1:-1, 2:].astype(np.float32) - heights_m1[1:-1, :-2].astype(np.float32))
    dz_i = 0.5 * (heights_m1[2:, 1:-1].astype(np.float32) - heights_m1[:-2, 1:-1].astype(np.float32))
    slope_m2 = np.hypot(dx_i, dz_i).astype(np.float32)

    slab_mask_m2: np.ndarray | None = None
    if spec.smooth_slopes:
        max_nb = np.maximum.reduce(
            [
                heights_m1[:-2, 1:-1],
                heights_m1[2:, 1:-1],
                heights_m1[1:-1, :-2],
                heights_m1[1:-1, 2:],
            ]
        )
        slab_mask_m2 = (
            is_half_step_m1[1:-1, 1:-1]
            & (~snow_zone_m1[1:-1, 1:-1])
            & (max_nb >= heights_m2 + 1)
            & (slope_f[1:-1, 1:-1] >= shader.slab_slope_min)
            & (slope_f[1:-1, 1:-1] <= min(shader.slab_slope_max, shader.steep_slope_min - 1e-4))
            & (heights_m2 >= water_level)
        )

    snow_m2 = snow_layer_counts_m1[1:-1, 1:-1] if snow_layer_counts_m1 is not None else None
    return heights_m2, slope_m2, slab_mask_m2, snow_m2


def _select_weighted_species(
    weights: tuple[tuple[TreeSpecies, float], ...],
    u_val: float,
) -> TreeSpecies:
    acc = 0.0
    for sp, w in weights:
        acc += w
        if u_val <= acc:
            return sp
    return weights[-1][0]


def _sample_world_trees_for_core(
    spec: LargeTerrainSpec,
    preset: LargeTerrainPreset,
    core: AABB,
    m2_origin_x: int,
    m2_origin_z: int,
    heights_m2: np.ndarray,
    slope_m2: np.ndarray,
    moisture_m2: np.ndarray,
    water_level: int,
) -> list[tuple[int, int, int, TreeSpecies, int]]:
    """世界座標ハッシュ＋有限半径優先度フィルタで core に影響する樹木を決定論サンプリングする。

    返却は ``(wx, wy, wz, species, tree_seed)`` の ``(wz, wx)`` 昇順リスト。
    """
    vc = preset.vegetation
    min_dist = vc.min_distance
    r2 = min_dist * min_dist
    cell_size = _veg_cell_size(min_dist)
    oy = spec.origin.y
    sy = spec.size_y
    max_tree_base_y = oy + sy - 10
    m2_sz, m2_sx = heights_m2.shape

    # core に樹冠が届き得る範囲: [core.min - R, core.max + R]
    target_x0 = core.min.x - TREE_CANOPY_RADIUS
    target_x1 = core.max.x + TREE_CANOPY_RADIUS
    target_z0 = core.min.z - TREE_CANOPY_RADIUS
    target_z1 = core.max.z + TREE_CANOPY_RADIUS

    # 競合判定に必要な範囲: さらに ceil(min_dist) 外側まで
    search_pad = int(math.ceil(min_dist))
    gx0 = math.floor((target_x0 - search_pad) / cell_size)
    gx1 = math.floor((target_x1 + search_pad) / cell_size)
    gz0 = math.floor((target_z0 - search_pad) / cell_size)
    gz1 = math.floor((target_z1 + search_pad) / cell_size)

    # 1. 有効候補点を格子ごとに決定論生成（空間ハッシュバケットに格納）
    # (wx, wz, wy, prio, moisture, norm_y)
    candidates: dict[tuple[int, int], tuple[int, int, int, int, float, float]] = {}
    veg_seed = (int(spec.seed) ^ 0xA5A55A5A12345678) & 0xFFFFFFFFFFFFFFFF

    for gz in range(gz0, gz1 + 1):
        base_z = gz * cell_size
        for gx in range(gx0, gx1 + 1):
            base_x = gx * cell_size
            h_pos = _hash_cell_2d(veg_seed, gx, gz, salt=1)
            jx = int(h_pos & 0xFFFFFFFF) % cell_size
            jz = int((h_pos >> 32) & 0xFFFFFFFF) % cell_size
            wx = base_x + jx
            wz = base_z + jz

            lx = wx - m2_origin_x
            lz = wz - m2_origin_z
            if lx < 0 or lx >= m2_sx or lz < 0 or lz >= m2_sz:
                continue

            wy = int(heights_m2[lz, lx])
            if wy < water_level + 1 or wy > max_tree_base_y:
                continue
            if float(slope_m2[lz, lx]) > vc.max_slope:
                continue
            norm_y = (wy - oy) / max(float(sy - 1), 1.0)
            if norm_y > vc.tree_line_ratio:
                continue

            prio = _hash_cell_2d(veg_seed, gx, gz, salt=2)
            moist = float(moisture_m2[lz, lx])
            candidates[(gx, gz)] = (wx, wz, wy, prio, moist, norm_y)

    # 2. 有限半径優先度フィルタ: 半径 min_dist 以内に上位優先度の有効候補が無ければ採用
    cell_span = int(math.ceil(min_dist / cell_size)) + 1
    accepted: list[tuple[int, int, int, TreeSpecies, int]] = []

    for (gx, gz), (wx, wz, wy, prio, moist, norm_y) in candidates.items():
        if wx < target_x0 or wx > target_x1 or wz < target_z0 or wz > target_z1:
            continue

        blocked = False
        for ngz in range(gz - cell_span, gz + cell_span + 1):
            for ngx in range(gx - cell_span, gx + cell_span + 1):
                if ngx == gx and ngz == gz:
                    continue
                nb = candidates.get((ngx, ngz))
                if nb is None:
                    continue
                nwx, nwz, _, nprio, _, _ = nb
                dx = wx - nwx
                dz = wz - nwz
                if dx * dx + dz * dz < r2:
                    if (nprio, nwx, nwz) > (prio, wx, wz):
                        blocked = True
                        break
            if blocked:
                break
        if blocked:
            continue

        # 標高・河畔水分に応じた樹種決定（世界座標純関数）
        h_sp = _hash_cell_2d(veg_seed, wx, wz, salt=3)
        u_sp = (h_sp & 0xFFFFFF) / float(0x1000000)
        if norm_y >= vc.alpine_tree_min_ratio:
            species = _select_weighted_species(vc.alpine_species, u_sp)
        elif moist >= 0.42:
            species = _select_weighted_species(vc.riparian_species, u_sp)
        else:
            species = _select_weighted_species(vc.upland_species, u_sp)

        tree_seed = _hash_cell_2d(veg_seed, wx, wz, salt=4) & ((1 << 62) - 1)
        accepted.append((wx, wy, wz, species, tree_seed))

    # 描画順序を世界座標 (wz, wx) 昇順に固定し、重なり時もビット一致を保証
    accepted.sort(key=lambda item: (item[2], item[0]))
    return accepted


def _generate_tile_volume(
    spec: LargeTerrainSpec,
    core: AABB,
    *,
    preset: LargeTerrainPreset,
    shader: StrataShaderConfig,
    halo: int,
) -> tuple[RegionVolume, int, int]:
    """指定 ``core`` 領域の RegionVolume を halo 付き世界座標純関数で生成する。

    Returns:
        ``(volume, water_cells, core_tree_count)``
    """
    ox, oy, oz = core.min.x, core.min.y, core.min.z
    sx, sy, sz = core.size.x, core.size.y, core.size.z
    cold_biome = _resolve_cold_biome(spec, preset)

    # 1. halo 込みの 2D フィールド評価
    eval_x0 = ox - halo
    eval_z0 = oz - halo
    eval_sx = sx + 2 * halo
    eval_sz = sz + 2 * halo
    field2d = evaluate_large_terrain_2d(
        spec, eval_x0, eval_z0, eval_sx, eval_sz, preset=preset
    )
    water_level = field2d.water_level

    # margin=2 内側の配列（世界座標原点: eval_x0 + 2, eval_z0 + 2）
    heights_m2, slope_m2, slab_m2, snow_m2 = _compute_core_overlays_from_halo(
        spec, field2d, shader, cold_biome
    )
    m2_ox = eval_x0 + 2
    m2_oz = eval_z0 + 2
    core_off = halo - 2

    # core 部分スライス
    sl_z = slice(core_off, core_off + sz)
    sl_x = slice(core_off, core_off + sx)
    heights = heights_m2[sl_z, sl_x]
    slope = slope_m2[sl_z, sl_x]
    slab_mask = slab_m2[sl_z, sl_x] if slab_m2 is not None else None
    snow_counts = snow_m2[sl_z, sl_x] if snow_m2 is not None else None
    river_dist = field2d.river_dist[halo : halo + sz, halo : halo + sx]
    river_hw = field2d.river_half_width[halo : halo + sz, halo : halo + sx]

    # 2. アクティブ Y 範囲を決定（空気層の上部は 3D ノイズ評価を省略して高速・省メモリ化）
    max_y = max(int(heights.max()), min(water_level, oy + sy - 1))
    has_overlay = (slab_mask is not None and bool(np.any(slab_mask))) or (
        snow_counts is not None and bool(np.any(snow_counts > 0))
    )
    if has_overlay:
        max_y = min(max_y + 1, oy + sy - 1)
    active_sy = max(1, max_y - oy + 1)

    # 3. 3D 低周波空間ノイズ（core 領域のみ、世界座標純関数）
    y_coords = (np.arange(active_sy, dtype=np.float32) + float(oy))[:, None, None]
    z_coords = (np.arange(sz, dtype=np.float32) + float(oz))[None, :, None]
    x_coords = (np.arange(sx, dtype=np.float32) + float(ox))[None, None, :]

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
    cluster_u = (0.5 * (1.0 + np.tanh(cluster_raw * 2.4))).astype(np.float32)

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
    band_index = (
        np.floor((y_coords - float(spec.origin.y) + strata_warp) / max(shader.band_thickness, 1.0))
        .astype(np.int32)
        % num_bands
    )

    # 4. ローカルパレット集約（0=air）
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
    snow_layer_luts = np.array(
        [0] + [_reg_state(BlockState.of("minecraft:snow", layers=str(n))) for n in range(1, 8)],
        dtype=np.uint16,
    )

    # 河川地層パレット
    rm = preset.river_materials
    river_bed_center_lut = _palette_lut(rm.bed_center)
    river_bed_edge_lut = _palette_lut(rm.bed_edge)
    river_bank_lut = _palette_lut(rm.bank)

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
        "terrain.river.bed",
        "terrain.river.bank",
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
    SRC_RIVER_BED = 14
    SRC_RIVER_BANK = 15

    blocks = np.zeros((active_sy, sz, sx), dtype=np.uint16)
    sources = np.zeros((active_sy, sz, sx), dtype=np.uint8)

    h_grid = heights[None, :, :]
    y_int = (np.arange(active_sy, dtype=np.int32) + oy)[:, None, None]
    depth = h_grid - y_int
    solid = depth >= 0

    slope_3d = np.broadcast_to(slope[None, :, :], (active_sy, sz, sx))
    is_steep = slope_3d >= shader.steep_slope_min
    is_gentle = slope_3d <= shader.gentle_slope_max
    is_moderate = (~is_steep) & (~is_gentle)

    # 絶対 Y 範囲のみから正規化高度を算出（シームゼロ保証）
    norm_y = (y_int - float(spec.origin.y)) / max(float(spec.size_y - 1), 1.0)
    effective_snow_ratio = (
        min(shader.snow_line_ratio, 0.42) if cold_biome else shader.snow_line_ratio
    )
    is_alpine = norm_y >= shader.alpine_rock_ratio
    is_snow_band = norm_y >= effective_snow_ratio

    is_underwater = h_grid < water_level
    is_shore = (~is_underwater) & (h_grid <= water_level + shader.shoreline_margin)

    # 河川領域判定
    r_dist_3d = river_dist[None, :, :]
    r_hw_3d = river_hw[None, :, :]
    in_river_center = is_underwater & (r_dist_3d <= r_hw_3d * 0.65)
    in_river_edge = is_underwater & (r_dist_3d > r_hw_3d * 0.65) & (r_dist_3d <= r_hw_3d * 1.4)
    in_river_bank = (
        (~is_underwater)
        & (h_grid <= water_level + rm.bank_margin)
        & (r_dist_3d <= r_hw_3d * preset.river.bank_width_multiplier)
    )

    # 4.1 岩盤・地層バンド初期化
    for b_idx, band_pal in enumerate(shader.cliff_bands):
        mask = solid & (band_index == b_idx)
        if np.any(mask):
            blocks[mask] = cliff_luts[b_idx][band_pal.select_indices(cluster_u[mask])]
            sources[mask] = SRC_ROCK

    # 4.2 深部地層
    deep_mask = (
        solid
        & (y_int > spec.origin.y)
        & (y_int <= spec.origin.y + shader.deep_strata_height)
        & (depth >= shader.subsoil_depth)
    )
    if np.any(deep_mask):
        blocks[deep_mask] = deep_lut[shader.deep_strata.select_indices(cluster_u[deep_mask])]
        sources[deep_mask] = SRC_DEEP

    # 4.3 急崖
    cliff_mask = solid & is_steep & (depth <= shader.subsoil_depth)
    if np.any(cliff_mask):
        sources[cliff_mask] = SRC_CLIFF

    # 4.4 表土下層
    subsoil_mask = (
        solid & (~is_steep) & (~is_alpine) & (depth >= 1) & (depth <= shader.subsoil_depth)
    )
    if np.any(subsoil_mask):
        blocks[subsoil_mask] = subsoil_lut[shader.subsoil.select_indices(cluster_u[subsoil_mask])]
        sources[subsoil_mask] = SRC_SUBSOIL

    # 4.5 河床下層（砂利・砂・粘土の裏打ち）
    river_sub_mask = solid & (in_river_center | in_river_edge) & (depth == 1)
    if np.any(river_sub_mask):
        blocks[river_sub_mask] = river_bed_edge_lut[
            rm.bed_edge.select_indices(cluster_u[river_sub_mask])
        ]
        sources[river_sub_mask] = SRC_RIVER_BED

    # 4.6 地表シェーディング
    surface = depth == 0

    m_grass = surface & is_gentle & (~is_underwater) & (~is_shore) & (~is_alpine) & (~in_river_bank)
    if np.any(m_grass):
        blocks[m_grass] = gentle_lut[shader.gentle_surface.select_indices(cluster_u[m_grass])]
        sources[m_grass] = SRC_GRASS

    m_mod = surface & is_moderate & (~is_underwater) & (~is_shore) & (~is_alpine) & (~in_river_bank)
    if np.any(m_mod):
        blocks[m_mod] = moderate_lut[shader.moderate_surface.select_indices(cluster_u[m_mod])]
        sources[m_mod] = SRC_SLOPE

    # 水際・海域底
    m_shore = surface & is_shore & (~is_steep) & (~in_river_bank)
    if np.any(m_shore):
        blocks[m_shore] = shore_lut[shader.shore_surface.select_indices(cluster_u[m_shore])]
        sources[m_shore] = SRC_SHORE

    m_bed = surface & is_underwater & (~in_river_center) & (~in_river_edge)
    if np.any(m_bed):
        blocks[m_bed] = underwater_lut[shader.underwater_bed.select_indices(cluster_u[m_bed])]
        sources[m_bed] = SRC_SHORE

    # 河床中心・河床縁・河岸
    m_rcenter = surface & in_river_center
    if np.any(m_rcenter):
        blocks[m_rcenter] = river_bed_center_lut[rm.bed_center.select_indices(cluster_u[m_rcenter])]
        sources[m_rcenter] = SRC_RIVER_BED

    m_redge = surface & in_river_edge
    if np.any(m_redge):
        blocks[m_redge] = river_bed_edge_lut[rm.bed_edge.select_indices(cluster_u[m_redge])]
        sources[m_redge] = SRC_RIVER_BED

    m_rbank = surface & in_river_bank & (~is_steep)
    if np.any(m_rbank):
        blocks[m_rbank] = river_bank_lut[rm.bank.select_indices(cluster_u[m_rbank])]
        sources[m_rbank] = SRC_RIVER_BANK

    # 高所岩稜・積雪帯
    m_alpine = surface & is_alpine & (~is_steep) & (~is_snow_band)
    if np.any(m_alpine):
        blocks[m_alpine] = alpine_lut[shader.alpine_surface.select_indices(cluster_u[m_alpine])]
        sources[m_alpine] = SRC_ALPINE

    m_snow = surface & is_snow_band & (~is_steep)
    if np.any(m_snow):
        blocks[m_snow] = snow_lut[shader.snow_surface.select_indices(cluster_u[m_snow])]
        sources[m_snow] = SRC_SNOW

    # 4.7 最下層岩盤
    if oy == spec.origin.y:
        blocks[0, :, :] = bedrock_idx
        sources[0, :, :] = SRC_BEDROCK

    # 4.8 水域充填（河床標高 < water_level で確実に連続水面を充填）
    water_cells = 0
    if water_level > oy:
        water_mask = (depth < 0) & (y_int <= water_level)
        water_cells = int(np.count_nonzero(water_mask))
        if water_cells > 0:
            blocks[water_mask] = water_idx
            sources[water_mask] = SRC_WATER

    # 4.9 緩斜面ハーフブロック・積雪層補間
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

        valid_support = (
            in_bounds_above
            & (support_blocks != 0)
            & (support_blocks != water_idx)
            & (above_blocks == 0)
            & (slope < shader.steep_slope_min)
            & (heights >= water_level)
        )
        placed_overlay = np.zeros((sz, sx), dtype=bool)

        if snow_counts is not None:
            snow_ok = (
                valid_support
                & (snow_counts >= 1)
                & (snow_counts <= 7)
                & (slope <= shader.snow_layer_slope_max)
            )
            if np.any(snow_ok):
                sz_i, sx_i = np.nonzero(snow_ok)
                ay_i = above_local[sz_i, sx_i]
                blocks[ay_i, sz_i, sx_i] = snow_layer_luts[snow_counts[sz_i, sx_i]]
                sources[ay_i, sz_i, sx_i] = SRC_SNOW_LAYER
                placed_overlay[sz_i, sx_i] = True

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
                shore_sel = (sup_src == SRC_SHORE) | (sup_src == SRC_RIVER_BANK)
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

    # 5. RegionVolume へベクトル化一括書込み
    rv = RegionVolume(core)
    active_box = AABB(core.min, Vec3(core.max.x, oy + active_sy - 1, core.max.z))
    states_tuple = tuple(local_states)
    # blocks は 1-indexed (0=air) のため、mask 内で -1 して states_tuple に写像
    choices_0 = np.maximum(blocks.astype(np.int32) - 1, 0)

    for s_idx in range(1, len(source_names)):
        s_mask = (sources == s_idx) & (blocks != 0)
        if np.any(s_mask):
            rv.set_box(
                active_box,
                states_tuple,
                choices_0,
                source_id=source_names[s_idx],
                mask=s_mask,
            )

    # 6. 決定論チャンク近傍サンプリングによる河畔/高地樹木配置
    core_tree_count = 0
    if spec.enable_vegetation:
        moisture_m2 = field2d.moisture[2:-2, 2:-2]
        trees = _sample_world_trees_for_core(
            spec,
            preset,
            core,
            m2_ox,
            m2_oz,
            heights_m2,
            slope_m2,
            moisture_m2,
            water_level,
        )
        m2_sz, m2_sx = heights_m2.shape

        def _ground_height_fn(wx: int, wz: int) -> int:
            lx = max(0, min(m2_sx - 1, wx - m2_ox))
            lz = max(0, min(m2_sz - 1, wz - m2_oz))
            return int(heights_m2[lz, lx])

        for wx, wy, wz, species, tree_seed in trees:
            if core.min.x <= wx <= core.max.x and core.min.z <= wz <= core.max.z:
                core_tree_count += 1
            generate_tree(
                rv,  # type: ignore[arg-type]
                Vec3(wx, wy, wz),
                species,
                tree_seed,
                ground_height_fn=_ground_height_fn,
                source_prefix=f"vegetation.tree.{species}.{wx}_{wz}",
                clip_bounds=core,
            )

    return rv, water_cells, core_tree_count


def generate_large_terrain_volume(spec: LargeTerrainSpec) -> RegionVolume:
    """小〜中領域向けに大型地形を単一 ``RegionVolume`` として一括生成する。"""
    preset = _resolve_preset(spec)
    shader = spec.shader if spec.shader is not None else load_strata_preset()
    halo = compute_required_halo(spec, preset)
    rv, _, _ = _generate_tile_volume(
        spec,
        spec.bounds,
        preset=preset,
        shader=shader,
        halo=halo,
    )
    return rv


def generate_large_terrain_to_spool(
    spec: LargeTerrainSpec,
    spool: RegionSpool,
) -> LargeTerrainStats:
    """``spec`` の広域大型地形を ``tile_x x Y x tile_z`` タイル分割で ``spool`` へストリーミング生成する。"""
    bounds = spec.bounds
    if spool.bounds != bounds:
        raise WorldForgeError(
            f"RegionSpool の範囲 {spool.bounds} が仕様の範囲 {bounds} と一致しません"
        )

    preset = _resolve_preset(spec)
    shader = spec.shader if spec.shader is not None else load_strata_preset()
    halo = compute_required_halo(spec, preset)
    water_level = _resolve_water_level(spec, preset)
    tiles = list(iter_tile_bounds(bounds, tile_x=spec.tile_x, tile_z=spec.tile_z))

    written_cells = 0
    total_water = 0
    total_trees = 0

    def _tile_stream() -> Iterator[RegionTile]:
        nonlocal written_cells, total_water, total_trees
        for core in tiles:
            rv, w_cells, t_count = _generate_tile_volume(
                spec,
                core,
                preset=preset,
                shader=shader,
                halo=halo,
            )
            written_cells += len(rv)
            total_water += w_cells
            total_trees += t_count
            yield RegionTile(core=core, volume=rv, world_bounds=bounds)

    spool.write(_tile_stream())

    return LargeTerrainStats(
        bounds=bounds,
        tile_count=len(tiles),
        tile_size=(spec.tile_x, spec.tile_z),
        required_halo=halo,
        water_level=water_level,
        written_cells=written_cells,
        water_cells=total_water,
        tree_count=total_trees,
    )


# ---------------------------------------------------------------------------
# RegionSpool タイル間境界連結・連続性検証（1パス行ストリーミング）
# ---------------------------------------------------------------------------

_CAT_AIR = 0
_CAT_WATER = 1
_CAT_TERRAIN_SOLID = 2
_CAT_OVERLAY = 3
_CAT_WOOD = 4
_CAT_LEAVES = 5


def _build_palette_luts(
    spool: RegionSpool,
) -> tuple[np.ndarray, np.ndarray]:
    """spool.palette / source_ids からカテゴリ LUT・幹/枝 sourceId LUT を構築する。"""
    n_pal = len(spool.palette)
    cat_lut = np.zeros(n_pal, dtype=np.uint8)

    for idx, state in enumerate(spool.palette):
        if state is None or state.id == "minecraft:air":
            cat_lut[idx] = _CAT_AIR
        elif state.id == "minecraft:water":
            cat_lut[idx] = _CAT_WATER
        elif state.id.endswith("_slab") or state.id == "minecraft:snow":
            cat_lut[idx] = _CAT_OVERLAY
        elif state.id.endswith("_leaves"):
            cat_lut[idx] = _CAT_LEAVES
        elif state.id.endswith("_log") or state.id.endswith("_wood"):
            cat_lut[idx] = _CAT_WOOD
        else:
            cat_lut[idx] = _CAT_TERRAIN_SOLID

    n_src = len(spool.source_ids)
    trunk_src_lut = np.zeros(n_src, dtype=np.uint8)
    for idx, sid in enumerate(spool.source_ids):
        if sid is not None and sid.startswith("vegetation.tree.") and sid.endswith(".trunk"):
            trunk_src_lut[idx] = 1

    return cat_lut, trunk_src_lut


def verify_tile_boundary_continuity(
    spool: RegionSpool,
    *,
    tile_x: int = 64,
    tile_z: int = 64,
    max_height_jump: int = 6,
    max_issues: int = 64,
) -> BoundaryContinuityReport:
    """``RegionSpool`` の隣接タイル境界（X/Z 境界）を 1 パス行ストリーミング走査で検証する。

    全ボリュームをメモリへ展開せず O(size_x * size_z) の軽量バッファのみで、
    高さ断絶・水面切断・境界近傍の空中浮遊ブロック・分断された樹木幹/葉を検出する。
    """
    if not spool.complete:
        raise WorldForgeError("未完了の RegionSpool は境界検証できません")
    if tile_x < 1 or tile_z < 1:
        raise WorldForgeError("tile_x, tile_z は正の整数である必要があります")

    bounds = spool.bounds
    sx, sy, sz = bounds.size.x, bounds.size.y, bounds.size.z
    ox, oy, oz = bounds.min.x, bounds.min.y, bounds.min.z

    x_bounds = [x for x in range(tile_x, sx, tile_x)]
    z_bounds = [z for z in range(tile_z, sz, tile_z)]
    x_bounds_arr = np.asarray(x_bounds, dtype=np.int32)
    z_bounds_set = {z: i for i, z in enumerate(z_bounds)}

    cat_lut, trunk_src_lut = _build_palette_luts(spool)

    # 2D 地形最高標高（樹木・水・オーバーレイ除く）
    terrain_top_y = np.full((sz, sx), -1, dtype=np.int16)
    # 1 層下のカテゴリ（浮遊検出用）
    prev_y_cat = np.zeros((sz, sx), dtype=np.uint8)
    curr_y_cat = np.zeros((sz, sx), dtype=np.uint8)

    # X 境界の樹木分断追跡
    n_xb = len(x_bounds)
    xb_left_trunk = np.zeros((n_xb, sz), dtype=bool)
    xb_right_trunk = np.zeros((n_xb, sz), dtype=bool)
    xb_left_tree = np.zeros((n_xb, sz), dtype=bool)
    xb_right_tree = np.zeros((n_xb, sz), dtype=bool)
    xb_left_cut_leaves = np.zeros((n_xb, sz), dtype=np.uint16)
    xb_right_cut_leaves = np.zeros((n_xb, sz), dtype=np.uint16)

    # Z 境界の樹木分断追跡
    n_zb = len(z_bounds)
    zb_prev_trunk = np.zeros((n_zb, sx), dtype=bool)
    zb_curr_trunk = np.zeros((n_zb, sx), dtype=bool)
    zb_prev_tree = np.zeros((n_zb, sx), dtype=bool)
    zb_curr_tree = np.zeros((n_zb, sx), dtype=bool)
    zb_prev_cut_leaves = np.zeros((n_zb, sx), dtype=np.uint16)
    zb_curr_cut_leaves = np.zeros((n_zb, sx), dtype=np.uint16)

    issues: list[BoundaryIssue] = []
    water_discontinuities = 0
    floating_blocks = 0
    severed_trees = 0

    def _record(
        kind: Literal[
            "HEIGHT_DISCONTINUITY",
            "WATER_DISCONTINUITY",
            "FLOATING_BLOCK",
            "SEVERED_TREE",
        ],
        axis: Literal["x", "z"],
        bcoord: int,
        pos: Vec3,
        detail: str,
    ) -> None:
        if len(issues) < max_issues:
            issues.append(BoundaryIssue(kind, axis, bcoord, pos, detail))

    row_iter = spool.rows()
    src_iter = spool.source_rows() if spool.source_path is not None else None

    # Z 境界の直前 2 行保持（z-2, z-1）
    prev2_cat = np.zeros(sx, dtype=np.uint8)
    prev1_cat = np.zeros(sx, dtype=np.uint8)
    prev1_trunk = np.zeros(sx, dtype=np.uint8)
    # Z 境界直後チェック用（z_b + 1 で z_b の裏打ちを確認するため）
    pending_zb_idx: int | None = None
    pending_zb_curr_cat = np.zeros(sx, dtype=np.uint8)
    pending_zb_prev_cat = np.zeros(sx, dtype=np.uint8)

    xb_left_idx = x_bounds_arr - 1 if n_xb > 0 else np.empty(0, dtype=np.int32)
    xb_right_idx = x_bounds_arr if n_xb > 0 else np.empty(0, dtype=np.int32)
    xb_left2_idx = np.maximum(xb_left_idx - 1, 0) if n_xb > 0 else np.empty(0, dtype=np.int32)
    xb_right2_idx = np.minimum(xb_right_idx + 1, sx - 1) if n_xb > 0 else np.empty(0, dtype=np.int32)

    for ly in range(sy):
        wy = oy + ly
        pending_zb_idx = None

        for lz in range(sz):
            wz = oz + lz
            raw_row = next(row_iter)
            row_cat = cat_lut[raw_row]
            if src_iter is not None:
                raw_src = next(src_iter)
                row_trunk = trunk_src_lut[raw_src]
            else:
                row_trunk = (row_cat == _CAT_WOOD).astype(np.uint8)

            curr_y_cat[lz] = row_cat

            # 地形固体最高標高の更新
            solid_cols = row_cat == _CAT_TERRAIN_SOLID
            if np.any(solid_cols):
                terrain_top_y[lz, solid_cols] = ly

            # Z 境界の +1 行での裏打ち葉チェック（z = z_b + 1 のタイミング）
            if pending_zb_idx is not None:
                # curr(z_b) が葉、prev(z_b - 1) が空気、裏(z_b + 1) が木部/葉
                cut_mask = (
                    (pending_zb_curr_cat == _CAT_LEAVES)
                    & (pending_zb_prev_cat == _CAT_AIR)
                    & ((row_cat == _CAT_LEAVES) | (row_cat == _CAT_WOOD))
                )
                zb_curr_cut_leaves[pending_zb_idx] += cut_mask.astype(np.uint16)
                pending_zb_idx = None

            # --- X 境界チェック ---
            if n_xb > 0:
                lc = row_cat[xb_left_idx]
                rc = row_cat[xb_right_idx]
                l2c = row_cat[xb_left2_idx]
                r2c = row_cat[xb_right2_idx]
                lt = row_trunk[xb_left_idx]
                rt = row_trunk[xb_right_idx]

                # 水面切断: 片側水・反対側空気
                w_disc = ((lc == _CAT_WATER) & (rc == _CAT_AIR)) | (
                    (rc == _CAT_WATER) & (lc == _CAT_AIR)
                )
                if np.any(w_disc):
                    for bi in np.flatnonzero(w_disc):
                        water_discontinuities += 1
                        bx = ox + int(x_bounds[int(bi)])
                        _record(
                            "WATER_DISCONTINUITY",
                            "x",
                            bx,
                            Vec3(bx, wy, wz),
                            f"X境界 x={bx} で水面と空気が直接断絶しています",
                        )

                # 空中浮遊ブロック（境界左右列）
                if ly > 0:
                    pl = prev_y_cat[lz, xb_left_idx]
                    pr = prev_y_cat[lz, xb_right_idx]
                    fl_l = ((lc == _CAT_TERRAIN_SOLID) & (pl == _CAT_AIR)) | (
                        (lc == _CAT_OVERLAY) & (pl != _CAT_TERRAIN_SOLID)
                    )
                    fl_r = ((rc == _CAT_TERRAIN_SOLID) & (pr == _CAT_AIR)) | (
                        (rc == _CAT_OVERLAY) & (pr != _CAT_TERRAIN_SOLID)
                    )
                    if np.any(fl_l):
                        for bi in np.flatnonzero(fl_l):
                            floating_blocks += 1
                            bx = ox + int(x_bounds[int(bi)])
                            _record(
                                "FLOATING_BLOCK",
                                "x",
                                bx,
                                Vec3(bx - 1, wy, wz),
                                f"X境界左セル ({bx - 1},{wy},{wz}) が直下支持なしで浮遊しています",
                            )
                    if np.any(fl_r):
                        for bi in np.flatnonzero(fl_r):
                            floating_blocks += 1
                            bx = ox + int(x_bounds[int(bi)])
                            _record(
                                "FLOATING_BLOCK",
                                "x",
                                bx,
                                Vec3(bx, wy, wz),
                                f"X境界右セル ({bx},{wy},{wz}) が直下支持なしで浮遊しています",
                            )

                # 幹・枝・樹冠存在と平坦切断面カウントの累積
                xb_left_trunk[:, lz] |= lt != 0
                xb_right_trunk[:, lz] |= rt != 0
                xb_left_tree[:, lz] |= (lc == _CAT_WOOD) | (lc == _CAT_LEAVES)
                xb_right_tree[:, lz] |= (rc == _CAT_WOOD) | (rc == _CAT_LEAVES)
                xb_left_cut_leaves[:, lz] += (
                    (lc == _CAT_LEAVES)
                    & (rc == _CAT_AIR)
                    & ((l2c == _CAT_LEAVES) | (l2c == _CAT_WOOD))
                ).astype(np.uint16)
                xb_right_cut_leaves[:, lz] += (
                    (rc == _CAT_LEAVES)
                    & (lc == _CAT_AIR)
                    & ((r2c == _CAT_LEAVES) | (r2c == _CAT_WOOD))
                ).astype(np.uint16)

            # --- Z 境界チェック ---
            zbi = z_bounds_set.get(lz)
            if zbi is not None:
                bz = oz + lz
                pc = prev1_cat
                cc = row_cat

                # 水面切断
                w_disc_z = ((pc == _CAT_WATER) & (cc == _CAT_AIR)) | (
                    (cc == _CAT_WATER) & (pc == _CAT_AIR)
                )
                if np.any(w_disc_z):
                    for lx in np.flatnonzero(w_disc_z):
                        water_discontinuities += 1
                        _record(
                            "WATER_DISCONTINUITY",
                            "z",
                            bz,
                            Vec3(ox + int(lx), wy, bz),
                            f"Z境界 z={bz} で水面と空気が直接断絶しています",
                        )

                # 空中浮遊ブロック（Z 境界前後行）
                if ly > 0:
                    pp_y = prev_y_cat[lz - 1]
                    pc_y = prev_y_cat[lz]
                    fl_p = ((pc == _CAT_TERRAIN_SOLID) & (pp_y == _CAT_AIR)) | (
                        (pc == _CAT_OVERLAY) & (pp_y != _CAT_TERRAIN_SOLID)
                    )
                    fl_c = ((cc == _CAT_TERRAIN_SOLID) & (pc_y == _CAT_AIR)) | (
                        (cc == _CAT_OVERLAY) & (pc_y != _CAT_TERRAIN_SOLID)
                    )
                    if np.any(fl_p):
                        for lx in np.flatnonzero(fl_p):
                            floating_blocks += 1
                            _record(
                                "FLOATING_BLOCK",
                                "z",
                                bz,
                                Vec3(ox + int(lx), wy, bz - 1),
                                f"Z境界前セル ({ox + int(lx)},{wy},{bz - 1}) が直下支持なしで浮遊しています",
                            )
                    if np.any(fl_c):
                        for lx in np.flatnonzero(fl_c):
                            floating_blocks += 1
                            _record(
                                "FLOATING_BLOCK",
                                "z",
                                bz,
                                Vec3(ox + int(lx), wy, bz),
                                f"Z境界後セル ({ox + int(lx)},{wy},{bz}) が直下支持なしで浮遊しています",
                            )

                zb_prev_trunk[zbi] |= prev1_trunk != 0
                zb_curr_trunk[zbi] |= row_trunk != 0
                zb_prev_tree[zbi] |= (pc == _CAT_WOOD) | (pc == _CAT_LEAVES)
                zb_curr_tree[zbi] |= (cc == _CAT_WOOD) | (cc == _CAT_LEAVES)
                if lz >= 2:
                    zb_prev_cut_leaves[zbi] += (
                        (pc == _CAT_LEAVES)
                        & (cc == _CAT_AIR)
                        & ((prev2_cat == _CAT_LEAVES) | (prev2_cat == _CAT_WOOD))
                    ).astype(np.uint16)
                pending_zb_idx = zbi
                pending_zb_curr_cat[:] = cc
                pending_zb_prev_cat[:] = pc

            prev2_cat[:] = prev1_cat
            prev1_cat[:] = row_cat
            prev1_trunk[:] = row_trunk

        prev_y_cat, curr_y_cat = curr_y_cat, prev_y_cat

    # --- Y 走査完了後: 高さ断絶 & 樹木幹/平坦樹冠切断チェック ---
    max_height_delta = 0

    for bi, bx_local in enumerate(x_bounds):
        bx = ox + bx_local
        # 高さ断絶
        deltas = np.abs(
            terrain_top_y[:, bx_local].astype(np.int32)
            - terrain_top_y[:, bx_local - 1].astype(np.int32)
        )
        if deltas.size > 0:
            local_max = int(deltas.max())
            if local_max > max_height_delta:
                max_height_delta = local_max
            bad_z = np.flatnonzero(deltas > max_height_jump)
            for lz in bad_z:
                _record(
                    "HEIGHT_DISCONTINUITY",
                    "x",
                    bx,
                    Vec3(bx, oy + int(terrain_top_y[int(lz), bx_local]), oz + int(lz)),
                    f"X境界 x={bx}, z={oz + int(lz)} で高さ段差 {int(deltas[int(lz)])} > {max_height_jump}",
                )

        # 幹の分断（境界セルに幹があるのに向こう側±1に木部/葉が一切無い）
        for side_label, trunk_arr, opp_tree in (
            ("left", xb_left_trunk[bi], xb_right_tree[bi]),
            ("right", xb_right_trunk[bi], xb_left_tree[bi]),
        ):
            for lz in np.flatnonzero(trunk_arr):
                z0 = max(0, int(lz) - 1)
                z1 = min(sz, int(lz) + 2)
                if not np.any(opp_tree[z0:z1]):
                    severed_trees += 1
                    _record(
                        "SEVERED_TREE",
                        "x",
                        bx,
                        Vec3(bx - 1 if side_label == "left" else bx, oy, oz + int(lz)),
                        f"X境界 x={bx} ({side_label}) の樹木幹が反対側タイルへ連続していません",
                    )

        # 平坦樹冠切断面（3列以上連続して裏打ち葉が境界で切られ、その区間の反対側に葉/木部ゼロ）
        for side_label, cut_arr, opp_tree in (
            ("left", xb_left_cut_leaves[bi], xb_right_tree[bi]),
            ("right", xb_right_cut_leaves[bi], xb_left_tree[bi]),
        ):
            severed_trees += _detect_flat_canopy_cuts(
                cut_arr,
                opp_tree,
                axis="x",
                bcoord=bx,
                fixed_y=oy,
                other_origin=oz,
                side_label=side_label,
                record_fn=_record,
            )

    for zbi, bz_local in enumerate(z_bounds):
        bz = oz + bz_local
        deltas = np.abs(
            terrain_top_y[bz_local, :].astype(np.int32)
            - terrain_top_y[bz_local - 1, :].astype(np.int32)
        )
        if deltas.size > 0:
            local_max = int(deltas.max())
            if local_max > max_height_delta:
                max_height_delta = local_max
            bad_x = np.flatnonzero(deltas > max_height_jump)
            for lx in bad_x:
                _record(
                    "HEIGHT_DISCONTINUITY",
                    "z",
                    bz,
                    Vec3(ox + int(lx), oy + int(terrain_top_y[bz_local, int(lx)]), bz),
                    f"Z境界 z={bz}, x={ox + int(lx)} で高さ段差 {int(deltas[int(lx)])} > {max_height_jump}",
                )

        for side_label, trunk_arr, opp_tree in (
            ("prev", zb_prev_trunk[zbi], zb_curr_tree[zbi]),
            ("curr", zb_curr_trunk[zbi], zb_prev_tree[zbi]),
        ):
            for lx in np.flatnonzero(trunk_arr):
                x0 = max(0, int(lx) - 1)
                x1 = min(sx, int(lx) + 2)
                if not np.any(opp_tree[x0:x1]):
                    severed_trees += 1
                    _record(
                        "SEVERED_TREE",
                        "z",
                        bz,
                        Vec3(ox + int(lx), oy, bz - 1 if side_label == "prev" else bz),
                        f"Z境界 z={bz} ({side_label}) の樹木幹が反対側タイルへ連続していません",
                    )

        for side_label, cut_arr, opp_tree in (
            ("prev", zb_prev_cut_leaves[zbi], zb_curr_tree[zbi]),
            ("curr", zb_curr_cut_leaves[zbi], zb_prev_tree[zbi]),
        ):
            severed_trees += _detect_flat_canopy_cuts(
                cut_arr,
                opp_tree,
                axis="z",
                bcoord=bz,
                fixed_y=oy,
                other_origin=ox,
                side_label=side_label,
                record_fn=_record,
            )

    height_issues = sum(1 for i in issues if i.kind == "HEIGHT_DISCONTINUITY")
    ok = (
        height_issues == 0
        and max_height_delta <= max_height_jump
        and water_discontinuities == 0
        and floating_blocks == 0
        and severed_trees == 0
    )
    return BoundaryContinuityReport(
        ok=ok,
        bounds=bounds,
        tile_size=(tile_x, tile_z),
        x_boundaries_checked=len(x_bounds),
        z_boundaries_checked=len(z_bounds),
        max_height_delta=max_height_delta,
        water_discontinuities=water_discontinuities,
        floating_blocks=floating_blocks,
        severed_trees=severed_trees,
        issues=tuple(issues),
    )


def _detect_flat_canopy_cuts(
    cut_counts: np.ndarray,
    opp_tree: np.ndarray,
    *,
    axis: Literal["x", "z"],
    bcoord: int,
    fixed_y: int,
    other_origin: int,
    side_label: str,
    record_fn: object,
) -> int:
    """境界線上で連続した平坦樹冠切断面（向こう側に葉/木部が一切無い断絶）を検出する。"""
    n = len(cut_counts)
    found = 0
    i = 0
    while i < n:
        if cut_counts[i] >= 3 and not opp_tree[i]:
            start = i
            total = 0
            while i < n and cut_counts[i] >= 3 and not opp_tree[i]:
                total += int(cut_counts[i])
                i += 1
            run_len = i - start
            # 自然な楕円体接面を避け、4 列以上・各列3段以上・計 22 セル以上の平坦切断面を検出
            if run_len >= 4 and total >= 22:
                found += 1
                mid = other_origin + (start + i) // 2
                pos = Vec3(bcoord, fixed_y, mid) if axis == "x" else Vec3(mid, fixed_y, bcoord)
                record_fn(  # type: ignore[operator]
                    "SEVERED_TREE",
                    axis,
                    bcoord,
                    pos,
                    f"{axis.upper()}境界 {axis}={bcoord} ({side_label}) で樹冠が平坦切断されています (幅={run_len}, セル={total})",
                )
        else:
            i += 1
    return found
