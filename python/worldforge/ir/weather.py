"""Ported/Adapted from mc-blueprint/src/mcblueprint/weather.py (MIT License).

バグ修正版ストリーミング風化エンジン（WF-12）。
``required_halo``＋snapshot→core 一括反映設計（チャンク境界での完全一致）を継承しつつ、
以下を修正・拡張している:
1. ``age == 0.0`` 劣化ゼロ保証（即時短絡＋全強度式の ``age * amount * (...)`` 乗算ゲート化）
2. ``randomness`` 正バイアス廃止＋空間相関化（ゼロ平均 3D fBm 乗算変調 ``clip(I * (1 + r * s_fBm), 0, 1)``）
3. 壁面から下方向へ連続垂下する支持付きツタ（空中浮遊断片ツタを禁止）
4. 銅ブロックの風化遷移（既定 ``waxed_*``、``allow_unwaxed=False``）および ``sourceId``・形状/プロパティ 100% 保持
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.special import erf

from worldforge.blockdata.classification import (
    copper_oxidation_chain,
    copper_oxidation_stage,
)
from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.blockdata.physical import get_default_physical_shape_registry, physical_shape_for_state
from worldforge.contracts.types import FACE_INDEX, OPPOSITE_FACE, BlockPhysicalShape
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.distance_fields import (
    compute_exposure_mask,
    compute_ground_distance_factor,
    compute_water_distances,
    compute_water_proximity_factor,
)
from worldforge.ir.shaders import _placement_candidate, is_shape_and_property_compatible
from worldforge.ir.terrain import fbm_3d
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.spool import RegionTile
from worldforge.storage.volume import BlockVolume, CellAttributes, RegionVolume, Volume

_AIR = BlockState("minecraft:air")
_AIR_IDS: frozenset[str] = frozenset({"minecraft:air", "minecraft:cave_air", "minecraft:void_air"})
_WATER_IDS: frozenset[str] = frozenset({"minecraft:water", "minecraft:flowing_water"})
_NON_SOLID_IDS: frozenset[str] = _AIR_IDS | _WATER_IDS

_DIRT_LIKE: frozenset[str] = frozenset(
    {
        "dirt",
        "grass_block",
        "coarse_dirt",
        "rooted_dirt",
        "podzol",
        "mycelium",
        "mud",
        "moss_block",
        "pale_moss_block",
    }
)

# 6 近傍（shaders._NEIGHBORS と同じ bit 順）
_NEIGHBORS: tuple[tuple[Vec3, str], ...] = (
    (Vec3(1, 0, 0), "east"),
    (Vec3(-1, 0, 0), "west"),
    (Vec3(0, 1, 0), "up"),
    (Vec3(0, -1, 0), "down"),
    (Vec3(0, 0, 1), "south"),
    (Vec3(0, 0, -1), "north"),
)

_HORIZONTAL_NEIGHBORS: tuple[tuple[Vec3, str], ...] = (
    (Vec3(1, 0, 0), "east"),
    (Vec3(-1, 0, 0), "west"),
    (Vec3(0, 0, 1), "south"),
    (Vec3(0, 0, -1), "north"),
)

# オフライン環境でも動作する標準バニラ風化遷移テーブル（BlockData に遷移定義があればそちらを優先）
_DEFAULT_WEATHERING_TRANSITIONS: Mapping[str, Mapping[str, str]] = {
    "minecraft:cobblestone": {"moss": "minecraft:mossy_cobblestone"},
    "minecraft:cobblestone_stairs": {"moss": "minecraft:mossy_cobblestone_stairs"},
    "minecraft:cobblestone_slab": {"moss": "minecraft:mossy_cobblestone_slab"},
    "minecraft:cobblestone_wall": {"moss": "minecraft:mossy_cobblestone_wall"},
    "minecraft:stone_bricks": {
        "moss": "minecraft:mossy_stone_bricks",
        "crack": "minecraft:cracked_stone_bricks",
    },
    "minecraft:stone_brick_stairs": {"moss": "minecraft:mossy_stone_brick_stairs"},
    "minecraft:stone_brick_slab": {"moss": "minecraft:mossy_stone_brick_slab"},
    "minecraft:stone_brick_wall": {"moss": "minecraft:mossy_stone_brick_wall"},
    "minecraft:deepslate_bricks": {"crack": "minecraft:cracked_deepslate_bricks"},
    "minecraft:deepslate_tiles": {"crack": "minecraft:cracked_deepslate_tiles"},
    "minecraft:polished_blackstone_bricks": {"crack": "minecraft:cracked_polished_blackstone_bricks"},
    "minecraft:nether_bricks": {"crack": "minecraft:cracked_nether_bricks"},
}

# 2 オクターブ 3D 勾配 fBm の標準偏差（正規 CDF で対称一様化するための係数）
_FBM_3D_SIGMA = 0.245
_DEFAULT_VINE_MAX_LENGTH = 4
_DEFAULT_NOISE_WAVELENGTH = 8.0


def _unit(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"weathering.{name} は有限の数値が必要です")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"weathering.{name} は 0..1 の範囲が必要です")
    return float(value)


def _non_negative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"weathering.{name} は 0 以上の整数が必要です")
    return value


def estimate_weather_memory(cell_count: int) -> int:
    """Weather 処理の作業領域バイト数概算を返す。"""
    # blocks/attrs/source_ids + 距離場 + 露出 + 空間ノイズ配列群（約 40 bytes/cell）
    return int(cell_count) * 40


def _coord_hash_unit(seed: int, x: int, y: int, z: int, salt: str) -> float:
    """世界座標とシードから決定論的 ``[0, 1)`` 値を生成する（ストランド長など補助用途）。"""
    payload = f"{seed}:{salt}:{x},{y},{z}".encode("ascii")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") / float(1 << 64)


def _fbm_to_uniform_01(noise: np.ndarray) -> np.ndarray:
    """ゼロ平均対称 3D fBm を正規 CDF により ``[0, 1)`` へ対称写像する（平均 0.5・正バイアスなし）。"""
    u = 0.5 * (1.0 + erf(noise.astype(np.float64) / (_FBM_3D_SIGMA * math.sqrt(2.0))))
    return np.clip(u, 0.0, np.nextafter(1.0, 0.0)).astype(np.float32)


def _resolve_weathering_map(
    block_id: str,
    *,
    block_data: Mapping[str, Any] | None = None,
) -> Mapping[str, str]:
    if block_data is not None:
        raw = block_data.get("blocks", {}).get(block_id)
        if isinstance(raw, Mapping) and isinstance(raw.get("weathering"), Mapping):
            return raw["weathering"]
    return _DEFAULT_WEATHERING_TRANSITIONS.get(block_id, {})


def required_halo(config: Mapping[str, Any]) -> int:
    """weathering 設定がタイル分割時に参照する最大 halo 半径を返す。"""
    moss = config.get("moss", {})
    cracks = config.get("cracks", {})
    oxidation = config.get("oxidation", {})

    water = _non_negative_int(
        moss.get("water_proximity", {}).get("radius", 0),
        "moss.water_proximity.radius",
    )
    ground = _non_negative_int(
        moss.get("ground_proximity", {}).get("height", 0),
        "moss.ground_proximity.height",
    )
    ox_water = _non_negative_int(
        oxidation.get("water_radius", 0),
        "oxidation.water_radius",
    )
    vine_max_len = _non_negative_int(
        config.get("vine_max_length", _DEFAULT_VINE_MAX_LENGTH),
        "vine_max_length",
    )
    vegetation = _unit(config.get("vegetation", 0.0), "vegetation")
    missing = _unit(config.get("missing_blocks", 0.0), "missing_blocks")
    vine_halo = (vine_max_len + (1 if missing > 0.0 else 0)) if vegetation > 0.0 else 0
    if vegetation > 0.0 and missing > 0.0:
        vine_halo = max(vine_halo, 2)

    needs_exposure = bool(
        vegetation > 0.0
        or missing > 0.0
        or moss.get("north_facing", 0)
        or cracks.get("amount", 0)
        or oxidation.get("amount", 0)
    )
    return max(water, ground, ox_water, vine_halo, 1 if needs_exposure else 0)


def _to_region_tile(target: RegionTile | Volume) -> tuple[RegionTile, BlockVolume | None]:
    if isinstance(target, RegionTile):
        return target, None
    if isinstance(target, RegionVolume):
        return RegionTile(target.region, target, target.region), None
    bounds = target.bounds()
    if bounds is None:
        empty = RegionVolume(AABB(Vec3(0, 0, 0), Vec3(0, 0, 0)))
        return RegionTile(empty.region, empty, empty.region), target
    return RegionTile(bounds, target.crop(bounds), bounds), target


def _is_vacant(volume: RegionVolume, pos: Vec3) -> bool:
    state = volume.get(pos)
    if state is None:
        return True
    return state == _AIR and volume.attributes(pos).operation is None


def _is_protected_block(state: BlockState, attr: CellAttributes) -> bool:
    return attr.role in ("floor", "path") or state.id.endswith(("_stairs", "_door"))


def _is_valid_vine_support(
    volume: RegionVolume,
    support_pos: Vec3,
    removed: set[Vec3],
    face: str,
    physical_shapes: Mapping[str, BlockPhysicalShape],
) -> bool:
    if support_pos in removed:
        return False
    state = volume.get(support_pos)
    if state is None or state.id in _NON_SOLID_IDS:
        return False
    attr = volume.attributes(support_pos)
    if attr.reserved is not None or _is_protected_block(state, attr):
        return False
    # 葉・ツタ・草など非固体植物へは壁アンカーを作らない
    if state.id in {"minecraft:vine", "minecraft:short_grass", "minecraft:fern"}:
        return False
    shape = physical_shape_for_state(state, runtime_shapes=physical_shapes)
    return shape.sturdy_faces[FACE_INDEX[OPPOSITE_FACE[face]]]


def _is_walkway_below(volume: RegionVolume, pos: Vec3) -> bool:
    below_pos = pos + Vec3(0, -1, 0)
    below = volume.get(below_pos)
    below_attr = volume.attributes(below_pos)
    return bool(
        below_attr.role in ("floor", "path")
        or (below is not None and below.id.endswith(("_stairs", "_door")))
    )


def apply_weather(
    region: RegionTile | Volume,
    block_index: BlockIndex | None = None,
    *,
    seed: int,
    config: Mapping[str, Any],
    ground_height: int | Mapping[tuple[int, int], int] = 0,
    randomness: float = 0.0,
    max_memory_mb: float = 2048.0,
    block_data: Mapping[str, Any] | None = None,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    constraints: PlacementConstraints | None = None,
) -> tuple[dict[str, Any], ...]:
    """snapshot から空間相関風化候補を決定し、core へ一括反映する。

    - ``age == 0.0`` の場合は即時短絡し、1 ブロックも変更しない。
    - ``randomness`` はゼロ平均 3D fBm による乗算変調 ``clip(I * (1 + r * s_fBm), 0, 1)`` とし、
      正バイアスおよびゴマ塩ノイズを排除する。
    - 銅ブロックの風化遷移は既定で ``waxed_*``（``allow_unwaxed=False``）を遵守する。
      配置制約を指定した場合は ``use_degrading_blocks`` を優先し、禁止・配置条件を満たす遷移だけを適用する。
    - 全置換で形状クラス・向き/状態プロパティ・``sourceId``・``CellAttributes`` を保持する。
    """
    tile, source_block_vol = _to_region_tile(region)
    volume = tile.volume

    age = _unit(config.get("age", 0.0), "age")
    randomness_val = _unit(randomness, "randomness")
    if (
        isinstance(max_memory_mb, bool)
        or not isinstance(max_memory_mb, int | float)
        or not math.isfinite(max_memory_mb)
        or max_memory_mb <= 0.0
    ):
        raise ValueError("max_memory_mb は有限の正数が必要です")
    if estimate_weather_memory(volume.region.volume) > max_memory_mb * 1024 * 1024:
        raise WorldForgeError("Weather の作業領域が max_memory_mb 上限に収まりません")

    moss = config.get("moss", {})
    cracks = config.get("cracks", {})
    oxidation = config.get("oxidation", {})
    water = moss.get("water_proximity", {})
    ground = moss.get("ground_proximity", {})

    moss_amount = _unit(moss.get("amount", 0.0), "moss.amount")
    crack_amount = _unit(cracks.get("amount", 0.0), "cracks.amount")
    missing_amount = _unit(config.get("missing_blocks", 0.0), "missing_blocks")
    vegetation_amount = _unit(config.get("vegetation", 0.0), "vegetation")
    ox_amount = _unit(oxidation.get("amount", 0.0), "oxidation.amount")
    allow_unwaxed = (
        bool(oxidation.get("allow_unwaxed", False)) if constraints is None else constraints.use_degrading_blocks
    )

    water_weight = _unit(water.get("weight", 0.0), "moss.water_proximity.weight")
    ground_weight = _unit(ground.get("weight", 0.0), "moss.ground_proximity.weight")
    north_weight = _unit(moss.get("north_facing", 0.0), "moss.north_facing")
    crack_exposure = _unit(cracks.get("exposure", 0.0), "cracks.exposure")
    ox_water_weight = _unit(oxidation.get("water_weight", 0.0), "oxidation.water_weight")
    ox_top_weight = _unit(oxidation.get("top_exposure", 0.0), "oxidation.top_exposure")

    water_radius = _non_negative_int(water.get("radius", 0), "moss.water_proximity.radius")
    ground_range = _non_negative_int(ground.get("height", 0), "moss.ground_proximity.height")
    ox_water_radius = _non_negative_int(oxidation.get("water_radius", 0), "oxidation.water_radius")
    vine_max_length = _non_negative_int(
        config.get("vine_max_length", _DEFAULT_VINE_MAX_LENGTH),
        "vine_max_length",
    )

    wavelength = float(config.get("noise_wavelength", _DEFAULT_NOISE_WAVELENGTH))
    if not (6.0 <= wavelength <= 14.0):
        raise ValueError(f"weathering.noise_wavelength は 6..14 の範囲が必要です: {wavelength}")

    # バグ1修正: age <= 0.0 なら即時短絡し、1ブロックも変化させない
    if age <= 0.0:
        return ()
    if (
        moss_amount <= 0.0
        and crack_amount <= 0.0
        and missing_amount <= 0.0
        and vegetation_amount <= 0.0
        and ox_amount <= 0.0
    ):
        return ()

    index = default_block_index() if block_index is None else block_index
    bounds = volume.region
    core = tile.core
    world_bounds = tile.world_bounds or bounds

    # ツタ垂下・隣接支持のため、評価範囲を core から周囲拡張（volume.region でクリップ）
    y_up_margin = max(1, vine_max_length if vegetation_amount > 0.0 else 0)
    check_min = Vec3.max(core.min - Vec3(1, 1, 1), bounds.min)
    check_max = Vec3.min(core.max + Vec3(1, y_up_margin, 1), bounds.max)
    check_box = AABB(check_min, check_max)
    check_size = check_box.size

    max_water_r = max(water_radius, ox_water_radius)
    water_distances = compute_water_distances(volume, max_water_r) if max_water_r > 0 else None
    exposure = compute_exposure_mask(volume, world_bounds)

    # 世界座標 3D 配列でゼロ平均 fBm 変調場 & 空間相関しきい値場を一括生成
    ys = (np.arange(check_size.y, dtype=np.float32) + float(check_min.y))[:, None, None]
    zs = (np.arange(check_size.z, dtype=np.float32) + float(check_min.z))[None, :, None]
    xs = (np.arange(check_size.x, dtype=np.float32) + float(check_min.x))[None, None, :]

    s_mod_moss = fbm_3d(xs, ys, zs, seed=seed + 0x101, octaves=2, wavelength=wavelength)
    s_mod_crack = fbm_3d(xs, ys, zs, seed=seed + 0x202, octaves=2, wavelength=wavelength)
    s_mod_ox = fbm_3d(xs, ys, zs, seed=seed + 0x303, octaves=2, wavelength=wavelength)
    s_mod_veg = fbm_3d(xs, ys, zs, seed=seed + 0x404, octaves=2, wavelength=wavelength)
    s_mod_miss = fbm_3d(xs, ys, zs, seed=seed + 0x505, octaves=2, wavelength=wavelength)

    u_moss = _fbm_to_uniform_01(fbm_3d(xs, ys, zs, seed=seed + 0x1101, octaves=2, wavelength=wavelength))
    u_crack = _fbm_to_uniform_01(fbm_3d(xs, ys, zs, seed=seed + 0x1202, octaves=2, wavelength=wavelength))
    u_ox = _fbm_to_uniform_01(fbm_3d(xs, ys, zs, seed=seed + 0x1303, octaves=2, wavelength=wavelength))
    u_veg = _fbm_to_uniform_01(fbm_3d(xs, ys, zs, seed=seed + 0x1404, octaves=2, wavelength=wavelength))
    u_miss = _fbm_to_uniform_01(fbm_3d(xs, ys, zs, seed=seed + 0x1505, octaves=2, wavelength=wavelength))

    def _modulate(intensity: float, s_fbm: float) -> float:
        if intensity <= 0.0:
            return 0.0
        return float(max(0.0, min(1.0, intensity * (1.0 + randomness_val * s_fbm))))

    solid_updates: list[tuple[Vec3, BlockState, CellAttributes, str | None]] = []
    removed: set[Vec3] = set()
    diagnostics: list[dict[str, Any]] = []

    # Pass 1: 固体ブロックの苔・ひび・銅酸化・欠け評価（snapshot 読み取りのみ）
    if physical_shapes is None:
        physical_shapes = get_default_physical_shape_registry()
    for wy in range(check_min.y, check_max.y + 1):
        ly = wy - check_min.y
        for wz in range(check_min.z, check_max.z + 1):
            lz = wz - check_min.z
            for wx in range(check_min.x, check_max.x + 1):
                lx = wx - check_min.x
                pos = Vec3(wx, wy, wz)
                original = volume.get(pos)
                if original is None or original.id in _NON_SOLID_IDS:
                    continue

                attr = volume.attributes(pos)
                reserved = attr.reserved
                if reserved == "circulation":
                    continue
                if reserved == "structure" and attr.owner is None:
                    continue

                vol_idx = volume._offset(pos)
                flags = int(exposure[vol_idx])
                north_exposed = bool(flags & (1 << 5))
                top_exposed = bool(flags & (1 << 2))
                side_exposed = bool(flags & ((1 << 0) | (1 << 1) | (1 << 4) | (1 << 5)))
                crack_surface_exposed = top_exposed or side_exposed

                water_factor = 0.0
                if water_distances is not None and water_radius > 0:
                    dist = int(water_distances[vol_idx])
                    water_factor = water_weight * compute_water_proximity_factor(dist, water_radius)

                base_y = (
                    int(ground_height[(wx, wz)])
                    if isinstance(ground_height, Mapping)
                    else int(ground_height)
                )
                ground_factor = ground_weight * compute_ground_distance_factor(wy, base_y, ground_range)

                # すべての強度式を age * amount * (...) の乗算ゲートとする
                moss_base = min(
                    1.0,
                    age
                    * moss_amount
                    * (1.0 + water_factor + ground_factor + (north_weight if north_exposed else 0.0)),
                )
                crack_base = min(
                    1.0,
                    age
                    * crack_amount
                    * (1.0 + (crack_exposure if crack_surface_exposed else 0.0)),
                )
                moss_prob = _modulate(moss_base, float(s_mod_moss[ly, lz, lx]))
                crack_prob = _modulate(crack_base, float(s_mod_crack[ly, lz, lx]))

                target = original
                transitions = _resolve_weathering_map(original.id, block_data=block_data)
                moss_id = transitions.get("moss")
                crack_id = transitions.get("crack")
                if constraints is not None:
                    moss_state = _placement_candidate(
                        BlockState(moss_id, original.properties), pos, volume, index, constraints,
                    ) if moss_id else None
                    crack_state = _placement_candidate(
                        BlockState(crack_id, original.properties), pos, volume, index, constraints,
                    ) if crack_id else None
                    moss_id = moss_state.id if moss_state is not None else None
                    crack_id = crack_state.id if crack_state is not None else None

                can_moss = reserved is None
                can_crack = reserved != "structure" or bool(crack_id)
                moss_hit = (
                    can_moss
                    and bool(moss_id)
                    and moss_prob > 0.0
                    and float(u_moss[ly, lz, lx]) < moss_prob
                )
                crack_hit = (
                    can_crack
                    and bool(crack_id)
                    and crack_prob > 0.0
                    and float(u_crack[ly, lz, lx]) < crack_prob
                )

                selected_id: str | None = None
                if moss_hit and (not crack_hit or moss_prob >= crack_prob):
                    selected_id = moss_id
                elif crack_hit:
                    selected_id = crack_id

                if selected_id is not None:
                    if is_shape_and_property_compatible(
                        original,
                        selected_id,
                        block_index=index,
                        block_data=block_data,
                    ):
                        target = BlockState(selected_id, original.properties)
                    else:
                        diagnostics.append(
                            {
                                "code": "weather_transition",
                                "position": pos.to_list(),
                                "source": original.to_string(),
                                "target": BlockState(selected_id, original.properties).to_string(),
                            }
                        )

                # 銅ブロックの風化遷移（既定 waxed_*、allow_unwaxed=False）
                if target == original and ox_amount > 0.0:
                    stage_info = copper_oxidation_stage(original.id)
                    if stage_info is not None:
                        ox_chain = copper_oxidation_chain(original.id, waxed=not allow_unwaxed)
                        if ox_chain is not None:
                            ox_water_f = 0.0
                            if water_distances is not None and ox_water_radius > 0:
                                dist = int(water_distances[vol_idx])
                                ox_water_f = ox_water_weight * compute_water_proximity_factor(
                                    dist, ox_water_radius
                                )
                            ox_base = min(
                                1.0,
                                age
                                * ox_amount
                                * (1.0 + ox_water_f + (ox_top_weight if top_exposed else 0.0)),
                            )
                            ox_prob = _modulate(ox_base, float(s_mod_ox[ly, lz, lx]))
                            if ox_prob > 0.0 and float(u_ox[ly, lz, lx]) < ox_prob:
                                stage_names = ("unaffected", "exposed", "weathered", "oxidized")
                                cur_idx = stage_names.index(stage_info[0])
                                # 強度に応じて 1..3 段階進める
                                step = 1 + int(ox_prob * 2.0)
                                next_idx = min(3, max(cur_idx, min(3, cur_idx + step)))
                                cand_id = ox_chain[next_idx]
                                if is_shape_and_property_compatible(
                                    original,
                                    cand_id,
                                    block_index=index,
                                    block_data=block_data,
                                ):
                                    candidate = BlockState(cand_id, original.properties)
                                    if constraints is None:
                                        target = candidate
                                    else:
                                        target = _placement_candidate(
                                            candidate, pos, volume, index, constraints,
                                        ) or original
                        if constraints is not None and target == original:
                            target = _placement_candidate(original, pos, volume, index, constraints) or original

                # 欠け（外壁の非保護ブロックのみ）
                protected = _is_protected_block(original, attr)
                if (
                    reserved is None
                    and not protected
                    and target == original
                    and side_exposed
                    and missing_amount > 0.0
                ):
                    miss_prob = _modulate(min(1.0, age * missing_amount), float(s_mod_miss[ly, lz, lx]))
                    if (
                        miss_prob > 0.0 and float(u_miss[ly, lz, lx]) < miss_prob
                        and (constraints is None or _placement_candidate(_AIR, pos, volume, index, constraints))
                    ):
                        target = _AIR

                if target.id in _AIR_IDS:
                    removed.add(pos)
                if target != original and core.contains(pos):
                    solid_updates.append((pos, target, attr, volume.source_id_at(pos)))

    # Pass 2: 植生（壁面アンカーからの連続垂下ツタ＋地上草、支持確認・非浮遊）
    plant_updates: dict[Vec3, tuple[BlockState, CellAttributes, str | None]] = {}
    if vegetation_amount > 0.0:
        veg_base = min(1.0, age * vegetation_amount)

        # 上から走査し、壁面支持のあるアンカーから下方向へ連続垂下ツタを生成（x, z は core 内のみ）
        for wy in range(check_max.y, core.min.y - 1, -1):
            ly = wy - check_min.y
            for wz in range(core.min.z, core.max.z + 1):
                lz = wz - check_min.z
                for wx in range(core.min.x, core.max.x + 1):
                    lx = wx - check_min.x
                    pos = Vec3(wx, wy, wz)
                    if not _is_vacant(volume, pos):
                        continue
                    attr = volume.attributes(pos)
                    if attr.reserved is not None or _is_walkway_below(volume, pos):
                        continue

                    veg_prob = _modulate(veg_base, float(s_mod_veg[ly, lz, lx]))
                    if veg_prob <= 0.0 or float(u_veg[ly, lz, lx]) >= veg_prob:
                        continue

                    # 1. 壁面支持の検索（連続垂下ツタのアンカー）
                    wall_face: str | None = None
                    for offset, face in _HORIZONTAL_NEIGHBORS:
                        if _is_valid_vine_support(volume, pos + offset, removed, face, physical_shapes):
                            wall_face = face
                            break

                    if wall_face is not None and vine_max_length > 0:
                        length_u = _coord_hash_unit(seed, wx, wy, wz, "vine-length")
                        strand_len = 1 + min(
                            vine_max_length - 1,
                            int(length_u * vine_max_length),
                        )
                        vine_state = BlockState.of("minecraft:vine", **{wall_face: "true"})
                        for dy in range(strand_len):
                            cur_pos = Vec3(wx, wy - dy, wz)
                            if not bounds.contains(cur_pos):
                                break
                            if not _is_vacant(volume, cur_pos):
                                break
                            cur_attr = volume.attributes(cur_pos)
                            if cur_attr.reserved is not None or _is_walkway_below(volume, cur_pos):
                                break
                            if constraints is not None and _placement_candidate(
                                vine_state, cur_pos, volume, index, constraints,
                            ) is None:
                                break
                            # 各セルは壁面支持または直上ツタの連続支持が保証されている
                            if core.contains(cur_pos):
                                # 重なった垂下列では各列の付着方向を途切れさせない。
                                previous = plant_updates.get(cur_pos)
                                plant_updates[cur_pos] = (
                                    previous[0].with_property(wall_face, "true") if previous else vine_state,
                                    cur_attr,
                                    volume.source_id_at(cur_pos),
                                )
                        continue

                    # 2. 土系地面上の草・シダ（core 内かつ真下が有効な土系支持）
                    if not core.contains(pos) or pos in plant_updates:
                        continue
                    below_pos = pos + Vec3(0, -1, 0)
                    if below_pos in removed:
                        continue
                    below_state = volume.get(below_pos)
                    below_attr = volume.attributes(below_pos)
                    if (
                        below_state is not None
                        and below_attr.reserved is None
                        and below_state.id.removeprefix("minecraft:") in _DIRT_LIKE
                    ):
                        pick = _coord_hash_unit(seed, wx, wy, wz, "ground-plant")
                        plant_id = "minecraft:short_grass" if pick < 0.65 else "minecraft:fern"
                        plant = BlockState(plant_id)
                        if constraints is not None and _placement_candidate(
                            plant, pos, volume, index, constraints,
                        ) is None:
                            continue
                        plant_updates[pos] = (
                            plant,
                            attr,
                            volume.source_id_at(pos),
                        )

    # core への一括反映（sourceId と CellAttributes を保持）
    for pos, state, attr, sid in solid_updates:
        volume.set(pos, state, attr, source_id=sid)
        if source_block_vol is not None:
            source_block_vol.set(pos, state, attr, source_id=sid)
    for pos, (state, attr, sid) in plant_updates.items():
        volume.set(pos, state, attr, source_id=sid)
        if source_block_vol is not None:
            source_block_vol.set(pos, state, attr, source_id=sid)

    return tuple(diagnostics)
