"""空間相関 MaterialShader（WF-12）。

3D 低周波空間相関ノイズ（2オクターブ fBm、波長 6..14 マス）と環境勾配
（接地/基礎湿気・水際隣接・上面露出/法線・高さグラデーション）を統合し、
ゴマ塩ノイズにならない面クラスタ混色と 100% 形状・プロパティ保存置換を提供する。
銅系ブロックの 4 段階酸化ブレンドは既定で ``waxed_*`` を出力する。
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from worldforge.blockdata.classification import (
    _material,
    _shape_and_base,
    copper_oxidation_chain,
    copper_oxidation_stage,
)
from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.blockdata.sidecar import DEFAULT_EXCLUDE_TAGS, _extract_context_tags
from worldforge.contracts.types import FACE_ORDER
from worldforge.ir.terrain import fbm_3d
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.spool import RegionTile
from worldforge.storage.volume import BlockVolume, RegionVolume, Volume

_DEFAULT_BUILDING_PRESETS_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "shaders" / "building_presets.json"
)

_AIR_IDS: frozenset[str] = frozenset({"minecraft:air", "minecraft:cave_air", "minecraft:void_air"})
_WATER_IDS: frozenset[str] = frozenset({"minecraft:water", "minecraft:flowing_water"})
_FANTASY_TAGS: frozenset[str] = frozenset({"NETHER", "END_FANTASY"})
_END_GRAIN_WOOD_SUFFIXES: tuple[str, ...] = ("_log", "_stem")
_SIX_SIDED_WOOD_SUFFIXES: tuple[str, ...] = ("_wood", "_hyphae")
_AXIS_WOOD_SUFFIXES: tuple[str, ...] = ("_log", "_wood", "_stem", "_hyphae")
_STRUCTURAL_AXIS_ROLES: frozenset[str] = frozenset({"pillar", "beam", "trim"})

# 6 近傍（bit 番号順）
_NEIGHBORS: tuple[tuple[Vec3, str], ...] = (
    (Vec3(1, 0, 0), "east"),
    (Vec3(-1, 0, 0), "west"),
    (Vec3(0, 1, 0), "up"),
    (Vec3(0, -1, 0), "down"),
    (Vec3(0, 0, 1), "south"),
    (Vec3(0, 0, -1), "north"),
)


def normalize_block_id(block_id: str) -> str:
    """名前空間省略 ID を ``minecraft:`` 付きへ正規化する。"""
    if ":" in block_id:
        return block_id
    return f"minecraft:{block_id}"


def resolve_block_shape(
    block_id: str,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> str:
    """BlockData v3 または分類器からブロックの形状クラスを返す。"""
    full_id = normalize_block_id(block_id)
    if block_data is not None:
        raw = block_data.get("blocks", {}).get(full_id)
        if isinstance(raw, Mapping) and "shape" in raw:
            return str(raw["shape"])
    if block_index is not None:
        rec = block_index.get(full_id)
        if rec is not None:
            return rec.shape
    path = full_id.partition(":")[2]
    shape, _ = _shape_and_base(path)
    return shape


def resolve_block_tags(
    block_id: str,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> frozenset[str]:
    """BlockData v3 またはサイドカー分類器からブロックのコンテキストタグ集合を返す。"""
    full_id = normalize_block_id(block_id)
    if block_data is not None:
        raw = block_data.get("blocks", {}).get(full_id)
        if isinstance(raw, Mapping) and "contextTags" in raw:
            return frozenset(str(t) for t in raw["contextTags"])
    if block_index is not None:
        rec = block_index.get(full_id)
        if rec is not None:
            return frozenset(rec.context_tags)
    path = full_id.partition(":")[2]
    shape, _ = _shape_and_base(path)
    material = _material(path, set())
    return frozenset(_extract_context_tags(path, shape, material))


def is_block_excluded(
    block_id: str,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
    allow_fantasy: bool = False,
    exclude_tags: frozenset[str] = DEFAULT_EXCLUDE_TAGS,
) -> bool:
    """``infested_*`` および ``DEFAULT_EXCLUDE_TAGS`` に該当するブロックを判定する。"""
    full_id = normalize_block_id(block_id)
    path = full_id.partition(":")[2]
    if path.startswith("infested_"):
        return True
    effective = set(exclude_tags)
    if allow_fantasy:
        effective -= _FANTASY_TAGS
    tags = resolve_block_tags(full_id, block_index=block_index, block_data=block_data)
    return bool(tags & effective)


def is_shape_and_property_compatible(
    original: BlockState,
    candidate_id: str,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
    allow_fantasy: bool = False,
) -> bool:
    """置換先が除外タグ非該当・形状クラス完全一致・全状態プロパティ保存を満たすか検証する。"""
    cand_id = normalize_block_id(candidate_id)
    if block_data is not None:
        raw = block_data.get("blocks", {}).get(cand_id)
        if not isinstance(raw, Mapping):
            return False
        props_spec = raw.get("properties", {})
    else:
        if block_index is None:
            block_index = default_block_index()
        rec = block_index.get(cand_id)
        if rec is None:
            return False
        props_spec = rec.properties
    if is_block_excluded(
        cand_id,
        block_index=block_index,
        block_data=block_data,
        allow_fantasy=allow_fantasy,
    ):
        return False

    src_shape = resolve_block_shape(
        original.id, block_index=block_index, block_data=block_data
    )
    dst_shape = resolve_block_shape(
        cand_id, block_index=block_index, block_data=block_data
    )
    return src_shape == dst_shape and all(
        key in props_spec and val in props_spec[key] for key, val in original.properties
    )


def derive_shape_variant_id(
    full_block_id: str,
    target_shape: str,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> str | None:
    """フルブロック ID から同一ファミリーの指定形状バリアント ID を導出する。"""
    cand_id = normalize_block_id(full_block_id)
    if block_index is None and block_data is None:
        block_index = default_block_index()
    if target_shape == "full":
        if block_data is not None:
            return cand_id if cand_id in block_data.get("blocks", {}) else None
        return cand_id if block_index is not None and cand_id in block_index else None

    # BlockData / BlockIndex のファミリー表を優先参照
    if block_data is not None:
        blocks = block_data.get("blocks", {})
        raw = blocks.get(cand_id)
        if isinstance(raw, Mapping):
            fam = raw.get("family")
            if fam:
                variant = block_data.get("families", {}).get(fam, {}).get(target_shape)
                if isinstance(variant, str) and variant in blocks:
                    return variant
        return None
    if block_index is not None:
        rec = block_index.get(cand_id)
        if rec is not None and target_shape in rec.family_variants:
            variant = rec.family_variants[target_shape]
            return variant if variant in block_index else None

    return None


def _spatial_fbm_unit(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    seed: int,
    wavelength: float,
    octaves: int = 2,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
) -> np.ndarray:
    """ゼロ平均 3D fBm を滑らかに ``[0, 1)`` へ写像する（世界座標決定論）。"""
    raw = fbm_3d(
        x,
        y,
        z,
        seed=seed,
        octaves=octaves,
        wavelength=wavelength,
        persistence=persistence,
        lacunarity=lacunarity,
    )
    # 2オクターブ 3D 勾配ノイズ（標準偏差 ~0.24）を広域 [0, 1) に展開
    mapped = 0.5 * (1.0 + np.tanh(raw * 2.5))
    return np.clip(mapped, 0.0, np.nextafter(np.float32(1.0), np.float32(0.0))).astype(
        np.float32, copy=False
    )


def _compute_water_distances(volume: RegionVolume, radius: int) -> np.ndarray | None:
    """6近傍 L1 水距離場を計算する（半径上限 ``radius``）。"""
    if radius <= 0:
        return None
    limit = min(radius, sum(n - 1 for n in volume._blocks.shape))
    water_mask = np.array(
        [state is not None and state.id in _WATER_IDS for state in volume._palette],
        dtype=bool,
    )
    sources = water_mask[volume._blocks]
    if not np.any(sources):
        return None
    distances = np.full(
        volume._blocks.shape,
        limit + 1,
        dtype=np.min_scalar_type(limit + 2),
    )
    distances[sources] = 0
    for axis in range(3):
        rows = np.moveaxis(distances, axis, 0)
        for i in range(1, len(rows)):
            np.minimum(rows[i], rows[i - 1] + 1, out=rows[i])
        for i in range(len(rows) - 2, -1, -1):
            np.minimum(rows[i], rows[i + 1] + 1, out=rows[i])
    return distances


def _compute_exposure_mask(volume: RegionVolume, world_bounds: AABB) -> np.ndarray:
    """6方向の空気露出ビットマスク（``_NEIGHBORS`` 順）を算出する。"""
    blocks = volume._blocks
    air = np.array(
        [state is None or state.id in _AIR_IDS for state in volume._palette],
        dtype=bool,
    )[blocks]
    exposure = np.zeros(blocks.shape, dtype=np.uint8)
    bounds = volume.region
    coords = (
        np.arange(bounds.min.x, bounds.max.x + 1)[None, None, :],
        np.arange(bounds.min.y, bounds.max.y + 1)[:, None, None],
        np.arange(bounds.min.z, bounds.max.z + 1)[None, :, None],
    )
    for bit, (offset, _) in enumerate(_NEIGHBORS):
        axis = 2 if offset.x else 0 if offset.y else 1
        step = offset.x or offset.y or offset.z
        cur: list[slice] = [slice(None)] * 3
        adj: list[slice] = [slice(None)] * 3
        cur[axis] = slice(None, -1) if step > 0 else slice(1, None)
        adj[axis] = slice(1, None) if step > 0 else slice(None, -1)
        exposure[tuple(cur)] |= air[tuple(adj)].astype(np.uint8) << bit

        inside = np.ones(blocks.shape, dtype=bool)
        for i, vals in enumerate(coords):
            inside &= (vals + offset[i] >= world_bounds.min[i]) & (
                vals + offset[i] <= world_bounds.max[i]
            )
        exposure[~inside] |= np.uint8(1 << bit)
    return exposure


@dataclass(frozen=True, slots=True)
class CopperOxidationRule:
    """銅系ブロックの 4 段階酸化ブレンド規則（既定で ``waxed_*`` を出力）。"""

    intensity: float = 0.6
    waxed: bool = True
    top_exposure_boost: float = 0.25
    water_boost: float = 0.30
    water_radius: int = 4
    height_boost: float = 0.10
    noise_weight: float = 0.45
    stage_thresholds: tuple[float, float, float] = (0.25, 0.55, 0.80)

    def __post_init__(self) -> None:
        if not (0.0 <= self.intensity <= 1.0):
            raise WorldForgeError(f"copper_oxidation.intensity は 0..1 である必要があります: {self.intensity}")
        if self.water_radius < 0:
            raise WorldForgeError("copper_oxidation.water_radius は 0 以上である必要があります")
        if len(self.stage_thresholds) != 3 or not (
            0.0 <= self.stage_thresholds[0] <= self.stage_thresholds[1] <= self.stage_thresholds[2] <= 1.0
        ):
            raise WorldForgeError(
                f"stage_thresholds は 0..1 の昇順 3 要素である必要があります: {self.stage_thresholds}"
            )


@dataclass(frozen=True, slots=True)
class MaterialLayerRule:
    """対象ブロック群へ適用する空間相関クラスタ混色＋環境勾配ルール。"""

    name: str
    target_blocks: tuple[str, ...] = ()
    target_roles: tuple[str, ...] = ()
    base_layers: tuple[tuple[str, float], ...] = ()
    damp_layers: tuple[tuple[str, float], ...] = ()
    top_layers: tuple[tuple[str, float], ...] = ()
    ground_damp_weight: float = 0.0
    ground_damp_height: int = 0
    water_weight: float = 0.0
    water_radius: int = 0
    top_exposure_weight: float = 0.0
    height_gradient_weight: float = 0.0
    height_min: int | None = None
    height_max: int | None = None
    match_family_shapes: bool = True
    copper_oxidation: CopperOxidationRule | None = None

    def __post_init__(self) -> None:
        if self.ground_damp_height < 0 or self.water_radius < 0:
            raise WorldForgeError("ground_damp_height / water_radius は 0 以上である必要があります")
        if not self.base_layers and self.copper_oxidation is None:
            raise WorldForgeError(
                f"ルール {self.name!r} には base_layers または copper_oxidation が必要です"
            )
        for group_name, layers in (
            ("base_layers", self.base_layers),
            ("damp_layers", self.damp_layers),
            ("top_layers", self.top_layers),
        ):
            for bid, w in layers:
                if w <= 0.0:
                    raise WorldForgeError(f"{self.name}.{group_name} の重みは正である必要があります: {bid}")
                if normalize_block_id(bid).partition(":")[2].startswith("infested_"):
                    raise WorldForgeError(f"除外対象ブロックは指定できません: {bid}")

    def matches(
        self, state: BlockState, role: str | None, *,
        block_index: BlockIndex | None = None, block_data: Mapping[str, Any] | None = None,
    ) -> bool:
        if self.target_roles and role not in self.target_roles:
            return False
        if not self.target_blocks:
            if self.copper_oxidation is not None:
                return copper_oxidation_stage(state.id) is not None
            return bool(self.target_roles)
        normalized_targets = {normalize_block_id(t) for t in self.target_blocks}
        if state.id in normalized_targets:
            return True
        if self.match_family_shapes:
            src_shape = resolve_block_shape(state.id, block_index=block_index, block_data=block_data)
            if src_shape != "full":
                for target in normalized_targets:
                    if derive_shape_variant_id(
                        target, src_shape, block_index=block_index, block_data=block_data,
                    ) == state.id:
                        return True
        return False


@dataclass(frozen=True, slots=True)
class MaterialShader:
    """建築向け 3D 空間相関 MaterialShader 定義。"""

    name: str
    rules: tuple[MaterialLayerRule, ...]
    wavelength: float = 10.0
    octaves: int = 2
    persistence: float = 0.5
    lacunarity: float = 2.0
    allow_fantasy: bool = False
    seed_offset: int = 0

    def __post_init__(self) -> None:
        if not (6.0 <= self.wavelength <= 14.0):
            raise WorldForgeError(
                f"MaterialShader の 3D ノイズ波長は 6..14 マスである必要があります: {self.wavelength}"
            )
        if self.octaves < 1:
            raise WorldForgeError(f"octaves は 1 以上である必要があります: {self.octaves}")
        if not self.rules:
            raise WorldForgeError("MaterialShader には 1 つ以上のルールが必要です")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MaterialShader:
        noise = data.get("noise", {})
        rules: list[MaterialLayerRule] = []
        for idx, raw_rule in enumerate(data.get("rules", ())):
            ox_raw = raw_rule.get("copper_oxidation")
            ox_rule: CopperOxidationRule | None = None
            if isinstance(ox_raw, Mapping):
                ox_rule = CopperOxidationRule(
                    intensity=float(ox_raw.get("intensity", 0.6)),
                    waxed=bool(ox_raw.get("waxed", True)),
                    top_exposure_boost=float(ox_raw.get("top_exposure_boost", 0.25)),
                    water_boost=float(ox_raw.get("water_boost", 0.30)),
                    water_radius=int(ox_raw.get("water_radius", 4)),
                    height_boost=float(ox_raw.get("height_boost", 0.10)),
                    noise_weight=float(ox_raw.get("noise_weight", 0.45)),
                    stage_thresholds=tuple(
                        float(v) for v in ox_raw.get("stage_thresholds", (0.25, 0.55, 0.80))
                    ),  # type: ignore[arg-type]
                )
            rules.append(
                MaterialLayerRule(
                    name=str(raw_rule.get("name", f"rule_{idx}")),
                    target_blocks=tuple(normalize_block_id(b) for b in raw_rule.get("target_blocks", ())),
                    target_roles=tuple(str(r) for r in raw_rule.get("target_roles", ())),
                    base_layers=tuple(
                        (normalize_block_id(str(item[0])), float(item[1]))
                        for item in raw_rule.get("base_layers", ())
                    ),
                    damp_layers=tuple(
                        (normalize_block_id(str(item[0])), float(item[1]))
                        for item in raw_rule.get("damp_layers", ())
                    ),
                    top_layers=tuple(
                        (normalize_block_id(str(item[0])), float(item[1]))
                        for item in raw_rule.get("top_layers", ())
                    ),
                    ground_damp_weight=float(raw_rule.get("ground_damp_weight", 0.0)),
                    ground_damp_height=int(raw_rule.get("ground_damp_height", 0)),
                    water_weight=float(raw_rule.get("water_weight", 0.0)),
                    water_radius=int(raw_rule.get("water_radius", 0)),
                    top_exposure_weight=float(raw_rule.get("top_exposure_weight", 0.0)),
                    height_gradient_weight=float(raw_rule.get("height_gradient_weight", 0.0)),
                    height_min=(
                        int(raw_rule["height_min"]) if raw_rule.get("height_min") is not None else None
                    ),
                    height_max=(
                        int(raw_rule["height_max"]) if raw_rule.get("height_max") is not None else None
                    ),
                    match_family_shapes=bool(raw_rule.get("match_family_shapes", True)),
                    copper_oxidation=ox_rule,
                )
            )
        return cls(
            name=str(data.get("name", "custom_shader")),
            rules=tuple(rules),
            wavelength=float(noise.get("wavelength", 10.0)),
            octaves=int(noise.get("octaves", 2)),
            persistence=float(noise.get("persistence", 0.5)),
            lacunarity=float(noise.get("lacunarity", 2.0)),
            allow_fantasy=bool(data.get("allow_fantasy", False)),
            seed_offset=int(data.get("seed_offset", 0)),
        )


@dataclass(frozen=True, slots=True)
class MixingNotice:
    """カスタム MaterialShader 内の異加工度・異明度混合に対する構造化警告。"""

    rule_name: str
    block_a: str
    block_b: str
    score: float
    reasons: tuple[str, ...]
    message: str
    severity: str = "warning"

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "ruleName": self.rule_name,
            "blockA": self.block_a,
            "blockB": self.block_b,
            "score": self.score,
            "reasons": list(self.reasons),
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class ShaderApplyReport:
    """MaterialShader 適用結果サマリー。"""

    evaluated_cells: int
    replaced_cells: int
    skipped_incompatible: int
    diagnostics: tuple[dict[str, Any], ...] = ()
    warnings: tuple[MixingNotice, ...] = ()


def inspect_shader_mixing(
    shader: MaterialShader,
    *,
    block_index: BlockIndex | None = None,
) -> tuple[MixingNotice, ...]:
    """MaterialShader 全ルールの層グループ・銅酸化連鎖を全ペア検査し、混合不適合の警告一覧を返す。"""
    from worldforge.ir.palette_resolver import validate_layer_group_mixing

    index = default_block_index() if block_index is None else block_index
    notices: list[MixingNotice] = []
    for rule in shader.rules:
        layer_ids: list[str] = []
        for group in (rule.base_layers, rule.damp_layers, rule.top_layers):
            for bid, _ in group:
                layer_ids.append(bid)
        if len(layer_ids) >= 2:
            report = validate_layer_group_mixing(
                layer_ids,
                index,
                allow_fantasy=shader.allow_fantasy,
            )
            for pair in report.incompatible_pairs:
                reasons_str = ", ".join(pair.reasons)
                notices.append(
                    MixingNotice(
                        rule_name=rule.name,
                        block_a=pair.block_a,
                        block_b=pair.block_b,
                        score=pair.score,
                        reasons=pair.reasons,
                        message=(
                            f"ルール {rule.name!r} に混合不適合ペアが含まれています: "
                            f"{pair.block_a} x {pair.block_b} (reasons={reasons_str})"
                        ),
                    )
                )

        if rule.copper_oxidation is not None:
            seen_chains: set[tuple[str, str, str, str]] = set()
            for tb in rule.target_blocks:
                chain = copper_oxidation_chain(tb, waxed=rule.copper_oxidation.waxed)
                if chain is None or chain in seen_chains:
                    continue
                seen_chains.add(chain)
                ox_report = validate_layer_group_mixing(
                    chain,
                    index,
                    allow_fantasy=shader.allow_fantasy,
                )
                for pair in ox_report.incompatible_pairs:
                    reasons_str = ", ".join(pair.reasons)
                    notices.append(
                        MixingNotice(
                            rule_name=rule.name,
                            block_a=pair.block_a,
                            block_b=pair.block_b,
                            score=pair.score,
                            reasons=pair.reasons,
                            message=(
                                f"ルール {rule.name!r} の銅酸化連鎖に混合不適合ペアが含まれています: "
                                f"{pair.block_a} x {pair.block_b} (reasons={reasons_str})"
                            ),
                        )
                    )
    return tuple(notices)


def _has_end_grain_wood(block_id: str) -> bool:
    """木口（年輪断面）を持つ軸付き木材（*_log / *_stem）かを判定する。"""
    path = normalize_block_id(block_id).partition(":")[2]
    return path.endswith(_END_GRAIN_WOOD_SUFFIXES)


def _is_six_sided_axis_wood(block_id: str) -> bool:
    """6 面同質の軸付き木材（*_wood / *_hyphae）かを判定する。"""
    path = normalize_block_id(block_id).partition(":")[2]
    return path.endswith(_SIX_SIDED_WOOD_SUFFIXES)


def _rule_uses_axis_wood(rule: MaterialLayerRule) -> bool:
    """ルールの層定義に軸付き木材（木口材含む）が含まれるか判定する。"""
    for group in (rule.base_layers, rule.damp_layers, rule.top_layers):
        for bid, _ in group:
            path = normalize_block_id(bid).partition(":")[2]
            if path.endswith(_AXIS_WOOD_SUFFIXES):
                return True
    return False


def _block_has_axis_property(
    block_id: str,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> bool:
    cand_id = normalize_block_id(block_id)
    if block_data is not None:
        raw = block_data.get("blocks", {}).get(cand_id)
        if isinstance(raw, Mapping):
            props = raw.get("properties", {})
            return isinstance(props, Mapping) and "axis" in props
        return False
    idx = default_block_index() if block_index is None else block_index
    rec = idx.get(cand_id)
    if rec is None:
        return False
    return "axis" in rec.properties or "axis" in rec.default_properties


def _is_axis_wood_block(
    block_id: str,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> bool:
    """水平接線軸の自動付与対象となる軸付き木材かを判定する（石柱・deepslate 等を除外）。"""
    cand_id = normalize_block_id(block_id)
    path = cand_id.partition(":")[2]
    if not path.endswith(_AXIS_WOOD_SUFFIXES):
        return False
    if block_data is not None:
        raw = block_data.get("blocks", {}).get(cand_id)
        if isinstance(raw, Mapping):
            props = raw.get("properties", {})
            return (
                str(raw.get("material", "")) == "wood"
                and isinstance(props, Mapping)
                and "axis" in props
            )
        return False
    idx = default_block_index() if block_index is None else block_index
    rec = idx.get(cand_id)
    if rec is None:
        return False
    return rec.material == "wood" and ("axis" in rec.properties or "axis" in rec.default_properties)


def _is_structural_axis_cell(attr: Any) -> bool:
    """pillar / beam / trim 等の構造軸ロール・要素かを判定する。"""
    for field_name in ("role", "element"):
        raw = str(getattr(attr, field_name, None) or "").strip().lower()
        if not raw:
            continue
        if raw in _STRUCTURAL_AXIS_ROLES:
            return True
        if any(tok in _STRUCTURAL_AXIS_ROLES for tok in raw.replace("-", "_").split("_")):
            return True
    return False


def _has_all_six_full_support(
    state: BlockState,
    support_profiles: Sequence[Mapping[str, Any]],
) -> bool:
    """BlockState のプロパティに一致する support_profile で全 6 面 full 支持を満たすか判定する。"""
    if not support_profiles:
        return True
    props = dict(state.properties)
    matched_faces: Mapping[str, Any] | None = None
    fallback_faces: Mapping[str, Any] | None = None
    for prof in support_profiles:
        if not isinstance(prof, Mapping):
            continue
        when = prof.get("when")
        faces = prof.get("faces")
        if not isinstance(faces, Mapping):
            continue
        if not when:
            if fallback_faces is None:
                fallback_faces = faces
            continue
        if isinstance(when, Mapping) and all(props.get(str(k)) == str(v) for k, v in when.items()):
            matched_faces = faces
            break
    target_faces = matched_faces if matched_faces is not None else fallback_faces
    if target_faces is None:
        return False
    for face in FACE_ORDER:
        f_info = target_faces.get(face)
        if not isinstance(f_info, Mapping) or not bool(f_info.get("full", False)):
            return False
    return True


def is_opaque_full_cube(
    state: BlockState | None,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> bool:
    """隣接セルが木口（年輪断面）を完全に遮蔽する不透過フルキューブかを判定する。

    ``shape == "full"`` だけでなく ``modelFlags.fullCube`` および全 6 面の ``full`` 支持・
    不透明性を確認し、``candle``・``oak_shelf``・``anvil`` 等の非フルキューブを除外する。
    """
    if state is None or state.id in _AIR_IDS or state.id in _WATER_IDS:
        return False
    norm_id = normalize_block_id(state.id)
    path = norm_id.partition(":")[2]
    if (
        path == "glass"
        or path == "ice"
        or path.endswith(("_glass", "_grate", "_leaves", "_spawner"))
    ):
        return False
    if block_data is not None:
        raw = block_data.get("blocks", {}).get(norm_id)
        if not isinstance(raw, Mapping):
            return False
        if (
            str(raw.get("shape", "")) != "full"
            or bool(raw.get("translucent", False))
            or str(raw.get("material", "")) == "glass"
        ):
            return False
        model_flags = raw.get("modelFlags")
        if isinstance(model_flags, Mapping) and "fullCube" in model_flags:
            if not bool(model_flags["fullCube"]):
                return False
        faces = raw.get("faces")
        if isinstance(faces, Mapping):
            for f_data in faces.values():
                if isinstance(f_data, Mapping) and float(f_data.get("alpha", 1.0)) < 0.99:
                    return False
        support_profiles = raw.get("supportProfiles")
        if isinstance(support_profiles, Sequence) and support_profiles:
            if not _has_all_six_full_support(state, support_profiles):
                return False
        return True
    idx = default_block_index() if block_index is None else block_index
    rec = idx.get(norm_id)
    if rec is None:
        return False
    if rec.shape != "full" or rec.translucent or rec.material == "glass":
        return False
    if rec.face_alpha and any(alpha < 0.99 for alpha in rec.face_alpha.values()):
        return False
    if rec.support_profiles and not _has_all_six_full_support(state, rec.support_profiles):
        return False
    return True


def resolve_oriented_replacement_state(
    original: BlockState,
    chosen_id: str,
    *,
    pos: Vec3,
    volume: RegionVolume,
    world_bounds: AABB,
    attr: Any,
    exposure_bits: int = 0,
    candidate_layers: Sequence[tuple[str, float]] = (),
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> BlockState:
    """無軸面材から軸付き木材への置換時に水平接線軸を付与し、木口露出を防止する。

    - 既に ``axis`` を持つ構造軸材、および ``pillar`` / ``beam`` / ``trim`` 構造ロールセルは
      壁面水平化の対象外とし、軸付き構造材が無軸ブロックへ誤置換されることも防止する。
    - 水平接線軸の自動付与対象は軸付き木材（``_AXIS_WOOD_SUFFIXES`` かつ ``material == "wood"``）に
      限定し、``deepslate`` や ``quartz_pillar`` 等の非木材軸付きブロックを水平化しない。
    - 無軸面材 → 軸付き木材への置換時は、壁面 ``face``（未設定時は水平露出）から
      ``north/south -> axis="x"``, ``east/west -> axis="z"`` を割り当て、床・屋根は
      水平長辺軸（``axis="x"`` または ``"z"``、``axis="y"`` 禁止）を割り当てる。
    - 木口材（``*_log`` / ``stripped_*_log`` / ``*_stem`` / ``stripped_*_stem``）の端面隣接セルが
      空気または非完全不透過フルキューブ（ガラス・階段・ハーフ・柵・蝋燭・棚・金床等）であれば、
      同一ルール内の 6 面同質材（``stripped_*_wood`` / ``*_wood`` 等）へ自動切替し、
      該当がなければ元ブロックを維持する。
    """
    norm_chosen = normalize_block_id(chosen_id)
    orig_props = dict(original.properties)
    if "axis" in orig_props:
        return BlockState(norm_chosen, original.properties)

    # pillar / beam / trim 構造ロールは axis 省略時でも構造軸を保護する
    if _is_structural_axis_cell(attr):
        if _block_has_axis_property(
            original.id, block_index=block_index, block_data=block_data
        ) and not _block_has_axis_property(
            norm_chosen, block_index=block_index, block_data=block_data
        ):
            return original
        return BlockState(norm_chosen, original.properties)

    # 水平接線軸の自動付与は軸付き木材のみに限定する（deepslate / quartz_pillar 等は対象外）
    if not _is_axis_wood_block(norm_chosen, block_index=block_index, block_data=block_data):
        return BlockState(norm_chosen, original.properties)

    face = getattr(attr, "face", None)
    role = str(getattr(attr, "role", None) or "")
    long_horiz_axis = "x" if world_bounds.size.x >= world_bounds.size.z else "z"

    if face in ("north", "south"):
        axis = "x"
    elif face in ("east", "west"):
        axis = "z"
    elif face in ("up", "down") or "floor" in role or "roof" in role:
        axis = long_horiz_axis
    else:
        # _NEIGHBORS: 0=east, 1=west, 2=up, 3=down, 4=south, 5=north
        ns_exposed = bool(exposure_bits & ((1 << 4) | (1 << 5)))
        ew_exposed = bool(exposure_bits & ((1 << 0) | (1 << 1)))
        if ns_exposed and not ew_exposed:
            axis = "x"
        elif ew_exposed and not ns_exposed:
            axis = "z"
        else:
            axis = long_horiz_axis

    target_id = norm_chosen
    if _has_end_grain_wood(target_id):
        axis_offsets = (
            (Vec3(1, 0, 0), Vec3(-1, 0, 0))
            if axis == "x"
            else (
                (Vec3(0, 0, 1), Vec3(0, 0, -1))
                if axis == "z"
                else (Vec3(0, 1, 0), Vec3(0, -1, 0))
            )
        )
        end_grain_exposed = False
        for offset in axis_offsets:
            nbr_pos = pos + offset
            if not world_bounds.contains(nbr_pos):
                end_grain_exposed = True
                break
            nbr_state = volume.get(nbr_pos)
            if not is_opaque_full_cube(nbr_state, block_index=block_index, block_data=block_data):
                end_grain_exposed = True
                break

        if end_grain_exposed:
            chosen_stripped = target_id.partition(":")[2].startswith("stripped_")
            same_strip_fallback: str | None = None
            any_six_sided_fallback: str | None = None
            for cand_bid, _ in candidate_layers:
                norm_cand = normalize_block_id(cand_bid)
                if not _is_six_sided_axis_wood(norm_cand):
                    continue
                if any_six_sided_fallback is None:
                    any_six_sided_fallback = norm_cand
                cand_stripped = norm_cand.partition(":")[2].startswith("stripped_")
                if cand_stripped == chosen_stripped:
                    same_strip_fallback = norm_cand
                    break
            fallback_id = same_strip_fallback or any_six_sided_fallback
            if fallback_id is None:
                return original
            target_id = fallback_id

    merged_props = tuple(sorted({**orig_props, "axis": axis}.items()))
    return BlockState(target_id, merged_props)


def shader_required_halo(shader: MaterialShader) -> int:
    """MaterialShader がタイル分割適用時に参照する最小 halo 半径を返す。"""
    radius = 0
    needs_exposure = False
    for rule in shader.rules:
        radius = max(radius, rule.water_radius)
        if rule.top_exposure_weight > 0.0 or rule.top_layers or _rule_uses_axis_wood(rule):
            needs_exposure = True
        if rule.copper_oxidation is not None:
            radius = max(radius, rule.copper_oxidation.water_radius)
            if rule.copper_oxidation.top_exposure_boost > 0.0:
                needs_exposure = True
    return max(radius, 1 if needs_exposure else 0)


def _select_weighted_layer(
    layers: Sequence[tuple[str, float]],
    u: float,
) -> str:
    total = sum(w for _, w in layers)
    acc = 0.0
    for bid, w in layers[:-1]:
        acc += w / total
        if u < acc:
            return bid
    return layers[-1][0]


def _resolve_compatible_layers(
    original: BlockState,
    layers: Sequence[tuple[str, float]],
    *,
    match_family_shapes: bool,
    block_index: BlockIndex | None,
    block_data: Mapping[str, Any] | None,
    allow_fantasy: bool,
) -> tuple[list[tuple[str, float]], int]:
    """元ブロックの形状クラス・全プロパティを 100% 保持できる候補層のみを抽出する。"""
    src_shape = resolve_block_shape(original.id, block_index=block_index, block_data=block_data)
    valid: list[tuple[str, float]] = []
    skipped = 0
    for cand_id, weight in layers:
        resolved_id = cand_id
        if src_shape != "full" and match_family_shapes:
            cand_shape = resolve_block_shape(cand_id, block_index=block_index, block_data=block_data)
            if cand_shape == "full":
                derived = derive_shape_variant_id(
                    cand_id, src_shape, block_index=block_index, block_data=block_data
                )
                if derived is None:
                    skipped += 1
                    continue
                resolved_id = derived
        if is_shape_and_property_compatible(
            original,
            resolved_id,
            block_index=block_index,
            block_data=block_data,
            allow_fantasy=allow_fantasy,
        ):
            valid.append((resolved_id, weight))
        else:
            skipped += 1
    return valid, skipped


def _apply_copper_oxidation(
    original: BlockState,
    ox_rule: CopperOxidationRule,
    *,
    noise_u: float,
    top_exposed: bool,
    water_factor: float,
    height_norm: float,
    block_index: BlockIndex | None,
    block_data: Mapping[str, Any] | None,
    allow_fantasy: bool,
) -> BlockState | None:
    chain = copper_oxidation_chain(original.id, waxed=ox_rule.waxed)
    if chain is None:
        return None
    # 低周波空間ノイズ + 環境勾配から酸化度 [0, 1] を算出
    noise_delta = (noise_u - 0.5) * 2.0 * ox_rule.noise_weight
    env_boost = (
        (ox_rule.top_exposure_boost if top_exposed else 0.0)
        + ox_rule.water_boost * water_factor
        + ox_rule.height_boost * height_norm
    )
    score = max(0.0, min(1.0, ox_rule.intensity + env_boost + noise_delta))
    t0, t1, t2 = ox_rule.stage_thresholds
    if score < t0:
        stage_idx = 0
    elif score < t1:
        stage_idx = 1
    elif score < t2:
        stage_idx = 2
    else:
        stage_idx = 3
    target_id = chain[stage_idx]
    if not is_shape_and_property_compatible(
        original,
        target_id,
        block_index=block_index,
        block_data=block_data,
        allow_fantasy=allow_fantasy,
    ):
        return None
    return BlockState(target_id, original.properties)


def _to_region_tile(target: RegionTile | Volume) -> tuple[RegionTile, BlockVolume | None]:
    """BlockVolume / RegionVolume / RegionTile を統一的に RegionTile へ正規化する。"""
    if isinstance(target, RegionTile):
        return target, None
    if isinstance(target, RegionVolume):
        return RegionTile(target.region, target, target.region), None
    bounds = target.bounds()
    if bounds is None:
        empty = RegionVolume(AABB(Vec3(0, 0, 0), Vec3(0, 0, 0)))
        return RegionTile(empty.region, empty, empty.region), target
    region_vol = target.crop(bounds)
    return RegionTile(bounds, region_vol, bounds), target


def apply_material_shader(
    target: RegionTile | Volume,
    shader: MaterialShader,
    *,
    seed: int = 0,
    ground_height: int | Mapping[tuple[int, int], int] | None = None,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
    warnings_out: list[MixingNotice] | None = None,
) -> ShaderApplyReport:
    """空間相関 MaterialShader を対象領域へ適用する。

    ``RegionTile`` 指定時は ``volume``（core + halo）の snapshot から環境勾配を評価し、
    ``core`` 内のセルのみを世界座標決定論で更新する（タイル分割ビット完全一致）。
    ``sourceId`` および ``CellAttributes`` は 100% 保持される。
    明示カスタムシェーダに異加工度混合が含まれる場合も適用は遮断せず、
    構造化警告（``MixingNotice``）を ``report.warnings`` および ``warnings_out`` へ返す。
    """
    index = default_block_index() if block_index is None else block_index
    mixing_warnings = inspect_shader_mixing(shader, block_index=index)
    if warnings_out is not None and mixing_warnings:
        warnings_out.extend(mixing_warnings)

    tile, source_block_vol = _to_region_tile(target)
    volume = tile.volume
    if len(volume) == 0:
        return ShaderApplyReport(0, 0, 0, warnings=mixing_warnings)

    bounds = volume.region
    core = tile.core
    world_bounds = tile.world_bounds or bounds

    max_water_radius = max(
        (
            max(
                r.water_radius,
                r.copper_oxidation.water_radius if r.copper_oxidation is not None else 0,
            )
            for r in shader.rules
        ),
        default=0,
    )
    water_distances = _compute_water_distances(volume, max_water_radius)
    needs_exposure = any(
        r.top_exposure_weight > 0.0
        or bool(r.top_layers)
        or _rule_uses_axis_wood(r)
        or (r.copper_oxidation is not None and r.copper_oxidation.top_exposure_boost > 0.0)
        for r in shader.rules
    )
    exposure = _compute_exposure_mask(volume, world_bounds) if needs_exposure else None

    # core 範囲の世界座標 3D 配列で 2オクターブ低周波 fBm を一括評価
    core_lo = core.min - bounds.min
    core_size = core.size
    ys = (np.arange(core_size.y, dtype=np.float32) + float(core.min.y))[:, None, None]
    zs = (np.arange(core_size.z, dtype=np.float32) + float(core.min.z))[None, :, None]
    xs = (np.arange(core_size.x, dtype=np.float32) + float(core.min.x))[None, None, :]

    primary_u = _spatial_fbm_unit(
        xs,
        ys,
        zs,
        seed=seed + shader.seed_offset + 0x51A7,
        wavelength=shader.wavelength,
        octaves=shader.octaves,
        persistence=shader.persistence,
        lacunarity=shader.lacunarity,
    )
    secondary_u = _spatial_fbm_unit(
        xs,
        ys,
        zs,
        seed=seed + shader.seed_offset + 0x9E37,
        wavelength=max(6.0, min(14.0, shader.wavelength * 0.85)),
        octaves=shader.octaves,
        persistence=shader.persistence,
        lacunarity=shader.lacunarity,
    )

    default_base_y = world_bounds.min.y if ground_height is None else ground_height

    # 候補解決キャッシュ（(original_state, rule_idx, layer_kind) -> (valid_layers, skipped)）
    compat_cache: dict[tuple[BlockState, int, str], tuple[list[tuple[str, float]], int]] = {}
    updates: list[tuple[Vec3, BlockState, Any, str | None]] = []
    diagnostics: list[dict[str, Any]] = []
    evaluated = 0
    skipped_incompatible = 0

    core_blocks = volume._blocks[
        core_lo.y : core_lo.y + core_size.y,
        core_lo.z : core_lo.z + core_size.z,
        core_lo.x : core_lo.x + core_size.x,
    ]
    nz_y, nz_z, nz_x = np.nonzero(core_blocks)

    for ly_i, lz_i, lx_i in zip(nz_y.tolist(), nz_z.tolist(), nz_x.tolist(), strict=True):
        wx = core.min.x + lx_i
        wy = core.min.y + ly_i
        wz = core.min.z + lz_i
        pos = Vec3(wx, wy, wz)
        original = volume.get(pos)
        if original is None or original.id in _AIR_IDS or original.id in _WATER_IDS:
            continue

        attr = volume.attributes(pos)
        if attr.reserved == "circulation":
            continue

        matched_idx: int | None = None
        for r_idx, rule in enumerate(shader.rules):
            if rule.matches(original, attr.role, block_index=index, block_data=block_data):
                matched_idx = r_idx
                break
        if matched_idx is None:
            continue

        evaluated += 1
        rule = shader.rules[matched_idx]
        vol_idx = volume._offset(pos)
        u_main = float(primary_u[ly_i, lz_i, lx_i])
        u_sec = float(secondary_u[ly_i, lz_i, lx_i])

        # 環境勾配の算出
        base_y = (
            default_base_y[(wx, wz)]
            if isinstance(default_base_y, Mapping)
            else int(default_base_y)
        )
        ground_factor = 0.0
        if rule.ground_damp_height > 0:
            dy = max(0, wy - base_y)
            ground_factor = max(0.0, 1.0 - dy / float(rule.ground_damp_height))

        water_factor = 0.0
        rule_water_radius = max(
            rule.water_radius,
            rule.copper_oxidation.water_radius if rule.copper_oxidation is not None else 0,
        )
        if water_distances is not None and rule_water_radius > 0:
            dist = int(water_distances[vol_idx])
            if dist <= rule_water_radius:
                water_factor = max(0.0, 1.0 - dist / float(rule_water_radius))

        top_exposed = False
        if exposure is not None:
            # bit 2 が "up" (+Y)
            top_exposed = bool(int(exposure[vol_idx]) & (1 << 2))

        h_lo = world_bounds.min.y if rule.height_min is None else rule.height_min
        h_hi = world_bounds.max.y if rule.height_max is None else rule.height_max
        height_norm = max(0.0, min(1.0, (wy - h_lo) / float(max(1, h_hi - h_lo))))

        # 銅 4 段階酸化ブレンド（既定 waxed_*）
        if rule.copper_oxidation is not None and copper_oxidation_stage(original.id) is not None:
            ox_state = _apply_copper_oxidation(
                original,
                rule.copper_oxidation,
                noise_u=u_main,
                top_exposed=top_exposed,
                water_factor=water_factor,
                height_norm=height_norm,
                block_index=index,
                block_data=block_data,
                allow_fantasy=shader.allow_fantasy,
            )
            if ox_state is not None and ox_state != original:
                updates.append((pos, ox_state, attr, volume.source_id_at(pos)))
            continue

        # 湿気・上面露出専用層またはベース層の選択
        damp_strength = max(
            rule.ground_damp_weight * ground_factor,
            rule.water_weight * water_factor,
        )
        top_strength = rule.top_exposure_weight if top_exposed else 0.0

        selected_kind = "base"
        active_layers: Sequence[tuple[str, float]] = rule.base_layers
        if rule.damp_layers and damp_strength > 0.0 and u_sec < damp_strength:
            selected_kind = "damp"
            active_layers = rule.damp_layers
        elif rule.top_layers and top_strength > 0.0 and u_sec < top_strength:
            selected_kind = "top"
            active_layers = rule.top_layers

        cache_key = (original, matched_idx, selected_kind)
        cached = compat_cache.get(cache_key)
        if cached is None:
            cached = _resolve_compatible_layers(
                original,
                active_layers,
                match_family_shapes=rule.match_family_shapes,
                block_index=index,
                block_data=block_data,
                allow_fantasy=shader.allow_fantasy,
            )
            compat_cache[cache_key] = cached
        valid_layers, sk = cached
        if not valid_layers:
            skipped_incompatible += max(1, sk)
            diagnostics.append(
                {
                    "code": "shader_incompatible_layers",
                    "rule": rule.name,
                    "position": pos.to_list(),
                    "source": original.to_string(),
                }
            )
            continue

        # 環境勾配でノイズ空間を滑らかにシフト（湿気・接地は暗色/前半側、高さ・露出は後半側へ寄せる）
        u_shifted = (
            u_main
            - 0.35 * (rule.ground_damp_weight * ground_factor + rule.water_weight * water_factor)
            + 0.25 * (rule.top_exposure_weight if top_exposed else 0.0)
            + 0.30 * rule.height_gradient_weight * (height_norm - 0.5)
        )
        u_clamped = max(0.0, min(0.999999, u_shifted))
        chosen_id = _select_weighted_layer(valid_layers, u_clamped)
        exposure_bits = int(exposure[vol_idx]) if exposure is not None else 0
        new_state = resolve_oriented_replacement_state(
            original,
            chosen_id,
            pos=pos,
            volume=volume,
            world_bounds=world_bounds,
            attr=attr,
            exposure_bits=exposure_bits,
            candidate_layers=valid_layers,
            block_index=index,
            block_data=block_data,
        )
        if new_state != original:
            updates.append((pos, new_state, attr, volume.source_id_at(pos)))

    # core 一括反映（BlockVolume 入力時は元コンテナにも反映）
    for pos, state, attr, sid in updates:
        volume.set(pos, state, attr, source_id=sid)
        if source_block_vol is not None:
            source_block_vol.set(pos, state, attr, source_id=sid)

    return ShaderApplyReport(
        evaluated_cells=evaluated,
        replaced_cells=len(updates),
        skipped_incompatible=skipped_incompatible,
        diagnostics=tuple(diagnostics),
        warnings=mixing_warnings,
    )


def load_building_presets(path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """建築マテリアル/風化プリセット JSON を読み込む。"""
    preset_path = _DEFAULT_BUILDING_PRESETS_PATH if path is None else Path(path)
    if not preset_path.is_file():
        raise WorldForgeError(f"建築シェーダプリセットが見つかりません: {preset_path}")
    raw = json.loads(preset_path.read_text(encoding="utf-8"))
    presets = raw.get("presets")
    if not isinstance(presets, Mapping) or not presets:
        raise WorldForgeError("建築シェーダプリセットの presets 定義が不正です")
    return {str(k): dict(v) for k, v in presets.items()}


def list_building_presets(path: Path | str | None = None) -> tuple[str, ...]:
    """利用可能な建築プリセット名一覧を返す。"""
    return tuple(sorted(load_building_presets(path).keys()))


def load_building_shader_preset(
    name: str,
    *,
    path: Path | str | None = None,
    validate_mixing: bool = True,
    block_index: BlockIndex | None = None,
) -> tuple[MaterialShader, dict[str, Any]]:
    """指定名の建築プリセットから ``(MaterialShader, weathering_config)`` を返す。"""
    presets = load_building_presets(path)
    if name not in presets:
        raise WorldForgeError(
            f"未知の建築プリセットです: {name!r}（利用可能: {sorted(presets)}）"
        )
    entry = presets[name]
    shader = MaterialShader.from_dict(entry["shader"])
    if validate_mixing:
        notices = inspect_shader_mixing(shader, block_index=block_index)
        if notices:
            detail = "; ".join(n.message for n in notices)
            raise WorldForgeError(
                f"建築プリセット {name!r} に混合不適合な層定義が含まれています: {detail}"
            )
    weathering = dict(entry.get("weathering", {}))
    return shader, weathering
