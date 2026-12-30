"""Ported/Adapted from mc-blueprint/src/mcblueprint/v2/block_index.py (MIT License).

BlockData v3 統合インデックスと NumPy ベクトル化 6 面 OKLab 知覚最近傍検索エンジン。
既定で ``infested_*``・危険・技術/不可視・異世界ブロック（``DEFAULT_EXCLUDE_TAGS``）を除外し、
銅 4 段階 ``waxed_*`` 酸化連鎖・二重形状（VisualShape / PhysicalShape）・接続互換表を一貫提供する。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from itertools import islice
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from worldforge.blockdata.classification import (
    _extract_semantic_sub_material,
    copper_oxidation_chain,
    extract_semantic_attributes,
    placement_metadata,
)
from worldforge.blockdata.colors import hex_to_oklab
from worldforge.blockdata.generator import build_representative_blockdata_v3
from worldforge.blockdata.geometry import visual_shape_for_state
from worldforge.blockdata.physical import can_connect, physical_shape_for_state
from worldforge.blockdata.sidecar import DEFAULT_EXCLUDE_TAGS, _is_nether, extract_block_sidecar
from worldforge.blockdata.store import load_full_blockdata_v3
from worldforge.blockdata.texture_metrics import (
    DIRECTIONALITY_KINDS,
    decode_face_visual_entry,
    estimate_visual_attributes,
    load_bundled_face_visual_attributes,
    load_bundled_visual_attributes,
)
from worldforge.contracts.types import (
    FACE_ORDER,
    BlockPhysicalShape,
    BlockVisualShape,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION

_CONCRETE_QUERY_FACES: tuple[str, ...] = (*FACE_ORDER, "top", "bottom", "side")
VALID_QUERY_FACES: frozenset[str] = frozenset((*_CONCRETE_QUERY_FACES, "auto"))
SIDE_FACES: tuple[str, ...] = ("north", "south", "west", "east")
FANTASY_TAGS: frozenset[str] = frozenset({"NETHER", "END_FANTASY"})
MAX_LIMIT = 50


def resolve_query_face(face: str, usage: str | None = None) -> str:
    """``SoftConstraints.face`` / クエリ面指定を実評価面（``up/down/side/north/...``）へ解決する。

    ``face="auto"`` のとき ``floor`` / ``terrain`` は ``up``、``ceiling`` は ``down``、
    それ以外は ``side`` を返す。明示 ``face`` 指定がある場合はそのまま優先する。
    """
    if face not in VALID_QUERY_FACES:
        raise WorldForgeError(f"未対応の face 指定です: {face!r}")
    if face != "auto":
        return face
    if usage in ("floor", "terrain"):
        return "up"
    if usage == "ceiling":
        return "down"
    return "side"


def _face_visual_lookup_keys(face: str) -> tuple[str, ...]:
    if face in ("up", "top"):
        return ("up", "end")
    if face in ("down", "bottom"):
        return ("down", "end")
    if face in SIDE_FACES:
        return (face, "side")
    return ("side",)


def resolve_record_face_visual(
    rec: BlockRecordV3,
    face: str,
) -> Mapping[str, Any] | None:
    """``BlockRecordV3.face_visuals`` から対象面の視覚属性辞書を取得する（差分なしなら ``None``）。"""
    if not rec.face_visuals:
        return None
    for key in _face_visual_lookup_keys(face):
        entry = rec.face_visuals.get(key)
        if entry is not None:
            return entry
    return None

SupportLevel = Literal["full", "center", "rigid", "carpetSupport"]
AvailableSupport = Literal["any", "none", "center_down", "rigid_down", "full_side"]

VALID_SUPPORT_LEVELS: frozenset[str] = frozenset({"full", "center", "rigid", "carpetSupport"})
VALID_AVAILABLE_SUPPORTS: frozenset[str] = frozenset(
    {"any", "none", "center_down", "rigid_down", "full_side"}
)

# よく使う色名プリセット（sRGB 16 進コード）
COLOR_PRESETS: Mapping[str, str] = MappingProxyType(
    {
        "white": "#FFFFFF",
        "black": "#18181B",
        "dark_gray": "#464648",
        "dark_grey": "#464648",
        "gray": "#808080",
        "grey": "#808080",
        "light_gray": "#B8B8B8",
        "light_grey": "#B8B8B8",
        "silver": "#D0D4D8",
        "red": "#B02E26",
        "orange": "#D87F33",
        "yellow": "#FED83D",
        "gold": "#F6D03D",
        "green": "#5E7C16",
        "cyan": "#169C9C",
        "blue": "#3C44AA",
        "brown": "#835432",
        "copper": "#C06B4F",
        "verdigris": "#52A284",
        "cream": "#EDE4D3",
        "beige": "#D8C8A8",
    }
)

_DEFAULT_MATERIAL_SIMILARITY = 0.10
_DEFAULT_TEXTURE_SIMILARITY = 0.10
_CHROMA_DISTANCE_SCALE = 2.0
_DEFAULT_COLOR_SIGMA = 0.16


def _build_symmetric_matrix(
    pairs: Sequence[tuple[str, str, float]],
) -> Mapping[tuple[str, str], float]:
    table: dict[tuple[str, str], float] = {}
    for a, b, score in pairs:
        val = float(score)
        table[(a, b)] = val
        table[(b, a)] = val
    return MappingProxyType(table)


MATERIAL_SIMILARITY: Mapping[tuple[str, str], float] = _build_symmetric_matrix(
    (
        ("stone", "brick", 0.85),
        ("stone", "mineral", 0.70),
        ("stone", "concrete", 0.60),
        ("stone", "terracotta", 0.55),
        ("stone", "plaster", 0.50),
        ("stone", "metal", 0.45),
        ("stone", "wool", 0.05),
        ("brick", "terracotta", 0.65),
        ("brick", "concrete", 0.50),
        ("brick", "mineral", 0.50),
        ("brick", "plaster", 0.45),
        ("brick", "wool", 0.05),
        ("metal", "mineral", 0.55),
        ("metal", "concrete", 0.45),
        ("metal", "terracotta", 0.35),
        ("metal", "plaster", 0.35),
        ("metal", "wool", 0.05),
        ("concrete", "plaster", 0.85),
        ("concrete", "terracotta", 0.75),
        ("concrete", "mineral", 0.50),
        ("concrete", "wool", 0.25),
        ("terracotta", "plaster", 0.75),
        ("terracotta", "wool", 0.25),
        ("plaster", "wool", 0.25),
        ("wood", "plaster", 0.30),
        ("wood", "plant", 0.30),
        ("glass", "ice_snow", 0.55),
        ("soil", "sand", 0.65),
    )
)

TEXTURE_SIMILARITY: Mapping[tuple[str, str], float] = _build_symmetric_matrix(
    (
        ("brick", "tile", 0.80),
        ("brick", "chiseled", 0.65),
        ("brick", "cut", 0.60),
        ("brick", "polished", 0.55),
        ("brick", "cobbled", 0.50),
        ("tile", "polished", 0.65),
        ("tile", "cut", 0.65),
        ("polished", "cut", 0.80),
        ("polished", "chiseled", 0.75),
        ("polished", "matte", 0.60),
        ("polished", "metallic", 0.55),
        ("cut", "chiseled", 0.75),
        ("cut", "metallic", 0.75),
        ("cobbled", "rough", 0.80),
        ("planks", "log", 0.70),
        ("metallic", "matte", 0.45),
        ("matte", "fabric", 0.25),
        ("metallic", "fabric", 0.05),
    )
)


def _material_proximity(target: str, actual: str) -> float:
    if target == actual:
        return 1.0
    return MATERIAL_SIMILARITY.get((target, actual), _DEFAULT_MATERIAL_SIMILARITY)


def _texture_proximity(target: str, actual: str) -> float:
    if target == actual:
        return 1.0
    return TEXTURE_SIMILARITY.get((target, actual), _DEFAULT_TEXTURE_SIMILARITY)


@dataclass(frozen=True, slots=True)
class BlockRecordV3:
    """BlockData v3 の 1 ブロック分不変レコード。"""

    block_id: str
    family: str | None
    shape: str
    material: str
    default_properties: Mapping[str, str]
    properties: Mapping[str, tuple[str, ...]]
    context_tags: tuple[str, ...]
    face_oklab: Mapping[str, tuple[float, float, float] | None]
    face_alpha: Mapping[str, float]
    translucent: bool
    oxidation_waxed_chain: tuple[str, str, str, str] | None
    family_variants: Mapping[str, str]
    is_self_supporting: bool
    support_profiles: tuple[Mapping[str, Any], ...] = ()
    survival_rule: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({"kind": "none", "verificationStatus": "verified"})
    )
    physics_flags: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    sub_material: str | None = None
    texture: str = "other"
    usages: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    degradation_kind: str = "none"
    degradation_stage: str = "clean"
    degradation_level: float = 0.0
    processing_level: float = 0.0
    pattern_regularity: float = 0.0
    surface_roughness: float = 0.0
    pattern_scale: float = 0.0
    directionality_kind: str = "isotropic"
    directionality_strength: float = 0.0
    visual_complexity: float = 0.0
    metallic_gloss: float = 0.0
    border_prominence: float = 0.0
    theme_affinity: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    visual_attribute_source: str = "estimated"
    visual_attribute_minecraft_version: str = DEFAULT_MINECRAFT_VERSION
    face_visuals: Mapping[str, Mapping[str, Any]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    survival_meta: Mapping[str, bool] = field(default_factory=lambda: MappingProxyType({}))
    dynamic_degradation: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    face_cutout: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def has_cutout(self) -> bool:
        """既定状態に完全透明画素を含む面があるかを返す。"""
        return any(v > 0.0 for v in self.face_cutout.values())


_FUNCTIONAL_BLOCKS = frozenset({
    "furnace", "smoker", "loom", "stonecutter", "grindstone", "anvil", "lectern", "jukebox",
    "note_block", "beacon", "lodestone", "dispenser", "dropper", "observer", "piston",
    "sticky_piston", "hopper", "barrel", "chest", "beehive", "bee_nest", "composter",
    "cauldron", "brewing_stand", "crafter", "target", "decorated_pot", "trial_spawner",
    "vault", "creaking_heart", "dried_ghast", "shulker_box", "bookshelf",
})
_FUNCTIONAL_SUFFIXES = (
    "_chest", "_shelf", "_shulker_box", "_furnace", "_table", "_lamp", "_campfire",
    "_spawner", "_bookshelf", "_anvil", "_bulb", "_grate",
)


def is_functional_block(block_id: str) -> bool:
    """建築面の主材・変化材として不適切な機能ブロックかを判定する。"""
    path = block_id.partition(":")[2] if ":" in block_id else block_id
    return path in _FUNCTIONAL_BLOCKS or path.endswith(_FUNCTIONAL_SUFFIXES)


@dataclass(frozen=True, slots=True)
class HardConstraints:
    """候補を厳格に絞り込む必須条件（Hard Constraints）。"""

    shapes: tuple[str, ...] | None = None
    required_provided_support: Mapping[str, SupportLevel] | None = None
    available_support: AvailableSupport = "any"
    require_self_supporting: bool = True
    forbid_gravity: bool = True
    forbid_replaceable: bool = True
    forbid_multiblock: bool = False
    required_properties: tuple[str, ...] | None = None
    required_family_shapes: tuple[str, ...] | None = None
    allow_translucent: bool = False
    only_translucent: bool = False
    include_tags: tuple[str, ...] | None = None
    exclude_tags: tuple[str, ...] | None = None
    allow_fantasy: bool = False


@dataclass(frozen=True, slots=True)
class SoftWeights:
    """Soft Constraints 各評価軸の重み。指定された軸の合計重みで正規化される。"""

    color: float = 0.45
    material: float = 0.35
    texture: float = 0.15
    usage: float = 0.15
    degradation: float = 0.20
    processing_level: float = 0.15
    roughness: float = 0.15
    regularity: float = 0.15
    pattern_scale: float = 0.10
    directionality: float = 0.12
    visual_complexity: float = 0.10
    metallic_gloss: float = 0.15
    border_prominence: float = 0.12
    theme: float = 0.18


@dataclass(frozen=True, slots=True)
class SoftConstraints:
    """重み付き総合スコアで優先順位付けする評価条件（Soft Constraints）。"""

    target_oklab: tuple[float, float, float] | None = None
    target_hex: str | None = None
    target_color: str | None = None
    face: str = "auto"
    material: str | None = None
    sub_material: str | None = None
    texture: str | None = None
    usage: str | None = None
    degradation: str | None = None
    prefer_waxed: bool = True
    weights: SoftWeights | None = None
    color_sigma: float = _DEFAULT_COLOR_SIGMA
    processing_level: float | None = None
    roughness: float | None = None
    regularity: float | None = None
    pattern_scale: float | None = None
    directionality: str | None = None
    visual_complexity: float | None = None
    metallic_gloss: float | None = None
    border_prominence: float | None = None
    theme: str | None = None


_USAGE_WEIGHT_PROFILES: Mapping[str, Mapping[str, float]] = MappingProxyType(
    {
        "wall": MappingProxyType(
            {
                "color": 0.42,
                "material": 0.34,
                "texture": 0.18,
                "usage": 0.16,
                "degradation": 0.20,
                "processing_level": 0.18,
                "roughness": 0.16,
                "regularity": 0.18,
                "pattern_scale": 0.12,
                "directionality": 0.14,
                "visual_complexity": 0.12,
                "metallic_gloss": 0.14,
                "border_prominence": 0.14,
                "theme": 0.18,
            }
        ),
        "floor": MappingProxyType(
            {
                "color": 0.36,
                "material": 0.32,
                "texture": 0.20,
                "usage": 0.20,
                "degradation": 0.18,
                "processing_level": 0.16,
                "roughness": 0.22,
                "regularity": 0.20,
                "pattern_scale": 0.14,
                "directionality": 0.12,
                "visual_complexity": 0.12,
                "metallic_gloss": 0.14,
                "border_prominence": 0.14,
                "theme": 0.18,
            }
        ),
        "foundation": MappingProxyType(
            {
                "color": 0.30,
                "material": 0.42,
                "texture": 0.18,
                "usage": 0.20,
                "degradation": 0.20,
                "processing_level": 0.22,
                "roughness": 0.22,
                "regularity": 0.14,
                "pattern_scale": 0.12,
                "directionality": 0.10,
                "visual_complexity": 0.10,
                "metallic_gloss": 0.12,
                "border_prominence": 0.10,
                "theme": 0.16,
            }
        ),
        "roof": MappingProxyType(
            {
                "color": 0.42,
                "material": 0.32,
                "texture": 0.16,
                "usage": 0.24,
                "degradation": 0.20,
                "processing_level": 0.16,
                "roughness": 0.16,
                "regularity": 0.16,
                "pattern_scale": 0.12,
                "directionality": 0.16,
                "visual_complexity": 0.10,
                "metallic_gloss": 0.16,
                "border_prominence": 0.10,
                "theme": 0.18,
            }
        ),
        "trim": MappingProxyType(
            {
                "color": 0.34,
                "material": 0.30,
                "texture": 0.24,
                "usage": 0.22,
                "degradation": 0.18,
                "processing_level": 0.24,
                "roughness": 0.14,
                "regularity": 0.18,
                "pattern_scale": 0.12,
                "directionality": 0.20,
                "visual_complexity": 0.14,
                "metallic_gloss": 0.18,
                "border_prominence": 0.22,
                "theme": 0.18,
            }
        ),
        "decor": MappingProxyType(
            {
                "color": 0.36,
                "material": 0.26,
                "texture": 0.22,
                "usage": 0.24,
                "degradation": 0.18,
                "processing_level": 0.16,
                "roughness": 0.14,
                "regularity": 0.16,
                "pattern_scale": 0.12,
                "directionality": 0.16,
                "visual_complexity": 0.20,
                "metallic_gloss": 0.22,
                "border_prominence": 0.16,
                "theme": 0.24,
            }
        ),
        "glazing": MappingProxyType(
            {
                "color": 0.35,
                "material": 0.28,
                "texture": 0.14,
                "usage": 0.35,
                "degradation": 0.12,
                "processing_level": 0.14,
                "roughness": 0.12,
                "regularity": 0.14,
                "pattern_scale": 0.10,
                "directionality": 0.10,
                "visual_complexity": 0.12,
                "metallic_gloss": 0.18,
                "border_prominence": 0.14,
                "theme": 0.16,
            }
        ),
    }
)


def resolve_dynamic_soft_weights(soft: SoftConstraints) -> SoftWeights:
    """用途 (``usage``) と指定属性に応じて ``SoftWeights`` を動的に算出する。

    ``soft.weights`` が明示指定されている場合はそのまま返し完全後方互換を維持する。
    """
    if soft.weights is not None:
        return soft.weights

    base = _USAGE_WEIGHT_PROFILES.get(soft.usage or "")
    w = (
        dict(base)
        if base is not None
        else {
            "color": 0.45,
            "material": 0.35,
            "texture": 0.15,
            "usage": 0.15,
            "degradation": 0.20,
            "processing_level": 0.15,
            "roughness": 0.15,
            "regularity": 0.15,
            "pattern_scale": 0.10,
            "directionality": 0.12,
            "visual_complexity": 0.10,
            "metallic_gloss": 0.15,
            "border_prominence": 0.12,
            "theme": 0.18,
        }
    )

    if soft.degradation is not None:
        w["degradation"] = max(w["degradation"], 0.24)
    if soft.processing_level is not None:
        w["processing_level"] = round(w["processing_level"] + 0.05, 4)
    if soft.roughness is not None:
        w["roughness"] = round(w["roughness"] + 0.05, 4)
    if soft.regularity is not None:
        w["regularity"] = round(w["regularity"] + 0.05, 4)
    if soft.directionality is not None:
        w["directionality"] = round(w["directionality"] + 0.05, 4)
    if soft.metallic_gloss is not None:
        w["metallic_gloss"] = round(w["metallic_gloss"] + 0.05, 4)
    if soft.border_prominence is not None:
        w["border_prominence"] = round(w["border_prominence"] + 0.05, 4)
    if soft.theme is not None:
        w["theme"] = round(w["theme"] + 0.06, 4)

    return SoftWeights(**w)


def resolve_effective_color_sigma(soft: SoftConstraints) -> float:
    """動的重み付け時の実効 ``color_sigma`` を返す（``degradation`` 指定時は色許容幅を緩和）。"""
    if soft.weights is not None:
        return float(soft.color_sigma)
    sigma = float(soft.color_sigma)
    if soft.degradation is not None and math.isclose(sigma, _DEFAULT_COLOR_SIGMA, rel_tol=1e-9):
        return round(sigma * 1.35, 6)
    return sigma


@dataclass(frozen=True, slots=True)
class BlockSelectionQuery:
    """Hard Constraints × Soft Constraints の統合ブロック選択クエリ。"""

    hard: HardConstraints = field(default_factory=HardConstraints)
    soft: SoftConstraints = field(default_factory=SoftConstraints)
    limit: int = 12


@dataclass(frozen=True, slots=True)
class ScoredBlockCandidate:
    """``BlockIndex.select()`` が返すスコア付きブロック候補。"""

    block_id: str
    score: float
    score_breakdown: Mapping[str, float]
    family: str | None
    shape: str
    material: str
    sub_material: str | None
    texture: str
    median_oklab: tuple[float, float, float] | None
    color_distance: float | None
    translucent: bool
    context_tags: tuple[str, ...]
    family_variants: Mapping[str, str]
    oxidation_waxed_chain: tuple[str, str, str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "blockId": self.block_id,
            "score": self.score,
            "scoreBreakdown": dict(self.score_breakdown),
            "family": self.family,
            "shape": self.shape,
            "material": self.material,
            "subMaterial": self.sub_material,
            "texture": self.texture,
            "medianOklab": list(self.median_oklab) if self.median_oklab is not None else None,
            "colorDistance": self.color_distance,
            "translucent": self.translucent,
            "contextTags": list(self.context_tags),
            "familyVariants": dict(self.family_variants),
            "oxidationWaxedChain": (
                list(self.oxidation_waxed_chain) if self.oxidation_waxed_chain is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class SearchQuery:
    """BlockIndex v3 検索クエリ。"""

    target_oklab: tuple[float, float, float] | None = None
    target_hex: str | None = None
    face: str = "side"
    shapes: tuple[str, ...] | None = None
    materials: tuple[str, ...] | None = None
    include_tags: tuple[str, ...] | None = None
    exclude_tags: tuple[str, ...] | None = None
    allow_fantasy: bool = False
    allow_translucent: bool = True
    only_translucent: bool = False
    require_self_supporting: bool = False
    text: str | None = None
    limit: int = 12


@dataclass(frozen=True, slots=True)
class SearchCandidate:
    """BlockIndex v3 検索結果の 1 候補。"""

    block_id: str
    family: str | None
    shape: str
    material: str
    median_oklab: tuple[float, float, float] | None
    color_distance: float | None
    translucent: bool
    context_tags: tuple[str, ...]
    family_variants: Mapping[str, str]
    oxidation_waxed_chain: tuple[str, str, str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "blockId": self.block_id,
            "family": self.family,
            "shape": self.shape,
            "material": self.material,
            "medianOklab": list(self.median_oklab) if self.median_oklab is not None else None,
            "colorDistance": self.color_distance,
            "translucent": self.translucent,
            "contextTags": list(self.context_tags),
            "familyVariants": dict(self.family_variants),
            "oxidationWaxedChain": (
                list(self.oxidation_waxed_chain) if self.oxidation_waxed_chain is not None else None
            ),
        }


def _resolve_face_oklab(
    faces_raw: Mapping[str, Any] | None,
) -> tuple[dict[str, tuple[float, float, float] | None], dict[str, float], bool]:
    oklab_map: dict[str, tuple[float, float, float] | None] = {}
    alpha_map: dict[str, float] = {}
    any_translucent = False

    if isinstance(faces_raw, Mapping):
        for face in FACE_ORDER:
            entry = faces_raw.get(face)
            if isinstance(entry, Mapping) and "median" in entry:
                med = entry["median"]
                oklab_map[face] = (float(med[0]), float(med[1]), float(med[2]))
                alpha_map[face] = float(entry.get("alpha", 1.0))
                if bool(entry.get("translucent", False)):
                    any_translucent = True
            else:
                oklab_map[face] = None
                alpha_map[face] = 0.0
    else:
        for face in FACE_ORDER:
            oklab_map[face] = None
            alpha_map[face] = 0.0

    # 集約面（top / bottom / side）も事前計算して高速参照する
    oklab_map["top"] = oklab_map["up"]
    oklab_map["bottom"] = oklab_map["down"]
    side_vals = [oklab_map[f] for f in SIDE_FACES if oklab_map[f] is not None]
    if side_vals:
        oklab_map["side"] = (
            sum(v[0] for v in side_vals) / len(side_vals),
            sum(v[1] for v in side_vals) / len(side_vals),
            sum(v[2] for v in side_vals) / len(side_vals),
        )
    else:
        oklab_map["side"] = None

    return oklab_map, alpha_map, any_translucent


class BlockIndex:
    """BlockData v3 向け NumPy ベクトル化検索・二重形状・接続互換インデックス。"""

    def __init__(
        self,
        version: str,
        records: Sequence[BlockRecordV3],
        physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
        *,
        is_representative: bool = False,
        block_tags: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.version = version
        self.is_representative = bool(is_representative)
        ordered = tuple(sorted(records, key=lambda r: r.block_id))
        self._records = ordered
        self._by_id: dict[str, BlockRecordV3] = {r.block_id: r for r in ordered}
        self._block_tags = {
            tag: frozenset(members) for tag, members in (block_tags or {}).items()
        }
        tags_by_block: dict[str, set[str]] = {}
        for tag, members in self._block_tags.items():
            for block_id in members:
                tags_by_block.setdefault(block_id, set()).add(tag)
        self._tags_by_block = {
            block_id: frozenset(tags) for block_id, tags in tags_by_block.items()
        }
        self._physical_shapes: dict[str, BlockPhysicalShape] = (
            dict(physical_shapes) if physical_shapes is not None else {}
        )
        self._search_keys = tuple(f"{r.block_id} {r.family or ''}".lower() for r in ordered)

        count = len(ordered)
        self._oklab: dict[str, np.ndarray] = {}
        self._has_color: dict[str, np.ndarray] = {}
        for face in _CONCRETE_QUERY_FACES:
            arr = np.full((count, 3), np.nan, dtype=np.float32)
            has = np.zeros(count, dtype=bool)
            for idx, rec in enumerate(ordered):
                color = rec.face_oklab.get(face)
                if color is not None:
                    arr[idx] = color
                    has[idx] = True
            self._oklab[face] = arr
            self._has_color[face] = has

        self._shape_masks = self._build_masks(r.shape for r in ordered)
        self._material_masks = self._build_masks(r.material for r in ordered)
        self._translucent_mask = np.fromiter((r.translucent for r in ordered), dtype=bool, count=count)
        self._self_supporting_mask = np.fromiter(
            (r.is_self_supporting for r in ordered), dtype=bool, count=count
        )

        tag_buckets: dict[str, list[int]] = {}
        for idx, rec in enumerate(ordered):
            for tag in rec.context_tags:
                tag_buckets.setdefault(tag, []).append(idx)
        self._tag_masks: dict[str, np.ndarray] = {}
        for tag, indices in tag_buckets.items():
            mask = np.zeros(count, dtype=bool)
            mask[indices] = True
            self._tag_masks[tag] = mask

    @staticmethod
    def _build_masks(values: Any) -> dict[str, np.ndarray]:
        items = list(values)
        count = len(items)
        buckets: dict[str, list[int]] = {}
        for idx, val in enumerate(items):
            buckets.setdefault(val, []).append(idx)
        out: dict[str, np.ndarray] = {}
        for key, indices in buckets.items():
            mask = np.zeros(count, dtype=bool)
            mask[indices] = True
            out[key] = mask
        return out

    @classmethod
    def from_blockdata_v3(
        cls,
        data: Mapping[str, Any],
        *,
        is_representative: bool = False,
    ) -> BlockIndex:
        """BlockData v3 辞書から ``BlockIndex`` を構築する。"""
        version = str(data.get("minecraftVersion", DEFAULT_MINECRAFT_VERSION))
        families = data.get("families", {})
        blocks = data["blocks"]
        records: list[BlockRecordV3] = []

        for block_id, raw in blocks.items():
            placement = raw if "survivalMeta" in raw else placement_metadata(block_id, blocks)
            faces = raw.get("faces")
            oklab_map, alpha_map, translucent = _resolve_face_oklab(faces)
            cutout_map = {
                face: float(entry["cutout"])
                for face, entry in faces.items()
                if isinstance(entry, Mapping) and "cutout" in entry
            } if isinstance(faces, Mapping) else {}
            pf = raw.get("physicsFlags", {})
            sr = raw.get("survivalRule", {})
            tags = tuple(str(t) for t in raw.get("contextTags", ()))
            block_path = block_id.partition(":")[2] if ":" in block_id else block_id
            attrs = raw.get("attributes")
            if not isinstance(attrs, Mapping):
                attrs = extract_semantic_attributes(block_id, raw, families)
                if "NETHER" in tags:
                    refreshed_tags = tuple(
                        str(t) for t in extract_block_sidecar(block_id, raw).get("contextTags", ())
                    )
                    if refreshed_tags and "NETHER" not in refreshed_tags:
                        tags = refreshed_tags
            if "NETHER" not in tags and _is_nether(block_path):
                tags = (*tags, "NETHER")
            is_self_supporting = (
                sr.get("kind") == "none"
                and not bool(pf.get("gravity", False))
                and not bool(pf.get("replaceable", False))
                and "TECHNICAL_INVISIBLE" not in tags
            )
            ox_raw = raw.get("oxidation", placement.get("oxidation"))
            ox_chain = (
                tuple(str(x) for x in ox_raw["waxedChain"])
                if isinstance(ox_raw, Mapping) and len(ox_raw.get("waxedChain", ())) == 4
                else copper_oxidation_chain(block_id, waxed=True)
            )
            family = raw.get("family")
            variants = families.get(family, {}) if family else {}
            deg_raw = attrs.get("degradation", {})
            usages_raw = attrs.get("usages", {})
            raw_material = str(raw["material"])
            sub_material = attrs.get("subMaterial")
            if sub_material is None and raw_material == "wood":
                sub_material = _extract_semantic_sub_material(block_path, "wood")
            _VISUAL_SCALAR_KEYS = (
                "processingLevel",
                "patternRegularity",
                "surfaceRoughness",
                "patternScale",
                "visualComplexity",
                "metallicGloss",
                "borderProminence",
            )
            has_all_visual = all(k in attrs for k in _VISUAL_SCALAR_KEYS) and (
                isinstance(attrs.get("directionality"), Mapping)
                and "kind" in attrs["directionality"]
                and "strength" in attrs["directionality"]
                and isinstance(attrs.get("themeAffinity"), Mapping)
                and "visualAttributeSource" in attrs
            )
            if has_all_visual:
                visual_raw = attrs
            else:
                bundled_ver, bundled_map = load_bundled_visual_attributes(version)
                bundled_entry = bundled_map.get(block_id)
                if bundled_entry is not None:
                    base_visual: dict[str, Any] = {
                        **bundled_entry,
                        "directionality": dict(bundled_entry["directionality"]),
                        "themeAffinity": dict(bundled_entry["themeAffinity"]),
                        "minecraftVersion": bundled_ver,
                    }
                else:
                    base_visual = estimate_visual_attributes(
                        material=raw_material,
                        sub_material=sub_material,
                        texture=str(attrs.get("texture", "other")),
                        degradation_kind=str(deg_raw.get("kind", "none")),
                        degradation_stage=str(deg_raw.get("stage", "clean")),
                        median_oklab=oklab_map.get("side"),
                        minecraft_version=version,
                    )
                for k in (*_VISUAL_SCALAR_KEYS, "visualAttributeSource", "minecraftVersion"):
                    if k in attrs:
                        base_visual[k] = attrs[k]
                if isinstance(attrs.get("directionality"), Mapping):
                    base_visual["directionality"] = {
                        **base_visual["directionality"],
                        **attrs["directionality"],
                    }
                if isinstance(attrs.get("themeAffinity"), Mapping):
                    base_visual["themeAffinity"] = {
                        **base_visual["themeAffinity"],
                        **attrs["themeAffinity"],
                    }
                visual_raw = base_visual
            dir_raw = visual_raw.get("directionality", {})
            theme_raw = visual_raw.get("themeAffinity", {})
            raw_face_attrs = attrs.get("faceAttributes")
            if not isinstance(raw_face_attrs, Mapping) and not has_all_visual:
                has_custom_override = any(
                    k in attrs for k in (*_VISUAL_SCALAR_KEYS, "directionality")
                )
                if not has_custom_override:
                    _, bundled_face_map = load_bundled_face_visual_attributes(version)
                    raw_face_attrs = bundled_face_map.get(block_id)
            frozen_face_visuals: dict[str, Mapping[str, Any]] = {}
            if isinstance(raw_face_attrs, Mapping):
                for fk, fv in raw_face_attrs.items():
                    decoded = decode_face_visual_entry(fv, base=visual_raw)
                    if isinstance(decoded.get("directionality"), Mapping):
                        decoded["directionality"] = MappingProxyType(dict(decoded["directionality"]))
                    frozen_face_visuals[str(fk)] = MappingProxyType(decoded)
            sp_raw = raw.get("supportProfiles", ())
            frozen_profiles = tuple(
                MappingProxyType(
                    {
                        "when": MappingProxyType(dict(prof.get("when", {}))),
                        "faces": MappingProxyType(
                            {
                                d: MappingProxyType(dict(flags))
                                for d, flags in prof.get("faces", {}).items()
                            }
                        ),
                    }
                )
                for prof in sp_raw
                if isinstance(prof, Mapping)
            )
            records.append(
                BlockRecordV3(
                    block_id=block_id,
                    family=family,
                    shape=str(raw["shape"]),
                    material=str(raw["material"]),
                    properties=MappingProxyType({k: tuple(v) for k, v in raw["properties"].items()}),
                    default_properties=MappingProxyType(dict(raw.get("default", {}))),
                    context_tags=tags,
                    face_oklab=MappingProxyType(oklab_map),
                    face_alpha=MappingProxyType(alpha_map),
                    face_cutout=MappingProxyType(cutout_map),
                    translucent=translucent,
                    oxidation_waxed_chain=ox_chain,  # type: ignore[arg-type]
                    family_variants=MappingProxyType(dict(variants)),
                    is_self_supporting=is_self_supporting,
                    support_profiles=frozen_profiles,
                    survival_rule=MappingProxyType(dict(sr)),
                    physics_flags=MappingProxyType(dict(pf)),
                    sub_material=sub_material,
                    texture=str(attrs.get("texture", "other")),
                    usages=MappingProxyType({str(k): float(v) for k, v in usages_raw.items()}),
                    degradation_kind=str(deg_raw.get("kind", "none")),
                    degradation_stage=str(deg_raw.get("stage", "clean")),
                    degradation_level=float(deg_raw.get("level", 0.0)),
                    processing_level=float(visual_raw.get("processingLevel", 0.0)),
                    pattern_regularity=float(visual_raw.get("patternRegularity", 0.0)),
                    surface_roughness=float(visual_raw.get("surfaceRoughness", 0.0)),
                    pattern_scale=float(visual_raw.get("patternScale", 0.0)),
                    directionality_kind=str(dir_raw.get("kind", "isotropic")),
                    directionality_strength=float(dir_raw.get("strength", 0.0)),
                    visual_complexity=float(visual_raw.get("visualComplexity", 0.0)),
                    metallic_gloss=float(visual_raw.get("metallicGloss", 0.0)),
                    border_prominence=float(visual_raw.get("borderProminence", 0.0)),
                    theme_affinity=MappingProxyType(
                        {str(k): float(v) for k, v in theme_raw.items()}
                    ),
                    visual_attribute_source=str(visual_raw.get("visualAttributeSource", "estimated")),
                    visual_attribute_minecraft_version=str(
                        visual_raw.get("minecraftVersion", version)
                    ),
                    face_visuals=MappingProxyType(frozen_face_visuals),
                    survival_meta=MappingProxyType(dict(placement["survivalMeta"])),
                    dynamic_degradation=MappingProxyType(dict(placement.get("dynamicDegradation", {}))),
                )
            )

        phys_raw = data.get("physicalShapes", {})
        physical_shapes = {
            key: BlockPhysicalShape.from_dict(val) for key, val in phys_raw.items()
        }
        return cls(
            version=version,
            records=records,
            physical_shapes=physical_shapes,
            is_representative=is_representative,
            block_tags=data.get("blockTags"),
        )

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, block_id: str) -> bool:
        return block_id in self._by_id

    def get(self, block_id: str) -> BlockRecordV3 | None:
        return self._by_id.get(block_id)

    def expand_block_tag(self, tag: str) -> frozenset[str]:
        """公式タグを展開する。先頭の # は省略でき、未知のタグは空集合を返す。"""
        tag = tag.removeprefix("#")
        return self._block_tags.get(tag if ":" in tag else f"minecraft:{tag}", frozenset())

    def block_tags_for(self, block_id: str) -> frozenset[str]:
        """ブロック ID が所属する公式タグ名を # なしで返す。"""
        return self._tags_by_block.get(block_id, frozenset())

    def visual_shape(self, state: BlockState | str) -> BlockVisualShape:
        return visual_shape_for_state(state, version=self.version)

    def physical_shape(self, state: BlockState | str) -> BlockPhysicalShape:
        if self._physical_shapes:
            return physical_shape_for_state(
                state, runtime_shapes=self._physical_shapes, version=self.version
            )
        return physical_shape_for_state(state, version=self.version)

    def can_connect(
        self, source: BlockState | str, neighbor: BlockState | str, direction: str
    ) -> bool:
        nbr_phys = self.physical_shape(neighbor)
        return can_connect(source, neighbor, direction, neighbor_physical=nbr_phys)

    def oxidation_chain(
        self, block_id: str, *, waxed: bool = True
    ) -> tuple[str, str, str, str] | None:
        return copper_oxidation_chain(block_id, waxed=waxed)

    def search(self, query: SearchQuery | None = None) -> tuple[SearchCandidate, ...]:
        """6 面 / 集約面 OKLab 知覚最近傍検索＋タグ/半透明/材質フィルタを実行する。"""
        q = SearchQuery() if query is None else query
        eff_face = resolve_query_face(q.face)
        if not 1 <= q.limit <= MAX_LIMIT:
            raise WorldForgeError(f"limit は 1〜{MAX_LIMIT} の範囲で指定してください: {q.limit}")
        if q.target_oklab is not None and q.target_hex is not None:
            raise WorldForgeError("target_oklab と target_hex は同時に指定できません")

        target_vec: np.ndarray | None = None
        if q.target_oklab is not None:
            if len(q.target_oklab) != 3 or not all(math.isfinite(float(v)) for v in q.target_oklab):
                raise WorldForgeError("target_oklab は長さ 3 の有限数値である必要があります")
            target_vec = np.asarray(q.target_oklab, dtype=np.float32)
        elif q.target_hex is not None:
            target_vec = np.asarray(hex_to_oklab(q.target_hex), dtype=np.float32)

        count = len(self._records)
        mask = np.ones(count, dtype=bool)

        # 既定除外タグ（明示指定がなければ DEFAULT_EXCLUDE_TAGS を適用）
        effective_excludes = (
            set(DEFAULT_EXCLUDE_TAGS) if q.exclude_tags is None else set(q.exclude_tags)
        )
        if q.allow_fantasy:
            effective_excludes -= FANTASY_TAGS
        if q.include_tags is not None:
            effective_excludes -= set(q.include_tags)

        for tag in effective_excludes:
            tag_mask = self._tag_masks.get(tag)
            if tag_mask is not None:
                mask &= ~tag_mask

        if q.include_tags is not None:
            inc_union = np.zeros(count, dtype=bool)
            for tag in q.include_tags:
                tag_mask = self._tag_masks.get(tag)
                if tag_mask is not None:
                    inc_union |= tag_mask
            mask &= inc_union

        if target_vec is not None:
            mask &= self._has_color[eff_face]

        if q.shapes is not None:
            shape_union = np.zeros(count, dtype=bool)
            for shape in q.shapes:
                m = self._shape_masks.get(shape)
                if m is not None:
                    shape_union |= m
            mask &= shape_union

        if q.materials is not None:
            mat_union = np.zeros(count, dtype=bool)
            for mat in q.materials:
                m = self._material_masks.get(mat)
                if m is not None:
                    mat_union |= m
            mask &= mat_union

        if q.only_translucent:
            mask &= self._translucent_mask
        elif not q.allow_translucent:
            mask &= ~self._translucent_mask

        if q.require_self_supporting:
            mask &= self._self_supporting_mask

        indices = np.flatnonzero(mask)
        if q.text is not None:
            needle = q.text.strip().lower()
            if needle:
                indices = np.fromiter(
                    (idx for idx in indices if needle in self._search_keys[idx]),
                    dtype=np.intp,
                )

        if indices.size == 0:
            return ()

        if target_vec is not None:
            diff = self._oklab[eff_face][indices] - target_vec
            distances = np.sqrt(np.einsum("ij,ij->i", diff, diff))
            order = np.argsort(distances, kind="stable")[: q.limit]
            return tuple(
                self._build_candidate(int(idx), eff_face, round(float(dist), 6))
                for idx, dist in zip(indices[order], distances[order], strict=True)
            )

        return tuple(self._build_candidate(int(idx), eff_face, None) for idx in indices[: q.limit])

    def select(
        self, query: BlockSelectionQuery | None = None, *, allowed: Callable[[str], bool] | None = None,
    ) -> tuple[ScoredBlockCandidate, ...]:
        """必須条件で絞り込み、重み付き評価で順位付けする。

        用途ごとの派生形状不足は総合点を減点し、内訳の ``family_shape_penalty`` に減点率を記録する。
        ``allowed`` は件数上限の適用前に評価する。
        """
        q = BlockSelectionQuery() if query is None else query
        hard = q.hard
        soft = q.soft

        eff_face = resolve_query_face(soft.face, soft.usage)
        if not 1 <= q.limit <= MAX_LIMIT:
            raise WorldForgeError(f"limit は 1〜{MAX_LIMIT} の範囲で指定してください: {q.limit}")
        if hard.available_support not in VALID_AVAILABLE_SUPPORTS:
            raise WorldForgeError(f"未対応の available_support 指定です: {hard.available_support!r}")
        effective_color_sigma = resolve_effective_color_sigma(soft)
        two_sigma_sq = 2.0 * effective_color_sigma * effective_color_sigma
        if (
            not math.isfinite(soft.color_sigma)
            or soft.color_sigma <= 0.0
            or not math.isfinite(two_sigma_sq)
            or two_sigma_sq <= 0.0
        ):
            raise WorldForgeError(
                "color_sigma は二乗がアンダーフロー/オーバーフローしない正の有限数値である必要があります: "
                f"{soft.color_sigma}"
            )

        for attr_name, attr_val in (
            ("processing_level", soft.processing_level),
            ("roughness", soft.roughness),
            ("regularity", soft.regularity),
            ("pattern_scale", soft.pattern_scale),
            ("visual_complexity", soft.visual_complexity),
            ("metallic_gloss", soft.metallic_gloss),
            ("border_prominence", soft.border_prominence),
        ):
            if attr_val is not None and (
                not math.isfinite(float(attr_val)) or not (0.0 <= float(attr_val) <= 1.0)
            ):
                raise WorldForgeError(f"{attr_name} は 0..1 の有限数値である必要があります: {attr_val}")

        if soft.directionality is not None and soft.directionality not in DIRECTIONALITY_KINDS:
            raise WorldForgeError(f"未対応の directionality 指定です: {soft.directionality!r}")

        color_specs = sum(
            x is not None for x in (soft.target_oklab, soft.target_hex, soft.target_color)
        )
        if color_specs > 1:
            raise WorldForgeError(
                "target_oklab / target_hex / target_color は同時に 1 つだけ指定してください"
            )
        target_vec: tuple[float, float, float] | None = None
        if soft.target_oklab is not None:
            if len(soft.target_oklab) != 3 or not all(
                math.isfinite(float(v)) for v in soft.target_oklab
            ):
                raise WorldForgeError("target_oklab は長さ 3 の有限数値である必要があります")
            target_vec = (
                float(soft.target_oklab[0]),
                float(soft.target_oklab[1]),
                float(soft.target_oklab[2]),
            )
        elif soft.target_hex is not None:
            target_vec = hex_to_oklab(soft.target_hex)
        elif soft.target_color is not None:
            preset_key = soft.target_color.strip().lower().replace(" ", "_").replace("-", "_")
            preset_hex = COLOR_PRESETS.get(preset_key)
            if preset_hex is None:
                raise WorldForgeError(f"未対応の target_color プリセットです: {soft.target_color!r}")
            target_vec = hex_to_oklab(preset_hex)

        if hard.required_provided_support is not None:
            for direction, level in hard.required_provided_support.items():
                if direction not in FACE_ORDER:
                    raise WorldForgeError(f"未対応の支持方向です: {direction!r}")
                if level not in VALID_SUPPORT_LEVELS:
                    raise WorldForgeError(f"未対応の支持レベルです: {level!r}")

        use_dynamic_weights = soft.weights is None
        weights = resolve_dynamic_soft_weights(soft)
        for w_name, w_val in (
            ("color", weights.color),
            ("material", weights.material),
            ("texture", weights.texture),
            ("usage", weights.usage),
            ("degradation", weights.degradation),
            ("processing_level", weights.processing_level),
            ("roughness", weights.roughness),
            ("regularity", weights.regularity),
            ("pattern_scale", weights.pattern_scale),
            ("directionality", weights.directionality),
            ("visual_complexity", weights.visual_complexity),
            ("metallic_gloss", weights.metallic_gloss),
            ("border_prominence", weights.border_prominence),
            ("theme", weights.theme),
        ):
            if not math.isfinite(w_val) or w_val < 0.0:
                raise WorldForgeError(f"weights.{w_name} は 0 以上の有限数値である必要があります: {w_val}")

        # --- Stage 1: Hard Constraints による候補絞込み ---
        count = len(self._records)
        mask = np.ones(count, dtype=bool)

        effective_excludes = (
            set(DEFAULT_EXCLUDE_TAGS) if hard.exclude_tags is None else set(hard.exclude_tags)
        )
        if hard.allow_fantasy:
            effective_excludes -= FANTASY_TAGS
        if hard.include_tags is not None:
            effective_excludes -= set(hard.include_tags)

        for tag in effective_excludes:
            tag_mask = self._tag_masks.get(tag)
            if tag_mask is not None:
                mask &= ~tag_mask

        if hard.include_tags is not None:
            inc_union = np.zeros(count, dtype=bool)
            for tag in hard.include_tags:
                tag_mask = self._tag_masks.get(tag)
                if tag_mask is not None:
                    inc_union |= tag_mask
            mask &= inc_union

        if hard.shapes is not None:
            shape_union = np.zeros(count, dtype=bool)
            for shape in hard.shapes:
                m = self._shape_masks.get(shape)
                if m is not None:
                    shape_union |= m
            mask &= shape_union

        if hard.only_translucent:
            mask &= self._translucent_mask
        elif not hard.allow_translucent:
            mask &= ~self._translucent_mask

        if hard.require_self_supporting:
            mask &= self._self_supporting_mask

        candidate_indices = np.flatnonzero(mask)
        if candidate_indices.size == 0:
            return ()

        filtered_indices: list[int] = []
        for idx_np in candidate_indices:
            idx = int(idx_np)
            rec = self._records[idx]
            if hard.forbid_gravity and bool(rec.physics_flags.get("gravity", False)):
                continue
            if hard.forbid_replaceable and bool(rec.physics_flags.get("replaceable", False)):
                continue
            if hard.forbid_multiblock and bool(rec.physics_flags.get("multiblock", False)):
                continue
            if hard.required_properties is not None and not all(
                prop in rec.properties for prop in hard.required_properties
            ):
                continue
            if hard.required_family_shapes is not None and not all(
                shp in rec.family_variants for shp in hard.required_family_shapes
            ):
                continue
            if hard.available_support != "any" and not self._matches_available_support(
                rec, hard.available_support
            ):
                continue
            if hard.required_provided_support is not None and not self._provides_required_support(
                rec, hard.required_provided_support
            ):
                continue
            filtered_indices.append(idx)

        if not filtered_indices:
            return ()

        # --- Stage 2: Soft Constraints による重み付き総合スコアリング ---
        has_material_term = soft.material is not None or soft.sub_material is not None
        active_axes: list[tuple[str, float]] = []
        if target_vec is not None and weights.color > 0.0:
            active_axes.append(("color", float(weights.color)))
        if has_material_term and weights.material > 0.0:
            active_axes.append(("material", float(weights.material)))
        if soft.texture is not None and weights.texture > 0.0:
            active_axes.append(("texture", float(weights.texture)))
        if soft.usage is not None and weights.usage > 0.0:
            active_axes.append(("usage", float(weights.usage)))
        if soft.degradation is not None and weights.degradation > 0.0:
            active_axes.append(("degradation", float(weights.degradation)))
        if soft.processing_level is not None and weights.processing_level > 0.0:
            active_axes.append(("processing_level", float(weights.processing_level)))
        if soft.roughness is not None and weights.roughness > 0.0:
            active_axes.append(("roughness", float(weights.roughness)))
        if soft.regularity is not None and weights.regularity > 0.0:
            active_axes.append(("regularity", float(weights.regularity)))
        if soft.pattern_scale is not None and weights.pattern_scale > 0.0:
            active_axes.append(("pattern_scale", float(weights.pattern_scale)))
        if soft.directionality is not None and weights.directionality > 0.0:
            active_axes.append(("directionality", float(weights.directionality)))
        if soft.visual_complexity is not None and weights.visual_complexity > 0.0:
            active_axes.append(("visual_complexity", float(weights.visual_complexity)))
        if soft.metallic_gloss is not None and weights.metallic_gloss > 0.0:
            active_axes.append(("metallic_gloss", float(weights.metallic_gloss)))
        if soft.border_prominence is not None and weights.border_prominence > 0.0:
            active_axes.append(("border_prominence", float(weights.border_prominence)))
        if soft.theme is not None and weights.theme > 0.0:
            active_axes.append(("theme", float(weights.theme)))

        total_weight = sum(w for _, w in active_axes)
        theme_key = soft.theme.strip().lower() if soft.theme is not None else None
        suppress_large_surface_border = (
            use_dynamic_weights
            and soft.usage in {"wall", "floor"}
            and soft.border_prominence is None
        )

        scored: list[tuple[float, str, ScoredBlockCandidate]] = []
        for idx in filtered_indices:
            rec = self._records[idx]
            path = rec.block_id.partition(":")[2]
            if is_functional_block(rec.block_id) and soft.usage in {"wall", "roof", "foundation"}:
                continue
            breakdown: dict[str, float] = {}
            weighted_sum = 0.0
            raw_color_dist: float | None = None

            fv = resolve_record_face_visual(rec, eff_face)
            eff_proc = float(fv["processingLevel"]) if fv is not None else rec.processing_level
            eff_rough = float(fv["surfaceRoughness"]) if fv is not None else rec.surface_roughness
            eff_reg = float(fv["patternRegularity"]) if fv is not None else rec.pattern_regularity
            eff_scale = float(fv["patternScale"]) if fv is not None else rec.pattern_scale
            eff_dir_kind = (
                str(fv["directionality"]["kind"]) if fv is not None else rec.directionality_kind
            )
            eff_dir_strength = (
                float(fv["directionality"]["strength"])
                if fv is not None
                else rec.directionality_strength
            )
            eff_comp = float(fv["visualComplexity"]) if fv is not None else rec.visual_complexity
            eff_gloss = float(fv["metallicGloss"]) if fv is not None else rec.metallic_gloss
            eff_border = float(fv["borderProminence"]) if fv is not None else rec.border_prominence

            if target_vec is not None:
                med = rec.face_oklab.get(eff_face)
                if med is not None:
                    dL = med[0] - target_vec[0]
                    da = med[1] - target_vec[1]
                    db = med[2] - target_vec[2]
                    raw_color_dist = round(math.sqrt(dL * dL + da * da + db * db), 6)
                    eff_dist_sq = (
                        dL * dL
                        + (_CHROMA_DISTANCE_SCALE * da) ** 2
                        + (_CHROMA_DISTANCE_SCALE * db) ** 2
                    )
                    s_color = math.exp(-eff_dist_sq / two_sigma_sq)
                else:
                    s_color = 0.0
                if weights.color > 0.0:
                    breakdown["color"] = round(s_color, 6)
                    weighted_sum += weights.color * s_color

            if has_material_term and weights.material > 0.0:
                s_mat = self._score_material(rec, soft.material, soft.sub_material)
                breakdown["material"] = round(s_mat, 6)
                weighted_sum += weights.material * s_mat

            if soft.texture is not None and weights.texture > 0.0:
                s_tex = _texture_proximity(soft.texture, rec.texture)
                breakdown["texture"] = round(s_tex, 6)
                weighted_sum += weights.texture * s_tex

            if soft.usage is not None and weights.usage > 0.0:
                s_usage = float(rec.usages.get(soft.usage, 0.0))
                breakdown["usage"] = round(s_usage, 6)
                weighted_sum += weights.usage * s_usage

            if soft.degradation is not None and weights.degradation > 0.0:
                s_deg = self._score_degradation(rec, soft.degradation)
                breakdown["degradation"] = round(s_deg, 6)
                weighted_sum += weights.degradation * s_deg

            if soft.processing_level is not None and weights.processing_level > 0.0:
                s_proc = max(0.0, 1.0 - abs(eff_proc - float(soft.processing_level)))
                breakdown["processing_level"] = round(s_proc, 6)
                weighted_sum += weights.processing_level * s_proc

            if soft.roughness is not None and weights.roughness > 0.0:
                s_rough = max(0.0, 1.0 - abs(eff_rough - float(soft.roughness)))
                breakdown["roughness"] = round(s_rough, 6)
                weighted_sum += weights.roughness * s_rough

            if soft.regularity is not None and weights.regularity > 0.0:
                s_reg = max(0.0, 1.0 - abs(eff_reg - float(soft.regularity)))
                breakdown["regularity"] = round(s_reg, 6)
                weighted_sum += weights.regularity * s_reg

            if soft.pattern_scale is not None and weights.pattern_scale > 0.0:
                s_scale = max(0.0, 1.0 - abs(eff_scale - float(soft.pattern_scale)))
                breakdown["pattern_scale"] = round(s_scale, 6)
                weighted_sum += weights.pattern_scale * s_scale

            if soft.directionality is not None and weights.directionality > 0.0:
                if eff_dir_kind == soft.directionality:
                    s_dir = (
                        max(0.0, 1.0 - 0.5 * eff_dir_strength)
                        if soft.directionality == "isotropic"
                        else min(1.0, 0.5 + 0.5 * eff_dir_strength)
                    )
                else:
                    s_dir = 0.15
                breakdown["directionality"] = round(s_dir, 6)
                weighted_sum += weights.directionality * s_dir

            if soft.visual_complexity is not None and weights.visual_complexity > 0.0:
                s_comp = max(0.0, 1.0 - abs(eff_comp - float(soft.visual_complexity)))
                breakdown["visual_complexity"] = round(s_comp, 6)
                weighted_sum += weights.visual_complexity * s_comp

            if soft.metallic_gloss is not None and weights.metallic_gloss > 0.0:
                s_gloss = max(0.0, 1.0 - abs(eff_gloss - float(soft.metallic_gloss)))
                breakdown["metallic_gloss"] = round(s_gloss, 6)
                weighted_sum += weights.metallic_gloss * s_gloss

            if soft.border_prominence is not None and weights.border_prominence > 0.0:
                s_border = max(0.0, 1.0 - abs(eff_border - float(soft.border_prominence)))
                breakdown["border_prominence"] = round(s_border, 6)
                weighted_sum += weights.border_prominence * s_border

            if theme_key is not None and weights.theme > 0.0:
                s_theme = float(rec.theme_affinity.get(theme_key, 0.0))
                breakdown["theme"] = round(s_theme, 6)
                weighted_sum += weights.theme * s_theme

            score = (weighted_sum / total_weight) if total_weight > 0.0 else 1.0

            if path.endswith(("_bulb", "_grate")) and soft.sub_material == "copper":
                score *= 0.75

            # 大面積 wall / floor では過度な縁取り (borderProminence) を穏やかに抑制する
            if suppress_large_surface_border and eff_border > 0.55:
                excess = (eff_border - 0.55) / 0.45
                score *= 1.0 - 0.12 * excess

            # 銅酸化ブロックに対する waxed 選好（スコア順序の微小バイアス、0..1 の範囲を維持）
            if rec.oxidation_waxed_chain is not None:
                is_waxed = ":waxed_" in rec.block_id
                if soft.prefer_waxed and not is_waxed:
                    score *= 0.985
                elif not soft.prefer_waxed and is_waxed:
                    score *= 0.985

            variants = rec.family_variants
            family_penalty = 0.0
            if soft.usage in ("roof", "trim"):
                family_penalty = 0.14 * ("stairs" not in variants) + 0.08 * ("slab" not in variants)
            elif soft.usage in ("wall", "foundation"):
                missing = (
                    ("stairs" not in variants)
                    + ("slab" not in variants)
                    + ("wall" not in variants and "fence" not in variants)
                )
                family_penalty = (0.0, 0.05, 0.09, 0.11)[missing]
            elif soft.usage == "decor" and not variants.keys() - {"full"}:
                family_penalty = 0.05
            if family_penalty:
                breakdown["family_shape_penalty"] = family_penalty
                score *= 1.0 - family_penalty

            score = round(max(0.0, min(1.0, score)), 6)
            candidate = ScoredBlockCandidate(
                block_id=rec.block_id,
                score=score,
                score_breakdown=MappingProxyType(breakdown),
                family=rec.family,
                shape=rec.shape,
                material=rec.material,
                sub_material=rec.sub_material,
                texture=rec.texture,
                median_oklab=rec.face_oklab.get(eff_face),
                color_distance=raw_color_dist,
                translucent=rec.translucent,
                context_tags=rec.context_tags,
                family_variants=rec.family_variants,
                oxidation_waxed_chain=rec.oxidation_waxed_chain,
            )
            scored.append((-score, rec.block_id, candidate))

        scored.sort(key=lambda item: (item[0], item[1]))
        candidates = (item[2] for item in scored if allowed is None or allowed(item[1]))
        return tuple(islice(candidates, q.limit))

    def _provides_required_support(
        self,
        rec: BlockRecordV3,
        required: Mapping[str, SupportLevel],
    ) -> bool:
        if not required:
            return True
        matched_faces: Mapping[str, Mapping[str, Any]] | None = None
        defaults = rec.default_properties
        for profile in rec.support_profiles:
            when = profile.get("when", {})
            if all(defaults.get(str(k)) == str(v) for k, v in when.items()):
                matched_faces = profile.get("faces")
                break
        if matched_faces is not None:
            for direction, level in required.items():
                face_flags = matched_faces.get(direction)
                if not isinstance(face_flags, Mapping) or not bool(face_flags.get(level, False)):
                    return False
            return True

        # support_profiles が未設定の場合は physical_shape() にフォールバックする
        phys = self.physical_shape(rec.block_id)
        for direction, level in required.items():
            idx = FACE_ORDER.index(direction)
            if not phys.sturdy_faces[idx]:
                return False
        return True

    @staticmethod
    def _matches_available_support(
        rec: BlockRecordV3,
        available: AvailableSupport,
    ) -> bool:
        kind = str(rec.survival_rule.get("kind", "none"))
        face = str(rec.survival_rule.get("face", ""))
        req_support = str(rec.survival_rule.get("requiredSupport", ""))
        has_gravity = bool(rec.physics_flags.get("gravity", False))

        if available == "none":
            return kind == "none" and not has_gravity

        if available == "center_down":
            if kind == "none" and not has_gravity:
                return True
            if kind in {"carpet_like", "gravity"}:
                return True
            return kind == "solid_support" and face == "down" and req_support == "center"

        if available == "rigid_down":
            if kind == "none" and not has_gravity:
                return True
            if kind in {"carpet_like", "gravity"}:
                return True
            if kind == "multiblock_partner" and face == "down":
                return True
            return (
                kind == "solid_support"
                and face == "down"
                and req_support in {"center", "rigid", "full"}
            )

        if available == "full_side":
            if kind == "none" and not has_gravity:
                return True
            return kind == "solid_support" and face == "facing_opposite"

        return True

    @staticmethod
    def _score_material(
        rec: BlockRecordV3,
        target_material: str | None,
        target_sub_material: str | None,
    ) -> float:
        if target_material is not None and target_sub_material is not None:
            if rec.sub_material == target_sub_material:
                return 1.0
            if rec.material == target_material:
                return 0.55
            return 0.55 * _material_proximity(target_material, rec.material)
        if target_sub_material is not None:
            return 1.0 if rec.sub_material == target_sub_material else 0.10
        assert target_material is not None
        return _material_proximity(target_material, rec.material)

    @staticmethod
    def _score_degradation(rec: BlockRecordV3, target: str) -> float:
        spec = target.strip().lower()
        if spec in {"clean", "none", "unaffected"}:
            return 1.0 if rec.degradation_stage == "clean" else max(0.0, 1.0 - rec.degradation_level)
        if spec == "degraded":
            if rec.degradation_kind == "none" or rec.degradation_level <= 0.0:
                return 0.0
            return min(1.0, 0.5 + 0.5 * rec.degradation_level)
        if spec == "oxidation":
            if rec.degradation_kind != "oxidation":
                return 0.0
            return min(1.0, 0.5 + 0.5 * rec.degradation_level)
        if spec in {"exposed", "weathered", "oxidized"}:
            if rec.degradation_kind != "oxidation":
                return 0.0
            target_level = {"exposed": 0.35, "weathered": 0.70, "oxidized": 1.0}[spec]
            return max(0.0, 1.0 - abs(rec.degradation_level - target_level) * 1.4)
        if spec == "cracked":
            return 1.0 if rec.degradation_kind == "cracked" else 0.0
        if spec == "mossy":
            return 1.0 if rec.degradation_kind == "mossy" else 0.0
        if spec == "red_rust":
            return 1.0 if (rec.degradation_kind == "red_rust" or rec.degradation_stage == "red_rust") else 0.0
        return 1.0 if (rec.degradation_stage == spec or rec.degradation_kind == spec) else 0.0

    def _build_candidate(
        self, idx: int, face: str, distance: float | None
    ) -> SearchCandidate:
        rec = self._records[idx]
        return SearchCandidate(
            block_id=rec.block_id,
            family=rec.family,
            shape=rec.shape,
            material=rec.material,
            median_oklab=rec.face_oklab.get(face),
            color_distance=distance,
            translucent=rec.translucent,
            context_tags=rec.context_tags,
            family_variants=rec.family_variants,
            oxidation_waxed_chain=rec.oxidation_waxed_chain,
        )


_FULL_BLOCK_INDEX_CACHE: dict[str, BlockIndex] = {}


def clear_block_index_cache() -> None:
    """完全版 ``BlockIndex`` キャッシュをクリアする。"""
    _FULL_BLOCK_INDEX_CACHE.clear()


def load_full_block_index(version: str = DEFAULT_MINECRAFT_VERSION) -> BlockIndex:
    """指定バージョンの事前抽出済み完全版 ``BlockIndex`` を必ず読み込む。

    完全版バンドルが存在しない場合は ``FullBlockDataMissingError`` を送出する。
    """
    cached = _FULL_BLOCK_INDEX_CACHE.get(version)
    if cached is not None:
        return cached
    data = load_full_blockdata_v3(version, require_full=True)
    assert data is not None
    idx = BlockIndex.from_blockdata_v3(data, is_representative=False)
    _FULL_BLOCK_INDEX_CACHE[version] = idx
    return idx


def default_block_index(
    version: str = DEFAULT_MINECRAFT_VERSION,
    *,
    require_full: bool = False,
) -> BlockIndex:
    """通常の生成・検証で既定使用する ``BlockIndex`` を返す。

    パッケージ同梱 → ローカル永続キャッシュの順で完全版 BlockData v3 を遅延ロードする。
    完全版が存在しない場合、``require_full=True`` なら ``FullBlockDataMissingError`` を送出し、
    ``require_full=False`` でも黙って切り替えず ``FullBlockDataMissingWarning`` および
    ロガー警告を発出したうえで ``is_representative=True`` の代表インデックスを返す。
    """
    cached = _FULL_BLOCK_INDEX_CACHE.get(version)
    if cached is not None:
        return cached
    data = load_full_blockdata_v3(version, require_full=require_full)
    if data is None:
        return representative_block_index(version=version)
    idx = BlockIndex.from_blockdata_v3(data, is_representative=False)
    _FULL_BLOCK_INDEX_CACHE[version] = idx
    return idx


@cache
def representative_block_index(version: str = DEFAULT_MINECRAFT_VERSION) -> BlockIndex:
    """CI・ユニットテスト専用の代表 BlockData v3 ``BlockIndex`` を返す。

    通常の生成・検証の暗黙既定には使用せず ``default_block_index()`` を使用すること。
    """
    return BlockIndex.from_blockdata_v3(
        build_representative_blockdata_v3(version=version),
        is_representative=True,
    )
