"""マテリアルパレット自動解決（代替適性・混合適性の分離と動的 MaterialShader 合成）。

- 代替適性（S_sub）: 既存 ``BlockIndex.select()``（9 属性＋動的重み付け）を直接利用し再実装しない。
- 混合適性（S_mix）: 異材質・極端明度差・極端色度差・除外対象をハード遮断し、
  加工度・粗さ・境界目立ち差・規則性差・回転後方向性差の相関 5 属性を代表主軸＋減衰残差で
  連続減点評価する（MC 26.4.1 実測数値テーブルで校正）。
- スケール適応: ``SurfaceScaleContext`` と 7 材質系統自由度から実効スケール ``S_eff``・
  推奨素材数 ``K_auto``・許容差 ``τ_auto`` を自動算出する。
- 全ペア検査: 主材質との 1 対多だけでなく、通常層・変化層・湿潤層・上面層の全ペアを検査する。
- MaterialPaletteResolver: 主材質・変化材質・装飾材質を一括最適化し、
  解決済みパレットから動的 ``MaterialShader`` を自動合成する。
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from worldforge.blockdata.classification import (
    SEMANTIC_USAGES,
    _material,
    _shape_and_base,
    copper_oxidation_chain,
    extract_semantic_attributes,
)
from worldforge.contracts.types import FACE_ORDER
from worldforge.blockdata.index import (
    VALID_QUERY_FACES,
    BlockIndex,
    BlockRecordV3,
    BlockSelectionQuery,
    HardConstraints,
    ScoredBlockCandidate,
    SoftConstraints,
    default_block_index,
    is_functional_block,
    resolve_query_face,
    resolve_record_face_visual,
)
from worldforge.blockdata.texture_metrics import (
    decode_face_visual_entry,
    load_bundled_face_visual_attributes,
    load_bundled_visual_attributes,
)
from worldforge.ir.orientation import (
    OrientationContext,
    evaluate_axis_orientation,
)
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.shaders import (
    CopperOxidationRule,
    MaterialLayerRule,
    MaterialShader,
    derive_shape_variant_id,
    is_block_excluded,
    normalize_block_id,
)
from worldforge.ir.texturing_types import (
    AttributeTolerance,
    MaterialFreedomProfile,
    SurfaceScaleContext,
    TexturingParams,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError

USAGE_LOCATIONS: tuple[str, ...] = (
    "wall",
    "floor",
    "ceiling",
    "terrain",
    "pillar",
    "beam",
    "decor",
)
_VALID_PROFILE_USAGES: frozenset[str] = frozenset((*USAGE_LOCATIONS, *SEMANTIC_USAGES))
_VALID_AXIS_VALUES: frozenset[str] = frozenset({"x", "y", "z"})
_HORIZONTAL_FACINGS: tuple[str, ...] = ("north", "east", "south", "west")
_ALL_FACINGS: frozenset[str] = frozenset((*_HORIZONTAL_FACINGS, "up", "down"))

# 代表版フォールバック専用の正確な 74 種 axis ブロック集合（実 BlockIndex 存在時は rec.properties を優先）
_KNOWN_XZ_AXIS_BLOCKS: frozenset[str] = frozenset({"minecraft:nether_portal"})
_KNOWN_XYZ_AXIS_BLOCKS: frozenset[str] = frozenset(
    {
        "minecraft:acacia_log",
        "minecraft:acacia_wood",
        "minecraft:bamboo_block",
        "minecraft:basalt",
        "minecraft:birch_log",
        "minecraft:birch_wood",
        "minecraft:bone_block",
        "minecraft:calcite_pillar",
        "minecraft:cherry_log",
        "minecraft:cherry_wood",
        "minecraft:copper_chain",
        "minecraft:creaking_heart",
        "minecraft:crimson_hyphae",
        "minecraft:crimson_stem",
        "minecraft:dark_oak_log",
        "minecraft:dark_oak_wood",
        "minecraft:deepslate",
        "minecraft:exposed_copper_chain",
        "minecraft:hay_block",
        "minecraft:infested_deepslate",
        "minecraft:iron_chain",
        "minecraft:jungle_log",
        "minecraft:jungle_wood",
        "minecraft:mangrove_log",
        "minecraft:mangrove_wood",
        "minecraft:muddy_mangrove_roots",
        "minecraft:oak_log",
        "minecraft:oak_wood",
        "minecraft:ochre_froglight",
        "minecraft:oxidized_copper_chain",
        "minecraft:pale_oak_log",
        "minecraft:pale_oak_wood",
        "minecraft:pearlescent_froglight",
        "minecraft:polished_basalt",
        "minecraft:poplar_log",
        "minecraft:poplar_wood",
        "minecraft:purpur_pillar",
        "minecraft:quartz_pillar",
        "minecraft:spruce_log",
        "minecraft:spruce_wood",
        "minecraft:stripped_acacia_log",
        "minecraft:stripped_acacia_wood",
        "minecraft:stripped_bamboo_block",
        "minecraft:stripped_birch_log",
        "minecraft:stripped_birch_wood",
        "minecraft:stripped_cherry_log",
        "minecraft:stripped_cherry_wood",
        "minecraft:stripped_crimson_hyphae",
        "minecraft:stripped_crimson_stem",
        "minecraft:stripped_dark_oak_log",
        "minecraft:stripped_dark_oak_wood",
        "minecraft:stripped_jungle_log",
        "minecraft:stripped_jungle_wood",
        "minecraft:stripped_mangrove_log",
        "minecraft:stripped_mangrove_wood",
        "minecraft:stripped_oak_log",
        "minecraft:stripped_oak_wood",
        "minecraft:stripped_pale_oak_log",
        "minecraft:stripped_pale_oak_wood",
        "minecraft:stripped_poplar_log",
        "minecraft:stripped_poplar_wood",
        "minecraft:stripped_spruce_log",
        "minecraft:stripped_spruce_wood",
        "minecraft:stripped_warped_hyphae",
        "minecraft:stripped_warped_stem",
        "minecraft:verdant_froglight",
        "minecraft:warped_hyphae",
        "minecraft:warped_stem",
        "minecraft:waxed_copper_chain",
        "minecraft:waxed_exposed_copper_chain",
        "minecraft:waxed_oxidized_copper_chain",
        "minecraft:waxed_weathered_copper_chain",
        "minecraft:weathered_copper_chain",
    }
)

__all__ = [
    "DEFAULT_MIN_MIXING_SCORE",
    "FAMILY_MAX_AUTO_MIX_INTENSITY",
    "MASONRY_JOINT_TEXTURES",
    "MATERIAL_FREEDOM_PROFILES",
    "MAX_CHROMA_DIFF",
    "MAX_LIGHTNESS_DIFF",
    "MIN_MATERIAL_PROXIMITY",
    "MIXING_MATERIAL_SIMILARITY",
    "PROCESSED_PATTERN_TEXTURES",
    "USAGE_LOCATIONS",
    "CorrelatedFinishPenalty",
    "DirectionalAccentAdjustment",
    "LayerGroupMixingReport",
    "MaterialPaletteResolver",
    "MixingCompatibilityResult",
    "PaletteIntent",
    "PaletteResolutionError",
    "ResolvedDecorPalette",
    "ResolvedPalette",
    "ResolvedSlot",
    "SlotIntent",
    "VisualProfile",
    "classify_material_freedom_family",
    "compute_correlated_finish_penalty",
    "compute_directional_accent_adjustment",
    "compute_effective_scale",
    "compute_information_scalar",
    "compute_mixing_compatibility",
    "compute_pattern_conflict_penalty",
    "compute_stochastic_information",
    "compute_structural_information",
    "is_non_architectural_mixing_block",
    "is_non_architectural_palette_candidate",
    "oriented_directionality_diff",
    "oriented_directionality_kind",
    "resolve_material_palette",
    "resolve_scale_adaptive_budget",
    "resolve_visual_profile",
    "validate_layer_group_mixing",
]


class PaletteResolutionError(WorldForgeError, ValueError):
    """マテリアルパレット解決時に必須条件（派生形状等）を満たせない場合のエラー。"""


# MC 26.4.1 実測数値テーブルに基づく混合適性ハードゲート基準閾値（加工度ハード上限は廃止）
MAX_LIGHTNESS_DIFF: float = 0.18
MAX_CHROMA_DIFF: float = 0.035
MIN_MATERIAL_PROXIMITY: float = 0.45
DEFAULT_MIN_MIXING_SCORE: float = 0.45


def _build_symmetric_mixing_similarity(
    pairs: Sequence[tuple[str, str, float]],
) -> Mapping[tuple[str, str], float]:
    table: dict[tuple[str, str], float] = {}
    for a, b, score in pairs:
        val = float(score)
        table[(a, b)] = val
        table[(b, a)] = val
    return MappingProxyType(table)


# 同一面混色専用の材質互換表（BlockIndex.MATERIAL_SIMILARITY から分離し metal×石/コンクリート等を遮断）
MIXING_MATERIAL_SIMILARITY: Mapping[tuple[str, str], float] = _build_symmetric_mixing_similarity(
    (
        ("concrete", "plaster", 0.85),
        ("stone", "brick", 0.75),
        ("terracotta", "plaster", 0.75),
        ("stone", "mineral", 0.70),
        ("concrete", "terracotta", 0.70),
        ("soil", "sand", 0.65),
        ("brick", "terracotta", 0.60),
        ("mineral", "concrete", 0.55),
        ("mineral", "plaster", 0.55),
        ("stone", "concrete", 0.50),
        ("stone", "plaster", 0.50),
    )
)

# 7 材質系統の混色自由度・最大多様性プロファイル
MATERIAL_FREEDOM_PROFILES: Mapping[str, MaterialFreedomProfile] = MappingProxyType(
    {
        "light_stone": MaterialFreedomProfile("light_stone", 1.00, 5),
        "dark_stone": MaterialFreedomProfile("dark_stone", 0.82, 4),
        "wood": MaterialFreedomProfile("wood", 0.75, 4),
        "sandstone": MaterialFreedomProfile("sandstone", 0.68, 3),
        "brick": MaterialFreedomProfile("brick", 0.62, 3),
        "plaster_concrete": MaterialFreedomProfile("plaster_concrete", 0.35, 2),
        "metal_glass": MaterialFreedomProfile("metal_glass", 0.15, 1),
    }
)

# 7 材質系統の自動混合率上限（mix_intensity 未明示時のみ適用）
FAMILY_MAX_AUTO_MIX_INTENSITY: Mapping[str, float] = MappingProxyType(
    {
        "light_stone": 0.45,
        "dark_stone": 0.40,
        "wood": 0.30,
        "sandstone": 0.28,
        "brick": 0.26,
        "plaster_concrete": 0.16,
        "metal_glass": 0.08,
    }
)

_WOOD_SPECIES_RE = re.compile(r"^(?:stripped_)?([a-z_]+)_(?:planks|log|wood|stem|hyphae|mosaic|block)$")
_BARK_WOOD_SUFFIXES: tuple[str, ...] = ("_log", "_wood", "_stem", "_hyphae")
_BARK_WOOD_EXACT: frozenset[str] = frozenset({"bamboo_block"})
_NON_ARCHITECTURAL_EXACT: frozenset[str] = frozenset(
    {
        "reinforced_deepslate",
        # 鉱石・原鉱塊
        "raw_copper_block",
        "raw_gold_block",
        "raw_iron_block",
        "ancient_debris",
        "gilded_blackstone",
        # 植物・サンゴ・キノコ・巣塊
        "sponge",
        "wet_sponge",
        "melon",
        "pumpkin",
        "carved_pumpkin",
        "jack_o_lantern",
        "hay_block",
        "honeycomb_block",
        "resin_block",
        "dried_kelp_block",
        "brown_mushroom_block",
        "red_mushroom_block",
        "mushroom_stem",
        "nether_wart_block",
        "warped_wart_block",
        # 特殊・鉱物貯蔵・発光・スカルク塊
        "bedrock",
        "spawner",
        "budding_amethyst",
        "amethyst_block",
        "coal_block",
        "diamond_block",
        "emerald_block",
        "lapis_block",
        "redstone_block",
        "glowstone",
        "shroomlight",
        "sea_lantern",
        "ochre_froglight",
        "pearlescent_froglight",
        "verdant_froglight",
        "sculk",
        "sculk_catalyst",
        "potent_sulfur",
    }
)
_NON_ARCHITECTURAL_PALETTE_EXTRA_EXACT: frozenset[str] = frozenset(
    {
        # 未固結砂礫（material が glass に分類される砂系を補完）
        "sand",
        "red_sand",
        # 氷雪原塊（packed_ice_bricks, snow_bricks は保持）
        "ice",
        "frosted_ice",
        "blue_ice",
        "packed_ice",
        "snow",
        "snow_block",
        "powder_snow",
        "ice_crystal",
        # 植物苔原塊
        "moss_block",
        "pale_moss_block",
        "mangrove_roots",
        # 特殊塊
        "obsidian",
        "crying_obsidian",
        "netherrack",
        "gold_block",
        "netherite_block",
    }
)
_STONE_MINERAL_MATS: frozenset[str] = frozenset({"stone", "mineral"})
PROCESSED_PATTERN_TEXTURES: frozenset[str] = frozenset({"brick", "tile", "cut", "polished"})
MASONRY_JOINT_TEXTURES: frozenset[str] = frozenset({"brick", "tile"})
_FINISH_DECAY_WEIGHTS: tuple[float, ...] = (1.0, 0.35, 0.20, 0.10, 0.05)

# 建築フルブロック選定時に全 6 面フル支持を要求し、小物・植物・棚等の非フルキューブ混入を防ぐ
_FULL_CUBE_SUPPORT: Mapping[str, str] = MappingProxyType({face: "full" for face in FACE_ORDER})

# 建築スタイル名から BlockData 9 属性の正規テーマ名への対応
_THEME_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "medieval_cottage": "medieval",
        "compound_cottage": "medieval",
        "stone_keep": "medieval",
        "grand_hall": "classical",
        "japanese_hall": "rustic",
        "irimoya_manor": "rustic",
    }
)

_THEME_PREFERRED_PRIMARY: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        ("medieval", "roof"): "minecraft:spruce_planks",
        ("rustic", "wall"): "minecraft:oak_planks",
        ("rustic", "roof"): "minecraft:spruce_planks",
        ("classical", "roof"): "minecraft:bricks",
        ("gothic", "roof"): "minecraft:deepslate_tiles",
        ("japanese", "wall"): "minecraft:calcite",
        ("japanese", "foundation"): "minecraft:stone_bricks",
        ("industrial", "wall"): "minecraft:bricks",
    }
)


@dataclass(frozen=True, slots=True)
class VisualProfile:
    """混合適性・パレット評価で参照するブロック視覚プロファイル。"""

    block_id: str
    material: str
    sub_material: str | None
    texture: str
    degradation_kind: str
    degradation_stage: str
    processing_level: float
    pattern_regularity: float
    surface_roughness: float
    pattern_scale: float
    directionality_kind: str
    directionality_strength: float
    visual_complexity: float
    metallic_gloss: float
    border_prominence: float
    side_oklab: tuple[float, float, float] | None
    oxidation_waxed_chain: tuple[str, str, str, str] | None
    theme_affinity: Mapping[str, float]
    has_axis: bool = False
    target_face: str = "side"
    target_oklab: tuple[float, float, float] | None = None
    effective_state: BlockState | None = None
    state_oriented: bool = False


def _canonical_target_face(raw_face: str) -> str:
    if raw_face == "top":
        return "up"
    if raw_face == "bottom":
        return "down"
    return raw_face


def _swap_hv_kind(kind: str) -> str:
    if kind == "vertical":
        return "horizontal"
    if kind == "horizontal":
        return "vertical"
    return kind


def _inverse_facing_face_and_swap(
    world_face: str, cur_facing: str, def_facing: str
) -> tuple[str, bool]:
    """明示 ``facing`` が既定 ``def_facing`` から回転しているとき、``(モデル面, UV90度回転有無)`` を返す。"""
    if cur_facing == def_facing or world_face not in FACE_ORDER:
        return world_face, False

    # 水平面間の Y 軸回転: up/down 面は 90° / 270° 回転時に UV 方向交換（horizontal <-> vertical）
    if cur_facing in _HORIZONTAL_FACINGS and def_facing in _HORIZONTAL_FACINGS:
        steps = (_HORIZONTAL_FACINGS.index(cur_facing) - _HORIZONTAL_FACINGS.index(def_facing)) % 4
        if world_face in ("up", "down"):
            return world_face, steps in (1, 3)
        return _HORIZONTAL_FACINGS[(_HORIZONTAL_FACINGS.index(world_face) - steps) % 4], False

    # 6 方向 facing（up / down を含む）: まず cur_facing -> north へ逆回転し、次に north -> def_facing へ回転
    def _to_north(f: str, facing: str) -> tuple[str, bool]:
        if facing == "north":
            return f, False
        if facing in _HORIZONTAL_FACINGS:
            steps = _HORIZONTAL_FACINGS.index(facing)
            if f in ("up", "down"):
                return f, steps in (1, 3)
            return _HORIZONTAL_FACINGS[(_HORIZONTAL_FACINGS.index(f) - steps) % 4], False
        if facing == "up":
            mapped = {
                "up": "north",
                "down": "south",
                "north": "down",
                "south": "up",
                "east": "east",
                "west": "west",
            }[f]
            return mapped, f in ("east", "west")
        # facing == "down"
        mapped = {
            "down": "north",
            "up": "south",
            "north": "up",
            "south": "down",
            "east": "east",
            "west": "west",
        }[f]
        return mapped, f in ("east", "west")

    def _from_north(f: str, facing: str) -> tuple[str, bool]:
        if facing == "north":
            return f, False
        if facing in _HORIZONTAL_FACINGS:
            steps = _HORIZONTAL_FACINGS.index(facing)
            if f in ("up", "down"):
                return f, steps in (1, 3)
            return _HORIZONTAL_FACINGS[(_HORIZONTAL_FACINGS.index(f) + steps) % 4], False
        if facing == "up":
            mapped = {
                "north": "up",
                "south": "down",
                "down": "north",
                "up": "south",
                "east": "east",
                "west": "west",
            }[f]
            return mapped, f in ("east", "west")
        mapped = {
            "north": "down",
            "south": "up",
            "up": "north",
            "down": "south",
            "east": "east",
            "west": "west",
        }[f]
        return mapped, f in ("east", "west")

    mid_face, swap1 = _to_north(world_face, cur_facing)
    out_face, swap2 = _from_north(mid_face, def_facing)
    return out_face, (swap1 ^ swap2)


def _resolve_model_face_and_swap(
    *,
    norm_id: str,
    target_face: str,
    explicit_props: Mapping[str, str],
    eff_props: Mapping[str, str],
    default_props: Mapping[str, str],
    has_axis: bool,
) -> tuple[str, bool]:
    """世界面 ``target_face`` と BlockState 回転から ``(model_face, swap_hv)`` を決定する。"""
    model_face = target_face
    swap_hv = False

    # 1. 全 74 種 axis ブロック（axis in {x,y,z} default y 73種 + nether_portal axis in {x,z} default x）
    eff_axis = eff_props.get("axis")
    if has_axis and eff_axis is not None:
        if norm_id == "minecraft:nether_portal":
            if eff_axis == "z":
                if model_face in _HORIZONTAL_FACINGS:
                    model_face = _HORIZONTAL_FACINGS[(_HORIZONTAL_FACINGS.index(model_face) - 1) % 4]
                elif model_face in ("up", "down"):
                    swap_hv = not swap_hv
        else:
            if eff_axis == "x":
                if model_face == "east":
                    model_face = "up"
                elif model_face == "west":
                    model_face = "down"
                elif model_face in ("north", "south", "side"):
                    model_face = "side"
                    swap_hv = not swap_hv
                elif model_face in ("up", "down"):
                    # axis=x の上下面は Y 軸が東西 (X) 方向へ 90° 回転するため UV 方向交換が発生する
                    model_face = "side"
                    swap_hv = not swap_hv
            elif eff_axis == "z":
                if model_face == "south":
                    model_face = "up"
                elif model_face == "north":
                    model_face = "down"
                elif model_face in ("east", "west", "side"):
                    model_face = "side"
                    swap_hv = not swap_hv
                elif model_face in ("up", "down"):
                    # axis=z の上下面は UV 回転なし
                    model_face = "side"

    # 2. 明示 facing 回転
    if "facing" in explicit_props and explicit_props["facing"] in _ALL_FACINGS:
        def_facing = default_props.get("facing", "north")
        model_face, facing_swap = _inverse_facing_face_and_swap(
            model_face, explicit_props["facing"], def_facing
        )
        if facing_swap:
            swap_hv = not swap_hv

    # 3. 明示 half 反転
    if "half" in explicit_props and explicit_props["half"] in ("top", "bottom"):
        def_half = default_props.get("half", "bottom")
        if explicit_props["half"] != def_half:
            if model_face == "up":
                model_face = "down"
            elif model_face == "down":
                model_face = "up"

    return model_face, swap_hv


def _profile_from_record(
    rec: BlockRecordV3,
    *,
    target_face: str = "side",
    model_face: str = "side",
    swap_hv: bool = False,
    effective_state: BlockState | None = None,
    state_oriented: bool = False,
) -> VisualProfile:
    fv = resolve_record_face_visual(rec, model_face)
    proc = float(fv["processingLevel"]) if fv is not None else rec.processing_level
    reg = float(fv["patternRegularity"]) if fv is not None else rec.pattern_regularity
    rough = float(fv["surfaceRoughness"]) if fv is not None else rec.surface_roughness
    scale = float(fv["patternScale"]) if fv is not None else rec.pattern_scale
    dir_kind = str(fv["directionality"]["kind"]) if fv is not None else rec.directionality_kind
    dir_strength = (
        float(fv["directionality"]["strength"]) if fv is not None else rec.directionality_strength
    )
    comp = float(fv["visualComplexity"]) if fv is not None else rec.visual_complexity
    gloss = float(fv["metallicGloss"]) if fv is not None else rec.metallic_gloss
    border = float(fv["borderProminence"]) if fv is not None else rec.border_prominence
    if swap_hv:
        dir_kind = _swap_hv_kind(dir_kind)

    side_oklab = rec.face_oklab.get("side")
    target_oklab = rec.face_oklab.get(model_face)
    if target_oklab is None:
        target_oklab = side_oklab
    eff_state = (
        effective_state
        if effective_state is not None
        else BlockState(rec.block_id, tuple(sorted(rec.default_properties.items())))
    )

    return VisualProfile(
        block_id=rec.block_id,
        material=rec.material,
        sub_material=rec.sub_material,
        texture=rec.texture,
        degradation_kind=rec.degradation_kind,
        degradation_stage=rec.degradation_stage,
        processing_level=proc,
        pattern_regularity=reg,
        surface_roughness=rough,
        pattern_scale=scale,
        directionality_kind=dir_kind,
        directionality_strength=dir_strength,
        visual_complexity=comp,
        metallic_gloss=gloss,
        border_prominence=border,
        side_oklab=side_oklab,
        oxidation_waxed_chain=rec.oxidation_waxed_chain,
        theme_affinity=rec.theme_affinity,
        has_axis=("axis" in rec.default_properties or "axis" in rec.properties),
        target_face=target_face,
        target_oklab=target_oklab,
        effective_state=eff_state,
        state_oriented=state_oriented,
    )


def _lookup_bundled_face_visual(
    face_map: Mapping[str, Any] | None,
    model_face: str,
    base_entry: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    if not face_map:
        return None
    if model_face in ("up", "top"):
        keys: tuple[str, ...] = ("up", "end")
    elif model_face in ("down", "bottom"):
        keys = ("down", "end")
    elif model_face in ("north", "south", "west", "east"):
        keys = (model_face, "side")
    else:
        keys = ("side",)
    for k in keys:
        if k in face_map:
            return decode_face_visual_entry(face_map[k], base=base_entry)
    return None


def resolve_visual_profile(
    block_or_state: str | BlockState,
    index: BlockIndex | None = None,
    *,
    usage: str | None = None,
    face: str | None = None,
) -> VisualProfile | None:
    """BlockIndex 優先・同梱 26.4.1 数値テーブル補完で面・回転対応の視覚プロファイルを取得する。

    - ``block_or_state``: ブロック ID・BlockState 文字列（例 ``minecraft:oak_log[axis=x]``）・``BlockState``
    - ``usage``: 7 使用箇所（``USAGE_LOCATIONS``）または ``SEMANTIC_USAGES`` 別名
    - ``face``: ``VALID_QUERY_FACES``（``auto``/明示面; 明示面優先）
    """
    if usage is not None and usage not in _VALID_PROFILE_USAGES:
        raise WorldForgeError(
            f"未対応の usage 指定です: {usage!r}（利用可能: {tuple(sorted(_VALID_PROFILE_USAGES))}）"
        )
    if face is not None and face not in VALID_QUERY_FACES:
        raise WorldForgeError(f"未対応の face 指定です: {face!r}")

    if isinstance(block_or_state, BlockState):
        parsed = block_or_state
    else:
        raw_str = str(block_or_state).strip()
        if "[" in raw_str:
            parsed = BlockState.parse(raw_str)
        else:
            parsed = BlockState.of(normalize_block_id(raw_str))

    idx = default_block_index() if index is None else index
    norm_id = parsed.id
    explicit_props = dict(parsed.properties)
    has_explicit_state_props = bool(explicit_props)
    state_oriented = bool(has_explicit_state_props or usage is not None or face is not None)

    raw_face = "auto" if face is None else face
    target_face = _canonical_target_face(resolve_query_face(raw_face, usage))

    rec = idx.get(norm_id)
    if rec is not None:
        explicit_axis = explicit_props.get("axis")
        allowed_axes = rec.properties.get("axis")
        if explicit_axis is not None:
            if allowed_axes is not None:
                if explicit_axis not in allowed_axes:
                    raise WorldForgeError(
                        f"{norm_id}: 不正な axis 値です: {explicit_axis!r}（許容値: {allowed_axes}）"
                    )
            elif explicit_axis not in _VALID_AXIS_VALUES:
                raise WorldForgeError(f"{norm_id}: 不正な axis 値です: {explicit_axis!r}")

        eff_state = parsed.with_defaults(rec.default_properties)
        has_axis = "axis" in rec.default_properties or "axis" in rec.properties
        # 明示軸がなく対象ブロックが該当 axis を持つ場合のみ、pillar -> axis=y / beam -> axis=x を暗黙適用
        if explicit_axis is None and has_axis:
            effective_allowed = allowed_axes if allowed_axes is not None else _VALID_AXIS_VALUES
            if usage == "pillar" and "y" in effective_allowed:
                eff_state = eff_state.with_property("axis", "y")
            elif usage == "beam" and "x" in effective_allowed:
                eff_state = eff_state.with_property("axis", "x")

        # decor で明示面指定がなく側面色が欠損している場合（カーペット等）は上面 (up) へフォールバック
        if (
            usage == "decor"
            and face in (None, "auto")
            and target_face == "side"
            and rec.face_oklab.get("side") is None
            and rec.face_oklab.get("up") is not None
        ):
            target_face = "up"

        eff_props = dict(eff_state.properties)
        model_face, swap_hv = _resolve_model_face_and_swap(
            norm_id=norm_id,
            target_face=target_face,
            explicit_props=explicit_props,
            eff_props=eff_props,
            default_props=rec.default_properties,
            has_axis=has_axis,
        )
        return _profile_from_record(
            rec,
            target_face=target_face,
            model_face=model_face,
            swap_hv=swap_hv,
            effective_state=eff_state,
            state_oriented=state_oriented,
        )

    # 同梱 26.4.1 数値テーブルフォールバック（正確な 74 種 axis 集合で判定）
    has_axis = norm_id in _KNOWN_XYZ_AXIS_BLOCKS or norm_id in _KNOWN_XZ_AXIS_BLOCKS
    explicit_axis = explicit_props.get("axis")
    if explicit_axis is not None:
        allowed_fallback = ("x", "z") if norm_id in _KNOWN_XZ_AXIS_BLOCKS else ("x", "y", "z")
        if explicit_axis not in allowed_fallback:
            raise WorldForgeError(
                f"{norm_id}: 不正な axis 値です: {explicit_axis!r}（許容値: {allowed_fallback}）"
            )

    _, bundled = load_bundled_visual_attributes(idx.version)
    entry = bundled.get(norm_id)
    if entry is None:
        return None

    path = norm_id.partition(":")[2]
    shape, _ = _shape_and_base(path)
    mat = _material(path, set())
    sem = extract_semantic_attributes(
        norm_id,
        {"material": mat, "shape": shape},
        minecraft_version=idx.version,
    )
    deg = sem.get("degradation", {})
    default_props: dict[str, str] = {}
    if has_axis:
        default_props["axis"] = "x" if norm_id in _KNOWN_XZ_AXIS_BLOCKS else "y"
    eff_state = parsed.with_defaults(default_props)
    if explicit_axis is None and has_axis:
        allowed_fb = ("x", "z") if norm_id in _KNOWN_XZ_AXIS_BLOCKS else ("x", "y", "z")
        if usage == "pillar" and "y" in allowed_fb:
            eff_state = eff_state.with_property("axis", "y")
        elif usage == "beam" and "x" in allowed_fb:
            eff_state = eff_state.with_property("axis", "x")
    eff_props = dict(eff_state.properties)
    model_face, swap_hv = _resolve_model_face_and_swap(
        norm_id=norm_id,
        target_face=target_face,
        explicit_props=explicit_props,
        eff_props=eff_props,
        default_props=default_props,
        has_axis=has_axis,
    )

    _, bundled_faces = load_bundled_face_visual_attributes(idx.version)
    fv = _lookup_bundled_face_visual(bundled_faces.get(norm_id), model_face, entry)
    src_entry = fv if fv is not None else entry
    dir_raw = src_entry["directionality"]
    dir_kind = _swap_hv_kind(str(dir_raw["kind"])) if swap_hv else str(dir_raw["kind"])
    return VisualProfile(
        block_id=norm_id,
        material=mat,
        sub_material=sem.get("subMaterial"),
        texture=str(sem.get("texture", "other")),
        degradation_kind=str(deg.get("kind", "none")),
        degradation_stage=str(deg.get("stage", "clean")),
        processing_level=float(src_entry["processingLevel"]),
        pattern_regularity=float(src_entry["patternRegularity"]),
        surface_roughness=float(src_entry["surfaceRoughness"]),
        pattern_scale=float(src_entry["patternScale"]),
        directionality_kind=dir_kind,
        directionality_strength=float(dir_raw["strength"]),
        visual_complexity=float(src_entry["visualComplexity"]),
        metallic_gloss=float(src_entry["metallicGloss"]),
        border_prominence=float(src_entry["borderProminence"]),
        side_oklab=None,
        oxidation_waxed_chain=copper_oxidation_chain(norm_id, waxed=True),
        theme_affinity=MappingProxyType(dict(entry["themeAffinity"])),
        has_axis=has_axis,
        target_face=target_face,
        target_oklab=None,
        effective_state=eff_state,
        state_oriented=state_oriented,
    )


def _resolve_wood_species(profile: VisualProfile) -> str | None:
    """木材ブロックの樹種を解決する（sub_material 欠損時は標準 ID 接頭辞から補完し、未解決は None）。"""
    if profile.material != "wood":
        return None
    if profile.sub_material is not None:
        return profile.sub_material
    path = profile.block_id.partition(":")[2]
    match = _WOOD_SPECIES_RE.match(path)
    if match is None:
        return None
    return match.group(1)


def _effective_sub_material(profile: VisualProfile) -> str | None:
    if profile.material == "wood":
        return _resolve_wood_species(profile)
    return profile.sub_material


def _mixing_material_prox(pa: VisualProfile, pb: VisualProfile) -> float:
    if pa.material == pb.material:
        return 1.0
    sub_a = _effective_sub_material(pa)
    sub_b = _effective_sub_material(pb)
    if sub_a is not None and sub_a == sub_b:
        return 1.0
    return float(MIXING_MATERIAL_SIMILARITY.get((pa.material, pb.material), 0.10))


def _sub_material_penalty(pa: VisualProfile, pb: VisualProfile) -> float:
    sub_a = _effective_sub_material(pa)
    sub_b = _effective_sub_material(pb)
    if pa.material in _STONE_MINERAL_MATS and pb.material in _STONE_MINERAL_MATS:
        if sub_a is not None and sub_b is not None and sub_a != sub_b:
            if pa.texture in PROCESSED_PATTERN_TEXTURES and pb.texture in PROCESSED_PATTERN_TEXTURES:
                if pa.texture in MASONRY_JOINT_TEXTURES or pb.texture in MASONRY_JOINT_TEXTURES:
                    return 0.185
                return 0.095
            return 0.035
        return 0.0
    if pa.material == "wood" and pb.material == "wood":
        if sub_a is not None and sub_b is not None and sub_a != sub_b:
            return 0.040
        return 0.0
    return 0.0


def compute_pattern_conflict_penalty(pa: VisualProfile, pb: VisualProfile) -> float:
    """加工模様同士の異模様競合ペナルティ（texture × pattern_scale × border_prominence）を算出する。"""
    if (
        pa.texture not in PROCESSED_PATTERN_TEXTURES
        or pb.texture not in PROCESSED_PATTERN_TEXTURES
        or pa.texture == pb.texture
    ):
        return 0.0

    d_s = abs(pa.pattern_scale - pb.pattern_scale)
    d_b = abs(pa.border_prominence - pb.border_prominence)
    b_geom = math.sqrt(max(0.0, pa.border_prominence) * max(0.0, pb.border_prominence))

    in_masonry_a = pa.texture in MASONRY_JOINT_TEXTURES
    in_masonry_b = pb.texture in MASONRY_JOINT_TEXTURES
    if in_masonry_a and in_masonry_b:
        return round(0.045 + 0.18 * d_s + 0.12 * d_b, 6)
    if in_masonry_a != in_masonry_b:
        return round(0.040 + 0.14 * b_geom + 0.10 * d_s, 6)
    return round(0.020 + 0.08 * d_s + 0.06 * d_b, 6)


def _is_same_wood_species(pa: VisualProfile, pb: VisualProfile) -> bool:
    sa = _resolve_wood_species(pa)
    sb = _resolve_wood_species(pb)
    return sa is not None and sb is not None and sa == sb


def _is_bark_wood(block_id: str) -> bool:
    """外樹皮ドメイン（非 stripped_ の *_log/*_wood/*_stem/*_hyphae/bamboo_block）かを判定する。"""
    path = block_id.partition(":")[2]
    return not path.startswith("stripped_") and (
        path.endswith(_BARK_WOOD_SUFFIXES) or path in _BARK_WOOD_EXACT
    )


def is_non_architectural_mixing_block(
    block_id: str,
    profile: VisualProfile | None = None,
) -> bool:
    """建築面の混色候補から除外すべき非建築ブロックかを判定する（Layer 1）。"""
    path = normalize_block_id(block_id).partition(":")[2]
    if (
        path in _NON_ARCHITECTURAL_EXACT
        or path.endswith("_glazed_terracotta")
        or path.endswith("_ore")
        or path.endswith("_concrete_powder")
        or path.endswith("_coral_block")
    ):
        return True
    if profile is not None:
        if profile.material == "ore":
            return True
        if profile.sub_material in ("glazed_terracotta", "concrete_powder"):
            return True
    return False


def is_non_architectural_palette_candidate(rec: BlockRecordV3) -> bool:
    """自動建築パレット候補（主材・変化材・湿潤層・装飾）から除外すべき非建築ブロックかを判定する（Layer 2）。"""
    if is_non_architectural_mixing_block(rec.block_id):
        return True
    if rec.material == "ore":
        return True
    if rec.sub_material in ("glazed_terracotta", "concrete_powder"):
        return True
    if rec.material in ("soil", "sand") and rec.block_id != "minecraft:packed_mud":
        return True
    if rec.material == "wool":
        return True
    path = rec.block_id.partition(":")[2]
    if path in _NON_ARCHITECTURAL_PALETTE_EXTRA_EXACT:
        return True
    return False


def _has_facing_property(rec: BlockRecordV3 | None) -> bool:
    if rec is None:
        return False
    return "facing" in rec.properties or "facing" in rec.default_properties


def oriented_directionality_kind(profile: VisualProfile) -> str:
    """軸付き木材は水平接線軸へ 90 度回転後の実測方向性（vertical <-> horizontal）へ変換する。

    ``profile.state_oriented=True``（状態・用途・面指定による回転解決済み）の場合は二重反転を防止し、
    そのまま ``profile.directionality_kind`` を返す。
    """
    kind = profile.directionality_kind
    if profile.state_oriented:
        return kind
    if profile.material == "wood" and profile.has_axis:
        if kind == "vertical":
            return "horizontal"
        if kind == "horizontal":
            return "vertical"
    return kind


def oriented_directionality_diff(pa: VisualProfile, pb: VisualProfile) -> float:
    """回転後方向性に基づく方向性非類似度 d_dir_oriented ∈ [0, 1] を返す。"""
    ka = oriented_directionality_kind(pa)
    kb = oriented_directionality_kind(pb)
    sa, sb = pa.directionality_strength, pb.directionality_strength
    if ka == kb:
        return 0.0
    if ka == "isotropic":
        return 0.5 * sb
    if kb == "isotropic":
        return 0.5 * sa
    if "grid" in (ka, kb):
        return 0.55 * max(sa, sb)
    return max(sa, sb)


def compute_structural_information(profile: VisualProfile) -> float:
    """視覚プロファイルから構造情報量スカラー I_struct(b) を算出する。"""
    return round(
        0.40 * profile.visual_complexity
        + 0.35 * profile.pattern_regularity
        + 0.25 * profile.border_prominence,
        6,
    )


def compute_stochastic_information(profile: VisualProfile) -> float:
    """視覚プロファイルから確率的粗さ情報量スカラー I_stoch(b) を算出する。"""
    return round(
        profile.surface_roughness * (1.0 - 0.55 * profile.pattern_regularity),
        6,
    )


def compute_information_scalar(profile: VisualProfile) -> float:
    """視覚プロファイルから単一情報量スカラー I(b) を算出する（I_struct の後方互換エイリアス）。"""
    return compute_structural_information(profile)


@dataclass(frozen=True, slots=True)
class DirectionalAccentAdjustment:
    """有向ベース→アクセント補正（Layer ① 候補順位校正・非対称比率倍率）の内訳。"""

    base_block: str
    accent_block: str
    base_information: float
    accent_information: float
    rest_bonus: float
    salience_penalty: float
    same_sub_bonus: float
    total_adjustment: float
    weight_multiplier: float = 1.0


def compute_directional_accent_adjustment(
    base_block: str | VisualProfile,
    accent_block: str | VisualProfile,
    index: BlockIndex | None = None,
) -> DirectionalAccentAdjustment:
    """主材（base）に対する変化材（accent）の有向視覚補正と比率倍率を算出する。"""
    idx = default_block_index() if index is None else index
    p_base = (
        base_block
        if isinstance(base_block, VisualProfile)
        else resolve_visual_profile(base_block, idx)
    )
    p_acc = (
        accent_block
        if isinstance(accent_block, VisualProfile)
        else resolve_visual_profile(accent_block, idx)
    )
    base_id = p_base.block_id if p_base is not None else normalize_block_id(str(base_block))
    acc_id = p_acc.block_id if p_acc is not None else normalize_block_id(str(accent_block))
    if p_base is None or p_acc is None:
        return DirectionalAccentAdjustment(
            base_block=base_id,
            accent_block=acc_id,
            base_information=0.0,
            accent_information=0.0,
            rest_bonus=0.0,
            salience_penalty=0.0,
            same_sub_bonus=0.0,
            total_adjustment=0.0,
            weight_multiplier=1.0,
        )

    i_base = compute_structural_information(p_base)
    i_acc = compute_structural_information(p_acc)
    i_stoch_base = compute_stochastic_information(p_base)
    i_stoch_acc = compute_stochastic_information(p_acc)
    di_neg = max(0.0, i_base - i_acc)
    di_pos = max(0.0, i_acc - i_base)
    db_pos = max(0.0, p_acc.border_prominence - p_base.border_prominence)
    di_stoch_excess = max(0.0, i_stoch_acc - i_stoch_base - 0.35)

    rest_bonus = 0.05 * min(di_neg, 0.30)
    salience_penalty = 0.14 * di_pos + 0.20 * (0.45 + 0.55 * p_acc.processing_level) * db_pos
    weight_multiplier = max(
        0.40,
        min(
            1.15,
            1.0
            + 0.25 * min(di_neg, 0.30)
            - 0.85 * di_pos
            - 0.55 * db_pos
            - 0.15 * di_stoch_excess,
        ),
    )

    same_sub_bonus = 0.0
    sub_base = _effective_sub_material(p_base)
    sub_acc = _effective_sub_material(p_acc)
    if sub_base is not None and sub_base == sub_acc:
        if p_base.material in _STONE_MINERAL_MATS and p_acc.material in _STONE_MINERAL_MATS:
            same_sub_bonus = 0.035
        elif p_base.material == "wood" and p_acc.material == "wood":
            same_sub_bonus = 0.045

    total = round(rest_bonus + same_sub_bonus - salience_penalty, 6)
    return DirectionalAccentAdjustment(
        base_block=base_id,
        accent_block=acc_id,
        base_information=i_base,
        accent_information=i_acc,
        rest_bonus=round(rest_bonus, 6),
        salience_penalty=round(salience_penalty, 6),
        same_sub_bonus=round(same_sub_bonus, 6),
        total_adjustment=total,
        weight_multiplier=round(weight_multiplier, 6),
    )


# P2 移行までの非公開名互換エイリアス
_VisualProfile = VisualProfile
_resolve_visual_profile = resolve_visual_profile
_oriented_directionality_kind = oriented_directionality_kind
_oriented_directionality_diff = oriented_directionality_diff


@dataclass(frozen=True, slots=True)
class CorrelatedFinishPenalty:
    """相関 5 属性（加工度・粗さ・境界・規則性・方向性）の代表主軸＋減衰残差集約結果。"""

    total: float
    correlation_discount: float
    raw_sum: float
    components: Mapping[str, float]


def compute_correlated_finish_penalty(
    *,
    processing_diff: float,
    roughness_diff: float,
    border_diff: float,
    regularity_diff: float,
    directionality_diff: float,
) -> CorrelatedFinishPenalty:
    """相関 5 属性の個別減点を降順ソートし、代表主軸＋減衰残差で集約する純関数。

    ``palette_resolver`` の ``S_mix`` および ``verify/texturing.py`` の評価 ⑦ で共用する。
    """
    c_proc = 0.09 * abs(float(processing_diff))
    c_rough = 0.14 * abs(float(roughness_diff))
    c_border = 0.13 * abs(float(border_diff))
    c_reg = 0.10 * abs(float(regularity_diff))
    c_dir = 0.13 * abs(float(directionality_diff))

    ordered = sorted((c_proc, c_rough, c_border, c_reg, c_dir), reverse=True)
    total = sum(w * c for w, c in zip(_FINISH_DECAY_WEIGHTS, ordered, strict=True))
    raw_sum = sum(ordered)
    discount = max(0.0, raw_sum - total)
    return CorrelatedFinishPenalty(
        total=round(total, 6),
        correlation_discount=round(discount, 6),
        raw_sum=round(raw_sum, 6),
        components=MappingProxyType(
            {
                "processing_level": round(c_proc, 6),
                "roughness": round(c_rough, 6),
                "border_prominence": round(c_border, 6),
                "pattern_regularity": round(c_reg, 6),
                "directionality": round(c_dir, 6),
            }
        ),
    )


def classify_material_freedom_family(
    block_id: str,
    index: BlockIndex | None = None,
) -> MaterialFreedomProfile:
    """ブロックを 7 材質系統自由度テーブルのいずれかへ分類する。"""
    idx = default_block_index() if index is None else index
    norm_id = normalize_block_id(block_id)
    prof = _resolve_visual_profile(norm_id, idx)
    if prof is None:
        return MATERIAL_FREEDOM_PROFILES["plaster_concrete"]

    path = norm_id.partition(":")[2]
    mat = prof.material
    sub = prof.sub_material
    if mat in ("metal", "glass"):
        return MATERIAL_FREEDOM_PROFILES["metal_glass"]
    if mat in ("concrete", "plaster", "terracotta"):
        return MATERIAL_FREEDOM_PROFILES["plaster_concrete"]
    if mat == "brick":
        return MATERIAL_FREEDOM_PROFILES["brick"]
    if mat == "wood":
        return MATERIAL_FREEDOM_PROFILES["wood"]
    if sub == "sandstone" or "sandstone" in path:
        return MATERIAL_FREEDOM_PROFILES["sandstone"]
    if mat in ("stone", "mineral"):
        if sub in ("deepslate", "blackstone", "basalt") or (
            prof.side_oklab is not None and prof.side_oklab[0] < 0.45
        ):
            return MATERIAL_FREEDOM_PROFILES["dark_stone"]
        return MATERIAL_FREEDOM_PROFILES["light_stone"]
    return MATERIAL_FREEDOM_PROFILES["plaster_concrete"]


def compute_effective_scale(scale: SurfaceScaleContext) -> float:
    """対象面の物理寸法と視認距離から実効スケール S_eff ∈ [0, 1] を算出する。"""
    l_min = min(scale.short_side, scale.long_side)
    l_max = max(scale.short_side, scale.long_side)
    l_geom = (l_min**0.65) * (l_max**0.35) * (min(1.0, l_min / 4.0) ** 0.5)
    f_dist = max(0.55, min(1.65, (max(2.0, scale.viewing_distance) / 16.0) ** 0.35))
    s_eff = math.log1p(max(0.0, l_geom * f_dist - 3.0)) / math.log(33.0)
    return max(0.0, min(1.0, s_eff))


def resolve_scale_adaptive_budget(
    scale: SurfaceScaleContext,
    freedom_profile: MaterialFreedomProfile,
) -> tuple[float, int, AttributeTolerance]:
    """実効スケールと材質自由度から ``(S_eff, K_auto, AttributeTolerance)`` を算出する。"""
    s_eff = compute_effective_scale(scale)
    eff_energy = s_eff * freedom_profile.freedom
    k_auto = max(1, min(freedom_profile.max_diversity, 1 + math.floor(4.2 * eff_energy + 0.35)))
    tau_auto = max(0.15, min(0.95, 0.20 + 0.75 * eff_energy))
    return (round(s_eff, 6), k_auto, AttributeTolerance.from_scalar(tau_auto))


@dataclass(frozen=True, slots=True)
class MixingCompatibilityResult:
    """2 ブロック間の面内混合適性評価結果。"""

    block_a: str
    block_b: str
    compatible: bool
    score: float
    reasons: tuple[str, ...] = ()
    processing_diff: float | None = None
    lightness_diff: float | None = None
    correlation_discount: float = 0.0
    penalties: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "blockA": self.block_a,
            "blockB": self.block_b,
            "compatible": self.compatible,
            "score": self.score,
            "reasons": list(self.reasons),
            "processingDiff": self.processing_diff,
            "lightnessDiff": self.lightness_diff,
            "correlationDiscount": self.correlation_discount,
            "penalties": dict(self.penalties),
        }


@dataclass(frozen=True, slots=True)
class LayerGroupMixingReport:
    """層グループ内の全採用候補ペアワイズ混合適性レポート。"""

    block_ids: tuple[str, ...]
    compatible: bool
    min_score: float
    mean_score: float
    pair_results: tuple[MixingCompatibilityResult, ...]
    incompatible_pairs: tuple[MixingCompatibilityResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "blockIds": list(self.block_ids),
            "compatible": self.compatible,
            "minScore": self.min_score,
            "meanScore": self.mean_score,
            "pairCount": len(self.pair_results),
            "incompatiblePairs": [p.to_dict() for p in self.incompatible_pairs],
        }


def _is_chroma_exempt_weather_pair(
    id_a: str,
    id_b: str,
    pa: _VisualProfile,
    pb: _VisualProfile,
    index: BlockIndex,
    *,
    max_lightness_diff: float,
    max_chroma_diff: float,
    usage: str | None = None,
    face: str | None = None,
) -> bool:
    """色度差免除対象（同一銅酸化連鎖、または苔/ひび除去基底同士が明度・色度条件を満たすペア）か判定する。"""
    if pa.oxidation_waxed_chain is not None and pa.oxidation_waxed_chain == pb.oxidation_waxed_chain:
        return True
    if not any(p.degradation_kind in ("mossy", "cracked") for p in (pa, pb)):
        return False
    base_a = id_a.partition(":")[2].removeprefix("mossy_").removeprefix("cracked_")
    base_b = id_b.partition(":")[2].removeprefix("mossy_").removeprefix("cracked_")
    if base_a == base_b:
        return True
    clean_a = resolve_visual_profile(f"minecraft:{base_a}", index, usage=usage, face=face)
    clean_b = resolve_visual_profile(f"minecraft:{base_b}", index, usage=usage, face=face)
    if clean_a is None or clean_b is None:
        return False
    lab_a = clean_a.target_oklab if clean_a.target_oklab is not None else clean_a.side_oklab
    lab_b = clean_b.target_oklab if clean_b.target_oklab is not None else clean_b.side_oklab
    if lab_a is None or lab_b is None:
        return False
    clean_dl = abs(lab_a[0] - lab_b[0])
    clean_dc = math.hypot(lab_a[1] - lab_b[1], lab_a[2] - lab_b[2])
    return clean_dl <= max_lightness_diff and clean_dc <= max_chroma_diff


def compute_mixing_compatibility(
    block_a: str | BlockState,
    block_b: str | BlockState,
    index: BlockIndex | None = None,
    *,
    min_score: float | None = None,
    tolerance: AttributeTolerance | None = None,
    allow_fantasy: bool = False,
    usage: str | None = None,
    face: str | None = None,
) -> MixingCompatibilityResult:
    """2 ブロックを同一面内へ混色できるか（混合適性）を評価する。

    ハードゲートは除外対象/不明ブロック/不明色・異材質・明度差・色度差の 4 条件のみとし、
    加工度を含む相関 5 属性は代表主軸＋減衰残差で連続減点評価する。
    """
    idx = default_block_index() if index is None else index
    raw_a = block_a.to_string() if isinstance(block_a, BlockState) else str(block_a)
    raw_b = block_b.to_string() if isinstance(block_b, BlockState) else str(block_b)
    id_a = block_a.id if isinstance(block_a, BlockState) else normalize_block_id(raw_a.split("[", 1)[0])
    id_b = block_b.id if isinstance(block_b, BlockState) else normalize_block_id(raw_b.split("[", 1)[0])

    max_l = tolerance.max_lightness_diff if tolerance is not None else MAX_LIGHTNESS_DIFF
    max_c = tolerance.max_chroma_diff if tolerance is not None else MAX_CHROMA_DIFF
    eff_min_score = (
        float(min_score)
        if min_score is not None
        else (tolerance.min_mixing_score if tolerance is not None else DEFAULT_MIN_MIXING_SCORE)
    )

    pa = resolve_visual_profile(block_a, idx, usage=usage, face=face)
    pb = resolve_visual_profile(block_b, idx, usage=usage, face=face)
    if is_non_architectural_mixing_block(id_a, pa) or is_non_architectural_mixing_block(id_b, pb):
        return MixingCompatibilityResult(
            block_a=id_a,
            block_b=id_b,
            compatible=False,
            score=0.0,
            reasons=("non_architectural_block",),
        )

    if is_block_excluded(id_a, block_index=idx, allow_fantasy=allow_fantasy) or is_block_excluded(
        id_b, block_index=idx, allow_fantasy=allow_fantasy
    ):
        return MixingCompatibilityResult(
            block_a=id_a,
            block_b=id_b,
            compatible=False,
            score=0.0,
            reasons=("excluded_block",),
        )
    if pa is None or pb is None:
        return MixingCompatibilityResult(
            block_a=id_a,
            block_b=id_b,
            compatible=False,
            score=0.0,
            reasons=("unknown_block",),
        )

    if id_a == id_b and pa.effective_state == pb.effective_state:
        return MixingCompatibilityResult(
            block_a=id_a,
            block_b=id_b,
            compatible=True,
            score=1.0,
            reasons=(),
            processing_diff=0.0,
            lightness_diff=0.0,
            correlation_discount=0.0,
        )

    mat_prox = _mixing_material_prox(pa, pb)
    proc_diff = round(abs(pa.processing_level - pb.processing_level), 6)
    lab_a = pa.target_oklab if pa.target_oklab is not None else pa.side_oklab
    lab_b = pb.target_oklab if pb.target_oklab is not None else pb.side_oklab
    if lab_a is None or lab_b is None:
        return MixingCompatibilityResult(
            block_a=id_a,
            block_b=id_b,
            compatible=False,
            score=0.0,
            reasons=("unknown_color",),
            processing_diff=proc_diff,
            lightness_diff=None,
        )

    light_diff = round(abs(lab_a[0] - lab_b[0]), 6)
    chroma_diff = math.hypot(lab_a[1] - lab_b[1], lab_a[2] - lab_b[2])
    weather_pair = _is_chroma_exempt_weather_pair(
        id_a,
        id_b,
        pa,
        pb,
        idx,
        max_lightness_diff=max_l,
        max_chroma_diff=max_c,
        usage=usage,
        face=face,
    )

    hard_reasons: list[str] = []
    if mat_prox < MIN_MATERIAL_PROXIMITY:
        hard_reasons.append("material_mismatch")
    if pa.material == "wood" and pb.material == "wood" and (_is_bark_wood(id_a) != _is_bark_wood(id_b)):
        hard_reasons.append("wood_bark_mismatch")
    if light_diff > max_l:
        hard_reasons.append("lightness_mismatch")
    if not weather_pair and chroma_diff > max_c:
        hard_reasons.append("chroma_mismatch")

    if hard_reasons:
        return MixingCompatibilityResult(
            block_a=id_a,
            block_b=id_b,
            compatible=False,
            score=0.0,
            reasons=tuple(hard_reasons),
            processing_diff=proc_diff,
            lightness_diff=light_diff,
        )

    chroma_a = math.hypot(lab_a[1], lab_a[2])
    chroma_b = math.hypot(lab_b[1], lab_b[2])
    alpha_achrom = max(0.0, 1.0 - min(chroma_a, chroma_b) / 0.005)

    chroma_eff = 0.0 if weather_pair else chroma_diff
    p_lightness = light_diff
    p_chroma = (0.06 + 0.14 * alpha_achrom) * (chroma_eff / 0.035)
    p_color = p_lightness + p_chroma

    p_material = 0.12 * (1.0 - mat_prox)
    p_sub_material = _sub_material_penalty(pa, pb)
    p_scale = 0.08 * abs(pa.pattern_scale - pb.pattern_scale)
    p_macro = p_material + p_sub_material + p_scale

    comp_a = pa.visual_complexity
    comp_b = pb.visual_complexity
    comp_diff = abs(comp_a - comp_b)
    p_complexity = 0.04 * comp_diff + 2.00 * max(0.0, 1.0 - min(comp_a, comp_b) / 0.06) * max(
        0.0, comp_diff - 0.05
    )

    p_pattern_conflict = compute_pattern_conflict_penalty(pa, pb)

    d_dir = oriented_directionality_diff(pa, pb)
    finish = compute_correlated_finish_penalty(
        processing_diff=proc_diff,
        roughness_diff=abs(pa.surface_roughness - pb.surface_roughness),
        border_diff=abs(pa.border_prominence - pb.border_prominence),
        regularity_diff=abs(pa.pattern_regularity - pb.pattern_regularity),
        directionality_diff=d_dir,
    )

    penalties: dict[str, float] = {
        "lightness": round(p_lightness, 6),
        "chroma": round(p_chroma, 6),
        "material": round(p_material, 6),
        "sub_material": round(p_sub_material, 6),
        "pattern_scale": round(p_scale, 6),
        "pattern_conflict": round(p_pattern_conflict, 6),
        "complexity": round(p_complexity, 6),
        "finish_correlated": finish.total,
        "correlation_discount": finish.correlation_discount,
        "processing_level": finish.components["processing_level"],
        "roughness": finish.components["roughness"],
        "border_prominence": finish.components["border_prominence"],
        "pattern_regularity": finish.components["pattern_regularity"],
        "directionality": finish.components["directionality"],
    }

    score = round(
        max(0.0, min(1.0, 1.0 - (p_color + p_macro + p_complexity + p_pattern_conflict + finish.total))),
        6,
    )
    compatible = score >= eff_min_score
    reasons = () if compatible else ("low_mixing_score",)

    return MixingCompatibilityResult(
        block_a=id_a,
        block_b=id_b,
        compatible=compatible,
        score=score,
        reasons=reasons,
        processing_diff=proc_diff,
        lightness_diff=light_diff,
        correlation_discount=finish.correlation_discount,
        penalties=MappingProxyType(penalties),
    )


def validate_layer_group_mixing(
    block_ids: Sequence[str | BlockState],
    index: BlockIndex | None = None,
    *,
    min_score: float | None = None,
    tolerance: AttributeTolerance | None = None,
    allow_fantasy: bool = False,
    usage: str | None = None,
    face: str | None = None,
) -> LayerGroupMixingReport:
    """通常層・変化層・湿潤層・上面層など採用候補同士の全ペアを混合適性検査する。"""
    idx = default_block_index() if index is None else index
    unique_items: list[str | BlockState] = []
    unique_ids: list[str] = []
    seen: set[str] = set()
    for raw_item in block_ids:
        if isinstance(raw_item, BlockState):
            key = raw_item.to_string()
            label = key
        else:
            raw_s = str(raw_item).strip()
            key = BlockState.parse(raw_s).to_string() if "[" in raw_s else normalize_block_id(raw_s)
            label = key
        if key not in seen:
            seen.add(key)
            unique_items.append(raw_item)
            unique_ids.append(label)

    if len(unique_items) < 2:
        return LayerGroupMixingReport(
            block_ids=tuple(unique_ids),
            compatible=True,
            min_score=1.0,
            mean_score=1.0,
            pair_results=(),
            incompatible_pairs=(),
        )

    pairs: list[MixingCompatibilityResult] = []
    incompatible: list[MixingCompatibilityResult] = []
    for i in range(len(unique_items)):
        for j in range(i + 1, len(unique_items)):
            res = compute_mixing_compatibility(
                unique_items[i],
                unique_items[j],
                idx,
                min_score=min_score,
                tolerance=tolerance,
                allow_fantasy=allow_fantasy,
                usage=usage,
                face=face,
            )
            pairs.append(res)
            if not res.compatible:
                incompatible.append(res)

    scores = [p.score for p in pairs]
    return LayerGroupMixingReport(
        block_ids=tuple(unique_ids),
        compatible=len(incompatible) == 0,
        min_score=round(min(scores), 6),
        mean_score=round(sum(scores) / len(scores), 6),
        pair_results=tuple(pairs),
        incompatible_pairs=tuple(incompatible),
    )


# ---------------------------------------------------------------------------
# MaterialPaletteResolver: Intent -> 主材質・変化材質・装飾材質 -> 動的 MaterialShader
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SlotIntent:
    """個別部位（外壁・屋根・基礎・床・装飾）のマテリアル意図指定。"""

    color: str | None = None
    oklab: tuple[float, float, float] | None = None
    material: str | None = None
    sub_material: str | None = None
    texture: str | None = None
    processing_level: float | None = None
    roughness: float | None = None
    regularity: float | None = None
    degradation: str | None = None
    fixed_block: str | None = None
    required_family_shapes: tuple[str, ...] | None = None
    texturing: TexturingParams | None = None
    surface_scale: SurfaceScaleContext | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> SlotIntent:
        if not data:
            return cls()
        raw_oklab = data.get("oklab")
        oklab: tuple[float, float, float] | None = None
        if raw_oklab is not None:
            oklab = (float(raw_oklab[0]), float(raw_oklab[1]), float(raw_oklab[2]))
        has_req = "required_family_shapes" in data or "requiredFamilyShapes" in data
        req_shapes = data.get("required_family_shapes", data.get("requiredFamilyShapes"))
        raw_tex = data.get("texturing")
        tex = (
            raw_tex
            if isinstance(raw_tex, TexturingParams)
            else (TexturingParams.from_dict(raw_tex) if isinstance(raw_tex, Mapping) else None)
        )
        raw_scale = data.get("surface_scale", data.get("surfaceScale"))
        scale = (
            raw_scale
            if isinstance(raw_scale, SurfaceScaleContext)
            else (SurfaceScaleContext.from_dict(raw_scale) if isinstance(raw_scale, Mapping) else None)
        )
        return cls(
            color=str(data["color"]) if data.get("color") is not None else None,
            oklab=oklab,
            material=str(data["material"]) if data.get("material") is not None else None,
            sub_material=(
                str(data.get("sub_material", data.get("subMaterial")))
                if (data.get("sub_material") is not None or data.get("subMaterial") is not None)
                else None
            ),
            texture=str(data["texture"]) if data.get("texture") is not None else None,
            processing_level=(
                float(data.get("processing_level", data.get("processingLevel")))
                if (data.get("processing_level") is not None or data.get("processingLevel") is not None)
                else None
            ),
            roughness=float(data["roughness"]) if data.get("roughness") is not None else None,
            regularity=float(data["regularity"]) if data.get("regularity") is not None else None,
            degradation=str(data["degradation"]) if data.get("degradation") is not None else None,
            fixed_block=(
                str(data.get("fixed_block", data.get("fixedBlock")))
                if (data.get("fixed_block") is not None or data.get("fixedBlock") is not None)
                else None
            ),
            required_family_shapes=(
                tuple(str(s) for s in req_shapes)
                if (has_req and req_shapes is not None)
                else None
            ),
            texturing=tex,
            surface_scale=scale,
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.color is not None:
            result["color"] = self.color
        if self.oklab is not None:
            result["oklab"] = [float(self.oklab[0]), float(self.oklab[1]), float(self.oklab[2])]
        if self.material is not None:
            result["material"] = self.material
        if self.sub_material is not None:
            result["subMaterial"] = self.sub_material
        if self.texture is not None:
            result["texture"] = self.texture
        if self.processing_level is not None:
            result["processingLevel"] = self.processing_level
        if self.roughness is not None:
            result["roughness"] = self.roughness
        if self.regularity is not None:
            result["regularity"] = self.regularity
        if self.degradation is not None:
            result["degradation"] = self.degradation
        if self.fixed_block is not None:
            result["fixedBlock"] = self.fixed_block
        if self.required_family_shapes is not None:
            result["requiredFamilyShapes"] = list(self.required_family_shapes)
        if self.texturing is not None:
            result["texturing"] = self.texturing.to_dict()
        if self.surface_scale is not None:
            result["surfaceScale"] = self.surface_scale.to_dict()
        return result


@dataclass(frozen=True, slots=True)
class PaletteIntent:
    """建築全体のマテリアルパレット解決意図。"""

    theme: str = "medieval"
    weathering: float = 0.30
    allow_fantasy: bool = False
    wall: SlotIntent = field(default_factory=SlotIntent)
    roof: SlotIntent = field(default_factory=SlotIntent)
    foundation: SlotIntent = field(default_factory=SlotIntent)
    floor: SlotIntent = field(default_factory=SlotIntent)
    decor: SlotIntent = field(default_factory=SlotIntent)
    max_variations: int | None = None
    wavelength: float = 10.0
    seed_offset: int = 0
    texturing: TexturingParams | None = None
    surface_scale: SurfaceScaleContext | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.weathering) or not (0.0 <= self.weathering <= 1.0):
            raise WorldForgeError(f"weathering は 0..1 である必要があります: {self.weathering}")
        if self.max_variations is not None and self.max_variations < 0:
            raise WorldForgeError(f"max_variations は 0 以上である必要があります: {self.max_variations}")
        if not (6.0 <= self.wavelength <= 14.0):
            raise WorldForgeError(f"wavelength は 6..14 である必要があります: {self.wavelength}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PaletteIntent:
        raw_max_v = data.get("max_variations", data.get("maxVariations"))
        raw_tex = data.get("texturing")
        tex = (
            raw_tex
            if isinstance(raw_tex, TexturingParams)
            else (TexturingParams.from_dict(raw_tex) if isinstance(raw_tex, Mapping) else None)
        )
        raw_scale = data.get("surface_scale", data.get("surfaceScale"))
        scale = (
            raw_scale
            if isinstance(raw_scale, SurfaceScaleContext)
            else (SurfaceScaleContext.from_dict(raw_scale) if isinstance(raw_scale, Mapping) else None)
        )
        return cls(
            theme=str(data.get("theme", "medieval")),
            weathering=float(data.get("weathering", 0.30)),
            allow_fantasy=bool(data.get("allow_fantasy", data.get("allowFantasy", False))),
            wall=SlotIntent.from_dict(data.get("wall")),
            roof=SlotIntent.from_dict(data.get("roof")),
            foundation=SlotIntent.from_dict(data.get("foundation")),
            floor=SlotIntent.from_dict(data.get("floor")),
            decor=SlotIntent.from_dict(data.get("decor")),
            max_variations=int(raw_max_v) if raw_max_v is not None else None,
            wavelength=float(data.get("wavelength", 10.0)),
            seed_offset=int(data.get("seed_offset", data.get("seedOffset", 0))),
            texturing=tex,
            surface_scale=scale,
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "theme": self.theme,
            "weathering": self.weathering,
            "allowFantasy": self.allow_fantasy,
            "wavelength": self.wavelength,
            "seedOffset": self.seed_offset,
        }
        if self.max_variations is not None:
            result["maxVariations"] = self.max_variations
        if self.texturing is not None:
            result["texturing"] = self.texturing.to_dict()
        if self.surface_scale is not None:
            result["surfaceScale"] = self.surface_scale.to_dict()
        for slot_name, slot in (
            ("wall", self.wall),
            ("roof", self.roof),
            ("foundation", self.foundation),
            ("floor", self.floor),
            ("decor", self.decor),
        ):
            slot_dict = slot.to_dict()
            if slot_dict:
                result[slot_name] = slot_dict
        return result


@dataclass(frozen=True, slots=True)
class ResolvedSlot:
    """1 部位（外壁・屋根・基礎・床）の解決済み主材質＋変化材質＋環境層。"""

    slot: str
    primary: str
    variations: tuple[str, ...]
    damp_layers: tuple[str, ...]
    top_layers: tuple[str, ...]
    family_variants: Mapping[str, str]
    mixing_report: LayerGroupMixingReport
    copper_oxidation_enabled: bool = False
    texturing: TexturingParams | None = None
    resolved_tolerance: AttributeTolerance | None = None
    auto_mix_intensity: float | None = None
    auto_cluster_strength_cap: float = 0.30
    primary_state: str = ""
    variation_states: tuple[str, ...] = ()
    primary_axis_explicit: bool = False

    def __post_init__(self) -> None:
        if not self.primary_state:
            object.__setattr__(self, "primary_state", self.primary)
        if not self.variation_states and self.variations:
            object.__setattr__(self, "variation_states", self.variations)

    @property
    def all_layer_blocks(self) -> tuple[str, ...]:
        seen: list[str] = []
        for bid in (self.primary, *self.variations, *self.damp_layers, *self.top_layers):
            if bid not in seen:
                seen.append(bid)
        return tuple(seen)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "slot": self.slot,
            "primary": self.primary,
            "primaryState": self.primary_state,
            "variations": list(self.variations),
            "variationStates": list(self.variation_states),
            "dampLayers": list(self.damp_layers),
            "topLayers": list(self.top_layers),
            "familyVariants": dict(self.family_variants),
            "mixingReport": self.mixing_report.to_dict(),
            "autoClusterStrengthCap": float(self.auto_cluster_strength_cap),
        }
        if self.auto_mix_intensity is not None:
            result["autoMixIntensity"] = float(self.auto_mix_intensity)
        if self.texturing is not None:
            result["texturing"] = self.texturing.to_dict()
        if self.resolved_tolerance is not None:
            result["resolvedTolerance"] = self.resolved_tolerance.to_dict()
        return result


@dataclass(frozen=True, slots=True)
class ResolvedDecorPalette:
    """装飾・トリム部位の解決済みパレット。"""

    pillar: str
    beam: str
    trim: str
    trim_stairs: str
    trim_slab: str
    corbel_stairs: str
    door: str
    accent: str
    contrast_score: float
    processing_advantage: float
    theme_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pillar": self.pillar,
            "beam": self.beam,
            "trim": self.trim,
            "trimStairs": self.trim_stairs,
            "trimSlab": self.trim_slab,
            "corbelStairs": self.corbel_stairs,
            "door": self.door,
            "accent": self.accent,
            "contrastScore": self.contrast_score,
            "processingAdvantage": self.processing_advantage,
            "themeScore": self.theme_score,
        }


@dataclass(frozen=True, slots=True)
class ResolvedPalette:
    """建築全体の解決済みパレットと動的 MaterialShader 生成器。"""

    theme: str
    weathering: float
    allow_fantasy: bool
    wavelength: float
    seed_offset: int
    wall: ResolvedSlot
    roof: ResolvedSlot
    foundation: ResolvedSlot
    floor: ResolvedSlot
    decor: ResolvedDecorPalette
    roles: Mapping[str, str]

    @property
    def auto_axis_roles(self) -> frozenset[str]:
        """配置先の露出面で主材の軸を再評価する表面ロールを返す。"""
        return frozenset(
            role
            for role, slot in (
                ("wall", self.wall),
                ("gable_wall", self.wall),
                ("foundation", self.foundation),
                ("floor", self.floor),
                ("roof", self.roof),
            )
            if not slot.primary_axis_explicit
            and BlockState.parse(slot.primary_state).get("axis") is not None
        )

    def to_material_shader(
        self,
        *,
        name: str | None = None,
        wavelength: float | None = None,
        use_target_roles: bool = False,
    ) -> MaterialShader:
        """解決済みパレットから論理ロール・主材質・変化材質連動の MaterialShader を動的合成する。"""
        shader_name = name or f"palette_{self.theme}"
        eff_wavelength = self.wavelength if wavelength is None else float(wavelength)

        slot_role_map: dict[str, tuple[str, ...]] = {
            "wall": ("wall", "gable_wall"),
            "foundation": ("foundation", "plinth"),
            "roof": ("roof", "roof_stairs", "roof_backing", "roof_slab", "roof_ridge_cap"),
            "floor": ("floor",),
        }

        ordered_slots = (self.wall, self.foundation, self.roof, self.floor)
        primary_counts: dict[str, int] = {}
        for s in ordered_slots:
            primary_counts[s.primary] = primary_counts.get(s.primary, 0) + 1

        rules: list[MaterialLayerRule] = []
        auto_axis_roles = self.auto_axis_roles
        for resolved_slot in ordered_slots:
            # 同一主材質が複数部位に跨る場合は target_roles で区別し、部位別の湿潤・上面設定を保持する
            needs_role_scope = use_target_roles or primary_counts[resolved_slot.primary] > 1
            target_roles = slot_role_map[resolved_slot.slot] if needs_role_scope else ()
            if target_roles and resolved_slot.slot == "roof" and "roof" in auto_axis_roles:
                target_roles += ("roof_surface_full",)
            if resolved_slot.copper_oxidation_enabled:
                rules.append(
                    MaterialLayerRule(
                        name=f"{resolved_slot.slot}_copper_patina",
                        target_blocks=(resolved_slot.primary,),
                        target_roles=target_roles,
                        match_family_shapes=True,
                        copper_oxidation=CopperOxidationRule(
                            intensity=max(0.15, min(0.85, 0.25 + 0.55 * self.weathering)),
                            waxed=True,
                            top_exposure_boost=0.22 if resolved_slot.slot == "roof" else 0.12,
                            water_boost=0.25,
                            water_radius=4,
                            height_boost=0.10,
                            noise_weight=0.40,
                        ),
                        mixing_tolerance=resolved_slot.resolved_tolerance,
                    )
                )
                continue

            base_layers = _build_base_weights(
                resolved_slot.primary,
                resolved_slot.variations,
                self.weathering,
                mixing_report=resolved_slot.mixing_report,
                auto_mix_override=resolved_slot.auto_mix_intensity,
                primary_state=(
                    resolved_slot.primary
                    if resolved_slot.slot in auto_axis_roles
                    else resolved_slot.primary_state
                ),
                variation_states=resolved_slot.variation_states,
            )
            damp_layers = _build_secondary_weights(resolved_slot.damp_layers, resolved_slot.primary)
            top_layers = _build_secondary_weights(resolved_slot.top_layers, resolved_slot.primary)

            ground_damp_w = 0.0
            ground_damp_h = 0
            water_w = 0.0
            water_r = 0
            if damp_layers and self.weathering > 0.0:
                if resolved_slot.slot == "foundation":
                    ground_damp_w = round(min(0.80, 0.35 + 0.45 * self.weathering), 4)
                    ground_damp_h = 2
                    water_w = round(min(0.85, 0.40 + 0.40 * self.weathering), 4)
                    water_r = 4
                elif resolved_slot.slot == "wall":
                    ground_damp_w = round(min(0.75, 0.25 + 0.45 * self.weathering), 4)
                    ground_damp_h = 3
                    water_w = round(min(0.80, 0.30 + 0.45 * self.weathering), 4)
                    water_r = 4

            top_w = (
                round(min(0.55, 0.15 + 0.35 * self.weathering), 4)
                if (top_layers and self.weathering > 0.0)
                else 0.0
            )
            height_w = 0.22 if resolved_slot.slot == "wall" else 0.10

            rule_texturing = (
                resolved_slot.texturing
                if resolved_slot.texturing is not None
                else TexturingParams(cluster_size=4.0).with_auto_cluster_strength(
                    min(0.30, resolved_slot.auto_cluster_strength_cap)
                )
            )
            rules.append(
                MaterialLayerRule(
                    name=f"{resolved_slot.slot}_material",
                    target_blocks=(resolved_slot.primary,),
                    target_roles=target_roles,
                    base_layers=base_layers,
                    damp_layers=damp_layers,
                    top_layers=top_layers,
                    ground_damp_weight=ground_damp_w,
                    ground_damp_height=ground_damp_h,
                    water_weight=water_w,
                    water_radius=water_r,
                    top_exposure_weight=top_w,
                    height_gradient_weight=height_w,
                    match_family_shapes=True,
                    texturing=rule_texturing,
                    mixing_tolerance=resolved_slot.resolved_tolerance,
                )
            )

        return MaterialShader(
            name=shader_name,
            rules=tuple(rules),
            wavelength=eff_wavelength,
            allow_fantasy=self.allow_fantasy,
            seed_offset=self.seed_offset,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "theme": self.theme,
            "weathering": self.weathering,
            "wall": self.wall.to_dict(),
            "roof": self.roof.to_dict(),
            "foundation": self.foundation.to_dict(),
            "floor": self.floor.to_dict(),
            "decor": self.decor.to_dict(),
            "roles": dict(self.roles),
        }


def _extract_base_pair_stats(
    primary: str,
    variations: tuple[str, ...],
    mixing_report: LayerGroupMixingReport | None,
    index: BlockIndex,
    *,
    primary_state: str | None = None,
    variation_states: tuple[str, ...] | None = None,
) -> tuple[float, float, dict[str, tuple[float, float]]]:
    """主材＋全採用変化材ペアから ``(ΔL_max, S_min, {var_id: (ΔL_{p,k}, S_{p,k})})`` を算出する。"""
    if not variations:
        return 0.0, 1.0, {}

    norm_primary = normalize_block_id(primary.split("[", 1)[0])
    norm_vars = tuple(normalize_block_id(v.split("[", 1)[0]) for v in variations)
    eff_primary = primary_state if primary_state else primary
    eff_vars = (
        variation_states
        if (variation_states is not None and len(variation_states) == len(variations))
        else variations
    )
    base_ids = [norm_primary, *norm_vars]
    base_states = [eff_primary, *eff_vars]
    base_set = frozenset(base_ids)

    pair_lookup: dict[tuple[str, str], MixingCompatibilityResult] = {}
    if mixing_report is not None:
        for pr in mixing_report.pair_results:
            if pr.block_a in base_set and pr.block_b in base_set:
                key = (pr.block_a, pr.block_b) if pr.block_a <= pr.block_b else (pr.block_b, pr.block_a)
                pair_lookup[key] = pr

    pairs: list[MixingCompatibilityResult] = []
    for i in range(len(base_ids)):
        for j in range(i + 1, len(base_ids)):
            a, b = base_ids[i], base_ids[j]
            key = (a, b) if a <= b else (b, a)
            pr = pair_lookup.get(key)
            if pr is None:
                pr = compute_mixing_compatibility(base_states[i], base_states[j], index)
            pairs.append(pr)

    delta_l_vals = [pr.lightness_diff for pr in pairs if pr.lightness_diff is not None]
    delta_l_max = max(delta_l_vals) if delta_l_vals else 0.0
    s_min = min((pr.score for pr in pairs), default=1.0)

    primary_pair_map: dict[str, tuple[float, float]] = {}
    for pr in pairs:
        if pr.block_a == norm_primary:
            primary_pair_map[pr.block_b] = (
                pr.lightness_diff if pr.lightness_diff is not None else 0.0,
                pr.score,
            )
        elif pr.block_b == norm_primary:
            primary_pair_map[pr.block_a] = (
                pr.lightness_diff if pr.lightness_diff is not None else 0.0,
                pr.score,
            )
    return delta_l_max, s_min, primary_pair_map


def _compute_auto_cluster_strength_cap(delta_l_max: float) -> float:
    """高 ΔL 時の自動クラスタ強度上限 ``c_max(ΔL_max)`` を算出する。"""
    return round(max(0.08, min(0.30, 0.30 - 1.50 * max(0.0, delta_l_max - 0.06))), 6)


def _compute_adaptive_auto_mix_details(
    primary: str,
    variations: tuple[str, ...],
    weathering: float,
    *,
    index: BlockIndex | None = None,
    mixing_report: LayerGroupMixingReport | None = None,
    target_var_slots: int | None = None,
    auto_mix_override: float | None = None,
    primary_state: str | None = None,
    variation_states: tuple[str, ...] | None = None,
) -> tuple[tuple[tuple[str, float], ...], float | None, float]:
    """適応混合率・変化材別コントラスト減衰・高ΔLクラスタ上限を一括算出する。"""
    if not variations:
        return ((primary, 1.0),), None, 0.30

    idx = default_block_index() if index is None else index
    eff_primary_state = primary_state if primary_state else primary
    eff_var_states = (
        variation_states
        if (variation_states is not None and len(variation_states) == len(variations))
        else variations
    )
    primary_prof = resolve_visual_profile(eff_primary_state, idx)
    base_arg: str | VisualProfile = primary_prof if primary_prof is not None else eff_primary_state

    harmonic_weights = [1.0 / (k + 1.0) for k in range(len(variations))]
    harmonic_sum = sum(harmonic_weights)
    multipliers = [
        compute_directional_accent_adjustment(base_arg, vst, idx).weight_multiplier
        for vst in eff_var_states
    ]
    mu_harmonic = [mu * h for mu, h in zip(multipliers, harmonic_weights, strict=True)]
    mean_multiplier = sum(mu_harmonic) / harmonic_sum

    delta_l_max, s_min, primary_pair_map = _extract_base_pair_stats(
        primary,
        variations,
        mixing_report,
        idx,
        primary_state=eff_primary_state,
        variation_states=eff_var_states,
    )
    auto_cluster_cap = _compute_auto_cluster_strength_cap(delta_l_max)

    if auto_mix_override is not None:
        m_auto = float(auto_mix_override)
    else:
        family = classify_material_freedom_family(primary, idx).family
        m_max = float(FAMILY_MAX_AUTO_MIX_INTENSITY.get(family, 0.30))
        v_base = min(0.48, 0.22 + 0.26 * weathering)
        kappa_dl = max(0.45, min(1.0, 1.0 - 3.2 * max(0.0, delta_l_max - 0.07)))
        kappa_s = max(0.55, min(1.0, 0.55 + 0.45 * max(0.0, s_min - 0.45) / 0.27))
        if (
            target_var_slots is not None
            and target_var_slots >= 2
            and len(variations) < target_var_slots
        ):
            kappa_scarcity = 0.72 + 0.28 * (len(variations) / float(target_var_slots))
        else:
            kappa_scarcity = 1.0
        m_auto = max(0.05, min(m_max, v_base * mean_multiplier * kappa_dl * kappa_s * kappa_scarcity))

    raw_weights: list[float] = []
    for bid, mu, h in zip(variations, multipliers, harmonic_weights, strict=True):
        norm_bid = normalize_block_id(bid)
        dl_pk, s_pk = primary_pair_map.get(norm_bid, (0.0, 1.0))
        d_k = max(0.35, min(1.0, 1.0 - 3.5 * max(0.0, dl_pk - 0.07))) * max(
            0.50, min(1.0, 0.50 + 0.50 * max(0.0, s_pk - 0.45) / 0.27)
        )
        raw_weights.append(mu * h * d_k)

    raw_sum = sum(raw_weights)
    primary_w = round(1.0 - m_auto, 4)
    layers: list[tuple[str, float]] = [(primary, primary_w)]
    for bid, rw in zip(variations, raw_weights, strict=True):
        layers.append((bid, round(m_auto * (rw / raw_sum), 4)))
    return tuple(layers), round(m_auto, 6), auto_cluster_cap


def _build_base_weights(
    primary: str,
    variations: tuple[str, ...],
    weathering: float,
    *,
    index: BlockIndex | None = None,
    mixing_report: LayerGroupMixingReport | None = None,
    target_var_slots: int | None = None,
    auto_mix_override: float | None = None,
    primary_state: str | None = None,
    variation_states: tuple[str, ...] | None = None,
) -> tuple[tuple[str, float], ...]:
    layers, _, _ = _compute_adaptive_auto_mix_details(
        primary,
        variations,
        weathering,
        index=index,
        mixing_report=mixing_report,
        target_var_slots=target_var_slots,
        auto_mix_override=auto_mix_override,
        primary_state=primary_state,
        variation_states=variation_states,
    )
    return layers


def _build_secondary_weights(
    secondary: tuple[str, ...],
    primary: str,
) -> tuple[tuple[str, float], ...]:
    if not secondary:
        return ()
    if len(secondary) == 1:
        return ((secondary[0], 0.72), (primary, 0.28))
    raw_weights = [1.0 / (idx + 1.0) for idx in range(len(secondary))]
    raw_sum = sum(raw_weights)
    return tuple(
        (bid, round(0.85 * (rw / raw_sum), 4)) for bid, rw in zip(secondary, raw_weights, strict=True)
    ) + ((primary, 0.15),)


# テーマ別の既定 SoftConstraints 雛形（BlockIndex.select へ渡す意図）
_THEME_SLOT_DEFAULTS: Mapping[str, Mapping[str, Mapping[str, Any]]] = MappingProxyType(
    {
        "medieval": MappingProxyType(
            {
                "wall": {"material": "stone", "target_color": "gray", "texture": "brick", "processing_level": 0.78},
                "roof": {"material": "wood", "texture": "planks", "processing_level": 0.62},
                "foundation": {"material": "stone", "texture": "cobbled", "processing_level": 0.22},
                "floor": {"material": "wood", "texture": "planks", "processing_level": 0.62},
                "decor": {"material": "wood", "processing_level": 0.65},
            }
        ),
        "gothic": MappingProxyType(
            {
                "wall": {"material": "stone", "sub_material": "deepslate", "texture": "brick", "processing_level": 0.80},
                "roof": {"material": "stone", "sub_material": "blackstone", "texture": "brick", "processing_level": 0.78},
                "foundation": {"material": "stone", "sub_material": "deepslate", "texture": "cobbled", "processing_level": 0.25},
                "floor": {"material": "stone", "sub_material": "deepslate", "texture": "tile", "processing_level": 0.78},
                "decor": {"material": "stone", "processing_level": 0.85},
            }
        ),
        "modern": MappingProxyType(
            {
                "wall": {"material": "concrete", "target_color": "white", "processing_level": 0.60, "roughness": 0.08},
                "roof": {"material": "stone", "texture": "brick", "processing_level": 0.80},
                "foundation": {"material": "stone", "texture": "brick", "processing_level": 0.78},
                "floor": {"material": "wood", "texture": "planks", "processing_level": 0.62},
                "decor": {"material": "stone", "processing_level": 0.85},
            }
        ),
        "rustic": MappingProxyType(
            {
                "wall": {"material": "wood", "texture": "planks", "processing_level": 0.62},
                "roof": {"material": "wood", "texture": "planks", "processing_level": 0.62},
                "foundation": {"material": "stone", "texture": "cobbled", "processing_level": 0.22},
                "floor": {"material": "wood", "texture": "planks", "processing_level": 0.62},
                "decor": {"material": "wood", "processing_level": 0.65},
            }
        ),
        "classical": MappingProxyType(
            {
                "wall": {"material": "mineral", "sub_material": "quartz", "target_color": "white", "processing_level": 0.90},
                "roof": {"material": "brick", "texture": "brick", "processing_level": 0.78},
                "foundation": {"material": "stone", "texture": "brick", "processing_level": 0.80},
                "floor": {"material": "stone", "texture": "brick", "processing_level": 0.78},
                "decor": {"material": "stone", "processing_level": 0.85},
            }
        ),
        "industrial": MappingProxyType(
            {
                "wall": {"material": "brick", "texture": "brick", "processing_level": 0.78},
                "roof": {"material": "metal", "sub_material": "copper", "processing_level": 0.75},
                "foundation": {"material": "stone", "sub_material": "deepslate", "texture": "brick", "processing_level": 0.80},
                "floor": {"material": "stone", "texture": "brick", "processing_level": 0.78},
                "decor": {"material": "metal", "processing_level": 0.75},
            }
        ),
        "japanese": MappingProxyType(
            {
                "wall": {"material": "stone", "sub_material": "calcite", "target_color": "white", "processing_level": 0.85},
                "roof": {"material": "stone", "sub_material": "deepslate", "texture": "tile", "processing_level": 0.80},
                "foundation": {"material": "stone", "texture": "brick", "processing_level": 0.78},
                "floor": {"material": "wood", "texture": "planks", "processing_level": 0.62},
                "decor": {"material": "wood", "processing_level": 0.65},
            }
        ),
        "desert": MappingProxyType(
            {
                "wall": {"material": "stone", "sub_material": "sandstone", "target_color": "yellow", "processing_level": 0.85},
                "roof": {"material": "stone", "sub_material": "sandstone", "target_color": "yellow", "processing_level": 0.85},
                "foundation": {"material": "stone", "sub_material": "sandstone", "target_color": "yellow"},
                "floor": {"material": "stone", "sub_material": "sandstone", "target_color": "yellow"},
                "decor": {"material": "stone", "sub_material": "sandstone", "target_color": "yellow"},
            }
        ),
        "red_sandstone": MappingProxyType(
            {
                "wall": {"material": "stone", "sub_material": "sandstone", "target_color": "orange", "processing_level": 0.85},
                "roof": {"material": "stone", "sub_material": "sandstone", "target_color": "orange", "processing_level": 0.85},
                "foundation": {"material": "stone", "sub_material": "sandstone", "target_color": "orange"},
                "floor": {"material": "stone", "sub_material": "sandstone", "target_color": "orange"},
                "decor": {"material": "stone", "sub_material": "sandstone", "target_color": "orange"},
            }
        ),
        "organic": MappingProxyType(
            {
                "wall": {"material": "stone", "texture": "cobbled", "processing_level": 0.20},
                "roof": {"material": "wood", "texture": "planks", "processing_level": 0.62},
                "foundation": {"material": "stone", "texture": "rough", "processing_level": 0.10},
                "floor": {"material": "wood", "texture": "planks", "processing_level": 0.62},
                "decor": {"material": "wood", "processing_level": 0.62},
            }
        ),
        "coastal": MappingProxyType(
            {
                "wall": {"material": "concrete", "target_color": "white", "processing_level": 0.60},
                "roof": {"material": "metal", "sub_material": "copper", "degradation": "weathered", "processing_level": 0.76},
                "foundation": {"material": "stone", "texture": "brick", "processing_level": 0.78},
                "floor": {"material": "wood", "texture": "planks", "processing_level": 0.62},
                "decor": {"material": "wood", "processing_level": 0.62},
            }
        ),
    }
)


def _normalize_theme(raw_theme: str) -> str:
    """建築テーマを正規化する。ファンタジー素材は別途 allow_fantasy で制御する。"""
    key = raw_theme.strip().lower().replace("-", "_").replace(" ", "_")
    key = _THEME_ALIASES.get(key, key)
    if key in _THEME_SLOT_DEFAULTS:
        return key
    raise WorldForgeError(
        f"未対応のパレットテーマです: {raw_theme!r}（利用可能: {tuple(_THEME_SLOT_DEFAULTS)}）"
    )


def _oklab_chroma(lab: tuple[float, float, float] | None) -> float:
    if lab is None:
        return 0.0
    return math.hypot(lab[1], lab[2])


def _apply_color_arg(kwargs: dict[str, Any], slot_intent: SlotIntent) -> None:
    if slot_intent.oklab is not None:
        kwargs.pop("target_color", None)
        kwargs.pop("target_hex", None)
        kwargs["target_oklab"] = slot_intent.oklab
    elif slot_intent.color is not None:
        c = slot_intent.color.strip()
        if c.startswith("#"):
            kwargs.pop("target_color", None)
            kwargs["target_hex"] = c
        else:
            kwargs.pop("target_hex", None)
            kwargs["target_color"] = c


class MaterialPaletteResolver:
    """``BlockIndex.select()`` と混合適性評価を組み合わせた建築パレット自動解決器。"""

    def __init__(
        self,
        index: BlockIndex | None = None,
        *,
        min_mixing_score: float = DEFAULT_MIN_MIXING_SCORE,
        constraints: PlacementConstraints | None = None,
    ) -> None:
        self._index = default_block_index() if index is None else index
        self._min_mixing_score = float(min_mixing_score)
        self._constraints = constraints

    def _allows(self, block_id: str) -> bool:
        if self._constraints is None:
            return True
        state = BlockState(block_id)
        neighbors = None
        rec = self._index.get(block_id)
        if rec is not None and rec.shape == "door" and self._constraints.respect_physics:
            # 扉ロールは下半分の床支持と上半分を伴って配置される。
            neighbors = {"down": BlockState("minecraft:stone"), "up": state.with_property("half", "upper")}
        return self._constraints.allows_candidate(state, self._index, neighbors=neighbors)

    def _select(self, query: BlockSelectionQuery) -> tuple[ScoredBlockCandidate, ...]:
        if self._constraints is None:
            return self._index.select(query)
        soft = replace(query.soft, prefer_waxed=not self._constraints.use_degrading_blocks)
        return self._index.select(replace(query, soft=soft), allowed=self._allows)

    def _explicit(self, spec: str, role: str, source_id: str) -> BlockState:
        state = BlockState.parse(spec)
        if self._constraints is None:
            return state
        try:
            return self._constraints.resolve_explicit(state, self._index)
        except WorldForgeError as exc:
            raise PaletteResolutionError(f"{source_id} の {role} に指定された {state} を配置できません。{exc}") from exc

    def _family_variant(self, block_id: str, shape: str) -> str | None:
        record = self._index.get(block_id)
        variant = (record.family_variants.get(shape) if record else None) or derive_shape_variant_id(
            block_id, shape, block_index=self._index,
        )
        if variant is not None and self._constraints is not None:
            variant = self._constraints.copper_variant(BlockState(variant), self._index).id
        return variant if variant is not None and self._allows(variant) else None

    @property
    def index(self) -> BlockIndex:
        return self._index

    def resolve(
        self, intent: PaletteIntent | Mapping[str, Any], *, source_id: str = "palette",
    ) -> ResolvedPalette:
        """``PaletteIntent`` から主材質・変化材質・装飾材質・論理ロールを一括最適化する。"""
        parsed = intent if isinstance(intent, PaletteIntent) else PaletteIntent.from_dict(intent)
        if self._constraints is not None:
            slots = {}
            for role in ("wall", "roof", "foundation", "floor", "decor"):
                slot = getattr(parsed, role)
                if slot.fixed_block is not None:
                    slots[role] = replace(
                        slot, fixed_block=self._explicit(slot.fixed_block, role, source_id).to_string(),
                    )
            parsed = replace(parsed, **slots)
        theme = _normalize_theme(parsed.theme)

        wall = self._resolve_surface_slot("wall", parsed.wall, theme, parsed, default_req_shapes=())
        roof = self._resolve_surface_slot(
            "roof", parsed.roof, theme, parsed, default_req_shapes=("stairs", "slab")
        )
        foundation = self._resolve_surface_slot(
            "foundation", parsed.foundation, theme, parsed, default_req_shapes=()
        )
        floor = self._resolve_surface_slot("floor", parsed.floor, theme, parsed, default_req_shapes=())
        decor = self._resolve_decor(wall, roof, foundation, parsed.decor, theme, parsed)

        # 自動軸の屋根材は軸なしで配置し、明示軸は派生形状がない場合にも引き継ぐ。
        roof_fallback = roof.primary_state if roof.primary_axis_explicit else roof.primary
        roof_stairs = roof.family_variants.get("stairs", roof_fallback)
        roof_slab = roof.family_variants.get("slab", roof_fallback)
        foundation_slab = foundation.family_variants.get("slab", foundation.primary_state)

        roles: dict[str, str] = {
            "wall": wall.primary_state,
            "gable_wall": wall.primary_state,
            "foundation": foundation.primary_state,
            "floor": floor.primary_state,
            "roof": roof.primary_state,
            "roof_stairs": roof_stairs,
            "roof_backing": roof_stairs,
            "roof_slab": roof_slab,
            "roof_ridge_cap": roof_slab,
            "roof_ridge_beam": decor.beam,
            "pillar": decor.pillar,
            "beam": decor.beam,
            "trim": decor.trim,
            "trim_stairs": decor.trim_stairs,
            "trim_slab": decor.trim_slab,
            "corbel_stairs": decor.corbel_stairs,
            "capital_stairs": decor.trim_stairs,
            "door": decor.door,
            "door_frame": decor.pillar,
            "door_step": foundation_slab,
            "door_hood": decor.trim_slab,
            "accent": decor.accent,
        }

        return ResolvedPalette(
            theme=theme,
            weathering=parsed.weathering,
            allow_fantasy=parsed.allow_fantasy,
            wavelength=parsed.wavelength,
            seed_offset=parsed.seed_offset,
            wall=wall,
            roof=roof,
            foundation=foundation,
            floor=floor,
            decor=decor,
            roles=MappingProxyType(roles),
        )

    def _missing_required_shapes(
        self,
        block_id: str,
        required_shapes: tuple[str, ...],
    ) -> tuple[str, ...]:
        if not required_shapes:
            return ()
        rec = self._index.get(block_id)
        if rec is None:
            return required_shapes
        missing: list[str] = []
        for shp in required_shapes:
            if self._family_variant(block_id, shp) is None:
                missing.append(shp)
        return tuple(missing)

    def _resolve_primary(
        self,
        slot: str,
        slot_intent: SlotIntent,
        theme: str,
        intent: PaletteIntent,
        *,
        default_req_shapes: tuple[str, ...],
    ) -> str:
        req_shapes = (
            default_req_shapes
            if slot_intent.required_family_shapes is None
            else slot_intent.required_family_shapes
        )

        if slot_intent.fixed_block is not None:
            raw_fixed = slot_intent.fixed_block.strip()
            fixed_id = (
                BlockState.parse(raw_fixed).id
                if "[" in raw_fixed
                else normalize_block_id(raw_fixed)
            )
            if is_block_excluded(fixed_id, block_index=self._index, allow_fantasy=intent.allow_fantasy):
                raise PaletteResolutionError(f"除外対象ブロックは主材質に指定できません: {fixed_id}")
            if self._index.get(fixed_id) is None:
                raise PaletteResolutionError(f"BlockIndex に存在しないブロックです: {fixed_id}")
            missing = self._missing_required_shapes(fixed_id, req_shapes)
            if missing:
                raise PaletteResolutionError(
                    f"部位 {slot!r} の固定主材質 {fixed_id} は必須派生形状 {missing} を満たしません"
                )
            return fixed_id

        defaults = dict(_THEME_SLOT_DEFAULTS[theme][slot])
        soft_kwargs: dict[str, Any] = {
            "usage": slot,
            "theme": theme,
            "prefer_waxed": True,
            **defaults,
        }
        if slot_intent.material is not None:
            soft_kwargs["material"] = slot_intent.material
            soft_kwargs.pop("sub_material", None)
        if slot_intent.sub_material is not None:
            soft_kwargs["sub_material"] = slot_intent.sub_material
        if slot_intent.texture is not None:
            soft_kwargs["texture"] = slot_intent.texture
        if slot_intent.processing_level is not None:
            soft_kwargs["processing_level"] = slot_intent.processing_level
        if slot_intent.roughness is not None:
            soft_kwargs["roughness"] = slot_intent.roughness
        if slot_intent.regularity is not None:
            soft_kwargs["regularity"] = slot_intent.regularity
        if slot_intent.degradation is not None:
            soft_kwargs["degradation"] = slot_intent.degradation
        elif "degradation" not in soft_kwargs:
            soft_kwargs["degradation"] = "clean"
        _apply_color_arg(soft_kwargs, slot_intent)

        candidates = self._select(
            BlockSelectionQuery(
                hard=HardConstraints(
                    shapes=("full",),
                    required_provided_support=_FULL_CUBE_SUPPORT,
                    required_family_shapes=req_shapes if req_shapes else None,
                    allow_fantasy=intent.allow_fantasy,
                ),
                soft=SoftConstraints(**soft_kwargs),
                limit=50,
            )
        )
        if not candidates:
            if req_shapes:
                raise PaletteResolutionError(
                    f"部位 {slot!r} で必須派生形状 {req_shapes} を満たす主材質候補が見つかりません"
                )
            raise PaletteResolutionError(f"部位 {slot!r} の主材質候補が見つかりません")

        exact = [
            c
            for c in candidates
            if not self._missing_required_shapes(c.block_id, req_shapes)
            and (rec := self._index.get(c.block_id)) is not None
            and not is_non_architectural_palette_candidate(rec)
            and not _has_facing_property(rec)
        ]
        if not exact:
            raise PaletteResolutionError(
                f"部位 {slot!r} で必須派生形状 {req_shapes} を満たす主材質候補が見つかりません"
            )
        preferred = _THEME_PREFERRED_PRIMARY.get((theme, slot)) if slot_intent == SlotIntent() else None
        return next((c.block_id for c in exact if c.block_id == preferred), exact[0].block_id)

    def _resolve_surface_slot(
        self,
        slot: str,
        slot_intent: SlotIntent,
        theme: str,
        intent: PaletteIntent,
        *,
        default_req_shapes: tuple[str, ...],
    ) -> ResolvedSlot:
        primary = self._resolve_primary(
            slot, slot_intent, theme, intent, default_req_shapes=default_req_shapes
        )
        primary_rec = self._index.get(primary)
        assert primary_rec is not None

        family_variants: dict[str, str] = {
            shape: variant for shape in primary_rec.family_variants
            if (variant := self._family_variant(primary, shape)) is not None
        }
        for shp in ("stairs", "slab", "wall", "fence", "door", "trapdoor"):
            if shp not in family_variants:
                derived = self._family_variant(primary, shp)
                if derived is not None:
                    family_variants[shp] = derived

        # スケール適応予算と優先順位解決:
        # 多様性上限: (1) 明示 texturing.material_diversity -> (2) 明示 max_variations
        #             -> (3) surface_scale 自動算出 K_auto - 1 -> (4) レガシー既定値 2
        eff_texturing = slot_intent.texturing if slot_intent.texturing is not None else intent.texturing
        eff_scale = (
            slot_intent.surface_scale
            if slot_intent.surface_scale is not None
            else intent.surface_scale
        )
        freedom_profile = classify_material_freedom_family(primary, self._index)
        auto_k: int | None = None
        auto_tolerance: AttributeTolerance | None = None
        if eff_scale is not None:
            _, auto_k, auto_tolerance = resolve_scale_adaptive_budget(eff_scale, freedom_profile)

        if eff_texturing is not None and eff_texturing.material_diversity is not None:
            max_vars = max(0, int(eff_texturing.material_diversity) - 1)
        elif intent.max_variations is not None:
            max_vars = int(intent.max_variations)
        elif auto_k is not None:
            max_vars = max(0, auto_k - 1)
        else:
            max_vars = 2

        eff_tolerance: AttributeTolerance | None = None
        if eff_texturing is not None and eff_texturing.attribute_tolerance is not None:
            eff_tolerance = eff_texturing.resolved_tolerance()
        elif auto_tolerance is not None:
            eff_tolerance = auto_tolerance

        eff_min_score: float | None = None if eff_tolerance is not None else self._min_mixing_score
        slot_face = "up" if slot == "floor" else ("down" if slot == "ceiling" else "side")

        def _slot_orient_ctx(reference_partner: BlockState | str | None = None) -> OrientationContext:
            if slot == "floor":
                return OrientationContext(
                    role="floor",
                    primary_faces=("up",),
                    exposed_areas={"up": 1.0},
                    long_horiz_axis="x",
                    reference_partner=reference_partner,
                )
            if slot == "ceiling":
                return OrientationContext(
                    role="ceiling",
                    primary_faces=("down",),
                    exposed_areas={"down": 1.0},
                    long_horiz_axis="x",
                    reference_partner=reference_partner,
                )
            if slot == "roof":
                return OrientationContext(
                    role="roof",
                    primary_faces=("up",),
                    exposed_areas={"up": 1.0},
                    long_horiz_axis="x",
                    reference_partner=reference_partner,
                )
            return OrientationContext(
                role=slot,
                primary_faces=("south",),
                exposed_areas={"south": 1.0},
                long_horiz_axis="x",
                reference_partner=reference_partner,
            )

        primary_has_axis = (
            "axis" in primary_rec.properties or "axis" in primary_rec.default_properties
        )
        if slot_intent.fixed_block is not None and "[" in slot_intent.fixed_block:
            primary_input_state = BlockState.parse(slot_intent.fixed_block.strip())
        else:
            primary_input_state = BlockState.of(primary)
        primary_axis_explicit = primary_input_state.get("axis") is not None

        if primary_has_axis:
            primary_orient = evaluate_axis_orientation(
                primary_input_state, _slot_orient_ctx(), self._index
            )
            primary_state = primary_orient.resolved_state.to_string()
        else:
            primary_state = primary_input_state.to_string()

        # 銅系は 4 段階酸化連鎖の全ペア混合適性を検証し、不適合時は単一主材質へフォールバックする
        if primary_rec.oxidation_waxed_chain is not None:
            chain = primary_rec.oxidation_waxed_chain
            if self._constraints is not None:
                chain = tuple(
                    self._constraints.copper_variant(BlockState(bid), self._index).id for bid in chain
                )
            ox_report = validate_layer_group_mixing(
                chain,
                self._index,
                min_score=eff_min_score,
                tolerance=eff_tolerance,
                allow_fantasy=intent.allow_fantasy,
                usage=slot,
                face=slot_face,
            )
            if ox_report.compatible and all(self._allows(bid) for bid in chain):
                return ResolvedSlot(
                    slot=slot,
                    primary=primary,
                    variations=(),
                    damp_layers=(),
                    top_layers=(),
                    family_variants=MappingProxyType(family_variants),
                    mixing_report=ox_report,
                    copper_oxidation_enabled=True,
                    texturing=eff_texturing,
                    resolved_tolerance=eff_tolerance,
                    primary_state=primary_state,
                    primary_axis_explicit=primary_axis_explicit,
                    variation_states=(),
                )
            single_report = validate_layer_group_mixing(
                (primary_state,),
                self._index,
                min_score=eff_min_score,
                tolerance=eff_tolerance,
                allow_fantasy=intent.allow_fantasy,
                usage=slot,
                face=slot_face,
            )
            return ResolvedSlot(
                slot=slot,
                primary=primary,
                variations=(),
                damp_layers=(),
                top_layers=(),
                family_variants=MappingProxyType(family_variants),
                mixing_report=single_report,
                copper_oxidation_enabled=False,
                texturing=eff_texturing,
                resolved_tolerance=eff_tolerance,
                primary_state=primary_state,
                primary_axis_explicit=primary_axis_explicit,
                variation_states=(),
            )

        # 1. 変化材質候補を BlockIndex.select() から収集（floor は up 面 OKLab・面属性で評価）
        primary_prof = resolve_visual_profile(primary_state, self._index, usage=slot, face=slot_face)
        assert primary_prof is not None
        target_face_oklab = (
            primary_prof.target_oklab
            if primary_prof.target_oklab is not None
            else primary_rec.face_oklab.get(slot_face)
        )
        var_candidates: list[ScoredBlockCandidate] = list(
            self._select(
                BlockSelectionQuery(
                    hard=HardConstraints(
                        shapes=("full",),
                        required_provided_support=_FULL_CUBE_SUPPORT,
                        allow_fantasy=intent.allow_fantasy,
                    ),
                    soft=SoftConstraints(
                        usage=slot,
                        face=slot_face,
                        target_oklab=target_face_oklab,
                        material=primary_rec.material,
                        processing_level=primary_prof.processing_level,
                        roughness=primary_prof.surface_roughness,
                        theme=theme,
                        prefer_waxed=True,
                    ),
                    limit=30,
                )
            )
        )
        # 加工度ハードゲート廃止に伴い、同材質・近接色の異加工度候補も候補プールへ収集する
        var_candidates.extend(
            self._select(
                BlockSelectionQuery(
                    hard=HardConstraints(
                        shapes=("full",),
                        required_provided_support=_FULL_CUBE_SUPPORT,
                        allow_fantasy=intent.allow_fantasy,
                    ),
                    soft=SoftConstraints(
                        usage=slot,
                        face=slot_face,
                        target_oklab=target_face_oklab,
                        material=primary_rec.material,
                        sub_material=(
                            primary_rec.sub_material
                            if (primary_rec.material == "wood" or primary_rec.sub_material == "quartz")
                            else None
                        ),
                        theme=theme,
                        prefer_waxed=True,
                    ),
                    limit=30,
                )
            )
        )
        if primary_rec.sub_material == "quartz":
            var_candidates.extend(
                self._select(
                    BlockSelectionQuery(
                        hard=HardConstraints(
                            shapes=("full",),
                            required_provided_support=_FULL_CUBE_SUPPORT,
                            allow_fantasy=intent.allow_fantasy,
                        ),
                        soft=SoftConstraints(
                            usage=slot,
                            face=slot_face,
                            target_oklab=target_face_oklab,
                            sub_material="quartz",
                            theme=theme,
                            prefer_waxed=True,
                        ),
                        limit=20,
                    )
                )
            )
        if intent.weathering > 0.0:
            for deg_kind in ("cracked", "mossy"):
                var_candidates.extend(
                    self._select(
                        BlockSelectionQuery(
                            hard=HardConstraints(
                                shapes=("full",),
                                required_provided_support=_FULL_CUBE_SUPPORT,
                                allow_fantasy=intent.allow_fantasy,
                            ),
                            soft=SoftConstraints(
                                usage=slot,
                                face=slot_face,
                                target_oklab=target_face_oklab,
                                material=primary_rec.material,
                                processing_level=primary_prof.processing_level,
                                degradation=deg_kind,
                                prefer_waxed=True,
                            ),
                            limit=10,
                        )
                    )
                )

        # 候補の重複排除（最高 select スコアを保持）
        best_select_score: dict[str, float] = {}
        for c in var_candidates:
            if c.block_id == primary:
                continue
            prev = best_select_score.get(c.block_id, -1.0)
            if c.score > prev:
                best_select_score[c.block_id] = c.score

        # 2. 主材質と全既存採用候補のペアワイズ混合適性を通過する変化材質のみ選出（軸材は候補軸同時最適化）
        ranked_vars: list[tuple[float, str, str]] = []
        cand_orient_ctx = _slot_orient_ctx(reference_partner=primary_state)
        for cand_id, sel_score in best_select_score.items():
            cand_rec = self._index.get(cand_id)
            path = cand_id.partition(":")[2]
            if (
                cand_rec is None
                or is_functional_block(cand_id)
                or is_non_architectural_palette_candidate(cand_rec)
                or _has_facing_property(cand_rec)
                or cand_rec.texture == "chiseled"
                or "chiseled" in path
                or path.endswith("_pillar")
            ):
                continue
            # 木材は *_wood/*_hyphae を独立変化材候補から除外（*_log/*_stem に一本化し K 枠浪費を防止）
            if cand_rec.material == "wood" and path.endswith(("_wood", "_hyphae")):
                continue
            if (
                intent.weathering == 0.0
                and primary_rec.degradation_kind == "none"
                and cand_rec.degradation_kind != "none"
            ):
                continue
            if theme == "industrial" and cand_rec.material != primary_rec.material:
                continue
            cand_prof_base = resolve_visual_profile(cand_id, self._index, usage=slot, face=slot_face)
            if cand_prof_base is None:
                continue
            # 自動壁面変化材において、木材（material == "wood"）は同樹種限定
            if primary_rec.material == "wood" and not _is_same_wood_species(primary_prof, cand_prof_base):
                continue
            if theme in ("japanese", "desert", "red_sandstone") and cand_rec.sub_material != primary_rec.sub_material:
                continue

            cand_has_axis = (
                "axis" in cand_rec.default_properties or "axis" in cand_rec.properties
            )
            if cand_has_axis:
                orient_eval = evaluate_axis_orientation(cand_id, cand_orient_ctx, self._index)
                cand_axes = cand_rec.properties.get("axis") or ("x", "y", "z")
                best_cand_tuple: tuple[float, float, str] | None = None
                for a in cand_axes:
                    cand_st_a = BlockState.of(cand_id, axis=str(a))
                    mix_a = compute_mixing_compatibility(
                        primary_state,
                        cand_st_a,
                        self._index,
                        min_score=eff_min_score,
                        tolerance=eff_tolerance,
                        allow_fantasy=intent.allow_fantasy,
                        usage=slot,
                        face=slot_face,
                    )
                    if not mix_a.compatible:
                        continue
                    prof_a = resolve_visual_profile(cand_st_a, self._index, usage=slot, face=slot_face)
                    if prof_a is None:
                        continue
                    adj_a = compute_directional_accent_adjustment(primary_prof, prof_a, self._index)
                    orient_s = orient_eval.axis_scores.get(str(a), 0.0)
                    base_comb_a = round(
                        0.55 * mix_a.score + 0.45 * sel_score + adj_a.total_adjustment,
                        6,
                    )
                    axis_rank_a = round(base_comb_a + 0.15 * orient_s, 6)
                    if best_cand_tuple is None or axis_rank_a > best_cand_tuple[0]:
                        best_cand_tuple = (axis_rank_a, base_comb_a, cand_st_a.to_string())
                if best_cand_tuple is None:
                    continue
                ranked_vars.append((best_cand_tuple[1], cand_id, best_cand_tuple[2]))
            else:
                mix = compute_mixing_compatibility(
                    primary_state,
                    cand_id,
                    self._index,
                    min_score=eff_min_score,
                    tolerance=eff_tolerance,
                    allow_fantasy=intent.allow_fantasy,
                    usage=slot,
                    face=slot_face,
                )
                if not mix.compatible:
                    continue
                adj = compute_directional_accent_adjustment(primary_prof, cand_prof_base, self._index)
                combined = round(0.55 * mix.score + 0.45 * sel_score + adj.total_adjustment, 6)
                ranked_vars.append((combined, cand_id, cand_id))
        ranked_vars.sort(key=lambda item: (-item[0], item[1]))

        selected_variations: list[str] = []
        selected_variation_states: list[str] = []
        accepted_group: list[str] = [primary_state]
        for _, cand_id, cand_state_str in ranked_vars:
            if len(selected_variations) >= max_vars:
                break
            if all(
                compute_mixing_compatibility(
                    existing,
                    cand_state_str,
                    self._index,
                    min_score=eff_min_score,
                    tolerance=eff_tolerance,
                    allow_fantasy=intent.allow_fantasy,
                    usage=slot,
                    face=slot_face,
                ).compatible
                for existing in accepted_group
            ):
                selected_variations.append(cand_id)
                selected_variation_states.append(cand_state_str)
                accepted_group.append(cand_state_str)

        # 3. 湿潤層（damp_layers）: 全採用候補ペアワイズ混合適性を満たす苔/湿潤派生のみ採用
        selected_damp: list[str] = []
        if intent.weathering > 0.0 and slot in ("wall", "foundation"):
            damp_candidates = self._select(
                BlockSelectionQuery(
                    hard=HardConstraints(
                        shapes=("full",),
                        required_provided_support=_FULL_CUBE_SUPPORT,
                        allow_fantasy=intent.allow_fantasy,
                    ),
                    soft=SoftConstraints(
                        usage=slot,
                        face=slot_face,
                        target_oklab=target_face_oklab,
                        material=primary_rec.material,
                        processing_level=primary_prof.processing_level,
                        degradation="mossy",
                        prefer_waxed=True,
                    ),
                    limit=15,
                )
            )
            for c in damp_candidates:
                if c.block_id == primary or c.block_id in selected_damp:
                    continue
                cand_rec = self._index.get(c.block_id)
                if (
                    cand_rec is None
                    or cand_rec.degradation_kind != "mossy"
                    or is_functional_block(c.block_id)
                    or is_non_architectural_palette_candidate(cand_rec)
                    or _has_facing_property(cand_rec)
                    or "axis" in cand_rec.default_properties
                ):
                    continue
                if theme in ("japanese", "desert", "red_sandstone") and cand_rec.sub_material != primary_rec.sub_material:
                    continue
                if all(
                    compute_mixing_compatibility(
                        existing,
                        c.block_id,
                        self._index,
                        min_score=eff_min_score,
                        tolerance=eff_tolerance,
                        allow_fantasy=intent.allow_fantasy,
                        usage=slot,
                        face=slot_face,
                    ).compatible
                    for existing in accepted_group
                ):
                    selected_damp.append(c.block_id)
                    if c.block_id not in accepted_group:
                        accepted_group.append(c.block_id)
                    if len(selected_damp) >= 2:
                        break

        # 4. 上面層（top_layers）: 風化が強い場合に全ペア適合なひび/微差候補を任意選出
        selected_top: list[str] = []
        if intent.weathering >= 0.35 and slot in ("wall", "roof"):
            for cand_id in selected_variations:
                cand_rec = self._index.get(cand_id)
                if cand_rec is not None and cand_rec.degradation_kind == "cracked":
                    selected_top.append(cand_id)
                    break

        mixing_report = validate_layer_group_mixing(
            accepted_group,
            self._index,
            min_score=eff_min_score,
            tolerance=eff_tolerance,
            allow_fantasy=intent.allow_fantasy,
            usage=slot,
            face=slot_face,
        )

        _, auto_mix_intensity, auto_cluster_cap = _compute_adaptive_auto_mix_details(
            primary,
            tuple(selected_variations),
            intent.weathering,
            index=self._index,
            mixing_report=mixing_report,
            target_var_slots=max_vars,
            primary_state=primary_state,
            variation_states=tuple(selected_variation_states),
        )
        if (
            eff_texturing is not None
            and eff_texturing.mix_intensity is None
            and not eff_texturing.cluster_strength_explicit
            and eff_texturing.cluster_strength > auto_cluster_cap
        ):
            eff_texturing = eff_texturing.with_auto_cluster_strength(auto_cluster_cap)

        return ResolvedSlot(
            slot=slot,
            primary=primary,
            variations=tuple(selected_variations),
            damp_layers=tuple(selected_damp),
            top_layers=tuple(selected_top),
            family_variants=MappingProxyType(family_variants),
            mixing_report=mixing_report,
            texturing=eff_texturing,
            resolved_tolerance=eff_tolerance,
            auto_mix_intensity=auto_mix_intensity,
            auto_cluster_strength_cap=auto_cluster_cap,
            primary_state=primary_state,
            variation_states=tuple(selected_variation_states),
            primary_axis_explicit=primary_axis_explicit,
        )

    def _resolve_decor(
        self,
        wall: ResolvedSlot,
        roof: ResolvedSlot,
        foundation: ResolvedSlot,
        decor_intent: SlotIntent,
        theme: str,
        intent: PaletteIntent,
    ) -> ResolvedDecorPalette:
        wall_rec = self._index.get(wall.primary)
        assert wall_rec is not None
        wall_lab = wall_rec.face_oklab.get("side")
        wall_L = wall_lab[0] if wall_lab is not None else 0.55
        wall_chroma = _oklab_chroma(wall_lab)

        defaults = dict(_THEME_SLOT_DEFAULTS[theme]["decor"])
        soft_kwargs: dict[str, Any] = {
            "usage": "trim",
            "theme": theme,
            "prefer_waxed": True,
            **defaults,
        }
        if decor_intent.material is not None:
            soft_kwargs["material"] = decor_intent.material
            soft_kwargs.pop("sub_material", None)
        if decor_intent.sub_material is not None:
            soft_kwargs["sub_material"] = decor_intent.sub_material
        if decor_intent.texture is not None:
            soft_kwargs["texture"] = decor_intent.texture
        if decor_intent.processing_level is not None:
            soft_kwargs["processing_level"] = decor_intent.processing_level
        _apply_color_arg(soft_kwargs, decor_intent)

        # トリム主材（必須派生形状を厳格保証: 既定は stairs / slab）
        trim_req_shapes = (
            ("stairs", "slab")
            if decor_intent.required_family_shapes is None
            else decor_intent.required_family_shapes
        )
        trim_pool = self._select(
            BlockSelectionQuery(
                hard=HardConstraints(
                    shapes=("full",),
                    required_provided_support=_FULL_CUBE_SUPPORT,
                    required_family_shapes=trim_req_shapes if trim_req_shapes else None,
                    allow_fantasy=intent.allow_fantasy,
                ),
                soft=SoftConstraints(**soft_kwargs),
                limit=40,
            )
        )

        def _score_decor_candidate(
            cand: ScoredBlockCandidate,
            *,
            require_shapes: tuple[str, ...] = (),
            prefer_high_chroma: bool = False,
        ) -> tuple[float, float, float, float]:
            rec = self._index.get(cand.block_id)
            if rec is None:
                return (-1.0, 0.0, 0.0, 0.0)
            lab = rec.face_oklab.get("side")
            dL = abs((lab[0] if lab is not None else 0.55) - wall_L)
            # 控えめな明度差を優先し、極端な対比を強く減点する。
            contrast = max(0.0, 1.0 - abs(dL - 0.13) / 0.13)
            excess_contrast = max(0.0, dL - 0.24) * 4.0

            # 加工度優位: 粗壁に対して切石・レンガ・磨石・板材トリムを優遇
            proc_adv = rec.processing_level - wall_rec.processing_level
            proc_score = max(0.0, min(1.0, 0.55 + 0.75 * proc_adv))

            # 面積彩度反比例: 小面積装飾は壁よりやや高い彩度を許容・優遇
            c_val = _oklab_chroma(lab)
            if prefer_high_chroma:
                chroma_score = min(1.0, 0.45 + c_val * 3.5)
            else:
                # 壁が低彩度なら中彩度まで許容、壁が高彩度なら装飾は抑える
                target_c = 0.06 if wall_chroma < 0.04 else 0.03
                chroma_score = max(0.2, 1.0 - abs(c_val - target_c) * 4.0)

            theme_score = float(rec.theme_affinity.get(theme, 0.25))
            shape_bonus = 0.18 if (require_shapes and all(s in rec.family_variants for s in require_shapes)) else 0.0
            same_penalty = -0.35 if cand.block_id == wall.primary else 0.0
            color_distance = math.hypot(lab[1] - wall_lab[1], lab[2] - wall_lab[2]) if lab and wall_lab else 0.0
            family_bonus = 0.05 if rec.sub_material == wall_rec.sub_material else 0.0
            if theme in ("desert", "red_sandstone") and rec.sub_material == "sandstone":
                family_bonus += 0.30
            if theme == "industrial" and rec.sub_material == "deepslate":
                family_bonus += 0.45
            if theme == "japanese" and cand.block_id == "minecraft:oak_planks":
                family_bonus += 0.25
            if theme == "rustic" and cand.block_id == "minecraft:spruce_planks":
                family_bonus += 0.25

            total = (
                0.30 * contrast
                + 0.24 * proc_score
                + 0.14 * chroma_score
                + 0.18 * theme_score
                + 0.14 * cand.score
                + shape_bonus
                + same_penalty
                - excess_contrast
                + family_bonus
                - 1.5 * color_distance
            )
            return (total, dL, proc_adv, theme_score)

        if decor_intent.fixed_block is not None:
            trim_id = (
                normalize_block_id(decor_intent.fixed_block) if self._constraints is None
                else BlockState.parse(decor_intent.fixed_block).id
            )
            if self._index.get(trim_id) is None or is_block_excluded(
                trim_id, block_index=self._index, allow_fantasy=intent.allow_fantasy
            ):
                raise PaletteResolutionError(f"無効または除外対象の装飾ブロックです: {trim_id}")
            missing_trim = self._missing_required_shapes(trim_id, trim_req_shapes)
            if missing_trim:
                raise PaletteResolutionError(
                    f"固定装飾トリム {trim_id} は必須派生形状 {missing_trim} を満たしません"
                )
            trim_rec = self._index.get(trim_id)
            assert trim_rec is not None
            trim_lab = trim_rec.face_oklab.get("side")
            best_dL = abs((trim_lab[0] if trim_lab is not None else 0.55) - wall_L)
            best_proc_adv = trim_rec.processing_level - wall_rec.processing_level
            best_theme_score = float(trim_rec.theme_affinity.get(theme, 0.25))
        else:
            eligible_trims = [
                c
                for c in trim_pool
                if not self._missing_required_shapes(c.block_id, trim_req_shapes)
                and (rec := self._index.get(c.block_id)) is not None
                and not is_non_architectural_palette_candidate(rec)
            ]
            if not eligible_trims:
                raise PaletteResolutionError(
                    f"必須派生形状 {trim_req_shapes} を満たす装飾トリム候補が見つかりません"
                )
            scored_trims = [
                (_score_decor_candidate(c, require_shapes=trim_req_shapes), c.block_id)
                for c in eligible_trims
            ]
            # 明度差が上限内の候補を優先し、存在しなければ差が最小の候補を使う。
            bounded_trims = [item for item in scored_trims if item[0][1] <= 0.25]
            if bounded_trims:
                scored_trims = bounded_trims
                scored_trims.sort(key=lambda item: (-item[0][0], item[1]))
            else:
                scored_trims.sort(key=lambda item: (item[0][1], -item[0][0], item[1]))
            (best_total, best_dL, best_proc_adv, best_theme_score), trim_id = scored_trims[0]
            _ = best_total

        trim_rec = self._index.get(trim_id)
        assert trim_rec is not None
        trim_stairs = self._family_variant(trim_id, "stairs") or trim_id
        trim_slab = self._family_variant(trim_id, "slab") or trim_id

        # 柱・梁（log または構造性・加工度の高い軸材を優先）
        pillar_id = trim_id
        preferred_pillar = {
            "medieval": "minecraft:oak_log",
            "rustic": "minecraft:oak_log",
            "japanese": "minecraft:spruce_log",
        }.get(theme)
        if preferred_pillar and self._index.get(preferred_pillar) is not None and self._allows(preferred_pillar):
            pillar_id = preferred_pillar
        elif theme not in ("classical", "gothic", "desert", "red_sandstone", "industrial"):
            pillar_candidates = self._select(
                BlockSelectionQuery(
                    hard=HardConstraints(
                        shapes=("full",),
                        required_provided_support=_FULL_CUBE_SUPPORT,
                        allow_fantasy=intent.allow_fantasy,
                    ),
                    soft=SoftConstraints(
                        usage="trim",
                        theme=theme,
                        directionality="vertical",
                        material="wood" if theme in ("medieval", "rustic", "organic") else None,
                        prefer_waxed=True,
                    ),
                    limit=20,
                )
            )
            for c in pillar_candidates:
                cand_rec = self._index.get(c.block_id)
                if (
                    c.block_id != wall.primary
                    and cand_rec is not None
                    and not is_non_architectural_palette_candidate(cand_rec)
                ):
                    pillar_id = c.block_id
                    break
        beam_id = pillar_id

        # 扉（shape="door" から明度対比とテーマ適合で選出）
        door_candidates = self._select(
            BlockSelectionQuery(
                hard=HardConstraints(
                    shapes=("door",),
                    require_self_supporting=False,
                    allow_fantasy=intent.allow_fantasy,
                ),
                soft=SoftConstraints(theme=theme, prefer_waxed=True),
                limit=15,
            )
        )
        if door_candidates:
            scored_doors = [
                (_score_decor_candidate(c, prefer_high_chroma=False)[0], c.block_id)
                for c in door_candidates
            ]
            scored_doors.sort(key=lambda item: (-item[0], item[1]))
            door_id = scored_doors[0][1]
        elif self._constraints is None:
            door_id = "minecraft:oak_door"
        else:
            raise PaletteResolutionError("部位 'door' で配置制約を満たす扉が見つかりません")

        # 小面積アクセント（高彩度・高対比・高加工度を許容）
        accent_pool = self._select(
            BlockSelectionQuery(
                hard=HardConstraints(
                    shapes=("full",), required_provided_support=_FULL_CUBE_SUPPORT, allow_fantasy=intent.allow_fantasy
                ),
                soft=SoftConstraints(usage="decor", theme=theme, prefer_waxed=True),
                limit=30,
            )
        )
        accent_id = trim_id
        if accent_pool:
            scored_accents = [
                (_score_decor_candidate(c, prefer_high_chroma=True)[0], c.block_id)
                for c in accent_pool
                if c.block_id not in (wall.primary, foundation.primary)
                and (cand_rec := self._index.get(c.block_id)) is not None
                and not is_non_architectural_palette_candidate(cand_rec)
                and cand_rec.sub_material == trim_rec.sub_material
            ]
            if scored_accents:
                scored_accents.sort(key=lambda item: (-item[0], item[1]))
                accent_id = scored_accents[0][1]

        return ResolvedDecorPalette(
            pillar=pillar_id,
            beam=beam_id,
            trim=trim_id,
            trim_stairs=trim_stairs,
            trim_slab=trim_slab,
            corbel_stairs=trim_stairs,
            door=door_id,
            accent=accent_id,
            contrast_score=round(best_dL, 6),
            processing_advantage=round(best_proc_adv, 6),
            theme_score=round(best_theme_score, 6),
        )


def resolve_material_palette(
    intent: PaletteIntent | Mapping[str, Any],
    *,
    index: BlockIndex | None = None,
    min_mixing_score: float = DEFAULT_MIN_MIXING_SCORE,
    constraints: PlacementConstraints | None = None,
    source_id: str = "palette",
) -> ResolvedPalette:
    """1 呼び出しでマテリアルパレットを解決する公開エントリーポイント。"""
    return MaterialPaletteResolver(
        index=index, min_mixing_score=min_mixing_score, constraints=constraints,
    ).resolve(intent, source_id=source_id)
