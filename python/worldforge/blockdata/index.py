"""Ported/Adapted from mc-blueprint/src/mcblueprint/v2/block_index.py (MIT License).

BlockData v3 統合インデックスと NumPy ベクトル化 6 面 OKLab 知覚最近傍検索エンジン。
既定で ``infested_*``・危険・技術/不可視・異世界ブロック（``DEFAULT_EXCLUDE_TAGS``）を除外し、
銅 4 段階 ``waxed_*`` 酸化連鎖・二重形状（VisualShape / PhysicalShape）・接続互換表を一貫提供する。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType
from typing import Any

import numpy as np

from worldforge.blockdata.classification import copper_oxidation_chain
from worldforge.blockdata.colors import hex_to_oklab
from worldforge.blockdata.generator import build_representative_blockdata_v3
from worldforge.blockdata.geometry import visual_shape_for_state
from worldforge.blockdata.physical import can_connect, physical_shape_for_state
from worldforge.blockdata.sidecar import DEFAULT_EXCLUDE_TAGS
from worldforge.contracts.types import (
    FACE_ORDER,
    BlockPhysicalShape,
    BlockVisualShape,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION

VALID_QUERY_FACES: frozenset[str] = frozenset((*FACE_ORDER, "top", "bottom", "side"))
SIDE_FACES: tuple[str, ...] = ("north", "south", "west", "east")
FANTASY_TAGS: frozenset[str] = frozenset({"NETHER", "END_FANTASY"})
MAX_LIMIT = 50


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
    ) -> None:
        self.version = version
        ordered = tuple(sorted(records, key=lambda r: r.block_id))
        self._records = ordered
        self._by_id: dict[str, BlockRecordV3] = {r.block_id: r for r in ordered}
        self._physical_shapes: dict[str, BlockPhysicalShape] = (
            dict(physical_shapes) if physical_shapes is not None else {}
        )
        self._search_keys = tuple(f"{r.block_id} {r.family or ''}".lower() for r in ordered)

        count = len(ordered)
        self._oklab: dict[str, np.ndarray] = {}
        self._has_color: dict[str, np.ndarray] = {}
        for face in VALID_QUERY_FACES:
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
    def from_blockdata_v3(cls, data: Mapping[str, Any]) -> BlockIndex:
        """BlockData v3 辞書から ``BlockIndex`` を構築する。"""
        version = str(data.get("minecraftVersion", DEFAULT_MINECRAFT_VERSION))
        families = data.get("families", {})
        records: list[BlockRecordV3] = []

        for block_id, raw in data["blocks"].items():
            oklab_map, alpha_map, translucent = _resolve_face_oklab(raw.get("faces"))
            pf = raw.get("physicsFlags", {})
            sr = raw.get("survivalRule", {})
            tags = tuple(str(t) for t in raw.get("contextTags", ()))
            is_self_supporting = (
                sr.get("kind") == "none"
                and not bool(pf.get("gravity", False))
                and not bool(pf.get("replaceable", False))
                and "TECHNICAL_INVISIBLE" not in tags
            )
            ox_raw = raw.get("oxidation")
            ox_chain = (
                tuple(str(x) for x in ox_raw["waxedChain"])
                if isinstance(ox_raw, Mapping) and len(ox_raw.get("waxedChain", ())) == 4
                else copper_oxidation_chain(block_id, waxed=True)
            )
            family = raw.get("family")
            variants = families.get(family, {}) if family else {}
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
                    translucent=translucent,
                    oxidation_waxed_chain=ox_chain,  # type: ignore[arg-type]
                    family_variants=MappingProxyType(dict(variants)),
                    is_self_supporting=is_self_supporting,
                )
            )

        phys_raw = data.get("physicalShapes", {})
        physical_shapes = {
            key: BlockPhysicalShape.from_dict(val) for key, val in phys_raw.items()
        }
        return cls(version=version, records=records, physical_shapes=physical_shapes)

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, block_id: str) -> bool:
        return block_id in self._by_id

    def get(self, block_id: str) -> BlockRecordV3 | None:
        return self._by_id.get(block_id)

    def visual_shape(self, state: BlockState | str) -> BlockVisualShape:
        return visual_shape_for_state(state)

    def physical_shape(self, state: BlockState | str) -> BlockPhysicalShape:
        return physical_shape_for_state(state, runtime_shapes=self._physical_shapes)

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
        if q.face not in VALID_QUERY_FACES:
            raise WorldForgeError(f"未対応の face 指定です: {q.face!r}")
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
            mask &= self._has_color[q.face]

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
            diff = self._oklab[q.face][indices] - target_vec
            distances = np.sqrt(np.einsum("ij,ij->i", diff, diff))
            order = np.argsort(distances, kind="stable")[: q.limit]
            return tuple(
                self._build_candidate(int(idx), q.face, round(float(dist), 6))
                for idx, dist in zip(indices[order], distances[order], strict=True)
            )

        return tuple(self._build_candidate(int(idx), q.face, None) for idx in indices[: q.limit])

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


@cache
def representative_block_index(version: str = DEFAULT_MINECRAFT_VERSION) -> BlockIndex:
    """オフライン代表 BlockData v3 からキャッシュ付き ``BlockIndex`` を返す。"""
    return BlockIndex.from_blockdata_v3(build_representative_blockdata_v3(version=version))
