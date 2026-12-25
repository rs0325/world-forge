"""意味検証（Stage 0 ``contextPolicy``）および Stage 4 バニラ生存条件検証。

- Stage 0 ``contextPolicy``: BlockData v3 ``DEFAULT_EXCLUDE_TAGS``
  （``infested_*``・危険・技術/不可視・異世界ブロック）の混入を ``FORBIDDEN_BLOCK_POLICY`` として検出。
- Stage 4 バニラ生存条件: 松明・壁付松明・ランタン・カーペット・看板・扉・ベッド・ツタ等の
  支持面を ``PhysicalShape.sturdy_faces`` と照合し、脱落危険ブロックを
  ``VANILLA_SURVIVAL_VIOLATION`` として検出。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping

from worldforge.blockdata.classification import _material, _shape_and_base
from worldforge.blockdata.physical import physical_shape_for_state
from worldforge.blockdata.sidecar import DEFAULT_EXCLUDE_TAGS, extract_block_sidecar
from worldforge.contracts.types import (
    FACE_INDEX,
    OPPOSITE_FACE,
    BlockPhysicalShape,
    ViolationItem,
)
from worldforge.ir.schema import NormalizedIR
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import Volume
from worldforge.verify.contact import is_air_state

_FLUID_NAMES = frozenset({"water", "lava", "bubble_column"})
_STANDING_TORCH_NAMES = frozenset({"torch", "soul_torch", "redstone_torch", "copper_torch"})
_WALL_TORCH_NAMES = frozenset(
    {"wall_torch", "soul_wall_torch", "redstone_wall_torch", "copper_wall_torch"}
)
_LANTERN_CENTER_SUPPORT_SUFFIXES = ("_fence", "_wall")
_LANTERN_CENTER_SUPPORT_NAMES = frozenset({"chain", "iron_bars"})
_HORIZONTAL_FACES = ("north", "south", "west", "east")


def _block_name(state: BlockState) -> str:
    return state.id.partition(":")[2]


def _resolve_exclude_tags(
    exclude_tags: Collection[str] | None,
    normalized_ir: NormalizedIR | None,
) -> frozenset[str]:
    if exclude_tags is not None:
        return frozenset(exclude_tags)
    tags = set(DEFAULT_EXCLUDE_TAGS)
    if normalized_ir is not None:
        policy = normalized_ir.site.get("contextPolicy")
        if isinstance(policy, Mapping):
            custom_excl = policy.get("excludeTags")
            if isinstance(custom_excl, Collection) and not isinstance(custom_excl, str):
                tags = {str(t) for t in custom_excl}
            allow = policy.get("allowTags")
            if isinstance(allow, Collection) and not isinstance(allow, str):
                tags -= {str(t) for t in allow}
    return frozenset(tags)


def _context_tags_for_block_id(block_id: str, cache: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    cached = cache.get(block_id)
    if cached is not None:
        return cached
    path = block_id.partition(":")[2]
    shape, _ = _shape_and_base(path)
    material = _material(path, set())
    sidecar = extract_block_sidecar(
        block_id,
        {"shape": shape, "material": material, "properties": {}},
    )
    tags = tuple(str(t) for t in sidecar.get("contextTags", ()))
    cache[block_id] = tags
    return tags


def detect_forbidden_blocks(
    volume: Volume,
    *,
    exclude_tags: Collection[str] | None = None,
    normalized_ir: NormalizedIR | None = None,
) -> list[ViolationItem]:
    """Stage 0 ``contextPolicy`` に違反する禁止ブロックを ``FORBIDDEN_BLOCK_POLICY`` として検出する。"""
    active_exclude = _resolve_exclude_tags(exclude_tags, normalized_ir)
    policy = normalized_ir.site.get("contextPolicy", {}) if normalized_ir else {}
    forbidden = set(policy.get("forbiddenBlocks", ()))
    if not active_exclude and not forbidden:
        return []

    tag_cache: dict[str, tuple[str, ...]] = {}
    hits_by_source: dict[str | None, list[tuple[Vec3, str, tuple[str, ...]]]] = defaultdict(list)

    for pos, state in volume:
        if is_air_state(state):
            continue
        tags = _context_tags_for_block_id(state.id, tag_cache)
        matched = tuple(sorted(t for t in tags if t in active_exclude))
        if state.id in forbidden:
            matched += ("forbiddenBlocks",)
        if matched:
            hits_by_source[volume.source_id_at(pos)].append((pos, state.id, matched))

    if not hits_by_source:
        return []

    ordered = sorted(
        hits_by_source.items(),
        key=lambda item: (
            item[0] is None,
            item[0] or "",
            item[1][0][0].y,
            item[1][0][0].z,
            item[1][0][0].x,
        ),
    )
    violations: list[ViolationItem] = []
    for idx, (source_id, entries) in enumerate(ordered, start=1):
        ordered_cells = tuple(sorted((e[0] for e in entries), key=lambda p: (p.y, p.z, p.x)))
        block_ids = sorted({e[1] for e in entries})
        matched_tags = sorted({t for e in entries for t in e[2]})
        bounds = AABB.from_points(ordered_cells)
        assert bounds is not None
        violations.append(
            ViolationItem(
                violation_id=f"forbidden_block_policy_{idx}",
                badge=f"V{idx}",
                code="FORBIDDEN_BLOCK_POLICY",
                severity="error",
                source_id=source_id,
                bounds=bounds,
                cells=ordered_cells,
                message=(
                    f"contextPolicy 除外対象ブロック（{', '.join(block_ids)} / "
                    f"タグ: {', '.join(matched_tags)}）が {len(ordered_cells)} セル検出されました。"
                ),
            )
        )
    return violations


def _has_sturdy_face(
    state: BlockState | None,
    face: str,
    shape_cache: dict[BlockState, BlockPhysicalShape],
    runtime_shapes: Mapping[str, BlockPhysicalShape] | None,
) -> bool:
    if state is None or is_air_state(state):
        return False
    shape = shape_cache.get(state)
    if shape is None:
        shape = physical_shape_for_state(state, runtime_shapes=runtime_shapes)
        shape_cache[state] = shape
    return bool(shape.sturdy_faces[FACE_INDEX[face]])


def _has_center_support(
    state: BlockState | None,
    face: str,
    shape_cache: dict[BlockState, BlockPhysicalShape],
    runtime_shapes: Mapping[str, BlockPhysicalShape] | None,
) -> bool:
    if _has_sturdy_face(state, face, shape_cache, runtime_shapes):
        return True
    if state is None or is_air_state(state):
        return False
    name = _block_name(state)
    if name in _LANTERN_CENTER_SUPPORT_NAMES:
        return True
    if name.endswith(_LANTERN_CENTER_SUPPORT_SUFFIXES):
        return True
    return False


def _is_non_air_non_fluid(state: BlockState | None) -> bool:
    if state is None or is_air_state(state):
        return False
    return _block_name(state) not in _FLUID_NAMES


def _check_single_survival(
    volume: Volume,
    pos: Vec3,
    state: BlockState,
    shape_cache: dict[BlockState, BlockPhysicalShape],
    runtime_shapes: Mapping[str, BlockPhysicalShape] | None,
) -> str | None:
    """単一セルのバニラ生存条件を検証し、違反時は理由文字列、正常時は ``None`` を返す。"""
    name = _block_name(state)

    # 1. 立ち松明: 直下の中心支持 (up 面 sturdy またはフェンス/壁)
    if name in _STANDING_TORCH_NAMES:
        below = volume.get(pos + Vec3(0, -1, 0))
        if not _has_center_support(below, "up", shape_cache, runtime_shapes):
            return f"{state.id} の直下支持面が不足しています"
        return None

    # 2. 壁付松明: 取り付け壁面側の facing 面が sturdy
    if name in _WALL_TORCH_NAMES:
        facing = state.get("facing")
        if facing not in OPPOSITE_FACE:
            return f"{state.id} に有効な facing がありません"
        support_dir = OPPOSITE_FACE[facing]
        nbr = volume.get(pos + DIRECTIONS[support_dir])
        if not _has_sturdy_face(nbr, facing, shape_cache, runtime_shapes):
            return f"{state.id} の壁面支持 ({support_dir}) が不足しています"
        return None

    # 3. ランタン: hanging=true は直上 down 面支持、false は直下 up 面支持
    if name in ("lantern", "soul_lantern") or name.endswith("_lantern"):
        hanging = (state.get("hanging") or "false") == "true"
        if hanging:
            above = volume.get(pos + Vec3(0, 1, 0))
            if not _has_center_support(above, "down", shape_cache, runtime_shapes):
                return f"吊下げ {state.id} の直上支持面が不足しています"
        else:
            below = volume.get(pos + Vec3(0, -1, 0))
            if not _has_center_support(below, "up", shape_cache, runtime_shapes):
                return f"{state.id} の直下支持面が不足しています"
        return None

    # 4. カーペット: 直下が非空気・非液体
    if name.endswith("_carpet") or name in ("moss_carpet", "pale_moss_carpet"):
        below = volume.get(pos + Vec3(0, -1, 0))
        if not _is_non_air_non_fluid(below):
            return f"{state.id} の直下支持が欠落しています"
        return None

    # 5. 看板（壁付 / 吊り / 立ち）
    if name.endswith("_wall_sign"):
        facing = state.get("facing")
        if facing not in OPPOSITE_FACE:
            return f"{state.id} に有効な facing がありません"
        nbr = volume.get(pos + DIRECTIONS[OPPOSITE_FACE[facing]])
        if not _is_non_air_non_fluid(nbr):
            return f"{state.id} の取り付け壁面が欠落しています"
        return None
    if name.endswith("_hanging_sign"):
        above = volume.get(pos + Vec3(0, 1, 0))
        if _is_non_air_non_fluid(above):
            return None
        has_side = any(
            _is_non_air_non_fluid(volume.get(pos + DIRECTIONS[d])) for d in _HORIZONTAL_FACES
        )
        if not has_side:
            return f"{state.id} の支持面が欠落しています"
        return None
    if name.endswith("_sign"):
        below = volume.get(pos + Vec3(0, -1, 0))
        if not _is_non_air_non_fluid(below):
            return f"{state.id} の直下支持が欠落しています"
        return None

    # 6. 扉: lower は直下 up 面 sturdy + 直上 upper ペア、upper は直下 lower ペア
    if name.endswith("_door"):
        half = state.get("half") or "lower"
        if half == "lower":
            below = volume.get(pos + Vec3(0, -1, 0))
            if not _has_sturdy_face(below, "up", shape_cache, runtime_shapes):
                return f"{state.id} (lower) の直下 sturdy 支持が不足しています"
            above = volume.get(pos + Vec3(0, 1, 0))
            if above is None or above.id != state.id or above.get("half") != "upper":
                return f"{state.id} (lower) の上半分ペアが欠落しています"
        elif half == "upper":
            below = volume.get(pos + Vec3(0, -1, 0))
            if below is None or below.id != state.id or below.get("half") != "lower":
                return f"{state.id} (upper) の下半分ペアが欠落しています"
        return None

    # 7. ベッド: foot <-> head ペア整合
    if name.endswith("_bed"):
        part = state.get("part")
        facing = state.get("facing")
        if part in ("foot", "head") and facing in DIRECTIONS:
            partner_dir = facing if part == "foot" else OPPOSITE_FACE[facing]
            expected_part = "head" if part == "foot" else "foot"
            partner = volume.get(pos + DIRECTIONS[partner_dir])
            if partner is None or partner.id != state.id or partner.get("part") != expected_part:
                return f"{state.id} ({part}) の対向パーツが欠落しています"
        return None

    # 8. ツタ: 隣接面支持または直上の別ツタによる垂下支持
    if name == "vine":
        above = volume.get(pos + Vec3(0, 1, 0))
        for face in ("north", "south", "east", "west", "up"):
            if state.get(face) == "true":
                if (
                    face != "up" and above is not None
                    and _block_name(above) == "vine" and above.get(face) == "true"
                ):
                    return None
                nbr = volume.get(pos + DIRECTIONS[face])
                if _has_sturdy_face(nbr, OPPOSITE_FACE[face], shape_cache, runtime_shapes):
                    return None
        return "minecraft:vine に有効な付着支持面がありません"

    return None


def detect_vanilla_survival_violations(
    volume: Volume,
    *,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
) -> list[ViolationItem]:
    """Stage 4 バニラ生存条件に違反する脱落危険ブロックを ``VANILLA_SURVIVAL_VIOLATION`` として返す。"""
    shape_cache: dict[BlockState, BlockPhysicalShape] = {}
    hits_by_source: dict[str | None, list[tuple[Vec3, str]]] = defaultdict(list)

    for pos, state in volume:
        if is_air_state(state):
            continue
        reason = _check_single_survival(volume, pos, state, shape_cache, physical_shapes)
        if reason is not None:
            hits_by_source[volume.source_id_at(pos)].append((pos, reason))

    if not hits_by_source:
        return []

    ordered = sorted(
        hits_by_source.items(),
        key=lambda item: (
            item[0] is None,
            item[0] or "",
            item[1][0][0].y,
            item[1][0][0].z,
            item[1][0][0].x,
        ),
    )
    violations: list[ViolationItem] = []
    for idx, (source_id, entries) in enumerate(ordered, start=1):
        ordered_cells = tuple(sorted((e[0] for e in entries), key=lambda p: (p.y, p.z, p.x)))
        sample_reason = entries[0][1]
        bounds = AABB.from_points(ordered_cells)
        assert bounds is not None
        violations.append(
            ViolationItem(
                violation_id=f"vanilla_survival_violation_{idx}",
                badge=f"V{idx}",
                code="VANILLA_SURVIVAL_VIOLATION",
                severity="error",
                source_id=source_id,
                bounds=bounds,
                cells=ordered_cells,
                message=(
                    f"バニラ生存条件違反（脱落危険ブロック {len(ordered_cells)} セル）: "
                    f"{sample_reason}。"
                ),
            )
        )
    return violations
