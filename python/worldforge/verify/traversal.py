"""WF-02b PhysicalShape を用いたスウィープ通行性検査 (TRAVERSAL_UNREACHABLE)。

M1 対象（床・上下ハーフ・直進/コーナー階段・開状態の扉/フェンスゲート）に加え、
M2 拡張（``allow_vertical_movement=True`` 時）では ``minecraft:ladder``・
``minecraft:scaffolding`` による垂直昇降（``dy = ±1``、身体クリアランス幅 ``0.6`` × 高さ
``1.8`` マスの交差検査、上端/下端および各階床への乗降り）を検証する。

既定値 ``allow_vertical_movement=False`` では M1 挙動（はしご・足場除外）を 100% 維持する。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from worldforge.blockdata.physical import (
    get_default_physical_shape_registry,
    is_passable,
    physical_shape_for_state,
    walkable_surface_height24,
)
from worldforge.contracts.types import BlockPhysicalShape, ViolationItem
from worldforge.ir.schema import NormalizedIR
from worldforge.ir.vertical_support import supported_climbers
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import Volume
from worldforge.verify.contact import is_air_state

# 1 ブロック = 16 単位 (PhysicalShape 座標系) を 10 倍した整数座標系で誤差なく交差判定する。
# 1.0 マス = 160, 0.5 マス = 80, 幅 0.6 マス = 96 ([32, 128]), 高さ 1.8 マス = 288
_SUB_SCALE = 10
_BLOCK_SUB = 160
_HALF_WIDTH_LO = 32
_HALF_WIDTH_HI = 128
_PLAYER_HEIGHT_SUB = 288

MAX_STEP_UP_16 = 8     # +0.5 マス
MAX_STEP_DOWN_16 = -16  # -1.0 マス

_M2_VERTICAL_EXCLUDED = frozenset({"ladder", "scaffolding"})
_CLIMBABLE_BLOCKS = _M2_VERTICAL_EXCLUDED
_HORIZONTAL_STEPS: tuple[tuple[int, int], ...] = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
)

# 立ち位置ノード: (支持ブロック座標, 絶対踏面高さ[16単位], 階段下段の中心からの水平変位)
WalkNode = tuple[Vec3, int, tuple[int, int]]


@dataclass(frozen=True, slots=True)
class TraversalAnalysis:
    """スウィープ通行性の到達解析結果。"""

    start_nodes: tuple[WalkNode, ...]
    reachable_support_cells: frozenset[Vec3]
    reachable_stand_cells: frozenset[Vec3]
    unreachable_targets: tuple[Vec3, ...]


class _PhysicalShapeCache:
    def __init__(
        self,
        runtime_shapes: Mapping[str, BlockPhysicalShape] | None = None,
        openings: frozenset[Vec3] = frozenset(),
        allow_vertical_movement: bool = False,
    ) -> None:
        self.openings = openings
        self.allow_vertical_movement = allow_vertical_movement
        self.supported: set[Vec3] = set()
        self._runtime_shapes = (
            runtime_shapes if runtime_shapes is not None else get_default_physical_shape_registry()
        )
        self._cache: dict[BlockState, BlockPhysicalShape] = {}

    def get(self, state: BlockState) -> BlockPhysicalShape:
        shape = self._cache.get(state)
        if shape is None:
            shape = physical_shape_for_state(state, runtime_shapes=self._runtime_shapes)
            self._cache[state] = shape
        return shape


def _block_name(state: BlockState) -> str:
    return state.id.partition(":")[2]


def _is_climbable(state: BlockState | None) -> bool:
    return state is not None and _block_name(state) in _CLIMBABLE_BLOCKS


def _is_bottom_stairs(state: BlockState) -> bool:
    return _block_name(state).endswith("_stairs") and (state.get("half") or "bottom") == "bottom"


def _open_boxes24(shape: BlockPhysicalShape) -> tuple[tuple[int, int, int, int, int, int], ...]:
    if shape.open_collision_boxes24 is not None:
        return shape.open_collision_boxes24
    return shape.collision_boxes24


def _boxes_intersect(
    a: tuple[int, int, int, int, int, int],
    b: tuple[int, int, int, int, int, int],
) -> bool:
    return (
        a[0] < b[3]
        and b[0] < a[3]
        and a[1] < b[4]
        and b[1] < a[4]
        and a[2] < b[5]
        and b[2] < a[5]
    )


def _sweep_collides(
    volume: Volume,
    sweep_box_sub: tuple[int, int, int, int, int, int],
    cache: _PhysicalShapeCache,
) -> bool:
    """10 倍整数スケールのスウィープ外接箱が Volume 内の開状態衝突箱と交差するか判定する。"""
    sx0, sy0, sz0, sx1, sy1, sz1 = sweep_box_sub
    cx_min = sx0 // _BLOCK_SUB
    cx_max = (sx1 - 1) // _BLOCK_SUB
    # フェンス等は y1=24 (1.5 マス) まで上に突き出るため 1 セル下も確認する
    cy_min = (sy0 // _BLOCK_SUB) - 1
    cy_max = (sy1 - 1) // _BLOCK_SUB
    cz_min = sz0 // _BLOCK_SUB
    cz_max = (sz1 - 1) // _BLOCK_SUB

    for cy in range(cy_min, cy_max + 1):
        by_off = cy * _BLOCK_SUB
        for cz in range(cz_min, cz_max + 1):
            bz_off = cz * _BLOCK_SUB
            for cx in range(cx_min, cx_max + 1):
                pos = Vec3(cx, cy, cz)
                if pos in cache.openings:
                    continue
                state = volume.get(pos)
                if state is None or is_air_state(state):
                    continue
                # M2 垂直移動許可時は支持済み足場の内部を昇降通過可能として扱う
                if (
                    cache.allow_vertical_movement
                    and _block_name(state) == "scaffolding"
                    and pos in cache.supported
                ):
                    continue
                shape = cache.get(state)
                boxes = _open_boxes24(shape)
                if not boxes:
                    continue
                bx_off = cx * _BLOCK_SUB
                for x0, y0, z0, x1, y1, z1 in boxes:
                    world_box = (
                        bx_off + x0 * _SUB_SCALE,
                        by_off + y0 * _SUB_SCALE,
                        bz_off + z0 * _SUB_SCALE,
                        bx_off + x1 * _SUB_SCALE,
                        by_off + y1 * _SUB_SCALE,
                        bz_off + z1 * _SUB_SCALE,
                    )
                    if _boxes_intersect(sweep_box_sub, world_box):
                        return True
    return False


def _walk_nodes_for_support_cell(
    volume: Volume,
    pos: Vec3,
    cache: _PhysicalShapeCache,
    *,
    allow_vertical_movement: bool = False,
) -> tuple[WalkNode, ...]:
    """指定セルを支持体（または垂直移動ブロック）とする有効な立ち位置ノード群を返す。"""
    if pos in cache.openings:
        return ()
    state = volume.get(pos)
    if state is None or is_air_state(state):
        return ()
    name = _block_name(state)
    if name in _M2_VERTICAL_EXCLUDED:
        if not allow_vertical_movement or pos not in cache.supported:
            return ()
        candidates: list[WalkNode] = []
        for foot_h16 in (pos.y * 16, (pos.y + 1) * 16):
            stand_box = (
                pos.x * _BLOCK_SUB + _HALF_WIDTH_LO,
                foot_h16 * _SUB_SCALE,
                pos.z * _BLOCK_SUB + _HALF_WIDTH_LO,
                pos.x * _BLOCK_SUB + _HALF_WIDTH_HI,
                foot_h16 * _SUB_SCALE + _PLAYER_HEIGHT_SUB,
                pos.z * _BLOCK_SUB + _HALF_WIDTH_HI,
            )
            if not _sweep_collides(volume, stand_box, cache):
                candidates.append((pos, foot_h16, (0, 0)))
        return tuple(candidates)

    shape = cache.get(state)
    # 扉・フェンスゲートなどの開通セルは支持床ではなく通過空間として扱う
    if "openable" in shape.support_tags and is_passable(shape, allow_open=True):
        return ()

    surf_h = walkable_surface_height24(shape)
    if surf_h is None:
        return ()

    candidates = []
    levels = [(pos.y * 16 + surf_h, (0, 0))]
    if _is_bottom_stairs(state):
        # 下段では体の先端を段鼻に合わせる。横幅は上段の角を含めて衝突検査する。
        radius = (_HALF_WIDTH_HI - _HALF_WIDTH_LO) // 2
        levels.extend((pos.y * 16 + 8, (dx * radius, dz * radius)) for dx, dz in _HORIZONTAL_STEPS)

    for foot_h16, (ox, oz) in levels:
        stand_box = (
            pos.x * _BLOCK_SUB + ox + _HALF_WIDTH_LO,
            foot_h16 * _SUB_SCALE,
            pos.z * _BLOCK_SUB + oz + _HALF_WIDTH_LO,
            pos.x * _BLOCK_SUB + ox + _HALF_WIDTH_HI,
            foot_h16 * _SUB_SCALE + _PLAYER_HEIGHT_SUB,
            pos.z * _BLOCK_SUB + oz + _HALF_WIDTH_HI,
        )
        if not _sweep_collides(volume, stand_box, cache):
            candidates.append((pos, foot_h16, (ox, oz)))

    return tuple(candidates)


def _can_climb_vertical(
    volume: Volume,
    src: WalkNode,
    dst: WalkNode,
    cache: _PhysicalShapeCache,
) -> bool:
    """同一 (x, z) 列のはしご・足場間（および直下床との乗降り）の垂直スウィープ可否を判定する。"""
    p, hp, _ = src
    q, hq, _ = dst
    if p.x != q.x or p.z != q.z or abs(p.y - q.y) > 1:
        return False
    if abs(hq - hp) > 16:
        return False
    sweep_box = (
        p.x * _BLOCK_SUB + _HALF_WIDTH_LO,
        min(hp, hq) * _SUB_SCALE,
        p.z * _BLOCK_SUB + _HALF_WIDTH_LO,
        p.x * _BLOCK_SUB + _HALF_WIDTH_HI,
        max(hp, hq) * _SUB_SCALE + _PLAYER_HEIGHT_SUB,
        p.z * _BLOCK_SUB + _HALF_WIDTH_HI,
    )
    return not _sweep_collides(volume, sweep_box, cache)


def _can_step(
    volume: Volume,
    src: WalkNode,
    dst: WalkNode,
    cache: _PhysicalShapeCache,
) -> bool:
    p, hp, (px, pz) = src
    q, hq, (qx, qz) = dst
    if not MAX_STEP_DOWN_16 <= hq - hp <= MAX_STEP_UP_16:
        return False

    x0, z0 = p.x * _BLOCK_SUB + px, p.z * _BLOCK_SUB + pz
    x1, z1 = q.x * _BLOCK_SUB + qx, q.z * _BLOCK_SUB + qz
    y = max(hp, hq) * _SUB_SCALE
    sweep_box = (
        min(x0, x1) + _HALF_WIDTH_LO, y, min(z0, z1) + _HALF_WIDTH_LO,
        max(x0, x1) + _HALF_WIDTH_HI, y + _PLAYER_HEIGHT_SUB, max(z0, z1) + _HALF_WIDTH_HI,
    )
    return not _sweep_collides(volume, sweep_box, cache)


def _resolve_anchor_nodes(
    volume: Volume,
    anchor: Vec3,
    cache: _PhysicalShapeCache,
    *,
    allow_vertical_movement: bool = False,
) -> tuple[WalkNode, ...]:
    """アンカー座標（床上空気または床セル自身）に対応する立ち位置ノードを解決する。"""
    for candidate in (anchor + Vec3(0, -1, 0), anchor):
        nodes = _walk_nodes_for_support_cell(
            volume,
            candidate,
            cache,
            allow_vertical_movement=allow_vertical_movement,
        )
        if nodes:
            return nodes
    return ()


def first_traversal_entry(normalized_ir: NormalizedIR) -> Vec3 | None:
    """動線検証の起点に使える最初の玄関を返す。"""
    return next((
        anchor for building in normalized_ir.buildings
        if (anchor := building.traversal_entry_anchor) is not None
    ), None)


def story_targets(
    volume: Volume,
    normalized_ir: NormalizedIR | None,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
) -> list[Vec3]:
    """``NormalizedIR`` の各階主要床から代表ターゲット点を抽出する。"""
    if normalized_ir is None:
        return []
    cache = _PhysicalShapeCache(physical_shapes)
    targets: list[Vec3] = []
    for b in normalized_ir.buildings:
        if b.traversal_entry_anchor is None:
            continue
        ox, oz = b.origin
        w, d = b.size
        cx = ox + w // 2
        cz = oz + d // 2
        for story in b.stories:
            # 階床中央を優先し、塞がっていれば同一階室内床から中央に最も近い歩行可能セルを選ぶ
            chosen: Vec3 | None = None
            best_dist = 10**9
            for x in range(ox + 1, ox + w - 1):
                for z in range(oz + 1, oz + d - 1):
                    sup = Vec3(x, story.base_y, z)
                    if _walk_nodes_for_support_cell(volume, sup, cache):
                        dist = abs(x - cx) + abs(z - cz)
                        if dist < best_dist:
                            best_dist = dist
                            chosen = Vec3(x, story.base_y + 1, z)
            if chosen is None and b.envelope == "box":
                chosen = Vec3(cx, story.base_y + 1, cz)
            if chosen is not None:
                targets.append(chosen)
    return targets


def analyze_traversal(
    volume: Volume,
    *,
    entry_anchor: Vec3 | None = None,
    targets: Sequence[Vec3] | None = None,
    planned_entry: bool = False,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    normalized_ir: NormalizedIR | None = None,
    allow_vertical_movement: bool = False,
) -> TraversalAnalysis:
    """玄関から各目標への到達性を返す。planned_entry は扉設置前の玄関上下 2 セルだけを仮開口する。"""
    resolved_anchor = entry_anchor
    if resolved_anchor is None and normalized_ir is not None:
        resolved_anchor = first_traversal_entry(normalized_ir)

    if resolved_anchor is None:
        return TraversalAnalysis(
            start_nodes=(),
            reachable_support_cells=frozenset(),
            reachable_stand_cells=frozenset(),
            unreachable_targets=(),
        )

    resolved_targets = (
        list(targets)
        if targets is not None
        else story_targets(volume, normalized_ir, physical_shapes)
    )

    openings = frozenset()
    if planned_entry:
        openings = frozenset((resolved_anchor, resolved_anchor + Vec3(0, 1, 0)))
    cache = _PhysicalShapeCache(
        physical_shapes, openings, allow_vertical_movement=allow_vertical_movement
    )
    if allow_vertical_movement:
        cache.supported = supported_climbers(volume, cache.get)
    start_nodes = _resolve_anchor_nodes(
        volume,
        resolved_anchor,
        cache,
        allow_vertical_movement=allow_vertical_movement,
    )
    if not start_nodes:
        return TraversalAnalysis(
            start_nodes=(),
            reachable_support_cells=frozenset(),
            reachable_stand_cells=frozenset(),
            unreachable_targets=tuple(resolved_targets) if resolved_targets else (resolved_anchor,),
        )

    # 非空気セルの (x, z) -> y 座標一覧をインデックス化し、近傍探索を O(1) 化する
    column_ys: dict[tuple[int, int], list[int]] = {}
    for pos, state in volume:
        if is_air_state(state):
            continue
        column_ys.setdefault((pos.x, pos.z), []).append(pos.y)

    nodes_cache: dict[Vec3, tuple[WalkNode, ...]] = {}

    def get_nodes(sup: Vec3) -> tuple[WalkNode, ...]:
        cached = nodes_cache.get(sup)
        if cached is None:
            cached = _walk_nodes_for_support_cell(
                volume,
                sup,
                cache,
                allow_vertical_movement=allow_vertical_movement,
            )
            nodes_cache[sup] = cached
        return cached

    visited: set[WalkNode] = set(start_nodes)
    queue: deque[WalkNode] = deque(start_nodes)

    while queue:
        cur = queue.popleft()
        p, hp, _ = cur
        cur_climbable = allow_vertical_movement and _is_climbable(volume.get(p))

        # 同セル内の階段段差遷移または垂直移動セル内昇降
        for nxt in get_nodes(p):
            if nxt in visited:
                continue
            if cur_climbable:
                if _can_climb_vertical(volume, cur, nxt, cache):
                    visited.add(nxt)
                    queue.append(nxt)
            elif _can_step(volume, cur, nxt, cache):
                visited.add(nxt)
                queue.append(nxt)

        # M2 垂直移動: 同一 (x, z) 列の dy = ±1 昇降（はしご・足場沿いおよび直下床との乗降り）
        if allow_vertical_movement:
            for dy in (-1, 1):
                q = Vec3(p.x, p.y + dy, p.z)
                q_climbable = _is_climbable(volume.get(q))
                if not (cur_climbable or q_climbable):
                    continue
                for nxt in get_nodes(q):
                    if nxt in visited:
                        continue
                    if _can_climb_vertical(volume, cur, nxt, cache):
                        visited.add(nxt)
                        queue.append(nxt)

        # 水平 4 近傍へのステップ遷移 (y は -2..+1 範囲のみ確認)
        for dx, dz in _HORIZONTAL_STEPS:
            nx, nz = p.x + dx, p.z + dz
            ys = column_ys.get((nx, nz))
            if not ys:
                continue
            for ny in ys:
                if ny < p.y - 2 or ny > p.y + 1:
                    continue
                for nxt in get_nodes(Vec3(nx, ny, nz)):
                    if nxt in visited:
                        continue
                    if _can_step(volume, cur, nxt, cache):
                        visited.add(nxt)
                        queue.append(nxt)

    reachable_supports = frozenset(node[0] for node in visited)
    reachable_stands = frozenset(
        node[0] if node[1] == node[0].y * 16 else node[0] + Vec3(0, 1, 0)
        for node in visited
    )

    unreachable: list[Vec3] = []
    for tgt in resolved_targets:
        if (
            tgt in reachable_stands
            or tgt in reachable_supports
            or (tgt + Vec3(0, -1, 0)) in reachable_supports
        ):
            continue
        unreachable.append(tgt)

    return TraversalAnalysis(
        start_nodes=start_nodes,
        reachable_support_cells=reachable_supports,
        reachable_stand_cells=reachable_stands,
        unreachable_targets=tuple(unreachable),
    )


def detect_traversal_unreachable(
    volume: Volume,
    *,
    entry_anchor: Vec3 | None = None,
    targets: Sequence[Vec3] | None = None,
    planned_entry: bool = False,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    normalized_ir: NormalizedIR | None = None,
    traversal_analysis: TraversalAnalysis | None = None,
    allow_vertical_movement: bool = False,
) -> list[ViolationItem]:
    """``entryAnchor`` から到達不能なターゲットを ``TRAVERSAL_UNREACHABLE`` として報告する。"""
    analysis = traversal_analysis or analyze_traversal(
        volume,
        entry_anchor=entry_anchor,
        targets=targets,
        planned_entry=planned_entry,
        physical_shapes=physical_shapes,
        normalized_ir=normalized_ir,
        allow_vertical_movement=allow_vertical_movement,
    )
    if not analysis.unreachable_targets:
        return []

    violations: list[ViolationItem] = []
    for idx, tgt in enumerate(analysis.unreachable_targets, start=1):
        source_id = volume.source_id_at(tgt) or volume.source_id_at(tgt + Vec3(0, -1, 0))
        violations.append(
            ViolationItem(
                violation_id=f"traversal_unreachable_{idx}",
                badge=f"V{idx}",
                code="TRAVERSAL_UNREACHABLE",
                severity="error",
                source_id=source_id,
                bounds=AABB(tgt, tgt),
                cells=(tgt,),
                message=(
                    f"entryAnchor から目標座標 {tgt} へのスウィープ通行経路が存在しません。"
                ),
            )
        )
    return violations


def verify_traversal(
    volume: Volume,
    *,
    entry_anchor: Vec3 | None = None,
    targets: Sequence[Vec3] | None = None,
    planned_entry: bool = False,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    normalized_ir: NormalizedIR | None = None,
    allow_vertical_movement: bool = False,
) -> list[ViolationItem]:
    """スウィープ通行性検証のエントリポイント（既定 ``allow_vertical_movement=False`` で M1 互換）。"""
    return detect_traversal_unreachable(
        volume,
        entry_anchor=entry_anchor,
        targets=targets,
        planned_entry=planned_entry,
        physical_shapes=physical_shapes,
        normalized_ir=normalized_ir,
        allow_vertical_movement=allow_vertical_movement,
    )
