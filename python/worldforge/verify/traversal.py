"""WF-02b PhysicalShape を用いたスウィープ通行性検査 (TRAVERSAL_UNREACHABLE)。

M1 対象（床・上下ハーフ・直進/コーナー階段・開状態の扉/フェンスゲート）について、
隣接ステップ ``(p -> q)``（踏面高差 ``[-1.0, +0.5]`` マス = 16単位系で ``[-16, +8]``）を
移動中のスウィープ外接箱（プレイヤー高さ ``1.8`` マス、幅 ``0.6`` マス）と各セルの開状態
``PhysicalShape`` 衝突箱の交差で判定し、``entryAnchor`` から各階主要床および任意ターゲット点への
到達性を検査する（はしご・足場は M2 対象外）。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from worldforge.blockdata.physical import (
    is_passable,
    physical_shape_for_state,
    walkable_surface_height24,
)
from worldforge.contracts.types import BlockPhysicalShape, ViolationItem
from worldforge.ir.schema import NormalizedIR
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
_HORIZONTAL_STEPS: tuple[tuple[int, int], ...] = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
)

# 立ち位置ノード: (支持ブロック座標, 絶対踏面高さ[16単位], 階段下段フラグ)
WalkNode = tuple[Vec3, int, bool]


@dataclass(frozen=True, slots=True)
class TraversalAnalysis:
    """スウィープ通行性の到達解析結果。"""

    start_nodes: tuple[WalkNode, ...]
    reachable_support_cells: frozenset[Vec3]
    reachable_stand_cells: frozenset[Vec3]
    unreachable_targets: tuple[Vec3, ...]


class _PhysicalShapeCache:
    def __init__(self, runtime_shapes: Mapping[str, BlockPhysicalShape] | None = None) -> None:
        self._runtime_shapes = runtime_shapes
        self._cache: dict[BlockState, BlockPhysicalShape] = {}

    def get(self, state: BlockState) -> BlockPhysicalShape:
        shape = self._cache.get(state)
        if shape is None:
            shape = physical_shape_for_state(state, runtime_shapes=self._runtime_shapes)
            self._cache[state] = shape
        return shape


def _block_name(state: BlockState) -> str:
    return state.id.partition(":")[2]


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
    *,
    ignore_cells: frozenset[Vec3] = frozenset(),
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
                if pos in ignore_cells:
                    continue
                state = volume.get(pos)
                if state is None or is_air_state(state):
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


def _stairs_blocks_entry_from(
    state: BlockState,
    shape: BlockPhysicalShape,
    dx: int,
    dz: int,
) -> bool:
    """下段階段セルへ (dx, dz) 方向から進入するとき、進入境界の全面が階段上段で塞がれているか判定する。"""
    boxes = shape.collision_boxes24
    upper_boxes = [b for b in boxes if b[4] > 8]
    if not upper_boxes:
        return False
    # 進入境界の面全体（幅 16）が上段ボックスで覆われている場合のみ背面進入不可とする
    # （outer_* コーナー階段は角 8 幅のみのため進入可能）
    covered: list[tuple[int, int]] = []
    for x0, _y0, z0, x1, _y1, z1 in upper_boxes:
        if dx == 1 and x0 == 0:  # 西面 (x=0) から進入
            covered.append((z0, z1))
        elif dx == -1 and x1 == 16:  # 東面 (x=16) から進入
            covered.append((z0, z1))
        elif dz == 1 and z0 == 0:  # 北面 (z=0) から進入
            covered.append((x0, x1))
        elif dz == -1 and z1 == 16:  # 南面 (z=16) から進入
            covered.append((x0, x1))
    if not covered:
        return False
    covered.sort()
    span_lo, span_hi = covered[0]
    for lo, hi in covered[1:]:
        if lo <= span_hi:
            span_hi = max(span_hi, hi)
    return span_lo == 0 and span_hi == 16


def _walk_nodes_for_support_cell(
    volume: Volume,
    pos: Vec3,
    cache: _PhysicalShapeCache,
) -> tuple[WalkNode, ...]:
    """指定セルを支持体とする有効な歩行立ち位置ノード群を返す。"""
    state = volume.get(pos)
    if state is None or is_air_state(state):
        return ()
    name = _block_name(state)
    if name in _M2_VERTICAL_EXCLUDED:
        return ()

    shape = cache.get(state)
    # 扉・フェンスゲートなどの開通セルは支持床ではなく通過空間として扱う
    if "openable" in shape.support_tags and is_passable(shape, allow_open=True):
        return ()

    surf_h = walkable_surface_height24(shape)
    if surf_h is None:
        return ()

    candidates: list[WalkNode] = []
    if _is_bottom_stairs(state):
        levels: tuple[tuple[int, bool], ...] = (
            (pos.y * 16 + 8, True),
            (pos.y * 16 + 16, False),
        )
    else:
        levels = ((pos.y * 16 + surf_h, False),)

    for foot_h16, is_lower_stair in levels:
        stand_box = (
            pos.x * _BLOCK_SUB + _HALF_WIDTH_LO,
            foot_h16 * _SUB_SCALE,
            pos.z * _BLOCK_SUB + _HALF_WIDTH_LO,
            pos.x * _BLOCK_SUB + _HALF_WIDTH_HI,
            foot_h16 * _SUB_SCALE + _PLAYER_HEIGHT_SUB,
            pos.z * _BLOCK_SUB + _HALF_WIDTH_HI,
        )
        ignore = frozenset({pos}) if is_lower_stair else frozenset()
        if not _sweep_collides(volume, stand_box, cache, ignore_cells=ignore):
            candidates.append((pos, foot_h16, is_lower_stair))

    return tuple(candidates)


def _can_step(
    volume: Volume,
    src: WalkNode,
    dst: WalkNode,
    cache: _PhysicalShapeCache,
) -> bool:
    p, hp, p_lower = src
    q, hq, q_lower = dst

    # 同セル内の階段下段 <-> 上段遷移
    if p == q:
        return abs(hq - hp) <= MAX_STEP_UP_16

    dh = hq - hp
    if dh > MAX_STEP_UP_16 or dh < MAX_STEP_DOWN_16:
        return False

    dx = q.x - p.x
    dz = q.z - p.z

    # 階段下段への進入時、背面（高い側）からの進入を禁止
    if q_lower:
        q_state = volume.get(q)
        if q_state is not None and _stairs_blocks_entry_from(q_state, cache.get(q_state), dx, dz):
            return False
    # 階段下段からの退出時、背面側への直接退出を禁止（上段経由にする）
    if p_lower:
        p_state = volume.get(p)
        if p_state is not None and _stairs_blocks_entry_from(p_state, cache.get(p_state), -dx, -dz):
            return False

    y_base_sub = max(hp, hq) * _SUB_SCALE
    sweep_box = (
        min(p.x, q.x) * _BLOCK_SUB + _HALF_WIDTH_LO,
        y_base_sub,
        min(p.z, q.z) * _BLOCK_SUB + _HALF_WIDTH_LO,
        max(p.x, q.x) * _BLOCK_SUB + _HALF_WIDTH_HI,
        y_base_sub + _PLAYER_HEIGHT_SUB,
        max(p.z, q.z) * _BLOCK_SUB + _HALF_WIDTH_HI,
    )
    ignore: set[Vec3] = set()
    if p_lower:
        ignore.add(p)
    if q_lower:
        ignore.add(q)

    return not _sweep_collides(volume, sweep_box, cache, ignore_cells=frozenset(ignore))


def _resolve_anchor_nodes(
    volume: Volume,
    anchor: Vec3,
    cache: _PhysicalShapeCache,
) -> tuple[WalkNode, ...]:
    """アンカー座標（床上空気または床セル自身）に対応する立ち位置ノードを解決する。"""
    for candidate in (anchor + Vec3(0, -1, 0), anchor):
        nodes = _walk_nodes_for_support_cell(volume, candidate, cache)
        if nodes:
            return nodes
    return ()


def _default_story_targets(
    volume: Volume,
    normalized_ir: NormalizedIR | None,
    cache: _PhysicalShapeCache,
) -> list[Vec3]:
    """``NormalizedIR`` の各階主要床から代表ターゲット点を抽出する。"""
    if normalized_ir is None:
        return []
    targets: list[Vec3] = []
    for b in normalized_ir.buildings:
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
            if chosen is None:
                chosen = Vec3(cx, story.base_y + 1, cz)
            targets.append(chosen)
    return targets


def analyze_traversal(
    volume: Volume,
    *,
    entry_anchor: Vec3 | None = None,
    targets: Sequence[Vec3] | None = None,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    normalized_ir: NormalizedIR | None = None,
) -> TraversalAnalysis:
    """``entry_anchor`` からスウィープ通行グラフを BFS 探索し、ターゲット到達性を返す。"""
    cache = _PhysicalShapeCache(physical_shapes)

    resolved_anchor = entry_anchor
    if resolved_anchor is None and normalized_ir is not None and normalized_ir.buildings:
        resolved_anchor = normalized_ir.buildings[0].entry_anchor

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
        else _default_story_targets(volume, normalized_ir, cache)
    )

    start_nodes = _resolve_anchor_nodes(volume, resolved_anchor, cache)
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
            cached = _walk_nodes_for_support_cell(volume, sup, cache)
            nodes_cache[sup] = cached
        return cached

    visited: set[WalkNode] = set(start_nodes)
    queue: deque[WalkNode] = deque(start_nodes)

    while queue:
        cur = queue.popleft()
        p, hp, _ = cur

        # 同セル内の階段段差遷移
        for nxt in get_nodes(p):
            if nxt not in visited and _can_step(volume, cur, nxt, cache):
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
    reachable_stands = frozenset(node[0] + Vec3(0, 1, 0) for node in visited)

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
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    normalized_ir: NormalizedIR | None = None,
    traversal_analysis: TraversalAnalysis | None = None,
) -> list[ViolationItem]:
    """``entryAnchor`` から到達不能なターゲットを ``TRAVERSAL_UNREACHABLE`` として報告する。"""
    analysis = traversal_analysis or analyze_traversal(
        volume,
        entry_anchor=entry_anchor,
        targets=targets,
        physical_shapes=physical_shapes,
        normalized_ir=normalized_ir,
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
