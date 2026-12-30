"""Ported/Adapted from mc-blueprint/src/mcblueprint/v2/auto_state.py (MIT License).

WF-02b 接続互換表（``worldforge.blockdata.physical.can_connect``）と統合した
決定論的 ``AutoStateLinker``。

Volume 内のフェンス・鉄格子・板ガラス・塀（low/tall/up）・階段（straight/inner/outer）・
フェンスゲート（in_wall）・ダブルチェスト（type=left/right）・葉（persistent=true）の
状態と向きを決定論的に解決し、既存の ``sourceId`` および ``CellAttributes`` を完全保持する。
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass

from worldforge.blockdata.physical import (
    can_connect,
    get_default_physical_shape_registry,
    physical_shape_for_state,
)
from worldforge.contracts.types import FACE_INDEX, OPPOSITE_FACE, BlockPhysicalShape
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS, HORIZONTAL
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, RegionVolume, Volume

DEFAULT_HALO_MARGIN = 2

_AIR_IDS = frozenset({"minecraft:air", "minecraft:cave_air", "minecraft:void_air"})

_CW: dict[str, str] = {
    "north": "east",
    "east": "south",
    "south": "west",
    "west": "north",
}
_CCW: dict[str, str] = {
    "north": "west",
    "west": "south",
    "south": "east",
    "east": "north",
}
_UP_VEC = Vec3(0, 1, 0)

_CENTER_POST_SUPPORT_BLOCKS = frozenset(
    {
        "torch",
        "soul_torch",
        "redstone_torch",
        "copper_torch",
        "lantern",
        "soul_lantern",
        "chain",
        "end_rod",
        "lightning_rod",
    }
)


@dataclass(frozen=True, slots=True)
class AutoStateResult:
    """AutoStateLinker 適用結果のサマリ。"""

    applied_count: int = 0
    modified_cells: int = 0
    skipped_locked: int = 0
    stairs_updated: int = 0
    connections_updated: int = 0
    fence_gates_updated: int = 0
    chests_updated: int = 0
    leaves_updated: int = 0


def expand_region_with_halo(region: AABB, margin: int = DEFAULT_HALO_MARGIN) -> AABB:
    """指定領域を全 6 方向に ``margin`` セル拡張した halo 領域を返す。"""
    if margin < 1:
        raise WorldForgeError(f"halo margin は 1 以上である必要があります: {margin}")
    delta = Vec3(margin, margin, margin)
    return AABB(region.min - delta, region.max + delta)


def _is_air(state: BlockState | None) -> bool:
    return state is None or state.id in _AIR_IDS


def _block_name(state: BlockState) -> str:
    return state.id.partition(":")[2]


def _with_properties(state: BlockState, updates: Mapping[str, str]) -> BlockState:
    props = dict(state.properties)
    props.update(updates)
    return BlockState(state.id, tuple(sorted(props.items())))


def _auto_kind(state: BlockState) -> str | None:
    name = _block_name(state)
    if name.endswith("_wall"):
        return "wall"
    if name.endswith("_fence_gate"):
        return "fence_gate"
    if name.endswith("_fence"):
        return "fence"
    if name in ("iron_bars", "copper_bars", "glass_pane") or name.endswith(("_copper_bars", "_stained_glass_pane")):
        return "pane"
    if name.endswith("_stairs"):
        return "stairs"
    if name in ("chest", "trapped_chest"):
        return "chest"
    if name.endswith("_leaves"):
        return "leaves"
    return None


def _needs_wall_center_post_above(above: BlockState) -> bool:
    name = _block_name(above)
    if name in _CENTER_POST_SUPPORT_BLOCKS or name.endswith(("_lantern", "_chain", "_lightning_rod")):
        return True
    kind = _auto_kind(above)
    return kind in ("fence", "pane")


class AutoStateLinker:
    """WF-02b ``can_connect`` 互換表を用いて Volume 内のブロック接続状態を決定論的に解決する。"""

    def __init__(
        self,
        *,
        runtime_shapes: Mapping[str, BlockPhysicalShape] | None = None,
        halo_margin: int = DEFAULT_HALO_MARGIN,
    ) -> None:
        if halo_margin < 1:
            raise WorldForgeError(f"halo_margin は 1 以上である必要があります: {halo_margin}")
        self._runtime_shapes = (
            runtime_shapes if runtime_shapes is not None else get_default_physical_shape_registry()
        )
        self.halo_margin = halo_margin

    def _physical_of(self, state: BlockState) -> BlockPhysicalShape:
        return physical_shape_for_state(state, runtime_shapes=self._runtime_shapes)

    def _can_connect_neighbor(
        self,
        source: BlockState,
        neighbor: BlockState | None,
        direction: str,
    ) -> bool:
        if _is_air(neighbor):
            return False
        assert neighbor is not None
        return can_connect(
            source,
            neighbor,
            direction,
            neighbor_physical=self._physical_of(neighbor),
        )

    def apply(
        self,
        volume: Volume,
        *,
        halo_source: Volume | None = None,
        locked_positions: Collection[Vec3] | None = None,
        target_bounds: AABB | None = None,
        target_positions: Collection[Vec3] | None = None,
    ) -> AutoStateResult:
        """周囲の状態を参照して接続を解決する。指定時は ``target_positions`` のみ更新する。"""
        if isinstance(volume, RegionVolume):
            source = halo_source if halo_source is not None else volume
            return self.link_region_volume(
                volume,
                halo_source=source,
                locked_positions=locked_positions,
                target_positions=target_positions,
            )
        return self.link_block_volume(
            volume,
            locked_positions=locked_positions,
            target_bounds=target_bounds,
            target_positions=target_positions,
        )

    def link_block_volume(
        self,
        volume: BlockVolume,
        *,
        locked_positions: Collection[Vec3] | None = None,
        target_bounds: AABB | None = None,
        target_positions: Collection[Vec3] | None = None,
    ) -> AutoStateResult:
        """非分割の ``BlockVolume`` 全体へ Auto-State を適用する。"""
        snapshot = dict(volume)
        effective_bounds = target_bounds if target_bounds is not None else volume._write_bounds
        sorted_positions = tuple(sorted(snapshot.keys(), key=lambda p: (p.y, p.z, p.x)))
        return self._run_passes(
            target=volume,
            get0=snapshot.get,
            core_box=effective_bounds,
            positions=sorted_positions,
            locked_positions=frozenset(locked_positions) if locked_positions else frozenset(),
            target_positions=target_positions,
        )

    def link_region_volume(
        self,
        target: RegionVolume,
        *,
        halo_source: Volume,
        locked_positions: Collection[Vec3] | None = None,
        target_positions: Collection[Vec3] | None = None,
    ) -> AutoStateResult:
        """``RegionVolume`` に対し ``halo_source`` を参照して境界整合を保ちつつ適用する。"""
        core_box = target.region
        pass_box = expand_region_with_halo(core_box, 1)
        positions = tuple(
            sorted(
                (pos for pos, _ in halo_source if pass_box.contains(pos)),
                key=lambda p: (p.y, p.z, p.x),
            )
        )
        return self._run_passes(
            target=target,
            get0=halo_source.get,
            core_box=core_box,
            positions=positions,
            locked_positions=frozenset(locked_positions) if locked_positions else frozenset(),
            target_positions=target_positions,
        )

    def _run_passes(
        self,
        *,
        target: Volume,
        get0: Callable[[Vec3], BlockState | None],
        core_box: AABB | None,
        positions: tuple[Vec3, ...],
        locked_positions: frozenset[Vec3],
        target_positions: Collection[Vec3] | None,
    ) -> AutoStateResult:
        selected = frozenset(target_positions) if target_positions is not None else None

        def in_core(pos: Vec3) -> bool:
            return (core_box is None or core_box.contains(pos)) and (selected is None or pos in selected)

        locked_skipped: set[Vec3] = set()

        # Pass 1: 階段 shape・葉 persistent=true・ダブルチェスト type=left/right/single
        stage1: dict[Vec3, BlockState] = {}
        chest_positions: list[Vec3] = []

        for pos in positions:
            cur = get0(pos)
            if _is_air(cur):
                continue
            assert cur is not None
            kind = _auto_kind(cur)
            if kind == "stairs":
                if pos in locked_positions:
                    if in_core(pos):
                        locked_skipped.add(pos)
                    continue
                new_state = self._local_stage1(pos, cur, get0)
                if new_state != cur:
                    stage1[pos] = new_state
            elif kind == "leaves":
                if pos in locked_positions:
                    if in_core(pos):
                        locked_skipped.add(pos)
                    continue
                new_state = self._local_stage1(pos, cur, get0)
                if new_state != cur:
                    stage1[pos] = new_state
            elif kind == "chest":
                if pos in locked_positions:
                    if in_core(pos):
                        locked_skipped.add(pos)
                    continue
                chest_positions.append(pos)

        # ダブルチェストの決定論的ペアリング（座標昇順）
        chest_updates = self._compute_chest_types(chest_positions, get0, locked_positions)
        for pos, new_state in chest_updates.items():
            cur = get0(pos)
            if cur is not None and new_state != cur:
                stage1[pos] = new_state

        def get1(pos: Vec3) -> BlockState | None:
            return stage1.get(pos, get0(pos))

        # Pass 2: 柵・鉄格子・板ガラス・塀（low/tall/up）・フェンスゲート（in_wall）
        stage2: dict[Vec3, BlockState] = {}
        for pos in positions:
            if not in_core(pos):
                continue
            cur = get1(pos)
            if _is_air(cur):
                continue
            assert cur is not None
            kind = _auto_kind(cur)
            if kind not in ("fence", "pane", "wall", "fence_gate"):
                continue
            if pos in locked_positions:
                locked_skipped.add(pos)
                continue

            new_state = self._local_stage2(pos, cur, get1)
            if new_state != cur:
                stage2[pos] = new_state

        # 書き戻し（既存の sourceId と CellAttributes を完全保持）
        written_positions = sorted(
            (pos for pos in (set(stage1) | set(stage2)) if in_core(pos)),
            key=lambda p: (p.y, p.z, p.x),
        )
        modified = 0
        stairs_updated = 0
        connections_updated = 0
        fence_gates_updated = 0
        chests_updated = 0
        leaves_updated = 0

        for pos in written_positions:
            orig = get0(pos)
            final = stage2.get(pos, stage1.get(pos))
            if final is None or final == orig:
                continue
            orig_attrs = target.attributes(pos)
            orig_source_id = target.source_id_at(pos)
            target.set(pos, final, orig_attrs, source_id=orig_source_id)
            modified += 1

            kind = _auto_kind(final)
            if kind == "stairs":
                stairs_updated += 1
            elif kind in ("fence", "pane", "wall"):
                connections_updated += 1
            elif kind == "fence_gate":
                fence_gates_updated += 1
            elif kind == "chest":
                chests_updated += 1
            elif kind == "leaves":
                leaves_updated += 1

        return AutoStateResult(
            applied_count=modified,
            modified_cells=modified,
            skipped_locked=len(locked_skipped),
            stairs_updated=stairs_updated,
            connections_updated=connections_updated,
            fence_gates_updated=fence_gates_updated,
            chests_updated=chests_updated,
            leaves_updated=leaves_updated,
        )

    # --- 個別ブロック解決規則 -------------------------------------------------

    def resolve_local_state(
        self,
        pos: Vec3,
        state: BlockState,
        get_block: Callable[[Vec3], BlockState | None],
        *,
        locked_positions: Collection[Vec3] = (),
    ) -> BlockState:
        """候補を仮置きし、1-ring を参照する接続規則を適用した状態を返す。

        locked_positions は周辺の固定状態を参照するために使う。
        チェストのペアリングは対象外。読み取り元や候補セルには書き込まない。
        """
        def get0(point: Vec3) -> BlockState | None:
            return state if point == pos else get_block(point)

        def get1(point: Vec3) -> BlockState | None:
            current = get0(point)
            if current is None or point in locked_positions:
                return current
            return self._local_stage1(point, current, get0)

        return self._local_stage2(pos, self._local_stage1(pos, state, get0), get1)

    def _local_stage1(
        self, pos: Vec3, state: BlockState, get_block: Callable[[Vec3], BlockState | None],
    ) -> BlockState:
        kind = _auto_kind(state)
        if kind == "stairs":
            return state.with_property("shape", self.stair_shape(pos, state, get_block))
        if kind == "leaves":
            return state.with_property("persistent", "true")
        return state

    def _local_stage2(
        self, pos: Vec3, state: BlockState, get_block: Callable[[Vec3], BlockState | None],
    ) -> BlockState:
        kind = _auto_kind(state)
        if kind in ("fence", "pane"):
            updates = self._compute_four_way_connections(pos, state, get_block)
        elif kind == "wall":
            updates = self._compute_wall_state(pos, state, get_block)
        elif kind == "fence_gate":
            updates = self._compute_fence_gate_state(pos, state, get_block)
        else:
            return state
        return _with_properties(state, updates)

    def _is_different_stairs(
        self,
        neighbor: BlockState | None,
        my_facing: str,
        my_half: str,
    ) -> bool:
        if _is_air(neighbor):
            return True
        assert neighbor is not None
        if _auto_kind(neighbor) != "stairs":
            return True
        return (
            (neighbor.get("facing") or "north") != my_facing
            or (neighbor.get("half") or "bottom") != my_half
        )

    def stair_shape(
        self,
        pos: Vec3,
        state: BlockState,
        get_block: Callable[[Vec3], BlockState | None],
    ) -> str:
        """近傍の階段との接続から、指定位置の階段に成立する形状を返す。"""
        facing = state.get("facing") or "north"
        half = state.get("half") or "bottom"
        if facing not in _CW:
            return "straight"

        # 1. 前方（facing 方向）の階段と直交接続 → outer_left / outer_right
        front = get_block(pos + DIRECTIONS[facing])
        if self._can_connect_neighbor(state, front, facing):
            assert front is not None
            front_facing = front.get("facing") or "north"
            if front_facing in (_CCW[facing], _CW[facing]) and self._is_different_stairs(
                get_block(pos + DIRECTIONS[OPPOSITE_FACE[front_facing]]),
                facing,
                half,
            ):
                return "outer_left" if front_facing == _CCW[facing] else "outer_right"

        # 2. 後方（opposite(facing) 方向）の階段と直交接続 → inner_left / inner_right
        back_dir = OPPOSITE_FACE[facing]
        back = get_block(pos + DIRECTIONS[back_dir])
        if self._can_connect_neighbor(state, back, back_dir):
            assert back is not None
            back_facing = back.get("facing") or "north"
            if back_facing in (_CCW[facing], _CW[facing]) and self._is_different_stairs(
                get_block(pos + DIRECTIONS[back_facing]),
                facing,
                half,
            ):
                return "inner_left" if back_facing == _CCW[facing] else "inner_right"

        return "straight"

    def _compute_four_way_connections(
        self,
        pos: Vec3,
        state: BlockState,
        get_block: Callable[[Vec3], BlockState | None],
    ) -> dict[str, str]:
        return {
            direction: (
                "true"
                if self._can_connect_neighbor(state, get_block(pos + DIRECTIONS[direction]), direction)
                else "false"
            )
            for direction in HORIZONTAL
        }

    def _wall_horizontal_links(
        self,
        pos: Vec3,
        state: BlockState,
        get_block: Callable[[Vec3], BlockState | None],
    ) -> dict[str, bool]:
        return {
            direction: self._can_connect_neighbor(
                state,
                get_block(pos + DIRECTIONS[direction]),
                direction,
            )
            for direction in HORIZONTAL
        }

    def _compute_wall_state(
        self,
        pos: Vec3,
        state: BlockState,
        get_block: Callable[[Vec3], BlockState | None],
    ) -> dict[str, str]:
        links = self._wall_horizontal_links(pos, state, get_block)
        above_pos = pos + _UP_VEC
        above = get_block(above_pos)

        above_is_wall = above is not None and _auto_kind(above) == "wall"
        above_wall_links = (
            self._wall_horizontal_links(above_pos, above, get_block)
            if above_is_wall and above is not None
            else None
        )
        above_phys = None if _is_air(above) else self._physical_of(above)  # type: ignore[arg-type]
        above_down_sturdy = (
            above_phys is not None and above_phys.sturdy_faces[FACE_INDEX["down"]]
        )

        updates: dict[str, str] = {}
        for direction in HORIZONTAL:
            if not links[direction]:
                updates[direction] = "none"
            elif above_wall_links is not None:
                updates[direction] = "tall" if above_wall_links[direction] else "low"
            elif above_down_sturdy:
                updates[direction] = "tall"
            else:
                updates[direction] = "low"

        n, e, s, w = links["north"], links["east"], links["south"], links["west"]
        is_straight = (n and s and not e and not w) or (e and w and not n and not s)
        if not is_straight:
            raise_post = True
        elif above_wall_links is not None:
            an, ae, as_, aw = (
                above_wall_links["north"],
                above_wall_links["east"],
                above_wall_links["south"],
                above_wall_links["west"],
            )
            above_straight = (an and as_ and not ae and not aw) or (
                ae and aw and not an and not as_
            )
            raise_post = not above_straight
        elif _is_air(above):
            raise_post = False
        elif above_down_sturdy:
            raise_post = False
        else:
            assert above is not None
            raise_post = _needs_wall_center_post_above(above)

        updates["up"] = "true" if raise_post else "false"
        return updates

    def _compute_fence_gate_state(
        self,
        pos: Vec3,
        state: BlockState,
        get_block: Callable[[Vec3], BlockState | None],
    ) -> dict[str, str]:
        facing = state.get("facing") or "north"
        if facing not in _CW:
            return {"in_wall": "false"}
        in_wall = False
        for side_dir in (_CW[facing], _CCW[facing]):
            neighbor = get_block(pos + DIRECTIONS[side_dir])
            if (
                neighbor is not None
                and _auto_kind(neighbor) == "wall"
                and self._can_connect_neighbor(state, neighbor, side_dir)
            ):
                in_wall = True
                break
        return {"in_wall": "true" if in_wall else "false"}

    def _compute_chest_types(
        self,
        chest_positions: list[Vec3],
        get_block: Callable[[Vec3], BlockState | None],
        locked_positions: frozenset[Vec3],
    ) -> dict[Vec3, BlockState]:
        """隣接する同種・同向きチェストを座標昇順で決定論的にペアリングし ``type`` を解決する。

        Minecraft Java 仕様:
          - ``type=left`` は ``CW[facing]`` 方向にパートナー（``type=right``）を持つ。
          - ``type=right`` は ``CCW[facing]`` 方向にパートナー（``type=left``）を持つ。
        """
        chest_set = set(chest_positions)
        paired: set[Vec3] = set()
        updates: dict[Vec3, BlockState] = {}

        for pos in chest_positions:
            if pos in paired:
                continue
            cur = get_block(pos)
            if cur is None:
                continue
            facing = cur.get("facing") or "north"
            if facing not in _CW:
                updates[pos] = cur.with_property("type", "single")
                continue

            # CW 方向（自分が left、相方が right）→ CCW 方向（自分が right、相方が left）の順に探索
            cw_dir = _CW[facing]
            ccw_dir = _CCW[facing]
            matched = False
            for direction, my_type, partner_type in (
                (cw_dir, "left", "right"),
                (ccw_dir, "right", "left"),
            ):
                partner_pos = pos + DIRECTIONS[direction]
                if partner_pos in paired or partner_pos in locked_positions:
                    continue
                if partner_pos not in chest_set:
                    continue
                partner = get_block(partner_pos)
                if partner is None:
                    continue
                if self._can_connect_neighbor(cur, partner, direction):
                    updates[pos] = cur.with_property("type", my_type)
                    updates[partner_pos] = partner.with_property("type", partner_type)
                    paired.add(pos)
                    paired.add(partner_pos)
                    matched = True
                    break

            if not matched:
                updates[pos] = cur.with_property("type", "single")

        return updates


def filter_locked_stair_positions(
    volume: Volume,
    positions: Collection[Vec3],
) -> frozenset[Vec3]:
    """指定座標集合のうち Volume 上で実際に階段ブロックである座標のみを返す。

    フェンスや壁など自動接続が必要な非階段セルを誤ってロックしないための安全フィルタ。
    """
    return frozenset(
        pos
        for pos in positions
        if (st := volume.get(pos)) is not None and _auto_kind(st) == "stairs"
    )


def apply_auto_state(
    volume: Volume,
    *,
    runtime_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    halo_source: Volume | None = None,
    halo_margin: int = DEFAULT_HALO_MARGIN,
    locked_positions: Collection[Vec3] | None = None,
    target_bounds: AABB | None = None,
) -> AutoStateResult:
    """``AutoStateLinker`` の簡易エントリポイント。

    ``locked_positions`` に指定された座標（彫刻階段など）は ``CellAttributes.reserved`` を
    流用せず ``shape``/``facing``/``half`` を完全保持し、隣接する非ロックのフェンス・壁・
    階段の自動接続には干渉しない。
    """
    linker = AutoStateLinker(
        runtime_shapes=runtime_shapes,
        halo_margin=halo_margin,
    )
    return linker.apply(
        volume,
        halo_source=halo_source,
        locked_positions=locked_positions,
        target_bounds=target_bounds,
    )
