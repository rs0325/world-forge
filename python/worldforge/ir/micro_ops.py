"""段階 2 基本装飾マイクロ操作群（直交・合成可能な 4 基本操作）。

テンプレート量産を避け、統一局所フレーム ``LocalFrame`` の ``(u, v, w)`` 上で合成できる
4 つの直交基本装飾操作を純関数・不変データ型として提供する:

1. ``relief_recess``: 張り出し・多段彫込み・0.5 マス陰影溝（段階 1 ``generate_depth_relief`` 共用）
2. ``profile_sweep``: 線分・矩形開口枠・柱周囲閉ループの断面スイープと決定論的マイター階段解決
3. ``stair_sculpt``: 保護付き複数階段・スラブ・トラップドア・フェンス彫刻（彫刻階段のみロック返却）
4. ``surface_pattern``: クリアランス自動回避付き 2D 周期壁面幾何学模様

名前付き再利用コンテナは独立操作を増やさず、IR 側の ``defs`` + ``instance`` と連携する前提とする。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from worldforge.ir.parts import _derive_variant_id, resolve_role_block
from worldforge.ir.primitives import (
    _cross,
    _to_block_state,
    _vec_to_direction,
    generate_depth_relief,
)
from worldforge.ir.schema import ClearanceReservation, LocalFrame
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import HORIZONTAL, Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import Volume

_DEFAULT_ROLES: dict[str, str] = {
    "wall": "minecraft:stone_bricks",
    "trim": "minecraft:stone_bricks",
    "accent": "minecraft:chiseled_stone_bricks",
    "secondary": "minecraft:polished_andesite",
    "backing": "minecraft:stone_bricks",
    "fence": "minecraft:oak_fence",
    "trapdoor": "minecraft:spruce_trapdoor",
}

_VALID_RELIEF_MODES = frozenset({"relief", "stepped_recess", "shadow_groove"})
_VALID_GROOVE_STYLES = frozenset({"auto", "stairs", "wall"})
_VALID_GROOVE_AXES = frozenset({"vertical", "horizontal"})
_VALID_SWEEP_PATHS = frozenset({"line", "rect_frame", "column_loop"})
_VALID_FACING_MODES = frozenset({"inward", "outward", "along", "against", "opening", "none"})
_VALID_SCULPT_KINDS = frozenset({"stairs", "slab", "trapdoor", "fence", "wall", "full", "block"})
_VALID_STAIR_SHAPES = frozenset(
    {"straight", "inner_left", "inner_right", "outer_left", "outer_right"}
)
_VALID_PATTERNS = frozenset(
    {"band", "diamond_lattice", "chevron", "blind_arcade", "fret", "inlay"}
)

_DEFAULT_INLAY_MASK: tuple[str, ...] = (
    "#.#.",
    ".+.+",
    "#.#.",
    ".+.+",
)


@dataclass(frozen=True, slots=True)
class MicroOpResult:
    """基本装飾マイクロ操作の実行結果サマリ。

    ``locked_stair_positions`` には彫刻対象として配置した階段座標のみを格納し、
    フェンス・壁・非彫刻ブロックは含めない。
    """

    source_id: str
    placed_cells: tuple[Vec3, ...]
    carved_cells: tuple[Vec3, ...] = ()
    locked_stair_positions: frozenset[Vec3] = frozenset()
    skipped_clearance_cells: tuple[Vec3, ...] = ()


@dataclass(frozen=True, slots=True)
class ProfileElement:
    """``profile_sweep`` で掃引する断面リストの 1 セル要素。"""

    dv: int
    dw: int
    block_shape: str | BlockState = "full"
    facing_mode: str = "inward"
    role: str = "trim"


@dataclass(frozen=True, slots=True)
class SculptCell:
    """``stair_sculpt`` の局所相対格子 ``(du, dv, dw)`` 上の 1 セル指定。"""

    du: int
    dv: int
    dw: int
    kind: str = "stairs"
    role: str = "trim"
    facing: str = "north"
    half: str = "bottom"
    shape: str = "straight"
    slab_type: str = "bottom"
    open: bool = False
    block: BlockState | str | None = None
    lock_stair: bool = True


def compose_micro_op_results(
    *results: MicroOpResult,
    source_id: str = "micro_op.composed",
) -> MicroOpResult:
    """複数の ``MicroOpResult`` を決定論的に統合する。"""
    placed: list[Vec3] = []
    placed_seen: set[Vec3] = set()
    carved: list[Vec3] = []
    carved_seen: set[Vec3] = set()
    skipped: list[Vec3] = []
    skipped_seen: set[Vec3] = set()
    locked: set[Vec3] = set()

    for res in results:
        overwritten = (set(res.placed_cells) | set(res.carved_cells)) - res.locked_stair_positions
        locked.difference_update(overwritten)
        for pos in res.placed_cells:
            if pos not in placed_seen:
                placed_seen.add(pos)
                placed.append(pos)
        for pos in res.carved_cells:
            if pos not in carved_seen:
                carved_seen.add(pos)
                carved.append(pos)
        for pos in res.skipped_clearance_cells:
            if pos not in skipped_seen:
                skipped_seen.add(pos)
                skipped.append(pos)
        locked.update(res.locked_stair_positions)

    return MicroOpResult(
        source_id=source_id,
        placed_cells=tuple(placed),
        carved_cells=tuple(carved),
        locked_stair_positions=frozenset(locked),
        skipped_clearance_cells=tuple(skipped),
    )


def mirror_local_frame(frame: LocalFrame, span_u: int) -> LocalFrame:
    """``LocalFrame`` の ``u`` 軸区間 ``[0, span_u - 1]`` を左右鏡映した新フレームを返す。

    ``Transform.mirror("x", 0).then(frame.state_transform)`` を用いることで、
    4 方位すべてで階段の ``facing`` および ``outer_left``/``outer_right``・
    ``inner_left``/``inner_right`` の左右反転を決定論的に追従させる。
    """
    if span_u < 1:
        raise WorldForgeError(f"span_u は 1 以上が必要です: {span_u}")
    mirrored_origin = frame.to_world(span_u - 1, 0, 0)
    mirrored_u = Vec3(-frame.u_axis.x, -frame.u_axis.y, -frame.u_axis.z)
    mirrored_tf = Transform.mirror("x", 0).then(frame.state_transform)
    return LocalFrame(
        host=frame.host,
        origin=mirrored_origin,
        u_axis=mirrored_u,
        v_axis=frame.v_axis,
        w_axis=frame.w_axis,
        state_transform=mirrored_tf,
    )


def _extract_clearance_boxes(
    clearances: Sequence[ClearanceReservation | AABB],
) -> tuple[AABB, ...]:
    boxes: list[AABB] = []
    for item in clearances:
        if isinstance(item, AABB):
            boxes.append(item)
        else:
            boxes.append(item.bounds)
    return tuple(boxes)


def _in_clearances(pos: Vec3, clearance_boxes: tuple[AABB, ...]) -> bool:
    return any(box.contains(pos) for box in clearance_boxes)


def _effective_roles(roles: Mapping[str, str] | None) -> dict[str, str]:
    merged = dict(_DEFAULT_ROLES)
    if roles:
        merged.update(roles)
    return merged


def _resolve_base_block(
    roles: Mapping[str, str],
    role_or_block: str,
    fallback: str = "minecraft:stone_bricks",
) -> BlockState:
    if ":" in role_or_block:
        return BlockState.parse(role_or_block)
    return resolve_role_block(roles, role_or_block, fallback)


def _resolve_shaped_block(
    roles: Mapping[str, str],
    role_or_block: str,
    block_shape: str | BlockState,
    *,
    facing: str | None = None,
    stair_shape: str = "straight",
) -> tuple[BlockState, bool]:
    """ロールと形状指定から基準座標系（south ホスト基準）の ``BlockState`` と階段フラグを返す。"""
    if isinstance(block_shape, BlockState):
        return block_shape, block_shape.id.endswith("_stairs")

    base = _resolve_base_block(roles, role_or_block)
    if block_shape == "full":
        return base, base.id.endswith("_stairs")

    if block_shape in ("stairs_bottom", "stairs_top"):
        stair_id = (
            base.id
            if base.id.endswith("_stairs")
            else _derive_variant_id(base.id, "stairs", "minecraft:stone_brick_stairs")
        )
        half = "bottom" if block_shape == "stairs_bottom" else "top"
        st = (
            BlockState.of(stair_id)
            .with_property("facing", facing or "north")
            .with_property("half", half)
            .with_property("shape", stair_shape)
        )
        return st, True

    if block_shape in ("slab_bottom", "slab_top", "slab_double"):
        slab_id = (
            base.id
            if base.id.endswith("_slab")
            else _derive_variant_id(base.id, "slab", "minecraft:stone_brick_slab")
        )
        slab_type = block_shape.split("_", 1)[1]
        return BlockState.of(slab_id, type=slab_type), False

    if block_shape == "wall":
        wall_id = (
            base.id
            if base.id.endswith("_wall")
            else _derive_variant_id(base.id, "wall", "minecraft:stone_brick_wall")
        )
        return BlockState.of(wall_id), False

    if block_shape == "fence":
        fence_id = (
            base.id
            if base.id.endswith("_fence")
            else _derive_variant_id(base.id, "fence", "minecraft:oak_fence")
        )
        return BlockState.of(fence_id), False

    if block_shape in ("trapdoor_bottom", "trapdoor_top", "trapdoor_open"):
        td_id = (
            base.id
            if base.id.endswith("_trapdoor")
            else _derive_variant_id(base.id, "trapdoor", "minecraft:spruce_trapdoor")
        )
        is_open = block_shape == "trapdoor_open"
        half = "top" if block_shape == "trapdoor_top" else "bottom"
        return (
            BlockState.of(
                td_id,
                facing=facing or "south",
                half=half,
                open="true" if is_open else "false",
            ),
            False,
        )

    raise WorldForgeError(f"未対応の block_shape です: {block_shape!r}")


def _resolve_frame_normal(frame: LocalFrame) -> str:
    normal = _vec_to_direction(frame.w_axis)
    if normal not in HORIZONTAL:
        raise WorldForgeError(
            f"壁面操作には水平法線 LocalFrame が必要です: w_axis={frame.w_axis}"
        )
    return normal


def _relief_origin_for_frame(
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    width: int,
) -> Vec3:
    """``generate_depth_relief`` の標準 ``u = v × w`` 座標系へ合わせた起点を返す。"""
    std_u = _cross(Vec3(0, 1, 0), frame.w_axis)
    if frame.u_axis == std_u:
        return frame.to_world(u0, v0, w0)
    if frame.u_axis == Vec3(-std_u.x, -std_u.y, -std_u.z):
        return frame.to_world(u0 + width - 1, v0, w0)
    raise WorldForgeError(
        f"LocalFrame の u_axis が壁面直交軸と一致しません: u={frame.u_axis}, w={frame.w_axis}"
    )


# ---------------------------------------------------------------------------
# 1. relief_recess（統一凹凸・段差・陰影溝）
# ---------------------------------------------------------------------------


class _ClearanceGuardedVolume:
    """``generate_depth_relief`` 実行時に予約クリアランス領域への書込み・削孔を事前遮断するプロキシ。"""

    def __init__(self, inner: Volume, clearance_boxes: tuple[AABB, ...]) -> None:
        self._inner = inner
        self._clearance_boxes = clearance_boxes
        self.skipped: list[Vec3] = []
        self._skipped_seen: set[Vec3] = set()

    def get(self, pos: Vec3) -> BlockState | None:
        return self._inner.get(pos)

    def set(
        self,
        pos: Vec3,
        state: BlockState,
        *args: object,
        **kwargs: object,
    ) -> None:
        if _in_clearances(pos, self._clearance_boxes):
            if pos not in self._skipped_seen:
                self._skipped_seen.add(pos)
                self.skipped.append(pos)
            return
        self._inner.set(pos, state, *args, **kwargs)  # type: ignore[arg-type]


def relief_recess(
    volume: Volume,
    frame: LocalFrame,
    *,
    u0: int = 0,
    v0: int = 0,
    w0: int = 0,
    width: int,
    height: int,
    depth: int = -1,
    mode: str = "relief",
    groove_style: str = "auto",
    groove_axis: str = "vertical",
    block: BlockState | str = "minecraft:stone_bricks",
    groove_block: BlockState | str | None = None,
    backing_block: BlockState | str | None = None,
    stepped: bool = True,
    auto_backing: bool = True,
    clearances: Sequence[ClearanceReservation | AABB] = (),
    source_id: str = "micro_op.relief_recess",
) -> MicroOpResult:
    """張り出し・多段彫込み・0.5 マス陰影溝を一本化して生成する。

    段階 1 の ``primitives.generate_depth_relief``（非フルブロック背面を含む自動気密裏打ち）を
    共用し、予約クリアランス AABB と重なる座標は削孔・裏打ち・配置のすべてで事前除外する。
    ``mode="shadow_groove"`` では:
    - ``groove_axis="vertical"``: 全段で外向き法線面が連続開口する埋め込み塀フルーティングを形成。
    - ``groove_axis="horizontal"``: 背合わせ階段（または塀）による連続水平 0.5 マス陰影溝を形成し、
      配置した階段座標を ``locked_stair_positions`` として返却する。
    """
    if width < 1:
        raise WorldForgeError(f"width は 1 以上が必要です: {width}")
    if height < 1:
        raise WorldForgeError(f"height は 1 以上が必要です: {height}")
    if mode not in _VALID_RELIEF_MODES:
        raise WorldForgeError(
            f"mode は {sorted(_VALID_RELIEF_MODES)} のいずれかが必要です: {mode!r}"
        )

    normal = _resolve_frame_normal(frame)
    clearance_boxes = _extract_clearance_boxes(clearances)
    base_state = _to_block_state(block)
    back_state = _to_block_state(backing_block) if backing_block is not None else base_state
    relief_origin = _relief_origin_for_frame(frame, u0, v0, w0, width)

    guarded: _ClearanceGuardedVolume | None = (
        _ClearanceGuardedVolume(volume, clearance_boxes) if clearance_boxes else None
    )
    target_vol: Volume = guarded if guarded is not None else volume  # type: ignore[assignment]

    if mode in ("relief", "stepped_recess"):
        eff_depth = -abs(depth) if mode == "stepped_recess" else depth
        if eff_depth == 0:
            raise WorldForgeError("depth は 0 以外が必要です")
        eff_stepped = True if mode == "stepped_recess" else stepped

        prim_res = generate_depth_relief(
            target_vol,
            origin=relief_origin,
            width=width,
            height=height,
            depth=eff_depth,
            normal=normal,
            block=base_state,
            stepped=eff_stepped,
            auto_backing=auto_backing,
            backing_block=back_state,
            source_id=source_id,
        )
        placed = tuple(
            p for p in prim_res.placed_cells if not _in_clearances(p, clearance_boxes)
        )
        carved = tuple(
            p for p in prim_res.carved_cells if not _in_clearances(p, clearance_boxes)
        )
        return MicroOpResult(
            source_id=source_id,
            placed_cells=placed,
            carved_cells=carved,
            locked_stair_positions=frozenset(),
            skipped_clearance_cells=tuple(guarded.skipped) if guarded is not None else (),
        )

    # mode == "shadow_groove": 0.5 マス陰影溝（縦連通フルーティング / 水平背合わせ階段・塀）
    if groove_style not in _VALID_GROOVE_STYLES:
        raise WorldForgeError(
            f"groove_style は {sorted(_VALID_GROOVE_STYLES)} のいずれかが必要です: {groove_style!r}"
        )
    if groove_axis not in _VALID_GROOVE_AXES:
        raise WorldForgeError(
            f"groove_axis は {sorted(_VALID_GROOVE_AXES)} のいずれかが必要です: {groove_axis!r}"
        )

    # 1. 段階 1 generate_depth_relief を共用して 1 マス彫込み＋自動気密裏打ちを確保（クリアランス事前遮断）
    backing_res = generate_depth_relief(
        target_vol,
        origin=relief_origin,
        width=width,
        height=height,
        depth=-1,
        normal=normal,
        block=base_state,
        stepped=False,
        auto_backing=auto_backing,
        backing_block=back_state,
        source_id=source_id,
    )

    placed_cells: list[Vec3] = [
        p for p in backing_res.placed_cells if not _in_clearances(p, clearance_boxes)
    ]
    carved_cells: tuple[Vec3, ...] = tuple(
        p for p in backing_res.carved_cells if not _in_clearances(p, clearance_boxes)
    )
    skipped_cells: list[Vec3] = list(guarded.skipped) if guarded is not None else []
    skipped_seen: set[Vec3] = set(skipped_cells)
    locked_stairs: set[Vec3] = set()

    # 縦溝は階段の half=bottom/top による段差閉塞を避けるため常に鉛直連続な塀フルーティングを用いる
    effective_style = (
        "wall"
        if groove_axis == "vertical" or groove_style == "wall"
        else "stairs"
    )

    if effective_style == "wall":
        wall_state = (
            _to_block_state(groove_block)
            if groove_block is not None and not _to_block_state(groove_block).id.endswith("_stairs")
            else BlockState.of(
                _derive_variant_id(base_state.id, "wall", "minecraft:stone_brick_wall")
            )
        )
        for dv in range(height):
            for du in range(width):
                pos = frame.to_world(u0 + du, v0 + dv, w0)
                if _in_clearances(pos, clearance_boxes):
                    if pos not in skipped_seen:
                        skipped_seen.add(pos)
                        skipped_cells.append(pos)
                    continue
                volume.set(pos, wall_state, source_id=source_id)
                placed_cells.append(pos)
        return MicroOpResult(
            source_id=source_id,
            placed_cells=tuple(placed_cells),
            carved_cells=carved_cells,
            locked_stair_positions=frozenset(),
            skipped_clearance_cells=tuple(skipped_cells),
        )

    # horizontal + stairs: 背合わせ階段による連続水平 0.5 マス陰影溝
    stair_base = (
        _to_block_state(groove_block)
        if groove_block is not None
        else BlockState.of(
            _derive_variant_id(base_state.id, "stairs", "minecraft:stone_brick_stairs")
        )
    )
    for dv in range(height):
        half = "bottom" if (height == 1 or dv < height // 2) else "top"
        canonical = (
            stair_base.with_property("facing", "north")
            .with_property("half", half)
            .with_property("shape", "straight")
        )
        world_state = frame.transform_state(canonical)
        for du in range(width):
            pos = frame.to_world(u0 + du, v0 + dv, w0)
            if _in_clearances(pos, clearance_boxes):
                if pos not in skipped_seen:
                    skipped_seen.add(pos)
                    skipped_cells.append(pos)
                continue
            volume.set(pos, world_state, source_id=source_id)
            placed_cells.append(pos)
            if world_state.id.endswith("_stairs"):
                locked_stairs.add(pos)

    return MicroOpResult(
        source_id=source_id,
        placed_cells=tuple(placed_cells),
        carved_cells=carved_cells,
        locked_stair_positions=frozenset(locked_stairs),
        skipped_clearance_cells=tuple(skipped_cells),
    )


# ---------------------------------------------------------------------------
# 2. profile_sweep（断面スイープ・縁取り・多段柱頭骨格）
# ---------------------------------------------------------------------------


def _parse_profile_elements(
    profile: Sequence[ProfileElement | tuple[int, int, str | BlockState, str, str]],
) -> tuple[ProfileElement, ...]:
    if not profile:
        raise WorldForgeError("profile は 1 要素以上が必要です")
    parsed: list[ProfileElement] = []
    for item in profile:
        if isinstance(item, ProfileElement):
            elem = item
        elif len(item) == 5:
            dv, dw, block_shape, facing_mode, role = item
            elem = ProfileElement(
                dv=int(dv),
                dw=int(dw),
                block_shape=block_shape,
                facing_mode=str(facing_mode),
                role=str(role),
            )
        else:
            raise WorldForgeError(
                f"profile 要素は ProfileElement または 5 要素タプルが必要です: {item!r}"
            )
        if elem.facing_mode not in _VALID_FACING_MODES:
            raise WorldForgeError(
                f"facing_mode は {sorted(_VALID_FACING_MODES)} のいずれかが必要です: {elem.facing_mode!r}"
            )
        parsed.append(elem)
    return tuple(parsed)


def _line_canonical_facing(facing_mode: str) -> str:
    if facing_mode == "inward":
        return "north"
    if facing_mode == "outward":
        return "south"
    if facing_mode == "along":
        return "east"
    if facing_mode == "against":
        return "west"
    return "north"


# 柱周囲閉ループ（canonical south frame: u=+X=east, w=+Z=south）の 4 角マイター解決表
# (corner_kind, facing_mode) -> (facing, shape)
# corner_kind: "front_right" (+u, +w = SE), "front_left" (-u, +w = SW),
#              "back_right" (+u, -w = NE), "back_left" (-u, -w = NW)
_COLUMN_CORNER_MITER: dict[tuple[str, str], tuple[str, str]] = {
    ("front_right", "inward"): ("north", "outer_left"),
    ("front_left", "inward"): ("north", "outer_right"),
    ("back_right", "inward"): ("south", "outer_right"),
    ("back_left", "inward"): ("south", "outer_left"),
    ("front_right", "outward"): ("south", "inner_left"),
    ("front_left", "outward"): ("south", "inner_right"),
    ("back_right", "outward"): ("north", "inner_right"),
    ("back_left", "outward"): ("north", "inner_left"),
}

_COLUMN_EDGE_FACING: dict[tuple[str, str], str] = {
    ("front", "inward"): "north",
    ("back", "inward"): "south",
    ("right", "inward"): "west",
    ("left", "inward"): "east",
    ("front", "outward"): "south",
    ("back", "outward"): "north",
    ("right", "outward"): "east",
    ("left", "outward"): "west",
}


def profile_sweep(
    volume: Volume,
    frame: LocalFrame,
    profile: Sequence[ProfileElement | tuple[int, int, str | BlockState, str, str]],
    *,
    path_kind: str = "line",
    u0: int = 0,
    v0: int = 0,
    w0: int = 0,
    width: int = 1,
    height: int = 1,
    depth: int | None = None,
    roles: Mapping[str, str] | None = None,
    clearances: Sequence[ClearanceReservation | AABB] = (),
    lock_stairs: bool = True,
    source_id: str = "micro_op.profile_sweep",
) -> MicroOpResult:
    """断面リストを線分・矩形開口枠・柱周囲閉ループに沿ってスイープする。

    - ``path_kind="line"``: ``u in [u0, u0 + width - 1]`` に沿って ``(dv, dw)`` 断面を掃引。
    - ``path_kind="rect_frame"``: 開口矩形 ``[u0..u0+width-1] × [v0..v0+height-1]`` の外周リング
      （``r = dv + 1``）へ断面を掃引し、3 段奥行き窓額縁等の縁取りを構成。
    - ``path_kind="column_loop"``: 柱コア ``width × depth`` の周囲水平閉ループ（半径 ``r = dw``、
      高さ ``v0 + dv``）へ断面を掃引し、4 角のマイター階段（``outer_*`` / ``inner_*``）を
      ``Transform.apply_state`` 経由で 4 方位・左右鏡映に対し決定論的に解決。
    """
    if path_kind not in _VALID_SWEEP_PATHS:
        raise WorldForgeError(
            f"path_kind は {sorted(_VALID_SWEEP_PATHS)} のいずれかが必要です: {path_kind!r}"
        )
    if width < 1:
        raise WorldForgeError(f"width は 1 以上が必要です: {width}")
    if height < 1:
        raise WorldForgeError(f"height は 1 以上が必要です: {height}")

    elems = _parse_profile_elements(profile)
    eff_roles = _effective_roles(roles)
    clearance_boxes = _extract_clearance_boxes(clearances)

    placed_map: dict[Vec3, BlockState] = {}
    locked_stairs: set[Vec3] = set()
    skipped: list[Vec3] = []

    def _put_local(u: int, v: int, w: int, canonical_state: BlockState, is_stair: bool) -> None:
        pos = frame.to_world(u, v, w)
        if _in_clearances(pos, clearance_boxes):
            skipped.append(pos)
            return
        world_state = frame.transform_state(canonical_state)
        placed_map[pos] = world_state
        if is_stair and lock_stairs:
            locked_stairs.add(pos)
        elif pos in locked_stairs and not is_stair:
            locked_stairs.discard(pos)

    if path_kind == "line":
        for elem in elems:
            facing = _line_canonical_facing(elem.facing_mode)
            canonical, is_stair = _resolve_shaped_block(
                eff_roles, elem.role, elem.block_shape, facing=facing, stair_shape="straight"
            )
            for du in range(width):
                _put_local(u0 + du, v0 + elem.dv, w0 + elem.dw, canonical, is_stair)

    elif path_kind == "rect_frame":
        for elem in elems:
            if elem.dv < 0:
                raise WorldForgeError(
                    f"rect_frame の dv（外周リング段数）は 0 以上が必要です: {elem.dv}"
                )
            ring = elem.dv + 1
            u_left = u0 - ring
            u_right = u0 + width - 1 + ring
            v_bot = v0 - ring
            v_top = v0 + height - 1 + ring
            w_pos = w0 + elem.dw

            # 上下辺（鴨居・窓台）
            for u in range(u_left + 1, u_right):
                # 下辺 (窓台)
                bot_shape = elem.block_shape
                if elem.block_shape == "stairs_frame":
                    bot_shape = "stairs_bottom"
                bot_facing = _line_canonical_facing(elem.facing_mode)
                st_b, is_sb = _resolve_shaped_block(
                    eff_roles, elem.role, bot_shape, facing=bot_facing, stair_shape="straight"
                )
                _put_local(u, v_bot, w_pos, st_b, is_sb)

                # 上辺 (鴨居)
                top_shape = elem.block_shape
                if elem.block_shape == "stairs_frame":
                    top_shape = "stairs_top"
                st_t, is_st = _resolve_shaped_block(
                    eff_roles, elem.role, top_shape, facing=bot_facing, stair_shape="straight"
                )
                _put_local(u, v_top, w_pos, st_t, is_st)

            # 左右辺（縦枠）
            for v in range(v_bot + 1, v_top):
                left_facing = "west" if elem.facing_mode == "opening" else _line_canonical_facing(elem.facing_mode)
                right_facing = "east" if elem.facing_mode == "opening" else _line_canonical_facing(elem.facing_mode)
                side_shape = "stairs_bottom" if elem.block_shape == "stairs_frame" else elem.block_shape

                st_l, is_sl = _resolve_shaped_block(
                    eff_roles, elem.role, side_shape, facing=left_facing, stair_shape="straight"
                )
                _put_local(u_left, v, w_pos, st_l, is_sl)

                st_r, is_sr = _resolve_shaped_block(
                    eff_roles, elem.role, side_shape, facing=right_facing, stair_shape="straight"
                )
                _put_local(u_right, v, w_pos, st_r, is_sr)

            # 4 角（マイター階段またはコーナーブロック）
            corner_specs = (
                (u_left, v_bot, "stairs_bottom", "north", "outer_right"),
                (u_right, v_bot, "stairs_bottom", "north", "outer_left"),
                (u_left, v_top, "stairs_top", "north", "outer_right"),
                (u_right, v_top, "stairs_top", "north", "outer_left"),
            )
            for cu, cv, default_cshape, c_facing, c_miter in corner_specs:
                if elem.block_shape in ("stairs_bottom", "stairs_top", "stairs_frame"):
                    eff_cshape = default_cshape if elem.block_shape == "stairs_frame" else elem.block_shape
                    if elem.facing_mode == "outward":
                        eff_facing = "south"
                        eff_miter = "inner_right" if cu == u_left else "inner_left"
                    else:
                        eff_facing = c_facing
                        eff_miter = c_miter
                    st_c, is_sc = _resolve_shaped_block(
                        eff_roles, elem.role, eff_cshape, facing=eff_facing, stair_shape=eff_miter
                    )
                else:
                    st_c, is_sc = _resolve_shaped_block(
                        eff_roles, elem.role, elem.block_shape, facing="north", stair_shape="straight"
                    )
                _put_local(cu, cv, w_pos, st_c, is_sc)

    else:
        # path_kind == "column_loop"
        col_depth = width if depth is None else depth
        if col_depth < 1:
            raise WorldForgeError(f"depth は 1 以上が必要です: {col_depth}")
        u_min = u0
        u_max = u0 + width - 1
        w_max = w0
        w_min = w0 - col_depth + 1

        for elem in elems:
            if elem.dw < 0:
                raise WorldForgeError(
                    f"column_loop の dw（半径リング段数）は 0 以上が必要です: {elem.dw}"
                )
            r = elem.dw
            v_pos = v0 + elem.dv
            mode_key = "outward" if elem.facing_mode == "outward" else "inward"

            if r == 0:
                # コア境界そのものへの充填
                st0, is_s0 = _resolve_shaped_block(
                    eff_roles, elem.role, elem.block_shape, facing="north", stair_shape="straight"
                )
                for u in range(u_min, u_max + 1):
                    for w in range(w_min, w_max + 1):
                        _put_local(u, v_pos, w, st0, is_s0)
                continue

            ru_min, ru_max = u_min - r, u_max + r
            rw_min, rw_max = w_min - r, w_max + r

            # 4 辺（コーナー除く）
            for u in range(ru_min + 1, ru_max):
                f_front = _COLUMN_EDGE_FACING[("front", mode_key)]
                st_f, is_sf = _resolve_shaped_block(
                    eff_roles, elem.role, elem.block_shape, facing=f_front, stair_shape="straight"
                )
                _put_local(u, v_pos, rw_max, st_f, is_sf)

                f_back = _COLUMN_EDGE_FACING[("back", mode_key)]
                st_b, is_sb = _resolve_shaped_block(
                    eff_roles, elem.role, elem.block_shape, facing=f_back, stair_shape="straight"
                )
                _put_local(u, v_pos, rw_min, st_b, is_sb)

            for w in range(rw_min + 1, rw_max):
                f_right = _COLUMN_EDGE_FACING[("right", mode_key)]
                st_r, is_sr = _resolve_shaped_block(
                    eff_roles, elem.role, elem.block_shape, facing=f_right, stair_shape="straight"
                )
                _put_local(ru_max, v_pos, w, st_r, is_sr)

                f_left = _COLUMN_EDGE_FACING[("left", mode_key)]
                st_l, is_sl = _resolve_shaped_block(
                    eff_roles, elem.role, elem.block_shape, facing=f_left, stair_shape="straight"
                )
                _put_local(ru_min, v_pos, w, st_l, is_sl)

            # 4 角（決定論的マイター階段解決 + Transform.apply_state）
            corners = (
                (ru_max, rw_max, "front_right"),
                (ru_min, rw_max, "front_left"),
                (ru_max, rw_min, "back_right"),
                (ru_min, rw_min, "back_left"),
            )
            for cu, cw, ckind in corners:
                c_facing, c_shape = _COLUMN_CORNER_MITER[(ckind, mode_key)]
                st_c, is_sc = _resolve_shaped_block(
                    eff_roles, elem.role, elem.block_shape, facing=c_facing, stair_shape=c_shape
                )
                _put_local(cu, v_pos, cw, st_c, is_sc)

    ordered = tuple(sorted(placed_map.keys(), key=lambda p: (p.y, p.z, p.x)))
    for pos in ordered:
        volume.set(pos, placed_map[pos], source_id=source_id)

    return MicroOpResult(
        source_id=source_id,
        placed_cells=ordered,
        carved_cells=(),
        locked_stair_positions=frozenset(locked_stairs),
        skipped_clearance_cells=tuple(skipped),
    )


# ---------------------------------------------------------------------------
# 3. stair_sculpt（保護付き複数階段・スラブ彫刻）
# ---------------------------------------------------------------------------


def stair_sculpt(
    volume: Volume,
    frame: LocalFrame,
    cells: Sequence[SculptCell],
    *,
    u0: int = 0,
    v0: int = 0,
    w0: int = 0,
    roles: Mapping[str, str] | None = None,
    clearances: Sequence[ClearanceReservation | AABB] = (),
    source_id: str = "micro_op.stair_sculpt",
) -> MicroOpResult:
    """局所相対格子 ``(du, dv, dw)`` 上で階段・スラブ・トラップドア・フェンスを組み合わせ彫刻する。

    配置した**彫刻対象階段座標のみ**を ``locked_stair_positions`` として返却し、
    フェンス・壁・スラブ・トラップドアの自動接続や後段処理は妨害しない。
    ``CellAttributes.reserved`` は一切使用しない。
    """
    if not cells:
        raise WorldForgeError("cells は 1 セル以上が必要です")

    eff_roles = _effective_roles(roles)
    clearance_boxes = _extract_clearance_boxes(clearances)

    placed_map: dict[Vec3, BlockState] = {}
    locked_stairs: set[Vec3] = set()
    skipped: list[Vec3] = []

    for cell in cells:
        if cell.kind not in _VALID_SCULPT_KINDS:
            raise WorldForgeError(
                f"SculptCell.kind は {sorted(_VALID_SCULPT_KINDS)} のいずれかが必要です: {cell.kind!r}"
            )

        pos = frame.to_world(u0 + cell.du, v0 + cell.dv, w0 + cell.dw)
        if _in_clearances(pos, clearance_boxes):
            skipped.append(pos)
            continue

        if cell.block is not None:
            base = _to_block_state(cell.block)
        else:
            base = _resolve_base_block(eff_roles, cell.role)

        if cell.kind == "stairs":
            if cell.facing not in HORIZONTAL:
                raise WorldForgeError(f"stairs の facing が不正です: {cell.facing!r}")
            if cell.half not in ("bottom", "top"):
                raise WorldForgeError(f"stairs の half が不正です: {cell.half!r}")
            if cell.shape not in _VALID_STAIR_SHAPES:
                raise WorldForgeError(f"stairs の shape が不正です: {cell.shape!r}")
            stair_id = (
                base.id
                if base.id.endswith("_stairs")
                else _derive_variant_id(base.id, "stairs", "minecraft:stone_brick_stairs")
            )
            canonical = (
                BlockState.of(stair_id)
                .with_property("facing", cell.facing)
                .with_property("half", cell.half)
                .with_property("shape", cell.shape)
            )
        elif cell.kind == "slab":
            if cell.slab_type not in ("bottom", "top", "double"):
                raise WorldForgeError(f"slab の slab_type が不正です: {cell.slab_type!r}")
            slab_id = (
                base.id
                if base.id.endswith("_slab")
                else _derive_variant_id(base.id, "slab", "minecraft:stone_brick_slab")
            )
            canonical = BlockState.of(slab_id, type=cell.slab_type)
        elif cell.kind == "trapdoor":
            if cell.facing not in HORIZONTAL:
                raise WorldForgeError(f"trapdoor の facing が不正です: {cell.facing!r}")
            if cell.half not in ("bottom", "top"):
                raise WorldForgeError(f"trapdoor の half が不正です: {cell.half!r}")
            td_id = (
                base.id
                if base.id.endswith("_trapdoor")
                else _derive_variant_id(base.id, "trapdoor", "minecraft:spruce_trapdoor")
            )
            canonical = BlockState.of(
                td_id,
                facing=cell.facing,
                half=cell.half,
                open="true" if cell.open else "false",
            )
        elif cell.kind == "fence":
            fence_id = (
                base.id
                if base.id.endswith("_fence")
                else _derive_variant_id(base.id, "fence", "minecraft:oak_fence")
            )
            canonical = BlockState.of(fence_id)
        elif cell.kind == "wall":
            wall_id = (
                base.id
                if base.id.endswith("_wall")
                else _derive_variant_id(base.id, "wall", "minecraft:stone_brick_wall")
            )
            canonical = BlockState.of(wall_id)
        else:
            canonical = base

        world_state = frame.transform_state(canonical)
        placed_map[pos] = world_state

        if cell.kind == "stairs" and cell.lock_stair and world_state.id.endswith("_stairs"):
            locked_stairs.add(pos)
        else:
            locked_stairs.discard(pos)

    ordered = tuple(sorted(placed_map.keys(), key=lambda p: (p.y, p.z, p.x)))
    for pos in ordered:
        volume.set(pos, placed_map[pos], source_id=source_id)

    return MicroOpResult(
        source_id=source_id,
        placed_cells=ordered,
        carved_cells=(),
        locked_stair_positions=frozenset(locked_stairs),
        skipped_clearance_cells=tuple(skipped),
    )


# ---------------------------------------------------------------------------
# 4. surface_pattern（壁面 2D 幾何学模様）
# ---------------------------------------------------------------------------


def _eval_surface_stencil(
    du: int,
    dv: int,
    width: int,
    height: int,
    *,
    pattern: str,
    period_u: int,
    period_v: int,
    inlay_mask: Sequence[str] | None,
) -> int:
    """2D 周期ステンシルを評価し、0=無配置, 1=primary_role, 2=secondary_role を返す。"""
    if pattern == "band":
        pv = max(2, period_v)
        if dv % pv == 0:
            return 1 if (du % max(2, period_u)) != 0 else 2
        return 0

    if pattern == "diamond_lattice":
        half = max(2, period_u // 2)
        span = half * 2
        lx = du % span
        ly = dv % span
        dist = abs(lx - half) + abs(ly - half)
        if dist == half:
            return 1
        if lx == half and ly == half:
            return 2
        return 0

    if pattern == "chevron":
        half = max(2, period_u // 2)
        wave = abs((du % (half * 2)) - half)
        pv = max(2, period_v)
        rem = (dv - wave) % pv
        if rem == 0:
            return 1
        if pv >= 4 and rem == pv // 2:
            return 2
        return 0

    if pattern == "blind_arcade":
        bay = max(3, period_u)
        lu = du % bay
        is_pier = lu == 0 or du == width - 1
        if dv == height - 1:
            return 1
        if is_pier:
            return 1
        if height >= 3 and dv == height - 2 and bay >= 4 and lu in (1, bay - 1):
            return 2
        return 0

    if pattern == "fret":
        pu = max(4, period_u)
        pv = max(3, period_v)
        lx = du % pu
        ly = dv % pv
        if ly == 0 or ly == pv - 1:
            return 1
        if lx == 0 and ly < pv - 1:
            return 1
        if lx == pu // 2 and ly > 0:
            return 2
        if ly == pv // 2 and 1 <= lx <= pu // 2:
            return 2
        return 0

    # pattern == "inlay"
    mask = inlay_mask if inlay_mask else _DEFAULT_INLAY_MASK
    mh = len(mask)
    mw = len(mask[0])
    ch = mask[dv % mh][du % mw]
    if ch == "#":
        return 1
    if ch == "+":
        return 2
    return 0


def surface_pattern(
    volume: Volume,
    frame: LocalFrame,
    *,
    u0: int = 0,
    v0: int = 0,
    w0: int = 0,
    width: int,
    height: int,
    pattern: str = "band",
    period_u: int = 4,
    period_v: int = 4,
    roles: Mapping[str, str] | None = None,
    primary_role: str = "accent",
    secondary_role: str = "secondary",
    inlay_mask: Sequence[str] | None = None,
    relief_w: int = 0,
    clearances: Sequence[ClearanceReservation | AABB] = (),
    source_id: str = "micro_op.surface_pattern",
) -> MicroOpResult:
    """壁面 ``(u, v)`` 領域へ 2D 周期幾何学模様を展開する。

    対応パターン: ``band``, ``diamond_lattice``, ``chevron``, ``blind_arcade``,
    ``fret``, ``inlay``（カスタム 2D マスクまたは装飾ロール象嵌）。
    渡された ``clearances`` の AABB と交差するセルは自動回避し、クリアランス侵害ゼロを保証する。
    """
    if width < 1:
        raise WorldForgeError(f"width は 1 以上が必要です: {width}")
    if height < 1:
        raise WorldForgeError(f"height は 1 以上が必要です: {height}")
    if pattern not in _VALID_PATTERNS:
        raise WorldForgeError(
            f"pattern は {sorted(_VALID_PATTERNS)} のいずれかが必要です: {pattern!r}"
        )
    if period_u < 1 or period_v < 1:
        raise WorldForgeError(
            f"period_u / period_v は 1 以上が必要です: ({period_u}, {period_v})"
        )
    if inlay_mask is not None:
        if not inlay_mask or any(len(row) == 0 for row in inlay_mask):
            raise WorldForgeError("inlay_mask は空でない矩形文字列列が必要です")
        row_len = len(inlay_mask[0])
        if any(len(row) != row_len for row in inlay_mask):
            raise WorldForgeError("inlay_mask の全行は同一幅である必要があります")

    eff_roles = _effective_roles(roles)
    primary_state = _resolve_base_block(eff_roles, primary_role, "minecraft:chiseled_stone_bricks")
    secondary_state = _resolve_base_block(eff_roles, secondary_role, "minecraft:polished_andesite")
    clearance_boxes = _extract_clearance_boxes(clearances)

    placed_cells: list[Vec3] = []
    skipped_cells: list[Vec3] = []

    for dv in range(height):
        for du in range(width):
            mark = _eval_surface_stencil(
                du,
                dv,
                width,
                height,
                pattern=pattern,
                period_u=period_u,
                period_v=period_v,
                inlay_mask=inlay_mask,
            )
            if mark == 0:
                continue
            pos = frame.to_world(u0 + du, v0 + dv, w0 + relief_w)
            if _in_clearances(pos, clearance_boxes):
                skipped_cells.append(pos)
                continue
            state = primary_state if mark == 1 else secondary_state
            world_state = frame.transform_state(state)
            volume.set(pos, world_state, source_id=source_id)
            placed_cells.append(pos)

    return MicroOpResult(
        source_id=source_id,
        placed_cells=tuple(placed_cells),
        carved_cells=(),
        locked_stair_positions=frozenset(),
        skipped_clearance_cells=tuple(skipped_cells),
    )
