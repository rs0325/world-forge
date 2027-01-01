"""対称・反復・再利用の 7 汎用 IR 操作および 7 生成方式を展開する純関数エンジン。

既存 ``worldforge.model.transform.Transform`` と ``LocalFrame`` を再利用して
ネスト変換を内側から外側へ一貫合成し、BlockState 変換外の生成引数
（``turn``・``hinge``・``clockwise``・``corner``・方位）や ``ClearanceReservation`` も
同一の変換パイプラインで整合変換する。
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from worldforge.ir.schema import (
    ClearanceReservation,
    LocalFrame,
    basic_decor_spec,
    basic_shape_args,
    basic_shape_spec,
    update_part_props,
    validate_basic_decor_props,
    validate_basic_shape_coordinates,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS, LEFT_RIGHT_SWAPS, Transform
from worldforge.model.vec import AABB, Vec3

DERIVED_ID_SEPARATOR = "@"
_DERIVED_ID_RE = re.compile(r"^[^@]+@[a-z]+\[[^\]]+\](?:/[a-z]+\[[^\]]+\])*$")

# 45° 対角などの非 90° セクタにそのまま配置できない 4 方位専用部品
CARDINAL_ONLY_PART_TYPES: frozenset[str] = frozenset(
    {
        "opening.framed_door",
        "opening.portico_entry",
        "opening.shuttered_window",
        "circulation.stairs",
    }
)

# 4 方位専用部品から対角代替部品へ切替時に除去する専用ロール
_CARDINAL_ONLY_ROLES: frozenset[str] = frozenset(
    {"door", "door_frame", "door_hood", "door_step", "portico_post", "shutter"}
)

_CARDINAL_HOST_ANGLE: dict[str, int] = {
    "east": 0,
    "south": 90,
    "west": 180,
    "north": 270,
}
_ANGLE_TO_CARDINAL: dict[int, str] = {v: k for k, v in _CARDINAL_HOST_ANGLE.items()}
_ROTATE_VALID_STEPS: frozenset[int] = frozenset({2, 4, 8})
_MIRROR_VALID_AXES: frozenset[str] = frozenset({"u", "x", "z"})
_RADIAL_VALID_FACING_MODES: frozenset[str] = frozenset({"outward", "inward"})
_SUPPORTED_OPS: frozenset[str] = frozenset(
    {"mirror", "rotate", "repeat", "radial", "instance", "variation", "override"}
)

# 既定壁面ホストに対する u 軸ベクトル（normalizer.make_wall_frame と同一規約: u = v x w）
_HOST_U_AXIS: dict[str, Vec3] = {
    "south": Vec3(1, 0, 0),
    "north": Vec3(-1, 0, 0),
    "east": Vec3(0, 0, -1),
    "west": Vec3(0, 0, 1),
}


@dataclass(frozen=True, slots=True)
class SymmetryDiagnostic:
    """展開・検証時の構造化診断情報。"""

    code: str
    message: str
    source_id: str | None = None
    slot_index: int | None = None
    details: dict[str, Any] = field(default_factory=dict)


class SymmetryValidationError(WorldForgeError, ValueError):
    """対称・反復展開時の明示的バリデーションエラー。"""

    def __init__(self, diagnostic: SymmetryDiagnostic) -> None:
        self.diagnostic = diagnostic
        super().__init__(f"[{diagnostic.code}] {diagnostic.message}")


@dataclass(frozen=True, slots=True)
class SymmetryContext:
    """展開時に参照するホスト既定中心・幅・LocalFrame などの不変コンテキスト。"""

    center_u: float = 0.0
    center_xz: tuple[float, float] = (0.0, 0.0)
    host_span_u: int | None = None
    default_seed: int = 0
    cardinal_only_types: frozenset[str] = CARDINAL_ONLY_PART_TYPES
    local_frame: LocalFrame | None = None
    part_roles: Mapping[str, str] = field(default_factory=dict)
    basic_shape_frame: LocalFrame | None = None


@dataclass(frozen=True, slots=True)
class SlotContext:
    """共通スロット解決パイプライン（variation / override）で参照するスロット文脈。"""

    index: int
    count: int
    op_tag: str
    slot_label: str
    side: str | None = None
    angle_deg: float = 0.0
    mirrored: bool = False


@dataclass(frozen=True, slots=True)
class ExpandedPart:
    """7 操作展開後の決定論的部品ノード。"""

    source_id: str
    parent_id: str
    part_type: str
    host: str | None
    u: int | None
    v: int | None
    w: int
    story_offset: int
    position: Vec3 | None
    size: tuple[int, int] | None
    roles: dict[str, str]
    props: dict[str, Any]
    transform: Transform
    mirrored: bool
    angle_deg: float
    quantization_error: float
    slot_index: int
    side: str | None
    clearances: tuple[ClearanceReservation, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    geometry_pose: tuple[float, float, float, float] | None = None
    decor_rotation: int = 0
    reference_id: str | None = None


@dataclass(frozen=True, slots=True)
class OctagonalVerification:
    """8 回回転対称の格子化後接続・対称・誤差検証結果。"""

    sector_count: int
    max_quantization_error: float
    is_connected: bool
    is_symmetric: bool
    grid_points: tuple[Vec3, ...]
    issues: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SymmetryExpandResult:
    """7 操作展開エンジンの純関数出力。"""

    parts: tuple[ExpandedPart, ...]
    clearances: tuple[ClearanceReservation, ...]
    diagnostics: tuple[SymmetryDiagnostic, ...] = ()
    omitted_ids: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# 派生 ID 規約（normalizer._TRAILING_SEQ_RE = r"_(\d+)$" と絶対に衝突しない形式）
# ---------------------------------------------------------------------------


def make_derived_source_id(parent_id: str, op_tag: str, slot: str | int) -> str:
    """決定論的なネスト派生 sourceId を生成する（例: ``win_1@rep[2]/mir[1]``）。"""
    segment = f"{op_tag}[{slot}]"
    if DERIVED_ID_SEPARATOR in parent_id:
        return f"{parent_id}/{segment}"
    return f"{parent_id}{DERIVED_ID_SEPARATOR}{segment}"


def is_derived_source_id(source_id: str) -> bool:
    """``source_id`` が対称・反復展開による派生 ID であれば True を返す。"""
    return bool(_DERIVED_ID_RE.match(source_id))


def parent_source_id(source_id: str) -> str:
    """派生 ID から親の基底 sourceId を抽出する。非派生 ID はそのまま返す。"""
    if not is_derived_source_id(source_id):
        return source_id
    return source_id.split(DERIVED_ID_SEPARATOR, 1)[0]


def derived_slot_path(source_id: str) -> tuple[tuple[str, str], ...]:
    """派生 ID のネスト経路を ``((op_tag, slot), ...)`` として返す。"""
    if not is_derived_source_id(source_id):
        return ()
    tail = source_id.split(DERIVED_ID_SEPARATOR, 1)[1]
    result: list[tuple[str, str]] = []
    for seg in tail.split("/"):
        op_tag, rest = seg.split("[", 1)
        result.append((op_tag, rest[:-1]))
    return tuple(result)


# ---------------------------------------------------------------------------
# 変換・生成引数（turn / hinge 等）・BlockState・LocalFrame の統一適用
# ---------------------------------------------------------------------------


def _flip_left_right(value: Any) -> Any:
    if isinstance(value, str):
        return LEFT_RIGHT_SWAPS.get(value, value)
    return value


def transform_generation_props(
    props: Mapping[str, Any],
    transform: Transform,
) -> dict[str, Any]:
    """BlockState 変換外の生成引数（turn / hinge / clockwise / corner / 方位）を統一変換する。

    単回鏡映（``flips_horizontal_handedness=True``）で反転し、
    二重鏡映（``flips_horizontal_handedness=False``）で元に戻る。
    """
    out = dict(props)
    swap_lr = transform.flips_horizontal_handedness

    for lr_key in ("turn", "hinge", "corner"):
        if lr_key in out and swap_lr:
            out[lr_key] = _flip_left_right(out[lr_key])

    if "clockwise" in out and isinstance(out["clockwise"], bool) and swap_lr:
        out["clockwise"] = not out["clockwise"]

    for dir_key in ("direction", "facing"):
        val = out.get(dir_key)
        if isinstance(val, str) and val in DIRECTIONS:
            out[dir_key] = transform.apply_direction(val)

    return out


def transform_block_state(state: BlockState, transform: Transform) -> BlockState:
    """既存 ``Transform.apply_state`` 経由で BlockState の向き・左右プロパティを変換する。"""
    return transform.apply_state(state)


def _transform_basic_shape(
    kind: str,
    props: Mapping[str, Any],
    args: Mapping[str, Any],
    transform: Transform,
    east_angle: float,
) -> tuple[dict[str, Any], Vec3]:
    """相対座標と部品内の方向を変換し、鏡映後の配置原点の補正量を返す。"""
    out = dict(props)
    zero = Vec3(0, 0, 0)
    offset = zero
    reflected = transform.flips_horizontal_handedness
    linear = Transform(transform.rows, zero)
    section_frame = Transform.mirror("z", 0) if reflected else Transform.identity()

    def xz(point: Sequence[int]) -> list[int]:
        pos = linear.apply(Vec3(point[0], 0, point[1]))
        return [pos.x, pos.z]

    def block(value: str) -> str:
        state = BlockState.parse(value)
        if kind != "profile_extrusion":
            return str(linear.apply_state(state))
        if reflected and state.id.endswith("_stairs") and state.get("facing") is None:
            state = state.with_property("facing", "north")
        axis = state.get("axis")
        oriented = section_frame.apply_state(state)
        return str(oriented if axis is None else oriented.with_property("axis", linear.apply_axis(axis)))

    for key in ("normal", "facing", "cross_facing"):
        if key in args:
            out[key] = linear.apply_direction(args[key])
    if reflected and kind in ("arch", "pitched_plane", "depth_relief"):
        normal = args["facing"] if kind == "pitched_plane" else args["normal"]
        direction = DIRECTIONS[normal]
        lateral = Vec3(direction.z, 0, -direction.x)
        # 斜面の横方向はアーチ・凹凸の u 軸と逆向き。
        extent = -(args["width"] - 1) if kind == "pitched_plane" else (
            (args["span"] if kind == "arch" else args["width"]) - 1
        )
        offset = linear.apply(lateral * extent)

    for key in props:
        if key == "block" or key.endswith("_block"):
            out[key] = block(props[key])
    if "openings" in props:
        openings = []
        for opening in props["openings"]:
            item = dict(opening)
            if "cells" in item:
                item["cells"] = [xz(point) for point in item["cells"]]
            else:
                direction = item.pop("direction", None)
                angle = _CARDINAL_HOST_ANGLE[direction] if direction is not None else item["angle_deg"]
                moved = _normalize_angle_deg(east_angle + (-1 if reflected else 1) * (angle % 360.0))
                if direction is not None and _is_cardinal_angle(moved):
                    item["direction"] = _nearest_cardinal_direction(moved)
                else:
                    item["angle_deg"] = moved
            openings.append(item)
        out["openings"] = openings
    if "cutouts" in props:
        cutouts = []
        for cutout in props["cutouts"]:
            x, z = cutout["origin"]
            width, depth = cutout["size"]
            a, b = xz((x, z)), xz((x + width - 1, z + depth - 1))
            cutouts.append({
                "origin": [min(a[i], b[i]) for i in range(2)],
                "size": [abs(a[i] - b[i]) + 1 for i in range(2)],
            })
        out["cutouts"] = cutouts
    if kind == "profile_extrusion":
        out["path"] = [linear.apply(Vec3.from_seq(point)).to_list() for point in args["path"]]
        out["section"] = [
            {
                **cell, "s": -cell["s"] if reflected else cell["s"],
                **({"block": block(cell["block"])} if "block" in cell else {}),
            }
            for cell in args["section"]
        ]
    return out, offset


def transform_local_frame(frame: LocalFrame, transform: Transform) -> LocalFrame:
    """``LocalFrame`` の原点・基底軸・``state_transform`` を ``Transform`` で合成変換する。"""
    zero = transform.apply(Vec3(0, 0, 0))
    new_origin = transform.apply(frame.origin)
    new_u = transform.apply(frame.u_axis) - zero
    new_v = transform.apply(frame.v_axis) - zero
    new_w = transform.apply(frame.w_axis) - zero
    new_host = transform.apply_direction(frame.host) if frame.host in DIRECTIONS else frame.host
    return LocalFrame(
        host=new_host,
        origin=new_origin,
        u_axis=new_u,
        v_axis=new_v,
        w_axis=new_w,
        state_transform=frame.state_transform.then(transform),
    )


def _parse_clearances(raw_clearances: Sequence[Any], owner_id: str) -> tuple[ClearanceReservation, ...]:
    parsed: list[ClearanceReservation] = []
    for item in raw_clearances:
        if isinstance(item, ClearanceReservation):
            parsed.append(
                ClearanceReservation(owner_id=owner_id, kind=item.kind, bounds=item.bounds)
            )
        elif isinstance(item, Mapping):
            b = item["bounds"]
            parsed.append(
                ClearanceReservation(
                    owner_id=str(item.get("ownerId", owner_id)),
                    kind=str(item["kind"]),
                    bounds=AABB.of(Vec3.from_seq(b[0]), Vec3.from_seq(b[1])),
                )
            )
        else:
            raise SymmetryValidationError(
                SymmetryDiagnostic(
                    code="INVALID_CLEARANCE",
                    message=f"clearances 要素の形式が不正です: {type(item).__name__}",
                    source_id=owner_id,
                )
            )
    return tuple(parsed)


# ---------------------------------------------------------------------------
# 内部アフィン変換ステップ（内側から外側へ一貫適用し、最後に格子化）
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _TranslateStep:
    dx: float
    dy: float
    dz: float


@dataclass(frozen=True, slots=True)
class _LocalTranslateStep:
    du: int = 0
    dv: int = 0


@dataclass(frozen=True, slots=True)
class _MirrorStep:
    axis: str  # "u" | "x" | "z"
    at: float


@dataclass(frozen=True, slots=True)
class _RotateStep:
    angle_deg: float
    cx: float
    cz: float


@dataclass(frozen=True, slots=True)
class _RadialStep:
    cx: float
    cz: float
    radius: float
    angle_deg: float
    facing_mode: str
    group_key: tuple[Any, ...]
    slot_index: int
    allow_collision: bool


_TransformStep = _TranslateStep | _LocalTranslateStep | _MirrorStep | _RotateStep | _RadialStep


def _resolve_u_axis(host: str | None, context: SymmetryContext) -> tuple[Vec3, Vec3 | None]:
    """LocalFrame または host から局所 u 軸ベクトルと基準原点を解決する。"""
    if context.local_frame is not None:
        return context.local_frame.u_axis, context.local_frame.origin
    if host in _HOST_U_AXIS:
        return _HOST_U_AXIS[host], None
    return Vec3(1, 0, 0), None


def _u_axis_world_axis(u_axis: Vec3) -> tuple[str, int]:
    if u_axis.x != 0:
        return "x", (1 if u_axis.x > 0 else -1)
    if u_axis.z != 0:
        return "z", (1 if u_axis.z > 0 else -1)
    return "x", 1


def _mirror_world_plane(at_u: float, u_axis: Vec3, frame_origin: Vec3 | None) -> tuple[str, float]:
    """``mirror(axis="u", at=at_u)`` を LocalFrame に基づく実世界軸と鏡映面座標へ変換する。"""
    world_axis, sign = _u_axis_world_axis(u_axis)
    if frame_origin is not None:
        origin_coord = frame_origin.x if world_axis == "x" else frame_origin.z
        return world_axis, origin_coord + sign * at_u
    return world_axis, at_u


def _apply_point_step(
    pt: tuple[float, float, float],
    step: _TransformStep,
    *,
    u_axis: Vec3,
    frame_origin: Vec3 | None,
    v_axis: Vec3 = Vec3(0, 1, 0),
) -> tuple[float, float, float]:
    x, y, z = pt
    if isinstance(step, _TranslateStep):
        return (x + step.dx, y + step.dy, z + step.dz)
    if isinstance(step, _LocalTranslateStep):
        return (
            x + u_axis.x * step.du + v_axis.x * step.dv,
            y + v_axis.y * step.dv,
            z + u_axis.z * step.du + v_axis.z * step.dv,
        )
    if isinstance(step, _MirrorStep):
        if step.axis == "u":
            w_axis, w_at = _mirror_world_plane(step.at, u_axis, frame_origin)
        else:
            w_axis, w_at = step.axis, step.at
        if w_axis == "x":
            return (2.0 * w_at - x, y, z)
        return (x, y, 2.0 * w_at - z)
    if isinstance(step, _RotateStep):
        rad = math.radians(step.angle_deg)
        dx = x - step.cx
        dz = z - step.cz
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        return (step.cx + dx * cos_a - dz * sin_a, y, step.cz + dx * sin_a + dz * cos_a)
    # _RadialStep: 対象を放射点 (cx + r*cos, y, cz + r*sin) へ配置し、facingMode に応じて向きを回転
    rad = math.radians(step.angle_deg)
    rx = step.cx + step.radius * math.cos(rad)
    rz = step.cz + step.radius * math.sin(rad)
    facing_angle = step.angle_deg if step.facing_mode == "outward" else _normalize_angle_deg(step.angle_deg + 180.0)
    # 基準南向き (90°) からの回転差でローカル相対座標を回転してから放射先へ移動
    rot_rad = math.radians(_normalize_angle_deg(facing_angle - 90.0))
    cos_r = math.cos(rot_rad)
    sin_r = math.sin(rot_rad)
    return (rx + x * cos_r - z * sin_r, y, rz + x * sin_r + z * cos_r)


def _apply_direction_angle(angle_deg: float, step: _TransformStep, *, u_axis: Vec3) -> tuple[float, bool]:
    """方向角（east=0, south=90, west=180, north=270）へステップを適用し、(新角度, 鏡映発生) を返す。"""
    if isinstance(step, (_TranslateStep, _LocalTranslateStep)):
        return angle_deg, False
    if isinstance(step, _MirrorStep):
        w_axis = _u_axis_world_axis(u_axis)[0] if step.axis == "u" else step.axis
        if w_axis == "x":
            return _normalize_angle_deg(180.0 - angle_deg), True
        return _normalize_angle_deg(-angle_deg), True
    if isinstance(step, _RotateStep):
        return _normalize_angle_deg(angle_deg + step.angle_deg), False
    # _RadialStep
    facing_angle = step.angle_deg if step.facing_mode == "outward" else _normalize_angle_deg(step.angle_deg + 180.0)
    return _normalize_angle_deg(facing_angle), False


def _evaluate_chain(
    steps: Sequence[_TransformStep],
    *,
    u_axis: Vec3,
    frame_origin: Vec3 | None,
) -> tuple[Transform, float, bool]:
    """変換ステップ列（内側から外側へ）を評価し、(整数Transform, 累積回転角, 水平鏡映フラグ) を返す。"""
    tf = Transform.identity()
    total_angle = 0.0
    mirrored = False

    for step in steps:
        if isinstance(step, _TranslateStep):
            tf = tf.then(Transform.translation(Vec3(int(round(step.dx)), int(round(step.dy)), int(round(step.dz)))))
        elif isinstance(step, _LocalTranslateStep):
            tf = tf.then(Transform.translation(u_axis * step.du + Vec3(0, step.dv, 0)))
        elif isinstance(step, _MirrorStep):
            if step.axis == "u":
                w_axis, w_at = _mirror_world_plane(step.at, u_axis, frame_origin)
            else:
                w_axis, w_at = step.axis, step.at
            tf = tf.then(Transform.mirror(w_axis, w_at))
            mirrored = not mirrored
        elif isinstance(step, _RotateStep):
            total_angle = _normalize_angle_deg(total_angle + step.angle_deg)
            if _is_cardinal_angle(step.angle_deg):
                angle = _CARDINAL_HOST_ANGLE[_nearest_cardinal_direction(step.angle_deg)]
                tf = tf.then(
                    Transform.rotation(
                        angle,
                        Vec3(int(round(step.cx)), 0, int(round(step.cz))),
                    )
                )
        else:
            # _RadialStep
            total_angle = _normalize_angle_deg(step.angle_deg)
            facing_angle = (
                step.angle_deg
                if step.facing_mode == "outward"
                else _normalize_angle_deg(step.angle_deg + 180.0)
            )
            rad = math.radians(step.angle_deg)
            tx = int(round(step.cx + step.radius * math.cos(rad)))
            tz = int(round(step.cz + step.radius * math.sin(rad)))
            if _is_cardinal_angle(facing_angle):
                rot_deg = _CARDINAL_HOST_ANGLE[_nearest_cardinal_direction(facing_angle)] - 90
                tf = tf.then(Transform.rotation(rot_deg, Vec3(0, 0, 0)))
            tf = tf.then(Transform.translation(Vec3(tx, 0, tz)))

    return tf, total_angle, mirrored


def _transform_clearances_continuous(
    clearances: Sequence[ClearanceReservation],
    steps: Sequence[_TransformStep],
    owner_id: str,
    *,
    u_axis: Vec3,
    frame_origin: Vec3 | None,
    v_axis: Vec3 = Vec3(0, 1, 0),
    radial_origin: Vec3 | None = None,
) -> tuple[ClearanceReservation, ...]:
    """ClearanceReservation の AABB を連続変換ステップ列で変換し、最後に格子化する。"""
    result: list[ClearanceReservation] = []
    for c in clearances:
        corners = (
            (float(c.bounds.min.x), float(c.bounds.min.y), float(c.bounds.min.z)),
            (float(c.bounds.max.x), float(c.bounds.min.y), float(c.bounds.min.z)),
            (float(c.bounds.min.x), float(c.bounds.min.y), float(c.bounds.max.z)),
            (float(c.bounds.max.x), float(c.bounds.min.y), float(c.bounds.max.z)),
            (float(c.bounds.min.x), float(c.bounds.max.y), float(c.bounds.min.z)),
            (float(c.bounds.max.x), float(c.bounds.max.y), float(c.bounds.min.z)),
            (float(c.bounds.min.x), float(c.bounds.max.y), float(c.bounds.max.z)),
            (float(c.bounds.max.x), float(c.bounds.max.y), float(c.bounds.max.z)),
        )
        moved: list[Vec3] = []
        for pt in corners:
            cur = tuple(a - b for a, b in zip(pt, radial_origin)) if radial_origin is not None else pt
            for step in steps:
                cur = _apply_point_step(cur, step, u_axis=u_axis, frame_origin=frame_origin, v_axis=v_axis)
            moved.append(Vec3(int(round(cur[0])), int(round(cur[1])), int(round(cur[2]))))
        box = AABB.from_points(moved)
        assert box is not None
        result.append(ClearanceReservation(owner_id=owner_id, kind=c.kind, bounds=box))
    return tuple(result)


# ---------------------------------------------------------------------------
# 角度・45° 対角バリデーション
# ---------------------------------------------------------------------------


def _normalize_angle_deg(angle_deg: float) -> float:
    val = float(angle_deg) % 360.0
    if abs(val - 360.0) < 1e-9 or abs(val) < 1e-9:
        return 0.0
    return val


def _is_cardinal_angle(angle_deg: float) -> bool:
    rem = _normalize_angle_deg(angle_deg) % 90.0
    return rem < 1e-6 or abs(90.0 - rem) < 1e-6


def _nearest_cardinal_direction(angle_deg: float) -> str:
    norm = _normalize_angle_deg(angle_deg)
    snapped = (int(round(norm / 90.0)) * 90) % 360
    return _ANGLE_TO_CARDINAL[snapped]


def _is_cardinal_only_part(
    part_type: str,
    roles: Mapping[str, str],
    props: Mapping[str, Any],
    context: SymmetryContext,
) -> bool:
    if part_type in context.cardinal_only_types:
        return True
    if bool(props.get("cardinalOnly", props.get("cardinal_only", False))):
        return True
    door_role = roles.get("door")
    if isinstance(door_role, str) and door_role.endswith("_door"):
        return True
    return False


def _resolve_diagonal_part(
    node: Mapping[str, Any],
    *,
    effective_roles: Mapping[str, str],
    effective_props: Mapping[str, Any],
    source_id: str,
    angle_deg: float,
    slot_index: int,
    context: SymmetryContext,
    diagnostics: list[SymmetryDiagnostic],
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """非 90°（45° 対角等）セクタに対する 4 方位専用部品の厳密検証と明示フォールバック切替。"""
    roles_out = dict(effective_roles)
    props_out = dict(effective_props)
    if _is_cardinal_angle(angle_deg):
        return dict(node), roles_out, props_out

    part_type = str(node.get("type", ""))
    if not _is_cardinal_only_part(part_type, roles_out, props_out, context):
        return dict(node), roles_out, props_out

    fallback = node.get("diagonalFallback", node.get("diagonal_fallback"))
    if fallback is None:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="CARDINAL_ONLY_ON_DIAGONAL",
                message=(
                    f"4方位専用部品 {part_type!r} は非90度セクタ ({angle_deg:.1f}°) に配置できません。"
                    "明示的な diagonalFallback を指定してください。"
                ),
                source_id=source_id,
                slot_index=slot_index,
                details={"partType": part_type, "angleDeg": angle_deg},
            )
        )

    replaced = dict(node)
    # 4方位専用部品由来の不要ロール・フラグを除去
    for k in _CARDINAL_ONLY_ROLES:
        roles_out.pop(k, None)
    props_out.pop("cardinalOnly", None)
    props_out.pop("cardinal_only", None)

    if isinstance(fallback, str):
        if not fallback.strip():
            raise SymmetryValidationError(
                SymmetryDiagnostic(
                    code="INVALID_DIAGONAL_FALLBACK",
                    message="diagonalFallback に空の部品タイプは指定できません。",
                    source_id=source_id,
                    slot_index=slot_index,
                )
            )
        replaced["type"] = fallback
    elif isinstance(fallback, Mapping):
        if not fallback or not str(fallback.get("type", "")).strip():
            raise SymmetryValidationError(
                SymmetryDiagnostic(
                    code="INVALID_DIAGONAL_FALLBACK",
                    message="diagonalFallback には有効な代替部品 type の明示指定が必要です。",
                    source_id=source_id,
                    slot_index=slot_index,
                )
            )
        replaced["type"] = str(fallback["type"])
        if "roles" in fallback and isinstance(fallback["roles"], Mapping):
            roles_out.update({str(k): str(v) for k, v in fallback["roles"].items()})
        if "props" in fallback and isinstance(fallback["props"], Mapping):
            update_part_props(props_out, fallback["props"])
        if "size" in fallback:
            replaced["size"] = fallback["size"]
    else:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="INVALID_DIAGONAL_FALLBACK",
                message=f"diagonalFallback の形式が不正です: {type(fallback).__name__}",
                source_id=source_id,
                slot_index=slot_index,
            )
        )

    # 置換後の部品も 4 方位専用でないことを再検証
    new_type = str(replaced.get("type", ""))
    if _is_cardinal_only_part(new_type, roles_out, props_out, context):
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="INVALID_DIAGONAL_FALLBACK",
                message=(
                    f"diagonalFallback 先の部品 {new_type!r} も 4 方位専用部品のため "
                    f"非90度セクタ ({angle_deg:.1f}°) に配置できません。"
                ),
                source_id=source_id,
                slot_index=slot_index,
                details={"originalType": part_type, "fallbackType": new_type, "angleDeg": angle_deg},
            )
        )

    replaced["roles"] = roles_out
    replaced["props"] = props_out
    diagnostics.append(
        SymmetryDiagnostic(
            code="DIAGONAL_FALLBACK_APPLIED",
            message=(
                f"非90度セクタ ({angle_deg:.1f}°) のため {part_type!r} を "
                f"明示指定の {new_type!r} へ切替えました。"
            ),
            source_id=source_id,
            slot_index=slot_index,
            details={"originalType": part_type, "fallbackType": new_type, "angleDeg": angle_deg},
        )
    )
    return replaced, roles_out, props_out


# ---------------------------------------------------------------------------
# 共通スロット解決パイプライン（variation と override を一元処理）
# ---------------------------------------------------------------------------


def _deterministic_variant_index(seed: int, slot_index: int, key: str, count: int) -> int:
    digest = hashlib.blake2b(f"{seed}:{slot_index}:{key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % count


def _slot_matches_rule(rule: Mapping[str, Any], slot: SlotContext) -> bool:
    if "index" in rule:
        idx_spec = rule["index"]
        if isinstance(idx_spec, int):
            if slot.index != idx_spec:
                return False
        elif isinstance(idx_spec, Sequence) and not isinstance(idx_spec, (str, bytes)):
            if slot.index not in idx_spec:
                return False
        else:
            return False

    if "slot" in rule:
        slot_spec = rule["slot"]
        if isinstance(slot_spec, int):
            if slot.index != slot_spec:
                return False
        else:
            s_str = str(slot_spec)
            if s_str not in (slot.slot_label, f"{slot.op_tag}[{slot.slot_label}]", str(slot.index)):
                return False

    if "side" in rule:
        side_spec = rule["side"]
        if isinstance(side_spec, str):
            if slot.side != side_spec:
                return False
        elif isinstance(side_spec, Sequence) and not isinstance(side_spec, (str, bytes)):
            if slot.side not in side_spec:
                return False
        else:
            return False

    if "modulo" in rule:
        mod_spec = rule["modulo"]
        if isinstance(mod_spec, Mapping):
            divisor = int(mod_spec["divisor"])
            remainder = int(mod_spec.get("remainder", 0))
        elif isinstance(mod_spec, Sequence) and len(mod_spec) == 2:
            divisor, remainder = int(mod_spec[0]), int(mod_spec[1])
        else:
            raise SymmetryValidationError(
                SymmetryDiagnostic(
                    code="INVALID_MODULO_RULE",
                    message=f"modulo ルールの形式が不正です: {mod_spec!r}",
                    slot_index=slot.index,
                )
            )
        if divisor <= 0:
            raise SymmetryValidationError(
                SymmetryDiagnostic(
                    code="INVALID_MODULO_RULE",
                    message=f"modulo の divisor は 1 以上が必要です: {divisor}",
                    slot_index=slot.index,
                )
            )
        if slot.index % divisor != remainder % divisor:
            return False

    return True


def _apply_patch_to_node(
    node: Mapping[str, Any],
    patch: Mapping[str, Any],
    propagated_roles: dict[str, str],
    propagated_props: dict[str, Any],
    slot_meta: dict[str, Any],
) -> dict[str, Any]:
    """葉ノードまたは操作ノードへ roles / props / 装飾属性を非破壊適用し、子孫伝播用辞書も更新する。"""
    updated = dict(node)
    if "roles" in patch and isinstance(patch["roles"], Mapping):
        patch_roles = {str(k): str(v) for k, v in patch["roles"].items()}
        propagated_roles.update(patch_roles)
        merged_roles = dict(updated.get("roles", {})) if isinstance(updated.get("roles"), Mapping) else {}
        merged_roles.update(patch_roles)
        updated["roles"] = merged_roles
    if "props" in patch and isinstance(patch["props"], Mapping):
        update_part_props(propagated_props, patch["props"])
        merged_props = dict(updated.get("props", {})) if isinstance(updated.get("props"), Mapping) else {}
        update_part_props(merged_props, patch["props"])
        updated["props"] = merged_props
    for attr_key in ("decoration", "tags"):
        if attr_key in patch:
            updated[attr_key] = patch[attr_key]
            slot_meta[attr_key] = patch[attr_key]
    for struct_key in ("size", "host", "type"):
        if struct_key in patch:
            updated[struct_key] = patch[struct_key]
    return updated


def _apply_slot_pipeline(
    node: Mapping[str, Any],
    slot: SlotContext,
    *,
    variations: Sequence[Mapping[str, Any]] = (),
    overrides: Sequence[Mapping[str, Any]] = (),
    default_seed: int = 0,
    key_hint: str = "",
) -> tuple[dict[str, Any] | None, dict[str, str], dict[str, Any], dict[str, Any]]:
    """``variation`` と ``override`` を共通のスロット解決パイプラインで評価する。

    Returns:
        ``(resolved_node_or_none, propagated_roles, propagated_props, slot_meta)``。
        ``omit=True`` 時は ``None`` を返す。
    """
    current: dict[str, Any] = dict(node)
    propagated_roles: dict[str, str] = {}
    propagated_props: dict[str, Any] = {}
    slot_meta: dict[str, Any] = {}

    # 1. variation 適用（index / modulo / side / 決定論 seed）
    for rule in variations:
        if not _slot_matches_rule(rule, slot):
            continue
        variants = rule.get("variants")
        if isinstance(variants, Sequence) and not isinstance(variants, (str, bytes)) and variants:
            seed = int(rule.get("seed", default_seed))
            v_idx = _deterministic_variant_index(seed, slot.index, key_hint or slot.slot_label, len(variants))
            chosen = variants[v_idx]
            if isinstance(chosen, Mapping):
                current = _apply_patch_to_node(current, chosen, propagated_roles, propagated_props, slot_meta)
                slot_meta["variationIndex"] = v_idx
                slot_meta["variationSeed"] = seed
        else:
            current = _apply_patch_to_node(current, rule, propagated_roles, propagated_props, slot_meta)
            slot_meta["variationApplied"] = True

    # 2. override 適用（omit / replaceWith / 局所上書き）
    for rule in overrides:
        if not _slot_matches_rule(rule, slot):
            continue
        if bool(rule.get("omit", False)):
            return None, {}, {}, {"omitted": True, "slot": slot.slot_label}
        replace_with = rule.get("replaceWith", rule.get("replace_with"))
        if replace_with is not None:
            if not isinstance(replace_with, Mapping):
                raise SymmetryValidationError(
                    SymmetryDiagnostic(
                        code="INVALID_OVERRIDE_REPLACE",
                        message=f"override.replaceWith はオブジェクトが必要です: {type(replace_with).__name__}",
                        slot_index=slot.index,
                    )
                )
            replaced = dict(replace_with)
            for inherit_key in ("id", "sourceId", "host", "u", "v", "w", "position"):
                if inherit_key not in replaced and inherit_key in current:
                    replaced[inherit_key] = current[inherit_key]
            current = replaced
            slot_meta["overridden"] = "replaceWith"
        else:
            current = _apply_patch_to_node(current, rule, propagated_roles, propagated_props, slot_meta)
            slot_meta["overridden"] = "patch"

    return current, propagated_roles, propagated_props, slot_meta


# ---------------------------------------------------------------------------
# 展開フレーム状態と 7 操作の再帰純関数展開
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _EvalState:
    # 外側から内側へ積まれ、葉解決時に reversed() で内側から外側へ適用される変換ステップ列
    outer_steps: tuple[_TransformStep, ...] = ()
    id_suffixes: tuple[tuple[str, str], ...] = ()
    slot_index: int = 0
    side: str | None = None
    story_offset: int = 0
    u_scale: int = 1
    u_bias: float = 0.0
    v_offset: int = 0
    inherited_roles: Mapping[str, str] = field(default_factory=dict)
    inherited_props: Mapping[str, Any] = field(default_factory=dict)
    override_roles: Mapping[str, str] = field(default_factory=dict)
    override_props: Mapping[str, Any] = field(default_factory=dict)
    pending_variations: tuple[Mapping[str, Any], ...] = ()
    pending_overrides: tuple[Mapping[str, Any], ...] = ()
    active_refs: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class _RadialRecord:
    group_key: tuple[Any, ...]
    slot_index: int
    allow_collision: bool
    source_id: str
    position: Vec3


def _as_node_list(target: Any) -> list[Mapping[str, Any]]:
    if isinstance(target, Mapping):
        return [target]
    if isinstance(target, Sequence) and not isinstance(target, (str, bytes)):
        nodes: list[Mapping[str, Any]] = []
        for item in target:
            if not isinstance(item, Mapping):
                raise SymmetryValidationError(
                    SymmetryDiagnostic(
                        code="INVALID_TARGET",
                        message=f"target 要素はオブジェクトが必要です: {type(item).__name__}",
                    )
                )
            nodes.append(item)
        return nodes
    raise SymmetryValidationError(
        SymmetryDiagnostic(
            code="INVALID_TARGET",
            message=f"target はオブジェクトまたは配列が必要です: {type(target).__name__}",
        )
    )


def _build_derived_id(base_id: str, suffixes: Sequence[tuple[str, str]]) -> str:
    current = base_id
    for op_tag, slot in suffixes:
        current = make_derived_source_id(current, op_tag, slot)
    return current


def _resolve_leaf(
    node: Mapping[str, Any],
    state: _EvalState,
    *,
    context: SymmetryContext,
    diagnostics: list[SymmetryDiagnostic],
    omitted_ids: list[str],
    radial_records: list[_RadialRecord],
    out_parts: list[ExpandedPart],
    out_clearances: list[ClearanceReservation],
) -> None:
    resolved_node: dict[str, Any] = dict(node)
    slot_meta: dict[str, Any] = dict(state.metadata)
    leaf_override_roles: dict[str, str] = dict(state.override_roles)
    leaf_override_props: dict[str, Any] = dict(state.override_props)

    # 遅延 variation / override が積まれている場合も共通パイプラインを通す
    if state.pending_variations or state.pending_overrides:
        preview_base = str(resolved_node.get("sourceId", resolved_node.get("id", "part")))
        preview_id = _build_derived_id(preview_base, state.id_suffixes)
        slot_ctx = SlotContext(
            index=state.slot_index,
            count=max(1, state.slot_index + 1),
            op_tag=state.id_suffixes[-1][0] if state.id_suffixes else "root",
            slot_label=state.id_suffixes[-1][1] if state.id_suffixes else "0",
            side=state.side,
        )
        patched, p_roles, p_props, meta = _apply_slot_pipeline(
            resolved_node,
            slot_ctx,
            variations=state.pending_variations,
            overrides=state.pending_overrides,
            default_seed=context.default_seed,
            key_hint=preview_id,
        )
        if patched is None:
            omitted_ids.append(preview_id)
            return
        resolved_node = patched
        leaf_override_roles.update(p_roles)
        update_part_props(leaf_override_props, p_props)
        slot_meta.update(meta)

    # 置換後のノード ID から最終派生 ID を確定する（replaceWith による ID 変更を確実に反映）
    base_id = str(resolved_node.get("sourceId", resolved_node.get("id", "part")))
    derived_id = _build_derived_id(base_id, state.id_suffixes)
    reference_id = resolved_node.get("id")

    # 変換ステップ列（内側から外側へ）を LocalFrame に基づいて評価
    raw_host = resolved_node.get("host")
    host_initial: str | None = str(raw_host) if raw_host is not None else None
    u_axis, frame_origin = _resolve_u_axis(host_initial, context)
    steps_inner_to_outer = tuple(reversed(state.outer_steps))
    final_tf, total_angle, mirrored = _evaluate_chain(
        steps_inner_to_outer, u_axis=u_axis, frame_origin=frame_origin
    )

    # roles / props マージ（基底継承 < 葉ノード定義 < 外側/スロット上書き）
    merged_roles: dict[str, str] = dict(state.inherited_roles)
    if isinstance(resolved_node.get("roles"), Mapping):
        merged_roles.update({str(k): str(v) for k, v in resolved_node["roles"].items()})
    merged_roles.update(leaf_override_roles)

    merged_props: dict[str, Any] = dict(state.inherited_props)
    if isinstance(resolved_node.get("props"), Mapping):
        update_part_props(merged_props, resolved_node["props"])
    update_part_props(merged_props, leaf_override_props)

    # 非 90° セクタでの 4 方位専用部品検証・明示フォールバック（置換後再検証込み）
    resolved_node, merged_roles, merged_props = _resolve_diagonal_part(
        resolved_node,
        effective_roles=merged_roles,
        effective_props=merged_props,
        source_id=derived_id,
        angle_deg=total_angle,
        slot_index=state.slot_index,
        context=context,
        diagnostics=diagnostics,
    )

    part_type = str(resolved_node.get("type", ""))
    if not part_type:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="MISSING_PART_TYPE",
                message="部品ノードに type が指定されていません。",
                source_id=derived_id,
                slot_index=state.slot_index,
            )
        )

    shape = basic_shape_spec(part_type)
    decor = basic_decor_spec(part_type)
    if shape is not None or decor is not None:
        validate_basic_shape_coordinates(resolved_node, derived_id)
    size_raw = resolved_node.get("size")
    size: tuple[int, int] | None = None
    if size_raw is not None:
        if (shape or decor) and (
            not isinstance(size_raw, (list, tuple)) or any(type(v) is not int for v in size_raw)
        ):
            raise WorldForgeError(f"{derived_id} の size は正の整数2要素が必要です")
        if len(size_raw) != 2 or int(size_raw[0]) < 1 or int(size_raw[1]) < 1:
            raise SymmetryValidationError(
                SymmetryDiagnostic(
                    code="INVALID_SIZE",
                    message=f"size は正整数2要素が必要です: {size_raw!r}",
                    source_id=derived_id,
                )
            )
        size = (int(size_raw[0]), int(size_raw[1]))

    # 局所 (u, v, w) 座標計算
    u_val: int | None = int(resolved_node["u"]) if resolved_node.get("u") is not None else None
    v_val: int | None = int(resolved_node["v"]) if resolved_node.get("v") is not None else None
    w_val = int(resolved_node.get("w", 0))
    if u_val is not None:
        part_w = size[0] if size is not None else 1
        u_end = u_val + part_w - 1
        t0 = state.u_scale * u_val + state.u_bias
        t1 = state.u_scale * u_end + state.u_bias
        u_val = int(round(min(t0, t1)))
    if v_val is not None:
        v_val += state.v_offset

    # ワールド連続座標を内側から外側へ一括合成し、最後に格子化
    has_radial = any(isinstance(s, _RadialStep) for s in steps_inner_to_outer)
    uses_local_origin = shape is not None or decor is not None
    frame = (context.basic_shape_frame or context.local_frame) if uses_local_origin else context.local_frame
    v_axis = frame.v_axis if uses_local_origin and frame is not None else Vec3(0, 1, 0)
    raw_pos = resolved_node.get("position")
    radial_origin = (
        Vec3(frame.origin.x, 0, frame.origin.z)
        if has_radial and frame is not None and raw_pos is None else None
    )
    position: Vec3 | None = None
    q_err = 0.0
    if uses_local_origin and frame is not None and raw_pos is None:
        base_pos = frame.to_world(
            int(resolved_node.get("u") or 0), int(resolved_node.get("v") or 0), w_val,
        )
        if radial_origin is not None:
            base_pos -= radial_origin
    elif raw_pos is not None:
        base_pos = raw_pos if isinstance(raw_pos, Vec3) else Vec3.from_seq(raw_pos)
    elif has_radial:
        base_pos = Vec3(0, v_val or 0, 0)
    elif frame is not None and u_val is not None:
        raw_u0 = int(resolved_node["u"])
        raw_v0 = int(resolved_node["v"]) if resolved_node.get("v") is not None else 0
        base_pos = frame.to_world(raw_u0, raw_v0, w_val)
    else:
        base_pos = None
    if base_pos is not None:
        cur = (float(base_pos.x), float(base_pos.y), float(base_pos.z))
        for step in steps_inner_to_outer:
            cur = _apply_point_step(cur, step, u_axis=u_axis, frame_origin=frame_origin, v_axis=v_axis)
        gx, gy, gz = int(round(cur[0])), int(round(cur[1])), int(round(cur[2]))
        position = Vec3(gx, gy, gz)
        q_err = math.hypot(cur[0] - gx, cur[2] - gz)

    # 方位（host・props の facing/direction）を全ステップで内側から外側へ一貫変換
    host: str | None = host_initial
    if host in _CARDINAL_HOST_ANGLE:
        h_ang = float(_CARDINAL_HOST_ANGLE[host])
        for step in steps_inner_to_outer:
            h_ang, _ = _apply_direction_angle(h_ang, step, u_axis=u_axis)
        host = _nearest_cardinal_direction(h_ang)

    transformed_props = dict(merged_props)
    for lr_key in ("turn", "hinge", "corner"):
        if lr_key in transformed_props and mirrored:
            transformed_props[lr_key] = _flip_left_right(transformed_props[lr_key])
    if "clockwise" in transformed_props and isinstance(transformed_props["clockwise"], bool) and mirrored:
        transformed_props["clockwise"] = not transformed_props["clockwise"]

    for dir_key in ("direction", "facing"):
        val = transformed_props.get(dir_key)
        if isinstance(val, str) and val in _CARDINAL_HOST_ANGLE:
            d_ang = float(_CARDINAL_HOST_ANGLE[val])
            for step in steps_inner_to_outer:
                d_ang, _ = _apply_direction_angle(d_ang, step, u_axis=u_axis)
            transformed_props[dir_key] = _nearest_cardinal_direction(d_ang)

    # radial ステップを含み facing 未指定なら最終方位を設定
    if has_radial and "facing" not in transformed_props and not uses_local_origin:
        f_ang = 90.0
        for step in steps_inner_to_outer:
            f_ang, _ = _apply_direction_angle(f_ang, step, u_axis=u_axis)
        transformed_props["facing"] = _nearest_cardinal_direction(f_ang)

    geometry_pose = None
    decor_rotation = 0
    if uses_local_origin:
        raw_props = resolved_node.get("props", {})
        if not isinstance(raw_props, Mapping):
            raise WorldForgeError(f"{derived_id} の props はオブジェクトが必要です")
        # 合成後の東向きを格子へ丸め、鏡映の有無と合わせて方位を確定する。
        east_angle = 0.0
        moved_origin = (0.0, 0.0, 0.0)
        for step in steps_inner_to_outer:
            if isinstance(step, _RadialStep):
                east_angle += step.angle_deg + (180 if step.facing_mode == "inward" else 0) - 90
            else:
                east_angle, _ = _apply_direction_angle(east_angle, step, u_axis=u_axis)
            moved_origin = _apply_point_step(
                moved_origin, step, u_axis=u_axis, frame_origin=frame_origin, v_axis=v_axis,
            )
        angle = _CARDINAL_HOST_ANGLE[_nearest_cardinal_direction(east_angle)]
        zero = Vec3(0, 0, 0)
        orientation = Transform.rotation(angle, zero)
        if mirrored:
            orientation = Transform.mirror("z", 0).then(orientation)
        final_tf = Transform(orientation.rows, Vec3(*(round(value) for value in moved_origin)))
        if host_initial in _CARDINAL_HOST_ANGLE:
            host = orientation.apply_direction(host_initial)

    if decor is not None:
        validate_basic_decor_props(part_type, merged_props, derived_id)
        # 装飾の局所データは保持し、生成時にフレームを介して位置と状態を変換する。
        transformed_props = merged_props
        if decor["generator"] == "spiral_wrap" and steps_inner_to_outer:
            transformed_props = dict(merged_props)
            start = merged_props.get("start_angle_deg", 0.0) % 360
            transformed_props["start_angle_deg"] = _normalize_angle_deg(east_angle + (-start if mirrored else start))
            if mirrored:
                transformed_props["direction"] = "ccw" if merged_props.get("direction", "cw") == "cw" else "cw"
        if frame is not None and frame.v_axis.y == 0:
            v_dir = next(name for name, axis in DIRECTIONS.items() if axis == frame.v_axis)
            moved_v = final_tf.apply_direction(v_dir)
            decor_rotation = (_CARDINAL_HOST_ANGLE[moved_v] - _CARDINAL_HOST_ANGLE[v_dir]) % 360
    elif shape is not None:
        args = basic_shape_args(part_type, merged_props, size, host_initial or "", derived_id)
        role = shape["role"]
        role_value = merged_roles.get(role, context.part_roles.get(role))
        shape_props = dict(merged_props)
        if role_value is not None:
            material = BlockState.parse(merged_roles.get(role_value, context.part_roles.get(role_value, role_value)))
            if (material.properties or material.id.endswith("_stairs")) and "block" not in shape_props:
                shape_props["block"] = str(material)
        if shape["generator"] == "geometry":
            transformed_props = dict(merged_props)
            offset = zero
            if position is not None:
                geometry_pose = (east_angle, *(value - cell for value, cell in zip(cur, position, strict=True)))
        else:
            transformed_props, offset = _transform_basic_shape(
                shape["generator"], shape_props, args, final_tf, east_angle,
            )
            if "block" in shape_props and "block" not in merged_props:
                merged_roles[role] = transformed_props.pop("block")
        if position is not None:
            position += offset

    # ClearanceReservation も同一の連続ステップ列で変換し、確定した derived_id を所有者へ設定
    raw_clearances = resolved_node.get("clearances", ())
    parsed_clearances = _parse_clearances(raw_clearances, derived_id)
    transformed_clearances = _transform_clearances_continuous(
        parsed_clearances,
        steps_inner_to_outer,
        derived_id,
        u_axis=u_axis,
        frame_origin=frame_origin,
        v_axis=v_axis,
        radial_origin=radial_origin if decor is not None else None,
    )

    for extra_key in ("decoration", "tags"):
        if extra_key in resolved_node:
            slot_meta[extra_key] = resolved_node[extra_key]

    # 放射衝突検証用に最終格子座標を記録
    if position is not None:
        for step in steps_inner_to_outer:
            if isinstance(step, _RadialStep):
                radial_records.append(
                    _RadialRecord(
                        group_key=step.group_key,
                        slot_index=step.slot_index,
                        allow_collision=step.allow_collision,
                        source_id=derived_id,
                        position=position,
                    )
                )

    expanded = ExpandedPart(
        source_id=derived_id,
        parent_id=parent_source_id(derived_id),
        part_type=part_type,
        host=host,
        u=u_val,
        v=v_val,
        w=w_val,
        story_offset=state.story_offset,
        position=position,
        size=size,
        roles=merged_roles,
        props=transformed_props,
        transform=final_tf,
        mirrored=mirrored,
        angle_deg=_normalize_angle_deg(total_angle),
        quantization_error=q_err,
        slot_index=state.slot_index,
        side=state.side,
        clearances=transformed_clearances,
        metadata=slot_meta,
        geometry_pose=geometry_pose,
        decor_rotation=decor_rotation,
        reference_id=str(reference_id) if reference_id is not None else None,
    )
    out_parts.append(expanded)
    out_clearances.extend(transformed_clearances)


def _extract_inline_rules(
    node: Mapping[str, Any],
    state: _EvalState,
) -> tuple[tuple[Mapping[str, Any], ...], tuple[Mapping[str, Any], ...]]:
    raw_var = node.get("variations", ())
    raw_ovr = node.get("overrides", ())
    variations = (*state.pending_variations, *(raw_var if isinstance(raw_var, Sequence) else (raw_var,)))
    overrides = (*state.pending_overrides, *(raw_ovr if isinstance(raw_ovr, Sequence) else (raw_ovr,)))
    return variations, overrides


def _merge_op_level_attrs(node: Mapping[str, Any], state: _EvalState) -> _EvalState:
    """操作ノード自身に付与された roles / props を子孫へ引き継ぐ。"""
    new_roles = state.inherited_roles
    new_props = state.inherited_props
    if isinstance(node.get("roles"), Mapping):
        merged_r = dict(state.inherited_roles)
        merged_r.update({str(k): str(v) for k, v in node["roles"].items()})
        new_roles = merged_r
    if isinstance(node.get("props"), Mapping):
        merged_p = dict(state.inherited_props)
        merged_p.update(node["props"])
        new_props = merged_p
    if new_roles is state.inherited_roles and new_props is state.inherited_props:
        return state
    return replace(state, inherited_roles=new_roles, inherited_props=new_props)


def _expand_node(
    node: Mapping[str, Any],
    state: _EvalState,
    *,
    defs: Mapping[str, Mapping[str, Any]],
    context: SymmetryContext,
    strict_radial_collision: bool,
    diagnostics: list[SymmetryDiagnostic],
    omitted_ids: list[str],
    radial_records: list[_RadialRecord],
    out_parts: list[ExpandedPart],
    out_clearances: list[ClearanceReservation],
) -> None:
    op = node.get("op")
    if op is None:
        _resolve_leaf(
            node,
            state,
            context=context,
            diagnostics=diagnostics,
            omitted_ids=omitted_ids,
            radial_records=radial_records,
            out_parts=out_parts,
            out_clearances=out_clearances,
        )
        return

    op_name = str(op)
    if op_name not in _SUPPORTED_OPS:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="UNKNOWN_OP",
                message=f"未対応の対称・反復操作です: {op_name!r}",
            )
        )

    common = dict(
        defs=defs,
        context=context,
        strict_radial_collision=strict_radial_collision,
        diagnostics=diagnostics,
        omitted_ids=omitted_ids,
        radial_records=radial_records,
        out_parts=out_parts,
        out_clearances=out_clearances,
    )
    if op_name in ("mirror", "rotate", "repeat", "radial"):
        state = _merge_op_level_attrs(node, state)

    if op_name == "mirror":
        _expand_mirror(node, state, **common)
    elif op_name == "rotate":
        _expand_rotate(node, state, **common)
    elif op_name == "repeat":
        _expand_repeat(node, state, **common)
    elif op_name == "radial":
        _expand_radial(node, state, **common)
    elif op_name == "instance":
        _expand_instance(node, state, **common)
    else:
        _expand_rule_wrapper(node, state, kind=op_name, **common)


def _dispatch_slot_children(
    targets: Sequence[Mapping[str, Any]],
    state: _EvalState,
    *,
    slot_ctx: SlotContext,
    step: _TransformStep | None,
    variations: Sequence[Mapping[str, Any]],
    overrides: Sequence[Mapping[str, Any]],
    extra_state_updates: Mapping[str, Any],
    extra_meta: Mapping[str, Any],
    defs: Mapping[str, Mapping[str, Any]],
    context: SymmetryContext,
    strict_radial_collision: bool,
    diagnostics: list[SymmetryDiagnostic],
    omitted_ids: list[str],
    radial_records: list[_RadialRecord],
    out_parts: list[ExpandedPart],
    out_clearances: list[ClearanceReservation],
) -> None:
    next_steps = (*state.outer_steps, step) if step is not None else state.outer_steps
    next_suffixes = (*state.id_suffixes, (slot_ctx.op_tag, slot_ctx.slot_label))

    for child in targets:
        base_id = str(child.get("sourceId", child.get("id", "part")))
        derived_preview = _build_derived_id(base_id, next_suffixes)
        patched, p_roles, p_props, meta = _apply_slot_pipeline(
            child,
            slot_ctx,
            variations=variations,
            overrides=overrides,
            default_seed=context.default_seed,
            key_hint=derived_preview,
        )
        if patched is None:
            omitted_ids.append(derived_preview)
            continue

        merged_override_roles = {**state.override_roles, **p_roles}
        merged_override_props = dict(state.override_props)
        update_part_props(merged_override_props, p_props)
        merged_meta = {**state.metadata, **extra_meta, **meta}

        child_state = replace(
            state,
            outer_steps=next_steps,
            id_suffixes=next_suffixes,
            slot_index=slot_ctx.index,
            side=slot_ctx.side,
            override_roles=merged_override_roles,
            override_props=merged_override_props,
            pending_variations=(),
            pending_overrides=(),
            metadata=merged_meta,
            **extra_state_updates,
        )
        _expand_node(
            patched,
            child_state,
            defs=defs,
            context=context,
            strict_radial_collision=strict_radial_collision,
            diagnostics=diagnostics,
            omitted_ids=omitted_ids,
            radial_records=radial_records,
            out_parts=out_parts,
            out_clearances=out_clearances,
        )


def _expand_mirror(
    node: Mapping[str, Any],
    state: _EvalState,
    **common: Any,
) -> None:
    context: SymmetryContext = common["context"]
    axis = str(node.get("axis", "u"))
    if axis not in _MIRROR_VALID_AXES:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="INVALID_MIRROR_AXIS",
                message=f"mirror.axis は 'u' / 'x' / 'z' のいずれかが必要です: {axis!r}",
            )
        )
    raw_at = node.get("at", "center")
    if raw_at == "center":
        if axis == "u":
            at_val = (
                (context.host_span_u - 1) / 2.0
                if context.host_span_u is not None
                else context.center_u
            )
        elif axis == "x":
            at_val = context.center_xz[0]
        else:
            at_val = context.center_xz[1]
    else:
        at_val = float(raw_at)

    if (at_val * 2.0) != int(at_val * 2.0):
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="INVALID_MIRROR_POSITION",
                message=f"mirror.at は 0.5 刻みが必要です: {at_val}",
            )
        )

    keep_original = bool(node.get("keepOriginal", node.get("keep_original", True)))
    targets = _as_node_list(node["target"])
    variations, overrides = _extract_inline_rules(node, state)

    slots: list[tuple[int, str, str, bool]] = []
    if keep_original:
        slots.append((0, "0", "original" if axis != "u" else "left", False))
    slots.append(
        (
            1 if keep_original else 0,
            "1" if keep_original else "0",
            "mirrored" if axis != "u" else "right",
            True,
        )
    )

    for slot_idx, slot_label, side_label, is_mirror in slots:
        slot_ctx = SlotContext(
            index=slot_idx,
            count=len(slots),
            op_tag="mir",
            slot_label=slot_label,
            side=side_label,
            mirrored=is_mirror,
        )
        updates: dict[str, Any] = {}
        if axis == "u" and is_mirror:
            updates["u_scale"] = -state.u_scale
            updates["u_bias"] = state.u_bias + 2.0 * at_val * state.u_scale
        step = _MirrorStep(axis=axis, at=at_val) if is_mirror else None
        _dispatch_slot_children(
            targets,
            state,
            slot_ctx=slot_ctx,
            step=step,
            variations=variations,
            overrides=overrides,
            extra_state_updates=updates,
            extra_meta={},
            **common,
        )


def _expand_rotate(
    node: Mapping[str, Any],
    state: _EvalState,
    **common: Any,
) -> None:
    context: SymmetryContext = common["context"]
    steps = int(node.get("steps", 4))
    if steps not in _ROTATE_VALID_STEPS:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="INVALID_ROTATE_STEPS",
                message=f"rotate.steps は 2 / 4 / 8 のいずれかが必要です: {steps}",
            )
        )

    raw_center = node.get("center", "auto")
    if raw_center == "auto":
        cx, cz = context.center_xz
    elif isinstance(raw_center, Sequence) and len(raw_center) == 2:
        cx, cz = float(raw_center[0]), float(raw_center[1])
    else:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="INVALID_ROTATE_CENTER",
                message=f"rotate.center は 'auto' または [cx, cz] が必要です: {raw_center!r}",
            )
        )

    targets = _as_node_list(node["target"])
    variations, overrides = _extract_inline_rules(node, state)
    step_deg = 360.0 / steps

    for idx in range(steps):
        sector_deg = _normalize_angle_deg(idx * step_deg)
        slot_label = str(idx)
        side_label = (
            _nearest_cardinal_direction(sector_deg)
            if _is_cardinal_angle(sector_deg)
            else f"diag_{int(round(sector_deg))}"
        )
        slot_ctx = SlotContext(
            index=idx,
            count=steps,
            op_tag="rot",
            slot_label=slot_label,
            side=side_label,
            angle_deg=sector_deg,
        )
        step = _RotateStep(angle_deg=sector_deg, cx=cx, cz=cz) if sector_deg != 0.0 else None
        _dispatch_slot_children(
            targets,
            state,
            slot_ctx=slot_ctx,
            step=step,
            variations=variations,
            overrides=overrides,
            extra_state_updates={},
            extra_meta={"sectorIndex": idx, "sectorAngleDeg": sector_deg},
            **common,
        )


def _expand_repeat(
    node: Mapping[str, Any],
    state: _EvalState,
    **common: Any,
) -> None:
    count = int(node.get("count", 1))
    if count < 1:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="INVALID_REPEAT_COUNT",
                message=f"repeat.count は 1 以上が必要です: {count}",
            )
        )
    step = int(node.get("step", 1))
    direction = node.get("direction", "u")
    targets = _as_node_list(node["target"])
    variations, overrides = _extract_inline_rules(node, state)

    vec_step: tuple[int, int, int] | None = None
    if isinstance(direction, str):
        if direction not in ("u", "v", "story"):
            raise SymmetryValidationError(
                SymmetryDiagnostic(
                    code="INVALID_REPEAT_DIRECTION",
                    message=f"repeat.direction が不正です: {direction!r}",
                )
            )
    elif isinstance(direction, Sequence) and len(direction) == 3:
        vec_step = (int(direction[0]) * step, int(direction[1]) * step, int(direction[2]) * step)
    else:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="INVALID_REPEAT_DIRECTION",
                message=f"repeat.direction は 'u' / 'v' / 'story' または [dx, dy, dz] が必要です: {direction!r}",
            )
        )

    for idx in range(count):
        slot_ctx = SlotContext(
            index=idx,
            count=count,
            op_tag="rep",
            slot_label=str(idx),
            side=state.side,
        )
        updates: dict[str, Any] = {}
        tf_step: _TransformStep | None = None
        if direction == "u":
            du = idx * step
            updates["u_bias"] = state.u_bias + state.u_scale * du
            if du != 0:
                tf_step = _LocalTranslateStep(du=du, dv=0)
        elif direction == "v":
            dv = idx * step
            updates["v_offset"] = state.v_offset + dv
            if dv != 0:
                tf_step = _LocalTranslateStep(du=0, dv=dv)
        elif direction == "story":
            updates["story_offset"] = state.story_offset + idx * step
        elif vec_step is not None and idx != 0:
            tf_step = _TranslateStep(
                dx=float(vec_step[0] * idx),
                dy=float(vec_step[1] * idx),
                dz=float(vec_step[2] * idx),
            )

        _dispatch_slot_children(
            targets,
            state,
            slot_ctx=slot_ctx,
            step=tf_step,
            variations=variations,
            overrides=overrides,
            extra_state_updates=updates,
            extra_meta={},
            **common,
        )


def _expand_radial(
    node: Mapping[str, Any],
    state: _EvalState,
    **common: Any,
) -> None:
    context: SymmetryContext = common["context"]
    strict_radial_collision: bool = common["strict_radial_collision"]
    raw_center = node.get("center", "auto")
    if raw_center == "auto":
        cx, cz = context.center_xz
    elif isinstance(raw_center, Sequence) and len(raw_center) == 2:
        cx, cz = float(raw_center[0]), float(raw_center[1])
    else:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="INVALID_RADIAL_CENTER",
                message=f"radial.center は 'auto' または [cx, cz] が必要です: {raw_center!r}",
            )
        )

    radius = float(node.get("radius", 0.0))
    if radius <= 0.0:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="INVALID_RADIAL_RADIUS",
                message=f"radial.radius は正の実数が必要です: {radius}",
            )
        )

    count = int(node.get("count", 0))
    if count < 1:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="INVALID_RADIAL_COUNT",
                message=f"radial.count は 1 以上が必要です: {count}",
            )
        )

    start_angle = float(node.get("startAngleDeg", node.get("start_angle_deg", 0.0)))
    facing_mode = str(node.get("facingMode", node.get("facing_mode", "outward")))
    if facing_mode not in _RADIAL_VALID_FACING_MODES:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="INVALID_RADIAL_FACING_MODE",
                message=f"radial.facingMode は 'outward' / 'inward' が必要です: {facing_mode!r}",
            )
        )

    allow_collision = bool(
        node.get("allowGridCollision", node.get("allow_grid_collision", not strict_radial_collision))
    )
    targets = _as_node_list(node["target"])
    variations, overrides = _extract_inline_rules(node, state)
    # 同一外側経路内の同一 radial 操作を識別する衝突グループキー
    group_key = (id(node), state.id_suffixes)

    for idx in range(count):
        angle_deg = _normalize_angle_deg(start_angle + idx * (360.0 / count))
        facing_angle = angle_deg if facing_mode == "outward" else _normalize_angle_deg(angle_deg + 180.0)
        facing_dir = _nearest_cardinal_direction(facing_angle)
        side_label = facing_dir if _is_cardinal_angle(angle_deg) else f"rad_{int(round(angle_deg))}"

        slot_ctx = SlotContext(
            index=idx,
            count=count,
            op_tag="rad",
            slot_label=str(idx),
            side=side_label,
            angle_deg=angle_deg,
        )
        step = _RadialStep(
            cx=cx,
            cz=cz,
            radius=radius,
            angle_deg=angle_deg,
            facing_mode=facing_mode,
            group_key=group_key,
            slot_index=idx,
            allow_collision=allow_collision,
        )
        _dispatch_slot_children(
            targets,
            state,
            slot_ctx=slot_ctx,
            step=step,
            variations=variations,
            overrides=overrides,
            extra_state_updates={},
            extra_meta={
                "radialAngleDeg": angle_deg,
                "facingMode": facing_mode,
                "facingAngleDeg": facing_angle,
            },
            **common,
        )


def _expand_instance(
    node: Mapping[str, Any],
    state: _EvalState,
    **common: Any,
) -> None:
    defs: Mapping[str, Mapping[str, Any]] = common["defs"]
    ref = node.get("ref")
    if not ref or not isinstance(ref, str):
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="MISSING_INSTANCE_REF",
                message="instance 操作には文字列の ref が必要です。",
            )
        )
    if ref in state.active_refs:
        cycle = " -> ".join((*state.active_refs[state.active_refs.index(ref):], ref))
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="CYCLIC_INSTANCE_REF",
                message=f"defs 参照に循環参照を検出しました: {cycle}",
                details={"cycle": cycle},
            )
        )
    template = defs.get(ref)
    if template is None:
        raise SymmetryValidationError(
            SymmetryDiagnostic(
                code="UNKNOWN_DEF_REF",
                message=f"defs に存在しないテンプレート参照です: {ref!r}",
                details={"ref": ref},
            )
        )

    resolved_target: dict[str, Any] = dict(template)
    for key in ("id", "sourceId", "host", "u", "v", "w", "position", "size", "diagonalFallback", "diagonal_fallback"):
        if key in node:
            resolved_target[key] = node[key]

    merged_roles: dict[str, str] = dict(state.inherited_roles)
    if isinstance(template.get("roles"), Mapping):
        merged_roles.update({str(k): str(v) for k, v in template["roles"].items()})
    if isinstance(node.get("roles"), Mapping):
        merged_roles.update({str(k): str(v) for k, v in node["roles"].items()})

    merged_props: dict[str, Any] = dict(state.inherited_props)
    if isinstance(template.get("props"), Mapping):
        update_part_props(merged_props, template["props"])
    if isinstance(node.get("props"), Mapping):
        update_part_props(merged_props, node["props"])

    if "op" not in resolved_target:
        resolved_target["roles"] = merged_roles
        resolved_target["props"] = merged_props

    inst_label = str(node.get("id", ref))
    next_state = replace(
        state,
        id_suffixes=(*state.id_suffixes, ("inst", inst_label)),
        inherited_roles=merged_roles,
        inherited_props=merged_props,
        active_refs=(*state.active_refs, ref),
        metadata={**state.metadata, "instanceRef": ref},
    )
    _expand_node(resolved_target, next_state, **common)


def _expand_rule_wrapper(
    node: Mapping[str, Any],
    state: _EvalState,
    *,
    kind: str,
    **common: Any,
) -> None:
    raw_rules = node.get("rules")
    if raw_rules is None:
        rules: tuple[Mapping[str, Any], ...] = (node,)
    elif isinstance(raw_rules, Sequence) and not isinstance(raw_rules, (str, bytes)):
        rules = tuple(raw_rules)
    else:
        rules = (raw_rules,)

    if kind == "variation":
        next_state = replace(state, pending_variations=(*state.pending_variations, *rules))
    else:
        next_state = replace(state, pending_overrides=(*state.pending_overrides, *rules))

    for child in _as_node_list(node["target"]):
        _expand_node(child, next_state, **common)


def _check_radial_collisions(
    records: Sequence[_RadialRecord],
    diagnostics: list[SymmetryDiagnostic],
) -> None:
    """全変換・最終格子化後の座標に対して放射状反復の格子衝突を検証する。"""
    seen: dict[tuple[tuple[Any, ...], tuple[int, int, int]], _RadialRecord] = {}
    for rec in records:
        key = (rec.group_key, (rec.position.x, rec.position.y, rec.position.z))
        prev = seen.get(key)
        if prev is not None and prev.slot_index != rec.slot_index:
            diag = SymmetryDiagnostic(
                code="RADIAL_GRID_COLLISION",
                message=(
                    f"放射状反復のスロット {rec.slot_index} とスロット {prev.slot_index} が"
                    f"最終格子座標 {rec.position.to_list()} で衝突しました。"
                ),
                source_id=rec.source_id,
                slot_index=rec.slot_index,
                details={
                    "cell": rec.position.to_list(),
                    "collidesWithSlot": prev.slot_index,
                },
            )
            if not rec.allow_collision:
                raise SymmetryValidationError(diag)
            diagnostics.append(diag)
        else:
            seen[key] = rec


# ---------------------------------------------------------------------------
# 8 回回転対称の格子化・接続・対称誤差検証
# ---------------------------------------------------------------------------


def verify_octagonal_sectors(
    parts: Sequence[ExpandedPart],
    center_xz: tuple[float, float] = (0.0, 0.0),
    *,
    max_allowed_error: float = 0.75,
) -> OctagonalVerification:
    """8 回回転対称の連続形状 8 セクタ格子化結果について、接続性・対称性・量子化誤差を検証する。"""
    cx, cz = center_xz
    points: list[Vec3] = [p.position for p in parts if p.position is not None]
    issues: list[str] = []
    max_err = max((p.quantization_error for p in parts), default=0.0)

    if len(parts) != 8:
        issues.append(f"セクタ数が 8 ではありません: {len(parts)}")
    if max_err > max_allowed_error:
        issues.append(f"最大格子化誤差 {max_err:.3f} が許容値 {max_allowed_error:.3f} を超えています")

    pt_set = {(p.x, p.z) for p in points}
    is_symmetric = True
    for x, z in pt_set:
        dx = x - cx
        dz = z - cz
        symmetric_mates = (
            (int(round(cx - dx)), int(round(cz + dz))),
            (int(round(cx + dx)), int(round(cz - dz))),
            (int(round(cx - dz)), int(round(cz + dx))),
        )
        if any(mate not in pt_set for mate in symmetric_mates):
            is_symmetric = False
            issues.append(f"点 ({x}, {z}) の 8 対称対応点が格子集合に不足しています")
            break

    is_connected = True
    if len(points) >= 2:
        radii = [math.hypot(p.x - cx, p.z - cz) for p in points]
        avg_r = sum(radii) / len(radii) if radii else 0.0
        max_chord = max(2.0, 2.0 * avg_r * math.sin(math.pi / 8.0) + 2.0)
        for i in range(len(points)):
            a = points[i]
            b = points[(i + 1) % len(points)]
            dist = math.hypot(a.x - b.x, a.z - b.z)
            if dist > max_chord:
                is_connected = False
                issues.append(
                    f"隣接セクタ {i}->{(i + 1) % len(points)} の距離 {dist:.2f} が許容弦長 {max_chord:.2f} を超過"
                )
                break
    else:
        is_connected = False
        issues.append("格子点が不足しているため接続性を確認できません")

    return OctagonalVerification(
        sector_count=len(parts),
        max_quantization_error=max_err,
        is_connected=is_connected,
        is_symmetric=is_symmetric,
        grid_points=tuple(points),
        issues=tuple(issues),
    )


# ---------------------------------------------------------------------------
# 公開エントリポイント（純関数）
# ---------------------------------------------------------------------------


def expand_symmetry_ops(
    nodes: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    defs: Mapping[str, Mapping[str, Any]] | None = None,
    context: SymmetryContext | None = None,
    strict_radial_collision: bool = True,
) -> SymmetryExpandResult:
    """7 汎用 IR 操作（mirror / rotate / repeat / radial / instance / variation / override）を純関数で展開する。"""
    resolved_defs: Mapping[str, Mapping[str, Any]] = defs if defs is not None else {}
    resolved_ctx = context if context is not None else SymmetryContext()
    root_nodes = _as_node_list(nodes)

    diagnostics: list[SymmetryDiagnostic] = []
    omitted_ids: list[str] = []
    radial_records: list[_RadialRecord] = []
    out_parts: list[ExpandedPart] = []
    out_clearances: list[ClearanceReservation] = []

    initial_state = _EvalState()
    for node in root_nodes:
        _expand_node(
            node,
            initial_state,
            defs=resolved_defs,
            context=resolved_ctx,
            strict_radial_collision=strict_radial_collision,
            diagnostics=diagnostics,
            omitted_ids=omitted_ids,
            radial_records=radial_records,
            out_parts=out_parts,
            out_clearances=out_clearances,
        )

    _check_radial_collisions(radial_records, diagnostics)

    return SymmetryExpandResult(
        parts=tuple(out_parts),
        clearances=tuple(out_clearances),
        diagnostics=tuple(diagnostics),
        omitted_ids=tuple(omitted_ids),
    )


__all__ = [
    "CARDINAL_ONLY_PART_TYPES",
    "DERIVED_ID_SEPARATOR",
    "ExpandedPart",
    "OctagonalVerification",
    "SlotContext",
    "SymmetryContext",
    "SymmetryDiagnostic",
    "SymmetryExpandResult",
    "SymmetryValidationError",
    "derived_slot_path",
    "expand_symmetry_ops",
    "is_derived_source_id",
    "make_derived_source_id",
    "parent_source_id",
    "transform_block_state",
    "transform_generation_props",
    "transform_local_frame",
    "verify_octagonal_sectors",
]
