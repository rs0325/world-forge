"""vec / block / transform の単体テスト。"""

from __future__ import annotations

import pytest

from worldforge.model import (
    AABB,
    HORIZONTAL,
    BlockState,
    Transform,
    Vec3,
    WorldForgeError,
    mirror_state,
)


def test_vec3_and_aabb_operations() -> None:
    a = Vec3(1, 2, 3)
    b = Vec3(4, -1, 5)
    assert a + b == Vec3(5, 1, 8)
    assert a - b == Vec3(-3, 3, -2)
    assert a * 2 == 2 * a == Vec3(2, 4, 6)
    assert -a == Vec3(-1, -2, -3)
    assert Vec3.from_seq([1, 2, 3]) == a
    assert a.with_axis("y", 9) == Vec3(1, 9, 3)

    box = AABB.of(b, a)
    assert box.min == Vec3(1, -1, 3)
    assert box.max == Vec3(4, 2, 5)
    assert box.size == Vec3(4, 4, 3)
    assert box.volume == 48
    assert box.contains(Vec3(2, 0, 4))
    assert not box.contains(Vec3(0, 0, 4))

    assert AABB.from_points([]) is None
    assert AABB.from_points([a, b]) == box

    with pytest.raises(ValueError):
        AABB(Vec3(5, 0, 0), Vec3(4, 0, 0))


def test_block_state_parse_and_normalize() -> None:
    s1 = BlockState.parse("oak_stairs[shape=outer_left,facing=north,half=top]")
    assert s1.id == "minecraft:oak_stairs"
    assert s1.properties == (("facing", "north"), ("half", "top"), ("shape", "outer_left"))
    assert s1.get("facing") == "north"
    assert s1.get("waterlogged") is None
    assert s1.to_string() == "minecraft:oak_stairs[facing=north,half=top,shape=outer_left]"

    s2 = s1.with_defaults({"waterlogged": "false", "facing": "south"})
    assert s2.get("facing") == "north"
    assert s2.get("waterlogged") == "false"

    s3 = BlockState.of("stone_bricks")
    assert s3.id == "minecraft:stone_bricks"
    assert s3.to_string() == "minecraft:stone_bricks"

    with pytest.raises(WorldForgeError):
        BlockState.parse("INVALID BLOCK")
    with pytest.raises(WorldForgeError):
        BlockState.parse("oak_stairs[facing=north,facing=south]")


@pytest.mark.parametrize(
    ("angle", "expected_facing", "expected_pos"),
    [
        (0, "north", Vec3(2, 1, 0)),
        (90, "east", Vec3(0, 1, 2)),
        (180, "south", Vec3(-2, 1, 0)),
        (270, "west", Vec3(0, 1, -2)),
    ],
)
def test_transform_all_90_degree_rotations(
    angle: int, expected_facing: str, expected_pos: Vec3
) -> None:
    t = Transform.rotation(angle, Vec3(0, 0, 0))
    assert t.apply(Vec3(2, 1, 0)) == expected_pos
    assert not t.is_reflection
    assert not t.flips_y

    # 回転では階段 shape / ドア hinge / チェスト type の左右は反転しない
    stairs = BlockState.parse("oak_stairs[facing=north,half=bottom,shape=inner_left]")
    rotated_stairs = t.apply_state(stairs)
    assert rotated_stairs.get("facing") == expected_facing
    assert rotated_stairs.get("half") == "bottom"
    assert rotated_stairs.get("shape") == "inner_left"

    door = BlockState.parse("oak_door[facing=north,half=lower,hinge=left,open=false]")
    rotated_door = t.apply_state(door)
    assert rotated_door.get("facing") == expected_facing
    assert rotated_door.get("hinge") == "left"

    chest = BlockState.parse("chest[facing=north,type=left]")
    rotated_chest = t.apply_state(chest)
    assert rotated_chest.get("facing") == expected_facing
    assert rotated_chest.get("type") == "left"

    # 方角4回転で元に戻る
    t4 = t.then(t).then(t).then(t)
    assert t4.apply(Vec3(3, 4, -2)) == Vec3(3, 4, -2)

    # 水平方向循環の確認
    if angle == 90:
        for i, direction in enumerate(HORIZONTAL):
            assert t.apply_direction(direction) == HORIZONTAL[(i + 1) % 4]


def test_transform_mirror_stairs_door_chest_and_slab() -> None:
    stairs = BlockState.parse("oak_stairs[facing=east,half=bottom,shape=outer_left]")
    # X 鏡映: east -> west, outer_left -> outer_right
    mx_stairs = mirror_state(stairs, "x")
    assert mx_stairs.get("facing") == "west"
    assert mx_stairs.get("shape") == "outer_right"
    assert mx_stairs.get("half") == "bottom"

    # Z 鏡映: east -> east, outer_left -> outer_right
    mz_stairs = mirror_state(stairs, "z")
    assert mz_stairs.get("facing") == "east"
    assert mz_stairs.get("shape") == "outer_right"

    # Y 鏡映: facing / shape は不変、half のみ反転
    my_stairs = mirror_state(stairs, "y")
    assert my_stairs.get("facing") == "east"
    assert my_stairs.get("shape") == "outer_left"
    assert my_stairs.get("half") == "top"

    # ドア hinge: X/Z 鏡映で左右反転、Y 鏡映では不変
    door = BlockState.parse("oak_door[facing=north,half=lower,hinge=left]")
    assert mirror_state(door, "x").get("hinge") == "right"
    assert mirror_state(door, "z") == BlockState.parse("oak_door[facing=south,half=lower,hinge=right]")
    assert mirror_state(door, "y").get("hinge") == "left"

    # チェスト type: X/Z 鏡映で left <-> right、single は不変、Y 鏡映でも left/right は不変
    chest_left = BlockState.parse("chest[facing=north,type=left]")
    assert mirror_state(chest_left, "x") == BlockState.parse("chest[facing=north,type=right]")
    assert mirror_state(chest_left, "z") == BlockState.parse("chest[facing=south,type=right]")
    assert mirror_state(chest_left, "y") == BlockState.parse("chest[facing=north,type=left]")

    chest_single = BlockState.parse("chest[facing=east,type=single]")
    assert mirror_state(chest_single, "x") == BlockState.parse("chest[facing=west,type=single]")

    # ハーフブロック type=top/bottom は Y 鏡映で反転、X 鏡映で不変
    slab = BlockState.parse("oak_slab[type=top]")
    assert mirror_state(slab, "y") == BlockState.parse("oak_slab[type=bottom]")
    assert mirror_state(slab, "x") == BlockState.parse("oak_slab[type=top]")

    # X 鏡映 + Y 鏡映の合成（det = +1 だが水平反転かつ上下反転）
    mxy = Transform.mirror("x", 0).then(Transform.mirror("y", 0))
    res = mxy.apply_state(stairs)
    assert res.get("facing") == "west"
    assert res.get("half") == "top"
    assert res.get("shape") == "outer_right"

    # 軸・接続フラグの変換
    log = BlockState.parse("oak_log[axis=x]")
    assert Transform.rotation(90, Vec3(0, 0, 0)).apply_state(log).get("axis") == "z"
    fence = BlockState.parse("oak_fence[east=true,north=false,south=false,west=false]")
    assert Transform.rotation(90, Vec3(0, 0, 0)).apply_state(fence).get("south") == "true"


def test_transform_invalid_arguments() -> None:
    with pytest.raises(WorldForgeError):
        Transform.rotation(45, Vec3(0, 0, 0))
    with pytest.raises(WorldForgeError):
        Transform.mirror("x", 0.25)
