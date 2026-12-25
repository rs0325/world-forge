"""はしごの背面支持と足場の接地距離を判定する。"""

from collections import deque
from collections.abc import Callable

from worldforge.contracts.types import FACE_INDEX, OPPOSITE_FACE, BlockPhysicalShape
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import Vec3
from worldforge.storage.volume import Volume


def supported_climbers(
    volume: Volume,
    shape_for: Callable[[BlockState], BlockPhysicalShape],
) -> set[Vec3]:
    supported: set[Vec3] = set()
    distance: dict[Vec3, int] = {}
    queue: deque[Vec3] = deque()
    for pos, state in volume:
        if state.id == "minecraft:ladder":
            face = state.get("facing") or "north"
            back = volume.get(pos + DIRECTIONS[OPPOSITE_FACE[face]])
            if back and not back.id.endswith("glass") and shape_for(back).sturdy_faces[FACE_INDEX[face]]:
                supported.add(pos)
        elif state.id == "minecraft:scaffolding":
            below = volume.get(pos + DIRECTIONS["down"])
            if below and below.id != "minecraft:scaffolding" and shape_for(below).sturdy_faces[FACE_INDEX["up"]]:
                distance[pos] = 0
                queue.append(pos)

    # 上方向は距離を維持し、水平移動だけを加算する。
    while queue:
        pos = queue.popleft()
        for face in ("up", "north", "south", "west", "east"):
            other = pos + DIRECTIONS[face]
            cost = distance[pos] + (face != "up")
            if cost >= distance.get(other, 7):
                continue
            block = volume.get(other)
            if block and block.id == "minecraft:scaffolding":
                distance[other] = cost
                queue.append(other)
    supported.update(distance)
    return supported
