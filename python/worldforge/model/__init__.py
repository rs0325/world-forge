"""Ported/Adapted from mc-blueprint/src/mcblueprint/model/__init__.py (MIT License).

WorldForge コアモデル型（座標・境界箱・ブロック状態・剛体変換・エラー）。
"""

from worldforge.model.block import BlockState
from worldforge.model.errors import ValidationError, WorldForgeError, WorldForgeValidationError
from worldforge.model.transform import DIRECTIONS, HORIZONTAL, Transform, mirror_state
from worldforge.model.vec import AABB, AXES, Vec3

__all__ = [
    "AABB",
    "AXES",
    "BlockState",
    "DIRECTIONS",
    "HORIZONTAL",
    "Transform",
    "ValidationError",
    "Vec3",
    "WorldForgeError",
    "WorldForgeValidationError",
    "mirror_state",
]
