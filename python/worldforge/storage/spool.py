"""Ported/Adapted from mc-blueprint/src/mcblueprint/exporters/_spool.py (MIT License).

64xYx64 タイル分割ストリーミングにより 2 GiB メモリ上限内で広域セルと sourceId を退避する行指向スプール。
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import RegionVolume

_TILE_SIZE = 64


@dataclass(frozen=True, slots=True)
class RegionTile:
    """後段で確定する core と、参照用 halo を含み得る RegionVolume の組。"""

    core: AABB
    volume: RegionVolume
    world_bounds: AABB | None = None


def iter_tile_bounds(bounds: AABB, tile_x: int = _TILE_SIZE, tile_z: int = _TILE_SIZE) -> Iterator[AABB]:
    """全体領域 ``bounds`` を ``tile_x x Y x tile_z`` の非重複タイル境界へ分割する。"""
    if tile_x < 1 or tile_z < 1:
        raise WorldForgeError("タイル幅は正の整数である必要があります")
    for z0 in range(bounds.min.z, bounds.max.z + 1, tile_z):
        z1 = min(z0 + tile_z - 1, bounds.max.z)
        for x0 in range(bounds.min.x, bounds.max.x + 1, tile_x):
            x1 = min(x0 + tile_x - 1, bounds.max.x)
            yield AABB(Vec3(x0, bounds.min.y, z0), Vec3(x1, bounds.max.y, z1))


class RegionSpool:
    """完成 core のブロック添字および sourceId コードを行指向ファイルへストリーミング退避する。"""

    def __init__(self, path: Path, bounds: AABB, *, store_sources: bool = True) -> None:
        self.path = Path(path)
        self.store_sources = store_sources
        self.source_path = Path(f"{self.path}.sources") if store_sources else None
        self.bounds = bounds
        self.tile_size: tuple[int, int] | None = None
        self.palette: list[BlockState | None] = [None]
        self.index: dict[BlockState | None, int] = {None: 0}
        self.source_ids: list[str | None] = [None]
        self.source_index: dict[str | None, int] = {None: 0}
        self.complete = False

    def resolve_source_id(self, code: int) -> str | None:
        idx = int(code)
        if idx < 0 or idx >= len(self.source_ids):
            raise WorldForgeError(f"未登録の spool sourceId コードです: {idx}")
        return self.source_ids[idx]

    def write(self, regions: Iterable[RegionTile]) -> None:
        self.complete = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        boxes: list[AABB] = []
        tiles: dict[tuple[int, int, int], list[int]] = {}
        covered = 0
        total_bytes = self.bounds.volume * 4

        with ExitStack() as stack:
            stream = stack.enter_context(self.path.open("w+b"))
            stream.truncate(total_bytes)
            src_stream: BinaryIO | None = None
            if self.source_path is not None:
                src_stream = stack.enter_context(self.source_path.open("w+b"))
                src_stream.truncate(total_bytes)

            iterator = iter(regions)
            while True:
                try:
                    region = next(iterator)
                except StopIteration:
                    break
                core = region.core
                if not self.bounds.contains(core.min) or not self.bounds.contains(core.max):
                    raise WorldForgeError("出力範囲外の core です")
                keys = [
                    (x, y, z)
                    for x in range(core.min.x // _TILE_SIZE, core.max.x // _TILE_SIZE + 1)
                    for y in range(core.min.y // _TILE_SIZE, core.max.y // _TILE_SIZE + 1)
                    for z in range(core.min.z // _TILE_SIZE, core.max.z // _TILE_SIZE + 1)
                ]
                candidates = {index for key in keys for index in tiles.get(key, ())}
                if any(
                    all(
                        core.min[i] <= boxes[index].max[i] and boxes[index].min[i] <= core.max[i]
                        for i in range(3)
                    )
                    for index in candidates
                ):
                    raise WorldForgeError("出力 core が重複しています")
                if not region.volume.region.contains(core.min) or not region.volume.region.contains(
                    core.max
                ):
                    raise WorldForgeError("core が生成 volume の範囲外です")

                block_mapping: list[int] = []
                for state in [None, *region.volume.palette]:
                    idx = self.index.get(state)
                    if idx is None:
                        idx = len(self.palette)
                        self.index[state] = idx
                        self.palette.append(state)
                    block_mapping.append(idx)
                block_lookup = np.asarray(block_mapping, dtype="<u4")

                source_lookup: np.ndarray | None = None
                if src_stream is not None:
                    src_mapping: list[int] = []
                    for sid in region.volume.source_id_table:
                        sidx = self.source_index.get(sid)
                        if sidx is None:
                            sidx = len(self.source_ids)
                            self.source_index[sid] = sidx
                            self.source_ids.append(sid)
                        src_mapping.append(sidx)
                    source_lookup = np.asarray(src_mapping, dtype="<u4")

                low = core.min - region.volume.region.min
                size = core.size
                # RegionVolume 内部の (y, z, x) 配列を直接参照し、halo は読み出さない。
                for y in range(size.y):
                    for z in range(size.z):
                        byte_offset = self._byte_offset(core.min.y + y, core.min.z + z, core.min.x)
                        row = region.volume._blocks[
                            low.y + y, low.z + z, low.x : low.x + size.x,
                        ]
                        stream.seek(byte_offset)
                        stream.write(block_lookup[row].tobytes())
                        if src_stream is not None and source_lookup is not None:
                            srow = region.volume._source_ids[
                                low.y + y, low.z + z, low.x : low.x + size.x,
                            ]
                            src_stream.seek(byte_offset)
                            src_stream.write(source_lookup[srow].tobytes())

                for key in keys:
                    tiles.setdefault(key, []).append(len(boxes))
                boxes.append(core)
                covered += core.volume
                del region

        if covered != self.bounds.volume:
            raise WorldForgeError("出力 core が全体範囲を被覆していません")
        self.complete = True

    def _byte_offset(self, y: int, z: int, x: int) -> int:
        size, low = self.bounds.size, self.bounds.min
        return (((y - low.y) * size.z + z - low.z) * size.x + x - low.x) * 4

    def rows(self) -> Iterator[np.ndarray]:
        if not self.complete:
            raise WorldForgeError("未完了の spool は読み出せません")
        with self.path.open("rb") as stream:
            width = self.bounds.size.x
            row_bytes = width * 4
            for _ in range(self.bounds.size.y * self.bounds.size.z):
                data = stream.read(row_bytes)
                if len(data) != row_bytes:
                    raise WorldForgeError("出力 spool の行が欠落しています")
                yield np.frombuffer(data, dtype="<u4")

    def source_rows(self) -> Iterator[np.ndarray]:
        if not self.complete:
            raise WorldForgeError("未完了の spool は読み出せません")
        if self.source_path is None:
            raise WorldForgeError("この spool は sourceId を保持していません")
        with self.source_path.open("rb") as stream:
            width = self.bounds.size.x
            row_bytes = width * 4
            for _ in range(self.bounds.size.y * self.bounds.size.z):
                data = stream.read(row_bytes)
                if len(data) != row_bytes:
                    raise WorldForgeError("出力 spool の sourceId 行が欠落しています")
                yield np.frombuffer(data, dtype="<u4")
