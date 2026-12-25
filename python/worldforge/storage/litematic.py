"""Ported/Adapted from mc-blueprint/src/mcblueprint/exporters/litematic.py (MIT License).

Volume / RegionSpool を受け取る純関数の Litematica v6 (``.litematic``) エクスポータ。
64bit 境界跨ぎビットパックおよび Minecraft 26.4.1 (DataVersion 5141) に対応。
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np
from nbtlib import Compound, File, Int, List, Long, LongArray, String

from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage._export_utils import (
    DEFAULT_DATA_VERSION,
    remap_rows,
    resolve_export_source,
    save_atomic_nbt,
)
from worldforge.storage.spool import RegionSpool
from worldforge.storage.volume import Volume

AIR = BlockState.parse("minecraft:air")
LITEMATIC_VERSION = 6
REGION_NAME = "Main"


def pack_bit_array(values: Sequence[int] | np.ndarray, bits: int) -> np.ndarray:
    """64bit ワード境界をまたぐ Litematica ビットパックを行い、符号付き int64 配列を返す。"""
    total_bits = len(values) * bits
    longs = np.zeros(math.ceil(total_bits / 64), dtype=np.uint64)
    bits_u64 = np.uint64(bits)
    word_bits = np.uint64(64)
    for start in range(0, len(values), 65536):
        chunk = np.asarray(values[start : start + 65536], dtype=np.uint64)
        positions = np.arange(start, start + len(chunk), dtype=np.uint64) * bits_u64
        words = positions // word_bits
        offsets = positions % word_bits
        np.bitwise_or.at(longs, words, chunk << offsets)
        crossing = offsets + bits_u64 > word_bits
        if np.any(crossing):
            np.bitwise_or.at(
                longs,
                words[crossing] + np.uint64(1),
                chunk[crossing] >> (word_bits - offsets[crossing]),
            )
    return longs.view(np.int64)


def unpack_bit_array(longs: Sequence[int], bits: int, count: int) -> list[int]:
    """``pack_bit_array`` の逆変換。"""
    return list(iter_bit_array(longs, bits, count))


def iter_bit_array(longs: Sequence[int], bits: int, count: int) -> Iterator[int]:
    """元配列を複製せず、64bit 境界をまたぐ Litematica 添字を順に復号する。"""
    mask = (1 << bits) - 1
    for index in range(count):
        start = index * bits
        word, offset = divmod(start, 64)
        value = (int(longs[word]) & 0xFFFFFFFFFFFFFFFF) >> offset
        end_word = (start + bits - 1) // 64
        if end_word != word:
            value |= (int(longs[end_word]) & 0xFFFFFFFFFFFFFFFF) << (64 - offset)
        yield value & mask


def bits_for(palette_size: int) -> int:
    return max(2, (palette_size - 1).bit_length())


def _vec_compound(v: Vec3) -> Compound:
    return Compound({"x": Int(v.x), "y": Int(v.y), "z": Int(v.z)})


def _state_compound(state: BlockState) -> Compound:
    entry = Compound({"Name": String(state.id)})
    if state.properties:
        entry["Properties"] = Compound({k: String(v) for k, v in state.properties})
    return entry


def export_litematic(
    source: Volume | RegionSpool,
    out_path: str | Path,
    *,
    name: str = "WorldForge",
    author: str = "WorldForge",
    description: str = "",
    origin: Vec3 = Vec3(0, 0, 0),
    bounds: AABB | None = None,
    data_version: int = DEFAULT_DATA_VERSION,
    state_normalizer: Callable[[BlockState], BlockState] | None = None,
    max_memory_bytes: int | None = None,
) -> Path:
    """Volume または RegionSpool を Litematica v6 (``.litematic``) へ純関数出力する。"""
    rows, resolved_bounds, palette = resolve_export_source(source, bounds)
    return export_litematic_rows(
        rows,
        resolved_bounds,
        out_path,
        palette=palette,
        name=name,
        author=author,
        description=description,
        origin=origin,
        data_version=data_version,
        state_normalizer=state_normalizer,
        max_memory_bytes=max_memory_bytes,
    )


def export_litematic_rows(
    rows: Iterable[np.ndarray],
    bounds: AABB,
    out_path: str | Path,
    *,
    palette: list[BlockState | None],
    name: str = "WorldForge",
    author: str = "WorldForge",
    description: str = "",
    origin: Vec3 = Vec3(0, 0, 0),
    data_version: int = DEFAULT_DATA_VERSION,
    state_normalizer: Callable[[BlockState], BlockState] | None = None,
    max_memory_bytes: int | None = None,
) -> Path:
    """Y/Z/X 順の行ストリームを単一領域 Litematica v6 として書き出す。"""
    size = bounds.size
    if max_memory_bytes is not None:
        packed = ((bounds.volume * bits_for(len(palette) + 1) + 63) // 64) * 8
        required = (
            bounds.volume * 4
            + packed * 3
            + 128 * (min(bounds.volume, 65536) + size.x)
            + len(palette) * 4096
        )
        if required > max_memory_bytes:
            raise WorldForgeError("NBT 出力の作業配列がメモリ上限に収まりません")

    input_palette = palette
    out_palette: list[BlockState] = [AIR]
    palette_of: dict[BlockState, int] = {AIR: 0}

    def index_for(state: BlockState | None) -> int:
        resolved = AIR if state is None else state
        index = palette_of.get(resolved)
        if index is None:
            exported = state_normalizer(resolved) if state_normalizer is not None else resolved
            index = len(out_palette)
            out_palette.append(exported)
            palette_of[resolved] = index
        return index

    indices = np.empty(bounds.volume, dtype=np.uint32)
    non_air = 0
    cursor = 0
    for row in remap_rows(rows, input_palette, index_for):
        indices[cursor : cursor + len(row)] = row
        cursor += len(row)
        non_air += int(np.count_nonzero(row))

    bits = bits_for(len(out_palette))
    now = Long(int(time.time() * 1000))
    region = Compound(
        {
            "Position": _vec_compound(bounds.min - origin),
            "Size": _vec_compound(size),
            "BlockStatePalette": List[Compound]([_state_compound(s) for s in out_palette]),
            "BlockStates": LongArray(pack_bit_array(indices, bits)),
            "TileEntities": List[Compound]([]),
            "Entities": List[Compound]([]),
            "PendingBlockTicks": List[Compound]([]),
            "PendingFluidTicks": List[Compound]([]),
        }
    )
    root = Compound(
        {
            "MinecraftDataVersion": Int(data_version),
            "Version": Int(LITEMATIC_VERSION),
            "Metadata": Compound(
                {
                    "Name": String(name),
                    "Author": String(author),
                    "Description": String(description),
                    "RegionCount": Int(1),
                    "TotalVolume": Int(size.x * size.y * size.z),
                    "TotalBlocks": Int(non_air),
                    "EnclosingSize": _vec_compound(size),
                    "TimeCreated": now,
                    "TimeModified": now,
                }
            ),
            "Regions": Compound({REGION_NAME: region}),
        }
    )
    return save_atomic_nbt(File(root, gzipped=True, root_name=""), Path(out_path))
