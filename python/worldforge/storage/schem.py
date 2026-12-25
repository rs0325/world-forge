"""Ported/Adapted from mc-blueprint/src/mcblueprint/exporters/schem.py (MIT License).

Volume / RegionSpool を受け取る純関数の Sponge Schematic v2 (``.schem``) エクスポータ。
既定 DataVersion は Minecraft 26.4.1 (5139)。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
from nbtlib import ByteArray, Compound, File, Int, IntArray, Short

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
MAX_SHORT = 32767


def encode_varint(value: int) -> Iterable[int]:
    """7 bit 単位の可変長整数エンコード（下位ビット先行）。"""
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            yield byte | 0x80
        else:
            yield byte
            return


def to_signed_byte(byte: int) -> int:
    return byte - 256 if byte > 127 else byte


def _encode_varints(values: np.ndarray) -> bytes:
    """添字の1行を、セル順を保つ可変長 byte 列へ変換する。"""
    if len(values) == 0:
        return b""
    maximum = int(values.max())
    if maximum < 128:
        return values.astype(np.uint8).tobytes()
    width = (maximum.bit_length() + 6) // 7
    lengths = np.ones(len(values), dtype=np.intp)
    for part in range(1, width):
        lengths += values >= (1 << (7 * part))
    starts = np.cumsum(lengths) - lengths
    packed = np.empty(int(lengths.sum()), dtype=np.uint8)
    for part in range(width):
        mask = lengths > part
        packed[starts[mask] + part] = (
            ((values[mask] >> (7 * part)) & 0x7F)
            | np.where(lengths[mask] > part + 1, 0x80, 0)
        )
    return packed.tobytes()


def export_schem(
    source: Volume | RegionSpool,
    out_path: str | Path,
    *,
    origin: Vec3 = Vec3(0, 0, 0),
    bounds: AABB | None = None,
    data_version: int = DEFAULT_DATA_VERSION,
    state_normalizer: Callable[[BlockState], BlockState] | None = None,
    max_memory_bytes: int | None = None,
) -> Path:
    """Volume または RegionSpool を Sponge Schematic v2 (``.schem``) へ純関数出力する。"""
    rows, resolved_bounds, palette = resolve_export_source(source, bounds)
    return export_schem_rows(
        rows,
        resolved_bounds,
        out_path,
        palette=palette,
        origin=origin,
        data_version=data_version,
        state_normalizer=state_normalizer,
        max_memory_bytes=max_memory_bytes,
    )


def export_schem_rows(
    rows: Iterable[np.ndarray],
    bounds: AABB,
    out_path: str | Path,
    *,
    palette: list[BlockState | None],
    origin: Vec3 = Vec3(0, 0, 0),
    data_version: int = DEFAULT_DATA_VERSION,
    state_normalizer: Callable[[BlockState], BlockState] | None = None,
    max_memory_bytes: int | None = None,
) -> Path:
    """Y/Z/X 順の行ストリームを Sponge Schematic v2 として書き出す。"""
    size = bounds.size
    if max(size.x, size.y, size.z) > MAX_SHORT:
        raise WorldForgeError(f"Structure too large for .schem: {size.x} x {size.y} x {size.z}")

    if max_memory_bytes is not None:
        width = max(1, (max(0, len(palette) - 1).bit_length() + 6) // 7)
        required = bounds.volume * width * 4 + size.x * 128 + len(palette) * 4096
        if required > max_memory_bytes:
            raise WorldForgeError("NBT 出力の作業配列がメモリ上限に収まりません")

    palette_index: dict[str, int] = {}
    palette_of: dict[BlockState, int] = {}

    def index_for(state: BlockState | None) -> int:
        resolved = AIR if state is None else state
        index = palette_of.get(resolved)
        if index is None:
            exported = state_normalizer(resolved) if state_normalizer is not None else resolved
            key = exported.to_string()
            index = palette_index.setdefault(key, len(palette_index))
            palette_of[resolved] = index
        return index

    data = bytearray()
    for row in remap_rows(rows, palette, index_for):
        data.extend(_encode_varints(row))

    offset = bounds.min - origin
    root = Compound(
        {
            "Version": Int(2),
            "DataVersion": Int(data_version),
            "Width": Short(size.x),
            "Height": Short(size.y),
            "Length": Short(size.z),
            "Offset": IntArray([offset.x, offset.y, offset.z]),
            "Palette": Compound({key: Int(i) for key, i in palette_index.items()}),
            "PaletteMax": Int(len(palette_index)),
            "BlockData": ByteArray(np.frombuffer(data, dtype=np.int8)),
            "Metadata": Compound(
                {
                    "WEOffsetX": Int(offset.x),
                    "WEOffsetY": Int(offset.y),
                    "WEOffsetZ": Int(offset.z),
                }
            ),
        }
    )
    return save_atomic_nbt(File(root, gzipped=True, root_name="Schematic"), Path(out_path))
