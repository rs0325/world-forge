"""Ported/Adapted from mc-blueprint/src/mcblueprint/importers.py (MIT License).

Sponge Schematic (``.schem`` v1/v2/v3) および単一領域 Litematica (``.litematic``) の読み戻し。
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

import nbtlib

from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.storage.litematic import bits_for, unpack_bit_array
from worldforge.storage.volume import BlockVolume

AIR_IDS = frozenset({"minecraft:air", "minecraft:cave_air", "minecraft:void_air"})


@dataclass
class ImportedSchematic:
    volume: BlockVolume
    offset: Vec3
    data_version: int | None
    name: str | None = None


def read_schematic(path: str | Path, *, strict: bool = False) -> ImportedSchematic:
    """``.schem`` (Sponge v1/v2/v3) または単一領域 ``.litematic`` を BlockVolume へ読み戻す。"""
    path = Path(path)
    try:
        nbt = nbtlib.load(str(path))
    except FileNotFoundError:
        raise WorldForgeError(f"Schematic file not found: {path}") from None
    except Exception as exc:
        raise WorldForgeError(f"Cannot read {path}: {exc}") from exc

    suffix = path.suffix.lower()
    if suffix == ".litematic":
        return _decode_litematic(nbt, strict=strict).imported()
    if suffix in (".schem", ".schematic"):
        return _decode_schem(nbt, strict=strict).imported()
    raise WorldForgeError(f"Unsupported schematic extension {suffix!r} (use .schem or .litematic)")


def _iter_varints(data: Iterable[int], *, strict: bool = False) -> Iterator[int]:
    value, shift = 0, 0
    for byte in data:
        byte = int(byte) & 0xFF
        if strict and (shift >= 35 or (shift == 28 and byte & 0xF8)):
            raise WorldForgeError("BlockData に不正な varint があります")
        value |= (byte & 0x7F) << shift
        if byte & 0x80:
            shift += 7
        else:
            yield value
            value, shift = 0, 0
    if strict and shift:
        raise WorldForgeError("BlockData の varint が途中で終了しています")


def decode_varints(data: Iterable[int], *, strict: bool = False) -> list[int]:
    return list(_iter_varints(data, strict=strict))


def file_sha256(path: str | Path) -> str:
    """ファイル全体をメモリに常駐させず SHA-256 ダイジェストを算出する。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class _SchematicData:
    size: Vec3
    offset: Vec3
    palette: dict[int, BlockState]
    indices: list[int]
    data_version: int | None
    name: str | None = None

    def imported(self) -> ImportedSchematic:
        volume = _fill_volume(self.indices, self.palette, *self.size)
        return ImportedSchematic(volume, self.offset, self.data_version, self.name)


def _reject_attached_data(container: Any, target: str) -> None:
    for key in (
        "BlockEntities",
        "TileEntities",
        "Entities",
        "PendingBlockTicks",
        "PendingFluidTicks",
        "BlockTicks",
        "FluidTicks",
    ):
        if key in container and len(container[key]):
            raise WorldForgeError(f"保持できない付随データが含まれています: {target}.{key}")


def _integer(value: Any, target: str, *, strict: bool) -> int:
    if strict and not isinstance(value, Integral):
        raise WorldForgeError(f"{target} は整数である必要があります")
    return int(value)


def _validate_cells(size: Vec3, palette: dict[int, BlockState], indices: list[int]) -> None:
    if any(axis <= 0 for axis in size):
        raise WorldForgeError(f"宣言寸法は正の整数が必要です: {size}")
    expected = size.x * size.y * size.z
    if len(indices) != expected:
        raise WorldForgeError(f"セル数が宣言領域と一致しません: {len(indices)} != {expected}")
    if not palette or any(index < 0 for index in palette):
        raise WorldForgeError("palette が空か、不正な index を含んでいます")
    for index in indices:
        if index not in palette:
            raise WorldForgeError(f"Block index {index} is not in the palette")


def _decode_schem(nbt: Any, *, strict: bool = False) -> _SchematicData:
    root = nbt["Schematic"] if "Schematic" in nbt and "Version" not in nbt else nbt
    version = _integer(root.get("Version", 2), "Version", strict=strict)
    if version == 3:
        blocks = root["Blocks"]
        palette_tag, data_tag = blocks["Palette"], blocks["Data"]
    elif version in (1, 2):
        palette_tag, data_tag = root["Palette"], root["BlockData"]
    else:
        raise WorldForgeError(f"Unsupported Sponge schematic version {version}")

    if strict:
        _reject_attached_data(nbt, "root")
        _reject_attached_data(root, "Schematic")
        if version == 3:
            _reject_attached_data(blocks, "Schematic.Blocks")

    width, height, length = (
        _integer(root[key], key, strict=strict) for key in ("Width", "Height", "Length")
    )
    offset = (
        Vec3.from_seq([_integer(v, "Offset", strict=strict) for v in root["Offset"]])
        if "Offset" in root
        else Vec3(0, 0, 0)
    )
    palette = {
        _integer(index, f"Palette.{key}", strict=strict): BlockState.parse(str(key))
        for key, index in palette_tag.items()
    }
    if strict and not isinstance(data_tag, nbtlib.ByteArray):
        raise WorldForgeError("BlockData / Blocks.Data は ByteArray が必要です")

    indices = decode_varints(list(data_tag), strict=strict)
    expected = width * height * length
    if strict:
        if len(palette) != len(palette_tag):
            raise WorldForgeError("palette に重複 index があります")
        _validate_cells(Vec3(width, height, length), palette, indices)
    elif len(indices) < expected:
        raise WorldForgeError(f"Schematic block data is truncated ({len(indices)} < {expected})")

    data_version = (
        _integer(root["DataVersion"], "DataVersion", strict=strict)
        if "DataVersion" in root
        else None
    )
    return _SchematicData(Vec3(width, height, length), offset, palette, indices, data_version)


def _decode_litematic(nbt: Any, *, strict: bool = False) -> _SchematicData:
    regions = nbt["Regions"]
    if len(regions) != 1:
        raise WorldForgeError(
            f"Only single-region .litematic files are supported (found {len(regions)})"
        )
    name, region = next(iter(regions.items()))
    if strict:
        _reject_attached_data(nbt, "root")
        _reject_attached_data(region, f"Regions.{name}")

    size = Vec3(
        *(
            _integer(region["Size"][axis], f"Regions.{name}.Size.{axis}", strict=strict)
            for axis in ("x", "y", "z")
        )
    )
    position = Vec3(
        *(
            _integer(region["Position"][axis], f"Regions.{name}.Position.{axis}", strict=strict)
            for axis in ("x", "y", "z")
        )
    )
    origin = Vec3(
        position.x + (size.x + 1 if size.x < 0 else 0),
        position.y + (size.y + 1 if size.y < 0 else 0),
        position.z + (size.z + 1 if size.z < 0 else 0),
    )
    width, height, length = abs(size.x), abs(size.y), abs(size.z)

    palette: dict[int, BlockState] = {}
    for index, entry in enumerate(region["BlockStatePalette"]):
        props = entry.get("Properties") or {}
        state = BlockState(
            str(entry["Name"]), tuple(sorted((str(k), str(v)) for k, v in props.items()))
        )
        palette[index] = BlockState.parse(state.to_string()) if strict else state

    bits = bits_for(len(palette))
    if strict:
        expected_words = (width * height * length * bits + 63) // 64
        if len(region["BlockStates"]) != expected_words:
            raise WorldForgeError("BlockStates 長が宣言領域と一致しません")

    indices = unpack_bit_array(list(region["BlockStates"]), bits, width * height * length)
    if strict:
        _validate_cells(Vec3(width, height, length), palette, indices)

    data_version = (
        _integer(nbt["MinecraftDataVersion"], "MinecraftDataVersion", strict=strict)
        if "MinecraftDataVersion" in nbt
        else None
    )
    meta_name = (
        str(nbt["Metadata"]["Name"])
        if "Metadata" in nbt and "Name" in nbt["Metadata"]
        else None
    )
    return _SchematicData(
        Vec3(width, height, length), origin, palette, indices, data_version, meta_name or str(name)
    )


def _fill_volume(
    indices: list[int], palette: dict[int, BlockState], width: int, height: int, length: int
) -> BlockVolume:
    volume = BlockVolume()
    i = 0
    for y in range(height):
        for z in range(length):
            for x in range(width):
                state = palette.get(indices[i])
                i += 1
                if state is None:
                    raise WorldForgeError(f"Block index {indices[i - 1]} is not in the palette")
                if state.id in AIR_IDS:
                    continue
                volume.set(Vec3(x, y, z), state)
    return volume
