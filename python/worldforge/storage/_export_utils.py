"""Ported/Adapted from mc-blueprint/src/mcblueprint/exporters/base.py (MIT License).

静的エクスポータ共通の行イテレータ・パレット再写像・原子的 gzip NBT 保存ヘルパー。
"""

from __future__ import annotations

import gzip
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from nbtlib import File

from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.spool import RegionSpool
from worldforge.storage.volume import BlockVolume, RegionVolume, Volume

DEFAULT_MINECRAFT_VERSION = "26.4.1"
DEFAULT_DATA_VERSION = 5141


def indexed_rows(
    volume: Volume, bounds: AABB, palette: list[BlockState | None],
) -> Iterator[np.ndarray]:
    """完成 volume を Y/Z/X 順のパレット添字行として読む。"""
    if isinstance(volume, RegionVolume):
        if volume.region.contains(bounds.min) and volume.region.contains(bounds.max):
            lo = bounds.min - volume.region.min
            size = bounds.size
            for y in range(size.y):
                for z in range(size.z):
                    yield volume._blocks[
                        lo.y + y, lo.z + z, lo.x : lo.x + size.x,
                    ].astype(np.uint32, copy=False)
            return

    indices = {state: i for i, state in enumerate(palette)}
    for y in range(bounds.min.y, bounds.max.y + 1):
        for z in range(bounds.min.z, bounds.max.z + 1):
            yield np.fromiter(
                (
                    indices[volume.get(Vec3(x, y, z))]
                    for x in range(bounds.min.x, bounds.max.x + 1)
                ),
                dtype=np.uint32,
                count=bounds.size.x,
            )


def resolve_export_source(
    source: Volume | RegionSpool,
    bounds: AABB | None = None,
) -> tuple[Iterable[np.ndarray], AABB, list[BlockState | None]]:
    """Volume または RegionSpool から (rows, bounds, palette) を取り出す。"""
    if isinstance(source, RegionSpool):
        if not source.complete:
            raise WorldForgeError("未完了の RegionSpool は出力できません")
        if bounds is not None and bounds != source.bounds:
            raise WorldForgeError("RegionSpool 出力では bounds の部分指定は未対応です")
        return source.rows(), source.bounds, source.palette

    resolved_bounds = bounds if bounds is not None else source.bounds()
    if resolved_bounds is None:
        raise WorldForgeError("Nothing to export: no blocks were generated")
    palette: list[BlockState | None] = [None, *source.palette]
    return indexed_rows(source, resolved_bounds, palette), resolved_bounds, palette


def remap_rows(
    rows: Iterable[np.ndarray],
    palette: list[BlockState | None],
    index_for: Callable[[BlockState | None], int],
) -> Iterator[np.ndarray]:
    """セルを BlockState へ戻さず、初出順を保って出力パレットへ写像する。"""
    mapping = np.full(len(palette), -1, dtype=np.int64)
    for row in rows:
        mapped = mapping[row]
        if np.any(mapped < 0):
            keys, first = np.unique(row, return_index=True)
            for key in keys[np.argsort(first)]:
                if mapping[key] < 0:
                    mapping[key] = index_for(palette[key])
            mapped = mapping[row]
        yield mapped


def save_atomic_nbt(nbt: File, out_path: Path) -> Path:
    """圧縮・書込み成功後にのみ完成ファイルを置換する。例外時は既存ファイルを保つ。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out_path.name}-", dir=out_path.parent) as tmp:
        staged = Path(tmp) / "output"
        with gzip.open(staged, "wb", compresslevel=1) as stream:
            nbt.write(stream, byteorder=nbt.byteorder)
        staged.replace(out_path)
    return out_path
