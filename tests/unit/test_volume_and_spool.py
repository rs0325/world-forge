"""volume (uint32 sourceId・クロップ整合) および RegionSpool (256x128x256 2GiB 上限) の単体テスト。"""

from __future__ import annotations

import ctypes
import gc
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from worldforge.model import AABB, BlockState, Vec3, WorldForgeError
from worldforge.storage import (
    BlockVolume,
    CellAttributes,
    RegionSpool,
    RegionTile,
    RegionVolume,
    SourceIdInterner,
    iter_tile_bounds,
)


def _get_peak_rss_bytes() -> int:
    """現在プロセスのピーク RSS（Windows: PeakWorkingSetSize、POSIX: ru_maxrss）をバイトで返す。"""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_current_process.restype = ctypes.c_void_p
        get_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        get_memory_info.restype = ctypes.c_int
        handle = get_current_process()
        if not get_memory_info(handle, ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return int(counters.PeakWorkingSetSize)

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    return int(usage.ru_maxrss) * 1024


def test_source_id_interner_and_block_volume_crop() -> None:
    interner = SourceIdInterner()
    assert interner.intern(None) == 0
    assert interner.resolve(0) is None
    c1 = interner.intern("cottage.s1.window_1")
    c2 = interner.intern("cottage.s1.door_1")
    assert c1 == 1
    assert c2 == 2
    assert interner.intern("cottage.s1.window_1") == c1
    assert interner.resolve(c2) == "cottage.s1.door_1"
    with pytest.raises(WorldForgeError):
        interner.intern("")

    vol = BlockVolume()
    stone = BlockState.parse("stone")
    planks = BlockState.parse("oak_planks")
    vol.set(Vec3(0, 0, 0), stone, source_id="cottage.base_1")
    vol.set(Vec3(2, 1, 2), planks, CellAttributes(role="wall"), source_id="cottage.s1.wall_1")
    vol.set(Vec3(5, 5, 5), stone, source_id="cottage.roof_1")

    assert vol.source_id_at(Vec3(2, 1, 2)) == "cottage.s1.wall_1"
    assert vol.source_code_at(Vec3(2, 1, 2)) > 0
    assert vol.source_id_at(Vec3(9, 9, 9)) is None

    cropped = vol.crop(AABB(Vec3(1, 0, 1), Vec3(3, 2, 3)))
    assert isinstance(cropped, RegionVolume)
    assert cropped.get(Vec3(2, 1, 2)) == planks
    assert cropped.attributes(Vec3(2, 1, 2)).role == "wall"
    assert cropped.source_id_at(Vec3(2, 1, 2)) == "cottage.s1.wall_1"
    assert cropped.source_id_table == (None, "cottage.s1.wall_1")
    assert cropped.get(Vec3(0, 0, 0)) is None


def test_region_volume_source_id_set_box_and_crop_consistency() -> None:
    bounds = AABB(Vec3(-4, 0, -4), Vec3(5, 5, 5))
    rv = RegionVolume(bounds)
    stone = BlockState.parse("stone_bricks")
    glass = BlockState.parse("glass_pane")
    oak = BlockState.parse("oak_log[axis=y]")

    rv.set_box(
        AABB(Vec3(-2, 0, -2), Vec3(2, 2, 2)),
        (stone,),
        None,
        CellAttributes(role="foundation"),
        source_id="cottage.foundation_1",
    )
    rv.set(Vec3(0, 1, 2), glass, CellAttributes(role="window"), source_id="cottage.s1.window_1")
    rv.set(Vec3(4, 4, 4), oak, source_id="cottage.outside_crop")

    assert rv.source_id_at(Vec3(-2, 0, -2)) == "cottage.foundation_1"
    assert rv.source_id_at(Vec3(0, 1, 2)) == "cottage.s1.window_1"
    assert rv.source_id_at(Vec3(4, 4, 4)) == "cottage.outside_crop"

    sub_box = AABB(Vec3(-1, 0, -1), Vec3(2, 2, 2))
    cropped = rv.crop(sub_box)
    for y in range(sub_box.min.y, sub_box.max.y + 1):
        for z in range(sub_box.min.z, sub_box.max.z + 1):
            for x in range(sub_box.min.x, sub_box.max.x + 1):
                p = Vec3(x, y, z)
                assert cropped.get(p) == rv.get(p)
                assert cropped.attributes(p) == rv.attributes(p)
                assert cropped.source_id_at(p) == rv.source_id_at(p)
    # クロップ外にしかない sourceId は新テーブルへ引き継がれない
    assert "cottage.outside_crop" not in cropped.source_id_table

    with pytest.raises(WorldForgeError):
        rv.crop(AABB(Vec3(-5, 0, 0), Vec3(0, 1, 1)))


def test_region_spool_256x128x256_streaming_and_rss_under_2gib(tmp_path: Path) -> None:
    """256x128x256 (8,388,608 セル) を 64x128x64 の 16 タイルでストリーミング書出しし、
    sourceId 保持とピーク RSS < 2 GiB を検証する。"""
    bounds = AABB(Vec3(0, 0, 0), Vec3(255, 127, 255))
    stone = BlockState.parse("stone")
    grass = BlockState.parse("grass_block")
    tiles = list(iter_tile_bounds(bounds, tile_x=64, tile_z=64))
    assert len(tiles) == 16

    def generate_tiles() -> Iterator[RegionTile]:
        for idx, core in enumerate(tiles):
            rv = RegionVolume(core)
            # 各タイルに地表2層と sourceId を一括書込み
            ground_box = AABB(
                Vec3(core.min.x, 0, core.min.z),
                Vec3(core.max.x, 1, core.max.z),
            )
            rv.set_box(ground_box, (stone,), None, source_id=f"terrain.tile_{idx}")
            top_box = AABB(
                Vec3(core.min.x, 2, core.min.z),
                Vec3(core.max.x, 2, core.max.z),
            )
            rv.set_box(top_box, (grass,), None, source_id=f"terrain.top_{idx}")
            yield RegionTile(core=core, volume=rv)

    spool_path = tmp_path / "world_256.spool"
    spool = RegionSpool(spool_path, bounds, store_sources=True)
    spool.write(generate_tiles())
    gc.collect()

    assert spool.complete
    assert spool_path.stat().st_size == bounds.volume * 4
    assert spool.source_path is not None
    assert spool.source_path.stat().st_size == bounds.volume * 4

    # 先頭3層 (y=0,1,2) のブロックと sourceId をストリーミング読戻し検証
    row_iter = spool.rows()
    src_iter = spool.source_rows()
    stone_idx = spool.index[stone]
    grass_idx = spool.index[grass]

    y0_z0 = next(row_iter)
    y0_z0_src = next(src_iter)
    assert len(y0_z0) == 256
    assert int(y0_z0[0]) == stone_idx
    assert int(y0_z0[255]) == stone_idx
    assert spool.resolve_source_id(int(y0_z0_src[0])) == "terrain.tile_0"
    assert spool.resolve_source_id(int(y0_z0_src[64])) == "terrain.tile_1"
    assert spool.resolve_source_id(int(y0_z0_src[192])) == "terrain.tile_3"

    # y=2 の先頭行までスキップ (2 * 256 - 1 行スキップ)
    for _ in range(2 * 256 - 1):
        next(row_iter)
        next(src_iter)
    y2_z0 = next(row_iter)
    y2_z0_src = next(src_iter)
    assert np.all(y2_z0 == grass_idx)
    assert spool.resolve_source_id(int(y2_z0_src[0])) == "terrain.top_0"

    peak_rss_bytes = _get_peak_rss_bytes()
    peak_rss_mib = peak_rss_bytes / (1024 * 1024)
    print(f"[MEASURED] 256x128x256 RegionSpool peak RSS = {peak_rss_mib:.1f} MiB")
    assert peak_rss_bytes < 2 * 1024 * 1024 * 1024
    # 2 GiB を大きく下回ること（実測目安 512 MiB 未満）
    assert peak_rss_mib < 512.0


def test_region_spool_rejects_overlap_and_uncovered(tmp_path: Path) -> None:
    bounds = AABB(Vec3(0, 0, 0), Vec3(7, 3, 7))
    half1 = AABB(Vec3(0, 0, 0), Vec3(4, 3, 7))
    half2 = AABB(Vec3(4, 0, 0), Vec3(7, 3, 7))  # x=4 が重複

    spool = RegionSpool(tmp_path / "overlap.spool", bounds)
    with pytest.raises(WorldForgeError, match="重複"):
        spool.write([RegionTile(half1, RegionVolume(half1)), RegionTile(half2, RegionVolume(half2))])

    partial = AABB(Vec3(0, 0, 0), Vec3(3, 3, 7))
    spool2 = RegionSpool(tmp_path / "partial.spool", bounds)
    with pytest.raises(WorldForgeError, match="被覆"):
        spool2.write([RegionTile(partial, RegionVolume(partial))])
