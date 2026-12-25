""".schem (Sponge v2/v3) および .litematic (v6) の双方向往復一致テスト。"""

from __future__ import annotations

import gzip
from pathlib import Path

import nbtlib
import numpy as np
import pytest
from nbtlib import ByteArray, Compound, File, Int, IntArray, Short

from worldforge.model import AABB, BlockState, Vec3
from worldforge.storage import (
    DEFAULT_DATA_VERSION,
    BlockVolume,
    RegionSpool,
    RegionTile,
    RegionVolume,
    export_litematic,
    export_schem,
    iter_tile_bounds,
    pack_bit_array,
    read_schematic,
    unpack_bit_array,
)


def _sample_volume() -> BlockVolume:
    vol = BlockVolume()
    # 複数状態・プロパティ付き・多品種パレット（ビット幅境界・varint 検証用）
    states = [
        BlockState.parse("stone_bricks"),
        BlockState.parse("oak_stairs[facing=north,half=bottom,shape=outer_left]"),
        BlockState.parse("oak_door[facing=south,half=lower,hinge=right,open=false]"),
        BlockState.parse("chest[facing=east,type=left]"),
        BlockState.parse("waxed_oxidized_copper"),
        BlockState.parse("glass_pane[east=true,north=false,south=false,west=true]"),
    ]
    for i, state in enumerate(states):
        vol.set(Vec3(10 + i, 2, -5 + (i % 3)), state, source_id=f"house.part_{i}")
    # 空間を広げた配置（間に空気セルを含む）
    vol.set(Vec3(18, 5, 0), BlockState.parse("lantern[hanging=true]"), source_id="house.lantern_1")
    return vol


def test_schem_v2_roundtrip_with_mc_26_4_1_data_version(tmp_path: Path) -> None:
    vol = _sample_volume()
    out = tmp_path / "house.schem"
    export_schem(vol, out, origin=Vec3(10, 2, -5))

    imported = read_schematic(out, strict=True)
    assert imported.data_version == DEFAULT_DATA_VERSION == 5141
    assert imported.offset == Vec3(0, 0, 0)

    bounds = vol.bounds()
    assert bounds is not None
    assert len(imported.volume) == len(vol)
    for pos, state in vol:
        rel = pos - bounds.min
        assert imported.volume.get(rel) == state


def test_litematic_v6_roundtrip_and_64bit_boundary_packing(tmp_path: Path) -> None:
    # 64bit 境界を跨ぐ非2冪ビット幅 (3, 5, 6, 7, 9 bits) を網羅検証
    for bits in (2, 3, 5, 6, 7, 9):
        max_val = (1 << bits) - 1
        values = [(i * 37 + 11) % (max_val + 1) for i in range(500)]
        packed = pack_bit_array(values, bits)
        unpacked = unpack_bit_array(packed.tolist(), bits, len(values))
        assert unpacked == values

    vol = _sample_volume()
    out = tmp_path / "house.litematic"
    export_litematic(
        vol,
        out,
        name="SmallHouse",
        author="WorldForgeTest",
        origin=Vec3(10, 2, -5),
    )

    imported = read_schematic(out, strict=True)
    assert imported.data_version == DEFAULT_DATA_VERSION == 5141
    assert imported.name == "SmallHouse"
    assert imported.offset == Vec3(0, 0, 0)

    bounds = vol.bounds()
    assert bounds is not None
    assert len(imported.volume) == len(vol)
    for pos, state in vol:
        rel = pos - bounds.min
        assert imported.volume.get(rel) == state


def test_varint_large_palette_over_128_roundtrip(tmp_path: Path) -> None:
    """パレット数 > 128（varint 2バイト）での .schem / .litematic 往復一致を検証。"""
    vol = BlockVolume()
    for i in range(140):
        vol.set(Vec3(i % 20, i // 20, 0), BlockState.parse(f"test_mod:block_{i}"))

    schem_path = tmp_path / "many.schem"
    lite_path = tmp_path / "many.litematic"
    export_schem(vol, schem_path)
    export_litematic(vol, lite_path)

    imp_s = read_schematic(schem_path, strict=True)
    imp_l = read_schematic(lite_path, strict=True)
    assert len(imp_s.volume) == 140
    assert len(imp_l.volume) == 140
    for pos, state in vol:
        assert imp_s.volume.get(pos) == state
        assert imp_l.volume.get(pos) == state


def test_export_from_region_spool_to_schem_and_litematic(tmp_path: Path) -> None:
    bounds = AABB(Vec3(0, 0, 0), Vec3(7, 3, 7))
    stone = BlockState.parse("stone")
    brick = BlockState.parse("bricks")

    tiles = []
    for core in iter_tile_bounds(bounds, tile_x=4, tile_z=4):
        rv = RegionVolume(core)
        rv.set_box(AABB(core.min, Vec3(core.max.x, 0, core.max.z)), (stone,), None)
        rv.set(Vec3(core.min.x, 1, core.min.z), brick)
        tiles.append(RegionTile(core=core, volume=rv))

    spool = RegionSpool(tmp_path / "mini.spool", bounds)
    spool.write(tiles)

    schem_out = tmp_path / "from_spool.schem"
    lite_out = tmp_path / "from_spool.litematic"
    export_schem(spool, schem_out)
    export_litematic(spool, lite_out)

    imp_s = read_schematic(schem_out, strict=True)
    imp_l = read_schematic(lite_out, strict=True)
    assert imp_s.data_version == 5141
    assert imp_l.data_version == 5141
    assert len(imp_s.volume) == 64 + 4
    assert len(imp_l.volume) == 64 + 4
    assert imp_s.volume.get(Vec3(4, 1, 4)) == brick
    assert imp_l.volume.get(Vec3(4, 1, 4)) == brick


def test_read_sponge_v3_schematic(tmp_path: Path) -> None:
    """Sponge v3 形式（Schematic.Blocks.{Palette, Data}）の読み戻しを検証。"""
    root = Compound(
        {
            "Schematic": Compound(
                {
                    "Version": Int(3),
                    "DataVersion": Int(5141),
                    "Width": Short(2),
                    "Height": Short(1),
                    "Length": Short(1),
                    "Offset": IntArray([1, 2, 3]),
                    "Blocks": Compound(
                        {
                            "Palette": Compound(
                                {"minecraft:air": Int(0), "minecraft:deepslate": Int(1)}
                            ),
                            "Data": ByteArray(np.array([0, 1], dtype=np.int8)),
                        }
                    ),
                }
            )
        }
    )
    path = tmp_path / "v3.schem"
    with gzip.open(path, "wb") as stream:
        File(root, gzipped=True, root_name="").write(stream)

    imported = read_schematic(path, strict=True)
    assert imported.data_version == 5141
    assert imported.offset == Vec3(1, 2, 3)
    assert imported.volume.get(Vec3(0, 0, 0)) is None
    assert imported.volume.get(Vec3(1, 0, 0)) == BlockState.parse("minecraft:deepslate")
