"""MC 26.4.1 純 Python バニラプロトコルブリッジ単体テスト＋規模ベンチマークスモーク。

以下を網羅的に検証する:
- protocol 779 低レベルコーデック（VarInt/VarLong/BlockPos/SectionPos/ChunkPos/zlib フレーミング/UUID v3）
- MC 26.4.1 チャンク復号（nonEmpty+fluid 4B / Strategy$1 states / Strategy$3 4096要素 biomes / SimpleBitStorage）
- 無名ルート NetworkNBT・型保持正規化 SNBT・32,767 文字分割コマンド＆事前保護
- diff.py MC 26.4.1 BlockEntity 判定補完
- X 方向連続 /fill 合体（順序厳守・境界条件）
- ループバックアドレス強制・不正オプション拒否
- モック MC 26.4.1 TCP サーバー上の 3 相適用・tellraw バリア・既存 forceload 保全・
  ForgetLevelChunk 再訪鮮度・負座標・失敗照合・通信断 failed_ops・安全 Undo
- benchmark.py 10^3 / 10^4 セルスモーク
"""

from __future__ import annotations

import io
import json
import re
import socket
import struct
import threading
import uuid
from pathlib import Path
from typing import Any

import nbtlib
import pytest
from nbtlib import Byte, ByteArray, Compound, Double, Float, Int, IntArray, List, Long, LongArray, Short, String

from worldforge.bridge import (
    AIR,
    DEFAULT_TICK_BUDGET_MS,
    MAX_CHAT_COMMAND_UTF16_LEN,
    MC_DATA_VERSION,
    MC_PROTOCOL_VERSION,
    BlockOp,
    BlockStateRegistry,
    BridgeConnectionError,
    ChunkCache,
    FillRun,
    LiveSessionManager,
    LiveWorldBridge,
    SimulatedMinecraftBridge,
    UndoJournal,
    UnsafeBlockEntityOverwriteError,
    VanillaProtocolBridge,
    build_setblock_commands,
    can_restore_be_via_commands,
    coalesce_x_runs,
    format_markdown_table,
    generate_mixed_scene,
    is_block_entity,
    iter_chunk_tiles,
    normalize_be_nbt,
    offline_uuid_v3,
    read_network_nbt_compound,
    read_network_nbt_tag,
    run_benchmark_suite,
    serialize_canonical_snbt,
    utf16_len,
    validate_loopback_host,
    write_network_nbt_tag,
)
from worldforge.bridge.mc_protocol_26_4_1 import (
    PKT_CFG_CB_FINISH,
    PKT_CFG_CB_REGISTRY_DATA,
    PKT_CFG_CB_SELECT_KNOWN_PACKS,
    PKT_CFG_SB_FINISH,
    PKT_CFG_SB_SELECT_KNOWN_PACKS,
    PKT_LOGIN_CB_APPLY_OPTIONS,
    PKT_LOGIN_CB_COMPRESSION,
    PKT_LOGIN_CB_FINISHED,
    PKT_LOGIN_SB_ACKNOWLEDGED,
    PKT_LOGIN_SB_OPTIONS_APPLIED,
    PKT_PLAY_CB_BLOCK_UPDATE,
    PKT_PLAY_CB_BUNDLE_DELIMITER,
    PKT_PLAY_CB_CHUNK_BATCH_FINISHED,
    PKT_PLAY_CB_CHUNK_BATCH_START,
    PKT_PLAY_CB_FORGET_LEVEL_CHUNK,
    PKT_PLAY_CB_LEVEL_CHUNK_WITH_LIGHT,
    PKT_PLAY_CB_LOGIN,
    PKT_PLAY_CB_PLAYER_POSITION,
    PKT_PLAY_CB_SECTION_BLOCKS_UPDATE,
    PKT_PLAY_CB_SYSTEM_CHAT,
    PKT_PLAY_CB_TAG_QUERY,
    PKT_PLAY_SB_ACCEPT_TELEPORTATION,
    PKT_PLAY_SB_BLOCK_ENTITY_TAG_QUERY,
    PKT_PLAY_SB_CHAT_COMMAND,
    PKT_PLAY_SB_CHUNK_BATCH_RECEIVED,
    BufReader,
    BufWriter,
    _recv_exact,
    _recv_varint,
    decode_block_pos,
    decode_chunk_pos,
    decode_section_pos,
    decode_section_relative_pos,
    encode_block_pos,
    encode_varint,
    frame_packet,
    pack_simple_bit_storage,
    parse_level_chunk_with_light,
    parse_section_blocks_update_packet,
    unframe_packet_body,
)
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume


# ---------------------------------------------------------------------------
# 1. protocol 779 コーデック & チャンク復号テスト
# ---------------------------------------------------------------------------


def test_protocol_779_primitive_codecs_and_compression_framing() -> None:
    """VarInt/VarLong/座標パック/zlib フレーミング/offline UUID v3 の往復を検証する。"""
    for val in (0, 1, 127, 128, 16383, 16384, 779, 5141, -1, -64, -2147483648, 2147483647):
        w = BufWriter()
        w.write_varint(val)
        assert BufReader(w.to_bytes()).read_varint() == val

    for pos in (Vec3(0, 0, 0), Vec3(123, 64, -456), Vec3(-33554432, -64, 33554431), Vec3(-1, -1, -1)):
        raw = encode_block_pos(pos)
        assert decode_block_pos(raw) == pos

    # ChunkPos i64: low32=x, high32=z（負座標含む）
    for cx, cz in ((0, 0), (5, -7), (-1, -1), (-1234, 5678)):
        raw = (cx & 0xFFFFFFFF) | ((cz & 0xFFFFFFFF) << 32)
        assert decode_chunk_pos(raw) == (cx, cz)

    # SectionPos i64
    for sx, sy, sz in ((0, 0, 0), (-2, -4, 3), (100, 15, -50)):
        raw = ((sx & 0x3FFFFF) << 42) | ((sz & 0x3FFFFF) << 20) | (sy & 0xFFFFF)
        assert decode_section_pos(raw) == (sx, sy, sz)

    # SectionRelative short: (x<<8)|(z<<4)|y
    assert decode_section_relative_pos((5 << 8) | (11 << 4) | 3) == (5, 3, 11)

    # 非圧縮 & zlib 圧縮フレーミング（閾値未満・閾値以上）
    small_payload = b"hello"
    large_payload = b"A" * 512
    for threshold, payload in ((-1, small_payload), (256, small_payload), (256, large_payload)):
        framed = frame_packet(47, payload, compression_threshold=threshold)
        r = BufReader(framed)
        frame_len = r.read_varint()
        body = r.read_bytes(frame_len)
        pkt_id, decoded = unframe_packet_body(body, compression_threshold=threshold)
        assert pkt_id == 47
        assert decoded == payload

    # offline_uuid_v3 は RFC4122 v3 かつ決定的
    u1 = offline_uuid_v3("WorldForgeBot")
    u2 = offline_uuid_v3("WorldForgeBot")
    assert u1 == u2
    assert u1.version == 3


def _build_chunk_section_bytes(
    block_ids: list[int],
    *,
    state_bits: int,
    biome_bits: int,
) -> bytes:
    """MC 26.4.1 ``LevelChunkSection`` (nonEmpty + fluid + Strategy$1 states + Strategy$3 4096 biomes) を構築。"""
    assert len(block_ids) == 4096
    w = BufWriter()
    non_empty = sum(1 for sid in block_ids if sid != 0)
    w.write_i16(non_empty)
    w.write_i16(0)  # fluidCount

    # BlockStates (Strategy$1: 0->Single, 1..4->4bit, 5..8->bits, >=9->direct)
    w.write_u8(state_bits)
    if state_bits == 0:
        w.write_varint(block_ids[0])
    elif state_bits <= 8:
        palette = list(dict.fromkeys(block_ids))
        idx_map = {v: i for i, v in enumerate(palette)}
        w.write_varint(len(palette))
        for p in palette:
            w.write_varint(p)
        storage_bits = 4 if state_bits <= 4 else state_bits
        words = pack_simple_bit_storage([idx_map[v] for v in block_ids], storage_bits)
        for word in words:
            w.write_bytes(struct.pack(">Q", word))
    else:
        words = pack_simple_bit_storage(block_ids, state_bits)
        for word in words:
            w.write_bytes(struct.pack(">Q", word))

    # Biomes (Strategy$3: 4096要素, 1..8bit 切り上げなし, VarInt長なし固定長u64[])
    w.write_u8(biome_bits)
    if biome_bits == 0:
        w.write_varint(1)
    elif biome_bits <= 8:
        w.write_varint(2)
        w.write_varint(0)
        w.write_varint(1)
        words = pack_simple_bit_storage([i & 1 for i in range(4096)], biome_bits)
        for word in words:
            w.write_bytes(struct.pack(">Q", word))
    else:
        words = pack_simple_bit_storage([0] * 4096, biome_bits)
        for word in words:
            w.write_bytes(struct.pack(">Q", word))

    return w.to_bytes()


def test_chunk_26_4_1_paletted_containers_and_forget_cache() -> None:
    """26.4.1 チャンクセクション（0bit / 2->4bit / 5bit / 15bit direct + 1bit/2bit 4096要素バイオーム）を復号する。"""
    # 4 セクション (min_y=0, height=64): 各方式を混在させる
    s0_ids = [0] * 4096  # SingleValue (0 bit)
    s1_ids = [0] * 4096  # Indirect 2bit -> 4bit rounded (states), 1bit biomes (切り上げなし!)
    s1_ids[(3 << 8) | (7 << 4) | 2] = 10
    s1_ids[(15 << 8) | (15 << 4) | 15] = 20

    s2_ids = [(i % 20) + 1 for i in range(4096)]  # Indirect 5bit (20種類), 3bit biomes
    s3_ids = [((i * 37) % 1000) for i in range(4096)]  # Direct 15bit, 0bit biomes

    chunk_buf = (
        _build_chunk_section_bytes(s0_ids, state_bits=0, biome_bits=0)
        + _build_chunk_section_bytes(s1_ids, state_bits=2, biome_bits=1)
        + _build_chunk_section_bytes(s2_ids, state_bits=5, biome_bits=3)
        + _build_chunk_section_bytes(s3_ids, state_bits=15, biome_bits=0)
    )

    pkt = BufWriter()
    pkt.write_i32(-2)  # 負チャンク cx=-2
    pkt.write_i32(-1)  # 負チャンク cz=-1
    pkt.write_varint(1)  # 1 heightmap
    pkt.write_varint(1)  # type
    pkt.write_varint(2)  # 2 longs
    pkt.write_i64(0)
    pkt.write_i64(0)
    pkt.write_varint(len(chunk_buf))
    pkt.write_bytes(chunk_buf)
    pkt.write_varint(0)  # 0 block entities
    pkt.write_bytes(b"\x00\x00\x00\x00")  # dummy light update tail

    col = parse_level_chunk_with_light(pkt.to_bytes(), min_y=0, height=64)
    assert (col.cx, col.cz) == (-2, -1)
    assert col.get_state_id(0, 0, 0) == 0
    assert col.get_state_id(2, 16 + 3, 7) == 10
    assert col.get_state_id(15, 16 + 15, 15) == 20
    assert col.get_state_id(5, 32 + 1, 2) == s2_ids[(1 << 8) | (2 << 4) | 5]
    assert col.get_state_id(9, 48 + 4, 6) == s3_ids[(4 << 8) | (6 << 4) | 9]

    # ChunkCache + SectionBlocksUpdate + ForgetLevelChunk（負座標）
    cache = ChunkCache()
    cache.put_chunk(col)
    world_pos = Vec3(-2 * 16 + 2, 19, -1 * 16 + 7)
    assert cache.get_state_id(world_pos) == 10

    sec_pkt = BufWriter()
    sec_pos_long = ((-2 & 0x3FFFFF) << 42) | ((-1 & 0x3FFFFF) << 20) | (1 & 0xFFFFF)
    sec_pkt.write_u64(sec_pos_long)
    sec_pkt.write_varint(1)
    rel = (2 << 8) | (7 << 4) | 3  # lx=2, lz=7, ly=3
    sec_pkt.write_varlong((99 << 12) | rel)
    sx, sy, sz, updates = parse_section_blocks_update_packet(sec_pkt.to_bytes())
    cache.update_section_blocks(sx, sy, sz, updates)
    assert cache.get_state_id(world_pos) == 99

    cache.forget_chunk(-2, -1)
    assert cache.has_chunk(-2, -1) is False
    assert cache.get_state_id(world_pos) is None


# ---------------------------------------------------------------------------
# 2. 無名ルート NetworkNBT・型保持正規化 SNBT・32,767 文字分割＆保護
# ---------------------------------------------------------------------------


def test_network_nbt_and_canonical_typed_snbt_roundtrip(tmp_path: Path) -> None:
    """無名ルート NetworkNBT の全主要型と ``{"snbt": "..."}`` 正規化・JSON 保存往復を検証する。"""
    # 0x00 -> None
    assert read_network_nbt_compound(io.BytesIO(b"\x00")) is None
    assert write_network_nbt_tag(None) == b"\x00"

    # String ルート（SystemChat 用）
    raw_str = write_network_nbt_tag(String("hello"))
    assert raw_str[0] == 0x08
    assert read_network_nbt_tag(io.BytesIO(raw_str)) == String("hello")

    # 全型入り Compound（無名ルート: 先頭 0x0a の直後にフィールドが続く）
    tag = Compound(
        {
            "b": Byte(1),
            "s": Short(-12),
            "i": Int(123456),
            "l": Long(9876543210),
            "f": Float(1.5),
            "d": Double(2.25),
            "ba": ByteArray([1, -2, 3]),
            "ia": IntArray([10, -20, 30]),
            "la": LongArray([100, -200]),
            "Items": List[Compound](
                [Compound({"Slot": Byte(0), "id": String("minecraft:diamond"), "count": Int(7)})]
            ),
            "x": Int(1),
            "y": Int(2),
            "z": Int(3),
            "id": String("minecraft:chest"),
        }
    )
    wire = write_network_nbt_tag(tag)
    assert wire[0] == 0x0A
    parsed = read_network_nbt_compound(io.BytesIO(wire))
    assert parsed == tag

    # 正規化（x/y/z/id 除外、型サフィックス保持、JSON 往復一致）
    norm = normalize_be_nbt(parsed)
    assert norm is not None
    assert set(norm.keys()) == {"snbt"}
    snbt = norm["snbt"]
    assert "b:1b" in snbt
    assert "s:-12s" in snbt
    assert "l:9876543210L" in snbt
    assert "ba:[B;1b,-2b,3b]" in snbt
    assert "ia:[I;10,-20,30]" in snbt
    assert "la:[L;100L,-200L]" in snbt
    assert "Slot:0b" in snbt
    assert "count:7" in snbt
    assert '"id":"minecraft:chest"' not in snbt

    # 空 Compound / メタデータのみは None
    assert normalize_be_nbt(Compound({})) is None
    assert normalize_be_nbt(Compound({"x": Int(0), "y": Int(0), "z": Int(0), "id": String("minecraft:chest")})) is None

    # Python Mapping からの Items 正規化（Slot->Byte, Count->count）が NetworkNBT 側と完全一致
    py_nbt = {"Items": [{"id": "minecraft:diamond", "Count": 7, "Slot": 0}]}
    tag_nbt = Compound({"Items": List[Compound]([Compound({"Slot": Byte(0), "count": Int(7), "id": String("minecraft:diamond")})])})
    assert normalize_be_nbt(py_nbt) == normalize_be_nbt(tag_nbt)

    # JSON 保存往復（UndoJournal 互換）
    dumped = json.loads(json.dumps(norm))
    assert dumped == norm


def test_command_length_32767_splitting_and_unrestorable_protection() -> None:
    """32,767 文字上限の UTF-16 検査・大容量分割・単一要素超過保護・空 BE {} 明示付与を検証する。"""
    # サロゲートペア文字は UTF-16 長 2
    assert utf16_len("abc") == 3
    assert utf16_len("😀") == 2

    chest = BlockState.of("minecraft:chest", facing="north")
    pos = Vec3(10, 64, 10)

    # is_block_entity & nbt is None -> BlockInput.place 仕様対策で {} を明示付与
    empty_cmds = build_setblock_commands(pos, chest, None, suppress_updates=True)
    assert empty_cmds == ["setblock 10 64 10 minecraft:chest[facing=north]{} strict"]

    # 非 BE は {} を付けない
    stone_cmds = build_setblock_commands(pos, BlockState.of("minecraft:stone"), None, suppress_updates=True)
    assert stone_cmds == ["setblock 10 64 10 minecraft:stone strict"]

    # 32,767 文字を超える大容量 Items リスト -> setblock {} + data modify append に分割され全件 <= 32,767
    big_items = [
        Compound(
            {
                "Slot": Byte(i % 27),
                "id": String("minecraft:written_book"),
                "count": Int(1),
                "components": Compound({"minecraft:custom_name": String("X" * 2000)}),
            }
        )
        for i in range(25)
    ]
    big_nbt = Compound({"Items": List[Compound](big_items), "CustomName": String("BigChest")})
    assert utf16_len(serialize_canonical_snbt(big_nbt)) > MAX_CHAT_COMMAND_UTF16_LEN
    split_cmds = build_setblock_commands(pos, chest, big_nbt, suppress_updates=True)
    assert len(split_cmds) > 2
    assert split_cmds[0] == "setblock 10 64 10 minecraft:chest[facing=north]{} strict"
    assert any(c.startswith("data merge block 10 64 10 ") for c in split_cmds)
    assert any("data modify block 10 64 10 Items append value " in c for c in split_cmds)
    assert all(utf16_len(c) <= MAX_CHAT_COMMAND_UTF16_LEN for c in split_cmds)
    assert can_restore_be_via_commands(pos, chest, big_nbt) is True

    # 単一スカラーが 32,767 文字超過 -> 分割不能のため UnsafeBlockEntityOverwriteError
    huge_scalar = Compound({"CustomName": String("Z" * 33_000)})
    assert can_restore_be_via_commands(pos, chest, huge_scalar) is False
    with pytest.raises(UnsafeBlockEntityOverwriteError) as exc_info:
        build_setblock_commands(pos, chest, huge_scalar, suppress_updates=True)
    assert exc_info.value.positions == (pos,)

    # Critical 2: リスト内の単一 Compound 要素自体が 32,767 文字超過（各サブキーは小さくても）
    # -> 空 {} 追加＋[-1] 追補を行わず UnsafeBlockEntityOverwriteError で事前保護すること
    oversized_slot = Compound(
        {
            "Slot": Byte(0),
            "id": String("minecraft:written_book"),
            "count": Int(1),
            "components": Compound(
                {
                    "minecraft:custom_data": Compound(
                        {f"k{k:02d}": String("A" * 2000) for k in range(18)}
                    )
                }
            ),
        }
    )
    oversized_list_be = Compound({"Items": List[Compound]([oversized_slot])})
    assert can_restore_be_via_commands(pos, chest, oversized_list_be) is False
    with pytest.raises(UnsafeBlockEntityOverwriteError) as exc_list:
        build_setblock_commands(pos, chest, oversized_list_be, suppress_updates=True)
    assert exc_list.value.positions == (pos,)


# ---------------------------------------------------------------------------
# 3. diff.py MC 26.4.1 BlockEntity 判定補完 & X 方向連続 /fill 合体
# ---------------------------------------------------------------------------


def test_diff_is_block_entity_covers_mc_26_4_1_registry() -> None:
    """MC 26.4.1 BlockEntityTypes の全主要 BE を判定し、非 BE を誤検出しないこと。"""
    for be_id in (
        "minecraft:copper_golem_statue",
        "minecraft:exposed_copper_golem_statue",
        "minecraft:waxed_oxidized_copper_golem_statue",
        "minecraft:moving_piston",
        "minecraft:potent_sulfur",
        "minecraft:oak_shelf",
        "minecraft:poplar_shelf",
        "minecraft:creaking_heart",
        "minecraft:vault",
        "minecraft:trial_spawner",
        "minecraft:crafter",
        "minecraft:decorated_pot",
        "minecraft:chiseled_bookshelf",
        "minecraft:calibrated_sculk_sensor",
        "minecraft:suspicious_sand",
        "minecraft:suspicious_gravel",
        "minecraft:test_block",
        "minecraft:test_instance_block",
        "minecraft:copper_chest",
        "minecraft:waxed_copper_chest",
    ):
        assert is_block_entity(BlockState.of(be_id)) is True, be_id

    for non_be in (
        "minecraft:piston_head",
        "minecraft:piston",
        "minecraft:white_bed",
        "minecraft:shelf_mushroom",
        "minecraft:bookshelf",
        "minecraft:stone",
    ):
        assert is_block_entity(BlockState.of(non_be)) is False, non_be


def test_coalesce_x_runs_strict_order_and_boundaries() -> None:
    """X 方向連続 /fill 合体が順序・phase・reason・BE・NBT・32,768 上限を厳守すること。"""
    stone = BlockState.of("minecraft:stone")
    planks = BlockState.of("minecraft:oak_planks")
    chest = BlockState.of("minecraft:chest", facing="north")

    ops = [
        BlockOp(Vec3(0, 1, 0), stone, phase=2, reason="place_rigid"),
        BlockOp(Vec3(1, 1, 0), stone, phase=2, reason="place_rigid"),
        BlockOp(Vec3(2, 1, 0), stone, phase=2, reason="place_rigid"),
        # reason 違いは合体しない
        BlockOp(Vec3(3, 1, 0), stone, phase=2, reason="other"),
        # BE は合体しない
        BlockOp(Vec3(4, 1, 0), chest, phase=2, reason="place_rigid"),
        BlockOp(Vec3(5, 1, 0), chest, phase=2, reason="place_rigid"),
        # 別 state だが連続 2 セル
        BlockOp(Vec3(6, 1, 0), planks, phase=2, reason="place_rigid"),
        BlockOp(Vec3(7, 1, 0), planks, phase=2, reason="place_rigid"),
        # X 飛びは分離
        BlockOp(Vec3(9, 1, 0), planks, phase=2, reason="place_rigid"),
    ]
    coalesced = coalesce_x_runs(ops)
    assert len(coalesced) == 6
    assert isinstance(coalesced[0], FillRun)
    assert coalesced[0].to_command(suppress_updates=True) == "fill 0 1 0 2 1 0 minecraft:stone strict"
    assert isinstance(coalesced[1], BlockOp) and coalesced[1].pos == Vec3(3, 1, 0)
    assert isinstance(coalesced[2], BlockOp) and coalesced[2].pos == Vec3(4, 1, 0)
    assert isinstance(coalesced[3], BlockOp) and coalesced[3].pos == Vec3(5, 1, 0)
    assert isinstance(coalesced[4], FillRun) and coalesced[4].count == 2
    assert isinstance(coalesced[5], BlockOp) and coalesced[5].pos == Vec3(9, 1, 0)

    # max_fill_cells で上限分割されること
    long_ops = [BlockOp(Vec3(x, 1, 0), stone, phase=2, reason="r") for x in range(10)]
    split = coalesce_x_runs(long_ops, max_fill_cells=4)
    assert [u.count if isinstance(u, FillRun) else 1 for u in split] == [4, 4, 2]

    # High 3: 長い X 連続配置がタイルチャンク幅上限（既定 8 チャンク / 明示 1 チャンク）を跨がないこと
    wide_ops = [BlockOp(Vec3(x, 1, 0), stone, phase=2, reason="r") for x in range(200)]
    tile_runs = coalesce_x_runs(wide_ops, max_chunk_span=8)
    assert len(tile_runs) >= 2
    for unit in tile_runs:
        assert isinstance(unit, FillRun)
        c_span = (unit.end_x >> 4) - (unit.start_x >> 4) + 1
        assert c_span <= 8
    chunk_runs = coalesce_x_runs(wide_ops[:40], max_chunk_span=1)
    for unit in chunk_runs:
        if isinstance(unit, FillRun):
            assert (unit.start_x >> 4) == (unit.end_x >> 4)

    # チャンクタイル分割（ForceLoad 256 制限未満）
    tiles = iter_chunk_tiles(-10, 5, -10, 5, tile_side=8)
    assert len(tiles) == 4
    assert all((x1 - x0 + 1) * (z1 - z0 + 1) <= 64 for x0, x1, z0, z1 in tiles)


def test_vanilla_bridge_rejects_non_loopback_and_invalid_options() -> None:
    """非ループバックホスト・不正ポート・不正 tick_budget_ms を拒否し、ループバック 3 形式を受理する。"""
    for bad in ("192.168.1.10", "10.0.0.1", "example.com", "0.0.0.0"):
        with pytest.raises(ValueError):
            validate_loopback_host(bad)
        with pytest.raises(ValueError):
            VanillaProtocolBridge(host=bad)

    for ok in ("127.0.0.1", "localhost", "::1"):
        bridge = VanillaProtocolBridge(host=ok, port=25565, tick_budget_ms=DEFAULT_TICK_BUDGET_MS)
        assert bridge.tick_budget_ms == 15
        caps = bridge.get_capabilities()
        assert caps.adapter_name == "vanilla-protocol-26.4.1"
        assert caps.mc_version == "26.4.1"
        assert caps.can_safely_roundtrip_block_entities is True
        assert str(MC_PROTOCOL_VERSION) in caps.notes
        assert str(MC_DATA_VERSION) in caps.notes

    with pytest.raises(ValueError):
        VanillaProtocolBridge(host="127.0.0.1", port=0)
    with pytest.raises(ValueError):
        VanillaProtocolBridge(host="127.0.0.1", tick_budget_ms=0)


# ---------------------------------------------------------------------------
# 4. モック MC 26.4.1 (protocol 779) TCP サーバーによる総合テスト
# ---------------------------------------------------------------------------


def _make_test_registry() -> BlockStateRegistry:
    states = [
        AIR,
        BlockState.of("minecraft:stone"),
        BlockState.of("minecraft:cobblestone"),
        BlockState.of("minecraft:oak_planks"),
        BlockState.of("minecraft:sand"),
        BlockState.of("minecraft:wall_torch", facing="east"),
        BlockState.of("minecraft:oak_door", facing="north", half="lower"),
        BlockState.of("minecraft:oak_door", facing="north", half="upper"),
        BlockState.of("minecraft:chest", facing="south"),
        BlockState.of("minecraft:gold_block"),
    ]
    return BlockStateRegistry({i: st for i, st in enumerate(states)})


class _MockVanillaProtocolServer:
    """MC 26.4.1 (protocol 779) を実際に話すローカル TCP モックサーバー。"""

    def __init__(self, registry: BlockStateRegistry, *, compression_threshold: int = 64) -> None:
        self.registry = registry
        self.compression_threshold = compression_threshold
        self.sim = SimulatedMinecraftBridge(
            mc_version="26.4.1",
            supports_block_entity_read=True,
            supports_block_entity_write=True,
            strict_physics=True,
        )
        self.min_y = -64
        self.height = 128
        self.forceloaded: set[tuple[int, int]] = set()
        self.received_commands: list[str] = []
        self.fail_setblock_positions: set[Vec3] = set()
        self.drop_on_command_index: int | None = None
        self.reject_connections: bool = False
        self._cmd_counter = 0

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self.port = int(self._sock.getsockname()[1])
        self._sock.listen(4)
        self._sock.settimeout(0.2)
        self._stop = threading.Event()
        self._active_conns: list[socket.socket] = []
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        for c in list(self._active_conns):
            try:
                c.close()
            except OSError:
                pass
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=5.0)

    def _send(self, conn: socket.socket, pkt_id: int, payload: bytes, threshold: int) -> None:
        conn.sendall(frame_packet(pkt_id, payload, compression_threshold=threshold))

    def _recv(self, conn: socket.socket, threshold: int) -> tuple[int, bytes]:
        flen = _recv_varint(conn)
        body = _recv_exact(conn, flen)
        return unframe_packet_body(body, compression_threshold=threshold)

    def _send_chunk(self, conn: socket.socket, cx: int, cz: int, threshold: int) -> None:
        section_count = self.height // 16
        sec_bytes = bytearray()
        for sec_idx in range(section_count):
            y0 = self.min_y + sec_idx * 16
            ids = [0] * 4096
            for ly in range(16):
                y = y0 + ly
                for lz in range(16):
                    z = cz * 16 + lz
                    for lx in range(16):
                        x = cx * 16 + lx
                        st = self.sim.get_block(Vec3(x, y, z))
                        sid = self.registry.get_id(st) or 0
                        ids[(ly << 8) | (lz << 4) | lx] = sid
            distinct = len(set(ids))
            bits = 0 if distinct == 1 else (4 if distinct <= 16 else 5)
            sec_bytes.extend(_build_chunk_section_bytes(ids, state_bits=bits, biome_bits=0))

        pkt = BufWriter()
        pkt.write_i32(cx)
        pkt.write_i32(cz)
        pkt.write_varint(0)  # heightmaps
        pkt.write_varint(len(sec_bytes))
        pkt.write_bytes(bytes(sec_bytes))
        pkt.write_varint(0)  # block entities (意図的に省略 -> クライアントは TagQuery を使うこと!)
        self._send(conn, PKT_PLAY_CB_LEVEL_CHUNK_WITH_LIGHT, pkt.to_bytes(), threshold)

    def _send_system_chat(
        self,
        conn: socket.socket,
        text: str,
        *,
        translate: str | None = None,
        threshold: int,
    ) -> None:
        w = BufWriter()
        if translate is not None:
            comp = Compound({"translate": String(translate), "text": String(text)})
        else:
            comp = Compound({"text": String(text)})
        w.write_bytes(write_network_nbt_tag(comp))
        w.write_bool(False)
        self._send(conn, PKT_PLAY_CB_SYSTEM_CHAT, w.to_bytes(), threshold)

    def _send_block_update(self, conn: socket.socket, pos: Vec3, state: BlockState, threshold: int) -> None:
        w = BufWriter()
        w.write_u64(encode_block_pos(pos))
        w.write_varint(self.registry.get_id(state) or 0)
        self._send(conn, PKT_PLAY_CB_BLOCK_UPDATE, w.to_bytes(), threshold)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            if self.reject_connections:
                try:
                    conn.close()
                except OSError:
                    pass
                continue
            self._active_conns.append(conn)
            threading.Thread(target=self._serve_client, args=(conn,), daemon=True).start()

    def _serve_client(self, conn: socket.socket) -> None:
        threshold = -1
        try:
            # 1. Handshake + Hello
            _id, _ = self._recv(conn, threshold)
            _id, hello = self._recv(conn, threshold)
            r = BufReader(hello)
            username = r.read_string()
            prof_uuid = r.read_uuid()

            # SetupCompression (MC 26.4.1: まだ圧縮せず、LoginFinished の options=2 ACK 後に有効化)
            self._send(conn, PKT_LOGIN_CB_COMPRESSION, encode_varint(self.compression_threshold), threshold)

            # ApplyOptions -> wait OptionsApplied
            self._send(conn, PKT_LOGIN_CB_APPLY_OPTIONS, b"\x00", threshold)
            pkt_id, _ = self._recv(conn, threshold)
            assert pkt_id == PKT_LOGIN_SB_OPTIONS_APPLIED

            # LoginFinished (options=2: 圧縮有効化) -> wait LoginAcknowledged -> 圧縮開始
            lf = BufWriter()
            lf.write_uuid(prof_uuid)
            lf.write_string(username)
            lf.write_varint(0)
            lf.write_uuid(uuid.uuid4())
            lf.write_i8(2)
            self._send(conn, PKT_LOGIN_CB_FINISHED, lf.to_bytes(), threshold)
            pkt_id, _ = self._recv(conn, threshold)
            assert pkt_id == PKT_LOGIN_SB_ACKNOWLEDGED
            threshold = self.compression_threshold

            # 2. Configuration: ClientInfo -> SelectKnownPacks -> RegistryData -> Finish
            _id, _ = self._recv(conn, threshold)  # ClientInfo
            self._send(conn, PKT_CFG_CB_SELECT_KNOWN_PACKS, encode_varint(1) + BufWriter().to_bytes(), threshold)
            pkt_id, kp = self._recv(conn, threshold)
            assert pkt_id == PKT_CFG_SB_SELECT_KNOWN_PACKS
            assert BufReader(kp).read_varint() == 0  # count=0 でインライン NBT 強制

            reg = BufWriter()
            reg.write_string("minecraft:dimension_type")
            reg.write_varint(1)
            reg.write_string("minecraft:overworld")
            reg.write_bool(True)
            reg.write_bytes(
                write_network_nbt_tag(Compound({"min_y": Int(self.min_y), "height": Int(self.height)}))
            )
            self._send(conn, PKT_CFG_CB_REGISTRY_DATA, reg.to_bytes(), threshold)
            self._send(conn, PKT_CFG_CB_FINISH, b"", threshold)
            pkt_id, _ = self._recv(conn, threshold)
            assert pkt_id == PKT_CFG_SB_FINISH

            # 3. Play: BundleDelimiter + Login + PlayerPosition
            self._send(conn, PKT_PLAY_CB_BUNDLE_DELIMITER, b"", threshold)
            login = BufWriter()
            login.write_i32(1)  # playerId
            login.write_bool(False)  # hardcore
            login.write_varint(1)
            login.write_string("minecraft:overworld")
            login.write_varint(8)  # maxPlayers
            login.write_varint(8)  # chunkRadius
            login.write_varint(8)  # simulationDistance
            login.write_bool(False)
            login.write_bool(True)
            login.write_bool(False)
            # CommonPlayerSpawnInfo (26.4.1: seed なし)
            login.write_varint(0)  # dimensionType index 0
            login.write_string("minecraft:overworld")
            login.write_varint(1)  # creative
            login.write_varint(0)  # OPTIONAL_VAR_INT empty
            login.write_bool(True)  # isFlat
            login.write_bool(False)  # no lastDeathLocation
            login.write_varint(0)
            login.write_varint(63)
            login.write_bool(False)  # onlineMode
            login.write_bool(False)  # enforcesSecureChat
            self._send(conn, PKT_PLAY_CB_LOGIN, login.to_bytes(), threshold)

            self._send_player_pos(conn, 1, 0.0, 64.0, 0.0, threshold)

            tp_seq = 1
            while not self._stop.is_set():
                pkt_id, payload = self._recv(conn, threshold)
                if pkt_id == PKT_PLAY_SB_ACCEPT_TELEPORTATION:
                    continue
                if pkt_id == PKT_PLAY_SB_CHUNK_BATCH_RECEIVED:
                    continue
                if pkt_id == PKT_PLAY_SB_BLOCK_ENTITY_TAG_QUERY:
                    qr = BufReader(payload)
                    tx_id = qr.read_varint()
                    pos = decode_block_pos(qr.read_i64())
                    raw_nbt = self.sim.get_nbt(pos)
                    resp = BufWriter()
                    resp.write_varint(tx_id)
                    if raw_nbt is None:
                        resp.write_bytes(b"\x00")
                    elif "snbt" in raw_nbt and len(raw_nbt) == 1:
                        resp.write_bytes(write_network_nbt_tag(nbtlib.parse_nbt(raw_nbt["snbt"])))
                    else:
                        from worldforge.bridge.nbt_codec import coerce_to_be_compound
                        resp.write_bytes(write_network_nbt_tag(coerce_to_be_compound(raw_nbt)))
                    self._send(conn, PKT_PLAY_CB_TAG_QUERY, resp.to_bytes(), threshold)
                    continue
                if pkt_id == PKT_PLAY_SB_CHAT_COMMAND:
                    cmd = BufReader(payload).read_string()
                    self.received_commands.append(cmd)
                    self._cmd_counter += 1
                    if self.drop_on_command_index is not None and self._cmd_counter >= self.drop_on_command_index:
                        conn.close()
                        return
                    tp_seq = self._handle_command(conn, cmd, tp_seq, threshold)
        except (EOFError, OSError):
            return
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _send_player_pos(self, conn: socket.socket, tp_id: int, x: float, y: float, z: float, threshold: int) -> None:
        pp = BufWriter()
        pp.write_varint(tp_id)
        pp.write_f64(x)
        pp.write_f64(y)
        pp.write_f64(z)
        pp.write_f64(0.0)
        pp.write_f64(0.0)
        pp.write_f64(0.0)
        pp.write_f32(0.0)
        pp.write_f32(0.0)
        pp.write_i32(0)
        self._send(conn, PKT_PLAY_CB_PLAYER_POSITION, pp.to_bytes(), threshold)

    def _handle_command(self, conn: socket.socket, cmd: str, tp_seq: int, threshold: int) -> int:
        if cmd.startswith("tellraw @s "):
            body = json.loads(cmd[len("tellraw @s ") :])
            self._send_system_chat(conn, body["text"], threshold=threshold)
            return tp_seq

        if cmd == "forceload query":
            if not self.forceloaded:
                self._send_system_chat(conn, "No force loaded chunks", translate="commands.forceload.added.none", threshold=threshold)
            else:
                listing = ", ".join(f"[{cx}, {cz}]" for cx, cz in sorted(self.forceloaded))
                self._send_system_chat(conn, listing, translate="commands.forceload.list.multiple", threshold=threshold)
            return tp_seq

        if cmd.startswith("forceload add "):
            parts = cmd.split()
            x0, z0 = int(parts[2]), int(parts[3])
            x1, z1 = (int(parts[4]), int(parts[5])) if len(parts) >= 6 else (x0, z0)
            for cx in range(min(x0, x1) >> 4, (max(x0, x1) >> 4) + 1):
                for cz in range(min(z0, z1) >> 4, (max(z0, z1) >> 4) + 1):
                    self.forceloaded.add((cx, cz))
            return tp_seq

        if cmd.startswith("forceload remove "):
            parts = cmd.split()
            x0, z0 = int(parts[2]), int(parts[3])
            x1, z1 = (int(parts[4]), int(parts[5])) if len(parts) >= 6 else (x0, z0)
            for cx in range(min(x0, x1) >> 4, (max(x0, x1) >> 4) + 1):
                for cz in range(min(z0, z1) >> 4, (max(z0, z1) >> 4) + 1):
                    self.forceloaded.discard((cx, cz))
                    # 模擬的に ForgetLevelChunk を送り再訪鮮度も検証可能にする
                    f_raw = (cx & 0xFFFFFFFF) | ((cz & 0xFFFFFFFF) << 32)
                    fw = BufWriter()
                    fw.write_u64(f_raw)
                    self._send(conn, PKT_PLAY_CB_FORGET_LEVEL_CHUNK, fw.to_bytes(), threshold)
            return tp_seq

        if cmd.startswith("tp @s "):
            parts = cmd.split()
            tx, ty, tz = float(parts[2]), float(parts[3]), float(parts[4])
            tp_seq += 1
            self._send_player_pos(conn, tp_seq, tx, ty, tz, threshold)
            self._send(conn, PKT_PLAY_CB_CHUNK_BATCH_START, b"", threshold)
            chunks_to_send = sorted(self.forceloaded) or [(int(tx) >> 4, int(tz) >> 4)]
            for cx, cz in chunks_to_send:
                self._send_chunk(conn, cx, cz, threshold)
            self._send(conn, PKT_PLAY_CB_CHUNK_BATCH_FINISHED, encode_varint(len(chunks_to_send)), threshold)
            return tp_seq

        if cmd.startswith("setblock "):
            m = re.match(r"^setblock (-?\d+) (-?\d+) (-?\d+) ([^\s{]+)(\{.*\})?\s+(strict|replace)$", cmd)
            assert m is not None, f"unexpected setblock: {cmd}"
            pos = Vec3(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            state = BlockState.parse(m.group(4))
            snbt = m.group(5)
            suppress = m.group(6) == "strict"
            if pos in self.fail_setblock_positions:
                self._send_system_chat(conn, "Could not set the block", translate="commands.setblock.failed", threshold=threshold)
                return tp_seq
            nbt_val = normalize_be_nbt(snbt) if snbt is not None else None
            # 同一状態＋同一 NBT のときは実バニラ同様 commands.setblock.failed を返す
            if self.sim.get_block(pos) == state and normalize_be_nbt(self.sim.get_nbt(pos)) == nbt_val:
                self._send_system_chat(conn, "Could not set the block", translate="commands.setblock.failed", threshold=threshold)
                return tp_seq
            self.sim.apply_phase_ops([BlockOp(pos, state, nbt=nbt_val)], suppress_updates=suppress)
            self._send_block_update(conn, pos, self.sim.get_block(pos), threshold)
            return tp_seq

        if cmd.startswith("fill "):
            m = re.match(r"^fill (-?\d+) (-?\d+) (-?\d+) (-?\d+) (-?\d+) (-?\d+) (\S+) (strict|replace)$", cmd)
            assert m is not None, f"unexpected fill: {cmd}"
            x0, y0, z0, x1, y1, z1 = (int(m.group(i)) for i in range(1, 7))
            state = BlockState.parse(m.group(7))
            suppress = m.group(8) == "strict"
            ops = [
                BlockOp(Vec3(x, y, z), state)
                for y in range(min(y0, y1), max(y0, y1) + 1)
                for z in range(min(z0, z1), max(z0, z1) + 1)
                for x in range(min(x0, x1), max(x0, x1) + 1)
            ]
            self.sim.apply_phase_ops(ops, suppress_updates=suppress)
            for op in ops:
                self._send_block_update(conn, op.pos, self.sim.get_block(op.pos), threshold)
            return tp_seq

        return tp_seq


def test_vanilla_protocol_bridge_mock_tcp_three_phase_undo_and_forceload(tmp_path: Path) -> None:
    """モック MC 26.4.1 TCP サーバー上で 3 相適用・完全 NBT 往復・既存 forceload 保全・
    負座標・ForgetLevelChunk 再訪鮮度・競合スキップ安全 Undo を検証する。
    """
    registry = _make_test_registry()
    server = _MockVanillaProtocolServer(registry)
    sim = server.sim

    # 既存 forceload（チャンク (-2, -2) は元から forceload 済み -> 絶対に削除されないこと）
    pre_forceload = (-2, -2)
    server.forceloaded.add(pre_forceload)

    # 負座標を含む初期ワールド (-20..-17, y=0..3, z=-18): 壁+壁付松明+二段扉+壁上砂+NBT付チェスト
    stone = BlockState.of("minecraft:stone")
    bx, bz = -20, -18
    for dx in range(4):
        sim.set_block_direct(Vec3(bx + dx, 0, bz), stone)
    sim.set_block_direct(Vec3(bx, 1, bz), stone)
    sim.set_block_direct(Vec3(bx, 2, bz), stone)
    sim.set_block_direct(Vec3(bx + 1, 1, bz), BlockState.of("minecraft:wall_torch", facing="east"))
    sim.set_block_direct(Vec3(bx + 2, 1, bz), BlockState.of("minecraft:oak_door", facing="north", half="lower"))
    sim.set_block_direct(Vec3(bx + 2, 2, bz), BlockState.of("minecraft:oak_door", facing="north", half="upper"))
    sim.set_block_direct(Vec3(bx, 3, bz), BlockState.of("minecraft:sand"))

    chest_pos = Vec3(bx + 3, 1, bz)
    chest_state = BlockState.of("minecraft:chest", facing="south")
    orig_nbt = normalize_be_nbt({"Items": [{"id": "minecraft:diamond", "Count": 7, "Slot": 0}]})
    assert orig_nbt is not None
    sim.set_block_direct(chest_pos, chest_state, nbt=orig_nbt)

    server.start()
    try:
        with VanillaProtocolBridge(
            "127.0.0.1",
            server.port,
            registry=registry,
            tick_budget_ms=15,
        ) as bridge:
            assert isinstance(bridge, LiveWorldBridge)
            journal = UndoJournal(tmp_path / "vanilla_mock_undo.sqlite")
            mgr = LiveSessionManager(bridge, journal, build_id="vanilla-mock-e2e")

            target = BlockVolume()
            target.set(Vec3(bx, 0, bz), stone)
            target.set(Vec3(bx + 1, 0, bz), stone)
            target.set(Vec3(bx + 2, 0, bz), BlockState.of("minecraft:cobblestone"))
            target.set(Vec3(bx + 3, 0, bz), stone)
            target.set(Vec3(bx, 1, bz), BlockState.of("minecraft:oak_planks"))
            target.set(Vec3(bx, 2, bz), BlockState.of("minecraft:oak_planks"))
            target.set(Vec3(bx + 1, 1, bz), BlockState.of("minecraft:wall_torch", facing="east"))
            target.set(Vec3(bx + 2, 1, bz), BlockState.of("minecraft:oak_door", facing="north", half="lower"))
            target.set(Vec3(bx + 2, 2, bz), BlockState.of("minecraft:oak_door", facing="north", half="upper"))
            target.set(chest_pos, chest_state)
            new_nbt = normalize_be_nbt({"Items": [{"id": "minecraft:emerald", "Count": 12, "Slot": 1}]})
            assert new_nbt is not None

            apply_res = mgr.apply_volume(target, target_nbt={chest_pos: new_nbt})
            assert apply_res.status == "applied"
            assert apply_res.partial_failures == ()
            assert sim.dropped_items == []
            assert sim.fallen_blocks == []
            assert sim.get_block(Vec3(bx, 1, bz)) == BlockState.of("minecraft:oak_planks")
            assert sim.get_block(Vec3(bx + 1, 1, bz)) == BlockState.of("minecraft:wall_torch", facing="east")
            assert sim.get_block(Vec3(bx, 3, bz)) == BlockState.of("minecraft:sand")
            assert sim.get_nbt(chest_pos) == new_nbt
            # 既存 forceload が保全され、一時 forceload のみ解放されていること
            assert pre_forceload in server.forceloaded
            assert any(c.startswith("tellraw @s ") for c in server.received_commands)

            # 通常 Undo（ForgetLevelChunk 後の再訪鮮度込み）
            undo_res = mgr.undo(apply_res.tx_id)
            assert undo_res.status == "undone"
            assert undo_res.conflict_cells == ()
            assert sim.dropped_items == []
            assert sim.fallen_blocks == []
            assert sim.get_block(Vec3(bx, 1, bz)) == stone
            assert sim.get_nbt(chest_pos) == orig_nbt
            assert pre_forceload in server.forceloaded

            # 競合スキップ Undo
            apply_res_2 = mgr.apply_volume(target, target_nbt={chest_pos: new_nbt})
            player_nbt = normalize_be_nbt({"Items": [{"id": "minecraft:netherite_ingot", "Count": 1, "Slot": 0}]})
            assert player_nbt is not None
            sim.set_block_direct(chest_pos, chest_state, nbt=player_nbt)

            partial_undo = mgr.undo(apply_res_2.tx_id)
            assert partial_undo.status == "partial_undo"
            assert chest_pos in partial_undo.conflict_cells
            assert sim.get_nbt(chest_pos) == player_nbt
            assert sim.get_block(Vec3(bx, 1, bz)) == stone
            journal.close()
    finally:
        server.stop()


def test_vanilla_protocol_bridge_failure_verification_disconnect_and_unrestorable_be(tmp_path: Path) -> None:
    """失敗照合（commands.setblock.failed の冪等 vs 真失敗）・通信断 failed_ops・
    32,767 超過復元不能 BE の Phase 1 前保護を検証する。
    """
    registry = _make_test_registry()
    server = _MockVanillaProtocolServer(registry)
    sim = server.sim

    p_ok = Vec3(0, 1, 0)
    p_fail = Vec3(1, 1, 0)
    p_huge_be = Vec3(2, 1, 0)
    sim.set_block_direct(p_ok, BlockState.of("minecraft:stone"))
    sim.set_block_direct(p_fail, BlockState.of("minecraft:stone"))
    sim.set_block_direct(
        p_huge_be,
        BlockState.of("minecraft:chest", facing="south"),
        nbt=normalize_be_nbt(Compound({"CustomName": String("W" * 33_000)})),
    )
    server.fail_setblock_positions.add(p_fail)

    server.start()
    try:
        with VanillaProtocolBridge("127.0.0.1", server.port, registry=registry) as bridge:
            # 1. p_ok は同一ブロックで commands.setblock.failed が返るが実状態一致のため冪等成功、
            #    p_fail は実状態不一致のため真の failed_ops となること
            res = bridge.apply_phase_ops(
                [
                    BlockOp(p_ok, BlockState.of("minecraft:stone")),
                    BlockOp(p_fail, BlockState.of("minecraft:oak_planks")),
                ]
            )
            assert res.ok is False
            assert res.applied_count == 1
            assert len(res.failed_ops) == 1
            assert res.failed_ops[0][0] == p_fail

            # 2. 復元不能な既存 BE (33,000 文字単一スカラー) は上書き前に保護され一切変更されないこと
            journal = UndoJournal(tmp_path / "protect.sqlite")
            mgr = LiveSessionManager(bridge, journal, build_id="protect")
            target = BlockVolume()
            target.set(p_ok, BlockState.of("minecraft:oak_planks"))
            target.set(p_huge_be, BlockState.of("minecraft:oak_planks"))
            with pytest.raises(UnsafeBlockEntityOverwriteError) as exc_info:
                mgr.apply_volume(target)
            assert p_huge_be in exc_info.value.positions
            # Phase 1/2 の他セル p_ok も未変更であること
            assert sim.get_block(p_ok) == BlockState.of("minecraft:stone")
            assert sim.get_block(p_huge_be).id == "minecraft:chest"
            journal.close()

            # 3. 通信断時は無条件復元せず failed_ops として報告すること
            server.drop_on_command_index = server._cmd_counter + 3
            drop_res = bridge.apply_phase_ops(
                [BlockOp(p_ok, BlockState.of("minecraft:oak_planks"))]
            )
            assert drop_res.ok is False
            assert len(drop_res.failed_ops) == 1
    finally:
        server.stop()

    # 停止済みサーバーへの read_region は BridgeConnectionError
    dead = VanillaProtocolBridge("127.0.0.1", server.port, registry=registry, timeout_seconds=1.0)
    with pytest.raises(BridgeConnectionError):
        dead.read_region(AABB(Vec3(0, 0, 0), Vec3(0, 0, 0)))


def test_critical1_disconnect_reconnect_and_safe_partial_undo_journal(tmp_path: Path) -> None:
    """Critical 1: 通信断時のソケット解放・再接続、途中変更済み Undo 記録保全、
    および結果不明/失敗セルの通常 Undo 除外（第三者変更保護）を検証する。
    """
    registry = _make_test_registry()
    server = _MockVanillaProtocolServer(registry)
    sim = server.sim

    stone = BlockState.of("minecraft:stone")
    planks = BlockState.of("minecraft:oak_planks")
    gold = BlockState.of("minecraft:gold_block")
    torch = BlockState.of("minecraft:wall_torch", facing="east")

    # (0,1,0) 壁 + (1,1,0) 壁付松明（Phase 1 撤去 -> Phase 2 壁変更 -> Phase 3 松明再設置）
    wall_pos = Vec3(0, 1, 0)
    torch_pos = Vec3(1, 1, 0)
    extra_pos = Vec3(2, 1, 0)
    sim.set_block_direct(Vec3(0, 0, 0), stone)
    sim.set_block_direct(Vec3(1, 0, 0), stone)
    sim.set_block_direct(Vec3(2, 0, 0), stone)
    sim.set_block_direct(wall_pos, stone)
    sim.set_block_direct(torch_pos, torch)
    sim.set_block_direct(extra_pos, stone)

    server.start()
    try:
        bridge = VanillaProtocolBridge(
            "127.0.0.1",
            server.port,
            registry=registry,
            timeout_seconds=3.0,
        )
        bridge.connect()
        journal = UndoJournal(tmp_path / "critical1_disconnect.sqlite")
        mgr = LiveSessionManager(bridge, journal, build_id="crit1")

        # まず事前読取（接続確認）
        bounds = AABB(Vec3(0, 1, 0), Vec3(2, 1, 0))
        _ = bridge.read_region(bounds)

        # Phase 1（松明撤去）の完了後、Phase 2（壁置換）のコマンド送信時に接続切断を起こす
        # 1) read_region inside apply_volume: forceload query + add + remove = 3 cmds
        # 2) Phase 1 (torch->air): forceload query + add + setblock + remove = 4 cmds
        # 3) Phase 2 (wall/extra->planks): forceload query + add + fill -> ここで切断!
        target = BlockVolume()
        target.set(wall_pos, planks)
        target.set(torch_pos, torch)
        target.set(extra_pos, planks)

        # Phase 2 のコマンド実行中にサーバー切断＆一時再接続不可（ネットワーク断）を発生させる
        orig_apply = bridge.apply_phase_ops
        call_count = 0

        def _drop_on_phase2(ops, *, suppress_updates: bool = True):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                # Phase 2 のブロック書込コマンド到達時点で接続を落とし、読戻し中も切断状態を維持する
                server.drop_on_command_index = server._cmd_counter + 3
                server.reject_connections = True
            return orig_apply(ops, suppress_updates=suppress_updates)

        bridge.apply_phase_ops = _drop_on_phase2  # type: ignore[method-assign]
        try:
            apply_res = mgr.apply_volume(target, bounds=bounds)
        finally:
            bridge.apply_phase_ops = orig_apply  # type: ignore[method-assign]

        # 1. 通信断でソケットが確実に閉じられ、再接続可能状態にリセットされていること
        assert apply_res.status == "partial_failure"
        assert apply_res.tx_id != ""
        assert bridge.client._sock is None
        assert bridge.client.is_connected is False

        # 2. 読戻し失敗後も Undo 記録が失われず保存され、確認済みセル（Phase 1 の torch_pos）と
        #    結果不明/失敗セル（Phase 2 の wall_pos, extra_pos）が厳密に区別されていること
        rec = journal.get_transaction(apply_res.tx_id)
        assert rec is not None
        assert rec.status == "partial_failure"
        assert torch_pos in rec.applied_cells
        assert wall_pos in rec.uncertain_cells
        assert extra_pos in rec.uncertain_cells

        # 3. 復旧前に第三者が uncertain セル extra_pos を gold_block に変更し、ネットワーク復旧を模擬
        sim.set_block_direct(extra_pos, gold)
        server.drop_on_command_index = None
        server.reject_connections = False

        # 4. 再接続して安全 Undo 実行 -> 再接続が正常動作し、確認済み torch_pos は復元、
        #    uncertain な extra_pos（第三者変更 gold_block）は通常 Undo で上書きされないこと!
        undo_res = mgr.undo(apply_res.tx_id)
        assert bridge.client.is_connected is True
        assert undo_res.status == "partial_undo"
        assert extra_pos in undo_res.deferred_cells
        assert sim.get_block(torch_pos) == torch
        assert sim.get_block(extra_pos) == gold

        # 5. 読戻し成功時に失敗セルが第三者変更されていた場合も uncertain_cells として保護されること
        sim2 = SimulatedMinecraftBridge()
        p_ok = Vec3(0, 1, 0)
        p_fail_3p = Vec3(1, 1, 0)
        sim2.set_block_direct(p_ok, stone)
        sim2.set_block_direct(p_fail_3p, stone)

        class _ThirdPartyOnFailBridge(SimulatedMinecraftBridge):
            def apply_phase_ops(self, ops, *, suppress_updates: bool = True):
                res = super().apply_phase_ops(ops, suppress_updates=suppress_updates)
                # 失敗セル p_fail_3p が読戻し前に第三者により gold_block へ変更された状況を模擬
                self.set_block_direct(p_fail_3p, gold)
                return res

        b2 = _ThirdPartyOnFailBridge()
        b2.set_block_direct(p_ok, stone)
        b2.set_block_direct(p_fail_3p, stone)
        b2.configure_failure(fail_positions=(p_fail_3p,))
        mgr2 = LiveSessionManager(b2, journal, build_id="crit1-3p")
        t2 = BlockVolume()
        t2.set(p_ok, planks)
        t2.set(p_fail_3p, planks)
        r2 = mgr2.apply_volume(t2)
        assert r2.status == "partial_failure"
        rec2 = journal.get_transaction(r2.tx_id)
        assert rec2 is not None
        assert p_fail_3p in rec2.uncertain_cells
        assert p_fail_3p not in rec2.applied_cells

        b2.clear_failure()
        u2 = mgr2.undo(r2.tx_id)
        assert u2.status == "partial_undo"
        assert p_fail_3p in u2.deferred_cells
        assert b2.get_block(p_ok) == stone
        assert b2.get_block(p_fail_3p) == gold

        bridge.close()
        journal.close()
    finally:
        server.stop()


def test_critical2_normal_response_and_readback_detect_be_nbt_mismatch(tmp_path: Path) -> None:
    """Critical 2: 正常応答時および apply_volume 読戻し時に BE NBT 欠損・不一致を失敗検出すること。"""
    # 1. VanillaProtocolBridge: コマンド正常応答でもサーバー側 BE NBT が欠損していれば failed_ops を返す
    registry = _make_test_registry()
    server = _MockVanillaProtocolServer(registry)
    chest_pos = Vec3(0, 1, 0)
    chest = BlockState.of("minecraft:chest", facing="south")
    want_nbt = normalize_be_nbt({"Items": [{"id": "minecraft:diamond", "Count": 4, "Slot": 0}]})
    assert want_nbt is not None

    orig_handle = server._handle_command

    def _corrupt_nbt_handle(conn, cmd: str, tp_seq: int, threshold: int) -> int:
        res_seq = orig_handle(conn, cmd, tp_seq, threshold)
        if cmd.startswith("setblock 0 1 0 minecraft:chest"):
            # 正常応答（エラーチャットなし）のまま NBT を空にしてサイレント欠損を模擬
            server.sim.set_block_direct(chest_pos, chest, nbt=None)
        return res_seq

    server._handle_command = _corrupt_nbt_handle  # type: ignore[method-assign]
    server.start()
    try:
        with VanillaProtocolBridge("127.0.0.1", server.port, registry=registry) as bridge:
            res = bridge.apply_phase_ops([BlockOp(chest_pos, chest, nbt=want_nbt)])
            assert res.ok is False
            assert len(res.failed_ops) == 1
            assert res.failed_ops[0][0] == chest_pos
            assert "NBT" in res.failed_ops[0][1]
    finally:
        server.stop()

    # 2. LiveSessionManager.apply_volume: 読戻しで BlockState 一致・NBT 不一致を検出すること
    class _CorruptNbtSim(SimulatedMinecraftBridge):
        def apply_phase_ops(self, ops, *, suppress_updates: bool = True):
            res = super().apply_phase_ops(ops, suppress_updates=suppress_updates)
            for op in ops:
                if op.pos == chest_pos:
                    self._nbt.pop(chest_pos, None)
            return res

    sim = _CorruptNbtSim()
    journal = UndoJournal(tmp_path / "crit2_nbt.sqlite")
    mgr = LiveSessionManager(sim, journal, build_id="crit2")
    vol = BlockVolume()
    vol.set(chest_pos, chest)
    apply_res = mgr.apply_volume(vol, target_nbt={chest_pos: want_nbt})
    assert apply_res.status == "partial_failure"
    assert any(pos == chest_pos and "nbt mismatch" in err for pos, err in apply_res.partial_failures)
    journal.close()


def test_empty_server_default_be_nbt_matching_allows_defaults_and_rejects_residuals() -> None:
    """Issue #8: MC 26.4.1 の空 BE 既定フィールドのみ許容し、非空・非ゼロ残留データは厳格に拒否する。"""
    from worldforge.bridge.vanilla_bridge import _be_nbt_matches_expected

    empty_defaults = [
        # campfire / soul_campfire
        Compound(
            {
                "CookingTimes": IntArray([0, 0, 0, 0]),
                "CookingTotalTimes": IntArray([0, 0, 0, 0]),
                "Items": List[Compound]([]),
                "components": Compound({}),
            }
        ),
        # furnace / smoker / blast_furnace
        Compound(
            {
                "Items": List[Compound]([]),
                "RecipesUsed": Compound({}),
                "components": Compound({}),
                "cooking_time_spent": Int(0),
                "cooking_total_time": Int(0),
                "lit_time_remaining": Int(0),
                "lit_total_time": Int(0),
                "speed_multiplier": Float(1.0),
            }
        ),
        # hopper
        Compound({"Items": List[Compound]([]), "TransferCooldown": Int(0), "components": Compound({})}),
        # brewing_stand
        Compound(
            {
                "BrewTime": Int(0),
                "Fuel": Int(0),
                "Items": List[Compound]([]),
                "components": Compound({}),
                "speed_multiplier": Float(1.0),
                "total_brew_time": Int(400),
                "total_fuel": Int(20),
            }
        ),
        # chiseled_bookshelf
        Compound({"Items": List[Compound]([]), "last_interacted_slot": Int(-1), "components": Compound({})}),
        # beacon
        Compound({"Levels": Int(0), "components": Compound({})}),
        # crafter
        Compound(
            {
                "Items": List[Compound]([]),
                "components": Compound({}),
                "crafting_ticks_remaining": Int(0),
                "disabled_slots": IntArray([]),
                "triggered": Int(0),
            }
        ),
        # oak_shelf / beehive / comparator / sculk_sensor / oak_sign
        Compound({"Items": List[Compound]([]), "align_items_to_bottom": Byte(0), "components": Compound({})}),
        Compound({"bees": List[Compound]([]), "components": Compound({})}),
        Compound({"OutputSignal": Int(0), "components": Compound({})}),
        Compound(
            {
                "components": Compound({}),
                "last_vibration_frequency": Int(0),
                "listener": Compound({"event_delay": Int(0), "selector": Compound({"tick": Long(-1)})}),
            }
        ),
        Compound(
            {
                "back_text": Compound(
                    {"color": String("black"), "has_glowing_text": Byte(0), "messages": List[String]([String("")] * 4)}
                ),
                "front_text": Compound(
                    {"color": String("black"), "has_glowing_text": Byte(0), "messages": List[String]([String("")] * 4)}
                ),
                "is_waxed": Byte(0),
                "components": Compound({}),
            }
        ),
    ]
    for actual in empty_defaults:
        norm = normalize_be_nbt(actual, strip_metadata=True)
        assert _be_nbt_matches_expected(norm, None) is True, f"既定 NBT が拒否されました: {norm}"
        # 空 IntArray 等を含むサーバー既定 NBT の自己比較（Undo 競合判定）も一致すること
        assert _be_nbt_matches_expected(norm, norm) is True, f"既定 NBT の自己一致に失敗しました: {norm}"

    # 数字を含む公式ブロック状態プロパティ（chiseled_bookshelf / brewing_stand 等）のパース往復
    for spec in (
        "minecraft:chiseled_bookshelf[facing=north,slot_0_occupied=false,slot_5_occupied=true]",
        "minecraft:brewing_stand[has_bottle_0=false,has_bottle_1=true,has_bottle_2=false]",
    ):
        assert BlockState.parse(spec).to_string() == spec

    # 非空・非ゼロ・カスタム残留データはすべて False で拒否すること
    non_empty_residuals = [
        # 非空 Items
        Compound({"Items": List[Compound]([Compound({"Slot": Byte(0), "id": String("minecraft:beef"), "count": Int(1)})])}),
        # 非ゼロ CookingTimes / CookingTotalTimes
        Compound({"CookingTimes": IntArray([15, 0, 0, 0]), "CookingTotalTimes": IntArray([0, 0, 0, 0])}),
        Compound({"CookingTimes": IntArray([0, 0, 0, 0]), "CookingTotalTimes": IntArray([600, 0, 0, 0])}),
        # 非ゼロ BurnTime / lit_time_remaining / cooking_time_spent / speed_multiplier
        Compound({"BurnTime": Short(200)}),
        Compound({"lit_time_remaining": Int(120)}),
        Compound({"cooking_time_spent": Int(10)}),
        Compound({"speed_multiplier": Float(2.0)}),
        # 非空 RecipesUsed
        Compound({"RecipesUsed": Compound({"minecraft:iron_ingot": Int(3)})}),
        # カスタム components
        Compound({"components": Compound({"minecraft:custom_name": String("Hearth")})}),
        # 非既定の hopper / brewing_stand / chiseled_bookshelf / beacon / crafter
        Compound({"TransferCooldown": Int(8)}),
        Compound({"BrewTime": Int(100)}),
        Compound({"Fuel": Int(5)}),
        Compound({"total_brew_time": Int(200)}),
        Compound({"last_interacted_slot": Int(2)}),
        Compound({"Levels": Int(1)}),
        Compound({"disabled_slots": IntArray([0, 1])}),
        Compound({"crafting_ticks_remaining": Int(4)}),
        # 非空テキスト・着色・発光・ロウ引き看板
        Compound(
            {
                "front_text": Compound(
                    {
                        "color": String("black"),
                        "has_glowing_text": Byte(0),
                        "messages": List[String]([String("Hello"), String(""), String(""), String("")]),
                    }
                )
            }
        ),
        Compound(
            {
                "front_text": Compound(
                    {"color": String("red"), "has_glowing_text": Byte(0), "messages": List[String]([String("")] * 4)}
                )
            }
        ),
        Compound({"is_waxed": Byte(1)}),
    ]
    for residual in non_empty_residuals:
        norm = normalize_be_nbt(residual, strip_metadata=True)
        assert _be_nbt_matches_expected(norm, None) is False, f"残留データが誤許容されました: {norm}"


def test_high4_forceload_query_missing_response_and_exception_cleanup() -> None:
    """High 4: forceload query 応答欠落を明示エラーで中止し、forceload add 後の例外時にも
    今回一時追加した分のみを確実に解放する（既存 forceload は絶対に解除しない）。
    """
    from worldforge.bridge.mc_protocol_26_4_1 import SystemChatMessage
    from worldforge.bridge.vanilla_bridge import parse_forceload_query_messages

    # 応答欠落 / 解析不能 -> 空集合にせず BridgeConnectionError
    with pytest.raises(BridgeConnectionError):
        parse_forceload_query_messages([])
    with pytest.raises(BridgeConnectionError):
        parse_forceload_query_messages([SystemChatMessage(text="unrelated chat", translate=None)])
    with pytest.raises(BridgeConnectionError):
        parse_forceload_query_messages(
            [SystemChatMessage(text="no coords here", translate="commands.forceload.list.single")]
        )
    with pytest.raises(BridgeConnectionError):
        parse_forceload_query_messages(
            [SystemChatMessage(text="error", translate="command.unknown.command")]
        )

    # 正常応答（0 件 / 複数件）
    assert parse_forceload_query_messages(
        [SystemChatMessage(text="No force loaded chunks", translate="commands.forceload.added.none")]
    ) == set()
    assert parse_forceload_query_messages(
        [SystemChatMessage(text="[0, 0], [-1, 2]", translate="commands.forceload.list.multiple")]
    ) == {(0, 0), (-1, 2)}

    # forceload add 成功後に tp @s が例外終了しても今回追加分のみ解放され、既存分は保全されること
    registry = _make_test_registry()
    server = _MockVanillaProtocolServer(registry)
    pre_existing = (0, 0)
    server.forceloaded.add(pre_existing)
    server.start()
    try:
        with VanillaProtocolBridge("127.0.0.1", server.port, registry=registry) as bridge:
            orig_exec = bridge.client.execute_commands_with_barrier

            def _fail_on_tp(cmds, *, timeout=None):
                if any(c.startswith("tp @s ") for c in cmds):
                    raise RuntimeError("simulated tp failure")
                return orig_exec(cmds, timeout=timeout)

            bridge.client.execute_commands_with_barrier = _fail_on_tp  # type: ignore[method-assign]
            # (0,0) と (1,0) の 2 チャンクを読み込もうとして tp で失敗させる
            with pytest.raises(RuntimeError, match="simulated tp failure"):
                bridge.read_region(AABB(Vec3(0, 1, 0), Vec3(20, 1, 0)))

            # 一時追加した (1,0) は解放され、既存の (0,0) はそのまま残っていること
            assert pre_existing in server.forceloaded
            assert (1, 0) not in server.forceloaded
    finally:
        server.stop()


def test_high5_tcp_mid_frame_timeout_preserves_partial_buffer_and_detects_stall() -> None:
    """High 5: フレーム途中のソケットタイムアウトで部分受信バイトを破棄せず復元でき、
    全体タイムアウト超過時は明示切断エラーとしてソケットを閉じること。
    """
    import time
    from worldforge.bridge.mc_protocol_26_4_1 import MinecraftProtocolClient

    # 1. フレーム途中分割（長さバイト送出 -> 0.25s 待機 -> 本文前半 -> 0.25s 待機 -> 本文後半）
    #    ソケットのアイドルポーリング timeout=0.08s を超えても部分バッファを保持して正常復号すること
    payload = b"hello_fragmented_world_26_4_1"
    framed = frame_packet(9, payload, compression_threshold=-1)

    s1, s2 = socket.socketpair()
    try:
        s1.settimeout(0.08)
        client = MinecraftProtocolClient("127.0.0.1", 25565, timeout_seconds=5.0)

        def _slow_sender() -> None:
            s2.sendall(framed[:1])
            time.sleep(0.20)
            s2.sendall(framed[1:10])
            time.sleep(0.20)
            s2.sendall(framed[10:])

        t = threading.Thread(target=_slow_sender, daemon=True)
        t.start()
        res = client._recv_packet_play(s1)
        t.join(timeout=3.0)
        assert res == (9, payload)

        # 未読フレーム境界（0 バイト目）でのアイドルタイムアウトは None を返すこと
        assert client._recv_packet_play(s1) is None
    finally:
        s1.close()
        s2.close()

    # 2. フレーム途中で送信停止し全体タイムアウト超過 -> TimeoutError & ソケットクローズ
    s3, s4 = socket.socketpair()
    try:
        s3.settimeout(0.05)
        from worldforge.bridge.mc_protocol_26_4_1 import _recv_exact

        s4.sendall(b"partial")
        with pytest.raises(TimeoutError):
            _recv_exact(s3, 100, deadline=time.monotonic() + 0.15)
    finally:
        s3.close()
        s4.close()


# ---------------------------------------------------------------------------
# 5. 規模ベンチマークスモーク（10^3 / 10^4 セル）
# ---------------------------------------------------------------------------


def test_benchmark_smoke_1k_and_10k_cells() -> None:
    """benchmark.py の 10^3 / 10^4 セルスモーク検証およびシード再現性を確認する。"""
    scene_a = generate_mixed_scene(1_000, seed=42)
    scene_b = generate_mixed_scene(1_000, seed=42)
    assert scene_a.actual_cells == 1_000
    assert scene_a.rigid_count == scene_b.rigid_count
    assert scene_a.gravity_count == scene_b.gravity_count
    assert scene_a.dependent_count == scene_b.dependent_count
    assert scene_a.conflict_positions == scene_b.conflict_positions
    assert scene_a.rigid_count > 0
    assert scene_a.gravity_count > 0
    assert scene_a.dependent_count > 0
    assert scene_a.block_entity_count > 0

    results = run_benchmark_suite((1_000, 10_000), seed=42)
    assert len(results) == 2
    assert [r.actual_cells for r in results] == [1_000, 10_000]
    for r in results:
        for stage in (r.plan_diff, r.apply_volume, r.undo_clean, r.undo_conflict):
            assert stage.elapsed_sec > 0
            assert stage.cells_per_sec > 0
            assert stage.peak_tracemalloc_mib > 0
            assert stage.rss_mib > 0
            assert stage.peak_rss_mib >= stage.rss_mib

    md = format_markdown_table(results)
    assert "| 1,000 |" in md
    assert "| 10,000 |" in md
    assert "`plan_three_phase_diff`" in md
    assert "`undo_conflict_skip`" in md
