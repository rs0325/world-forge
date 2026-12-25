"""純 Python Minecraft 26.4.1（protocol 779 / DataVersion 5141）通信プロトコル実装。

ローカル公式バニラサーバー（127.0.0.1・online-mode=false・Mod ゼロ）と TCP 直接通信し、
Handshake → Login（Compression / ApplyOptions / LoginFinished）→ Configuration
（ClientInformation / SelectKnownPacks(0) / RegistryData）→ Play（Login / LevelChunkWithLight /
BlockUpdate / SectionBlocksUpdate / ForgetLevelChunk / PlayerPosition / ChatCommand /
SystemChat / BlockEntityTagQuery / TagQuery）の全パケットを処理する。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import struct
import threading
import time
import uuid
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nbtlib import Compound

from worldforge.bridge.nbt_codec import (
    extract_text_from_nbt_component,
    read_network_nbt_compound,
    read_network_nbt_tag,
)
from worldforge.bridge.protocol import BridgeConnectionError
from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3

MC_VERSION = "26.4.1"
MC_PROTOCOL_VERSION = 779
MC_DATA_VERSION = 5141

# Handshake
PKT_HS_SB_INTENTION = 0

# Login
PKT_LOGIN_CB_DISCONNECT = 0
PKT_LOGIN_CB_FINISHED = 2
PKT_LOGIN_CB_COMPRESSION = 3
PKT_LOGIN_CB_APPLY_OPTIONS = 6

PKT_LOGIN_SB_HELLO = 0
PKT_LOGIN_SB_ACKNOWLEDGED = 3
PKT_LOGIN_SB_OPTIONS_APPLIED = 5

# Configuration
PKT_CFG_CB_DISCONNECT = 2
PKT_CFG_CB_FINISH = 3
PKT_CFG_CB_KEEP_ALIVE = 4
PKT_CFG_CB_PING = 5
PKT_CFG_CB_REGISTRY_DATA = 7
PKT_CFG_CB_SELECT_KNOWN_PACKS = 15

PKT_CFG_SB_CLIENT_INFO = 0
PKT_CFG_SB_FINISH = 3
PKT_CFG_SB_KEEP_ALIVE = 4
PKT_CFG_SB_PONG = 5
PKT_CFG_SB_SELECT_KNOWN_PACKS = 7

# Play
PKT_PLAY_CB_BUNDLE_DELIMITER = 0
PKT_PLAY_CB_BLOCK_UPDATE = 9
PKT_PLAY_CB_CHUNK_BATCH_FINISHED = 12
PKT_PLAY_CB_CHUNK_BATCH_START = 13
PKT_PLAY_CB_DISCONNECT = 33
PKT_PLAY_CB_FORGET_LEVEL_CHUNK = 39
PKT_PLAY_CB_KEEP_ALIVE = 46
PKT_PLAY_CB_LEVEL_CHUNK_WITH_LIGHT = 47
PKT_PLAY_CB_LOGIN = 51
PKT_PLAY_CB_PING = 63
PKT_PLAY_CB_PLAYER_POSITION = 74
PKT_PLAY_CB_RESPAWN = 85
PKT_PLAY_CB_SECTION_BLOCKS_UPDATE = 87
PKT_PLAY_CB_SYSTEM_CHAT = 125
PKT_PLAY_CB_TAG_QUERY = 127

PKT_PLAY_SB_ACCEPT_TELEPORTATION = 0
PKT_PLAY_SB_BLOCK_ENTITY_TAG_QUERY = 2
PKT_PLAY_SB_CHAT_COMMAND = 7
PKT_PLAY_SB_CHUNK_BATCH_RECEIVED = 11
PKT_PLAY_SB_KEEP_ALIVE = 28
PKT_PLAY_SB_PONG = 45

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SYNC_PREFIX = "__WF_SYNC__:"


def validate_loopback_host(host: str) -> str:
    """ループバック専用ホストであることを検証し、正規化ホスト名を返す。"""
    cleaned = host.strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned not in _LOOPBACK_HOSTS:
        raise ValueError(
            "VanillaProtocolBridge はループバックアドレス (127.0.0.1 / localhost / ::1) のみ許可します: "
            f"{host!r}"
        )
    return cleaned


def offline_uuid_v3(username: str) -> uuid.UUID:
    """Java ``UUID.nameUUIDFromBytes(("OfflinePlayer:" + username).getBytes(UTF_8))`` 互換 UUID v3。"""
    digest = bytearray(hashlib.md5(f"OfflinePlayer:{username}".encode("utf-8")).digest())
    digest[6] = (digest[6] & 0x0F) | 0x30
    digest[8] = (digest[8] & 0x3F) | 0x80
    return uuid.UUID(bytes=bytes(digest))


# ---------------------------------------------------------------------------
# 低レベルバイナリバッファ読み書き
# ---------------------------------------------------------------------------


def encode_varint(value: int) -> bytes:
    """32bit VarInt をエンコードする（負値も 2 の補数で 5 バイト表現）。"""
    uval = value & 0xFFFFFFFF
    out = bytearray()
    while True:
        byte = uval & 0x7F
        uval >>= 7
        if uval:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def encode_varlong(value: int) -> bytes:
    """64bit VarLong をエンコードする。"""
    uval = value & 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        byte = uval & 0x7F
        uval >>= 7
        if uval:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def encode_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return encode_varint(len(raw)) + raw


def encode_block_pos(pos: Vec3) -> int:
    """MC 1.14+ ``BlockPos.asLong`` (26bit X | 26bit Z | 12bit Y) へエンコードする。"""
    return ((pos.x & 0x3FFFFFF) << 38) | ((pos.z & 0x3FFFFFF) << 12) | (pos.y & 0xFFF)


def _sign_extend(val: int, bits: int) -> int:
    sign_bit = 1 << (bits - 1)
    return (val & (sign_bit - 1)) - (val & sign_bit)


def decode_block_pos(raw: int) -> Vec3:
    """MC 1.14+ ``BlockPos.asLong`` から ``Vec3`` へデコードする。"""
    x = _sign_extend((raw >> 38) & 0x3FFFFFF, 26)
    z = _sign_extend((raw >> 12) & 0x3FFFFFF, 26)
    y = _sign_extend(raw & 0xFFF, 12)
    return Vec3(x, y, z)


def decode_section_pos(raw: int) -> tuple[int, int, int]:
    """``SectionPos.asLong`` (22bit X | 22bit Z | 20bit Y) から ``(sx, sy, sz)`` を返す。"""
    sx = _sign_extend((raw >> 42) & 0x3FFFFF, 22)
    sz = _sign_extend((raw >> 20) & 0x3FFFFF, 22)
    sy = _sign_extend(raw & 0xFFFFF, 20)
    return sx, sy, sz


def decode_chunk_pos(raw: int) -> tuple[int, int]:
    """``ChunkPos.asLong`` (下位32bit=x, 上位32bit=z) から ``(cx, cz)`` を返す。"""
    cx = _sign_extend(raw & 0xFFFFFFFF, 32)
    cz = _sign_extend((raw >> 32) & 0xFFFFFFFF, 32)
    return cx, cz


def decode_section_relative_pos(short_val: int) -> tuple[int, int, int]:
    """``SectionPos.sectionRelativePos`` (x<<8 | z<<4 | y) から ``(lx, ly, lz)`` を返す。"""
    lx = (short_val >> 8) & 0xF
    lz = (short_val >> 4) & 0xF
    ly = short_val & 0xF
    return lx, ly, lz


class BufReader:
    """ビッグエンディアン Minecraft パケットリーダー。"""

    __slots__ = ("_buf",)

    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)

    @property
    def stream(self) -> io.BytesIO:
        return self._buf

    @property
    def remaining(self) -> int:
        pos = self._buf.tell()
        return len(self._buf.getbuffer()) - pos

    def read_bytes(self, n: int) -> bytes:
        if n < 0:
            raise ValueError(f"負のバイト長は読めません: {n}")
        data = self._buf.read(n)
        if len(data) != n:
            raise EOFError(f"パケット終端超過: 要求 {n}B, 実読取 {len(data)}B")
        return data

    def skip(self, n: int) -> None:
        self.read_bytes(n)

    def read_bool(self) -> bool:
        return self.read_u8() != 0

    def read_i8(self) -> int:
        return struct.unpack(">b", self.read_bytes(1))[0]

    def read_u8(self) -> int:
        return self.read_bytes(1)[0]

    def read_i16(self) -> int:
        return struct.unpack(">h", self.read_bytes(2))[0]

    def read_u16(self) -> int:
        return struct.unpack(">H", self.read_bytes(2))[0]

    def read_i32(self) -> int:
        return struct.unpack(">i", self.read_bytes(4))[0]

    def read_i64(self) -> int:
        return struct.unpack(">q", self.read_bytes(8))[0]

    def read_u64(self) -> int:
        return struct.unpack(">Q", self.read_bytes(8))[0]

    def read_f32(self) -> float:
        return struct.unpack(">f", self.read_bytes(4))[0]

    def read_f64(self) -> float:
        return struct.unpack(">d", self.read_bytes(8))[0]

    def read_uuid(self) -> uuid.UUID:
        return uuid.UUID(bytes=self.read_bytes(16))

    def read_varint(self) -> int:
        num = 0
        shift = 0
        for _ in range(5):
            b = self.read_u8()
            num |= (b & 0x7F) << shift
            if not (b & 0x80):
                return _sign_extend(num, 32)
            shift += 7
        raise ValueError("VarInt が 5 バイトを超過しました")

    def read_varlong(self) -> int:
        num = 0
        shift = 0
        for _ in range(10):
            b = self.read_u8()
            num |= (b & 0x7F) << shift
            if not (b & 0x80):
                return _sign_extend(num, 64)
            shift += 7
        raise ValueError("VarLong が 10 バイトを超過しました")

    def read_string(self) -> str:
        length = self.read_varint()
        if length < 0:
            raise ValueError(f"文字列長が負です: {length}")
        return self.read_bytes(length).decode("utf-8")

    def read_fixed_u64_array(self, count: int) -> tuple[int, ...]:
        if count <= 0:
            return ()
        raw = self.read_bytes(count * 8)
        return struct.unpack(f">{count}Q", raw)


class BufWriter:
    """ビッグエンディアン Minecraft パケットライター。"""

    __slots__ = ("_out",)

    def __init__(self) -> None:
        self._out = bytearray()

    def write_bytes(self, data: bytes) -> None:
        self._out.extend(data)

    def write_bool(self, val: bool) -> None:
        self._out.append(1 if val else 0)

    def write_i8(self, val: int) -> None:
        self._out.extend(struct.pack(">b", val))

    def write_u8(self, val: int) -> None:
        self._out.append(val & 0xFF)

    def write_i16(self, val: int) -> None:
        self._out.extend(struct.pack(">h", val))

    def write_u16(self, val: int) -> None:
        self._out.extend(struct.pack(">H", val))

    def write_i32(self, val: int) -> None:
        self._out.extend(struct.pack(">i", val))

    def write_i64(self, val: int) -> None:
        self._out.extend(struct.pack(">q", val))

    def write_u64(self, val: int) -> None:
        self._out.extend(struct.pack(">Q", val & 0xFFFFFFFFFFFFFFFF))

    def write_f32(self, val: float) -> None:
        self._out.extend(struct.pack(">f", val))

    def write_f64(self, val: float) -> None:
        self._out.extend(struct.pack(">d", val))

    def write_uuid(self, val: uuid.UUID) -> None:
        self._out.extend(val.bytes)

    def write_varint(self, val: int) -> None:
        self._out.extend(encode_varint(val))

    def write_varlong(self, val: int) -> None:
        self._out.extend(encode_varlong(val))

    def write_string(self, text: str) -> None:
        self._out.extend(encode_string(text))

    def to_bytes(self) -> bytes:
        return bytes(self._out)


# ---------------------------------------------------------------------------
# パケットフレーミング（非圧縮・zlib 圧縮両対応）
# ---------------------------------------------------------------------------


def frame_packet(packet_id: int, payload: bytes, *, compression_threshold: int = -1) -> bytes:
    """パケット ID とペイロードを MC ワイヤフレームへ梱包する。"""
    inner = encode_varint(packet_id) + payload
    if compression_threshold < 0:
        return encode_varint(len(inner)) + inner
    if len(inner) >= compression_threshold:
        compressed = zlib.compress(inner)
        body = encode_varint(len(inner)) + compressed
    else:
        body = encode_varint(0) + inner
    return encode_varint(len(body)) + body


def unframe_packet_body(frame_body: bytes, *, compression_threshold: int = -1) -> tuple[int, bytes]:
    """フレーム本体（先頭長さ VarInt を除いたバイト列）から ``(packet_id, payload)`` を復号する。"""
    reader = BufReader(frame_body)
    if compression_threshold >= 0:
        data_len = reader.read_varint()
        rest = reader.read_bytes(reader.remaining)
        if data_len == 0:
            raw = rest
        else:
            raw = zlib.decompress(rest)
            if len(raw) != data_len:
                raise ValueError(
                    f"圧縮パケット展開長不一致: declared={data_len}, actual={len(raw)}"
                )
        inner = BufReader(raw)
    else:
        inner = reader
    packet_id = inner.read_varint()
    payload = inner.read_bytes(inner.remaining)
    return packet_id, payload


def _recv_exact(
    sock: socket.socket,
    n: int,
    *,
    deadline: float | None = None,
    should_stop: Any = None,
) -> bytes:
    """ソケットから正確に ``n`` バイト読み取る。

    ``deadline`` が指定された場合、1 バイト以上受信中の部分タイムアウトで受信済みバイトを
    破棄せず保持したまま ``deadline`` まで継続読取する。``deadline`` 超過時は ``TimeoutError``。
    """
    chunks = bytearray()
    while len(chunks) < n:
        if should_stop is not None and should_stop():
            raise EOFError("クライアント終了要求により読取を中断しました")
        try:
            piece = sock.recv(n - len(chunks))
        except TimeoutError:
            if deadline is None or time.monotonic() >= deadline:
                raise TimeoutError(
                    f"TCP フレーム受信途中でタイムアウトしました ({len(chunks)}/{n}B 受信済み)"
                )
            continue
        if not piece:
            raise EOFError("TCP 接続が相手側から切断されました")
        chunks.extend(piece)
    return bytes(chunks)


def _recv_varint(
    sock: socket.socket,
    *,
    allow_idle_timeout: bool = False,
    deadline: float | None = None,
    should_stop: Any = None,
) -> int | None:
    """ソケットから VarInt を読み取る。

    ``allow_idle_timeout=True`` のとき、先頭 1 バイト目の未受信境界でのみ ``TimeoutError`` を
    アイドル状態（``None``）として返す。1 バイト以上受信済みとなった後はフレーム途中として
    部分状態を破棄せず ``deadline`` まで読み切る。
    """
    num = 0
    shift = 0
    for idx in range(5):
        while True:
            if should_stop is not None and should_stop():
                raise EOFError("クライアント終了要求により読取を中断しました")
            try:
                piece = sock.recv(1)
            except TimeoutError:
                if idx == 0 and allow_idle_timeout:
                    return None
                if deadline is None or time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"VarInt フレーム長受信途中でタイムアウトしました ({idx}B 受信済み)"
                    )
                continue
            if not piece:
                raise EOFError("TCP 接続が相手側から切断されました")
            b = piece[0]
            break
        num |= (b & 0x7F) << shift
        if not (b & 0x80):
            return _sign_extend(num, 32)
        shift += 7
    raise ValueError("ソケットから読取った VarInt が 5 バイトを超過しました")


# ---------------------------------------------------------------------------
# BlockState グローバル ID レジストリ（blocks.json）
# ---------------------------------------------------------------------------


def default_blocks_report_path(version: str = MC_VERSION) -> Path:
    """OS キャッシュ領域の ``reports_<ver>/reports/blocks.json`` パスを返す。"""
    ver_tag = version.replace(".", "_")
    local_app_data = os.environ.get("LOCALAPPDATA")
    if os.name == "nt" and local_app_data:
        base = Path(local_app_data) / "worldforge" / "cache"
    else:
        base = Path.home() / ".cache" / "worldforge"
    return base / f"reports_{ver_tag}" / "reports" / "blocks.json"


class BlockStateRegistry:
    """MC 26.4.1 グローバル BlockState ID ↔ ``BlockState`` 双方向レジストリ。"""

    def __init__(
        self,
        id_to_state: Mapping[int, BlockState],
        *,
        default_properties: Mapping[str, Mapping[str, str]] | None = None,
    ) -> None:
        max_id = max(id_to_state.keys(), default=0)
        air = BlockState.of("minecraft:air")
        table: list[BlockState] = [air] * (max_id + 1)
        state_to_id: dict[BlockState, int] = {}
        for sid, st in id_to_state.items():
            table[sid] = st
            state_to_id[st] = sid
        self._table = table
        self._state_to_id = state_to_id
        self._defaults: dict[str, dict[str, str]] = (
            {k: dict(v) for k, v in default_properties.items()}
            if default_properties is not None
            else {}
        )
        self._air = air

    @classmethod
    def from_blocks_json(cls, blocks_json_path: str | Path) -> BlockStateRegistry:
        raw = json.loads(Path(blocks_json_path).read_text(encoding="utf-8"))
        id_to_state: dict[int, BlockState] = {}
        defaults: dict[str, dict[str, str]] = {}
        for block_id, info in raw.items():
            for st_entry in info.get("states", ()):
                sid = int(st_entry["id"])
                props = st_entry.get("properties")
                if props:
                    norm_props = {str(k): str(v) for k, v in props.items()}
                    state = BlockState.of(block_id, **norm_props)
                else:
                    norm_props = {}
                    state = BlockState.of(block_id)
                id_to_state[sid] = state
                if st_entry.get("default"):
                    defaults[block_id] = norm_props
        return cls(id_to_state, default_properties=defaults)

    @classmethod
    def load_default(cls, version: str = MC_VERSION) -> BlockStateRegistry:
        report_path = default_blocks_report_path(version)
        if report_path.is_file():
            return cls.from_blocks_json(report_path)
        raise FileNotFoundError(
            f"MC {version} の blocks.json が見つかりません: {report_path}。"
            "キャッシュ済み reports または明示的 blocks_json パスを指定してください。"
        )

    def canonicalize(self, state: BlockState) -> BlockState:
        """省略された既定プロパティを ``blocks.json`` の既定値で補完し、実サーバー表現へ正規化する。"""
        if state in self._state_to_id:
            return state
        defaults = self._defaults.get(state.id)
        if not defaults:
            return state
        full = state.with_defaults(defaults)
        if full in self._state_to_id:
            return full
        return state

    def get_state(self, state_id: int) -> BlockState:
        if 0 <= state_id < len(self._table):
            return self._table[state_id]
        return self._air

    def get_id(self, state: BlockState) -> int | None:
        sid = self._state_to_id.get(state)
        if sid is not None:
            return sid
        full = self.canonicalize(state)
        return self._state_to_id.get(full)

    def __len__(self) -> int:
        return len(self._table)


# ---------------------------------------------------------------------------
# MC 26.4.1 チャンクセクション・PalettedContainer デコーダ & ChunkCache
# ---------------------------------------------------------------------------


def unpack_simple_bit_storage(
    raw_longs: Sequence[int],
    bits: int,
    count: int,
    palette: Sequence[int] | None = None,
) -> list[int]:
    """64bit 境界を跨がない MC ``SimpleBitStorage`` を展開する。"""
    values_per_long = 64 // bits
    mask = (1 << bits) - 1
    out = [0] * count
    idx = 0
    if palette is None:
        for word in raw_longs:
            if idx >= count:
                break
            rem = min(values_per_long, count - idx)
            w = word
            for _ in range(rem):
                out[idx] = w & mask
                w >>= bits
                idx += 1
    else:
        for word in raw_longs:
            if idx >= count:
                break
            rem = min(values_per_long, count - idx)
            w = word
            for _ in range(rem):
                out[idx] = palette[w & mask]
                w >>= bits
                idx += 1
    return out


def pack_simple_bit_storage(values: Sequence[int], bits: int) -> list[int]:
    """テスト・モックサーバー向け: 64bit 境界を跨がない ``SimpleBitStorage`` u64 配列へパックする。"""
    values_per_long = 64 // bits
    mask = (1 << bits) - 1
    long_count = (len(values) + values_per_long - 1) // values_per_long
    words = [0] * long_count
    for i, v in enumerate(values):
        long_idx = i // values_per_long
        bit_off = (i % values_per_long) * bits
        words[long_idx] |= (v & mask) << bit_off
    return words


def decode_paletted_container(
    reader: BufReader,
    *,
    count: int = 4096,
    is_biomes: bool = False,
    skip_unpack: bool = False,
) -> int | list[int] | None:
    """MC 26.4.1 ``PalettedContainer.read``（VarInt 長なし固定長 u64[]）を復号する。

    - BlockStates (``Strategy$1``, 4096): 0->Single, 1..4->4bit, 5..8->bits, >=9->direct(bits)
    - Biomes (``Strategy$3``, 4096): 0->Single, 1..8->切り上げなし bits, >=9->direct(bits)
    """
    bits = reader.read_u8()
    if bits == 0:
        single_val = reader.read_varint()
        return None if skip_unpack else single_val

    if not is_biomes:
        if bits <= 4:
            storage_bits = 4
            indirect = True
        elif bits <= 8:
            storage_bits = bits
            indirect = True
        else:
            storage_bits = bits
            indirect = False
    else:
        if bits <= 8:
            storage_bits = bits
            indirect = True
        else:
            storage_bits = bits
            indirect = False

    palette: list[int] | None = None
    if indirect:
        plen = reader.read_varint()
        palette = [reader.read_varint() for _ in range(plen)]

    values_per_long = 64 // storage_bits
    long_count = (count + values_per_long - 1) // values_per_long
    if skip_unpack:
        reader.skip(long_count * 8)
        return None
    raw_longs = reader.read_fixed_u64_array(long_count)
    return unpack_simple_bit_storage(raw_longs, storage_bits, count, palette=palette)


def decode_chunk_sections(
    chunk_data: bytes,
    section_count: int,
) -> list[int | list[int]]:
    """``ClientboundLevelChunkPacketData.buffer`` から全 ``LevelChunkSection`` のブロック状態配列を復号する。"""
    reader = BufReader(chunk_data)
    sections: list[int | list[int]] = []
    for _ in range(section_count):
        _non_empty = reader.read_i16()
        _fluid_count = reader.read_i16()
        states = decode_paletted_container(reader, count=4096, is_biomes=False, skip_unpack=False)
        decode_paletted_container(reader, count=4096, is_biomes=True, skip_unpack=True)
        assert states is not None
        sections.append(states)
    return sections


def parse_level_chunk_with_light(
    payload: bytes,
    *,
    min_y: int,
    height: int,
) -> ChunkColumn:
    """``ClientboundLevelChunkWithLightPacket`` (S->C 47) を復号する。"""
    reader = BufReader(payload)
    cx = reader.read_i32()
    cz = reader.read_i32()

    # Heightmaps: Map<Heightmap$Types (VarInt), long[] (VarInt len + len*i64)>
    hm_count = reader.read_varint()
    for _ in range(hm_count):
        _hm_type = reader.read_varint()
        long_len = reader.read_varint()
        reader.skip(long_len * 8)

    # Chunk sections buffer
    buf_len = reader.read_varint()
    chunk_buf = reader.read_bytes(buf_len)
    section_count = height // 16
    sections = decode_chunk_sections(chunk_buf, section_count)

    # BlockEntitiesData (部分 NBT は参照しないが境界整合のため読み飛ばす)
    be_count = reader.read_varint()
    for _ in range(be_count):
        _packed_xz = reader.read_u8()
        _by = reader.read_i16()
        _be_type = reader.read_varint()
        _be_tag = read_network_nbt_compound(reader.stream)

    # 以降の LightUpdate データは終端までスキップ
    return ChunkColumn(cx=cx, cz=cz, min_y=min_y, height=height, sections=sections)


@dataclass(slots=True)
class ChunkColumn:
    """復号済み 1 チャンク（16 × height × 16）のブロック状態 ID キャッシュ。"""

    cx: int
    cz: int
    min_y: int
    height: int
    sections: list[int | list[int]]

    def get_state_id(self, lx: int, y: int, lz: int) -> int:
        if y < self.min_y or y >= self.min_y + self.height:
            return 0
        sec_idx = (y - self.min_y) >> 4
        if sec_idx < 0 or sec_idx >= len(self.sections):
            return 0
        sec = self.sections[sec_idx]
        if isinstance(sec, int):
            return sec
        ly = (y - self.min_y) & 0xF
        return sec[(ly << 8) | (lz << 4) | lx]

    def set_state_id(self, lx: int, y: int, lz: int, state_id: int) -> None:
        if y < self.min_y or y >= self.min_y + self.height:
            return
        sec_idx = (y - self.min_y) >> 4
        if sec_idx < 0 or sec_idx >= len(self.sections):
            return
        sec = self.sections[sec_idx]
        if isinstance(sec, int):
            if sec == state_id:
                return
            sec = [sec] * 4096
            self.sections[sec_idx] = sec
        ly = (y - self.min_y) & 0xF
        sec[(ly << 8) | (lz << 4) | lx] = state_id


class ChunkCache:
    """受信済みチャンクのスレッドセーフキャッシュ。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._chunks: dict[tuple[int, int], ChunkColumn] = {}
        self._cond = threading.Condition(self._lock)

    def put_chunk(self, column: ChunkColumn) -> None:
        with self._cond:
            self._chunks[(column.cx, column.cz)] = column
            self._cond.notify_all()

    def forget_chunk(self, cx: int, cz: int) -> None:
        with self._cond:
            self._chunks.pop((cx, cz), None)
            self._cond.notify_all()

    def clear(self) -> None:
        with self._cond:
            self._chunks.clear()
            self._cond.notify_all()

    def has_chunk(self, cx: int, cz: int) -> bool:
        with self._lock:
            return (cx, cz) in self._chunks

    def get_chunk(self, cx: int, cz: int) -> ChunkColumn | None:
        with self._lock:
            return self._chunks.get((cx, cz))

    def missing_chunks(self, required: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
        with self._lock:
            return [c for c in required if c not in self._chunks]

    def update_block(self, pos: Vec3, state_id: int) -> None:
        cx = pos.x >> 4
        cz = pos.z >> 4
        with self._cond:
            col = self._chunks.get((cx, cz))
            if col is not None:
                col.set_state_id(pos.x & 0xF, pos.y, pos.z & 0xF, state_id)
                self._cond.notify_all()

    def update_section_blocks(
        self,
        sx: int,
        sy: int,
        sz: int,
        updates: Sequence[tuple[int, int, int, int]],
    ) -> None:
        with self._cond:
            col = self._chunks.get((sx, sz))
            if col is None:
                return
            base_y = sy * 16
            for lx, ly, lz, state_id in updates:
                col.set_state_id(lx, base_y + ly, lz, state_id)
            self._cond.notify_all()

    def wait_for_expected_states(
        self,
        expected: Mapping[Vec3, int],
        *,
        timeout: float = 0.25,
        is_disconnected: Any = None,
    ) -> bool:
        """``broadcastChanges`` による BlockUpdate / SectionBlocksUpdate 反映を条件変数で待機する。"""
        if not expected:
            return True
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                all_match = True
                for pos, want_id in expected.items():
                    col = self._chunks.get((pos.x >> 4, pos.z >> 4))
                    if col is None or col.get_state_id(pos.x & 0xF, pos.y, pos.z & 0xF) != want_id:
                        all_match = False
                        break
                if all_match:
                    return True
                if is_disconnected is not None and is_disconnected():
                    return False
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._cond.wait(timeout=min(rem, 0.05))

    def get_state_id(self, pos: Vec3) -> int | None:
        cx = pos.x >> 4
        cz = pos.z >> 4
        with self._lock:
            col = self._chunks.get((cx, cz))
            if col is None:
                return None
            return col.get_state_id(pos.x & 0xF, pos.y, pos.z & 0xF)

    def wait_for_chunks(
        self,
        required: Sequence[tuple[int, int]],
        *,
        timeout: float,
        is_disconnected: Any = None,
    ) -> list[tuple[int, int]]:
        deadline = time.monotonic() + timeout
        req_set = list(dict.fromkeys(required))
        with self._cond:
            while True:
                missing = [c for c in req_set if c not in self._chunks]
                if not missing:
                    return []
                if is_disconnected is not None and is_disconnected():
                    return missing
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return missing
                self._cond.wait(timeout=min(rem, 0.25))


# ---------------------------------------------------------------------------
# パケット構築・解析ヘルパー
# ---------------------------------------------------------------------------


def build_handshake_packet(host: str, port: int, *, protocol: int = MC_PROTOCOL_VERSION) -> bytes:
    w = BufWriter()
    w.write_varint(protocol)
    w.write_string(host)
    w.write_u16(port)
    w.write_varint(2)  # intention = LOGIN
    return w.to_bytes()


def build_login_hello_packet(username: str, profile_uuid: uuid.UUID) -> bytes:
    w = BufWriter()
    w.write_string(username)
    w.write_uuid(profile_uuid)
    return w.to_bytes()


def build_client_information_packet(
    *,
    locale: str = "en_us",
    view_distance: int = 10,
) -> bytes:
    w = BufWriter()
    w.write_string(locale)
    w.write_i8(max(2, min(32, int(view_distance))))
    w.write_varint(0)  # ChatVisiblity.FULL
    w.write_bool(True)  # chatColors
    w.write_u8(0x7F)  # modelCustomisation
    w.write_varint(1)  # HumanoidArm.RIGHT
    w.write_bool(False)  # textFilteringEnabled
    w.write_bool(True)  # allowsListing
    w.write_varint(0)  # ParticleStatus.ALL
    return w.to_bytes()


def build_select_known_packs_empty() -> bytes:
    """``ServerboundSelectKnownPacks(count=0)`` を生成し、全レジストリのインライン NBT 配信を強制する。"""
    return encode_varint(0)


def build_accept_teleportation_packet(
    teleport_id: int,
    x: float,
    y: float,
    z: float,
    y_rot: float,
    x_rot: float,
) -> bytes:
    w = BufWriter()
    w.write_varint(teleport_id)
    w.write_f64(x)
    w.write_f64(y)
    w.write_f64(z)
    w.write_f32(y_rot)
    w.write_f32(x_rot)
    return w.to_bytes()


def build_chat_command_packet(command: str) -> bytes:
    """先頭 ``/`` を除いたコマンド文字列で ``ServerboundChatCommandPacket`` を生成する。"""
    cleaned = command[1:] if command.startswith("/") else command
    return encode_string(cleaned)


def build_block_entity_tag_query_packet(tx_id: int, pos: Vec3) -> bytes:
    w = BufWriter()
    w.write_varint(tx_id)
    w.write_u64(encode_block_pos(pos))
    return w.to_bytes()


def build_chunk_batch_received_packet(chunks_per_tick: float = 64.0) -> bytes:
    w = BufWriter()
    w.write_f32(chunks_per_tick)
    return w.to_bytes()


def _parse_dimension_type_registry(payload: bytes) -> list[tuple[str, int, int]]:
    """``ClientboundRegistryDataPacket`` から ``minecraft:dimension_type`` の ``(id, min_y, height)`` を抽出する。"""
    reader = BufReader(payload)
    registry_id = reader.read_string()
    if registry_id != "minecraft:dimension_type":
        return []
    count = reader.read_varint()
    entries: list[tuple[str, int, int]] = []
    for _ in range(count):
        entry_id = reader.read_string()
        has_data = reader.read_bool()
        min_y = -64
        height = 384
        if has_data:
            tag = read_network_nbt_tag(reader.stream)
            if isinstance(tag, Compound):
                if "min_y" in tag:
                    min_y = int(tag["min_y"])
                if "height" in tag:
                    height = int(tag["height"])
        entries.append((entry_id, min_y, height))
    return entries


def _parse_common_player_spawn_info(reader: BufReader) -> tuple[int, str]:
    """``CommonPlayerSpawnInfo`` (MC 26.4.1: seed なし) から ``(dim_type_idx, dimension_id)`` を読む。"""
    dim_type_idx = reader.read_varint()
    dimension_id = reader.read_string()
    _game_type = reader.read_varint()
    _prev_game_type = reader.read_varint()  # OPTIONAL_VAR_INT
    _is_flat = reader.read_bool()
    has_death = reader.read_bool()
    if has_death:
        _death_dim = reader.read_string()
        _death_pos = reader.read_i64()
    _portal_cooldown = reader.read_varint()
    _sea_level = reader.read_varint()
    return dim_type_idx, dimension_id


def parse_play_login_packet(payload: bytes) -> dict[str, Any]:
    """``ClientboundLoginPacket`` (S->C 51, MC 26.4.1) を解析する。"""
    reader = BufReader(payload)
    player_id = reader.read_i32()
    hardcore = reader.read_bool()
    level_count = reader.read_varint()
    levels = [reader.read_string() for _ in range(level_count)]
    max_players = reader.read_varint()
    chunk_radius = reader.read_varint()
    simulation_distance = reader.read_varint()
    reduced_debug_info = reader.read_bool()
    show_death_screen = reader.read_bool()
    do_limited_crafting = reader.read_bool()
    dim_type_idx, dimension = _parse_common_player_spawn_info(reader)
    online_mode = reader.read_bool()
    enforces_secure_chat = reader.read_bool()
    return {
        "player_id": player_id,
        "hardcore": hardcore,
        "levels": levels,
        "max_players": max_players,
        "chunk_radius": chunk_radius,
        "simulation_distance": simulation_distance,
        "reduced_debug_info": reduced_debug_info,
        "show_death_screen": show_death_screen,
        "do_limited_crafting": do_limited_crafting,
        "dimension_type_id": dim_type_idx,
        "dimension": dimension,
        "online_mode": online_mode,
        "enforces_secure_chat": enforces_secure_chat,
    }


def parse_player_position_packet(payload: bytes) -> dict[str, Any]:
    """``ClientboundPlayerPositionPacket`` (S->C 74, MC 26.4.1) を解析する。"""
    reader = BufReader(payload)
    tp_id = reader.read_varint()
    x = reader.read_f64()
    y = reader.read_f64()
    z = reader.read_f64()
    dx = reader.read_f64()
    dy = reader.read_f64()
    dz = reader.read_f64()
    y_rot = reader.read_f32()
    x_rot = reader.read_f32()
    rel_flags = reader.read_i32()
    return {
        "id": tp_id,
        "x": x,
        "y": y,
        "z": z,
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "y_rot": y_rot,
        "x_rot": x_rot,
        "relatives": rel_flags,
    }


def parse_section_blocks_update_packet(
    payload: bytes,
) -> tuple[int, int, int, list[tuple[int, int, int, int]]]:
    """``ClientboundSectionBlocksUpdatePacket`` (S->C 87) を解析する。"""
    reader = BufReader(payload)
    sx, sy, sz = decode_section_pos(reader.read_i64())
    count = reader.read_varint()
    updates: list[tuple[int, int, int, int]] = []
    for _ in range(count):
        entry = reader.read_varlong() & 0xFFFFFFFFFFFFFFFF
        state_id = entry >> 12
        rel = entry & 0xFFF
        lx, ly, lz = decode_section_relative_pos(rel)
        updates.append((lx, ly, lz, state_id))
    return sx, sy, sz, updates


def parse_system_chat_packet(payload: bytes) -> SystemChatMessage:
    """``ClientboundSystemChatPacket`` (S->C 125) を解析する。"""
    reader = BufReader(payload)
    tag = read_network_nbt_tag(reader.stream)
    overlay = reader.read_bool()
    text, translate = extract_text_from_nbt_component(tag)
    return SystemChatMessage(text=text, translate=translate, overlay=overlay, raw_tag=tag)


@dataclass(frozen=True, slots=True)
class SystemChatMessage:
    """受信した ``ClientboundSystemChatPacket`` の構造化表現。"""

    text: str
    translate: str | None = None
    overlay: bool = False
    raw_tag: Any = None


@dataclass(slots=True)
class _PendingSync:
    token: str
    event: threading.Event = field(default_factory=threading.Event)
    messages: list[SystemChatMessage] = field(default_factory=list)


@dataclass(slots=True)
class _PendingTagQuery:
    event: threading.Event = field(default_factory=threading.Event)
    tag: Compound | None = None


# ---------------------------------------------------------------------------
# MC 26.4.1 TCP クライアント（Play 常駐リーダー・同期バリア・TagQuery）
# ---------------------------------------------------------------------------


class MinecraftProtocolClient:
    """MC 26.4.1 (protocol 779) ローカルバニラサーバー向け TCP クライアント。"""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 25565,
        *,
        username: str = "WorldForgeBot",
        view_distance: int = 10,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.host = validate_loopback_host(host)
        self.port = int(port)
        if not (1 <= self.port <= 65535):
            raise ValueError(f"ポート番号が範囲外です: {self.port}")
        if not username or len(username) > 16:
            raise ValueError(f"ユーザー名は 1〜16 文字で指定してください: {username!r}")
        self.username = username
        self.profile_uuid = offline_uuid_v3(username)
        self.view_distance = max(2, min(32, int(view_distance)))
        self.timeout_seconds = float(timeout_seconds)

        self._sock: socket.socket | None = None
        self._send_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._compression_threshold = -1
        self._closed = False
        self._disconnect_reason: str | None = None

        self.chunk_cache = ChunkCache()
        self._dimension_types: list[tuple[str, int, int]] = []
        self.dimension: str = "minecraft:overworld"
        self.min_y: int = -64
        self.height: int = 384
        self.chunk_radius: int = self.view_distance
        self.player_id: int | None = None
        self.player_pos: tuple[float, float, float] = (0.0, 64.0, 0.0)
        self.player_rot: tuple[float, float] = (0.0, 0.0)

        self._login_ready = threading.Event()
        self._pos_ready = threading.Event()
        self._teleport_count = 0
        self._teleport_cond = threading.Condition(self._state_lock)

        self._reader_thread: threading.Thread | None = None
        self._sync_lock = threading.Lock()
        self._active_sync: _PendingSync | None = None
        self._chat_history: list[SystemChatMessage] = []

        self._tx_counter = 0
        self._tag_queries_lock = threading.Lock()
        self._pending_tag_queries: dict[int, _PendingTagQuery] = {}

    @property
    def is_connected(self) -> bool:
        return self._sock is not None and not self._closed and self._disconnect_reason is None

    @property
    def disconnect_reason(self) -> str | None:
        return self._disconnect_reason

    def _send_packet(self, packet_id: int, payload: bytes = b"") -> None:
        with self._send_lock:
            sock = self._sock
            if sock is None or self._closed:
                raise BridgeConnectionError(
                    f"MC サーバー接続が切断されています: {self._disconnect_reason or 'closed'}"
                )
            frame = frame_packet(
                packet_id,
                payload,
                compression_threshold=self._compression_threshold,
            )
            try:
                sock.sendall(frame)
            except OSError as exc:
                self._mark_disconnected(f"送信失敗: {exc}")
                raise BridgeConnectionError(f"MC サーバーへの送信に失敗しました: {exc}") from exc

    def _close_socket(self) -> None:
        with self._send_lock:
            sock = self._sock
            self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def _recv_packet(self, sock: socket.socket) -> tuple[int, bytes]:
        frame_len = _recv_varint(sock, allow_idle_timeout=False)
        assert frame_len is not None
        if frame_len <= 0:
            raise ValueError(f"不正なフレーム長です: {frame_len}")
        frame_body = _recv_exact(sock, frame_len)
        return unframe_packet_body(
            frame_body,
            compression_threshold=self._compression_threshold,
        )

    def _recv_packet_play(self, sock: socket.socket) -> tuple[int, bytes] | None:
        """Play リーダー用フレーミング読取。

        未読フレーム境界（0 バイト目）でのみアイドルタイムアウト（``None``）を許容し、
        1 バイト以上受信したフレーム途中では部分バッファを破棄せず全体タイムアウトまで完了させる。
        """
        frame_timeout = max(5.0, self.timeout_seconds)
        deadline = time.monotonic() + frame_timeout
        frame_len = _recv_varint(
            sock,
            allow_idle_timeout=True,
            deadline=deadline,
            should_stop=lambda: self._closed,
        )
        if frame_len is None:
            return None
        if frame_len <= 0:
            raise ValueError(f"不正なフレーム長です: {frame_len}")
        # フレーム長を受信できたので、フレーム本体完了までのデッドラインを確定して読み切る
        body_deadline = time.monotonic() + frame_timeout
        frame_body = _recv_exact(
            sock,
            frame_len,
            deadline=body_deadline,
            should_stop=lambda: self._closed,
        )
        return unframe_packet_body(
            frame_body,
            compression_threshold=self._compression_threshold,
        )

    def _mark_disconnected(self, reason: str) -> None:
        with self._state_lock:
            if self._disconnect_reason is None:
                self._disconnect_reason = reason
            self._teleport_cond.notify_all()
        self._close_socket()
        self._login_ready.set()
        self._pos_ready.set()
        with self._sync_lock:
            if self._active_sync is not None:
                self._active_sync.event.set()
        with self._tag_queries_lock:
            for pending in self._pending_tag_queries.values():
                pending.event.set()
        with self.chunk_cache._cond:
            self.chunk_cache._cond.notify_all()

    def connect(self) -> None:
        """Handshake → Login → Configuration → Play 初期スポーン完了まで接続する。"""
        if self.is_connected:
            return
        # 切断済みソケットや終了待ちリーダースレッドが残っていれば確実にリセットしてから再接続する
        if self._sock is not None or self._reader_thread is not None:
            self.close()
        self._closed = False
        self._disconnect_reason = None
        self._compression_threshold = -1
        self._dimension_types.clear()
        self.chunk_cache.clear()
        self._login_ready.clear()
        self._pos_ready.clear()
        with self._state_lock:
            self._teleport_count = 0
        with self._sync_lock:
            self._active_sync = None
        with self._tag_queries_lock:
            self._pending_tag_queries.clear()

        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout_seconds)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError as exc:
            raise BridgeConnectionError(
                f"MC サーバー ({self.host}:{self.port}) へ接続できません: {exc}"
            ) from exc

        self._sock = sock
        try:
            self._run_handshake_and_login(sock)
            self._run_configuration(sock)
        except Exception as exc:
            self.close()
            if isinstance(exc, BridgeConnectionError):
                raise
            raise BridgeConnectionError(f"MC 26.4.1 ハンドシェイクに失敗しました: {exc}") from exc

        # Play 状態へ移行し、バックグラウンドリーダーを起動する
        sock.settimeout(1.0)
        self._reader_thread = threading.Thread(
            target=self._play_reader_loop,
            name=f"wf-mc-proto-{self.port}",
            daemon=True,
        )
        self._reader_thread.start()

        deadline = time.monotonic() + self.timeout_seconds
        while not (self._login_ready.is_set() and self._pos_ready.is_set()):
            if self._disconnect_reason is not None:
                reason = self._disconnect_reason
                self.close()
                raise BridgeConnectionError(f"Play 初期化中に切断されました: {reason}")
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.close()
                raise BridgeConnectionError("Play Login / PlayerPosition の受信がタイムアウトしました")
            self._pos_ready.wait(timeout=min(rem, 0.2))

        if self._disconnect_reason is not None:
            reason = self._disconnect_reason
            self.close()
            raise BridgeConnectionError(f"Play 初期化後に切断されました: {reason}")

    def _run_handshake_and_login(self, sock: socket.socket) -> None:
        self._send_packet(PKT_HS_SB_INTENTION, build_handshake_packet(self.host, self.port))
        self._send_packet(
            PKT_LOGIN_SB_HELLO,
            build_login_hello_packet(self.username, self.profile_uuid),
        )
        pending_compression = -1
        while True:
            pkt_id, payload = self._recv_packet(sock)
            if pkt_id == PKT_LOGIN_CB_COMPRESSION:
                # MC 26.4.1: SetupCompression は閾値のみ通知し、実際の圧縮有効化は
                # ApplyOptions / LoginFinished の options bit 1 (0x02) 適用 ACK 後に切り替わる
                pending_compression = BufReader(payload).read_varint()
            elif pkt_id == PKT_LOGIN_CB_APPLY_OPTIONS:
                opts = BufReader(payload).read_i8()
                self._send_packet(PKT_LOGIN_SB_OPTIONS_APPLIED, b"")
                if (opts & 0x02) and pending_compression >= 0:
                    self._compression_threshold = pending_compression
            elif pkt_id == PKT_LOGIN_CB_FINISHED:
                # GameProfile + UUID sessionId + i8 options を検証しつつ読み飛ばし、ACK 送信後に圧縮切替
                r = BufReader(payload)
                _uuid = r.read_uuid()
                _name = r.read_string()
                prop_count = r.read_varint()
                for _ in range(prop_count):
                    _pname = r.read_string()
                    _pval = r.read_string()
                    if r.read_bool():
                        _psig = r.read_string()
                _session_id = r.read_uuid()
                opts = r.read_i8()
                self._send_packet(PKT_LOGIN_SB_ACKNOWLEDGED, b"")
                if (opts & 0x02) and pending_compression >= 0:
                    self._compression_threshold = pending_compression
                return
            elif pkt_id == PKT_LOGIN_CB_DISCONNECT:
                reason = BufReader(payload).read_string()
                raise BridgeConnectionError(f"Login 拒否: {reason}")

    def _run_configuration(self, sock: socket.socket) -> None:
        self._send_packet(
            PKT_CFG_SB_CLIENT_INFO,
            build_client_information_packet(view_distance=self.view_distance),
        )
        while True:
            pkt_id, payload = self._recv_packet(sock)
            if pkt_id == PKT_CFG_CB_SELECT_KNOWN_PACKS:
                self._send_packet(PKT_CFG_SB_SELECT_KNOWN_PACKS, build_select_known_packs_empty())
            elif pkt_id == PKT_CFG_CB_REGISTRY_DATA:
                dims = _parse_dimension_type_registry(payload)
                if dims:
                    self._dimension_types = dims
            elif pkt_id == PKT_CFG_CB_KEEP_ALIVE:
                self._send_packet(PKT_CFG_SB_KEEP_ALIVE, payload)
            elif pkt_id == PKT_CFG_CB_PING:
                self._send_packet(PKT_CFG_SB_PONG, payload)
            elif pkt_id == PKT_CFG_CB_DISCONNECT:
                tag = read_network_nbt_tag(BufReader(payload).stream)
                txt, _ = extract_text_from_nbt_component(tag)
                raise BridgeConnectionError(f"Configuration 中に切断されました: {txt}")
            elif pkt_id == PKT_CFG_CB_FINISH:
                self._send_packet(PKT_CFG_SB_FINISH, b"")
                return

    def _apply_dimension_bounds(self, dim_type_id: int, dimension: str) -> None:
        self.dimension = dimension
        if 0 <= dim_type_id < len(self._dimension_types):
            _, min_y, height = self._dimension_types[dim_type_id]
            self.min_y = min_y
            self.height = height
        else:
            self.min_y = -64
            self.height = 384

    def _play_reader_loop(self) -> None:
        sock = self._sock
        if sock is None:
            return
        while not self._closed:
            try:
                pkt = self._recv_packet_play(sock)
            except (TimeoutError, EOFError, OSError, ValueError) as exc:
                if not self._closed:
                    self._mark_disconnected(f"受信終了: {exc}")
                return
            if pkt is None:
                continue
            pkt_id, payload = pkt

            try:
                self._handle_play_packet(pkt_id, payload)
            except Exception as exc:
                if not self._closed:
                    self._mark_disconnected(f"パケット処理エラー (id={pkt_id}): {exc}")
                return

    def _handle_play_packet(self, pkt_id: int, payload: bytes) -> None:
        if pkt_id == PKT_PLAY_CB_BUNDLE_DELIMITER:
            return
        if pkt_id == PKT_PLAY_CB_KEEP_ALIVE:
            self._send_packet(PKT_PLAY_SB_KEEP_ALIVE, payload)
            return
        if pkt_id == PKT_PLAY_CB_PING:
            self._send_packet(PKT_PLAY_SB_PONG, payload)
            return
        if pkt_id == PKT_PLAY_CB_CHUNK_BATCH_START:
            return
        if pkt_id == PKT_PLAY_CB_CHUNK_BATCH_FINISHED:
            self._send_packet(
                PKT_PLAY_SB_CHUNK_BATCH_RECEIVED,
                build_chunk_batch_received_packet(64.0),
            )
            return
        if pkt_id == PKT_PLAY_CB_LOGIN:
            info = parse_play_login_packet(payload)
            with self._state_lock:
                self.player_id = int(info["player_id"])
                self.chunk_radius = int(info["chunk_radius"])
                self._apply_dimension_bounds(
                    int(info["dimension_type_id"]),
                    str(info["dimension"]),
                )
            self._login_ready.set()
            return
        if pkt_id == PKT_PLAY_CB_RESPAWN:
            reader = BufReader(payload)
            dim_type_idx, dimension = _parse_common_player_spawn_info(reader)
            with self._state_lock:
                self._apply_dimension_bounds(dim_type_idx, dimension)
                self.chunk_cache.clear()
            return
        if pkt_id == PKT_PLAY_CB_PLAYER_POSITION:
            pos_info = parse_player_position_packet(payload)
            rel = int(pos_info["relatives"])
            with self._state_lock:
                cur_x, cur_y, cur_z = self.player_pos
                cur_yrot, cur_xrot = self.player_rot
                nx = (cur_x + pos_info["x"]) if (rel & 0x01) else pos_info["x"]
                ny = (cur_y + pos_info["y"]) if (rel & 0x02) else pos_info["y"]
                nz = (cur_z + pos_info["z"]) if (rel & 0x04) else pos_info["z"]
                nyrot = (cur_yrot + pos_info["y_rot"]) if (rel & 0x08) else pos_info["y_rot"]
                nxrot = (cur_xrot + pos_info["x_rot"]) if (rel & 0x10) else pos_info["x_rot"]
                self.player_pos = (nx, ny, nz)
                self.player_rot = (nyrot, nxrot)
                self._teleport_count += 1
                self._teleport_cond.notify_all()
            self._send_packet(
                PKT_PLAY_SB_ACCEPT_TELEPORTATION,
                build_accept_teleportation_packet(
                    int(pos_info["id"]), nx, ny, nz, nyrot, nxrot
                ),
            )
            self._pos_ready.set()
            return
        if pkt_id == PKT_PLAY_CB_LEVEL_CHUNK_WITH_LIGHT:
            col = parse_level_chunk_with_light(payload, min_y=self.min_y, height=self.height)
            self.chunk_cache.put_chunk(col)
            return
        if pkt_id == PKT_PLAY_CB_FORGET_LEVEL_CHUNK:
            cx, cz = decode_chunk_pos(BufReader(payload).read_i64())
            self.chunk_cache.forget_chunk(cx, cz)
            return
        if pkt_id == PKT_PLAY_CB_BLOCK_UPDATE:
            r = BufReader(payload)
            pos = decode_block_pos(r.read_i64())
            state_id = r.read_varint()
            self.chunk_cache.update_block(pos, state_id)
            return
        if pkt_id == PKT_PLAY_CB_SECTION_BLOCKS_UPDATE:
            sx, sy, sz, updates = parse_section_blocks_update_packet(payload)
            self.chunk_cache.update_section_blocks(sx, sy, sz, updates)
            return
        if pkt_id == PKT_PLAY_CB_SYSTEM_CHAT:
            msg = parse_system_chat_packet(payload)
            with self._sync_lock:
                self._chat_history.append(msg)
                if len(self._chat_history) > 512:
                    del self._chat_history[:256]
                active = self._active_sync
                if active is not None:
                    if f"{_SYNC_PREFIX}{active.token}" in msg.text:
                        active.event.set()
                    else:
                        active.messages.append(msg)
            return
        if pkt_id == PKT_PLAY_CB_TAG_QUERY:
            r = BufReader(payload)
            tx_id = r.read_varint()
            tag = read_network_nbt_compound(r.stream)
            with self._tag_queries_lock:
                pending = self._pending_tag_queries.pop(tx_id, None)
            if pending is not None:
                pending.tag = tag
                pending.event.set()
            return
        if pkt_id == PKT_PLAY_CB_DISCONNECT:
            tag = read_network_nbt_tag(BufReader(payload).stream)
            txt, _ = extract_text_from_nbt_component(tag)
            self._mark_disconnected(f"サーバー切断: {txt}")
            return

    def get_teleport_count(self) -> int:
        with self._state_lock:
            return self._teleport_count

    def wait_for_teleport(self, previous_count: int, *, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._teleport_cond:
            while self._teleport_count <= previous_count:
                if self._disconnect_reason is not None or self._closed:
                    return False
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._teleport_cond.wait(timeout=min(rem, 0.2))
            return True

    def execute_commands_with_barrier(
        self,
        commands: Sequence[str],
        *,
        timeout: float | None = None,
    ) -> list[SystemChatMessage]:
        """同一 ``ServerboundChatCommandPacket`` 経路上でコマンド群を実行し、
        末尾 ``tellraw @s`` センチネル応答到着をもってサーバーメインスレッド完了を厳密同期する。
        """
        if not self.is_connected:
            raise BridgeConnectionError(
                f"MC サーバー接続が切断されています: {self._disconnect_reason or 'disconnected'}"
            )
        token = uuid.uuid4().hex
        sync = _PendingSync(token=token)
        wait_timeout = self.timeout_seconds if timeout is None else float(timeout)

        with self._sync_lock:
            if self._active_sync is not None:
                raise BridgeConnectionError("別のコマンド同期バリアが実行中です")
            self._active_sync = sync

        try:
            for cmd in commands:
                self._send_packet(PKT_PLAY_SB_CHAT_COMMAND, build_chat_command_packet(cmd))
            sentinel_cmd = f'tellraw @s {{"text":"{_SYNC_PREFIX}{token}"}}'
            self._send_packet(PKT_PLAY_SB_CHAT_COMMAND, build_chat_command_packet(sentinel_cmd))

            finished = sync.event.wait(timeout=wait_timeout)
            if self._disconnect_reason is not None:
                raise BridgeConnectionError(
                    f"コマンド実行中に接続が切断されました: {self._disconnect_reason}"
                )
            if not finished:
                raise BridgeConnectionError(
                    f"コマンド完了同期バリア（tellraw）が {wait_timeout:.1f}s でタイムアウトしました"
                    "（OP 権限不足またはサーバー過負荷の可能性があります）"
                )
            return list(sync.messages)
        finally:
            with self._sync_lock:
                if self._active_sync is sync:
                    self._active_sync = None

    def query_block_entity_tags(
        self,
        positions: Sequence[Vec3],
        *,
        max_in_flight: int = 64,
        timeout: float | None = None,
    ) -> dict[Vec3, Compound | None]:
        """``ServerboundBlockEntityTagQueryPacket`` で指定座標群の完全サーバー側 BE NBT を取得する。"""
        if not positions:
            return {}
        if not self.is_connected:
            raise BridgeConnectionError(
                f"MC サーバー接続が切断されています: {self._disconnect_reason or 'disconnected'}"
            )
        wait_timeout = self.timeout_seconds if timeout is None else float(timeout)
        results: dict[Vec3, Compound | None] = {}
        window = max(1, int(max_in_flight))

        for start in range(0, len(positions), window):
            chunk = positions[start : start + window]
            batch_entries: list[tuple[Vec3, int, _PendingTagQuery]] = []
            with self._tag_queries_lock:
                for pos in chunk:
                    self._tx_counter = (self._tx_counter + 1) & 0x7FFFFFFF
                    tx_id = self._tx_counter
                    pending = _PendingTagQuery()
                    self._pending_tag_queries[tx_id] = pending
                    batch_entries.append((pos, tx_id, pending))

            try:
                for pos, tx_id, _pending in batch_entries:
                    self._send_packet(
                        PKT_PLAY_SB_BLOCK_ENTITY_TAG_QUERY,
                        build_block_entity_tag_query_packet(tx_id, pos),
                    )
                deadline = time.monotonic() + wait_timeout
                for pos, _tx_id, pending in batch_entries:
                    rem = max(0.0, deadline - time.monotonic())
                    ok = pending.event.wait(timeout=rem)
                    if self._disconnect_reason is not None:
                        raise BridgeConnectionError(
                            f"BlockEntityTagQuery 中に接続が切断されました: {self._disconnect_reason}"
                        )
                    if not ok:
                        raise BridgeConnectionError(
                            f"BlockEntityTagQuery ({pos}) が {wait_timeout:.1f}s でタイムアウトしました"
                            "（OP 権限不足の可能性があります）"
                        )
                    results[pos] = pending.tag
            finally:
                with self._tag_queries_lock:
                    for _pos, tx_id, _pending in batch_entries:
                        self._pending_tag_queries.pop(tx_id, None)

        return results

    def close(self) -> None:
        self._closed = True
        self._mark_disconnected("closed")
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        thread = self._reader_thread
        self._reader_thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)

    def __enter__(self) -> MinecraftProtocolClient:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
