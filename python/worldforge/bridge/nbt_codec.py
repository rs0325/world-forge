"""MC 26.4.1 無名ルート NetworkNBT コーデック・型保持正規化 SNBT・32,767 文字分割コマンド生成。

Astra 重点監査 Critical #2 / #3 / High #4 の要件を満たす:
- 無名ルート NetworkNBT (0x00=None, 0x0a=Compound, ルート名長 u16 なし、任意 Tag 型対応)
- ``WorldSnapshot.nbt[pos]`` の正規化形式 ``{"snbt": "<canonical_compact_snbt>"}``
  （空 Compound は ``None`` 扱い。Byte/Short/Int/Long/Float/Double/[I;]/[B;]/[L;] を損失なく保持）
- 書込み入力として ``{"snbt": "..."}`` と通常 Python ``Mapping``（``Items`` の ``Slot``->Byte,
  ``Count``->``count`` 正規化含む）の両方を受理
- ``ServerboundChatCommandPacket`` の UTF-16 長 32,767 上限検査、超過時の ``/setblock ... {}`` +
  ``/data merge`` / ``/data modify ... append`` 分割、および単一要素超過時の事前保護
"""

from __future__ import annotations

import io
import re
from collections.abc import Mapping, Sequence
from typing import Any

import nbtlib
from nbtlib import (
    Base,
    Byte,
    ByteArray,
    Compound,
    Double,
    End,
    Float,
    Int,
    IntArray,
    List,
    Long,
    LongArray,
    Short,
    String,
)

from worldforge.bridge.diff import is_block_entity
from worldforge.bridge.undo_journal import UnsafeBlockEntityOverwriteError
from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3

MAX_CHAT_COMMAND_UTF16_LEN = 32_767

# TagQuery で返却される座標・識別子メタデータ（座標と BlockState から決定されるため正規化時に除外）
_BE_RUNTIME_META_KEYS = frozenset({"x", "y", "z", "id"})

_TAG_CLASSES: dict[int, type[Base]] = {
    0: End,
    1: Byte,
    2: Short,
    3: Int,
    4: Long,
    5: Float,
    6: Double,
    7: ByteArray,
    8: String,
    9: List,
    10: Compound,
    11: IntArray,
    12: LongArray,
}

_SIMPLE_KEY_RE = re.compile(r"^[A-Za-z0-9_+-]+$")
_SIMPLE_PATH_KEY_RE = re.compile(r"^[A-Za-z0-9_+-]+$")


def utf16_len(text: str) -> int:
    """Java ``String.length()`` と同一の UTF-16 コード単位長を返す。"""
    return len(text.encode("utf-16-le")) // 2


# ---------------------------------------------------------------------------
# MC 1.20.2+ / 26.4.1 無名ルート NetworkNBT バイナリ読み書き
# ---------------------------------------------------------------------------


def read_network_nbt_tag(buf: io.BytesIO) -> Base | None:
    """MC 26.4.1 の無名ルート NetworkNBT を読み取る（``0x00`` は ``None``）。

    ``SystemChat`` (TextComponent Tag) や ``RegistryData`` (Tag) のように
    Compound 以外のルート型（``String`` 等）もそのまま読み取れる。
    """
    raw_type = buf.read(1)
    if len(raw_type) != 1:
        raise EOFError("NetworkNBT タグ種別バイトの読取途中で EOF に達しました")
    tag_id = raw_type[0]
    if tag_id == 0:
        return None
    tag_cls = _TAG_CLASSES.get(tag_id)
    if tag_cls is None:
        raise ValueError(f"未知の NBT タグ ID です: 0x{tag_id:02x}")
    return tag_cls.parse(buf, byteorder="big")


def read_network_nbt_compound(buf: io.BytesIO) -> Compound | None:
    """無名ルート NetworkNBT Compound（``0x00``=None, ``0x0a``=Compound）を読み取る。"""
    tag = read_network_nbt_tag(buf)
    if tag is None:
        return None
    if not isinstance(tag, Compound):
        raise ValueError(f"NetworkNBT Compound が期待されましたが {type(tag).__name__} でした")
    return tag


def write_network_nbt_tag(tag: Base | None) -> bytes:
    """任意 ``nbtlib`` タグを MC 26.4.1 無名ルート NetworkNBT バイト列へシリアライズする。"""
    if tag is None:
        return b"\x00"
    out = io.BytesIO()
    out.write(bytes([tag.tag_id]))
    tag.write(out, byteorder="big")
    return out.getvalue()


def extract_text_from_nbt_component(tag: Base | None) -> tuple[str, str | None]:
    """``ClientboundSystemChatPacket`` の NetworkNBT コンポーネントから
    ``(平文テキスト, translate キーまたは None)`` を抽出する。

    ``CommandSourceStack.sendFailure`` 等が ``{text:"", extra:[{translate:...}]}`` で
    ラップして送信する形式でもネスト内の ``translate`` キーを正確に拾う。
    """
    if tag is None:
        return "", None
    if isinstance(tag, String):
        return str(tag), None
    if isinstance(tag, Compound):
        translate = str(tag["translate"]) if "translate" in tag else None
        parts: list[str] = []
        if "text" in tag:
            parts.append(str(tag["text"]))
        elif translate is not None:
            parts.append(translate)
        if "with" in tag and isinstance(tag["with"], List):
            with_texts = [extract_text_from_nbt_component(item)[0] for item in tag["with"]]
            with_texts = [t for t in with_texts if t]
            if with_texts:
                parts.append("(" + ", ".join(with_texts) + ")")
        if "extra" in tag and isinstance(tag["extra"], List):
            for item in tag["extra"]:
                extra_txt, extra_tr = extract_text_from_nbt_component(item)
                if translate is None and extra_tr is not None:
                    translate = extra_tr
                if extra_txt:
                    parts.append(extra_txt)
        return "".join(parts), translate
    if isinstance(tag, List):
        list_parts: list[str] = []
        first_tr: str | None = None
        for item in tag:
            t, tr = extract_text_from_nbt_component(item)
            if first_tr is None and tr is not None:
                first_tr = tr
            if t:
                list_parts.append(t)
        return "".join(list_parts), first_tr
    return str(tag), None


# ---------------------------------------------------------------------------
# 型保持正規化 SNBT（ソート済み・コンパクト・決定論的）
# ---------------------------------------------------------------------------


def _canonicalize_tag(tag: Base) -> Base:
    """``Compound`` のキーを辞書順に正規化した深いコピーを返す。"""
    if isinstance(tag, Compound):
        return Compound({k: _canonicalize_tag(tag[k]) for k in sorted(tag.keys())})
    if isinstance(tag, List):
        if len(tag) == 0:
            return List()
        items = [_canonicalize_tag(item) for item in tag]
        elem_cls = type(items[0])
        return List[elem_cls](items)
    if isinstance(tag, ByteArray):
        return ByteArray(list(tag))
    if isinstance(tag, IntArray):
        return IntArray(list(tag))
    if isinstance(tag, LongArray):
        return LongArray(list(tag))
    return tag


def _quote_snbt_string(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _format_snbt_key(key: str) -> str:
    if _SIMPLE_KEY_RE.match(key):
        return key
    return _quote_snbt_string(key)


def _format_nbt_path_segment(key: str) -> str:
    if _SIMPLE_PATH_KEY_RE.match(key):
        return key
    return _quote_snbt_string(key)


def serialize_canonical_snbt(tag: Base) -> str:
    """型サフィックス（b/s/L/f/d/[B;]/[I;]/[L;]）とキー昇順を完全保持したコンパクト SNBT を返す。"""
    if isinstance(tag, Compound):
        inner = ",".join(
            f"{_format_snbt_key(k)}:{serialize_canonical_snbt(tag[k])}"
            for k in sorted(tag.keys())
        )
        return "{" + inner + "}"
    if isinstance(tag, List):
        return "[" + ",".join(serialize_canonical_snbt(item) for item in tag) + "]"
    if isinstance(tag, ByteArray):
        return "[B;" + ",".join(f"{int(v)}b" for v in tag) + "]"
    if isinstance(tag, IntArray):
        return "[I;" + ",".join(str(int(v)) for v in tag) + "]"
    if isinstance(tag, LongArray):
        return "[L;" + ",".join(f"{int(v)}L" for v in tag) + "]"
    if isinstance(tag, Byte):
        return f"{int(tag)}b"
    if isinstance(tag, Short):
        return f"{int(tag)}s"
    if isinstance(tag, Int):
        return str(int(tag))
    if isinstance(tag, Long):
        return f"{int(tag)}L"
    if isinstance(tag, Float):
        return f"{float(tag)!r}f"
    if isinstance(tag, Double):
        return f"{float(tag)!r}d"
    if isinstance(tag, String):
        return _quote_snbt_string(str(tag))
    return tag.snbt(compact=True)


def strip_be_runtime_metadata(tag: Compound) -> Compound:
    """TagQuery 応答に含まれるトップレベル ``x``/``y``/``z``/``id`` を除外する。"""
    return Compound(
        {
            k: _canonicalize_tag(v)
            for k, v in sorted(tag.items())
            if k not in _BE_RUNTIME_META_KEYS
        }
    )


def _normalize_item_entry(entry: Mapping[str, Any]) -> Compound:
    """``Items`` 配列の 1 要素を MC 26.4.1 型規約へ正規化する（Slot->Byte, Count->count Int）。"""
    out: dict[str, Base] = {}
    has_lower_count = "count" in entry
    for key, val in entry.items():
        if key == "Slot":
            out["Slot"] = val if isinstance(val, Byte) else Byte(int(val))
        elif key == "Count":
            if not has_lower_count:
                out["count"] = val if isinstance(val, Int) else Int(int(val))
        elif key == "count":
            out["count"] = val if isinstance(val, Int) else Int(int(val))
        else:
            out[str(key)] = _python_to_nbt_tag(val, parent_key=str(key))
    return Compound({k: out[k] for k in sorted(out.keys())})


def _python_to_nbt_tag(value: Any, *, parent_key: str | None = None) -> Base:
    """Python 値または ``nbtlib`` タグを型付き ``nbtlib`` タグへ変換する。"""
    if isinstance(value, Base):
        return _canonicalize_tag(value)
    if isinstance(value, bool):
        return Byte(1 if value else 0)
    if isinstance(value, int):
        if -2_147_483_648 <= value <= 2_147_483_647:
            return Int(value)
        return Long(value)
    if isinstance(value, float):
        return Double(value)
    if isinstance(value, str):
        return String(value)
    if isinstance(value, Mapping):
        if parent_key == "Items":
            return _normalize_item_entry(value)
        return Compound(
            {
                str(k): _python_to_nbt_tag(v, parent_key=str(k))
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        )
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        if len(value) == 0:
            return List()
        if parent_key == "Items":
            items = [
                _normalize_item_entry(item) if isinstance(item, Mapping) else _python_to_nbt_tag(item)
                for item in value
            ]
        else:
            items = [_python_to_nbt_tag(item) for item in value]
        elem_cls = type(items[0])
        return List[elem_cls](items)
    if isinstance(value, (bytes, bytearray)):
        return ByteArray([b - 256 if b >= 128 else b for b in value])
    raise TypeError(f"NBT へ変換できない型です: {type(value).__name__}")


def coerce_to_be_compound(
    nbt: Compound | Mapping[str, Any] | str | None,
    *,
    strip_metadata: bool = True,
) -> Compound | None:
    """``{"snbt": "..."}``・生 SNBT 文字列・``nbtlib.Compound``・通常 Python ``Mapping`` を
    正規化済み ``nbtlib.Compound`` へ統一変換する（空 Compound は ``None``）。
    """
    if nbt is None:
        return None
    if isinstance(nbt, str):
        stripped = nbt.strip()
        if not stripped or stripped == "{}":
            return None
        parsed = nbtlib.parse_nbt(stripped)
        if not isinstance(parsed, Compound):
            raise ValueError(f"BlockEntity SNBT は Compound である必要があります: {stripped!r}")
        comp = parsed
    elif isinstance(nbt, Compound):
        comp = nbt
    elif isinstance(nbt, Mapping):
        if set(nbt.keys()) == {"snbt"} and isinstance(nbt["snbt"], str):
            return coerce_to_be_compound(nbt["snbt"], strip_metadata=strip_metadata)
        if not nbt:
            return None
        comp_tag = _python_to_nbt_tag(nbt)
        assert isinstance(comp_tag, Compound)
        comp = comp_tag
    else:
        raise TypeError(f"未対応の BlockEntity NBT 入力型です: {type(nbt).__name__}")

    cleaned = strip_be_runtime_metadata(comp) if strip_metadata else _canonicalize_tag(comp)
    assert isinstance(cleaned, Compound)
    if len(cleaned) == 0:
        return None
    return cleaned


def normalize_be_nbt(
    nbt: Compound | Mapping[str, Any] | str | None,
    *,
    strip_metadata: bool = True,
) -> dict[str, str] | None:
    """BlockEntity NBT を ``WorldSnapshot.nbt[pos]`` 標準形式 ``{"snbt": "<canonical>"}`` へ正規化する。

    空 Compound は登録せず ``None`` を返す。JSON 保存・辞書 ``==`` 比較と 100% 整合する。
    """
    comp = coerce_to_be_compound(nbt, strip_metadata=strip_metadata)
    if comp is None:
        return None
    return {"snbt": serialize_canonical_snbt(comp)}


# ---------------------------------------------------------------------------
# 32,767 文字上限検査 & 大容量 BlockEntity NBT 分割コマンド生成
# ---------------------------------------------------------------------------


def _emit_data_modify_value(
    pos: Vec3,
    state: BlockState,
    path: str,
    tag: Base,
    out_commands: list[str],
    *,
    max_utf16_len: int,
) -> None:
    """指定 NBT パスへ ``tag`` を 32,767 文字以内の ``data modify`` コマンド列で書き込む。"""
    direct = f"data modify block {pos.x} {pos.y} {pos.z} {path} set value {serialize_canonical_snbt(tag)}"
    if utf16_len(direct) <= max_utf16_len:
        out_commands.append(direct)
        return

    if isinstance(tag, List):
        init_cmd = f"data modify block {pos.x} {pos.y} {pos.z} {path} set value []"
        if utf16_len(init_cmd) > max_utf16_len:
            raise UnsafeBlockEntityOverwriteError([pos], {pos: state.id})
        out_commands.append(init_cmd)
        for item in tag:
            item_snbt = serialize_canonical_snbt(item)
            append_cmd = f"data modify block {pos.x} {pos.y} {pos.z} {path} append value {item_snbt}"
            if utf16_len(append_cmd) <= max_utf16_len:
                out_commands.append(append_cmd)
                continue
            # リスト要素は完全な 1 要素単位でのみ append を許可する
            # （Items 等のインベントリリストは空 {} 要素を保持できないため [-1] 追補を行わない）
            raise UnsafeBlockEntityOverwriteError([pos], {pos: state.id})
        return

    if isinstance(tag, Compound):
        init_cmd = f"data modify block {pos.x} {pos.y} {pos.z} {path} set value {{}}"
        if utf16_len(init_cmd) > max_utf16_len:
            raise UnsafeBlockEntityOverwriteError([pos], {pos: state.id})
        out_commands.append(init_cmd)
        for sub_key in sorted(tag.keys()):
            sub_path = f"{path}.{_format_nbt_path_segment(sub_key)}"
            _emit_data_modify_value(
                pos,
                state,
                sub_path,
                tag[sub_key],
                out_commands,
                max_utf16_len=max_utf16_len,
            )
        return

    raise UnsafeBlockEntityOverwriteError([pos], {pos: state.id})


def build_setblock_commands(
    pos: Vec3,
    state: BlockState,
    nbt: Compound | Mapping[str, Any] | str | None,
    *,
    suppress_updates: bool = True,
    max_utf16_len: int = MAX_CHAT_COMMAND_UTF16_LEN,
) -> list[str]:
    """1 セルの ``setblock``（必要に応じて ``data merge`` / ``data modify`` 分割）コマンド列を生成する。

    - ``is_block_entity(state)`` かつ ``nbt is None``（または空 Compound）のときは
      ``BlockInput.place`` の既存 BE 中身残留仕様を防ぐため ``{}`` を明示付与する。
    - 全コマンドが ``max_utf16_len``（既定 32,767 UTF-16 コード単位）以内であることを保証し、
      単一要素超過でコマンド復元不能な場合は ``UnsafeBlockEntityOverwriteError`` を送出する。
    """
    mode = "strict" if suppress_updates else "replace"
    state_str = state.to_string()
    comp = coerce_to_be_compound(nbt, strip_metadata=True)
    is_be = is_block_entity(state)

    if comp is None:
        nbt_suffix = "{}" if is_be else ""
        cmd = f"setblock {pos.x} {pos.y} {pos.z} {state_str}{nbt_suffix} {mode}"
        if utf16_len(cmd) > max_utf16_len:
            raise UnsafeBlockEntityOverwriteError([pos], {pos: state.id})
        return [cmd]

    full_snbt = serialize_canonical_snbt(comp)
    single_cmd = f"setblock {pos.x} {pos.y} {pos.z} {state_str}{full_snbt} {mode}"
    if utf16_len(single_cmd) <= max_utf16_len:
        return [single_cmd]

    # 32,767 文字超過時は空タグで初期配置し、トップレベルキーごとに data merge / data modify へ分割する
    commands: list[str] = []
    base_cmd = f"setblock {pos.x} {pos.y} {pos.z} {state_str}{{}} {mode}"
    if utf16_len(base_cmd) > max_utf16_len:
        raise UnsafeBlockEntityOverwriteError([pos], {pos: state.id})
    commands.append(base_cmd)

    for key in sorted(comp.keys()):
        val = comp[key]
        single_key_snbt = "{" + f"{_format_snbt_key(key)}:{serialize_canonical_snbt(val)}" + "}"
        merge_cmd = f"data merge block {pos.x} {pos.y} {pos.z} {single_key_snbt}"
        if utf16_len(merge_cmd) <= max_utf16_len:
            commands.append(merge_cmd)
            continue
        _emit_data_modify_value(
            pos,
            state,
            _format_nbt_path_segment(key),
            val,
            commands,
            max_utf16_len=max_utf16_len,
        )

    return commands


def can_restore_be_via_commands(
    pos: Vec3,
    state: BlockState,
    nbt: Compound | Mapping[str, Any] | str | None,
    *,
    max_utf16_len: int = MAX_CHAT_COMMAND_UTF16_LEN,
) -> bool:
    """対象 BlockEntity が 32,767 文字上限内のコマンド列で完全復元可能か事前検証する。"""
    try:
        build_setblock_commands(pos, state, nbt, suppress_updates=True, max_utf16_len=max_utf16_len)
        return True
    except UnsafeBlockEntityOverwriteError:
        return False
