"""Ported/Adapted from mc-blueprint/src/mcblueprint/volume.py (MIT License).

疎コンテナ（BlockVolume）および密 uint32 配列コンテナ（RegionVolume）。
uint32 インターン辞書による不変 sourceId 保持とクロップ整合をサポートする。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3

MAX_VOLUME = 100_000_000


class SourceIdInterner:
    """文字列 sourceId と uint32 コード（0=未設定）の単調増加・不変インターン辞書。"""

    def __init__(self) -> None:
        self._table: list[str | None] = [None]
        self._index: dict[str, int] = {}

    def intern(self, source_id: str | None) -> int:
        if source_id is None:
            return 0
        if not isinstance(source_id, str) or not source_id:
            raise WorldForgeError(f"sourceId は空でない文字列または None である必要があります: {source_id!r}")
        code = self._index.get(source_id)
        if code is None:
            code = len(self._table)
            if code > 0xFFFFFFFF:
                raise WorldForgeError("sourceId の種類数が uint32 上限を超えました")
            self._table.append(source_id)
            self._index[source_id] = code
        return code

    def resolve(self, code: int) -> str | None:
        idx = int(code)
        if idx < 0 or idx >= len(self._table):
            raise WorldForgeError(f"未登録の sourceId コードです: {idx}")
        return self._table[idx]

    @property
    def table(self) -> tuple[str | None, ...]:
        return tuple(self._table)

    def __len__(self) -> int:
        return len(self._table) - 1


@dataclass(frozen=True, slots=True)
class CellAttributes:
    """最終配置の属性。owner は予約を書ける責務、source は入力の出典。

    axis_auto は露出面に応じて軸を決める表面材を示す。
    """

    role: str | None = None
    element: str | None = None
    face: str | None = None
    reserved: str | None = None
    owner: str | None = None
    source: str | None = None
    operation: str | None = None
    axis_auto: bool = False


EMPTY_ATTRIBUTES = CellAttributes()


def _placement_attributes(
    previous: CellAttributes, incoming: CellAttributes, on_conflict: str,
) -> CellAttributes | None:
    if previous.reserved and (previous.owner is None or previous.owner != incoming.owner):
        if on_conflict == "skip" and incoming.reserved is None:
            return None
        raise WorldForgeError(
            f"予約セルへ配置できません: {previous.owner} <- {incoming.operation}"
        )
    if previous.reserved and incoming.reserved is None:
        return replace(incoming, reserved=previous.reserved, owner=previous.owner)
    return incoming


class BlockVolume:
    """疎な座標→BlockState コンテナ。後勝ち上書きで、未設定セルは air 扱い。

    ``write_bounds`` 指定時は範囲外への ``set`` を ``WorldForgeError`` として拒否する。
    """

    def __init__(self, *, write_bounds: AABB | None = None) -> None:
        self._write_bounds = write_bounds
        self._cells: dict[Vec3, int] = {}
        self._palette: list[BlockState] = []
        self._index: dict[BlockState, int] = {}
        self._attributes: dict[Vec3, CellAttributes] = {}
        self._source_interner = SourceIdInterner()
        self._source_ids: dict[Vec3, int] = {}

    @property
    def palette(self) -> list[BlockState]:
        return list(self._palette)

    @property
    def source_id_table(self) -> tuple[str | None, ...]:
        return self._source_interner.table

    def intern_source_id(self, source_id: str | None) -> int:
        return self._source_interner.intern(source_id)

    def resolve_source_id(self, code: int) -> str | None:
        return self._source_interner.resolve(code)

    def set(
        self,
        pos: Vec3,
        state: BlockState,
        attributes: CellAttributes = EMPTY_ATTRIBUTES,
        *,
        source_id: str | None = None,
        on_conflict: str = "error",
    ) -> None:
        if self._write_bounds is not None and not self._write_bounds.contains(pos):
            raise WorldForgeError(f"施工範囲外へ配置できません: {pos}")
        attributes = _placement_attributes(self.attributes(pos), attributes, on_conflict)
        if attributes is None:
            return
        index = self._index.get(state)
        if index is None:
            index = len(self._palette)
            self._palette.append(state)
            self._index[state] = index
        self._cells[pos] = index
        if attributes != EMPTY_ATTRIBUTES:
            self._attributes[pos] = attributes
        else:
            self._attributes.pop(pos, None)
        code = self._source_interner.intern(source_id)
        if code:
            self._source_ids[pos] = code
        else:
            self._source_ids.pop(pos, None)

    def attributes(self, pos: Vec3) -> CellAttributes:
        """未配置セルは空属性を返す。air の属性も保持する。"""
        return self._attributes.get(pos, EMPTY_ATTRIBUTES)

    def source_code_at(self, pos: Vec3) -> int:
        return self._source_ids.get(pos, 0)

    def source_id_at(self, pos: Vec3) -> str | None:
        return self._source_interner.resolve(self.source_code_at(pos))

    def get(self, pos: Vec3) -> BlockState | None:
        index = self._cells.get(pos)
        return None if index is None else self._palette[index]

    def crop(self, box: AABB) -> RegionVolume:
        """``box`` 範囲を RegionVolume へ切り出し、ブロック・属性・sourceId を整合保持する。"""
        out = RegionVolume(box)
        for pos, index in self._cells.items():
            if box.contains(pos):
                out.set(
                    pos,
                    self._palette[index],
                    self.attributes(pos),
                    source_id=self.source_id_at(pos),
                )
        return out

    def __contains__(self, pos: Vec3) -> bool:
        return pos in self._cells

    def __len__(self) -> int:
        return len(self._cells)

    def __iter__(self) -> Iterator[tuple[Vec3, BlockState]]:
        for pos, index in self._cells.items():
            yield pos, self._palette[index]

    def positions(self) -> Iterator[Vec3]:
        return iter(self._cells)

    def bounds(self) -> AABB | None:
        return AABB.from_points(self._cells)

    def count_by_state(self) -> dict[str, int]:
        """ブロック状態文字列ごとのセル数を降順で返す。"""
        counts = Counter(self._cells.values())
        ordered = sorted(counts.items(), key=lambda item: (-item[1], self._palette[item[0]].id))
        return {self._palette[index].to_string(): count for index, count in ordered}


class RegionVolume:
    """限定矩形のブロック・属性・sourceId を uint32 配列 ``(Y, Z, X)`` で保持する。未配置は 0。"""

    def __init__(self, bounds: AABB) -> None:
        self.region = bounds
        size = bounds.size
        self._blocks = np.zeros((size.y, size.z, size.x), dtype=np.uint32)
        self._attrs = np.zeros_like(self._blocks)
        self._source_ids = np.zeros_like(self._blocks)
        self._palette: list[BlockState | None] = [None]
        self._index: dict[BlockState, int] = {}
        self._attribute_palette = [EMPTY_ATTRIBUTES]
        self._attribute_index = {EMPTY_ATTRIBUTES: 0}
        self._source_interner = SourceIdInterner()
        self._has_reservations = False

    def _block_index(self, state: BlockState) -> int:
        if state not in self._index:
            self._index[state] = len(self._palette)
            self._palette.append(state)
        return self._index[state]

    def _attribute_id(self, attributes: CellAttributes) -> int:
        if attributes not in self._attribute_index:
            self._attribute_index[attributes] = len(self._attribute_palette)
            self._attribute_palette.append(attributes)
        self._has_reservations |= attributes.reserved is not None
        return self._attribute_index[attributes]

    def _offset(self, pos: Vec3) -> tuple[int, int, int]:
        p = pos - self.region.min
        return p.y, p.z, p.x

    @property
    def nbytes(self) -> int:
        """セル配列（blocks + attrs + source_ids）の合計バイト数。"""
        return self._blocks.nbytes + self._attrs.nbytes + self._source_ids.nbytes

    @property
    def palette(self) -> list[BlockState]:
        return self._palette[1:]

    @property
    def source_id_table(self) -> tuple[str | None, ...]:
        return self._source_interner.table

    def intern_source_id(self, source_id: str | None) -> int:
        return self._source_interner.intern(source_id)

    def resolve_source_id(self, code: int) -> str | None:
        return self._source_interner.resolve(code)

    def set(
        self,
        pos: Vec3,
        state: BlockState,
        attributes: CellAttributes = EMPTY_ATTRIBUTES,
        *,
        source_id: str | None = None,
        on_conflict: str = "error",
    ) -> None:
        if not self.region.contains(pos):
            raise WorldForgeError(f"領域外へ配置できません: {pos}")
        offset = self._offset(pos)
        attributes = _placement_attributes(self.attributes(pos), attributes, on_conflict)
        if attributes is None:
            return
        self._blocks[offset] = self._block_index(state)
        self._attrs[offset] = self._attribute_id(attributes)
        self._source_ids[offset] = self._source_interner.intern(source_id)

    def set_box(
        self,
        box: AABB,
        states: tuple[BlockState, ...],
        choices: np.ndarray | None,
        attributes: CellAttributes = EMPTY_ATTRIBUTES,
        *,
        source_id: str | None = None,
        on_conflict: str = "error",
        mask: np.ndarray | None = None,
    ) -> None:
        """矩形へ一括配置する。``choices`` / ``mask`` は ``(y, z, x)`` 順。"""
        if not self.region.contains(box.min) or not self.region.contains(box.max):
            raise WorldForgeError(f"領域外へ配置できません: {box}")
        lo, hi = box.min - self.region.min, box.max - self.region.min
        slices = (slice(lo.y, hi.y + 1), slice(lo.z, hi.z + 1), slice(lo.x, hi.x + 1))
        blocks = self._blocks[slices]
        attrs = self._attrs[slices]
        sources = self._source_ids[slices]
        indices = np.array([self._block_index(state) for state in states], dtype=np.uint32)
        values = indices[0] if choices is None else indices[choices]
        source_code = self._source_interner.intern(source_id)
        if not self._has_reservations:
            if mask is None:
                blocks[...] = values
                attrs[...] = self._attribute_id(attributes)
                sources[...] = source_code
            else:
                blocks[mask] = values if choices is None else values[mask]
                attrs[mask] = self._attribute_id(attributes)
                sources[mask] = source_code
            return
        previous = attrs.copy()
        writes = []
        for old in np.unique(previous if mask is None else previous[mask]):
            incoming = _placement_attributes(self._attribute_palette[old], attributes, on_conflict)
            if incoming is not None:
                writes.append((old, self._attribute_id(incoming)))
        for old, incoming in writes:
            selected = previous == old
            if mask is not None:
                selected &= mask
            blocks[selected] = values if choices is None else values[selected]
            attrs[selected] = incoming
            sources[selected] = source_code

    def get(self, pos: Vec3) -> BlockState | None:
        if not self.region.contains(pos):
            return None
        return self._palette[int(self._blocks[self._offset(pos)])]

    def attributes(self, pos: Vec3) -> CellAttributes:
        if not self.region.contains(pos):
            return EMPTY_ATTRIBUTES
        return self._attribute_palette[int(self._attrs[self._offset(pos)])]

    def source_code_at(self, pos: Vec3) -> int:
        if not self.region.contains(pos):
            return 0
        return int(self._source_ids[self._offset(pos)])

    def source_id_at(self, pos: Vec3) -> str | None:
        return self._source_interner.resolve(self.source_code_at(pos))

    def crop(self, box: AABB) -> RegionVolume:
        """``box`` 範囲を新たな RegionVolume へ切り出し、ブロック・属性・sourceId を再インターンして保つ。"""
        if not self.region.contains(box.min) or not self.region.contains(box.max):
            raise WorldForgeError(f"クロップ範囲が領域外です: {box}")
        lo, hi = box.min - self.region.min, box.max - self.region.min
        slices = (slice(lo.y, hi.y + 1), slice(lo.z, hi.z + 1), slice(lo.x, hi.x + 1))
        out = RegionVolume(box)

        sub_blocks = self._blocks[slices]
        block_map = np.zeros(len(self._palette), dtype=np.uint32)
        for old_idx in np.unique(sub_blocks):
            if old_idx != 0:
                state = self._palette[int(old_idx)]
                assert state is not None
                block_map[old_idx] = out._block_index(state)
        out._blocks[...] = block_map[sub_blocks]

        sub_attrs = self._attrs[slices]
        attr_map = np.zeros(len(self._attribute_palette), dtype=np.uint32)
        for old_idx in np.unique(sub_attrs):
            if old_idx != 0:
                attr_map[old_idx] = out._attribute_id(self._attribute_palette[int(old_idx)])
        out._attrs[...] = attr_map[sub_attrs]

        sub_sources = self._source_ids[slices]
        src_table = self._source_interner.table
        source_map = np.zeros(len(src_table), dtype=np.uint32)
        for old_code in np.unique(sub_sources):
            if old_code != 0:
                source_map[old_code] = out._source_interner.intern(src_table[int(old_code)])
        out._source_ids[...] = source_map[sub_sources]

        return out

    def __len__(self) -> int:
        return int(np.count_nonzero(self._blocks))

    def __contains__(self, pos: Vec3) -> bool:
        return self.get(pos) is not None

    def __iter__(self) -> Iterator[tuple[Vec3, BlockState]]:
        for y in range(self._blocks.shape[0]):
            for z in range(self._blocks.shape[1]):
                for x in np.flatnonzero(self._blocks[y, z]):
                    pos = self.region.min + Vec3(int(x), y, z)
                    yield pos, self._palette[int(self._blocks[y, z, x])]

    def positions(self) -> Iterator[Vec3]:
        return (pos for pos, _ in self)

    def bounds(self) -> AABB | None:
        return AABB.from_points(self.positions())


Volume = BlockVolume | RegionVolume
