"""WorldForge ストレージ層（Volume・RegionSpool・静的 I/O・StateStore・排他ロック）。"""

from worldforge.storage._export_utils import DEFAULT_DATA_VERSION, DEFAULT_MINECRAFT_VERSION
from worldforge.storage.importers import AIR_IDS, ImportedSchematic, decode_varints, read_schematic
from worldforge.storage.litematic import (
    LITEMATIC_VERSION,
    bits_for,
    export_litematic,
    export_litematic_rows,
    iter_bit_array,
    pack_bit_array,
    unpack_bit_array,
)
from worldforge.storage.output_lock import lock_paths
from worldforge.storage.schem import encode_varint, export_schem, export_schem_rows
from worldforge.storage.spool import RegionSpool, RegionTile, iter_tile_bounds
from worldforge.storage.state_store import (
    BuildState,
    InspectionState,
    RevisionConflict,
    StateStore,
    atomic_write,
)
from worldforge.storage.volume import (
    EMPTY_ATTRIBUTES,
    MAX_VOLUME,
    BlockVolume,
    CellAttributes,
    RegionVolume,
    SourceIdInterner,
    Volume,
)

__all__ = [
    "AIR_IDS",
    "BlockVolume",
    "BuildState",
    "CellAttributes",
    "DEFAULT_DATA_VERSION",
    "DEFAULT_MINECRAFT_VERSION",
    "EMPTY_ATTRIBUTES",
    "ImportedSchematic",
    "InspectionState",
    "LITEMATIC_VERSION",
    "MAX_VOLUME",
    "RegionSpool",
    "RegionTile",
    "RegionVolume",
    "RevisionConflict",
    "SourceIdInterner",
    "StateStore",
    "Volume",
    "atomic_write",
    "bits_for",
    "decode_varints",
    "encode_varint",
    "export_litematic",
    "export_litematic_rows",
    "export_schem",
    "export_schem_rows",
    "iter_bit_array",
    "iter_tile_bounds",
    "lock_paths",
    "pack_bit_array",
    "read_schematic",
    "unpack_bit_array",
]
