"""BlockData 基盤（Mojang JAR キャッシュ・レポート変換・16x16 VisualShape マスク抽出）。"""

from __future__ import annotations

from worldforge.blockdata.geometry import (
    contact_area,
    contact_pixels,
    extract_visual_shape_from_blockstate,
    extract_visual_shape_from_elements,
    load_visual_shapes_from_client_jar,
    representative_visual_shapes,
    resolve_model_elements,
    transform_visual_shape,
    visual_shape_for_state,
)
from worldforge.blockdata.jars import (
    VERSION_MANIFEST_URL,
    cache_dir,
    download_client_jar,
    download_server_jar,
    read_client_entries,
    read_server_entries,
)
from worldforge.blockdata.reports import convert_blocks, read_data_version

__all__ = [
    "VERSION_MANIFEST_URL",
    "cache_dir",
    "contact_area",
    "contact_pixels",
    "convert_blocks",
    "download_client_jar",
    "download_server_jar",
    "extract_visual_shape_from_blockstate",
    "extract_visual_shape_from_elements",
    "load_visual_shapes_from_client_jar",
    "read_client_entries",
    "read_data_version",
    "read_server_entries",
    "representative_visual_shapes",
    "resolve_model_elements",
    "transform_visual_shape",
    "visual_shape_for_state",
]
