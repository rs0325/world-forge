"""WorldForge MCP サーバー、薄い CLI ラッパー、および画像伝達 3層契約公開 API。"""

from worldforge.mcp.cli import main
from worldforge.mcp.image_contract import (
    SUPPORTED_VLM_PROVIDERS,
    BlindGenerationContractViolation,
    L3IngestionResult,
    L3Status,
    RenderedShotArtifact,
    VlmProvider,
    adapt_tool_result_for_vlm,
    assert_images_adapted,
    build_l1_inspection_content,
    evaluate_l3_ingestion,
    record_l1_delivery,
)
from worldforge.mcp.server import ExportFormat, WorldForgeService, create_mcp_server

__all__ = [
    "BlindGenerationContractViolation",
    "ExportFormat",
    "L3IngestionResult",
    "L3Status",
    "RenderedShotArtifact",
    "SUPPORTED_VLM_PROVIDERS",
    "VlmProvider",
    "WorldForgeService",
    "adapt_tool_result_for_vlm",
    "assert_images_adapted",
    "build_l1_inspection_content",
    "create_mcp_server",
    "evaluate_l3_ingestion",
    "main",
    "record_l1_delivery",
]
