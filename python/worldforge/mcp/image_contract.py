"""画像伝達 3層契約（L1: emitted / L2: adapted / L3: ingested）。

盲目生成（``totalImageTokens: 0``）を構造的に防ぐため、
1. L1: MCP ツール結果へ非空 PNG の ``ImageContent`` と凡例 ``TextContent`` を組み立て、
       ``StateStore`` の単一 ``InspectionState`` へ記録する。
2. L2: MCP ``content`` 配列を各 VLM プロバイダ（``gemini`` / ``anthropic`` / ``openai``）の
       ネイティブ画像パートへ変換し、画像ドロップ時に ``BlindGenerationContractViolation`` を送出する。
3. L3: API 応答の ``usage_metadata`` から画像トークン計上を評価する（内訳非公開時は ``unverified``）。
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from mcp.types import ImageContent, TextContent

from worldforge.model.errors import WorldForgeError
from worldforge.storage.state_store import InspectionState, StateStore

VlmProvider = Literal["gemini", "anthropic", "openai"]
SUPPORTED_VLM_PROVIDERS: tuple[VlmProvider, ...] = ("gemini", "anthropic", "openai")
L3Status = Literal["verified", "unverified", "violated"]

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class BlindGenerationContractViolation(WorldForgeError):
    """視覚フィードバック画像が送出・変換・入力のいずれかで欠落したことを示す契約違反。"""


@dataclass(frozen=True, slots=True)
class RenderedShotArtifact:
    """L1 送出対象の撮影済み PNG と重畳凡例。"""

    shot_id: str
    png_path: Path
    legend: Mapping[str, Any]
    reused: bool = False


@dataclass(frozen=True, slots=True)
class L3IngestionResult:
    """L3（モデル入力トークン計上）評価結果。"""

    status: L3Status
    image_tokens: int | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "imageTokens": self.image_tokens,
            "reason": self.reason,
        }


def build_l1_inspection_content(
    summary: Mapping[str, Any],
    shots: Sequence[RenderedShotArtifact],
) -> tuple[list[TextContent | ImageContent], dict[str, str], list[str]]:
    """L1: 撮影 PNG を非空検証し ``[TextContent, ImageContent, ...]`` へ組み立てる。"""
    if not shots:
        raise BlindGenerationContractViolation("L1 違反: 送出する撮影ショットが 0 件です")

    image_blocks: list[ImageContent] = []
    rendered_hashes: dict[str, str] = {}
    delivered_shot_ids: list[str] = []
    overlay_legends: list[dict[str, Any]] = []

    for shot in shots:
        png_path = Path(shot.png_path)
        if not png_path.is_file():
            raise BlindGenerationContractViolation(
                f"L1 違反: ショット {shot.shot_id!r} の PNG ファイルが存在しません: {png_path}"
            )
        raw_png = png_path.read_bytes()
        if not raw_png or not raw_png.startswith(_PNG_SIGNATURE):
            raise BlindGenerationContractViolation(
                f"L1 違反: ショット {shot.shot_id!r} の PNG が空または不正形式です"
            )
        encoded = base64.b64encode(raw_png).decode("ascii")
        digest = f"sha256:{sha256(raw_png).hexdigest()}"
        rendered_hashes[shot.shot_id] = digest
        delivered_shot_ids.append(shot.shot_id)
        overlay_legends.append(dict(shot.legend))
        image_blocks.append(
            ImageContent(
                type="image",
                mimeType="image/png",
                data=encoded,
            )
        )

    payload = {
        "summary": dict(summary),
        "overlayLegends": overlay_legends,
        "deliveredShots": list(delivered_shot_ids),
        "l1Emitted": True,
        "imageCount": len(image_blocks),
    }
    text_block = TextContent(
        type="text",
        text=json.dumps(payload, ensure_ascii=False),
    )
    return [text_block, *image_blocks], rendered_hashes, delivered_shot_ids


def record_l1_delivery(
    state_store: StateStore,
    build_id: str,
    revision: int,
    rendered_hashes: Mapping[str, str],
    delivered_shot_ids: Sequence[str],
    *,
    synthetic: bool = False,
) -> InspectionState:
    """StateStore の単一 ``InspectionState`` へロック内で L1 送出済みショットを差分マージ記録する。"""
    if not delivered_shot_ids:
        raise BlindGenerationContractViolation("L1 違反: 記録する配信ショットが空です")

    return state_store.merge_inspection(
        build_id,
        revision,
        rendered_shots=rendered_hashes,
        delivered_shots=delivered_shot_ids,
        l1_emitted=True,
        synthetic=synthetic,
    )


def _extract_blocks(content_blocks: Any) -> Sequence[Any]:
    if hasattr(content_blocks, "content") and not isinstance(content_blocks, (list, tuple)):
        return content_blocks.content
    return content_blocks


def _block_type(block: Any) -> str | None:
    if isinstance(block, Mapping):
        value = block.get("type")
        return str(value) if value is not None else None
    value = getattr(block, "type", None)
    return str(value) if value is not None else None


def _block_field(block: Any, key: str, default: Any = None) -> Any:
    if isinstance(block, Mapping):
        return block.get(key, default)
    return getattr(block, key, default)


def adapt_tool_result_for_vlm(
    content_blocks: Sequence[Any] | Any,
    provider: str,
) -> list[dict[str, Any]]:
    """L2: MCP ツール結果の ``content`` 配列を各 VLM プロバイダのネイティブパート列へ変換する。"""
    if provider not in SUPPORTED_VLM_PROVIDERS:
        raise WorldForgeError(
            f"未対応の VLM プロバイダです: {provider!r}（対応: {SUPPORTED_VLM_PROVIDERS}）"
        )

    blocks = _extract_blocks(content_blocks)
    adapted: list[dict[str, Any]] = []

    for block in blocks:
        kind = _block_type(block)
        if kind == "text":
            text = _block_field(block, "text", "")
            if provider == "gemini":
                adapted.append({"text": str(text)})
            elif provider == "anthropic":
                adapted.append({"type": "text", "text": str(text)})
            else:
                adapted.append({"type": "input_text", "text": str(text)})
        elif kind == "image":
            mime_type = str(_block_field(block, "mimeType", "") or _block_field(block, "mime_type", ""))
            data = str(_block_field(block, "data", ""))
            if not mime_type or not data:
                raise BlindGenerationContractViolation(
                    f"L2 違反: 空の ImageContent を {provider} 向けに変換できません"
                )
            if provider == "gemini":
                adapted.append(
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": data,
                        }
                    }
                )
            elif provider == "anthropic":
                adapted.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime_type,
                            "data": data,
                        },
                    }
                )
            else:
                adapted.append(
                    {
                        "type": "input_image",
                        "image_url": f"data:{mime_type};base64,{data}",
                    }
                )
        else:
            raise WorldForgeError(f"未対応の MCP content ブロック種別です: {kind!r}")

    return adapted


def _extract_native_image_signature(
    part: Mapping[str, Any],
    provider: str,
) -> tuple[str, str] | None:
    """プロバイダ固有パートから ``(mime_type, sha256(base64_data))`` を抽出する。非画像なら None。"""
    if provider == "gemini":
        inline = part.get("inline_data")
        if isinstance(inline, Mapping):
            mime = inline.get("mime_type")
            data = inline.get("data")
            if isinstance(mime, str) and mime and isinstance(data, str) and data:
                return (mime, sha256(data.encode("ascii")).hexdigest())
        return None
    if provider == "anthropic":
        source = part.get("source")
        if (
            part.get("type") == "image"
            and isinstance(source, Mapping)
            and source.get("type") == "base64"
        ):
            mime = source.get("media_type")
            data = source.get("data")
            if isinstance(mime, str) and mime and isinstance(data, str) and data:
                return (mime, sha256(data.encode("ascii")).hexdigest())
        return None
    if provider == "openai":
        url = part.get("image_url")
        if part.get("type") != "input_image" or not isinstance(url, str):
            return None
        if not url.startswith("data:") or ";base64," not in url:
            return None
        header, payload = url.split(";base64,", 1)
        mime = header[len("data:") :]
        if not mime.startswith("image/") or not payload:
            return None
        return (mime, sha256(payload.encode("ascii")).hexdigest())
    raise WorldForgeError(f"未対応の VLM プロバイダです: {provider!r}")


def _extract_emitted_image_signatures(blocks: Sequence[Any]) -> list[tuple[str, str]]:
    signatures: list[tuple[str, str]] = []
    for block in blocks:
        if _block_type(block) != "image":
            continue
        mime = str(_block_field(block, "mimeType", "") or _block_field(block, "mime_type", ""))
        data = str(_block_field(block, "data", ""))
        if not mime or not data:
            raise BlindGenerationContractViolation(
                "L1/L2 違反: 空の MIME または画像データを含む ImageContent があります"
            )
        signatures.append((mime, sha256(data.encode("ascii")).hexdigest()))
    return signatures


def assert_images_adapted(
    content_blocks: Sequence[Any] | Any,
    adapted_parts: Sequence[Mapping[str, Any]],
    provider: str,
    *,
    expected_min_images: int = 1,
) -> int:
    """L2: 変換後パートに全画像の MIME と内容が欠落・置換なく保持されているか検証する。"""
    if provider not in SUPPORTED_VLM_PROVIDERS:
        raise WorldForgeError(f"未対応の VLM プロバイダです: {provider!r}")

    blocks = _extract_blocks(content_blocks)
    emitted_sigs = _extract_emitted_image_signatures(blocks)
    if len(emitted_sigs) < expected_min_images:
        raise BlindGenerationContractViolation(
            f"L1/L2 違反: MCP 出力画像数が不足しています（emitted={len(emitted_sigs)}, expected>={expected_min_images}）"
        )

    adapted_sigs = [
        sig
        for part in adapted_parts
        if (sig := _extract_native_image_signature(part, provider)) is not None
    ]
    if len(adapted_sigs) < len(emitted_sigs) or len(adapted_sigs) < expected_min_images:
        raise BlindGenerationContractViolation(
            f"L2 違反 ({provider}): 画像パートが変換時に欠落しました"
            f"（emitted={len(emitted_sigs)}, adapted={len(adapted_sigs)}）"
        )
    if adapted_sigs != emitted_sigs:
        raise BlindGenerationContractViolation(
            f"L2 違反 ({provider}): 変換後画像の MIME または画像データ内容が元の ImageContent と一致しません"
        )
    return len(adapted_sigs)


def _extract_image_token_count(usage_metadata: Mapping[str, Any]) -> int | None:
    direct_keys = (
        "totalImageTokens",
        "total_image_tokens",
        "image_tokens",
        "imageTokens",
        "input_image_tokens",
    )
    for key in direct_keys:
        if key in usage_metadata and usage_metadata[key] is not None:
            return int(usage_metadata[key])

    detail_keys = (
        "prompt_tokens_details",
        "promptTokensDetails",
        "input_tokens_details",
        "inputTokensDetails",
    )
    for key in detail_keys:
        details = usage_metadata.get(key)
        if isinstance(details, Mapping):
            for sub_key in ("image_tokens", "imageTokens"):
                if sub_key in details and details[sub_key] is not None:
                    return int(details[sub_key])
        elif isinstance(details, Sequence) and not isinstance(details, (str, bytes)):
            found = False
            total = 0
            for item in details:
                if not isinstance(item, Mapping):
                    continue
                modality = str(item.get("modality", "")).upper()
                if modality == "IMAGE":
                    count = item.get("token_count", item.get("tokenCount"))
                    if count is not None:
                        found = True
                        total += int(count)
            if found:
                return total
    return None


def evaluate_l3_ingestion(
    usage_metadata: Mapping[str, Any] | None,
    *,
    raise_on_zero: bool = True,
) -> L3IngestionResult:
    """L3: API 応答の ``usage_metadata`` から画像トークン計上を評価する。

    内訳非公開クライアント（該当フィールドなし／``None``）では ``status="unverified"`` を
    返して正常実行を止めない。内訳が存在し ``<= 0`` の場合は盲目生成契約違反として扱う。
    """
    if usage_metadata is None:
        return L3IngestionResult(
            status="unverified",
            image_tokens=None,
            reason="usage_metadata が提供されていないため L3 は unverified として継続します。",
        )

    image_tokens = _extract_image_token_count(usage_metadata)
    if image_tokens is None:
        return L3IngestionResult(
            status="unverified",
            image_tokens=None,
            reason="usage_metadata に画像トークン内訳が含まれないため L3 は unverified として継続します。",
        )

    if image_tokens <= 0:
        if raise_on_zero:
            raise BlindGenerationContractViolation(
                f"L3 違反: usage_metadata の画像トークン数が 0 以下です (image_tokens={image_tokens})"
            )
        return L3IngestionResult(
            status="violated",
            image_tokens=image_tokens,
            reason=f"usage_metadata の画像トークン数が 0 以下です (image_tokens={image_tokens})。",
        )

    return L3IngestionResult(
        status="verified",
        image_tokens=image_tokens,
        reason=f"画像トークン入力を確認しました (image_tokens={image_tokens})。",
    )
