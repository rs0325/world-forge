"""軽量 Fabric Mod ブリッジ（tools/fabric-bridge）向け Python クライアント。

ループバック限定 HTTP + Bearer トークン認証契約（``/v1/capabilities``,
``/v1/region``, ``/v1/apply``）に準拠し、``LiveWorldBridge`` Protocol を実装する。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any

from worldforge.bridge.diff import BlockOp, is_air
from worldforge.bridge.gdmc_adapter import TARGET_BASELINE_MC_VERSION
from worldforge.bridge.protocol import (
    ApplyPhaseResult,
    BridgeConnectionError,
    TargetCapabilities,
    WorldSnapshot,
)
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume

DEFAULT_FABRIC_BRIDGE_URL = "http://127.0.0.1:9100"
DEFAULT_TICK_BUDGET_MS = 15

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _validate_loopback_url(base_url: str) -> str:
    """ループバック専用 URL であることを検証し、正規化済みベース URL を返す。"""
    parsed = urllib.parse.urlparse(base_url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"FabricBridgeAdapter は http/https スキームのみ許可します: {parsed.scheme!r}"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("FabricBridgeAdapter の URL にユーザー情報を含めることはできません")
    hostname = (parsed.hostname or "").lower()
    if hostname not in _LOOPBACK_HOSTS:
        raise ValueError(
            "FabricBridgeAdapter はループバックアドレス (127.0.0.1 / localhost / ::1) のみ許可します: "
            f"{hostname or base_url!r}"
        )
    return base_url.strip().rstrip("/")


def _parse_block_entry(
    entry: Mapping[str, Any],
) -> tuple[Vec3, BlockState, dict[str, Any] | None]:
    pos = Vec3(int(entry["x"]), int(entry["y"]), int(entry["z"]))
    block_id = str(entry["id"])
    raw_state = entry.get("state")
    if isinstance(raw_state, Mapping) and raw_state:
        props = {
            str(k): str(v).lower() if isinstance(v, bool) else str(v)
            for k, v in raw_state.items()
        }
        state = BlockState.of(block_id, **props)
    elif "[" in block_id:
        state = BlockState.parse(block_id)
    else:
        state = BlockState.of(block_id)

    raw_nbt = entry.get("nbt")
    nbt: dict[str, Any] | None = None
    if isinstance(raw_nbt, Mapping):
        nbt = dict(raw_nbt)
    elif isinstance(raw_nbt, str) and raw_nbt and raw_nbt != "{}":
        nbt = {"snbt": raw_nbt}
    return pos, state, nbt


def _serialize_op(op: BlockOp) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "x": op.pos.x,
        "y": op.pos.y,
        "z": op.pos.z,
        "id": op.state.id,
    }
    if op.state.properties:
        payload["state"] = {k: v for k, v in op.state.properties}
    if op.nbt is not None:
        payload["nbt"] = op.nbt
    return payload


def _chunk_batches(
    ops: Sequence[BlockOp],
    *,
    max_batch_ops: int,
    max_chunks_per_batch: int,
) -> list[list[BlockOp]]:
    """フェーズ内の操作順序を厳守しつつ、チャンク数と件数上限でバッチ分割する。"""
    batches: list[list[BlockOp]] = []
    current: list[BlockOp] = []
    current_chunks: set[tuple[int, int]] = set()

    for op in ops:
        chunk_key = (op.pos.x // 16, op.pos.z // 16)
        chunk_limit_hit = (
            chunk_key not in current_chunks and len(current_chunks) >= max_chunks_per_batch
        )
        if current and (len(current) >= max_batch_ops or chunk_limit_hit):
            batches.append(current)
            current = []
            current_chunks = set()
        current.append(op)
        current_chunks.add(chunk_key)

    if current:
        batches.append(current)
    return batches


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class FabricBridgeAdapter:
    """``tools/fabric-bridge`` ループバック HTTP 契約準拠の ``LiveWorldBridge`` 実装。

    標準ライブラリ ``urllib.request`` のみを使用し、以下の契約に対応する:
    - ``GET /v1/capabilities``: 対応バージョン・NBT 往復・ティック予算上限の取得
    - ``GET /v1/region``: 矩形領域のブロック状態および完全 BlockEntity NBT の一括取得
    - ``POST /v1/apply``: ``tickBudgetMs`` 分割適用・物理更新抑止・完全 NBT 書込み
    """

    def __init__(
        self,
        base_url: str = DEFAULT_FABRIC_BRIDGE_URL,
        *,
        auth_token: str | None = None,
        tick_budget_ms: int = DEFAULT_TICK_BUDGET_MS,
        timeout_seconds: float = 15.0,
        max_batch_ops: int = 4096,
        max_chunks_per_batch: int = 8,
        dimension: str | None = None,
    ) -> None:
        self.base_url = _validate_loopback_url(base_url)
        if tick_budget_ms <= 0:
            raise ValueError(f"tick_budget_ms は正の整数である必要があります: {tick_budget_ms}")
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _RejectRedirects()
        )
        self._auth_token = auth_token if auth_token else None
        self.tick_budget_ms = int(tick_budget_ms)
        self.timeout_seconds = float(timeout_seconds)
        self.max_batch_ops = max(1, int(max_batch_ops))
        self.max_chunks_per_batch = max(1, int(max_chunks_per_batch))
        self.dimension = dimension

    def __repr__(self) -> str:
        return (
            f"FabricBridgeAdapter(base_url={self.base_url!r}, "
            f"tick_budget_ms={self.tick_budget_ms}, "
            f"auth_configured={self._auth_token is not None})"
        )

    def _redact(self, text: str) -> str:
        if self._auth_token and self._auth_token in text:
            return text.replace(self._auth_token, "[REDACTED]")
        return text

    def _build_url(self, path: str, params: dict[str, str] | None = None) -> str:
        query_params = dict(params) if params else {}
        if self.dimension:
            query_params["dimension"] = self.dimension
        query = urllib.parse.urlencode(query_params)
        return f"{self.base_url}{path}?{query}" if query else f"{self.base_url}{path}"

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> Any:
        url = self._build_url(path, params)
        headers = {"Accept": "application/json"}
        body: bytes | None = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if self._auth_token is not None:
            headers["Authorization"] = f"Bearer {self._auth_token}"

        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            reason = self._redact(str(exc.reason))
            raise BridgeConnectionError(
                f"FabricBridge HTTP エラー ({method} {path}): status={exc.code} {reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            detail = self._redact(str(exc.reason if isinstance(exc, urllib.error.URLError) else exc))
            raise BridgeConnectionError(
                f"FabricBridge 通信失敗 ({method} {path}): {detail}"
            ) from exc

        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BridgeConnectionError(
                f"FabricBridge 応答 JSON の解析に失敗しました ({method} {path}): {exc}"
            ) from exc

    def get_capabilities(self) -> TargetCapabilities:
        """``GET /v1/capabilities`` からサーバー能力宣言を取得する。"""
        data = self._request_json("GET", "/v1/capabilities")
        if not isinstance(data, Mapping):
            raise BridgeConnectionError(
                f"FabricBridge /v1/capabilities 応答がオブジェクトではありません: {type(data).__name__}"
            )

        notes = str(data.get("notes", ""))
        if not notes:
            data_version = data.get("dataVersion")
            max_budget = data.get("maxTickBudgetMs", self.tick_budget_ms)
            parts = [f"maxTickBudgetMs={max_budget}"]
            if data_version is not None:
                parts.insert(0, f"dataVersion={data_version}")
            notes = ", ".join(parts)

        return TargetCapabilities(
            adapter_name=str(data.get("adapterName", "fabric-bridge")),
            mc_version=str(data.get("mcVersion", TARGET_BASELINE_MC_VERSION)),
            supports_block_entity_read=data.get(
                "supportsBlockEntityRead", data.get("supports_block_entity_read")
            ) is True,
            supports_block_entity_write=data.get(
                "supportsBlockEntityWrite", data.get("supports_block_entity_write")
            ) is True,
            supports_suppress_updates=bool(data.get("supportsSuppressUpdates", True)),
            supports_chunk_batch=bool(data.get("supportsChunkBatch", True)),
            notes=notes,
        )

    def read_region(self, bounds: AABB) -> WorldSnapshot:
        """``GET /v1/region`` で指定 AABB のブロック状態と完全 BlockEntity NBT を読み取る。"""
        size = bounds.size
        params = {
            "x": str(bounds.min.x),
            "y": str(bounds.min.y),
            "z": str(bounds.min.z),
            "dx": str(size.x),
            "dy": str(size.y),
            "dz": str(size.z),
            "includeNbt": "true",
        }
        data = self._request_json("GET", "/v1/region", params=params)
        if isinstance(data, Mapping):
            entries = data.get("blocks")
        elif isinstance(data, list):
            entries = data
        else:
            entries = None

        if not isinstance(entries, list):
            raise BridgeConnectionError(
                "FabricBridge /v1/region 応答に blocks 配列が含まれていません"
            )

        volume = BlockVolume()
        nbt_map: dict[Vec3, dict[str, Any]] = {}
        for item in entries:
            if not isinstance(item, Mapping):
                continue
            pos, state, nbt = _parse_block_entry(item)
            if not bounds.contains(pos):
                continue
            if not is_air(state):
                volume.set(pos, state)
                if nbt is not None:
                    nbt_map[pos] = nbt

        return WorldSnapshot(bounds=bounds, volume=volume, nbt=nbt_map)

    def apply_phase_ops(
        self,
        ops: Sequence[BlockOp],
        *,
        suppress_updates: bool = True,
    ) -> ApplyPhaseResult:
        """``POST /v1/apply`` へ順序厳守のバッチ送信を行い、結果を座標単位で集約する。"""
        if not ops:
            return ApplyPhaseResult(applied_count=0)

        applied_count = 0
        failed_ops: list[tuple[Vec3, str]] = []
        dropped_items: list[tuple[Vec3, BlockState]] = []

        batches = _chunk_batches(
            ops,
            max_batch_ops=self.max_batch_ops,
            max_chunks_per_batch=self.max_chunks_per_batch,
        )

        for batch in batches:
            payload: dict[str, Any] = {
                "suppressUpdates": bool(suppress_updates),
                "spawnDrops": False,
                "tickBudgetMs": self.tick_budget_ms,
                "ops": [_serialize_op(op) for op in batch],
            }
            if self.dimension:
                payload["dimension"] = self.dimension

            try:
                resp = self._request_json("POST", "/v1/apply", payload=payload)
            except BridgeConnectionError as exc:
                err_msg = self._redact(str(exc))
                for op in batch:
                    failed_ops.append((op.pos, err_msg))
                continue

            if not isinstance(resp, Mapping):
                applied_count += len(batch)
                continue

            raw_failed = resp.get("failedOps", [])
            batch_failed = 0
            if isinstance(raw_failed, list):
                for item in raw_failed:
                    if not isinstance(item, Mapping):
                        continue
                    pos = Vec3(int(item["x"]), int(item["y"]), int(item["z"]))
                    msg = self._redact(str(item.get("error") or item.get("message") or "fabric-bridge error"))
                    failed_ops.append((pos, msg))
                    batch_failed += 1

            raw_applied = resp.get("appliedCount")
            if isinstance(raw_applied, int):
                applied_count += raw_applied
            else:
                applied_count += max(0, len(batch) - batch_failed)

            raw_drops = resp.get("droppedItems", [])
            if isinstance(raw_drops, list):
                for item in raw_drops:
                    if not isinstance(item, Mapping):
                        continue
                    pos = Vec3(int(item["x"]), int(item["y"]), int(item["z"]))
                    block_id = str(item["id"])
                    dropped_items.append((pos, BlockState.of(block_id)))

        return ApplyPhaseResult(
            applied_count=applied_count,
            failed_ops=tuple(failed_ops),
            dropped_items=tuple(dropped_items),
        )
