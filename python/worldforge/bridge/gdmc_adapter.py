"""GDMC-HTTP アダプタ実装および Minecraft 26.4.1 ライブ対応境界仕様。

一次情報確認結果（2026-12-25 時点）:
- ``Niels-NTG/gdmc_http_interface``（GitHub Releases / Modrinth）の最新公式リリースは
  ``v1.8.4``（``1.8.4-1.21.11``、公開日 2026-05-29、対応版 Minecraft ``1.21.11`` Fabric/NeoForge）。
- 基準版 Minecraft **``26.4.1``（DataVersion 5141）向け公式 GDMC-HTTP 配布は未確認・未提供**。

``26.4.1`` 非対応時に ``tools/fabric-bridge`` へ差し替える際の ``LiveWorldBridge`` 境界と
Java 側必須エンドポイント仕様:
- Python 側は ``LiveWorldBridge`` Protocol（``get_capabilities`` / ``read_region`` /
  ``apply_phase_ops``）のみに依存し、``diff.py`` と ``undo_journal.py`` を無変更で再利用する。
- Java 側（``tools/fabric-bridge``、loopback 限定 HTTP + Bearer トークン認証）の必須契約:
  1. ``GET /v1/capabilities``:
     ``{adapterName, mcVersion, dataVersion, supportsBlockEntityRead, supportsBlockEntityWrite,
       supportsSuppressUpdates, maxTickBudgetMs}`` を返却。
  2. ``GET /v1/region?x&y&z&dx&dy&dz&includeNbt=true``:
     ``ServerWorld`` メインスレッドで矩形領域のブロック状態＋完全 BlockEntity NBT（SNBT/JSON）を一括取得。
  3. ``POST /v1/apply-phase``:
     ``{suppressUpdates, spawnDrops, ops: [{x, y, z, id, state, nbt}]}`` を受理し、
     ``MinecraftServer`` メインスレッド上で ``<= 15 ms/tick`` のティック分割適用を順序厳守で実行。
     成否・部分失敗座標一覧を返却し、``setBlockState`` フラグで近傍更新・ドロップを抑止する。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from typing import Any

from worldforge.bridge.diff import BlockOp, is_air
from worldforge.bridge.protocol import (
    ApplyPhaseResult,
    BridgeConnectionError,
    TargetCapabilities,
    WorldSnapshot,
)
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume

GDMC_LATEST_VERIFIED_RELEASE = "v1.8.4"
GDMC_LATEST_VERIFIED_MC_VERSION = "1.21.11"
TARGET_BASELINE_MC_VERSION = "26.4.1"


def _parse_block_entry(entry: dict[str, Any]) -> tuple[Vec3, BlockState, dict[str, Any] | None]:
    pos = Vec3(int(entry["x"]), int(entry["y"]), int(entry["z"]))
    block_id = str(entry["id"])
    raw_state = entry.get("state")
    if isinstance(raw_state, dict) and raw_state:
        props = {str(k): str(v).lower() if isinstance(v, bool) else str(v) for k, v in raw_state.items()}
        state = BlockState.of(block_id, **props)
    elif "[" in block_id:
        state = BlockState.parse(block_id)
    else:
        state = BlockState.of(block_id)

    raw_data = entry.get("data")
    nbt: dict[str, Any] | None = None
    if isinstance(raw_data, dict):
        nbt = raw_data
    elif isinstance(raw_data, str) and raw_data and raw_data != "{}":
        nbt = {"snbt": raw_data}
    return pos, state, nbt


def _serialize_op_for_gdmc(op: BlockOp, *, include_nbt: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "x": op.pos.x,
        "y": op.pos.y,
        "z": op.pos.z,
        "id": op.state.id,
    }
    if op.state.properties:
        payload["state"] = {k: v for k, v in op.state.properties}
    if include_nbt and op.nbt is not None:
        if "snbt" in op.nbt and len(op.nbt) == 1:
            payload["data"] = op.nbt["snbt"]
        else:
            payload["data"] = op.nbt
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


class GdmcHttpBridge:
    """GDMC-HTTP 公式エンドポイント仕様準拠の ``LiveWorldBridge`` 実装。

    標準ライブラリ ``urllib.request`` のみを使用し、``GET /blocks``,
    ``PUT /blocks?doBlockUpdates=...&spawnDrops=false``, ``GET /chunks`` に対応する。
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:9000",
        *,
        mc_version: str = GDMC_LATEST_VERIFIED_MC_VERSION,
        timeout_seconds: float = 10.0,
        max_batch_ops: int = 1024,
        max_chunks_per_batch: int = 4,
        supports_block_entity_roundtrip: bool = False,
        dimension: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.mc_version = mc_version
        self.timeout_seconds = timeout_seconds
        self.max_batch_ops = max(1, int(max_batch_ops))
        self.max_chunks_per_batch = max(1, int(max_chunks_per_batch))
        self._supports_be_roundtrip = supports_block_entity_roundtrip
        self.dimension = dimension

    def get_capabilities(self) -> TargetCapabilities:
        return TargetCapabilities(
            adapter_name="gdmc-http",
            mc_version=self.mc_version,
            supports_block_entity_read=self._supports_be_roundtrip,
            supports_block_entity_write=self._supports_be_roundtrip,
            supports_suppress_updates=True,
            supports_chunk_batch=True,
            notes=(
                f"GDMC-HTTP {GDMC_LATEST_VERIFIED_RELEASE} (確認済 MC {GDMC_LATEST_VERIFIED_MC_VERSION}); "
                f"基準版 {TARGET_BASELINE_MC_VERSION} 向け公式配布は未確認"
            ),
        )

    def _build_url(self, path: str, params: dict[str, str]) -> str:
        if self.dimension:
            params["dimension"] = self.dimension
        query = urllib.parse.urlencode(params)
        return f"{self.base_url}{path}?{query}" if query else f"{self.base_url}{path}"

    def _request_bytes(
        self,
        method: str,
        url: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> bytes:
        req_headers = {"Accept": "application/json"}
        if headers:
            req_headers.update(headers)
        req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BridgeConnectionError(f"GDMC-HTTP 通信失敗 ({method} {url}): {exc}") from exc

    def read_region(self, bounds: AABB) -> WorldSnapshot:
        """``GET /blocks`` で指定 AABB のブロック状態（および設定時は NBT）を読み取る。"""
        size = bounds.size
        params = {
            "x": str(bounds.min.x),
            "y": str(bounds.min.y),
            "z": str(bounds.min.z),
            "dx": str(size.x),
            "dy": str(size.y),
            "dz": str(size.z),
            "includeState": "true",
            "includeData": "true" if self._supports_be_roundtrip else "false",
        }
        url = self._build_url("/blocks", params)
        raw = self._request_bytes("GET", url)
        try:
            entries = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BridgeConnectionError(f"GDMC-HTTP /blocks 応答の解析に失敗しました: {exc}") from exc

        if not isinstance(entries, list):
            raise BridgeConnectionError(f"GDMC-HTTP /blocks 応答が配列ではありません: {type(entries).__name__}")

        volume = BlockVolume()
        nbt_map: dict[Vec3, dict[str, Any]] = {}
        for item in entries:
            pos, state, nbt = _parse_block_entry(item)
            if not bounds.contains(pos):
                continue
            if not is_air(state):
                volume.set(pos, state)
                if self._supports_be_roundtrip and nbt is not None:
                    nbt_map[pos] = nbt

        return WorldSnapshot(bounds=bounds, volume=volume, nbt=nbt_map)

    def read_chunks_raw(self, chunk_x: int, chunk_z: int, dx: int = 1, dz: int = 1) -> bytes:
        """``GET /chunks`` でチャンク NBT バイナリを取得する。"""
        params = {
            "x": str(chunk_x),
            "z": str(chunk_z),
            "dx": str(dx),
            "dz": str(dz),
        }
        url = self._build_url("/chunks", params)
        return self._request_bytes(
            "GET",
            url,
            headers={"Accept": "application/octet-stream"},
        )

    def apply_phase_ops(
        self,
        ops: Sequence[BlockOp],
        *,
        suppress_updates: bool = True,
    ) -> ApplyPhaseResult:
        """``PUT /blocks`` へチャンク分割バッチ送信し、部分失敗を座標単位で集約する。"""
        if not ops:
            return ApplyPhaseResult(applied_count=0)

        params = {
            "doBlockUpdates": "false" if suppress_updates else "true",
            "spawnDrops": "false",
        }
        url = self._build_url("/blocks", params)

        applied_count = 0
        failed_ops: list[tuple[Vec3, str]] = []
        batches = _chunk_batches(
            ops,
            max_batch_ops=self.max_batch_ops,
            max_chunks_per_batch=self.max_chunks_per_batch,
        )

        for batch in batches:
            payload = [
                _serialize_op_for_gdmc(op, include_nbt=self._supports_be_roundtrip)
                for op in batch
            ]
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                raw = self._request_bytes(
                    "PUT",
                    url,
                    body=body,
                    headers={"Content-Type": "application/json"},
                )
            except BridgeConnectionError as exc:
                for op in batch:
                    failed_ops.append((op.pos, str(exc)))
                continue

            if not raw.strip():
                applied_count += len(batch)
                continue

            try:
                resp_data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                applied_count += len(batch)
                continue

            if isinstance(resp_data, list) and len(resp_data) == len(batch):
                for op, item in zip(batch, resp_data, strict=True):
                    if isinstance(item, dict) and int(item.get("status", 1)) < 0:
                        failed_ops.append((op.pos, str(item.get("message", "gdmc error"))))
                    else:
                        applied_count += 1
            else:
                applied_count += len(batch)

        return ApplyPhaseResult(
            applied_count=applied_count,
            failed_ops=tuple(failed_ops),
        )
