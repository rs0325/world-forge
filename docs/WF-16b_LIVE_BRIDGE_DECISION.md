# WF-16b ライブブリッジ規模ベンチマーク実測および MC 26.4.1 ブリッジ方式決定記録

- **初版判定日**: 2026-12-25 / **方式改定日**: 2026-12-26
- **対象タスク**: WF-16b（Track L1: ライブブリッジ規模ベンチマーク）→ WF-24 / Track 1（純 Python バニラプロトコルブリッジ刷新）
- **対象基準 Minecraft バージョン**: `26.4.1`（protocol `779` / DataVersion `5141`）
- **正式採用方式**: **純 Python MC `26.4.1` 通信プロトコル＋コマンドブリッジ（`VanillaProtocolBridge` + `LocalVanillaServer`、ローカル公式バニラ `server-26.4.1.jar`・Mod ゼロ）を採用する**（`GdmcHttpBridge` は MC `1.21.11` 互換経路として維持）。
  - *履歴注記*: 初版では Fabric Mod 方式を計画したが、Mod・Fabric Loader・Gradle 依存を排除し公式バニラ `server-26.4.1.jar` へ直接接続して完全なライブ E2E 検証を実現するため、Fabric Mod 構成は完全廃止し純 Python プロトコル実装へ刷新した。

---

## 1. 一次情報確認結果（GDMC-HTTP 対応状況・既存調査根拠）

`docs/ARCHITECTURE.md` §5.2・§6.1 および `python/worldforge/bridge/gdmc_adapter.py`（WF-16a 調査結果）の一次情報確認は以下のとおりである。

1. **公式最新リリースと対応バージョン**:
   - `Niels-NTG/gdmc_http_interface`（GitHub Releases / Modrinth）の最新公式リリースは **`v1.8.4`**（`1.8.4-1.21.11`、公開日 `2026-05-29`、Fabric / NeoForge 対応）。
   - 対応対象は **Minecraft `1.21.11` 専用** であり、WorldForge の基準版である **Minecraft `26.4.1`（DataVersion `5141`）向け公式配布は未提供・非対応**。
2. **機能面の制約（`gdmc_adapter.py` 調査根拠）**:
   - `GdmcHttpBridge` は `supports_block_entity_roundtrip=False` を既定としており、既存 BlockEntity（チェスト等）の完全 NBT 読取・復元が未保証である。そのため安全ポリシー（`UnsafeBlockEntityOverwriteError`）により、BlockEntity を含む範囲のライブ適用・Undo が既定拒否される。

---

## 2. 規模ベンチマーク実測値（`10^3` / `10^4` / `10^5` セル）

### 2.1 計測条件

- **ハーネス**: `python/worldforge/bridge/benchmark.py`（`python -m worldforge.bridge.benchmark --scales 1000 10000 100000 --seed 42 --json`）
- **環境**: Windows 64-bit / Python `3.12.15`（ワークツリー独立 `.venv`）
- **シーン構成**: 再現可能シード `seed=42`、`RIGID` + `GRAVITY`（砂・砂利）+ `DEPENDENT`（松明・ランタン・カーペット）+ BlockEntity NBT 付きチェストの 4 層混在シーン。`strict_physics=True` の `SimulatedMinecraftBridge` と SQLite インメモリ `UndoJournal` 上で、脱落・落下ゼロを確認しつつ計測。
- **競合スキップ条件**: 適用後に全体の 1% のセル（10 / 100 / 1,000 セル）へプレイヤー手修正を注入した状態で `LiveSessionManager.undo` を実行。

### 2.2 実測結果

| 規模 (cells) | 構成内訳 (RIGID / GRAVITY / DEPENDENT / BE) | ステージ | 実行時間 (s) | 操作数 (ops) | スループット (cells/s) | Peak tracemalloc (MiB) | RSS (MiB) | Peak RSS (MiB) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1,000** | 721 / 102 / 177 / 3 (競合 10) | `plan_three_phase_diff` | 0.0416 | 1,154 | 24,014.0 | 0.39 | 37.50 | 37.50 |
| **1,000** | 721 / 102 / 177 / 3 (競合 10) | `apply_volume` | 0.2599 | 1,154 | 3,847.8 | 0.84 | 38.94 | 39.74 |
| **1,000** | 721 / 102 / 177 / 3 (競合 10) | `undo_clean` | 0.2805 | 875 | 3,564.9 | 0.91 | 39.62 | 40.56 |
| **1,000** | 721 / 102 / 177 / 3 (競合 10) | `undo_conflict_skip` | 0.2340 | 865 | 4,273.2 | 0.91 | 39.29 | 40.93 |
| **10,000** | 7,316 / 899 / 1,785 / 34 (競合 100) | `plan_three_phase_diff` | 0.4795 | 11,434 | 20,853.5 | 4.16 | 41.03 | 45.74 |
| **10,000** | 7,316 / 899 / 1,785 / 34 (競合 100) | `apply_volume` | 2.0732 | 11,434 | 4,823.5 | 8.00 | 48.18 | 57.47 |
| **10,000** | 7,316 / 899 / 1,785 / 34 (競合 100) | `undo_clean` | 2.0085 | 8,750 | 4,978.7 | 8.95 | 52.79 | 66.95 |
| **10,000** | 7,316 / 899 / 1,785 / 34 (競合 100) | `undo_conflict_skip` | 2.0438 | 8,650 | 4,892.9 | 8.95 | 55.62 | 69.22 |
| **100,000** | 73,650 / 8,865 / 17,485 / 504 (競合 1,000) | `plan_three_phase_diff` | 4.6970 | 113,850 | 21,290.2 | 38.94 | 74.28 | 117.47 |
| **100,000** | 73,650 / 8,865 / 17,485 / 504 (競合 1,000) | `apply_volume` | 18.0345 | 113,850 | 5,544.9 | 85.99 | 130.83 | 235.29 |
| **100,000** | 73,650 / 8,865 / 17,485 / 504 (競合 1,000) | `undo_clean` | 18.0349 | 87,500 | 5,544.8 | 95.93 | 187.99 | 351.88 |
| **100,000** | 73,650 / 8,865 / 17,485 / 504 (競合 1,000) | `undo_conflict_skip` | 20.2630 | 86,500 | 4,935.1 | 95.88 | 209.45 | 372.84 |

---

## 3. MC 26.4.1 採用方式（純 Python バニラプロトコル直接接続）

1. **構成**:
   - `python/worldforge/bridge/mc_protocol_26_4_1.py`: MC `26.4.1`（protocol `779`）TCP クライアント・チャンクセクション復号（`Strategy$1` / `Strategy$3` 4096 要素バイオーム）・`ChunkCache`・`BlockEntityTagQuery`・`tellraw @s` 完了同期バリア。
   - `python/worldforge/bridge/nbt_codec.py`: 無名ルート NetworkNBT・型保持正規化 SNBT（`{"snbt": "..."}`）・32,767 文字超過時の `/setblock ... {}` + `/data merge` / `/data modify` 分割および復元不能 BE の事前保護。
   - `python/worldforge/bridge/vanilla_bridge.py`: `LiveWorldBridge` 完全互換の `VanillaProtocolBridge`（ループバック専用・X 方向連続 `/fill` 合体・8×8 タイル分割＋既存 `/forceload` 保全・実キャッシュ＋BE NBT 照合に基づく失敗判定・`tick_budget_ms` 送信量ペース制御）。
   - `python/worldforge/bridge/local_server.py`: ローカル公式 `server-26.4.1.jar`（`127.0.0.1`・`online-mode=false`・Mod ゼロ）の起動・停止ライフサイクル管理 `LocalVanillaServer`。
2. **`GdmcHttpBridge` の扱い**:
   - `python/worldforge/bridge/gdmc_adapter.py` の `GdmcHttpBridge` は MC `1.21.11` 互換経路として維持する。
