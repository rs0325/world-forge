# WF-16b ライブブリッジ規模ベンチマーク実測および WF-24 採否判定記録

- **判定日**: 2026-12-25
- **対象タスク**: WF-16b（Track L1: ライブブリッジ規模ベンチマーク・WF-24 採否判定・`FabricBridgeAdapter` 整備）
- **対象基準 Minecraft バージョン**: `26.4.1`（DataVersion `5141`）
- **正式判定**: **M2 で WF-24（軽量 Fabric Mod ブリッジ `tools/fabric-bridge`）を採用する**（`GdmcHttpBridge` は MC `1.21.11` 互換経路として維持）。

---

## 1. 一次情報確認結果（GDMC-HTTP 対応状況・既存調査根拠）

`docs/ARCHITECTURE.md` §5.2・§6.1 および `python/worldforge/bridge/gdmc_adapter.py`（WF-16a 調査結果）の一次情報確認は以下のとおりである。

1. **公式最新リリースと対応バージョン**:
   - `Niels-NTG/gdmc_http_interface`（GitHub Releases / Modrinth）の最新公式リリースは **`v1.8.4`**（`1.8.4-1.21.11`、公開日 `2026-05-29`、Fabric / NeoForge 対応）。
   - 対応対象は **Minecraft `1.21.11` 専用** であり、WorldForge の基準版である **Minecraft `26.4.1`（DataVersion `5141`）向け公式配布は未提供・非対応**。
2. **機能面の制約（`gdmc_adapter.py` 調査根拠）**:
   - `GdmcHttpBridge` は `supports_block_entity_roundtrip=False` を既定としており、既存 BlockEntity（チェスト等）の完全 NBT 読取・復元が未保証である。そのため安全ポリシー（`UnsafeBlockEntityOverwriteError`）により、BlockEntity を含む範囲のライブ適用・Undo が既定拒否される。
   - サーバー側メインスレッドでのティック予算制御（`<= 15 ms/tick` 分割適用）やループバック限定＋Bearer トークン認証を Python 側から直接強制できない。

---

## 2. 規模ベンチマーク実測値（`10^3` / `10^4` / `10^5` セル）

### 2.1 計測条件

- **ハーネス**: `python/worldforge/bridge/benchmark.py`（`python -m worldforge.bridge.benchmark --scales 1000 10000 100000 --seed 42 --json`）
- **環境**: Windows 64-bit / Python `3.12.15`（ワークツリー独立 `.venv`）
- **シーン構成**: 再現可能シード `seed=42`、`RIGID` + `GRAVITY`（砂・砂利）+ `DEPENDENT`（松明・ランタン・カーペット）+ BlockEntity NBT 付きチェストの 4 層混在シーン。`strict_physics=True` の `SimulatedMinecraftBridge` と SQLite インメモリ `UndoJournal` 上で、脱落・落下ゼロを確認しつつ計測。
- **競合スキップ条件**: 適用後に全体の 1% のセル（10 / 100 / 1,000 セル）へプレイヤー手修正を注入した状態で `LiveSessionManager.undo` を実行。

### 2.2 実測結果

全規模（`10^3〜10^5` セル）の計測対象は `SimulatedMinecraftBridge` と Python 側の差分・Undo 処理に限る。実 MC `26.4.1` のサーバー負荷、ティック時間、実サーバーでの BlockEntity NBT 復元は未計測。M2 の WF-24 実装時に実サーバーで負荷を測定し、適用前と Undo 後の NBT を照合する。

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

### 2.3 実測所見

- **線形スケーリングとメモリ余裕**: `10^3` → `10^5` セルまで、`plan_three_phase_diff` は `~21,000〜24,000 cells/s`、`apply_volume` / `undo` は `~3,600〜5,500 cells/s` で安定して線形推移した。`10^5` セル時の Peak RSS は `372.84 MiB`（Peak tracemalloc `95.93 MiB`）であり、アーキテクチャ上限（`<= 2 GiB`）に対して十分な余裕がある。
- **物理安全性の維持**: 全規模・全ステージ（通常適用・通常 Undo・競合スキップ Undo）で `dropped_items == 0`、`fallen_blocks == 0` を維持した。
- **サーバー側ティック分割の必要性**: `10^5` セル規模では 3 相合計 `113,850 ops`（BlockEntity `504` 件含む）が生成される。実 Minecraft サーバーの 1 ティック（50 ms）で一括反映するとサーバー凍結・クライアント切断のリスクがあるため、Java 側での `<= 15 ms/tick` 分割適用と完全 NBT 往復が不可欠である。

---

## 3. WF-24 正式採否判定と今後の経路

1. **正式判定: M2 で WF-24（軽量 Fabric Mod ブリッジ `tools/fabric-bridge`）を採用する**
   - **理由 1（基準版互換）**: `GDMC-HTTP v1.8.4` が MC `1.21.11` 専用であり、基準版 `26.4.1`（DataVersion `5141`）では動作しない。
   - **理由 2（大規模適用時のサーバー負荷制御）**: `10^5` セル規模（`113,850 ops`）でもクライアント側計画・Undo は線形にスケールするため、サーバー側の負荷を抑える設計として適用を `15 ms/tick` 予算内で分割実行する `tools/fabric-bridge` が必要。
   - **理由 3（完全 BlockEntity NBT 往復と安全性）**: 既定でチェスト等の既存 BlockEntity を保護・復元するため、`supports_block_entity_read=True` / `supports_block_entity_write=True` を満たす専用ブリッジが必須。
2. **Python 側クライアント先行整備（本タスク WF-16b で完了）**:
   - `python/worldforge/bridge/fabric_adapter.py` に `FabricBridgeAdapter` を標準ライブラリのみで実装し、`GET /v1/capabilities`・`GET /v1/region`・`POST /v1/apply`、ループバック専用 URL 強制（`127.0.0.1` / `localhost` / `::1`）、Bearer トークン認証（エラー文非漏洩）、`tick_budget_ms=15`・`suppress_updates`・完全 NBT 往復に対応済み。
   - M2 の WF-24 では Java 側（`tools/fabric-bridge`）をこの確定契約に合わせて実装すれば、`diff.py`・`undo_journal.py`・`FabricBridgeAdapter` を無変更で接続できる。
3. **`GdmcHttpBridge` の扱い**:
   - `python/worldforge/bridge/gdmc_adapter.py` の `GdmcHttpBridge` は削除せず、**MC `1.21.11` 互換経路** として維持する。
