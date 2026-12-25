# WorldForge Fabric Bridge (`tools/fabric-bridge`)

Minecraft `26.4.1`（DataVersion `5141`）向けの軽量 Fabric Mod ブリッジです。
Python 側 `worldforge.bridge.FabricBridgeAdapter` のループバック限定 HTTP + Bearer トークン認証契約に準拠し、シングルプレイ統合サーバーおよび専用サーバーの両方で以下を提供します。

- **ループバック限定 HTTP サーバー** (`127.0.0.1` 固定バインド、リダイレクト無効)
- **定数時間 Bearer トークン認証** (`MessageDigest.isEqual`)
- **ティック予算制御付き分割適用** (既定上限 `15 ms/tick`、操作順序厳守、次ティック持越し)
- **物理更新・ドロップ抑止および完全 BlockEntity NBT 往復**

## 対象バージョン

| 項目 | バージョン |
| :--- | :--- |
| Minecraft | `26.4.1` (DataVersion `5141`, 非難読化) |
| Fabric Loader | `0.20.1` |
| Fabric API | `0.170.1+26.4.1` |
| Fabric Loom | `1.20.2` |
| Java | JDK `25` |

## ビルド方法

本ディレクトリには `gradle-wrapper.jar` を含む `.jar` ファイルを一切含めません。
付属の `build.py` が OS 標準キャッシュ領域（Windows: `%LOCALAPPDATA%\worldforge\cache\gradle\`）へ Gradle を取得・展開して実行します。

```powershell
# 単体テスト + Mod JAR ビルド
python tools/fabric-bridge/build.py test build

# JDK 25 を明示指定する場合
python tools/fabric-bridge/build.py --java-home "C:\Program Files\Eclipse Adoptium\jdk-25.0.4.101-hotspot" test build
```

生成された Mod JAR は `tools/fabric-bridge/build/libs/worldforge-fabric-bridge-0.1.0.jar` に出力されます。

## 導入・認証設定

1. Minecraft `26.4.1` + Fabric Loader `0.20.1` + Fabric API `0.170.1+26.4.1` の `mods/` ディレクトリへ、ビルドした JAR を配置します。
2. 起動前に環境変数を設定します（任意）。

| 環境変数 | 既定値 | 説明 |
| :--- | :--- | :--- |
| `WORLDFORGE_BRIDGE_PORT` | `9100` | バインドするポート番号（常に `127.0.0.1` 限定） |
| `WORLDFORGE_BRIDGE_TOKEN` | 自動生成 | Bearer 認証トークン。未設定時は高エントロピーのランダムトークンを生成し、生トークンはログ出力しません |
| `WORLDFORGE_BRIDGE_MAX_TICK_BUDGET_MS` | `15` | 1 ティック当たりの適用時間上限 (ms) |

3. Python 側から `FabricBridgeAdapter` で接続します。

```python
from worldforge.bridge import FabricBridgeAdapter

adapter = FabricBridgeAdapter(
    "http://127.0.0.1:9100",
    auth_token="<WORLDFORGE_BRIDGE_TOKEN と同じ値>",
    tick_budget_ms=15,
)
caps = adapter.get_capabilities()
```

## HTTP エンドポイント

- `GET /v1/capabilities` — アダプタ名・MC バージョン・DataVersion・NBT 往復対応・ティック予算上限を返却
- `GET /v1/region?x=&y=&z=&dx=&dy=&dz=&includeNbt=true(&dimension=)` — 指定矩形領域のブロック状態と BlockEntity NBT を返却
- `POST /v1/apply` — `{ops|operations, suppressUpdates, spawnDrops, tickBudgetMs, dimension}` をメインスレッドのティック分割キューへ投入し、`{appliedCount, failedOps, droppedItems}` を返却

領域の上限は各辺 512、合計 262,144 セルです。適用は本文 16 MiB、32,768 操作までです。
待機中は切断検出のため JSON の先頭に空白を送信します。切断検出時または 60 秒経過時に未着手の操作を取り消します。
応答開始後のエラーは HTTP 200 の本文に {"error": "..."} として返るため、適用件数も確認してください。
Python 側の既定の通信タイムアウトは 65 秒です。結果不確定時は後続送信を中止し、再送前に実ワールドを再読取してください。

## テスト範囲と実機サーバー確認の区別

- 自動化されている Java 25 クロス言語 E2E（`WORLDFORGE_RUN_JAVA_BRIDGE_E2E=1`）は、Java 側 `BridgeTestServerMain`（`InMemoryWorldBridgeBackend`）を起動して Python `FabricBridgeAdapter` との **クロス言語 HTTP / Bearer 認証 / BlockEntity NBT 往復 / 3 相適用 / 安全 Undo 契約 E2E** を検証するものです。
- 実 Minecraft `26.4.1` サーバープロセス上での流体更新挙動、実チャンク上 BlockEntity の NBT 復元、および実ティック負荷下での `15 ms/tick` 予算制御は `InMemoryWorldBridgeBackend` では検証されないため、別途実機 Minecraft `26.4.1` サーバーでの確認が必要です。
