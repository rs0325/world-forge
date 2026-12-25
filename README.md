# WorldForge

Minecraft（初期基準バージョン: `26.4.1` / DataVersion `5141`）向けの決定論的建築コンパイラ・二重形状検証エンジン・視覚フィードバック・ライブ設置ブリッジを統合する単一モノレポです。

## ディレクトリ構成

```text
world-forge/
├── docs/ARCHITECTURE.md          # 全体アーキテクチャ・ロードマップ設計書
├── NOTICE                        # サードパーティ出典・Mojang アセット非同梱宣言
├── third_party/LICENSES/         # 移植元のライセンス条文
├── pyproject.toml                # Python >= 3.12 パッケージ定義
├── python/worldforge/
│   ├── model/                    # 3D 整数座標・AABB・BlockState・直交変換
│   ├── storage/                  # Volume / RegionSpool / .schem / .litematic / StateStore / OutputLock
│   ├── blockdata/                # BlockData v3（VisualShape / PhysicalShape / OKLab 色）
│   ├── ir/                       # Authoring IR・建築部品・屋根・地形・造成・街区融合コンパイラ
│   ├── verify/                   # 二重形状検証エンジン（接触・ピンホール・片持ち・通行・造成）
│   ├── render/                   # ヘッドレス撮影・カメラプランナ
│   ├── bridge/                   # 3相混在差分・安全Undo・純Python MC 26.4.1 バニラプロトコルブリッジ
│   └── mcp/                      # FastMCP サーバー・CLI
└── tests/
    ├── unit/                     # 単体テスト
    └── integration/              # 統合・実バニラ server-26.4.1.jar ライブ E2E テスト
```

## セットアップ（Python 3.12）

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## テスト実行

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## ライセンスと Mojang アセットの扱い

- `mc-blueprint` 系からの移植コードは MIT License に従い、出典を `NOTICE`・`third_party/LICENSES/mc-blueprint.MIT` および各ファイル冒頭へ明記しています。
- Mojang 配布の `.jar`・生テクスチャ・モデル JSON 等のゲームアセットは本リポジトリに一切同梱しません。
