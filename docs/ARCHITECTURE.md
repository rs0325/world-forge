# WorldForge 全体アーキテクチャ・検証エンジン・ロードマップ設計書（v1.1 監査反映版）

> [!NOTE]
> 本設計書は、`mc-blueprint` 全7リポジトリの実装精査、検証・視覚フィードバック解剖、リアルタイム Minecraft 接続・VoxelShape・Python ライブラリ一次情報調査に基づき策定し、**重点監査（全20項目）の指摘反映と承認を完了した確定版（v1.1）** である。
>
> **確定事項（2026-12-25）**:
> - **初期基準 Minecraft バージョン**: **`26.4.1`**（DataVersion `5141`）
> - **ライブ連携主対象**: ローカル公式バニラ専用サーバー（`server-26.4.1.jar`、`127.0.0.1`・`online-mode=false`・Mod ゼロ）に対する純 Python 通信プロトコル＋コマンドブリッジ（`VanillaProtocolBridge` / MC 26.4.1 protocol 779）。`GdmcHttpBridge` は MC `1.21.11` 互換経路として維持する。
> - **Undo 安全ポリシー**: 完全復元未確認の BlockEntity 上書きは既定拒否、Undo 時の他者変更セルは競合スキップ＋座標報告。
> - **M1前半優先経路**: MCP サーバー（`ImageContent`）先行実装、CLI ラッパーは M1後半で追加。
> - **リポジトリ構成**: 単一ローカルモノレポとして新規初期化（`mc-blueprint` 系 `develop` から MIT 出典明記で移植）。

---

## 0. 設計の基本姿勢と解決する5大構造課題

`mc-blueprint` v2（`develop`）が到達した **「LLM（意味・構成・意匠・視覚批評） × 決定論的コンパイラ・自動接続・物理検証・実テクスチャ3Dレンダラ」** の責務分離を継承しつつ、従来の品質ボトルネックを最小の複雑性で解消する。

1. **100%単色ベタ塗り / ゴマ塩ノイズ** → 3D 低周波空間相関ノイズ＋環境勾配（接地・水際・法線・銅4段階 `waxed_` 酸化）を統合した **`MaterialShader`** と、`weather.py` の `age=0` リーク・`randomness` 正バイアスバグを修正したストリーミング風化基盤で解消。
2. **細部装飾の省略・破綻・ペラペラ破風** → 8層の内部正規化階層と **簡潔 AI 入力 IR**、壁面/水平面を統一した局所座標 `(u, v, w)` の **意味論的建築部品ノード（窓枠・柱頭・持ち送り・軒下・梁接合部・円筒/アーチ/螺旋階段・小物）**、偶数幅棟＆逆さ階段裏打ち対応 **`RoofAssembly`** で解消。
3. **接触面積不足・擬似浮遊・外皮ピンホールの素通り** → 描画形状（`VisualShape`、`16×16` マスク一本化）と衝突/支持形状（`PhysicalShape`）を分離した **二重形状モデル** と、面接触面積 $A_{\text{vis}}$・二段外皮ピンホール検査・`csgraph` 接地連結性・Dijkstra 片持ち長・スウィープ通行検査で解消。
4. **盲目生成（`totalImageTokens: 0`）** → Stage 0〜4 累積再検証ゲート、ROI 優先撮影＋XYZ断面＋番号バッジ/不変 `sourceId` ラベル重畳 Viewer、および **送出(`L1`)・変換(`L2`)・モデル入力(`L3`)の3層分離契約** で構造的に解消。
5. **静的出力と実ワールドの分断** → 静的出力（`.schem`/`.litematic`/`scene`）は純関数エクスポータとして分離しつつ、差分計画を共有する **`LiveWorldBridge`**（統一3相混在差分適用順＋競合検知付き安全 Undo＋既存地形読取）を導入（MC `26.4.1` 正経路は Mod ゼロの純 Python **`VanillaProtocolBridge`**、`GdmcHttpBridge` は `1.21.11` 互換経路）。

---

## 1. 単一モノレポ構成 & `mc-blueprint` 移植境界

### 1.1 ディレクトリ構成（`world-forge` 単一モノレポ）

```text
world-forge/
├── pyproject.toml                  # Python >= 3.12 (numpy, scipy, fastmcp, 3D noise adapter)
├── NOTICE                          # 出典一覧・Mojang アセット非同梱宣言
├── third_party/LICENSES/
│   └── mc-blueprint.MIT            # mc-blueprint 系移植コードの著作権・MIT 条文保全
├── data/                           # 非 Mojang 定義のみ Git 管理
│   ├── schemas/                    # Authoring IR / Normalized IR / BlockData v3 / VerificationReport
│   ├── parts/                      # 実行可能なパラメトリック建築部品テンプレート (YAML)
│   └── shaders/                    # 材質ブレンド・風化・地形地層プリセット (YAML)
├── python/worldforge/
│   ├── model/                      # [直接移植] vec.py, block.py, transform.py, errors.py
│   ├── storage/                    # [直接移植] volume.py, spool.py, schem.py, litematic.py,
│   │                               #           importers.py, state_store.py, output_lock.py
│   ├── blockdata/                  # [直接+拡張] jars.py, generator.py, sidecar.py,
│   │                               #           geometry.py (VisualShape/PhysicalShape), colors.py, index.py
│   ├── ir/                         # [再設計] normalizer.py, parts.py, primitives.py, roof.py,
│   │                               #         shaders.py, weather.py, auto_state.py,
│   │                               #         terrain.py, district.py, grading.py, compiler.py
│   ├── verify/                     # [再設計] contact.py, connectivity.py, pinhole.py,
│   │                               #         cantilever.py, clearance.py, traversal.py, semantic.py, engine.py
│   ├── render/                     # [拡張移植] scene.py, headless.py, camera_planner.py
│   ├── bridge/                     # [新規] diff.py (共有3相差分計画), undo_journal.py,
│   │                               #       mc_protocol_26_4_1.py, nbt_codec.py, vanilla_bridge.py,
│   │                               #       local_server.py, gdmc_adapter.py, live_workflow.py
│   └── mcp/                        # [再設計] server.py (FastMCP), cli.py, image_contract.py
├── viewer/                         # [直接+拡張] TypeScript (three.js 0.187 + deepslate 0.27 + Playwright)
│   └── src/                        # mesh/, light/ [直接移植], render/ (section_clip/overlays), ui/
├── tools/
│   └── shape-extractor/            # [新規・M1後半] 対象 MC 版実行時 Collision/Support VoxelShape 抽出ツール
└── tests/
    ├── fixtures/small_house/       # [M0 確定] 3トラック共通の正常/欠陥「小住宅リファレンス fixture」
    ├── unit/
    ├── integration/
    └── visual_golden/
```

```mermaid
flowchart LR
    Agent["AI Agent (VLM)"] <-->|"MCP (Text + ImageContent) / CLI"| MCP["worldforge.mcp"]
    MCP --> Store["storage.StateStore / RegionSpool (<=2GiB)"]
    MCP --> Norm["ir.Normalizer + Compiler (Parts/Roof/Terrain/Shader)"]
    MCP --> Ver["verify.Engine (VisualShape 16x16 + PhysicalShape)"]
    MCP --> Render["render.Headless + viewer (WebGL2/Playwright)"]
    BD["blockdata (BlockData v3)"] --> Norm
    BD --> Ver
    Store --> Static["Pure Exporters (.schem / .litematic / scene)"]
    Store --> Diff["bridge.plan_diff (3-Phase Diff)"]
    Diff --> Live["LiveWorldBridge (VanillaProtocolBridge 26.4.1 / GDMC-HTTP 1.21.11)"]
```

### 1.2 `mc-blueprint` 系資産の移植・廃棄境界マトリクス

| 区分 | 移植元リポジトリ / モジュール | WorldForge 配置先 | 責務境界と変更内容 |
| :--- | :--- | :--- | :--- |
| **① 直接移植** | `mc-blueprint`: `model/vec.py`, `model/block.py`, `operations/transform.py`, `errors.py` | `worldforge/model/` | 3×3 整数直交変換と `BlockState` 回転/反転をそのまま採用。 |
| **① 直接移植** | `mc-blueprint`: `volume.py`, `exporters/_spool.py`, `schem.py`, `litematic.py`, `importers.py`, `v2/state_store.py`, `output_lock.py` | `worldforge/storage/` | `64×Y×64` ストリーミング（2 GiB 制約）、`.schem`/`.litematic` 双方向 I/O、楽観ロックを採用。`sourceId` のみ `uint32` 拡張。 |
| **① 直接移植** | `mc-blueprint-blockdata`: `jars.py`, `reports.py`, `generator.py` | `worldforge/blockdata/` | Mojang 公式マニフェストからのローカル JAR 取得・SHA-1 照合・版別ビルドを採用。 |
| **① 直接移植** | `mc-blueprint-viewer`: `mesh/models.ts`, `atlas.ts`, `chunk.ts`, `light/*` | `viewer/src/mesh/`, `light/` | `deepslate` モデル解決・テクスチャアトラス・Worker 光伝播を採用。 |
| **② 拡張移植** | `mc-blueprint-blockdata`: `sidecar.py`, `colors.py`, `visuals.py`, `classification.py` + `mc-blueprint`: `v2/block_index.py` + `color-stats`: `colors.py` | `worldforge/blockdata/` | **BlockData v3**: `VisualShape`（`16×16` マスク正本）・実行時 `PhysicalShape`・接続互換表・半透明/6面 OKLab 色・銅4段階 `waxed_` 連鎖・`infested_*` 等除外タグを追加。 |
| **② 拡張移植** | `mc-blueprint`: `v2/auto_state.py`, `weather.py` | `worldforge/ir/` | `AutoStateLinker` を接続互換表対応へ拡張。`weather.py` は `required_halo` + snapshot→core 一括反映を継承し **`age=0` リークと `randomness` 正バイアスを修正**。 |
| **② 拡張移植** | `mc-blueprint`: `scene.py`, `render.py` + `mc-blueprint-viewer`: `pipeline.ts`, `still.ts`, `ui/*` | `worldforge/render/`, `viewer/src/` | XYZ `clipBox` 断面・仰角軒下カメラ・違反 ROI 自動クローズアップ・`V1..` バッジ＋`[S1]` ラベル重畳・`inspection_edge` 照明・未描画チャンク0件確認を追加。 |
| **③ 再設計** | `v2/ir.py`, `compiler.py`, `roof.py`, `building_junction.py`, `v2/physics.py`, `repair.py`, `traversal.py`, `terrain_*`, `v2/mcp_server.py`, `patterns/idioms/*.yaml` | `worldforge/ir/`, `verify/`, `mcp/` | 簡潔入力→8層内部 IR・実行可能建築部品・裏打ち/偶数棟/複合屋根・二重形状検証エンジン・有機地形/造成・3層画像伝達 MCP へ刷新。 |
| **④ 廃棄** | v1 `BuildSpec` 一式、固定箱プランナ、`detail.py`（`flat_ratio` イボ突起）、`critic.py`、`materialize.py`、独立乱数ゴマ塩混色、5マス格子豆腐ツリー、`vertex_runner.py` の画像破棄、`patterns/modules/*`（Z軸矛盾15本）・`layouts/*`、`color-stats` の `when:{}` パック・収集/PostgreSQL/GPU 基盤 | **持込禁止** | 品質劣化・スキーマ全滅・盲目生成の直接原因のため一切移植しない。 |

### 1.3 ライセンス・出典管理と Mojang アセット分離
- 移植コードの MIT 条文は `third_party/LICENSES/mc-blueprint.MIT` と `NOTICE`、各移植ファイル冒頭に明記。新規外部依存（NumPy / SciPy: BSD-3-Clause、3D ノイズライブラリ、GDMC-HTTP 等）は採用実バージョンの条文・保守状況（`opensimplex` 旧リポアーカイブ済みの移転先含む）を M0/M1 着手時に確定ロックする。
- Mojang 配布の `.jar`、生テクスチャ `.png`、モデル/blockstate JSON は **Git 管理・配布物に一切含めず**、OS 標準キャッシュ領域へ取得して数値派生メタデータのみ生成する。

---

## 2. 建築部位の階層化 & セマンティック建築 IR（WorldForge IR v1）

### 2.1 二層 IR 設計（AI 向け簡潔入力 IR → 内部8層正規化 IR）

`BuildSpec` の二の舞（スキーマ記述だけでトークンを浪費する問題）を防ぐため、**8層構造（`Site → District → Building → Story/Frame → Envelope/Roof → ArchitecturalPart → MaterialShader → BlockState`）は内部正規化 IR と検証・`sourceId` の正本**とし、AI エージェントが記述・パッチする入力 IR は「様式・ホスト・部品種別・位置・寸法・必要な上書き」のみに絞る。標準シェーダ・部位役割・`fallbackChain`・クリアランス箱・平坦仮想地盤（M1/M2）は `ir/normalizer.py` がテンプレートから自動補完する。

```json
{
  "irVersion": "worldforge.authoring.v1",
  "style": "medieval_cottage",
  "buildings": [
    {
      "id": "cottage",
      "size": [9, 7],
      "entryAnchor": [4, 0, 0],
      "stories": [
        {
          "id": "s1",
          "height": 4,
          "parts": [
            { "host": "south", "type": "opening.framed_door", "u": 4 },
            { "host": "south", "type": "opening.shuttered_window", "u": 1, "size": [2, 2] },
            { "host": "east",  "type": "opening.shuttered_window", "u": 3, "roles": { "glazing": "tinted_pane" } },
            { "host": "floor", "type": "prop.hearth_assembly", "u": 4, "v": 5 }
          ]
        }
      ],
      "roof": {
        "type": "gable",
        "axis": "x",
        "overhang": 1,
        "parts": [{ "host": "eaves", "type": "joint.beam_corbel" }]
      }
    }
  ]
}
```

### 2.2 統一局所座標 `(u, v, w)`・意味論的建築部品・不変 `sourceId`

1. **壁面・水平面を網羅する局所座標 `(u, v, w)` 規約**:
   - **壁面・軒面ホスト（外向き法線 $\mathbf{w} \in \{\pm\mathbf{X}, \pm\mathbf{Z}\}$）**: $\mathbf{v} = +\mathbf{Y}$（下→上）、$\mathbf{u} = \mathbf{v} \times \mathbf{w}$（屋外正対時の左→右）。$w > 0$ が屋外突出（庇・鎧戸・持ち送り）、$w < 0$ が壁内後退/彫込（後退ガラス）。
   - **水平面ホスト（床面 $\mathbf{w} = +\mathbf{Y}$ / 天井面 $\mathbf{w} = -\mathbf{Y}$）**: 親 `Story`/`Building` の正面方位 $\mathbf{f} \in \{\pm\mathbf{X}, \pm\mathbf{Z}\}$ から、**奥行軸 $\mathbf{v} = -\mathbf{f}$、幅軸 $\mathbf{u} = \mathbf{v} \times \mathbf{w}$** として一意定義し、外積ゼロ特異点を防ぐ（床は $w \ge 0$ が床上配置、天井は $w \ge 0$ が吊下げ）。
2. **意味論的建築部品カタログと構造/装飾の分離**:
   - **階間階段** は下階の `floor` に `circulation.stairs`（直線、`props.direction` はワールド方位で既定 north）または `circulation.spiral_stairs`（螺旋）を配置する。床の局所座標 `u, v` が初段または中心柱となる。Stage 1 で次階の床まで生成し、踏面の上 3 マスを切り抜く。
   - **開口・窓組 (`opening.*`)**: `shuttered_window`, `recessed_window`, `arch_window`, `dormer_window`, `framed_door`, `portico_entry`, `engawa_bay`。自動 `carve`＋後退ガラス＋上下階段枠＋両脇鎧戸を一括展開し、幅不足時はテンプレート側 `fallbackChain`（例: `shuttered_window` → `recessed_window` → `slit_window`）へ決定論的に縮退。
   - **構造・装飾接合 (`joint.*`)**: `column_base`, `column_capital`, `beam_corbel`, `knee_brace`。**構造支持属性 `structural: true` を持つ持ち送り・方杖・構造柱頭は Stage 1〜2 で生成**し、片持ち支持アンカーとして機能させる（純装飾部品のみ Stage 3）。
   - **軒下・破風・帯 (`eave.*` / `trim.*`)**: 妻側オーバーハング下面への逆さ階段裏打ち（`backed_bargeboard`）、垂木（`rafter_tails`）、角留め継ぎ帯（`belt_course_mitered`）。
   - **屋根組 (`RoofAssembly`)**: 奇数幅＝中央1列棟キャップ、**偶数幅＝中央2列対向階段／2列棟冠** で `v2/roof.py` の偶数幅棟消失バグを根絶。L/T字・入母屋は 2D 距離場統合（M2）。
   - **中間幾何・動線・小物 (`primitive.*` / `circulation.*` / `prop.*`)**: 連続壁厚円筒・円盤床・面接触アーチ・頭上自動 `carve` 付き階段/螺旋階段・壁付灯/プランター/暖炉/家具セット（M1後半以降で段階拡充）。
3. **不変 `sourceId`（再採番禁止）**:
   - 初回受理時に `id` 省略ノードへは `StateStore` の親スコープ単調増加カウンタ `nextPartSeq` で `<parentPath>.<shortType>_<seq>` を確定・永続化し、兄弟ノードの途中挿入・削除時も既存 `sourceId` を絶対に再採番しない。

### 2.3 空間相関 `MaterialShader` & `weather.py` バグ修正統合
- **低周波空間クラスタ混色**: 3D 空間相関ノイズ（2オクターブ fBm、波長 `6..14` マス）を `baseLayers` の累積重みへ写像し、形状クラス（`full`/`stairs`/`slab`/`wall`）と向きプロパティを 100% 保存する置換のみ許可。銅系は4段階酸化を既定 `waxed_*` で出力。
- **`weather.py` 2大バグの修正**:
  1. `age == 0.0` で即時短絡し、苔・ひび強度を `age * amount * (...)` の乗算ゲート式へ改める（`age=0` 劣化ゼロ保証）。
  2. セル独立ホワイトノイズの正加算を廃止し、ゼロ平均 3D 空間相関ノイズによる乗算変調 `clip(I * (1 + r * s_fBm), 0, 1)` と連続垂下ツタへ改める。

---

## 3. 検証エンジン設計（Verification Engine）

### 3.1 二重形状モデル（Dual-Shape Architecture）

衝突形状と描画形状は Minecraft 上で一致しない（フェンス高さ 1.5 vs 1.0、開いた扉、看板、クモの巣等）ため、2形状を明確に分離し、**面マスクは `16×16` を唯一の正本**とする（冗長な `4×4` 二重保持と `uint8` 精度喪失を廃止）。

| 形状種別 | 抽出源 | データ表現 | 担当検証 |
| :--- | :--- | :--- | :--- |
| **`VisualShape`** | クライアント JAR `blockstates` + `models/block` `elements` | `visFace16`: `uint64[6, 4]`（256 bit/面、16×16 正本）＋ `visBoxes16` | 面接触面積 $A_{\text{vis}}$、辺/点擬似浮遊、二段外皮ピンホール、視覚的食込み |
| **`PhysicalShape`** | 対象 MC 版実行時 `getCollisionShape` / `getBlockSupportShape` / `isFaceSturdy`（`tools/shape-extractor`、M1後半導入）＋ `sidecar.py` | 6面支持フラグ＋閉/開状態の 0..24 量子化衝突 AABB 群 | バニラ生存条件、柱/基礎支持、開口/通路クリアランス、スウィープ通行性 |

### 3.2 中核検証アルゴリズム（監査反映済み）

1. **厳密面接触面積 $A_{\text{vis}}$**: 隣接セル対 $(p, p+d)$ の対向 `visFace16` 論理積の `popcount` から接触画素数 $b \in \{0, \dots, 256\}$（$A_{\text{vis}} = b / 256$）をオンデマンド算出。中間保持する場合は `uint16` または用途別閾値 `bool` フラグのみ使用。
2. **辺/点のみの擬似浮遊検出 (`EDGE_OR_POINT_ONLY_CONTACT`)**: 6近傍すべてで $b = 0$（かつ有効な吊下げ/壁付 `PhysicalShape` 支持なし）のまま 18/26 近傍（斜め辺・頂点）にのみ非空気セルが存在するノードを error 検出。
3. **外皮ピンホール隙間の二段検査 (`ENVELOPE_GAP`)**:
   - **一次判定（投影検査）**: 外皮法線方向（屋根は $+Y$ と軒法線）に外皮厚み方向セルの `visFace16` 論理和をとり、`256 bit` 未満の未遮蔽候補セルのみ抽出（正常な段差階段＋裏打ち階段は誤検出されない）。
   - **二次判定（局所 `16³` 内部精査）**: 候補セルと6近傍のみ `visBoxes16` を `16×16×16` サブボクセル展開し、開口プラグを除いて室内空気〜外気が6連結貫通する場合のみ error（最小カット特定は初期要件から除外）。
4. **接触グラフによる接地連結性 (`UNGROUNDED_COMPONENT`)**: 非空気の単純ラベリング（背中合わせ階段の誤連結）を避け、有効接触辺（$A_{\text{vis}} \ge \theta_{\text{contact}}$ または正規 `PhysicalShape` 支持）のみの疎グラフ上で `scipy.sparse.csgraph.connected_components` を実行。地盤アンカー非連結成分を `sourceId` 集約報告。
5. **重み付き最短経路による片持ち・スパン検査 (`CANTILEVER_OVERLIMIT` / `UNSUPPORTED_COLUMN`)**: 接地済みの基礎/柱/耐力壁を始点とし、鉛直支持 `0.0`・Stage 1〜2 の構造持ち送り（`structural=true`）経由 `0.5`・水平隣接 `1.0` の有向疎グラフ上で **`scipy.sparse.csgraph.dijkstra`** を実行し、役割別上限を判定。
6. **クリアランス侵入 (`CLEARANCE_INTRUSION`) & スウィープ通行性 (`TRAVERSAL_UNREACHABLE`)**:
   - 予約箱と実配置ブロック（通行系は開状態 `PhysicalShape`）の AABB 交差を検出。
   - M1 通行検査は **床・上下ハーフ・直進/コーナー階段・開状態扉/ゲート** に絞り、隣接ステップ $(p \to q)$（踏面高差 $\Delta h \in [-1.0, +0.5]$）間で **移動途中を包含するスウィープ外接箱（高さ `1.8` マス）と `PhysicalShape` の交差** を判定（はしご・足場等の垂直移動は M2 へ分離）。
7. **性能方針と検証基準**:
   - メモリハード上限は `<= 2 GiB` とし、処理時間・追加 RSS（例: `256×128×256` で暫定目標 `~300 MiB / < 1s`）は大規模領域で別途確認する。
   - M1後半の代表建築は Windows x64、Python 3.12.15 で各 1 回、Stage 4 の `VerificationEngine.verify` のみを計測した。時間は `perf_counter`、ピークは検証中の `tracemalloc` 追跡量。コンパイル・描画を除き、プロセス全体の RSS やネイティブ確保量は未計測。

     | 建築 | 時間 | ピーク | 検証結果 |
     | --- | ---: | ---: | --- |
     | `grand_hall` | 143.93 ms | 0.82 MiB | 違反なし |
     | `cylinder_tower` | 73.70 ms | 0.24 MiB | 違反なし |
     | `large_hall_25x17_2F` | 803.26 ms | 1.45 MiB | 片持ち上限超過 4 件 |

     前 2 件は `tests/integration/test_m1b_end_to_end.py` の風化済みホールと円筒塔。最後は同ファイルの直線階段付き 2 階建てを 25×17、玄関の u を 12 に変更し、追加の中間支持なしで検証した。

   - テストは **定義済み欠陥 fixture 検出 100% かつ 定義済み正常 fixture 誤検出 0 件** の両面ゲートとする。

---

## 4. 段階的生成・検証ゲート & マルチモーダル視覚フィードバック

### 4.1 Stage 0〜4 ゲートと累積再検証

M1〜M2 の Stage 0 は平坦仮想地盤＋`entryAnchor` のみとし（造成ゲートは M3 で有効化）、構造支持に必要な持ち送り・柱頭は Stage 1〜2 で生成することで Stage 間の依存循環を解消する。さらに後段階の変更で前段階構造が壊れないよう、**M1 ではパッチ・Stage 確定時に対象棟の成立済み全ゲート（Stage $0 \dots k$）を一括再検証**する（未計測な増分連結性更新は行わない）。

| Stage | 対象 | 必須決定論的ゲート（前段階の累積再検証を含む） | Stage 確定時の必須視点 |
| :--- | :--- | :--- | :--- |
| **`0: site_anchor`** | 敷地境界・仮想地盤・`entryAnchor` *(M3 で造成・擁壁追加)* | 境界内・`contextPolicy`（危険/異世界ブロック0件）・基礎予定域整合 | 斜俯瞰1枚 *(M3: 地盤断面追加)* |
| **`1: structural_frame`** | 基礎・柱・梁・床・主階段 | 接地連結性・柱直下支持・`entryAnchor` → 各階床のスウィープ通行到達 | 対角斜俯瞰2枚＋階段室鉛直断面 |
| **`2: envelope_roof`** | 外壁・屋根（裏打ち・偶数棟）＋**構造持ち送り/柱頭 (`structural=true`)** | Stage 0〜1 再検証（通行検査時のみ予定玄関の上下 2 セルを仮開口）＋二段ピンホール0件・擬似浮遊0件・Dijkstra 片持ち上限内 | 4正面立面＋**仰角軒下ショット** |
| **`3: openings_trims`** | 窓・扉・純装飾部品 | **Stage 0〜2 累積再検証**＋開口クリアランス0違反・`entryAnchor` 実扉開通・`AutoState` 整合 | 主要ファサード近接（`[S1]` ラベル付）＋細部近接 |
| **`4: props_weathering`** | 内装小物・`MaterialShader`・風化 | **Stage 0〜3 累積再検証**＋バニラ生存条件0違反・室内動線非遮蔽・`age` 整合 | 外観完成俯瞰＋変更階/1階代表 Y 水平断面 |

### 4.2 ROI 優先撮影・Viewer 拡張・3層画像伝達契約

- **単一 `InspectionState`（MCP / CLI 共通）**: `StateStore` が `(buildId, revision)` ごとの `renderedShots` / `deliveredShots` を一元管理。パッチ直後は **変更 AABB＋未解決違反 ROI（1〜4枚）** のみ撮影し、`advance_stage` 時のみ未撮影の必須視点を差分追加（同一 `revision` 画像を再利用、多階断面は変更階＋1階代表に制限し6枚上限内へ収める）。
- **Viewer 拡張**: XYZ `clipBox` 任意断面、仰角軒下カメラ、違反自動 ROI クローズアップ（遮蔽物自動カット）、`inspection_edge`（均等環境光＋1px輪郭強調）、`V1..` 違反バッジ＋`[S1]` 不変 `sourceId` ラベル重畳、未描画チャンク0件確認。
- **画像伝達 3層分離（`totalImageTokens: 0` 構造防止）**:
  - **`L1 (emitted)`**: MCP サーバーが `CallToolResult.content` へ非空 `ImageContent` を含めて送出した事実。
  - **`L2 (adapted)`**: クライアント／評価ハーネスが `ImageContent` をモデル API のネイティブ画像パートへ欠落なく変換した事実（**通常 CI でモック検証を強制**）。
  - **`L3 (ingested)`**: 実 API 応答の画像トークン計上確認（内訳取得対応 API の独立統合テストで実施。内訳非公開クライアントは `L3="unverified"` 記録とし、正常実行を停止させない）。

---

## 5. リアルタイム Minecraft 設置・修正ブリッジ

### 5.1 静的出力との責務分離・統一 3相混在差分適用・競合安全 Undo

1. **責務分離**: 静的出力（`export_schem`, `export_litematic`, `export_scene`）は `Volume` のみを受け取る純関数とする。`plan_diff(before, after)` を共有層とし、ライブ操作（`read_region`, `apply_diff`, `undo`）は **`LiveWorldBridge`** 専用の責務とする。
2. **統一 3相混在差分適用順（設置・修正・Undo すべて同一パイプライン）**:
   ブロックを `DEPENDENT`（松明・ランタン・扉・ベッド・植物・看板・カーペット・積雪・液体・壁付部品）、`GRAVITY`（砂・砂利・コンクリートパウダー・金床・足場等）、`RIGID`（その他自立固体・階段・ハーフ・塀・持続葉）に分類し、物理更新・ドロップ抑止フラグ併用で適用する：
   - **Phase 1（依存物/重力先行撤去、$Y \downarrow$）**: 変更セルおよび Phase 2 で支持体が変更・撤去される隣接 `DEPENDENT` / `GRAVITY` を上から撤去。
   - **Phase 2（`RIGID` 支持体変更、撤去 $Y \downarrow$ → 設置/置換 $Y \uparrow$）**。
   - **Phase 3（`GRAVITY` $Y \uparrow$ → `DEPENDENT`・二体ブロック $Y \uparrow$ ＋ NBT 反映）**。
   - **最終読戻し（Readback）**: 変更座標群を再読取し、`applied_state` と部分失敗の有無をジャーナル確定。
3. **事前保護と競合検知付き安全 Undo**:
   - **事前保護**: 現在のアダプタで完全な NBT 取得・復元が確認できない既存 BlockEntity（チェスト等）が変更範囲に含まれる場合は既定で適用拒否（`UNSAFE_BLOCK_ENTITY_OVERWRITE`）。
   - **競合照合 Undo**: `undo(tx_id)` 時は現在ワールド状態を読戻して `applied_state` と照合し、一致セルのみ逆差分を同一の3相パイプラインで適用＋再読戻し確認。設置後にプレイヤーが手修正した不一致セルは既定で上書きせず `conflictCells` として報告する。

### 5.2 既存接続方式の選定と純 Python バニラプロトコル直接接続（一次情報ベース）

| 方式 | 一次情報・特徴 | 採用方針 |
| :--- | :--- | :--- |
| **純 Python バニラプロトコルブリッジ (`VanillaProtocolBridge` / protocol 779)** | ローカル公式 `server-26.4.1.jar`（`127.0.0.1`・`online-mode=false`・**Mod ゼロ**）へ直接 TCP 接続。`LevelChunkWithLight` + 個別 `BlockEntityTagQuery` で完全 NBT 往復、X 方向連続 `/fill` 合体、32,767 文字分割、`tellraw @s` 完了同期バリア、8×8 タイル分割＋既存 `/forceload` 保全、`tick_budget_ms` ペース制御を提供。 | **【26.4.1 正式採用（Mod 完全廃止）】** 実公式バニラ `26.4.1` サーバーで Mod・Gradle・Fabric API 依存ゼロのまま完全ライブ E2E 動作。 |
| **GDMC-HTTP (`1.8.4` / MC `1.21.11` 確認済)** | Fabric/NeoForge 対応、シングルプレイ統合サーバー＆専用サーバー両対応。HTTP ブロック読取/設置・チャンク NBT 取得・物理更新抑止あり。ネイティブ Undo なし。**`26.4.1` 配布は未提供**。 | **【MC `1.21.11` 互換経路として維持】** `GdmcHttpBridge` を残し、`26.4.1` は `VanillaProtocolBridge` を使用。 |
| **WorldEdit 7.4 / FAWE API** | Java 内部 API で標準外部 HTTP/WS なし。FAWE は Paper 専用中心。 | **【初期スコープ外】** 将来 Paper 大規模運用が必要になった場合のみ再評価。 |
| **Vanilla RCON / Axiom・Litematica ライブ** | RCON は高速領域読取不可・統合サーバー標準運用なし。Axiom/Litematica は公式外部自動編集 RPC 未確認。 | **【ライブ非採用】** Litematica は静的 `.litematic` 出力で対応。 |

---

## 6. 並列段階ロードマップ（M0 / M1前半 / M1後半 / M2 / M3）と Non-Goals

```mermaid
flowchart LR
    M0["M0: 最小コア移植・共通小住宅fixture・代表VisualShape・基本撮影"]

    subgraph M1a["M1前半: 薄切り垂直実証 (並列)"]
        T1a["T1a: 基本地形+地層シェーダ"]
        B1a["B1a: 小住宅部品+接触/ピンホール検証+MCP視覚修正ループ"]
        L1a["L1a: 3相差分+競合Undo+GDMC限定設置"]
    end

    subgraph M1b["M1後半: 単体完成 & 実測 (並列)"]
        T1b["T1b: 緩斜面補間+有機樹木"]
        B1b["B1b: 実行時PhysicalShape+大型単体/小物+MaterialShader/Weather+Stage累積ゲート"]
        L1b["L1b: 模擬ブリッジ計測 -> WF-24採否判定"]
    end

    subgraph M2["M2: スケール拡張 (並列)"]
        T2["T2: 大型地形+RegionSpool広域生成"]
        B2["B2: L/T字・入母屋複合屋根+District街区"]
        L2["L2: 純Pythonバニラプロトコルブリッジ (MC 26.4.1 / Modゼロ)"]
    end

    M3["M3: 地形×建築・街区の自然な造成融合 & 実ワールドE2E"]

    M0 --> T1a & B1a & L1a
    T1a --> T1b --> T2 --> M3
    B1a --> B1b --> B2 --> M3
    L1a --> L1b --> L2 --> M3
    L1b -. "GDMC十分時" .-> M3
```

### 6.1 マイルストーン・Issue 分割一覧

| 段階 | Issue 案 | トラック | 依存 | 完成範囲と受け入れ基準 |
| :--- | :--- | :--- | :--- | :--- |
| **M0** | **WF-01**: モノレポ初期化・`model`/`storage` 移植・静的出力 | Core | なし | MIT 出典保全、Mojang アセット非同梱、`.schem`/`.litematic` 往復、`<=2GiB` スプールテスト通過。 |
| **M0** | **WF-02a**: 最小共有契約＋共通「小住宅 fixture」＋代表30種 `VisualShape` | Contract | WF-01 | `ResolvedCell`/`sourceId`/`ViolationItem` 最小契約、代表ブロック `16×16` マスク、**3トラック共通の小住宅 fixture（正常＋欠陥）** 確定。 |
| **M0** | **WF-03**: Viewer 移植・XYZ `clipBox` 断面・バッジ/`sourceId` ラベル基本撮影 | Viewer | WF-01, WF-02a | 小住宅 fixture で立面・断面・`V1` バッジ・`[S1]` ラベル PNG を未描画チャンク0件で出力。 |
| **M1前半** | **WF-11a**: 基本ハイトフィールド地形＋傾斜/高度地層シェーダ | **Track T1** | WF-02a | 単色岩肌を解消した基本地形生成と断面確認。 |
| **M1前半** | **WF-13a**: 簡潔入力 IR 正規化器＋小住宅コア部品（窓・扉・柱頭・持ち送り・裏打ち切妻屋根） | **Track B1** | WF-02a | 壁/水平面 `(u,v,w)` 変換、不変 `sourceId`、偶数幅棟＋逆さ階段裏打ち切妻屋根、テンプレート縮退。 |
| **M1前半** | **WF-14a**: `16×16` 面接触・擬似浮遊・`csgraph` 接地連結・二段ピンホール検証 | **Track B1** | WF-02a *(13a並列)* | 小住宅の正常 fixture 誤検出0件、欠陥 fixture 検出100%。 |
| **M1前半** | **WF-15a**: MCP 視覚修正ループ実証（ROI 撮影・`L1/L2` 検証・`sourceId` 部分パッチ） | **Track B1** | WF-03, WF-13a, WF-14a | **最重要早期実証**: 小住宅生成→欠陥検出→バッジ/ラベル画像 `L2` 確認（＋対応環境 `L3`）→対象 `sourceId` のみ修正合格。 |
| **M1前半** | **WF-16a**: `LiveWorldBridge`・3相混在差分・競合検知 Undo・GDMC 限定設置 | **Track L1** | WF-02a *(T1/B1並列)* | 通常ブロック対象での領域読取・3相混在差分適用・競合スキップ付き Undo 往復テスト通過。 |
| **M1後半** | **WF-11b**: 緩斜面ハーフ/雪補間＋Poisson-disk 有機手続き型樹木 | **Track T1** | WF-11a | 5マス格子豆腐ツリーを根絶した自然植生・緩斜面表現。 |
| **M1後半** | **WF-02b**: Java 実行時 `PhysicalShape` 全量抽出と BlockData v3 完成 | BlockData | WF-02a | 全状態衝突/支持形状、接続互換表、半透明/6面 OKLab 色、銅 `waxed_` 連鎖、`infested_*` 除外。 |
| **M1後半** | **WF-12**: 空間相関 `MaterialShader` と修正版 `weather.py` 統合 | **Track B1** | WF-02b, WF-13a | 低周波3Dクラスタ混色、形状保存置換、`age=0` 劣化ゼロ保証、チャンク境界一致テスト。 |
| **M1後半** | **WF-13b**: 大型単体部品（円筒・円床・アーチ・階段/螺旋階段・内装小物）拡張 | **Track B1** | WF-13a, WF-12 | 石造円筒塔・大型ホール・和風建築・内装小物と `AutoStateLinker` 互換表統合。 |
| **M1後半** | **WF-14b**: Dijkstra 片持ち・クリアランス・スウィープ通行・Stage 0〜4 累積ゲート＋CLI 薄いラッパー | **Track B1** | WF-02b, WF-14a, WF-15a | 重み付き片持ち、移動途中衝突込み通行検査、Stage 0〜4 累積再検証、代表建築のメモリ/時間実測。 |
| **M1後半** | **WF-16b**: 模擬ブリッジの規模計測と WF-24 採否判定 | **Track L1** | WF-16a | `10^3〜10^5` セルは `SimulatedMinecraftBridge` で計測。実 MC `26.4.1` のサーバー負荷・実サーバーでの NBT 復元は未計測で、M2 の WF-24 実装時に測定する。 |
| **M2** | **WF-21**: 大型地形（水系・侵食谷）と `RegionSpool` 広域ストリーミング・境界連結検証 | **Track T2** | WF-11b | `512³+` 領域の `<=2GiB` ストリーミング生成・実測に基づくタイル間連結方式選定・シームゼロ確認。 |
| **M2** | **WF-22**: L/T字・入母屋・ドーマー 2D 距離場複合屋根ソルバ | **Track B2** | WF-13b, WF-14b | 多翼建築の谷樋・隅棟統合、ピンホール誤検出0件/欠陥検出100%。 |
| **M2** | **WF-23**: `District` 街区・道路網・棟間非干渉・垂直移動（はしご/足場）拡張 | **Track B2** | WF-22 | 複数棟配置・道路クリアランス・街区パレット統制・垂直移動含む拡張通行検査。 |
| **M2** | **WF-24**: 純 Python バニラプロトコルブリッジ（MC `26.4.1` protocol 779・Mod ゼロ・完全 NBT 往復・`tellraw` 同期バリア） | **Track L2** | WF-16b 判定 | 公式 `server-26.4.1.jar` 対向ライブ E2E 通過、Fabric Mod 完全廃止。 |
| **M3** | **WF-31**: 敷地造成ソルバ（切盛土・石垣擁壁・高床基礎・法面植生）＆ Stage 0 造成ゲート有効化 | Fusion | WF-21, WF-22 | 斜面上の建築で浮遊床・垂直断崖ゼロ、基礎接地 100%、擁壁検証通過。 |
| **M3** | **WF-32**: 地形追従街路・アプローチ階段ルーティングと街区×大型地形統合検証 | Fusion | WF-23, WF-31 | 等高線に沿う坂・階段・橋接続と街区〜全棟玄関の通行到達 100%。 |
| **M3** | **WF-33**: 既存ワールド読取 → 造成融合生成 → ライブ段階設置・部分改修・安全 Undo E2E | Fusion+Live | WF-32, `LiveWorldBridge` | 実ゲーム既存地形上の Stage 0〜4 生成、3相ライブ設置、`sourceId` 部分修正、競合安全 Undo の統合完走。 |

### 6.2 意図的にやらないこと（Non-Goals）
1. 連続体力学・有限要素法（FEM）による実物理応力シミュレーション。
2. 自前3D生成モデル学習・大規模画像クローラ・PostgreSQL・常駐 GPU 基盤（`color-stats` の過剰運用）。
3. v1 `BuildSpec` のような少数抽象パラメータによるブラックボックス 1-shot 生成。
4. レッドストーン論理回路合成・Mob トラップ最適化・サバイバル資材採集計画。
5. Mojang 著作物アセットの同梱配布および 1.21.10 以前の旧版 / Forge サポート。

---

## 7. 重点監査（全20項目）の反映サマリー

本設計書 v1.1 は、v1.0 Draft に対する重点監査の全20項目（`A-01`〜`A-20`）を以下のとおり解消済みである。

- **Stage 依存循環・再検証（`A-01`〜`A-03`）**: M1〜M2 の Stage 0 を平坦仮想地盤＋`entryAnchor` へ整理（造成は M3）、構造持ち送り/柱頭を Stage 1〜2 へ前倒し、M1 はパッチ/確定時に対象棟の成立済み全ゲートを一括再検証。
- **画像フィードバックと状態機械（`A-04`, `A-16`, `A-17`）**: 画像伝達を `L1(emitted)` / `L2(adapted)` / `L3(ingested)` に分離、パッチ後 ROI 優先撮影＋同一 `revision` 再利用、MCP/CLI の単一 `InspectionState` 化。
- **ライブ連携・Undo 整合（`A-05`, `A-06`, `A-18`, `A-19`）**: 静的純関数エクスポータと `LiveWorldBridge` を分離、通常/混在/Undo 共通の3相適用順（重力ブロック分類含む）＋事前 NBT 保護＋競合照合 Undo へ刷新、WF-24 を WF-16b 実測後の条件付きへ変更。
- **検証精度と過剰設計削減（`A-07`〜`A-12`, `A-20`）**: M0 から Java 抽出 Mod ブロッカーを外して「最小共有契約＋共通小住宅 fixture＋代表30種 `VisualShape`」に縮小、`16×16` 一本化＋`uint16`/bool 保持、二段ピンホール検査（最小カット削除）、重み付き Dijkstra、スウィープ通行検査、暫定性能目標＋正常/欠陥両面 fixture、**M1前半（薄切り垂直実証）→ M1後半** への分割。
- **AI 入力 IR の実用性（`A-13`〜`A-15`）**: 8層は内部正規化表現とし AI 入力は簡潔構文＋テンプレート自動補完へ削減、水平面ローカル座標の特異点解消、不変 `sourceId`（再採番禁止）を導入。
