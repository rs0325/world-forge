# WorldForge Runtime PhysicalShape Extractor (`tools/shape-extractor`)

Minecraft `26.4.1` 以降の非難読化 `server.jar` を JDK 25 上で直接ブートストラップし、全ブロック状態の実行時 `PhysicalShape` を抽出する軽量ツールです。

## 抽出内容

- `collisionBoxes24`: `BlockState#getCollisionShape` の AABB 群（1 ブロック = 16 単位、0..24 の整数量子化。フェンス・塀の高さ 1.5 マス = `24`）
- `openCollisionBoxes24`: `open` プロパティを持つブロック（扉・トラップドア・フェンスゲート等）の `open=true` 時衝突 AABB 群
- `supportBoxes24`: `BlockState#getBlockSupportShape` の AABB 群（0..24 量子化）
- `sturdyFaces` / `sturdyFacesByType`: 6 面（`down`, `up`, `north`, `south`, `west`, `east`）の `isFaceSturdy`（`FULL` / `CENTER` / `RIGID`）
- `supportTags`: `passable` / `openable` / `full_cube_collision` / `tall_collision` / `walkable_top` / `fluid`

## 要件

- JDK 25 以上（`JAVA_HOME` または `--java-home` で指定）
- Mojang 公式 `server.jar`（`worldforge.blockdata.jars.download_server_jar` により OS キャッシュ領域へ取得）

## 実行例

```bash
python tools/shape-extractor/extract.py --version 26.4.1
```

## Mojang アセット非同梱

展開された JAR・コンパイル済み `.class`・抽出結果の既定出力先はすべて OS 標準キャッシュ領域に配置されます。リポジトリ作業ツリー内には一切配置・追跡しません。
