# スキーマの出所

- repository: https://github.com/mc-blueprint/mc-blueprint
- commit: `1fa6eb633036da9c6eb043e9622a7ce320efd2c2`（PR #141、develop）
- 正本: `schema/scene.schema.json`・`schema/edits.schema.json`
- 仕様: 同commitの `docs/VIEWER_SCHEMAS.md`
- `tests/data/upstream-scene.json` は同commitの `tests/data/scene-v1.json`。

mc-blueprint-viewer (MIT) から移植。WorldForge では scene v1 の任意項目 sources[].sourceId と inspection_edge を追加した。
