# 開発手順

設計の理由は[決定記録](../decisions/README.md)を参照してください。

## 現行の手順

- [リリース](release-procedure.md)
- [FTS・vectorのフィルタ対称性](fts-vec-two-leg-symmetry.md)
- [Gemmaの検証・モデル更新・切戻し](../gemma-model-updates.md)
- [性能改善の計測](performance-measurement.md)
- [合成 fixture による検証](synthetic-fixtures-only.md)
- [公開モデルの CI 検証と Apple Silicon ホストでの追加検証](host-only-model-verification.md)
- [振る舞いを変えない変更の一致確認](behavior-preserving-equivalence.md)
- [並行競合のテスト](deterministic-concurrency-tests.md)
- [依存更新と Cargo.lock の扱い](dependency-update-prs.md)

## 変更を提出するとき

- 利用者から見える動作や制約が変わったら、[英語の README](../../README.md) と[日本語の README](../../README.ja.md) の該当箇所を同じ PR で更新する。
- [読み取り専用マウントのテスト](../../src/db/readonly/tests.rs)には macOS の `hdiutil`、[モデルの同時取得テスト](../../src/model/cache_tests.rs)にはローカル TCP が必要になる。サンドボックスがこれらを制限する場合は、実行できるホストで確認する。
- PR の検証欄には実行環境を書く。実モデルや性能など、変更に関係する検証を見送った場合は、その理由、代わりに確認した範囲、未確認の経路を書く。
