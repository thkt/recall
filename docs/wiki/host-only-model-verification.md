---
globs: [".github/workflows/ci.yml", "src/native/public_tests.rs", "src/native/real_tests.rs", "src/model/tests.rs", "tests/gemma_cli.rs"]
scenes: ["plan", "pr-create"]
---

# 公開モデルの CI 検証と Apple Silicon ホストでの追加検証

## CI で実モデルテストが走る条件

[CI の coverage ジョブ](../../.github/workflows/ci.yml)は通常のテストを先に実行する。
`main` への push では毎回、公開 Gemma モデルと tokenizer の SHA-256 をマニフェストと照合して実モデルテストを実行する。
`main` 宛ての PR では次のどちらかに該当するときに実行する。

- モデル関連のソース、依存、テスト、取得スクリプト、CI 設定など、ワークフローの `MODEL_PATHS` に該当する変更がある。
- それ以外の変更で、通常のテストだけでは変更行のカバレッジ判定（95% 以上）が通らない。

## CI ログの読み方

1. `coverage` の実モデル推論と CLI の両ステップが実行されたかを確認する。両方がスキップされた場合、その実行で確認できたのは通常テストの範囲まで。
2. [推論テスト](../../src/native/public_tests.rs)は公開モデルでクエリと文書の埋め込みを生成し、ベクトルの正規化やバッチ処理の結果を検査する。[読み込みテスト](../../src/model/tests.rs)はキャッシュからモデルを読み、768 次元の埋め込みと GPU の利用可否を確認する。
3. [CLI テスト](../../tests/gemma_cli.rs)ではログの `download probe`、`index degraded`、`search degraded` を読む。モデル取得時の probe は成功（0）のほか、バックエンドを利用できない場合（70）と probe がタイムアウトした場合（75）も許容する。索引作成や検索が縮退すると、テストはその理由が出力に含まれることを確認する。
4. 検索語と共通の単語がない会話を探すテストでは、索引作成が通常どおりなら目的の会話が先頭に来ることを確かめる。索引作成が縮退した場合は、検索結果が空なら合格する。

## ホストで追加検証する場合

受け入れ条件と CI ログを照合する。たとえば GPU probe の成功が条件でログが `timeout` なら、Apple Silicon ホストで同じ操作を実行し、終了コードと縮退の有無を PR に記録する。
ビルド間で埋め込みがビット単位で一致するかを調べるときは[比較用テスト](../../src/native/real_tests.rs)を使う。特定の実機での速度を評価するときは、モデル、ハードウェア、計測条件と結果を併記する。
サンドボックスで製品ビルドが止まった場合は、代替ビルドで確認できた範囲と、ホストで追加確認する項目を分けて記録する。

## 過去の検証例

- #352 GitHub の仮想 GPU で子 probe が 30 秒でタイムアウトし、GPU probe の成功とは扱わなかった
- #355 CI は許可された download-probe タイムアウトの経路を通っただけだった
- #379 / #380 公開モデルの CI ジョブがタイムアウトを合格扱いするため skip 経路に届かないとして、Manual verification を手で実行した
- #381 / #383 実モデルの比較と計測を Manual verification として PR に記載した
- #319〜#327 調査時に Metal Toolchain がなく（`cannot execute tool 'metal'`）製品テストをビルドできなかったと記録した（当時の MLX 依存）
- [research:session-provenance-classification.md](../research/session-provenance-classification.md) サンドボックスで CMake の mlx.git 取得が DNS 制約で止まり、MLX を外した一時 crate の確認は製品の検証に数えなかった
- [research:issue-342-scope.md](../research/issue-342-scope.md) 同じ制約と、ホストの full check への引き継ぎ
