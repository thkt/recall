[English](README.md) | **日本語**

# recall

Macに保存したClaude CodeとCodexの会話を、キーワードや意味の近さで検索するCLIです。索引の作成も検索もApple Silicon上で実行します。APIキーは不要です。

## クイックスタート

```sh
brew install thkt/tap/recall
recall model download          # 任意。モデルとトークナイザーは合わせて約590 MB
recall index
recall "authentication"
```

モデルを入れる前でも全文検索が使えます。後から意味検索を加えるには、`recall model download` に続けて `recall index` を実行します。検索は作成済みの索引を読むので、新しい会話を検索したいときは `recall index` で索引を更新してください。

## 会話を探す

```sh
recall search "authentication" --project "$PWD" --days 7
recall search "migration" --source codex
recall search 'auth AND middleware'
recall show abc-123            # 検索結果のセッションIDか、一意に特定できる先頭部分を指定
```

大文字の `AND`、`OR`、`NOT` はメッセージ単位で働きます。演算子を含む語句をそのまま探すには `recall search '"IS NOT NULL"'` のように引用符で囲みます。特定のファイルを編集したClaudeのセッションは `recall search --file src/main.rs` で探せます。自動実行のセッションも含めるには `--include-automated` を付けます。

モデルがあるときはキーワード検索とベクトル検索の順位を統合し、スコアが近ければ新しい会話を優先します。日時補正で同点になった場合、ハイブリッド検索は補正前の順位を保ちます。キーワード検索では同点のセッションをID順に並べます。

## 索引の管理

| コマンド | 用途 |
| --- | --- |
| `recall index` | 追加・変更したログを索引に反映し、未処理の埋め込みを再試行する |
| `recall status --verbose` | 埋め込みの進み具合、モデルの状態、使用中のDBパスを確認する |
| `recall rebuild` | 読み取れるログをすべて再処理する。サイズと更新日時が変わらない編集も反映する |
| `recall classify --all --dry-run` | セッションの分類をプレビューする。`--dry-run` を外すと適用する |
| `recall doctor` | 索引やモデルを診断する。提案された修復内容は `--fix` の実行前に確認する |

Claudeのログは通常 `~/.claude/projects` から読みます。`CLAUDE_CONFIG_DIR` を設定すると、その配下の `projects` を使います。`RECALL_CLAUDE_DIR` に絶対パスを指定すると、そちらが優先されます。Codexのログは通常 `~/.codex/sessions` と `~/.codex/archived_sessions` から読み、圧縮ログ（`.jsonl.zst`）も対象です。`RECALL_CODEX_DIR` で場所を変更した場合、アーカイブも索引に含めるには `RECALL_CODEX_ARCHIVED_DIR` にその絶対パスを指定してください。

ログの保存先を最後まで走査すると、削除済みのログに対応するセッションを索引から取り除きます。ディレクトリの中身を最後まで列挙できなかった場合、そのソースの削除処理は見送ります。Codexの保存先が片方だけ見つからない場合は、そこのセッションを索引に残し、もう片方で走査が完了すれば削除済みのログを索引に反映します。スクリプトでは `--json` を使い、終了コードが0でも `degraded` と `notes` を確認してください。オプションの一覧は `recall --help` と `recall <command> --help` で確認できます。

### 既存の索引を使う場合

既定のDBパスはモデルごとに異なります。RuriからGemmaに切り替えるときは旧バイナリと索引を保管し、古い `RECALL_DB` の指定を外してログから新しい索引を作ります。float32の索引は書き込み時に埋め込みがint8に変換されるため、recall 0.17.2以前に戻す予定があれば先にコピーを取ってください。

### Claude Codeの終了時に自動更新する

セッション終了時に索引を更新するには、`~/.claude/settings.json` に次の設定を追加します。

```json
{
  "hooks": {
    "SessionEnd": [{ "matcher": ".*", "hooks": [{ "type": "command", "command": "recall index" }] }]
  }
}
```

## 開発

ソースからビルドするにはApple Silicon、Rust（バージョンは [Cargo.toml](Cargo.toml) を参照）、CMake、Xcodeのコマンドラインツールが必要です。

```sh
git submodule update --init --recursive
cargo build --release --locked
cargo test --locked
cargo clippy --locked --all-targets --all-features -- -D warnings
```

[ベンチマーク](benchmarks/)では、指定したバイナリで索引作成や検索にかかる時間を計測できます。引数は `cargo run --locked --example measure-index -- --help` と `cargo run --locked --example measure-search -- --help` で確認してください。

モデルの切り替えと切り戻しを検証するには、`RECALL_GEMMA_TEST_ARTIFACT_DIR` に `model.gguf` と `tokenizer.json` があるディレクトリを、`RECALL_GEMMA_TEST_WORK_DIR` にまだ存在しない作業先のパスを指定します。`cargo test --locked --test verify-gemma-independent -- --ignored` で実行できます。別途ビルドしたバイナリを検証する場合は `RECALL_TEST_BINARY` で指定してください。

nextestと公開モデルのテストは [CIの設定](.github/workflows/ci.yml)、ネイティブ依存関係の更新手順は [vendor/README.md](vendor/README.md) を参照してください。

[arjunkmrm/recall](https://github.com/arjunkmrm/recall) に着想を得て開発しました。[MITライセンス](LICENSE)で公開しています。
