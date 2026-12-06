[English](README.md) | **日本語**

# recall

Apple Silicon搭載のMacで、ローカルに保存したClaude CodeとCodexの会話をキーワードや意味の近さで検索するCLIです。APIキーは不要です。

## 使い始める

```sh
brew install thkt/tap/recall
recall index
recall "authentication"
```

新しい会話を検索するには、`recall index` で索引を更新してください。意味検索も使う場合は、`recall model download`（約590 MB）のあとにもう一度索引を更新します。

## 検索

```sh
recall search "authentication" --project "$PWD" --days 7
recall search "migration" --source codex
recall search --file src/main.rs   # このファイルを扱ったClaudeのセッション
recall show abc-123                # セッションIDまたは一意に特定できる先頭部分
```

大文字の `AND`、`OR`、`NOT` はメッセージ単位で働きます。語句をそのまま探すには `recall search '"IS NOT NULL"'` のように引用符で囲みます。その他の絞り込み条件は `recall search --help` で確認できます。スクリプトで使う場合は `--json` を付け、終了コードが0でも `degraded` と `notes` を確認してください。

## 索引

索引を頻繁に更新する場合は、モデルのダウンロード後に別のターミナルで `recall model serve` を起動してください。「Model ready」と表示されたら、いつものターミナルで `recall index` を実行します。読み込み済みのモデルを使い、追記分の埋め込みを保存してから終了します。モデルを解放するには、サーバーを起動したターミナルで Ctrl-C を押してください。

| ログ | 既定の場所 | 変更する環境変数 |
| --- | --- | --- |
| Claude Code | `~/.claude/projects` または `$CLAUDE_CONFIG_DIR/projects` | `RECALL_CLAUDE_DIR` |
| Codex | `~/.codex/sessions` | `RECALL_CODEX_DIR` |
| Codexアーカイブ | `~/.codex/archived_sessions` | `RECALL_CODEX_ARCHIVED_DIR` |

場所を変更するときは絶対パスを指定します。Codexのセッション保存先を変更した場合、アーカイブも検索するにはその場所も指定してください。片方の保存先が見つからない場合は、そこのセッションを索引に残し、もう片方は走査が完了すれば削除済みのログも索引に反映します。

使用中のDBや埋め込みの進み具合は `recall status --verbose` で確認できます。問題の診断には `recall doctor`、読み取れるログすべての再処理には `recall rebuild` を使います。

**古い索引を使っている場合**　RuriからGemmaへ切り替えるときは旧バイナリと索引を保管し、`RECALL_DB` の指定を外して `recall index` を実行してください。0.17.2以前に戻す可能性があれば、float32の索引に書き込む前にコピーを取ってください。書き込み時に埋め込みがint8に変換されます。

## 開発

ビルドにはRust（バージョンは [Cargo.toml](Cargo.toml) を参照）、CMake、Xcodeのコマンドラインツールが必要です。

```sh
git submodule update --init --recursive
cargo build --release --locked
cargo test --locked
```

[ベンチマーク](benchmarks/)・[Gemmaの切り戻しテスト](tests/verify-gemma-independent/main.rs)・[ClippyとCIの検査](.github/workflows/ci.yml)・[バックエンドのパッチ適用前後の比較](verification/check-backend)

[arjunkmrm/recall](https://github.com/arjunkmrm/recall) に着想を得て開発しました。[MITライセンス](LICENSE)で公開しています。
