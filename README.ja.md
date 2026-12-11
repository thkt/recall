[English](README.md) | **日本語**

# recall

Apple Silicon搭載のMacで、ローカルに保存したClaude CodeとCodexの会話をキーワードや意味の近さで検索するCLIです。APIキーは不要です。

## 使い始める

```sh
brew install thkt/tap/recall
recall index
recall "authentication"
```

新しい会話を検索するには、`recall index` で索引を更新してください。意味検索も使う場合は、`recall model download`（約410 MB）のあとにもう一度索引を更新します。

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

**古い索引を使っている場合**　このバージョンはbekko-static-embedding-v1でCPUだけを使って埋め込み、モデルごとに別の場所へ索引を置きます。最初に `recall index` を実行するまで、既定の検索は「database not found」になります。`recall model download` を実行し、`RECALL_DB` が旧索引を指していれば指定を外してから `recall index` を実行すると、ログから索引を作り直します。約31,000会話の場合、解析と全文検索の索引だけで約5分かかりました。埋め込みはCPU 8スレッドでおよそ1〜2分増えますが、全体の時間は測っていません。旧索引は元の場所に残り、書き込まれません。戻すには以前のリリースを入れ直して、これまでどおり実行してください。新旧のバイナリで同じ `RECALL_MODEL_DIR` を共有しないでください。どちらも同じ名前の別の `tokenizer.json` を置きます。

## 開発

ビルドにはRust（バージョンは [Cargo.toml](Cargo.toml) を参照）、CMake、Xcodeのコマンドラインツールが必要です。

```sh
cargo build --release --locked
cargo test --locked
```

[ベンチマーク](benchmarks/)・[ClippyとCIの検査](.github/workflows/ci.yml)

[arjunkmrm/recall](https://github.com/arjunkmrm/recall) に着想を得て開発しました。[MITライセンス](LICENSE)で公開しています。
