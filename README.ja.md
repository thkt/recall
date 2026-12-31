[English](README.md) | **日本語**

# recall

Claude Code と Codex の会話ログを手元で検索する CLI です。キーワード検索はインストール後すぐに使えます。モデルを追加すると、言い回しの違う会話も探せます。API キーは不要です。

## インストール

**Apple Silicon 搭載の Mac**

```sh
brew install thkt/tap/recall
```

**Linux（x86_64）**

[リリース](https://github.com/thkt/recall/releases)から `recall-x86_64-unknown-linux-gnu.tar.gz` をダウンロードし、保存先で次を実行します。[配布用 CI](.github/workflows/linux.yml) では Ubuntu 26.04 でビルドとテストを行います。

```sh
mkdir -p "$HOME/.local/bin"
tar -xzf recall-x86_64-unknown-linux-gnu.tar.gz -C "$HOME/.local/bin" recall
export PATH="$HOME/.local/bin:$PATH"
```

## 会話を探して読む

```sh
recall index
recall "authentication"
```

`recall index` で会話ログから索引を作ります。新しい会話を検索するには、同じコマンドで索引を更新してください。`recall "authentication"` は `recall search "authentication"` の短縮形です。

コマンド名そのものを検索するときは `recall search export` や `recall search import` と入力します。

検索結果は既定で最大 10 件です。`excerpt` を見て、読みたい会話を選びます。

- **該当箇所を読む**には、結果の `inspect` コマンドを引数ごと実行します。該当範囲を特定できない場合は会話全体が開きます。
- **最終決定を確認する**には、`recall show <session_id>` で会話全体を読みます。抜粋の後に訂正や撤回があるかもしれません。ID は一意に識別できる先頭部分だけでも指定できます。

### 検索条件を選ぶ

| 探したいもの | コマンド |
| --- | --- |
| 現在のプロジェクト配下で直近 7 日間の会話 | `recall search "authentication" --project "$PWD" --days 7` |
| Codex の会話 | `recall search "migration" --source codex` |
| 指定ファイルを扱った Claude Code の会話 | `recall search --file src/main.rs` |
| フレーズそのもの | `recall search '"IS NOT NULL"'` |
| 同じメッセージに両方の語がある箇所 | `recall search 'login AND payment'` |
| 質問と返信に検索語が分かれている箇所 | `recall search "Orion production logs" --turn` |
| 「Orion」を含む質問に対する「approved」を含む返信 | `recall search "approved" --question "Orion"` |
| 全語がそろわなければ 1 語足りない箇所も探す | `recall search "Orion retention revision" --partial` |

フレーズは内側の二重引用符も入力します。フレーズと大文字の `AND`、`OR`、`NOT` はメッセージ単位のテキスト検索です。`login NOT payment` では、同じ会話の別のメッセージにある `payment` は除外の理由になりません。

- `--turn` は直前の質問と返信 1 件にそれぞれ 1 語以上、合わせて全語がある組を探します。異なる 2〜16 語を指定します。フレーズ、論理演算子、`--question`、`--partial` とは併用できません。
- `--question` は返信の直前にあるユーザーメッセージだけを質問として扱います。質問には指定した文字列が必要です。`--turn` と `--question` はモデルを使いません。
- `--partial` は絞り込み後に全語を含むメッセージがないときに働きます。異なる 3〜16 語のうち 2 語以上が 3 文字以上の場合に使えます。フレーズ、論理演算子、`--question` を使うと `--partial` は効きません。意味検索には元のクエリを使います。

既定では自動生成と分類された会話と、`CLAUDE_CODE_SESSION_ID` が示す実行中の会話を除きます。含めるにはそれぞれ `--include-automated`、`--include-current` を指定します。ほかの条件は `recall search --help` で確認できます。

## 別の端末の会話を検索する

元の端末で `recall index` を実行し、`recall export > conversations.jsonl` で索引にあるローカルの会話を書き出します。ファイルには会話本文やプロジェクトのパスが平文で含まれます。信頼できる方法で転送し、受け取った端末で `recall import conversations.jsonl` を実行します。すぐに `recall search` と `recall show` が使えます。意味検索用の埋め込みはモデルを用意して `recall index` で作成します。

同じ ID の会話は、続きがあれば更新し、同一または古い履歴ならスキップします。履歴が分岐していれば警告して既存の会話を残します。取り込んだ会話は索引の更新後も残り、再度の書き出しには含めません。ローカルで始めた会話に別の端末から続きを取り込んだ場合も、会話全体が書き出しの対象外になります。自動同期は行いません。

## 意味で探す

会話で使った言葉を正確に覚えていなくても、意味の近い表現で探せます。たとえば「返金」で「払い戻しには5営業日かかります」という返信が見つかることがあります。

```sh
recall model download
recall index
recall search "返金"
```

既定のモデルは約 410 MB です。索引に利用可能なベクトルがあると、通常の検索でキーワードと意味の両方を使います。

まずは覚えている言葉で通常検索し、関連する会話の原文を確認します。答えがはっきりしなければ、「払い戻し」のような別の表現や、会話に出てきた固有名を単独で検索します。改名が分かったら、新しい名前だけで検索して、その後の決定も確認してください。

日本語の言い換えには [static-embedding-japanese](https://huggingface.co/hotchpotch/static-embedding-japanese)（約 136 MB）も使えます。リポジトリのルートで次を実行します。

```sh
unset RECALL_DB RECALL_MODEL_DIR
export RECALL_MODEL_MANIFEST="$PWD/models/static-embedding-japanese.json"
recall model download
recall index
recall search "申し込みの期限"
```

この設定は現在のシェルに適用されます。既定ではモデルごとに索引が分かれます。別のシェルでも同じ索引を更新・検索するには、リポジトリのルートで冒頭の 2 行を再実行してください。

## 索引の管理

| 会話ログ | 既定の場所 | 変更用の環境変数 |
| --- | --- | --- |
| Claude Code | `~/.claude/projects` または `$CLAUDE_CONFIG_DIR/projects` | `RECALL_CLAUDE_DIR` |
| Codex | `~/.codex/sessions` | `RECALL_CODEX_DIR` |
| Codex のアーカイブ | `~/.codex/archived_sessions` | `RECALL_CODEX_ARCHIVED_DIR` |

環境変数には絶対パスを指定します。Codex の保存先を変更してアーカイブも検索する場合は、両方の環境変数を設定してください。

- `recall status --verbose` で索引の場所、会話の件数、ベクトル化の進捗を確認できます。
- `recall rebuild` はログを読み直します。ファイルサイズと更新時刻が変わらず、`index` が変更を見落とした場合に使います。
- `recall doctor` で索引とモデルを検査します。`--fix` で削除できるのは、ベクトル化済みのチャンクに対応しないベクトルだけです。

tokenizers 1.0.1 への更新でモデル識別子が変わります。ログから再登録できるのは、元のログが残っている会話だけです。

- **既定の保存先を使う場合**は、更新後に `recall index` を実行してください。新しい識別子のディレクトリに索引ができ、旧 DB は残ります。旧索引をキーワード検索するには、`--db-path` で旧 DB を指定してください。旧 DB は `$XDG_DATA_HOME/recall/indexes/<旧識別子>/recall.db` にあります。`XDG_DATA_HOME` が未設定の場合は `~/.local/share` が基点です。
- **`--db-path` や `RECALL_DB` で保存先を固定している場合**は、旧 DB でキーワード検索を続けられます。索引の更新と意味検索には、新しい DB が必要です。

保存先を固定している場合や、スキーマが未対応の場合、`message_coverage` が失敗した場合は、元の DB を残し、次のように未使用のパスに索引を作ります。

```sh
recall index --db-path ./fresh.db
recall doctor --db-path ./fresh.db
```

会話を照合してから、以後のコマンドにも同じ `--db-path` を指定するか、`RECALL_DB` に新しい DB の絶対パスを設定します。

## スクリプトで使う

通常のコマンドは既定で JSON を出力します。パイプやファイルに標準出力を送る場合は、`index` と `rebuild` も自動で JSON になります。`--json` が必要なのは、この 2 コマンドで端末に要約の代わりに JSON を表示したいときだけです。

- 成功時は標準出力の JSON から `data` を読みます。終了コードが 0 でも `degraded` と `notes` を確認してください。
- 失敗時は標準エラーの最終行にある JSON の `error.code`、`error.message`、`error.retryable` を確認します。`error.next_step` や `notes` が付くこともあります。
- ヘルプとバージョンはプレーンテキストです。`recall model manifest` は `data` で包まずにマニフェストを出力します。そのまま `--model-manifest` 用の JSON ファイルに保存できます。

## 開発

Rust の最低バージョンは [Cargo.toml](Cargo.toml) を参照してください。macOS では CMake と Xcode コマンドラインツール、Ubuntu では `build-essential`、`cmake`、`pkg-config` が必要です。

```sh
cargo build --release --locked
cargo test --locked
```

[形式検証](verification/)とテストは `make -f verification/Makefile check`（Lean、Kani、cargo-nextest が必要）、Verus の証明は `make -f verification/Makefile verus` で実行します。[会話復元ベンチマーク](benchmarks/)の手順は `cargo run --locked --example agent -- --help` で確認できます。

[arjunkmrm/recall](https://github.com/arjunkmrm/recall) に着想を得て開発しました。[MIT ライセンス](LICENSE)で公開しています。
