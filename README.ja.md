[English](README.md) | **日本語**

# recall

Apple Silicon 搭載の Mac と Ubuntu 24.04（x86_64）で、ローカルに保存したClaude CodeとCodexの会話をキーワードや意味の近さで検索するCLIです。APIキーは不要です。

## 使い始める

Apple Silicon Mac

```sh
brew install thkt/tap/recall
```

Ubuntu 24.04 (x86_64)

v0.23.0 より新しい [リリース](https://github.com/thkt/recall/releases)から `recall-x86_64-unknown-linux-gnu.tar.gz` をダウンロードし、保存先で次を実行してください。

```sh
mkdir -p "$HOME/.local/bin"
tar -xzf recall-x86_64-unknown-linux-gnu.tar.gz -C "$HOME/.local/bin" recall
export PATH="$HOME/.local/bin:$PATH"
```

Ubuntu でソースからビルドする場合は Rust 1.100.1 以降と `build-essential`、`cmake`、`pkg-config` を用意し、リポジトリのルートで `cargo install --locked --path .` を実行してください。GPU は不要です。

索引を作成して検索する

```sh
recall index
recall "authentication"
```

新しい会話を検索するには、`recall index` で索引を更新してください。意味検索も使う場合は、`recall model download`（約410 MB）のあとにもう一度索引を更新します。

日本語の言い換えを探す場合は、[日本語向けモデル](https://huggingface.co/hotchpotch/static-embedding-japanese)（約136 MB）も試せます。リポジトリのルートで次を実行すると、モデルと索引を既定のものとは別に保存します。以後もこの索引を使うには、同じ環境変数の設定で検索・更新してください。

```sh
(
  unset RECALL_DB RECALL_MODEL_DIR
  export RECALL_MODEL_MANIFEST="$PWD/models/static-embedding-japanese.json"
  cargo build --locked --release &&
    target/release/recall model download &&
    target/release/recall index &&
    target/release/recall search "申し込みの期限"
)
```

## 検索

```sh
recall search "authentication" --project "$PWD" --days 7
recall search "migration" --source codex
recall search --file src/main.rs   # このファイルを扱ったClaudeのセッション
recall show abc-123                # セッションIDまたは一意に特定できる先頭部分
```

語句をそのまま探すときは `recall search '"認証"'` のように二重引用符で囲みます。`recall search '認証 AND 決済'` は同じメッセージの本文に両方を含む会話を返します。`認証 NOT 決済` は「認証」を含み「決済」を含まないメッセージがあれば、同じ会話の別の箇所に「決済」があっても一致します。

引用符や大文字の `AND`、`OR`、`NOT` を使うと、モデルを読み込まず本文だけを検索します。通常の検索でも、索引に使えるベクトルがなければ本文だけを検索します。使えるベクトルがあればモデルを読み込み、意味の近い会話も返します。1〜2文字の語は本文を直接調べるため、大きな索引では時間がかかります。短語で大文字と小文字を区別しないのは英字のA〜Zだけです。

探している会話が見つからないときは、同じ検索に `--partial` を付けて再検索できます。たとえば `recall search "青葉台 保管期間 改定案" --partial` は、絞り込み後に全語一致の発言がなければ、3語のうち任意の2語を同じ発言に含む会話も探します。意味検索には元の検索文を使います。

通常の本文検索と同じように文字種の境界などで語を分けます。重複を除いた3〜16語のうち、少なくとも2語が3文字以上なら、1語だけ不足しても一致とします。引用符、論理演算子、`--question` を使う場合は条件を緩めません。

検索は既定で最大10件を返します。候補を絞るには `--limit 5` を指定します。複数候補の抜粋は原則としてUTF-8で512バイト以内です。結果が1件で本文の一致箇所を含むチャンクが一意に決まるときは、そのチャンクを最大4,096バイトまで返します。長い検索語を残すために512バイトを超えることもあります。

検索結果には完全な `session_id` が入ります。`slug` が空の場合や会話IDの先頭と一致する場合は省略します。照合付きの `inspect` はチャンクから会話IDを特定し、発言内容と一緒に照合するので、返されたコマンドをそのまま実行できます。`show --chunk` に会話IDやその先頭部分を指定して、チャンクの所属を明示的に確認することもできます。

本文検索では、会話の順位付けに使った発言を抜粋と原文確認の基準にします。同点なら先に出た発言を選びます。回答が複数のチャンクに分かれても、この選び方は変わりません。

空白で区切った複数語を検索し、本文と意味の両方に候補がある場合は、本文の順位点に、首位に対する本文の一致度の比の平方根を掛けます。たとえば一致度が首位の 1/4 なら本文の順位点は半分になります。意味検索の順位点はそのまま加えます。

特定のやり取りを探すときは `recall search '"青葉台"'` のように固有名を二重引用符で囲みます。最新の判断や言い換えを探すときは、最初から `recall search 青葉台` のように通常検索を使います。

- 根拠が足りないときは、まず関連する抜粋に出た固有名だけで検索します。手掛かりがなければ、`recall search 延期` の次に `recall search 先送り` のように同義語を別々に検索します。10件返っても判断できなければ、元の検索に `--limit 20` を付けて範囲を広げます。
- 原文で「青葉台」から「若草」への改名を確認したら、旧名で決定が見つかっても `recall search 若草` で新名称を単独で検索します。同じ案件の続きかどうかを原文で確かめます。

候補が多ければ、`recall search "青葉台 保管期間"` のように同じ質問に出た語で絞ります。

質問と回答のどちらにどの語があるか分からないときは、`recall search "カシオ 本番 ログ" --turn` で再検索します。直前のユーザー発言と回答1発言にそれぞれ1語以上あり、合わせて全語がそろう組だけを返します。同じ会話でも別の質問や複数の回答をつなぎません。通常の本文検索と同じ区切り方で重複を除いた2〜16語が対象です。3文字以上の語がある場合、ひらがなだけの1〜2文字の語は通常検索と同じく除きます。引用符で囲んだ語句、論理演算子、`NEAR(...)`、`NEAR/N`、`--question`、`--partial` とは併用できません。モデルは使いません。

質問と回答に語が分かれているときは、`recall search "確定" --question "青葉台"` で「青葉台」を含む質問への回答から「確定」を探せます。各回答発言の直前のユーザー発言に、指定した文字列が含まれることが条件です。ユーザー発言が続く場合は最後の発言だけが質問になります。検索式は回答の発言ごとに判定します。モデルは使いません。発言の保存後にチャンク作成が中断しても検索できます。一致したやり取りの範囲がチャンクに記録されていない場合、`inspect` は会話全体を開きます。

- **最新の決定や撤回を調べる**ときは、候補ごとに最初から `recall show <会話ID>` で会話全体を読みます。抜粋や前後の数発言だけでは、離れた訂正や長い回答の末尾を見落とします。
- **一致したやり取りだけを照合する**には、検索結果の `inspect` を引数ごと実行します。

現行形式の索引はそのまま使えます。未対応の形式と表示された場合は元のDBを残し、未使用のパスを指定して `recall index --db-path ./fresh.db` を実行してください。`recall doctor --db-path ./fresh.db` で新しい索引を確認できます。作り直せるのはログが残っている会話だけです。

`show --chunk` に必須の `--verify` は、索引内の該当するやり取りだけを照合します。同じ会話で話者と本文が同じ順序で繰り返されると、`--verify` だけでは何回目のやり取りかを区別できません。内容が変わっていたら再検索してください。前後の発言（各4,000文字まで）やディスク上のログは照合しません。複数チャンクに分かれて `chunk` が null でも、範囲が分かれば該当のやり取りを省略せずに表示します。範囲が分からない場合、`inspect` は会話全体を開きます。

絞り込み条件は `recall search --help` で確認できます。`index` と `rebuild` の端末向け要約を除き、標準出力には `data`、`degraded`、`notes` を含むJSONオブジェクトが1つ返ります。終了コードが0でも `degraded` と `notes` を確認してください。失敗時は標準エラーの最終行にJSONで `error.code`、`error.message`、`error.retryable`、必要に応じて `error.next_step` が返ります。失敗までに発生した警告は同じJSONの `notes` に入ります。ヘルプとバージョンはテキストです。`recall model manifest` のJSONはそのまま保存して `--model-manifest` に指定できます。

## 索引

| ログ | 既定の場所 | 変更する環境変数 |
| --- | --- | --- |
| Claude Code | `~/.claude/projects` または `$CLAUDE_CONFIG_DIR/projects` | `RECALL_CLAUDE_DIR` |
| Codex | `~/.codex/sessions` | `RECALL_CODEX_DIR` |
| Codexアーカイブ | `~/.codex/archived_sessions` | `RECALL_CODEX_ARCHIVED_DIR` |

Codex のログ名が `-<セッションUUID>_<追加UUID>.jsonl` またはその圧縮形式で終わり、先頭の UUID がログ内の ID と一致する場合、会話の ID は `<セッションUUID>_<追加UUID>` になります。通常のログは元の ID のままです。`recall show` には検索結果の完全な ID を指定してください。旧索引で会話が一つにまとまっている場合は、元の索引を残し、両方のログがある状態で未使用のパスを指定して `recall index --db-path ./fresh.db` を実行してください。

場所を変更するときは絶対パスを指定します。Codexのセッション保存先を変更した場合、アーカイブも検索するにはその場所も指定してください。片方の保存先が見つからない場合は、そこのセッションを索引に残し、もう片方は走査が完了すれば削除済みのログも索引に反映します。

端末では `recall index` と `recall rebuild` の進捗を標準エラーに、完了時の要約を標準出力に表示します。埋め込みの進捗は今回の処理対象のうち保存できた件数です。`--verbose` を付けると標準エラーに工程ごとの詳細を出力します。`--json` を付けるか、標準出力をパイプやファイルに送ると、進捗表示を止めてJSONを出力します。件数と所要時間は `data.observations` に入ります。

`recall status` はソース別の会話数を `data.sources`、埋め込み済みの割合を `data.embedded_percent`（チャンクが0件なら null）で返します。モデルがなくてもキーワード検索は使えます。DBのパスは `recall status --verbose` と `recall doctor --verbose`、元ログのパスは `recall show <session-id> --verbose`、個別の分類結果と抜粋は `recall classify --dry-run` で確認できます。サブエージェントのログのパスから親を特定できる場合、検索結果に `parent_session_id` が入ります。

`recall doctor --fix` は、対応する埋め込み済みチャンクがないベクトルだけを削除します。DB形式が非対応の場合や、索引のモデル識別情報が読み取れない場合、一致しない場合は修復しません。モデルの導入・復旧には `recall model download` を実行してください。

`doctor` のJSONを利用する場合、モデルの診断結果は `data.checks` の `model` 項目で確認してください。`data.model_recovered` と `data.model_recovery_retryable` は廃止しました。

`recall doctor` の `message_coverage` が失敗した場合、発言に対応する会話がないか、保存された発言範囲に問題があります。元のDBは残してください。同じDBで `rebuild` しても古い発言が検索に残ることがあります。未使用のパスを指定して `recall index --db-path ./fresh.db` を実行し、`recall doctor --db-path ./fresh.db` と会話の内容を確認してください。切り替えるには、以後のコマンドにも同じ `--db-path` を指定するか、`RECALL_DB` に新しいDBの絶対パスを設定します。再索引できるのは読み取れるログだけです。`doctor --fix` はこの異常を修復しません。

**tokenizers 1.0 への移行**

一部の Unicode 文字で埋め込みが変わるため、旧索引を残し、モデルごとに新しい場所に索引を作ります。`RECALL_DB` が旧索引を指していれば指定を外し、`--db-path` は省略するか未使用のパスを指定してください。`recall index` を実行すると、手元に残っているログから新しい索引を作ります。それまでは新しい索引の検索結果は空です。標準モデルと日本語モデルはダウンロード済みのファイルを再利用できます。

DBの形式が対応している旧索引は `recall search --db-path` にパスを指定するとキーワード検索できます。旧索引で意味検索するには、以前のバイナリと元のモデルを使ってください。元のログが残っていない会話がある場合は、旧索引を保管してください。カスタムモデルは一部の古い設定を読み込めないため、先に `--model-manifest` を指定して `recall model download` で動作を確認してください。ファイルが異なるモデルには別々の `RECALL_MODEL_DIR` を指定してください。

## 開発

macOS でのビルドには Rust（バージョンは [Cargo.toml](Cargo.toml) を参照）、CMake、Xcodeのコマンドラインツールが必要です。

```sh
cargo build --release --locked
cargo test --locked
```

RustのCLIテストは一時ディレクトリにログと索引を作り、ビルドしたバイナリを実行します。[索引のテスト](tests/model_cli/index.rs)では既知の制約を2件再現します。ファイルサイズと更新時刻が変わらない編集は、再構築まで見落とすことがあります。挿入トリガーが欠けると、異なるチャンクに同じIDと世代番号が付くことがあります。[ベクトルの保存処理](src/embedder.rs)では本文も照合するため、この衝突だけでは誤ったチャンクにベクトルが保存されたとは言えません。どちらも自動修復の根拠にはなりません。

`make -f verification/Makefile check` で[形式検証](verification/)、単体テストとCLIテスト（`cargo-nextest` が必要）を実行します。Lean はモデルの性質を証明し、Kani は各検証用コードの前提のもとで Rust の実装を検査します。SQLite やファイル操作は CLI テストで確認します。任意の長さのバッチの証明は `make -f verification/Makefile verus` で別途実行します。

CI では Lean とテストを実行します。Kani と Verus は手元で実行します。順位の証明は順序と丸めの単調性を仮定し、SQLite の並び順や浮動小数点演算自体は検証しません。

会話復元ベンチマーク（10問）では、会話後半の撤回、別の日の決定変更、改名、言い換えも扱います。根拠として採点するのは `show` で確認した引用だけです。実行手順は `cargo run --locked --example agent -- --help` で確認できます。

[ベンチマークのソースコード](benchmarks/)・[ClippyとCIの検査](.github/workflows/ci.yml)

[arjunkmrm/recall](https://github.com/arjunkmrm/recall) に着想を得て開発しました。[MITライセンス](LICENSE)で公開しています。
