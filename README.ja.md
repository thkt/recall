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

語句をそのまま探すときは `recall search '"認証"'` のように二重引用符で囲みます。`recall search '認証 AND 決済'` は同じメッセージの本文に両方を含む会話を返します。`認証 NOT 決済` は「認証」を含み「決済」を含まないメッセージがあれば、同じ会話の別の箇所に「決済」があっても一致します。

引用符や大文字の `AND`、`OR`、`NOT` を使うと、モデルを読み込まず本文だけを検索します。通常の検索でも、索引に使えるベクトルがなければ本文だけを検索します。使えるベクトルがあればモデルを読み込み、意味の近い会話も返します。1〜2文字の語は本文を直接調べるため、大きな索引では時間がかかります。短語で大文字と小文字を区別しないのは英字のA〜Zだけです。

検索は既定で最大10件を返します。候補を絞るには `--limit 5` を指定します。複数候補の抜粋は原則としてUTF-8で512バイト以内です。結果が1件で本文の一致箇所を含むチャンクが一意に決まるときは、そのチャンクを最大4,096バイトまで返します。長い検索語を残すために512バイトを超えることもあります。

本文検索では、会話の順位付けに使った発言を抜粋と原文確認の基準にします。同点なら先に出た発言を選びます。回答が複数のチャンクに分かれても、この選び方は変わりません。

会話に出た固有名や特徴的な語で検索します。候補が多ければ、`recall search "青葉台 保管期間"` のように同じ質問に出た語で絞ります。

質問と回答に語が分かれているときは、`recall search "確定" --question "青葉台"` で「青葉台」を含む質問への回答から「確定」を探せます。各回答発言の直前のユーザー発言に、指定した文字列が含まれることが条件です。ユーザー発言が続く場合は最後の発言だけが質問になります。検索式は回答の発言ごとに判定します。モデルは使いません。発言の保存後にチャンク作成が中断しても検索できます。一致したやり取りの範囲がチャンクに記録されていない場合、`inspect` は会話全体を開きます。

- **最新の決定や撤回を調べる**ときは、候補ごとに最初から `recall show <会話ID>` で会話全体を読みます。抜粋や前後の数発言だけでは、離れた訂正や長い回答の末尾を見落とします。
- **一致したやり取りだけを照合する**には、検索結果の `inspect` を引数ごと実行します。

`show --chunk` に必須の `--verify` は、索引内の該当するやり取りだけを照合します。同じ会話で話者と本文が同じ順序で繰り返されると、`--verify` だけでは何回目のやり取りかを区別できません。内容が変わっていたら再検索してください。前後の発言（各4,000文字まで）やディスク上のログは照合しません。複数チャンクに分かれて `chunk` が null でも、範囲が分かれば該当のやり取りを省略せずに表示します。範囲が分からない場合、`inspect` は会話全体を開きます。

絞り込み条件は `recall search --help` で確認できます。スクリプトでは `--json` を付け、終了コードが0でも `degraded` と `notes` を確認してください。

## 索引

| ログ | 既定の場所 | 変更する環境変数 |
| --- | --- | --- |
| Claude Code | `~/.claude/projects` または `$CLAUDE_CONFIG_DIR/projects` | `RECALL_CLAUDE_DIR` |
| Codex | `~/.codex/sessions` | `RECALL_CODEX_DIR` |
| Codexアーカイブ | `~/.codex/archived_sessions` | `RECALL_CODEX_ARCHIVED_DIR` |

場所を変更するときは絶対パスを指定します。Codexのセッション保存先を変更した場合、アーカイブも検索するにはその場所も指定してください。片方の保存先が見つからない場合は、そこのセッションを索引に残し、もう片方は走査が完了すれば削除済みのログも索引に反映します。

使用中のDBや埋め込みの進み具合は `recall status --verbose` で確認できます。問題の診断には `recall doctor`、読み取れるログすべての再処理には `recall rebuild` を使います。

`recall doctor` の `message_coverage` が失敗した場合、発言に対応する会話がないか、保存された発言範囲に問題があります。元のDBは残してください。同じDBで `rebuild` しても古い発言が検索に残ることがあります。未使用のパスを指定して `recall index --db-path ./fresh.db` を実行し、`recall doctor --db-path ./fresh.db` と会話の内容を確認してください。切り替えるには、以後のコマンドにも同じ `--db-path` を指定するか、`RECALL_DB` に新しいDBの絶対パスを設定します。再索引できるのは読み取れるログだけです。`doctor --fix` はこの異常を修復しません。

**古い索引を使っている場合**　このバージョンはbekko-static-embedding-v1でCPUだけを使って埋め込み、モデルごとに別の場所へ索引を置きます。最初に `recall index` を実行するまで、既定の検索は「database not found」になります。`recall model download` を実行し、`RECALL_DB` が旧索引を指していれば指定を外してから `recall index` を実行すると、ログから索引を作り直します。約31,000会話の場合、解析と全文検索の索引だけで約5分かかりました。埋め込みはCPU 8スレッドでおよそ1〜2分増えますが、全体の時間は測っていません。旧索引は元の場所に残り、書き込まれません。戻すには以前のリリースを入れ直して、これまでどおり実行してください。新旧のバイナリで同じ `RECALL_MODEL_DIR` を共有しないでください。どちらも同じ名前の別の `tokenizer.json` を置きます。

## 開発

ビルドにはRust（バージョンは [Cargo.toml](Cargo.toml) を参照）、CMake、Xcodeのコマンドラインツールが必要です。

```sh
cargo build --release --locked
cargo test --locked
```

RustのCLIテストは一時ディレクトリにログと索引を作り、ビルドしたバイナリを実行します。[索引のテスト](tests/model_cli/index.rs)では既知の制約を2件再現します。ファイルサイズと更新時刻が変わらない編集は、再構築まで見落とすことがあります。挿入トリガーが欠けると、異なるチャンクに同じIDと世代番号が付くことがあります。[ベクトルの保存処理](src/embedder.rs)では本文も照合するため、この衝突だけでは誤ったチャンクにベクトルが保存されたとは言えません。どちらも自動修復の根拠にはなりません。

`make -f verification/Makefile check` で[形式検証](verification/)、単体テストとCLIテスト（`cargo-nextest` が必要）を実行します。Lean はモデルの性質を証明し、Kani は各検証用コードの前提のもとで Rust の実装を検査します。SQLite やファイル操作は CLI テストで確認します。任意の長さのバッチの証明は `make -f verification/Makefile verus` で別途実行します。

CI では Lean とテストを実行します。Kani と Verus は手元で実行します。順位の証明は順序と丸めの単調性を仮定し、SQLite の並び順や浮動小数点演算自体は検証しません。

会話復元ベンチマーク（6問）の実行手順は `cargo run --locked --example agent -- --help` で確認できます。

[ベンチマークのソースコード](benchmarks/)・[ClippyとCIの検査](.github/workflows/ci.yml)

[arjunkmrm/recall](https://github.com/arjunkmrm/recall) に着想を得て開発しました。[MITライセンス](LICENSE)で公開しています。
