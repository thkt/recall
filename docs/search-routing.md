# 検索の経路と結果の契約

`recall search` は索引を読み取り専用で開く。検索結果を組み立てる間、本文の一致、セッションの所属、ベクトル、抜粋は同じ SQLite トランザクションから読む。

```mermaid
flowchart TD
    start["索引を確認"] -->|索引がない・未作成・セッションが0件| idle["空の結果。モデルを起動しない"]
    start -->|語句なし、--file あり| files["ファイルに触れたセッションを新しい順に返す"]
    start -->|語句あり| parse["検索式を解釈。モデルが索引と適合する場合は並行して読み込む"]
    parse -->|構文エラー| error["エラー終了"]
    parse -->|検索する語がない| empty["空の結果"]
    parse -->|検索可能| text["全文索引からセッション別の一致を集計"]
    text -->|モデルが使えない・保存ベクトルが0件| bm["キーワード順位"]
    text -->|ベクトルの読み取り・推論・検索に失敗| fallback["キーワード順位と実行時警告"]
    text -->|ベクトル検索に成功| fuse["両方の順位を RRF で統合"]
    fuse -->|全体にかかる NOT がある| exclude["ベクトルだけで見つかった候補を照合"]
    exclude -->|照合に失敗| safe["キーワードでも見つかった候補と実行時警告"]
    exclude -->|照合に成功| cut["新しさを加味し、読める上位 N 件を選ぶ"]
    safe --> cut
    fuse -->|全体にかかる NOT がない| cut
    bm --> cut
    fallback --> cut
    cut --> excerpt["抜粋と inspect コマンドを返す"]
```

モデルの読み込みを始めた場合、空の結果やエラーを返すときも読み込みの終了を待つ。構文エラーはベクトル検索で補わない。全文索引で一致する語がなくても、埋め込みに使う語句があればベクトルだけで結果を返せる。

## 順位と警告

| 条件 | 利用者に返す結果 |
| --- | --- |
| キーワード検索 | セッション内で最良の BM25 スコアを使う。負の BM25 値を反転して新しさの係数を掛ける。同点ならセッション ID の昇順。 |
| ハイブリッド検索 | キーワード側は条件に合う全セッション、ベクトル側は近い順に最大300チャンクを取り、条件に合う各セッションの最短距離を使う。各経路で同点の候補には順位の平均を与える。統合後に新しさの係数を掛け、そこで同点になれば統合時の順序を保つ。 |
| 候補に未知の source がある | 読めた日時から、その候補が届く最高点を計算する。メタデータが欠けて日時が分からなければ、最大係数の1.2を使う。空き枠があるか、最高点が最終枠と同点以上なら `results_incomplete` を立てる。 |
| 一致行の ID を読めない | 整数・BLOB・不正な UTF-8 の ID は除き、結果が空でも `results_incomplete` を立てる。SQL の NULL は絞り込み条件を通す。行の読み取りエラーだけが残る場合は検索エラーになる。 |
| ベクトル検索が失敗する | `vec_degraded` を立てる。ベクトル側の `NOT` の照合だけが失敗した場合、キーワード側にもある候補には計算済みの統合スコアを使う。 |
| `--file` だけを指定する | セッションの日時の降順、同時刻ならセッション ID 順。抜粋は空。上限に達するまでに読めない行を飛ばしたときは `results_incomplete` を立てる。 |

CLI の JSON ではモデルの不一致・未導入・読み込み失敗、実行時のベクトル検索失敗、結果の欠落を `degraded` と `notes` で伝える。保存ベクトルが0件というだけでは警告を出さない。既定で除外した自動セッション数は、別の読み取りトランザクションで全文一致またはファイル条件から数える。この案内だけなら `degraded` は立たない。

## 抜粋と参照先

全文索引を読みながら、セッションごとに最良の BM25 値、その一致行の rowid、最初の一致行の rowid を記録する。最良の値が並んだら小さい rowid を選ぶ。抜粋は上位に残ったセッションについて次の順で探す。

1. 最良の一致行を範囲に含むチャンクが一つなら、その全文とチャンク ID を返す。
2. 行範囲のない旧形式では、そのメッセージ本文を含むチャンクが一つなら全文を返す。参照先はセッション全体とする。
3. 最初の一致行から、検索語を強調したスニペットを作る。
4. ベクトルで見つかったチャンクがあれば、その本文と ID を返す。どの本文も取れなければ抜粋は空にする。

## 検証

次のテストは一時索引を使う。行範囲を記録した索引と旧形式の索引、キーワード検索とハイブリッド検索のそれぞれで、順位・抜粋・警告を確認できる。

```sh
cargo nextest run --locked --test-threads 3 -E 'test(search::) | test(hybrid::) | test(fts_query::)'
```

| 確認する契約 | テスト名を絞る語句 |
| --- | --- |
| モデル読み込みと全文検索の並行実行、早期終了、読み込み中の panic | `before_the_model_finishes_loading`、`no_searchable_term_returns_no_results`、`original_panic_message` |
| 両検索での順位の境界、同点の平均順位 | `a_skipped_session_tied_at_the_cut`、`share_the_mean_of_the_positions` |
| 最良の一致行と最初の一致行、根拠のあるチャンク ID | `the_excerpt_of_two_messages`、`snippet_fallback_comes_from_the_first`、`outside_any_chunk` |
| 検索式の失敗、NOT の適用範囲と照合失敗 | `syntax_tests::` |
| 旧形式、重なる行範囲、すべての絞り込み、検索中の書き込み | `range_tests::` |
| モデル不在、ベクトル検索失敗、読み取れない候補 | `without_the_model_installed`、`a_failing_vector_leg`、`unknown_source` |

変更前後の CLI を比べるときは、同じ索引のコピーとモデルを使う。以下は成功時の JSON 全体と終了コードを照合する例である。モデルを入れたディレクトリと空のディレクトリをそれぞれ `RECALL_MODEL_DIR` に指定すれば、両方の経路を確認できる。テストに使う索引には、検索語に一致するセッションとファイルを用意する。

```sh
RECALL_DB="$INDEX_COPY" python3 - "$BEFORE" "$AFTER" <<'PY'
import subprocess
import sys

for args in (["authentication"], ["authentication", "--limit", "1"],
             ["authentication NOT rollback"], ["--file", "client.rs"],
             ["authentication", "--include-automated"], ["NOT authentication"]):
    before, after = (subprocess.run([binary, "search", *args, "--json"],
                                    capture_output=True) for binary in sys.argv[1:])
    assert (before.returncode, before.stdout) == (after.returncode, after.stdout), args
    if args == ["NOT authentication"]:
        assert after.returncode != 0 and after.stderr, args
    else:
        assert after.returncode == 0, args
PY
```

同じ索引で変更前後の速度を比べるには、検索語を1行ずつ書いたファイルを用意し、両方のバイナリに同じ索引と検索語を指定する。次のコマンドはキーワード検索とハイブリッド検索を別々に計測する。

```sh
python3 scripts/measure-search.py "$BINARY" "$QUERIES" --db-path "$INDEX_COPY" --runs 10
```
