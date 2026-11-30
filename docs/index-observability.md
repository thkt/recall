# index の観測とホスト計測

`index` と `rebuild` は、長い処理に入る前に `index: <段階>: started` をstderrへ出す。TTY・非TTYで同じ段階名を使用する。単一のモデルロードや推論の内部進捗は取得しないため、その間は開始表示が現在の段階を示す。解析とFTS書込みはファイルごとに交互に実行する `parse_fts` 段階である。進捗だけの精密な総数取得を繰り返さず、列挙結果・選択結果・処理中のカウンターを利用する。

正常終了時の `--json` はstdoutに1個の既存envelopeを出し、`data.observations` に `seconds` と `counts` を追加する。人向けの段階・件数・最後の観測値はstderrへ出す。通常のエラー終了では完了していない段階を `unfinished` と表示し、得られた観測値をstderrへ残す。SIGKILLや既定のSIGTERMなど、Rustの後処理が走らない中断では最後のcommit通知までを確認済みの保存範囲とする。通知直前にcommitした内容が残る可能性もある。観測値に本文・パス・モデルの生エラー・認証情報を含めない。既存の解析診断のパス表示は別の契約である。

## 時間の定義

単位は単調時計による秒。未実行の段階はキーを省略する。ゼロと未実行を同一視しない。時間はCPU時間ではなく待機を含む実時間である。

| キー | 含む処理・重複 |
| --- | --- |
| `total` | DBオープンから処理結果作成前まで。下記を内包する。最終観測出力とJSON整形は含まない |
| `database_open` | DBオープン・schema移行 |
| `model_load_probe` | モデルロードと最小入力の推論probe。後の `inference` には含まない |
| `index_prepare` | writer lock取得後の既存セッション取得、モデル不使用時の保護対象取得。`fts_transaction` に含まれる |
| `enumeration` | writer lock取得後のソースディレクトリの列挙。`fts_transaction` に含まれ、本文解析を含まない |
| `fts_transaction` | FTS更新のtransaction開始・列挙・準備・解析・更新・チャンク照合・削除・診断保存・commit。ロック待ちを含む |
| `parse_fts` | 上記内のファイル処理ループ。未commitの処理である |
| `parse` | 上記ループで実際に呼んだparserの累積時間。ファイル読込みを含む。metadata検査、DB更新、legacy backfillを含まない |
| `fts_excluding_parse` | `fts_transaction - parse`。FTSだけのCPU時間ではなく、列挙・metadata検査・診断・削除・待機・commit・計測/表示の費用も含む残余時間 |
| `fts_finalize` | transaction commit後のFTS optimize/automerge設定 |
| `chunk_reconciliation` | 再利用対象の会話の旧チャンク取得・新チャンク生成・照合・rowid更新・不要vector削除・再利用件数取得。`parse_fts` と `fts_transaction` に含まれる。対象なしは0 |
| `chunking` | 未完了セッション選択、本文取得、チャンク作成、DB書込み、段階全体のcommit |
| `legacy_backfill` | 既存チャンクのrowidリンクと旧セッションの編集先パス再読込み、解析診断の取得。診断の表示はこの段階の後 |
| `pending_extraction` | 埋め込み未処理のID・世代・byte長の一回の照合とソート、および各ページの本文取得の累積。利用不可時はIDだけで件数を取得 |
| `inference` | 全バッチの推論時間の累積。tokenize、分割、指定したforward pauseを含む |
| `embedding_db_save` | 全バッチの保存時間の累積。writer lock待ち、世代/本文照合、書込み、commitを含む |
| `compaction` | 埋め込みの段階の後の `VACUUM` と `PRAGMA wal_checkpoint(TRUNCATE)`。その実行で500件以上のファイルを取り込んだとき（`files_updated_committed` が500以上）と `rebuild` のときだけ実行し、それ以外はキーを省略する。途中でエラー終了した実行では実行しない。`VACUUM` が失敗した場合は `failed; indexed data kept uncompacted` と表示し、詰め直せなかったことを示す警告を1行出す。`VACUUM` が成功した後、別の接続が `busy_timeout`（30秒）まで待ってもwrite-ahead logを読み続けている場合は `compacted; write-ahead log not emptied` と表示し、空きページはなくなったがlogを空にできなかったことを示す別の警告を1行出す。どちらの場合も終了コードとJSONの結果は変えない |

`total`、`fts_transaction`、`enumeration`、`parse_fts`、`parse`、`fts_excluding_parse`を足してはならない。FTS transactionの分解は `parse + fts_excluding_parse`。独立した段階だけを選んでも、その間のソート・集計・表示やrebuildの孤立vector修復などがあるため `total` との完全一致は要求しない。

## 件数と保存範囲

ファイル、セッション、チャンクは異なる単位であり、足し合わせない。同じIDの別ファイル置換もあるため、ファイル更新件数は新規セッション数ではない。

- `files_discovered`：列挙できたファイル数。未読のroot以下を含む全体数ではない。
- `files_updated` / `files_unchanged` / `files_empty` / `files_failed` / `files_deferred`：処理したファイルの相互排他的な分類。順に、DBへ取込み、mtime/size一致、セッションとして保存する本文のない新規ファイル、読込み失敗または取込み可能な本文のない破損ファイル、埋め込み保護のため取込み保留。既存セッションを正常な空本文に置換した場合は `updated`。部分的に読めた破損ファイルも取込みできれば `updated` であり、行単位の損失は既存 `parse_diagnostics` を見る。
- `files_remaining`：列挙済みで処理結果が未確定のファイル数。通常終了では上記5分類の和が `files_discovered`。SQL失敗で途中終了した場合には未処理分が残る。`files_updated_committed` はFTS transactionのcommit後だけ更新する。未commitの更新を保存済みと扱わない。
- `sessions_stored`：FTS処理後の保存済みセッション総数。root保護や以前のデータも含む。
- `sessions_chunk_pending`：今回のチャンク化対象セッション数。`sessions_chunked_committed` は段階全体のcommit済みセッション数、`sessions_chunked_empty` はそのうち0チャンクで正常完了した数、`chunks_created_committed` は作成したチャンク数。空完了は内数であり、足し合わせない。`sessions_chunk_remaining` はこの段階でまだcommitしていない対象数。途中表示の `processed` / `unprocessed` は作業量であり、commit前は `committed=0` のまま。
- `chunks_pending_snapshot`：ID一覧を確定した時点の未処理チャンク数。`chunks_saved` / `chunks_failed` / `chunks_stale` / `chunks_save_failed` / `chunks_unattempted` は、その集合の相互排他的な分類。順に、この実行でcommit、推論失敗、本文取得前または保存前に世代等が変わり破棄、保存失敗したバッチ、まだ推論が完了していないもの。保存失敗時はバッチ全体を `save_failed` とし、そのバッチの世代差分は確定しない。モデル不使用では全件が `unattempted` となる。
- `chunks_remaining_snapshot = chunks_pending_snapshot - chunks_saved`。失敗・破棄・未試行を含む。並行するindexによる削除・再保存・新規追加を追跡する現在のDB総数ではない。再開時はID一覧を新たに一回照合し直す。バッチごとに累積件数をstderrへ通知する。

観測のためtransactionを分割しない。新規チャンクの途中失敗はチャンク段階全体をrollbackする。既存会話の照合失敗はFTS transaction全体をrollbackする。埋め込みの推論失敗と保存失敗は後続バッチを継続する。保存失敗したバッチはrollbackし、全ページ処理後に最初の保存エラーを返してコマンドを失敗させる。成功したバッチのcommitは前後とも残る。本文取得自体のSQL失敗はその場で停止し、未取得分は未試行に残る。root未読や永続する解析診断の件数はこれらの今回処理数とは別に確認する。

## 4ケースの実モデル計測

[索引の計測スクリプト](../scripts/README.md#synthetic-measurements)にバイナリ、新しい出力先、モデルと実行環境を指定する。初回作成、無変更、1会話への追記、中断後の再開をそれぞれ測る。中断時は最後の保存通知と再開後の残件を照合する。

比較する両方のバイナリに同じ合成入力とモデルを使い、別々の出力先で交互に実行する。各回の実時間、段階別の時間、保存件数、失敗・保留件数を記録する。新しい DB を作っただけでは OS のファイルキャッシュは空にならないため、キャッシュを制御したかも記す。

## チャンク再利用の条件と追記計測

[更新時の照合条件と再開位置](index-update.md#チャンクと埋め込みの再開位置)を前提に、長い会話への追記を `--long-session-turns 512 --verify-reuse` で測る。本文が変わらなかったチャンクと、実際に推論したチャンクを次の件数で区別する。

- `chunks_matched_committed`：FTS更新で本文一致として維持したチャンク数。embedding未作成の一致チャンクも含む。
- `embeddings_reused_committed`：上記のうち既存vectorを持つチャンク数。vectorのsub-chunk行数ではない。変更会話の照合だけを数え、無変更ファイル全体のembedding数は含めない。
- `chunks_reconciled_created_committed` / `chunks_removed_committed`：照合で作成／除去したチャンク数。新規会話等の `chunks_created_committed` とは別の処理分である。強制再生成やorphan cleanupによる除去は含まない。これら4値はFTS commit後に確定し、失敗時には出さない。
- `inference_batches` / `inference_chunks`：本番バッチ推論の呼出し回数／渡したチャンク数。失敗した呼出しも含み、モデルprobeは除く。推論に失敗したバッチを半分に分けて推論し直した呼出しと、そこで渡したチャンクも含む。内部のGPU forward数やtoken分割数ではない。

## 未処理本文の有限ページと比較計測

埋め込み待ちの本文は最大1,024チャンク・8 MiBずつ読む。単独で8 MiBを超えるチャンクは分割せず1ページで読む。ID・世代・長さの一覧は未処理件数に比例する。モデル、SQLite キャッシュ、アロケータの使用量は本文の合計に含まれない。

計測スクリプトに `--sessions 2048 --body-profile mixed --verify-bounded-pending` を渡すと、短い本文と長い本文を混ぜてページの上限と再開を確認できる。以下の値はモデルを利用できるときに記録する。

- `pending_body_bytes_peak`：同時保持したページ本文のbyte長の合計の最大値。RSSやheap全体の測定ではない。
- `pending_page_chunks_peak`：同時保持したページ本文の最大件数。
- `pending_metadata_bytes`：未処理一覧のcapacity × 要素サイズ。照合用HashSetを含まない。
- `pending_pages`：取得したページ数。全件が世代不一致で本文0件のページも数える。
