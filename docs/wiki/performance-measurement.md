---
globs: []
scenes: ["plan", "pr-create"]
---

# 性能改善は変更前後のビルドを交互に複数回測ってから主張する

## 内容

性能改善の PR や Issue は、変更前と変更後のビルドを交互に複数回動かし、中央値と範囲、load average、結果の一致をそろえて記録してから改善を主張する。1 回だけの計測や範囲が重なる差は改善と断定せず、遅くなったケースも報告する。

## 定型手順

1. 比較元を決める。通常は main の release ビルドで、ビルド時パッチのように main と比べられないときは同じブランチを機能を外してビルドする（パッチを外す場合は `RECALL_LLAMA_SKIP_PATCHES=1`）
2. 2 つのビルドを同じ条件で交互に複数回動かす
3. 段階時間は `RUST_LOG=recall=debug` の `stage="model load"` などから取り、中央値と最小〜最大を表にする。段階時間が足し算にならない場合はその旨を書く
4. load average、ハードウェア、モデル rev、commit、バイナリの SHA-256 を記録する
5. 両ビルドで同じ検索経路を通り、`results` が一致することを確かめる。実モデルを比較するときは各回の `degraded: false` も確認する
6. 検索時間の合否は[検索の計測手順](../../scripts/README.md#search-time)に従う。既定の上限は各モードの p95 が2秒で、検索に失敗した場合も不合格になる
7. 計測した版と提出した版の差分、測っていない条件を本文に書く

## 参照コード

- `src/model.rs` の `timed`（`model load` などの段階時間を debug ログに出す）
- `docs/index-observability.md` の「時間の定義」「4ケースの実モデル計測」（index 側の計測条件）
- [検索時間の集計と合否判定](../../scripts/measure-search.py)
