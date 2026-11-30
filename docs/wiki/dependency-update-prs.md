---
globs: ["Cargo.toml", "Cargo.lock", "deny.toml"]
scenes: ["implement", "pr-create"]
---

# 依存更新 PR は Cargo ファイルだけを変え、影響と残る警告を書く

## 内容

依存更新の PR では対象の crate を決め、Cargo.lock と必要な場合は Cargo.toml を更新する。PR 本文には recall がその crate を使う経路と更新の影響、`cargo deny check` と `cargo audit` で残った警告を書く。

## 定型手順

1. 変更を Cargo.lock（必要なら Cargo.toml）に限る
2. `cargo deny check` と `cargo audit` を実行し、残った警告が既存の許可（`paste` の unmaintained など）だけであることを書く
3. 更新した crate の依存経路（例: `reqwest → … → schannel`）と changelog・MSRV を確かめ、recall への影響を書く
4. MSRV を上げる場合は、ソースからのビルドへの影響を書く

## 他の作業に依存更新が混ざったとき

作業と無関係な `Cargo.lock` の更新は差分から外す。更新も取り込む場合は別コミットに分け、テストに使った lockfile を PR に記す。

## 参照コード

- `.github/workflows/ci.yml` の `security` ジョブ（`cargo-deny check` と `cargo-audit audit`）
- `deny.toml`（ライセンス許可一覧と advisory の扱い）
