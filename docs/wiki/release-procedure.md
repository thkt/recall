# リリース手順

1. Cargo.toml と Cargo.lock の recall のバージョンを更新する PR を作る。前回のリリースからの変更と、選んだバージョンの理由を書く。修正のみなら patch、機能追加や 0.x 系の破壊的変更なら minor を上げる。
2. マージしたコミットに `vX.Y.Z` タグを付けて push する。
3. [リリースワークフロー](../../.github/workflows/release.yml)で Apple Silicon 向けバイナリのビルド、GitHub Release の公開、Homebrew formula の更新を確認する。
4. `brew upgrade recall` を実行し、`brew list --versions recall` で公開したバージョンを確認する。
