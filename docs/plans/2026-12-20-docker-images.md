# 公式 Docker イメージ

Status: Done
Refs: [cuFEP の公式イメージ](https://github.com/ytworks/cuFEP/blob/main/docker/Dockerfile)、
[OpenFE の環境](../openfe.md)、[cuFEP の環境](../cufep.md)

## Context

本体は `pip install` で導入できる。エンジンの準備には、OpenFE 1.13.0 に固定した conda 環境と
cuFEP の環境を別々に用意する必要がある。FastMapper は他の OpenFE 版では停止するため、
環境の再現が利用者の負担になっている。cuFEP は micromamba とチェックサム付きのロックで
公式イメージを提供している。同じ方式で FastMapper の Dockerfile を用意する。

対象は CPU 版の本体、OpenFE、cuFEP の 3 種。nvMolKit による GPU 探索は対象外とする。
RTX PRO 6000 Blackwell では GPU の候補が採用されておらず、原因が未解決のため。
イメージはレジストリに公開しない。利用者がリポジトリからビルドする。

## Approach

`docker/Dockerfile` に 4 つのステージを置く。

| ステージ | 土台 | 内容 |
|---|---|---|
| `wheel` | `python:3.12-slim` | `pyproject.toml`、`README.md`、`LICENSE`、`src` から wheel を 1 回作る |
| `openfe` | Ubuntu と micromamba | `docker/conda-linux-64-openfe.lock` の環境に wheel を `--no-deps` で入れる |
| `cufep` | `${CUFEP_IMAGE}` | ローカルの cuFEP 公式イメージに wheel を `--no-deps` で重ねる |
| `cpu` | `python:3.12-slim` | `docker/requirements-cpu.lock` をハッシュ検査付きで入れ、wheel を重ねる |

- `cpu` を最後に置く。`--target` を省略したビルドがローカル専用の cuFEP イメージを
  取得しようとしないようにする。
- どのイメージも `/work` を作業ディレクトリとし、任意の UID で書き込めるホームを持つ。
  `-u "$(id -u):$(id -g)"` で実行した結果は呼び出した利用者の所有になる。
- ENTRYPOINT は置かない。`fastmapper`、`fastmapper-fep`、`run.sh` をホストと同じ
  コマンド行で呼ぶ。README のコマンドと観測結果をホストとコンテナで揃える。
- `RDK_USE_LEGACY_STEREO_PERCEPTION` はイメージに設定しない。README と同じく実行時に渡す。
- cuFEP 本体と cuFEP のイメージは変更しない。
- `.dockerignore` は許可リスト方式とする。`results/`、ローカル環境、非公開の入力が
  ビルドコンテキストに入らない。
- バージョン、CLI、出力形式は変更しない。

## Invariants

- 出力先はマウント点や作業ディレクトリにできない（`output.py` の `check_destination`）。
  マウントしたフォルダの下に新しいサブディレクトリを指定する。
- 一時ディレクトリは出力先の親に作られる。原子的な公開、エンジンごとの OS ロック、
  共有電荷のハードリンクは同じバインドマウントの中で成立する。
- 終了コード 0、3、2 は `docker run` からそのまま返る。
- `run.sh` は `openfe`、`cufep`、`python` を PATH から呼ぶ。準備したイメージで本計算も行う。
- OpenFE は 1.13.0 に固定する。ロックと `engines/openfe.py` の版をテストで照合する。

## Verification

- `tests/test_docker.py`。オフラインの検査は、ロックが `pyproject.toml` と環境ファイルの
  指定を満たすこと、各ターゲットが両 README にあること。`FASTMAPPER_TEST_DOCKER=<image>`
  を指定したときは、合成入力で終了コード 0、3、2、出力の所有者、SDF と JSON の対応、
  失敗時に既存ファイルが残ることを実際のコンテナで確認する。
- CI は `cpu` をビルドして上記を実行する。エンジンのイメージは大きいためローカルで確認する。
- `openfe` と `cufep` では、イメージ内で各エンジンの実機テストと TYK2 の
  `fastmapper-fep prepare` を実行する。`openfe` は `--gpus all` で OpenMM の CUDA
  プラットフォームを確認する。本計算は起動しない。
- 両エンジンのイメージで [立体情報の受け渡し](../../benchmarks/README.md#エンジンへの立体情報の受け渡し)
  を再確認する。
- linux/arm64 は未検証。

## 結果

測定条件と数値は [Docker イメージの確認](../../benchmarks/README.md#docker-イメージの確認)と
`benchmarks/measurements/v022-docker.jsonl` にある。

- 3 つのターゲットをビルドし、イメージにアカウントのない UID で実行した。
- `cpu` の TYK2 の出力は、所要時間を除きホスト環境と一致した。
- `openfe` と `cufep` で各エンジンの実機テストと TYK2 の準備が通過した。採用数、成分数、
  棄却理由の件数は 0.2.2 のホスト環境の記録と同じだった。
- linux-64 で OpenFE の検証済みの組合せがそのまま解決できた。CUDA は 12.9 に固定した。
  OpenMM の CUDA プラットフォームは Blackwell で動作した。
- 現行の cuFEP イメージ（`9a7fbe9`、OpenMM 8.6.1）で実機テストが通過した。

計画から変えた点。

- 両エンジンのターゲットで、ビルド時に `fastmapper-fep` の環境検査を実行する。
  相対結合自由エネルギーが入る前の cuFEP イメージを指定すると、準備時ではなくビルド時に止まる。
- `openfe` は conda の activate を使わない。activate が設定する `AMBERHOME` と
  `MKL_INTERFACE_LAYER` を ENV に書いた。残る差は `PERL5LIB`、`XDG_DATA_DIRS`、
  `XML_CATALOG_FILES` で、準備の経路では使わない。

残る項目。

- p38 と HIF2α はイメージ内で準備していない。本計算は起動していない。linux/arm64 は未確認。
- エンジンのイメージでインストール済みのパッケージに対して CPU 試験全体を実行すると、
  `tests/test_gpu.py` の模擬試験 7 件が失敗する。同じ場所にある本物の `pytorch-cpu` が
  試験用の `torch` より先に読み込まれるため。試験は変更していない。
- cuFEP のイメージは activate なしで動き、`MKL_INTERFACE_LAYER` が未設定のままである。
  cuFEP 側は変更していない。同じ MKL 版の BLAS を使う OpenFE の環境で、この変数の有無を
  複素数の内積、ノルム、エルミート固有値で比べた範囲では値の差は出なかった。

## レビュー対応

[PR #3 のレビュー](https://github.com/ytworks/FastMapper/pull/3#pullrequestreview-6428390071)の 6 件に対応した。

- ビルドコンテキストを `src/fastmapper/**/*.py` と 2 つのロックに絞った。`!src` では `src` 以下の
  ローカルファイルが wheel に入り、すべてのイメージに届いていた。wheel の中身をコンテナ試験で確認する。
- `CUFEP_IMAGE` の既定値を `cufep:9a7fbe9` にし、このリビジョンで土台をビルドする手順を文書に載せた。
  cuFEP の `main` はビルド時に依存を解決するため、検証した環境（明示ロック、OpenMM 8.6.1）にならない。
- cuFEP のバックエンドは準備のときに決まる。GPU を渡さない準備は標準の OpenMM になる。
  ガイドの関数を GPU の有無で分けた。上の「結果」の cuFEP の準備は GPU なしで、標準の OpenMM だった。
- `openfe` は amd64 以外で理由を表示して停止する。`cpu` の linux/arm64 はレビューで確認された。
- ロックの検査は、先頭行と、版を指定していない依存の有無も確認する。
- rootless Docker では `-u 0:0` を使うと README に記した。この環境での動作は確認していない。

準備時に標準の OpenMM へ切り替わったことを FastMapper は表示しない。今回は文書の修正にとどめた。

## 事前に分かっていた差異

- OpenFE の検証済みの組合せは macOS のもの。linux-64 で同じ指定が解決できるかは未確認。
- 現行の cuFEP イメージは OpenMM 8.6.1、RDKit 2026.03.1、OpenFF Toolkit 0.19.0 を使う。
  FastMapper が検証した cuFEP a355903 は OpenMM 8.4.0 だった。実機テストで判定する。
