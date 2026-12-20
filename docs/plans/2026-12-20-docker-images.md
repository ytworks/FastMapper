# 公式 Docker イメージ

Status: In progress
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

## 事前に分かっている差異

- OpenFE の検証済みの組合せは macOS のもの。linux-64 で同じ指定が解決できるかは未確認。
- 現行の cuFEP イメージは OpenMM 8.6.1、RDKit 2026.03.1、OpenFF Toolkit 0.19.0 を使う。
  FastMapper が検証した cuFEP a355903 は OpenMM 8.4.0 だった。実機テストで判定する。
