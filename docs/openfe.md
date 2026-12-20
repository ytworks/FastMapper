# OpenFE で RBFE の両脚を準備する

*This guide is available in Japanese only. The [English README](../README.md) gives an overview.*

FastMapper が選んだ各ペアについて、同じ A → B の向きで溶媒中とタンパク質複合体中の
2 つの [Transformation](https://docs.openfree.energy/en/stable/reference/api/generated/openfe.Transformation.html)
を作ります。OpenFE のネットワークプランナーを呼ぶと別の原子対応が選ばれ得るため、
FastMapper の全原子対応を [LigandAtomMapping](https://docs.openfree.energy/en/stable/reference/api/generated/openfe.setup.atom_mapping.LigandAtomMapping.html)
に直接渡します。

## 環境

OpenFE 1.13.0 のセットアップ時に返される内部データを使い、実際のハイブリッド系の
対応を検査します。他の OpenFE 版はこの検査を保証できないため停止します。
[公式の導入手順](https://docs.openfree.energy/en/latest/installation.html)に沿い、
FastMapper のリポジトリ直下で専用環境を作る例です。

```bash
conda create -n fastmapper-openfe -c conda-forge python=3.12 openfe=1.13.0 \
    openmm=8.4 pdbfixer=1.12 ambertools rdkit numpy scipy networkx pip pytest
conda activate fastmapper-openfe
python -m pip install --no-deps -e .
```

動作確認には、合成したトリペプチドと 2 リガンドで実際に両脚を構築するテストを使えます。
このテストでは OpenMM の CPU でエネルギー評価と短い MD を実行します。

```bash
FASTMAPPER_TEST_OPENFE=1 python -m pytest -q tests/test_openfe_adapter.py::test_native_openfe_both_legs
```

### Docker を使う場合

[公式イメージ](../docker/Dockerfile)の `openfe` は、上の環境を
[ロック](../docker/conda-linux-64-openfe.lock)で固定したものです。Python 3.12.16、
OpenFE 1.13.0、OpenMM 8.4.0、RDKit 2025.09.6、OpenFF Toolkit 0.19.1、AmberTools 24.8 と
FastMapper を含みます。リポジトリ直下でビルドし、作業フォルダを `/work` にマウントして使います。

```bash
docker build -f docker/Dockerfile --target openfe -t fastmapper:openfe .
fe() { docker run --rm --init -u "$(id -u):$(id -g)" -v "$PWD":/work \
    -e RDK_USE_LEGACY_STEREO_PERCEPTION=1 fastmapper:openfe "$@"; }
fe fastmapper-fep prepare --input results/run01 --engine openfe \
    --preflight all --smoke-test representative
```

入力と出力はマウントしたフォルダの中に置きます。実機テストでは `tests/` だけをマウントし、
イメージに入っている FastMapper を検査します。

```bash
docker run --rm --init -u "$(id -u):$(id -g)" -v "$PWD/tests":/work/tests:ro \
    -e FASTMAPPER_TEST_OPENFE=1 fastmapper:openfe \
    python -m pytest -q tests/test_openfe_adapter.py::test_native_openfe_both_legs
```

本計算を行うときは `docker run` に `--gpus all` を加え、準備に使ったイメージで
`run.sh` と `analyze.sh` を実行します。OpenFE では、準備のときに GPU を渡す必要はありません。

このイメージは linux/amd64 専用です。ロックが linux-64 のパッケージだけを含むため、他の
アーキテクチャではビルドが理由を表示して停止します。ARM のマシンでは build と run に
`--platform linux/amd64` を付けるとエミュレーションで動かせますが、動作は未確認です。
rootless Docker での `-u` の指定は [README](../README.ja.md#docker) を参照してください。

## 事前検査

[FastMapper の出力](../README.ja.md)が `results/run01` の場合は次のように実行します。

```bash
fastmapper-fep prepare --input results/run01 --engine openfe \
    --preflight all --smoke-test representative
```

- `common/protein.pdb` には入力の `SEQRES` と鎖の境界を残します。PDBFixer が鎖内部の
  欠損残基を検出した場合は停止します。配列がないか照合できない鎖には警告を出します。
  鎖 ID の変更と `TER` を境界に、同じ鎖で隣接する残基の C–N 間が 1.6 Å を超えると
  停止します。C または N が欠けている場合は Cα–Cα 間を確認し、4.2 Å を超えると
  停止します。距離の検査だけではすべての欠損を検出できません。
- PDBFixer で欠損原子を補い、未解像の末端残基は延長しません。OpenMM Modeller で
  pH 7.4 に基づく不足水素を追加し、`openfe/receptor.pdb` に保存します。自動補完の後も
  結合部位のプロトン化、欠損の有無、金属や補因子の扱いを確認してください。
  独立した補因子 SDF や膜系はこのアダプターの対象外です。
  [OpenFE の入力要件](https://docs.openfree.energy/en/latest/guide/setup/input_preparation.html)も参照してください。
- リガンドごとに入力配座から AmberTools の AM1-BCC 部分電荷を計算し、成功した値を再利用して
  `common/charges/openfe.json` に保存します。全原子の順序、座標、電荷の和を検査します。
  失敗した場合はそのペアを棄却します。同じ分子が別の候補に現れると再度計算するため、
  電荷の計算が不安定な場合は採用辺が変わり得ます。本計算前に失敗した分子と保存した電荷を確認してください。
  [OpenFE の電荷割り当て](https://docs.openfree.energy/en/stable/how_to_guides/user_charges.html)
  に従い、両脚と全反復で同じ値を使います。
- `RelativeHybridTopologyProtocol` で、タンパク質に Amber ff14SB、リガンドに
  OpenFF Sage 2.2.1、水に TIP3P を使います。温度は 298.15 K、圧力は 1 bar、
  NaCl 濃度は 0.15 M です。溶媒の余白は複合体・溶媒脚ともに 1.5 nm です。
  正味電荷が変わるペアは除外します。
- 各脚の JSON を再読込し、1 反復分のセットアップを実行します。拘束結合長の差などで
  OpenFE が外した H の対応を `report.json` の `demapped_hydrogens` に記録します。
  重原子対応の変更、両脚の対応の不一致、λ = 0 または 1 での非有限エネルギーは失敗です。
- `representative` は元リガンド間と中間体を含むペアからそれぞれ最初に成功する例で、
  両脚の両端を最大 100 回最小化してから 1 fs × 10 ステップの MD を行います。
  `--smoke-test none` でも全ペアの構築と端点エネルギーの検査は実施します。
  この検査は収束や ΔΔG 精度を保証しません。

## 本計算と集計

`openfe/report.json` で採用辺、除外理由、連結成分を確認してください。
採用された各ペアの `<tag>/solvent.json` と `<tag>/complex.json` が
[quickrun](https://docs.openfree.energy/en/stable/how_to_guides/run_quickrun.html) の入力です。
本計算用の JSON は既定で CUDA を使用します。CPU で本計算を行う場合は
準備時に `--platform cpu` を指定します。各脚で 3 反復、各 λ 窓で平衡化 1 ns と
本計算 5 ns を実施します。MCS 探索の CPU/GPU 指定は独立です。
本計算を開始するときだけ、同じ環境で次を実行します。

```bash
cd results/run01/openfe
./run.sh
./analyze.sh
```

`run.sh` は事前検査に通って採用された JSON のハッシュを `validated.json` と照合します。
入力に変更がある場合や実行先が既に存在する場合は開始しません。結果は
`runs/<tag>/<leg>/result.json`、集計結果は `ddg.tsv` に出力します。
採用辺がない場合は実行スクリプトを生成しません。
