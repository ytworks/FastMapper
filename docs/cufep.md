# cuFEP 用の RBFE 計算準備

*This guide is available in Japanese only. The [English README](../README.md) gives an overview.*

FastMapper は [cuFEP の RBFE](https://github.com/ytworks/cuFEP/blob/main/docs/rbfe.md)
にペアと全水素付きの 3D ポーズを渡します。cuFEP の
[設定](https://github.com/ytworks/cuFEP/blob/main/src/cufep/rbfe/config.py#L36-L91)
には原子対応の入力欄がなく、内部で Kartograf が対応を計算します。
**FastMapper と重原子の対応が 1 組でも異なる辺は採用しません。**
対応数が同じでも、対称な環の向きや原子の相手が異なれば除外します。

## 環境と事前検査

Python 3.12 で [cuFEP の RBFE 環境](https://github.com/ytworks/cuFEP/blob/main/docker/environment-rbfe.yml)
と cuFEP 本体を用意します。OpenMM、OpenFF Toolkit、AmberTools、Kartograf、
LOMAP が必要です。cuFEP の Python 内部 API を使うため、実際に使用する環境で次を実行します。
最初の 2 行は FastMapper リポジトリの直下で実行してください。

```bash
python -m pip install --no-deps -e .
FASTMAPPER_TEST_CUFEP=1 python -m pytest -q tests/test_cufep_adapter.py::test_native_cufep_both_legs
fastmapper-fep prepare --input results/run01 --engine cufep \
    --preflight all --smoke-test representative
```

テストでは合成トリペプチドとフルオロベンゼンからベンゼンへの変換を使い、溶媒脚と
複合体脚を構築して短い MD を実行します。テストには pytest も必要です。通常の CPU
テストでは cuFEP を模擬するため、この実機テストは明示指定時だけ動きます。

### Docker を使う場合

[公式イメージ](../docker/Dockerfile)の `cufep` は、手元でビルドした
[cuFEP のイメージ](https://github.com/ytworks/cuFEP#installation)に FastMapper を重ねます。
cuFEP 側のパッケージは変更しません。cuFEP のイメージ名が `cufep:latest` 以外のときは
`--build-arg CUFEP_IMAGE=` で指定します。Kartograf や `cufep.rbfe` を含まない古い
イメージではビルドが停止します。リポジトリ直下で実行してください。

```bash
docker build -f docker/Dockerfile --target cufep -t fastmapper:cufep .
docker run --rm --init -u "$(id -u):$(id -g)" -v "$PWD/tests":/work/tests:ro \
    -e FASTMAPPER_TEST_CUFEP=1 fastmapper:cufep \
    python -m pytest -q tests/test_cufep_adapter.py::test_native_cufep_both_legs
cu() { docker run --rm --init -u "$(id -u):$(id -g)" -v "$PWD":/work \
    -e RDK_USE_LEGACY_STEREO_PERCEPTION=1 fastmapper:cufep "$@"; }
cu fastmapper-fep prepare --input results/run01 --engine cufep \
    --preflight all --smoke-test representative
```

このイメージでは cuFEP のエントリーポイントを外しています。cuFEP のコマンドは
`cu cufep check-env` のように名前を付けて呼びます。本計算を行うときは、cuFEP の手順と同じく
`docker run` に `--gpus all --shm-size=16g` を加えます。

本計算用の設定は既定で CUDA を使用します。CPU だけで本計算も行う場合は準備時に
`--platform cpu` を指定します。その場合は OpenMM の CPU を使用します。cuPotential
で準備した場合、実行先にも同じプラグインが必要です。準備後にバックエンドを
変更すると検査済みの系を再利用できません。

- FastMapper は cuFEP に渡す前に `common/protein.pdb` の `SEQRES` と座標を PDBFixer で
  照合します。鎖内部の欠損残基を検出した場合は停止します。配列がないか照合できない
  鎖には警告を出します。鎖 ID の変更と `TER` を境界に、隣接する残基の C–N 間が
  1.6 Å を超えると停止します。C または N が欠けている場合は Cα–Cα 間を確認し、
  4.2 Å を超えると停止します。距離の検査だけではすべての欠損を検出できません。
- cuFEP は [正味電荷が 0 のリガンド](https://github.com/ytworks/cuFEP/blob/main/src/cufep/workflow.py#L386-L399)
  を対象にしています。両側が同じ電荷でも非中性の場合は除外します。SDF 読み込み後の
  OpenFF 変換で化学構造、同位体、原子順序、座標に変化がないことを検査します。
- Kartograf の重原子対応を先に比較し、一致する場合だけタンパク質と力場を準備します。
  タンパク質は cuFEP で pH 7.4 を指定して準備します。Amber ff14SB、OpenFF Sage 2.2.1、
  AM1-BCC、TIP3P、298.15 K、1 bar、塩濃度 0.15 M を使用します。部分電荷はネイティブの
  キャッシュを再利用し、リガンドごとに `common/charges/cufep.json` に記録します。
- [両脚の準備](https://github.com/ytworks/cuFEP/blob/main/src/cufep/rbfe/prep.py#L67-L169)
  で Kartograf の対応を再確認します。水素の相手が変わる場合は、同位体と結合先の重原子の
  対応が一致することを確認します。結合拘束の変更で cuFEP が水素を対応から外すことがあります。
  両脚の最終対応が違う場合や、重原子の対応が失われた場合は失敗です。
  `cufep/report.json` の `native_mapping`、`hydrogen_changes`、`demapped_hydrogens`、
  `all_atom_pairs` で差分を確認できます。添字は SDF 内の各分子について 0 始まりです。
- 各脚の [ハイブリッド系](https://github.com/ytworks/cuFEP/blob/main/src/cufep/rbfe/leg.py#L138-L174)
  を作り、λ = 0 と 1 のポテンシャルエネルギーが有限であることを OpenMM の CPU で確認します。
  `representative` は元の化合物間と中間体を含むペアのそれぞれで、最初に成功する例の両脚両端を
  最大 100 回最小化し、1 fs × 10 ステップの MD を行います。
  `--smoke-test none` でも全ペアの端点エネルギー検査は行います。ΔΔG の精度や収束は未評価です。

## 本計算と集計

`cufep/report.json` で採用辺、除外理由、連結成分を確認します。cuFEP が要求する
連結性を保つため、採用された各連結成分ごとに `component-0001.yaml` などを作成します。
成分が異なる化合物間の相対値はこの計算からは比較できません。

本計算を開始するときに、準備と同じ cuFEP 環境で次を実行します。

```bash
cd results/run01/cufep
./run.sh
./analyze.sh
```

`run.sh` は入力、設定、準備済みの両脚のファイルを `validated.json` と照合してから
`cufep rbfe run` を呼びます。準備済みファイルを失うと cuFEP が改めて原子対応を計算する
ため、検査に失敗した場合は開始しません。採用辺がないときはスクリプトを作りません。
フォルダを移動するときは `runs/` を含む `cufep/` 全体を移してください。
`analyze.sh` は成分ごとに `cufep rbfe analyze` を呼び、結果を表示します。
