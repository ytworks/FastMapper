# FastMapper

[English](README.md) | [日本語](README.ja.md)

[![CI](https://github.com/ytworks/FastMapper/actions/workflows/ci.yml/badge.svg)](https://github.com/ytworks/FastMapper/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

FastMapper は相対結合自由エネルギー（RBFE）計算のリガンド変換を計画します。入力は ID・SMILES の CSV、結合状態の参照リガンド 1 分子の 3D SDF、同じ座標系の受容体 PDB です。選んだリガンドのペア、全リガンドの全原子ポーズ、各ペアの原子対応を出力します。[OpenFE](docs/openfe.md) と [cuFEP](docs/cufep.md) では、各ペアの両脚の構築、検査、短い試運転まで行えます。各リガンドはネットワーク全体で同じポーズと原子順を使います。

## 概要

実行は 4 段階です。

1. 入力を読み込み、参照 SDF を分子構造で CSV の行と照合し、電荷、立体化学、受容体の座標系を検査します。
2. 指紋の近傍どうしで共通骨格を探索し、参照に拘束して受容体の座標系で各リガンドのポーズを作ります。
3. 候補ペアを採点し、全域森を選んでから、ペア予算の範囲で閉路を追加します。分断の解消や難しい変換の置換に役立つ場合は仮想中間体を追加します。
4. 必要に応じて `fastmapper-fep prepare` が OpenFE または cuFEP の複合体・溶液の両脚を構築し、検査して実行スクリプトを出力します。本計算は開始しません。

ペア数の決め方は 3 通りです。

- **回数を最小化**: `--tree-only` は入力分子だけで最大重み全域森を作ります。全体がつながれば N 分子に対して N−1 ペアです。
- **閉路で検証**: 既定の動作です。中間体の追加前に、入力 N 分子・C 成分に対して N−C とその 25% の切り上げの合計を上限に固定します。分断の解消と難しい変換の改善を優先し、残りを閉路に使います。
- **予算を固定**: `--budget 30` のように指定します。品質条件を満たす候補が少ないときは上限に届かなくても終了します。各成分をつなぐ最低数を下回る予算はエラーです。

予算は選択するリガンド変換の本数です。複合体・溶液、λ 窓、反復を含めたジョブ数は使用する計算プロトコルで決まります。

主な機能:

- **受容体の座標系での全原子ポーズ。** 参照の重原子座標と入力にある水素を保持します。各リガンドのポーズは 1 つで、そのリガンドを含む全ペアで共有します。
- **疎な探索。** 最大共通部分構造（MCS）の探索は指紋の近傍に限り、系列で共有する骨格を初期骨格として再利用します。
- **厳密な原子対応。** 元素、形式電荷、同位体、芳香族性、結合次数、環所属、四面体の立体、二重結合の配置を照合します。環系を切断する対応は採用しません。
- **点検できるネットワーク。** 正味電荷が等しいリガンドだけをつなぎます。レポートに連結成分、孤立点、橋、閉路ごとの原子対応検査を記録します。
- **仮想中間体。** 同じ予算の範囲で分断を解消し、難しい変換を置換します。
- **NVIDIA GPU による探索（任意）。** nvMolKit を使います。GPU の結果は候補として扱い、CPU で検証します。GPU が停止した場合は CPU が処理を引き継ぎます。
- **エンジンの実行準備。** OpenFE と cuFEP について、両端のエネルギー検査と代表ペアでの短い試運転を行います。

## 検証状況と制限

現在の版は 0.2.2 です。[OpenFF Protein-Ligand Benchmark](https://github.com/openforcefield/protein-ligand-benchmark) の 3 系列（TYK2、p38、HIF2α、79 分子）で次の内容を確認しています。これらは開発にも使用した系列です。条件と全結果は[検証の記録](benchmarks/README.md)にあります。

- **ポーズ。** 標的ごとに参照リガンド 1 分子から開始し、残り 76 分子のうち 73 分子が、ベンチマークの座標に対して重原子 RMSD 2 Å 未満で配置されました（TYK2 12/12、p38 25/28、HIF2α 36/36）。これらの分子のベンチマーク座標は採点まで使用していません。
- **ネットワーク。** 既定設定で 88 ペアを選び、独立した閉路は 11 個でした。TYK2 と p38 はそれぞれ連結です。HIF2α は 3 成分に分かれたままです。
- **エンジン。** 予備ペアによる補充を含めて、OpenFE は 88 ペア、cuFEP は 85 ペアを準備しました。346 系をすべて構築し、両端 692 点のエネルギーがすべて有限で、代表 10 ペアで短い CPU の MD を実行しました。準備後のネットワークの成分数は、TYK2、p38、HIF2α の順に OpenFE で 1、2、3、cuFEP で 1、2、15 です。
- **テスト。** CI は RDKit の立体認識の両モードで CPU テストを実行します。

次の項目は未検証、または失敗が分かっています。

- 独立した系列での結合ポーズの検証は行っておらず、ΔΔG の精度は未評価です。本計算はテストの対象外です。
- RTX PRO 6000 Blackwell と nvMolKit 0.8.0 の組み合わせでは、3 系列で GPU の候補が 1 件も採用されませんでした。GPU バッチは時間切れになるか、CUDA のエラーで終了しました。FastMapper は CPU で完了し、同じ 88 ペアを選びました。この構成では `--backend cpu` を使用してください。原因は不明です。
- HIF2α の 1 分子で AM1-BCC の電荷割り当てが失敗する場合があり、準備されるペアが変わります。p38 の 1 分子では実行間で部分電荷が最大 0.0591 e 変わりました。本計算の前に保存された電荷を比較してください。

FastMapper は同じ結合様式を共有する類縁体系列を想定しています。次の制限に留意してください。

- 受容体は静的で、その反発は簡略化して扱います。結晶水の寄与、タンパク質の再配置、金属配位はモデル化しません。
- スコアはペア選択用の経験則です。厳密な最大共通部分構造、正しい結合ポーズ、最小の自由エネルギー誤差を保証しません。
- 正味電荷が異なるリガンド間の変換は計画しません。cuFEP の準備は中性のリガンドのみ対応します。
- 試運転は実行経路と初期状態の検査です。ΔΔG の評価には十分なサンプリング、収束・重なりの検査、独立した実測値との比較が必要です。
- 仮想中間体は未測定の分子です。使用前にプロトン化状態、結合様式、安定性を確認してください。

## インストール

Python 3.11 以上が必要です。CPU 版は macOS の Apple Silicon でも動作します。このリポジトリのクローンからインストールします。Python 3.12 と [uv](https://docs.astral.sh/uv/) を使った例です。

```bash
git clone https://github.com/ytworks/FastMapper.git
cd FastMapper
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[dev]'
```

実行環境を作成済みなら `python -m pip install .` でも導入できます。依存ライブラリは RDKit、NumPy、SciPy、NetworkX です。

任意の機能は別途導入します。エンジンにはそれぞれ専用の環境が必要です。手順は各ガイドを参照してください。

| 機能 | 要件 | ガイド |
|---|---|---|
| GPU による探索 | Linux x86_64、Compute Capability 7.0 以上の NVIDIA GPU、CUDA 12.6 以降に対応するドライバー、nvMolKit 0.8.0 | [docs/gpu.md](docs/gpu.md) |
| OpenFE | OpenFE 1.13.0（この版のみ）、OpenMM、PDBFixer、AmberTools | [docs/openfe.md](docs/openfe.md) |
| cuFEP | cuFEP の RBFE 環境と OpenMM、OpenFF Toolkit、PDBFixer、AmberTools、Kartograf、LOMAP | [docs/cufep.md](docs/cufep.md) |

### Docker

公式イメージの [Dockerfile](docker/Dockerfile) をこのリポジトリに置いています。ビルド済みのイメージは公開していません。

`fastmapper:cufep` は cuFEP のイメージの上に作るため、先に cuFEP のイメージをビルドします。FastMapper の検査は cuFEP のリビジョン [9a7fbe9](https://github.com/ytworks/cuFEP/tree/9a7fbe9896a4dcee34b9a0a01d0c9c5dc7a8f7ba) で行いました。このリビジョンのイメージはパッケージをロックから導入します。このリポジトリの外でビルドしてください。ビルドの選択肢と、ビルド時に取得する NVIDIA のランタイムについては [cuFEP の README](https://github.com/ytworks/cuFEP#installation) を参照してください。cuFEP を使わない場合、この手順は不要です。

```bash
git clone https://github.com/ytworks/cuFEP.git
git -C cuFEP checkout 9a7fbe9896a4dcee34b9a0a01d0c9c5dc7a8f7ba
docker build -f cuFEP/docker/Dockerfile -t cufep:9a7fbe9 cuFEP
```

続けて、このリポジトリの直下で FastMapper のイメージをビルドします。

```bash
docker build -f docker/Dockerfile -t fastmapper:cpu .
docker build -f docker/Dockerfile --target openfe -t fastmapper:openfe .
docker build -f docker/Dockerfile --target cufep \
  --build-arg CUFEP_IMAGE=cufep:9a7fbe9 -t fastmapper:cufep .
```

| イメージ | 内容 | プラットフォーム |
|---|---|---|
| `fastmapper:cpu` | CPU でのポーズ生成と計画に使う FastMapper。約 0.6 GB | linux/amd64、linux/arm64 |
| `fastmapper:openfe` | OpenFE 1.13.0 の環境に入れた FastMapper。OpenFE の準備と本計算に使います。約 7.6 GB | linux/amd64 |
| `fastmapper:cufep` | `CUFEP_IMAGE` で指定した cuFEP のイメージに FastMapper を重ねたもの | linux/amd64 |

`fastmapper:cpu` と `fastmapper:openfe` のパッケージは、チェックサム付きのロックで固定しています。`fastmapper:cufep` のパッケージは土台の cuFEP イメージのものです。`CUFEP_IMAGE` に別のイメージを指定した場合、パッケージの版と固定の範囲はそのイメージに従い、FastMapper の検査の対象外になります。相対結合自由エネルギー用のパッケージがないイメージではビルドが停止します。`fastmapper:openfe` のビルドは amd64 以外のアーキテクチャで停止します。ARM では `--platform linux/amd64` を付けるとエミュレーションでビルドと実行ができますが、動作は未確認です。nvMolKit による GPU 探索はイメージに含みません。

イメージにエントリーポイントはありません。この README のコマンドを `docker run` の後ろにそのまま書けます。次の関数は現在のフォルダを `/work` にマウントし、呼び出したユーザーで実行します。結果はそのユーザーの所有になります。

```bash
fm() { docker run --rm --init -u "$(id -u):$(id -g)" -v "$PWD":/work fastmapper:cpu "$@"; }
fm fastmapper --csv ligands.csv --reference reference.sdf --pdb protein.pdb \
  --out results/run01 --backend cpu --workers 4
```

- 入力はマウントしたフォルダの中に置き、`--out` にはその下の新しいフォルダを指定します。マウントしたフォルダ自体は出力先にできません。
- 終了コード 0、3、2 はそのまま返ります。Docker 自体の失敗は 125 から 127 です。
- 自分のユーザーでデーモンを動かす [rootless Docker](https://docs.docker.com/engine/security/rootless/) では、`-u "$(id -u):$(id -g)"` を `-u 0:0` に置き換えます。この場合、コンテナ内のユーザー 0 がホストの自分のユーザーに対応し、他のユーザーでは自分のフォルダに書き込めません。各エンジンのガイドにある関数でも同じです。
- エンジンの準備では、`--engine openfe` に `fastmapper:openfe`、`--engine cufep` に `fastmapper:cufep` を使います。コマンドは [OpenFE](docs/openfe.md) と [cuFEP](docs/cufep.md) のガイドにあります。cuFEP ではバックエンドが準備のときに決まるため、GPU を渡す場面をガイドに示しています。

## クイックスタート

手元の入力では次のように実行します。出力先は新規または空のディレクトリにします。

```bash
fastmapper --csv ligands.csv --reference reference.sdf --pdb protein.pdb \
  --out results/run01 --backend cpu --workers 4
```

手元に入力がない場合は、リポジトリ直下で次のコマンドを実行します。OpenFF の 3 系列を固定リビジョンから取得し、13 分子の TYK2 を計画します。データの利用条件は[配布元](https://github.com/openforcefield/protein-ligand-benchmark)で確認してください。

```bash
python benchmarks/openff.py prepare results/quickstart
d=results/quickstart/tyk2
fastmapper --csv "$d/ligands.csv" --reference "$d/reference.sdf" --pdb "$d/protein.pdb" \
  --out "$d/run01" --workers 4
```

終了コード 0 で終了し、次のような要約行を表示します。時間は計算機によって変わります。

```text
13/13 poses, 15 pairs, 1 component(s), 3.55 s -> results/quickstart/tyk2/run01
```

続いて出力先の `report.json` を開き、`connected`、`components`、`isolates` を確認します。選んだペアは `pairs.csv` にあります。オプションの一覧は `fastmapper --help` で表示できます。以降はリファレンスです。

## 入力の要件

### リガンド CSV

CSV は UTF-8 です。1 列目が一意な ID、2 列目が SMILES で、3 列目以降は無視します。ヘッダー行は省略できます。先頭行をヘッダーとみなすのは、2 列目が `SMILES`、`canonical_smiles`、`isomeric_smiles` のいずれか（大文字・小文字は区別しません）の場合だけです。それ以外のヘッダーはリガンドとして読み込まれ、不正な SMILES として実行が止まります。

```csv
ID,SMILES
L01,NC(=O)c1ccccc1
L02,NC(=O)c1ccc(F)cc1
L03,NC(=O)c1ccc(Cl)cc1
```

- 参照分子も CSV に含めます。
- 各行は重原子が 3 個以上ある単一成分の閉殻分子にします。異なる構造が 2 件以上必要です。
- 同一構造の行は先頭の ID にまとめ、ほかの ID を `report.json` の `aliases` に記録します。
- 入力の原子マップ番号は取り除きます。荷電水素と架橋水素は未対応です。

### 参照 SDF

- SDF には受容体の座標系の 3D 分子を 1 つ入れます。FastMapper は分子構造から CSV の行を照合します。ID も検証する場合は `--reference-id L01` を追加します。
- 参照の重原子座標は固定されます。CSV の立体指定が省略されている場合には参照 SDF の指定を使用できます。CSV の明示指定と矛盾する参照は受け付けません。
- 参照にある水素の座標と同位体、N–H イミンの立体を保持します。不足する水素には 3D 座標を生成します。全分子で重原子の後に水素を並べます。
- 参照 SDF で `either` と記録された二重結合は、元の 3D 座標で両端の置換基の向きが明確な場合に限り立体を復元します。補完した水素からは推定しません。復元時は標準エラーと `report.json` の各リガンドの `stereo_from_3d` に該当結合を示します。意図的に未指定とした場合もあるので、計算前に確認してください。

### 立体化学とプロトン化

- プロトン化状態、互変異性体、立体化学は入力で確定してください。未指定の立体中心や二重結合を含むリガンドは、既定ではどのペアにも採用しません。
- `--allow-undefined-stereo` は確認用の暫定配置を許可します。選ばれた立体異性体を必ず見直してください。FEP の準備では該当するリガンドを含むペアだけを棄却し、ほかのペアの検査を続けます。
- プロトン化第三級アミンの窒素やアミジンの C=N も立体指定が必要な場合があります。未指定箇所は標準エラーと `report.json` の `undefined_stereo_sites` に表示します。添字は各リガンドの出力用原子順で 0 始まりです。たとえば `C[N@H+](CC)CCc1ccccc1`、`[H]/N=C(/N)c1ccccc1` のように目的の立体を指定します。環状アミンでは環上の炭素も確認してください。
- H と D の違いで E/Z が決まる末端アルケンでは、RDKit の立体認識モードによって指定が失われる場合があります。CSV の結合方向が残っているのにこの E/Z を認識できない場合は、異性体を統合せず入力エラーにします。

### 受容体 PDB

- ポーズ評価では最初のモデルを使い、水、水素、占有率 0 の原子を除きます。代替位置は原子ごとに占有率の高いものを残します。
- 重原子が同一元素の参照原子から 0.5 Å 未満にあり、その一致が両側の 75% 以上に及ぶ HETATM 残基は、共結晶リガンドとみなして除外します。その他の補因子・金属は残ります。
- 参照から 8 Å 以内に受容体の重原子がない場合は、座標系の確認を求めて停止します。
- 代替位置の選択後に残る占有率 0 の受容体原子は `common/protein.pdb` に保持します。警告が出たら `common/manifest.json` の `protein.zero_occupancy_atoms` と元の座標を確認してください。負の占有率は入力エラーです。
- 未対応の金属・補因子がある場合は、占有率にかかわらずエンジンの準備を停止します。
- 準備用の PDB には `SEQRES` と鎖境界を残します。配列との照合で鎖内部の欠損残基が見つかった場合、両エンジンの準備を停止します。同一鎖の隣接する主鎖原子の距離が上限を超えた場合も停止します。上限は C–N が 1.6 Å、C または N が欠けているときは Cα–Cα が 4.2 Å です。配列がない場合は警告して幾何検査を続けます。各エンジンの `report.json` の `receptor.warnings` を確認してください。

## 出力と終了コード

`fastmapper` の終了コードは、全体が連結なら **0**、部分ネットワークを書き出した場合は **3**、入力・実行エラーは **2** です。

| ファイル | 内容 |
|---|---|
| `pairs.csv` | 選んだペア、品質スコア、対応重原子数、変化数、RMSD、SDF と JSON の相対パス |
| `pairs/00001.sdf` | 全原子の 3D ポーズ。1 レコード目が A、2 レコード目が B |
| `pairs/00001.json` | `atom_pairs` は上記 SDF の **0 始まり** の [A 原子インデックス, B 原子インデックス]。重原子のみと全原子について、対応と未対応を記録 |
| `poses.sdf` | 作成できた全ポーズ。ペアに使われないものも含むため `Eligible` を確認 |
| `candidates.csv` | 評価した変換候補、再探索・時間切れ、判定理由。配置専用の参照比較は含まない |
| `intermediates.csv` | 採用した中間体の ID、SMILES、親ペアの一覧 |
| [`common/`](docs/format.md) | 準備用の受容体 PDB、適格なリガンドの全原子 SDF、変換・予備ペア・ID 対応を含む manifest |
| `network.graphml` | リガンド ID、電荷、辺の品質とペア番号を含む無向グラフ |
| `report.json` | 実行設定、時間、リガンドごとの状態、連結成分、孤立点、橋、閉路ごとの原子対応検査 |

スキーマ 2 では `atom_pairs` と `unmapped_a/b` が重原子、`all_atom_pairs` と `all_unmapped_a/b` が全原子を過不足なく分割します。添字はどちらも出力 SDF の 0 始まりです。A 側の未対応原子は消失し、B 側は生成されます。RDKit では `Chem.SDMolSupplier(path, removeHs=False)` で SDF を読み込みます。FastMapper は先に重原子の対応を決めます。次に、対応する親原子に結合した同位体の等しい水素を局所距離で割り当てます。拘束結合の処理で実効対応が変化する場合はエンジンごとに記録します。`common/` の内容は[データ形式のガイド](docs/format.md)にあります。

出力先には新規または空のディレクトリを指定します。カレントディレクトリ、末尾がシンボリックリンクのパス、マウントポイント自体は受け付けません。共有ボリュームではマウントポイントの下の新規フォルダを使ってください。新規のディレクトリには umask を適用します。既存のディレクトリは権限とグループを引き継ぎます。結果は全体をまとめて公開するため、失敗した実行が部分的な出力を残すことはありません。

まず `report.json` の `connected`、`components`、`isolates` を確認します。**別の成分に属する化合物どうしの相対値は、このネットワークだけでは比較できません。** `bridges` のペアには代替経路がありません。`cycle_checks` は閉路を一周できた原子数と、出発時と異なる原子に戻った対応を記録します。対称原子に注意しながら、対応の不一致がある閉路や保持原子がゼロの閉路を点検してください。

## 探索と採用条件

1. 同一形式電荷の中で、Morgan 指紋（半径 2、2,048 ビット、立体情報あり）の Tanimoto 類似度が高い `--neighbors 8` 件をリガンドごとに求め、その和集合を使います。参照との配置用比較は別途追加します。指紋は全組合せを順次比較します。全ペアの MCS は計算しません。`--tree-only` を指定しない場合、適格な候補が予算より少なければ、リガンドごとの近傍を 2 件増やしてもう一度追加します。
2. 電荷の群ごとに、またその中の同じ Murcko 骨格の群ごとに、3 分子以上の集合に対して共通骨格を一度だけ抽出します。CPU 版は共有できる最大の骨格を [RDKit FMCS の InitialSeed](https://www.rdkit.org/docs/source/rdkit.Chem.rdFMCS.html) に渡します。ペアごとの結果は実行中に再利用します。
3. 環系を保って対応できる重原子数の上限を、元素、電荷、芳香族性、同位体、環所属から見積もります。初期骨格付きの結果が上限の 72% 未満の場合、初期骨格から伸びず上限より 4 原子以上少ない場合、時間切れの場合、立体制約を満たせない場合に再探索します。立体の衝突、同位体の不一致、環系の切断がある対応からは該当部分を除き、残る連結部分を再検査します。`any_timeout` は過程全体、`timeout` は採用した探索の時間切れです。`--timeout 1` は各探索の秒数です。時間切れになった CPU の部分解は、検証を通れば減点して候補に残します。
4. 同じ親原子上の等価な末端をまとめ、リガンドごとに最大 24 方向を列挙します。1 回のポーズ生成では `--conformers` の配座をこれらの方向に配分するため、埋め込む方向はその件数までです。ポーズはリガンドごとに最大 4 方向を保持し、近傍との重なりを比較してから 1 方向を確定します。四面体の隣接順序、二重結合の配置、元素、電荷、同位体、結合次数、環を照合します。配置には、縮合環や置換の条件を緩めた骨格や、リンカーの先の芳香環の拘束を使う場合があります。その場合も、変換には独立して検証した連結骨格だけを使います。
5. 参照座標で ETKDGv3 を拘束します。失敗時は自由配座を整列します。既定は `--conformers 8 --seed 42` です。固定受容体との近距離反発と共通原子の位置拘束を加え、MMFF94s、パラメータがない場合は UFF で最小化します。明示された立体を再検査します。衝突数、収束、同一リガンド内のエネルギーと接触を評価します。配置に失敗したリガンドは、配置済みの近傍に対しても試します。
6. 対応原子の距離は受容体の座標系で直接測ります。候補は重原子数の変化、重なり、類似度、衝突などで採点します。分断部では成分ごとに上位 2、4、8 件と段階的に候補を追加します（`--rounds 3`）。最大重み全域森を選びます。残りの予算は、質が高く、閉路でまだカバーされていない経路を多く含む辺に使います。

| 採用条件 | 既定値 |
|---|---|
| 同一の正味電荷、環結合を切らない、最小化が収束 | 必須 |
| 共通重原子数 `--min-core` | 5 以上 |
| 大きい側に対する共通重原子率 `--min-fraction` | 0.55 以上 |
| 両側の未対応重原子数の合計 `--max-changes` | 12 以下 |
| 対応重原子の `--max-rmsd` と `--max-distance` | 1.2 Å、2.5 Å 以下 |
| 受容体との重原子距離が vdW 半径和の 70% 未満の組 `--max-clashes` | 0 組 |

分断が残った場合は `candidates.csv` の `reason` を確認します。`poor_3d_overlap` が多ければ参照ポーズと配座数を見直してください。`small_core` や `too_many_changes` が多ければ、同系列の近い類縁体や実在する中間化合物の追加を検討してください。`partial_ring_system` は縮合環などの環系の一部だけを変換する候補です。異なる電荷をまたぐ変換は行いません。

### 中間体とペア予算

- `--intermediates off` は入力分子だけを使います。`bridge` は分断の解消に絞ります。既定の `auto` は難しい直接変換の置換も行います。`--tree-only` の指定時と、予算が最小ペア数に等しい場合は中間体を探索しません。
- 成分あたり最大 8 親ペアを分断部分から選びます。親ペアごとに最大 16 候補を、[IMERGE-FEP](https://pmc.ncbi.nlm.nih.gov/articles/PMC11891892/) の R 基組み替えと [PairMap](https://pmc.ncbi.nlm.nih.gov/articles/PMC11776053/) の置換基縮小を参考に生成します。環は一体で扱い、H・メチルによる末端処理も試します。
- 電荷、原子価、立体を確認し、重複を除去します。環を維持できる対応数の上限で候補を枝刈りします。その後、入力分子と同じポーズ・MCS 検査を適用します。1 個の中間体で解決できない区間でのみ 2 個を試します。`--max-intermediates-per-path 1` で 1 個に限定できます。
- 中間体 1 個で 2 群を結ぶと 2 ペア、3 群を結ぶと 3 ペアが必要です。既存の直接変換の置換では中間体 1 個につき 1 ペア増えます。`--budget` と既定の上限を守り、経路が完成しない中間体は出力しません。
- 既定では品質が `--hard-quality 0.45` 未満の直接変換を対象に、代替経路の最低スコアが直接変換より中間体 1 個あたり `--min-improvement 0.10` 以上改善した場合に置換します。スコアと閾値は経験則です。
- `report.json` の `intermediates` に生成・棄却数、経路、置換前後の品質が入ります。中間体は未測定の仮想分子です。特に窒素の脱アシル化などでは、中性のグラフが生成されることがあります。標的条件でのプロトン化状態、結合様式、安定性を確認してください。

## コマンドラインオプション

### fastmapper

`python -m fastmapper` は `fastmapper` と同じです。

| オプション | 既定値 | 意味 |
|---|---|---|
| `--csv` | 必須 | 先頭 2 列が ID と SMILES の UTF-8 CSV |
| `--reference` | 必須 | 受容体の座標系の 3D SDF 1 分子 |
| `--reference-id` | なし | 参照がこの CSV の ID と一致することも検証 |
| `--pdb` | 必須 | 受容体 PDB |
| `--out` | 必須 | 新規または空の出力ディレクトリ |
| `--backend` | `cpu` | MCS のバックエンド。`cpu` または `gpu` |
| `--workers` | 4 | CPU のワーカースレッド数 |
| `--timeout` | 1 | MCS 探索 1 回あたりの秒数 |
| `--gpu-batch-timeout` | 60 | CPU に切り替えるまでの GPU バッチ 1 回あたりの実時間（秒） |
| `--neighbors` | 8 | リガンドごとの同一電荷の初期近傍数 |
| `--rounds` | 3 | ポーズの回復と成分の接続を試みる回数 |
| `--conformers` | 8 | ポーズ生成 1 回あたりの配座数 |
| `--seed` | 42 | RDKit の乱数シードの基準値 |
| `--budget` | N−C とその 25% | 変換数の上限。`--tree-only` とは併用不可 |
| `--tree-only` | オフ | 全域森のみ。閉路と中間体は使わない |
| `--min-core` | 5 | 共通重原子数の下限 |
| `--min-fraction` | 0.55 | 大きい側のリガンドに対する対応率の下限 |
| `--max-changes` | 12 | 未対応重原子数の合計の上限 |
| `--max-rmsd` | 1.2 | 対応重原子の RMSD の上限（Å） |
| `--max-distance` | 2.5 | 対応原子間の距離の上限（Å） |
| `--max-clashes` | 0 | 受容体との重大な重なりの数の上限 |
| `--allow-undefined-stereo` | オフ | 暫定の立体異性体をネットワークに含める |
| `--intermediates` | `auto` | `off`、`bridge` または `auto` |
| `--max-intermediates-per-path` | 2 | 1 経路上の中間体数。1 または 2 |
| `--hard-quality` | 0.45 | 品質がこの値未満の直接変換を置換の対象にする |
| `--min-improvement` | 0.10 | 中間体 1 個あたりに必要な経路の最低スコアの改善量 |
| `--version` | | 版を表示して終了 |

Python では `fastmapper.planner.Settings` が、ハイフンを下線に置き換えた同名の項目を持ちます。`--workers` の既定値はコマンドラインでは 4、`Settings.workers` では 1 です。`Settings` が受け付ける上限はワーカー 1,024、配座 10,000、ラウンド 30 です。

### fastmapper-fep prepare

| オプション | 既定値 | 意味 |
|---|---|---|
| `--input` | 必須 | `fastmapper` の出力ディレクトリ |
| `--engine` | `both` | `both`、`openfe` または `cufep`。`both` は OpenFE、cuFEP の順に準備 |
| `--platform` | `cuda` | 本計算用ファイルの OpenMM 実行先。`cuda` または `cpu`。検査と試運転は常に CPU で実行 |
| `--preflight` | `all` | 実行する検査。現在の選択肢は `all` のみ |
| `--smoke-test` | `representative` | `representative` は代表ペアで短い MD を実行。`none` は MD を省略 |

| 環境変数 | 効果 |
|---|---|
| `FASTMAPPER_OPENFE_PYTHON` | OpenFE 環境の Python の絶対パス。OpenFE の準備をその Python で実行 |
| `FASTMAPPER_CUFEP_PYTHON` | cuFEP 環境について同様 |
| `RDK_USE_LEGACY_STEREO_PERCEPTION` | RDKit が読む設定。後述のとおり、エンジンの準備では `1` を指定 |

## FEP の準備と実行

[OpenFE 環境](docs/openfe.md)と [cuFEP 環境](docs/cufep.md)にそれぞれ FastMapper をインストールします。単一環境では該当する `--engine openfe` または `--engine cufep` を使います。1 つのコマンドで両方を準備する場合は、別環境の Python の絶対パスを `FASTMAPPER_OPENFE_PYTHON` と `FASTMAPPER_CUFEP_PYTHON` に指定します。

各環境には AmberTools の `sqm` と `antechamber`、エンジンのコマンド（`openfe` または `cufep`）、Python パッケージの `openmm`、`openff.toolkit`、`pdbfixer` が必要です。cuFEP には `kartograf` と `lomap` も必要です。OpenFE は 1.13.0 を使用してください。ハイブリッド系の検査がこの版の返すデータに依存するため、ほかの版では停止します。

```bash
RDK_USE_LEGACY_STEREO_PERCEPTION=1 fastmapper-fep prepare --input results/run01 --engine both \
  --preflight all --smoke-test representative
```

上の立体認識設定はエンジンの準備用です。検証した組み合わせ（OpenFF Toolkit 0.19.1 と RDKit 2025.09.6）では、OpenFF が非レガシーモードの `STEREOCIS` と `STEREOTRANS` を読み込めず、E/Z 指定を含むペアが両エンジンで失敗する場合があります。[変換時の検証結果](benchmarks/README.md#エンジンへの立体情報の受け渡し)を参照してください。

本計算用ファイルの OpenMM 実行先は既定で `--platform cuda` です。本計算も CPU で行う場合は、準備コマンドに `--platform cpu` を追加してください。このオプションはポーズ生成時の `--backend` とは独立です。検査と短時間の MD はどちらの指定でも CPU で実行します。

1. `common/manifest.json` と入力ファイルを照合します。`L00001` のようなエンジン用の安全な別名と元の ID の対応は `ligands` にあります。受容体から共結晶リガンドと水を外し、タンパク質の水素を保持します。未対応の補因子や金属がある場合は準備を停止します。
2. 各エンジンで受容体と電荷を準備し、複合体と溶液中の両脚を構築します。力場の設定は ff14SB、OpenFF Sage 2.2.1、AM1-BCC、TIP3P、298.15 K、1 bar、塩濃度 0.15 M です。部分電荷はエンジンごとに `common/charges/` に保存します。
3. OpenFE には原子対応を直接渡します。cuFEP は中性のリガンドのみ対応します。cuFEP は重原子の対応を内部で計算するため、その対応が FastMapper と完全に一致するペアだけを採用します。両脚の実効対応、電荷の和、λ 両端のエネルギーを検査します。選択したペアが失敗した場合は、接続を回復するものを優先して予備ペアで補います。ペアが片側にしか残らない中間体は除外します。
4. 既定では、最終的に採用された通常のペアと中間体を含むペアからそれぞれ 1 件を選びます。両脚の両端を最小化してから CPU で 10 ステップずつ実行します。中間体の経路の除外で代表ペアが失われた場合は、残りのペアから選び直します。`--smoke-test none` で短時間の MD を省けます。全ペアの系の構築と端点の検査は実行します。
5. 各エンジンの `report.json` の `prepared`、`failed`、`pruned`、`components`、`smoke_tested` を確認します。

`fastmapper-fep` の終了コードは、審査した全ペアが準備でき、準備後のネットワークが 1 成分で、計画時に除外された入力リガンドがない場合に 0 です。ネットワークが分断した場合、予備ペアで補えた場合も含めて棄却されたペアがある場合、計画時に除外された入力がある場合は 3 です。設定・実行エラーは 2 です。`--engine both` では、どちらかのエンジンが 2 を返せば 2、そうでなければどちらかが 3 を返せば 3 です。化学的な理由などで全ペアが棄却された場合の終了コードは 3 で、エンジンのフォルダには診断レポートだけが残ります。

本計算は自動では開始しません。検査結果と計算資源を確認してから、対象のエンジンの環境で `results/run01/openfe/run.sh` または `results/run01/cufep/run.sh` を実行し、終了後に対応する `analyze.sh` を使います。採用されるペアはエンジンによって異なる場合があります。結果の比較は同じ系と同じ連結成分の中で行ってください。

### 準備の再実行と復旧

- `sqm`、`antechamber`、エンジンのコマンド、必要なライブラリは作業の開始前に確認します。不足を直した後、失敗したエンジンだけを `--engine` で指定して再実行できます。
- エンジンごとに OS のファイルロックを使い、プロセスの終了でロックは解除されます。残っている `.openfe.lock` や `.cufep.lock` は削除せずに再実行できます。
- ジョブと電荷を含むエンジンのフォルダを先に確定します。`common/charges/<engine>.json` はその後に作成します。ハードリンクを作れない場合は排他的にコピーし、内容を照合します。
- 共有電荷ファイルの作成前に中断された場合は、同じ入力と同じオプションでそのエンジンの準備を再実行します。FastMapper は計画、ジョブの入力、電荷のハッシュを検査し、欠けたファイルだけを復旧します。既存の共有ファイルは上書きしません。コピー中の強制終了で不完全な共有ファイルが残った場合は、エンジンのフォルダの `charges.json` と照合し、不完全なファイルを別の場所に退避してから再実行してください。
- 既存のエンジンのフォルダは作り直しません。診断レポートだけのフォルダも同様です。準備をやり直す場合は、新規のディレクトリに計画し直してください。

## GPU バックエンド

`--backend gpu` は選んだペアを nvMolKit にまとめて渡します。化学的な制約と原子対応は CPU で確認し、未完了・不適合の候補は RDKit で探索します。導入は [GPU 版の導入手順](docs/gpu.md)に従ってください。

- GPU を起動できない場合は終了コード 2 で終了します。
- 起動後にワーカーが異常終了した場合や、バッチの実時間が `--gpu-batch-timeout` を超えた場合は、警告して完了済みの結果を保ち、残りを CPU で探索します。
- 切り替えの理由と件数は `report.json` の `stats` に残ります。GPU の候補を採用した件数は `stats.gpu_checked` で確認してください。
- GPU の候補が採用されなかった構成は[検証状況と制限](#検証状況と制限)を参照してください。

## 開発

変更を送る前に、リポジトリ直下で次の検査を実行します。

```bash
python scripts/check_progress_size.py
ruff check src tests benchmarks scripts
ruff format --check src tests benchmarks scripts
python -m pytest -q -rs
RDK_USE_LEGACY_STEREO_PERCEPTION=0 python -m pytest -q -rs
```

現在の進捗と未検証項目は [PROGRESS.md](PROGRESS.md)、開発ガイドは [CLAUDE.md](CLAUDE.md) にあります。Codex は [AGENTS.md](AGENTS.md) を入口にして、Claude Code と同じ[原子対応・ポーズ・ペア選択のルール](.claude/rules/rbfe-invariants.md)を使います。[テスト手順](.claude/rules/execution.md)と[実装計画の書式](docs/plans/README.md)も参照してください。この文書と [README.md](README.md) は同時に更新します。内容が異なる場合は英語版を正とします。

## 問い合わせ

不具合の報告と質問は [GitHub Issues](https://github.com/ytworks/FastMapper/issues) にお寄せください。FastMapper の版、実行したコマンド、`report.json`、問題を再現する小さな例を添えてください。機密の構造は投稿しないでください。同じ挙動を示す共有可能な類縁体で十分です。

## 関連ソフトウェアと参考文献

- [RDKit](https://www.rdkit.org/): FMCS 探索を含むケモインフォマティクス。
- [nvMolKit](https://github.com/NVIDIA-BioNeMo/nvMolKit): 任意の GPU 探索。
- [OpenFE](https://docs.openfree.energy/) と [cuFEP](https://github.com/ytworks/cuFEP): シミュレーションエンジン。
- [OpenFF Protein-Ligand Benchmark](https://github.com/openforcefield/protein-ligand-benchmark): 開発に使用した系列。
- [IMERGE-FEP](https://pmc.ncbi.nlm.nih.gov/articles/PMC11891892/) と [PairMap](https://pmc.ncbi.nlm.nih.gov/articles/PMC11776053/): 中間体生成の考え方。

## ライセンス

FastMapper は [Apache License 2.0](LICENSE) で公開しています。
