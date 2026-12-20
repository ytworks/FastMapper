# NVIDIA GPU で候補ペアの MCS を探索する

*This guide is available in Japanese only. The [English README](../README.md) gives an overview.*

> **RTX PRO 6000 Blackwell と nvMolKit 0.8.0 では、当面 `--backend cpu` を推奨します。**
> 空き GPU 1 枚で小分子 2 ペアは通過しましたが、OpenFF 3 標的では GPU バッチが
> 3 回ずつすべて時間切れになりました。処理が完了しても、GPU の採用数を
> `report.json` の `stats.gpu_checked` で確認してください。[実測結果](../benchmarks/README.md#gpu-実機検証)

Linux x86_64、Compute Capability 7.0 以上の NVIDIA GPU、CUDA 12.6 以降に対応するドライバーが必要です。Apple Silicon では CPU 版を使用してください。[nvMolKit のインストール手順](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/v0.8.0/docs/index.rst)と[配布対象](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/v0.8.0/pyproject.toml)を参照してください。

以下は CUDA 12.8 対応環境の例です。リポジトリ直下で実行し、`cu128` はドライバーがサポートする PyTorch の CUDA 12 系に合わせます。PyPI の nvMolKit 0.8.0 は RDKit 2026.9.2 に依存するため、CPU 版と環境を分けておくと便利です。

```bash
nvidia-smi
uv venv --python 3.12 .venv-gpu
source .venv-gpu/bin/activate
uv pip install --torch-backend=cu128 -e '.[gpu]' pytest
python -c 'from fastmapper.gpu import gpu_available; assert gpu_available(), "GPU unavailable"'
FASTMAPPER_TEST_GPU=1 python -m pytest -q -rs tests/test_gpu.py::test_gpu_real_device
```

開発時は編集可能インストールを使います。ワーカーは親が読み込んだ FastMapper と同じ場所を優先し、起動時に両者の場所が一致することを確認します。別の環境にある古いコピーを読み込むと起動エラーになります。

通常のテストでは、nvMolKit または PyTorch が未インストールの場合と、対応する CUDA デバイスがない場合に実機テストをスキップします。上記の `FASTMAPPER_TEST_GPU=1` を指定すると、これらの場合も失敗になります。ワーカーの起動失敗やインストール済みライブラリの読み込みエラーは常に失敗です。

実機テストはまず小分子 2 ペアで GPU の探索結果を検査します。次に、過去に停止した 1 ペアをバッチ上限 10 秒で探索し、GPU が完了した場合も CPU で復旧した場合も、最終的な原子対応の候補が CPU 版と一致することを確認します。

動作確認後、[実行例](../README.ja.md)のバックエンドに `--backend gpu` を指定します。小さな系列では CUDA の初期化やデータ転送が支配的になる場合があります。速度比較には同じ RDKit、入力、乱数シード、CPU 並列度を使い、初回起動と繰り返し実行を分けて測定してください。

## 時間制限と障害時の動作

GPU 版では、最初の探索時に専用の子プロセスを起動します。近傍ペアの追加や中間体の探索でも同じプロセスを使い、追加された分子だけを転送します。CPU 版はこのプロセスを起動しません。

| 対象 | 既定値 | 時間切れ・失敗時の動作 |
| --- | --- | --- |
| nvMolKit の読み込みと CUDA デバイス確認 | 60 秒 | 初期化できない場合は終了コード 2。環境を確認するか `--backend cpu` を指定して再実行してください。 |
| GPU への 1 回の要求と結果の受信 | `--gpu-batch-timeout 60` | 子プロセスを停止して警告を出し、未完了のバッチと以降のペアを CPU で探索します。 |
| 1 ペアの MCS 探索 1 回 | `--timeout 1` | GPU の部分解は採用せず、そのペアを CPU で再探索します。ほかのペアでは GPU の利用を続けます。 |

バッチごとの上限は通信と処理を含む経過秒数です。Python では `Settings(backend="gpu", gpu_batch_timeout=60)` で設定できます。最初の呼び出しにかかる CUDA の準備や大きなバッチで時間が不足する場合は、この値を増やしてください。

初期化後に nvMolKit が例外を返した場合やプロセスが異常終了した場合も、バッチの時間切れと同様に処理します。強制停止の対象には、GPU ワーカーと同じプロセスグループで起動した補助プロセスも含めます。受信済みのバッチの候補は保持し、すべて CPU で化学的な妥当性を検査します。実行中に一度 CPU に切り替わると、その計画では GPU を再起動しません。

### 処理結果の確認

`report.json` の `stats` に GPU 版の内訳が残ります。

- `gpu_requested` は重複を除いた探索対象ペア数で、CPU に切り替えた後に追加したペアも含みます。`gpu_checked` は GPU 候補が化学的な検査を通ったペア数、`gpu_fallback_pairs` は CPU 探索が必要になったペア数です。
- `gpu_batch_timeouts`、`gpu_worker_exits`、`gpu_backend_errors` は順にバッチの時間切れ、プロセス異常・通信切断、バックエンドや応答形式のエラーの件数です。障害時には `gpu_fallback_reason` に該当バッチの先頭ペアと理由も記録します。
- `pairs_with_timeout` には時間切れのバッチ内のペアを含めます。CPU 再探索が完了したペアに時間切れのペナルティーは付きません。`adopted_timeouts` は時間切れの部分解を採用した件数です。

## 探索条件と制限

- [nvMolKit 0.8.0 の findMCS](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/v0.8.0/nvmolkit/mcs.py) に選んだペアだけを渡します。ホスト側の呼び出しは最大 4,096 ペア、GPU 内のバッチは 512 ペアです。
- 元素、形式電荷、結合次数、原子と結合の環所属を照合し、連結した共通部分の結合数を最大化します。各ペアの原子・結合対応から候補 SMARTS を作ります。時間切れの部分解は採用しません。
- 初期 SMARTS、完全環・縮合環、キラリティー、二重結合の立体化学、3D 距離の制約はこの GPU API の対象外です。RBFE 用の対応を確定する前に CPU で検証します。
- `require_gpu=True` を指定しています。原子数または結合数が 128 以上、原子の隣接原子数が 8 超、探索キュー超過などで nvMolKit がエラーを返した場合も、初期化後であれば CPU に切り替えます。
- [報告されたペア](https://github.com/ytworks/FastMapper/pull/1#discussion_r4987169738)は
  FastMapper のバッチ上限を 10 秒にした試験で CPU に復帰しました。同じ入力を
  nvMolKit から直接呼び出しても、外部から設定した 9 秒のプロセス上限内に
  完了しませんでした。別途、HIF2α の CLI 実行時には CUDA の不正メモリアクセスが
  発生しました。`gpu_backend_errors` が 1 となり、CPU 復帰後に 40 ペアを出力できました。
