# NVIDIA GPU で候補ペアの MCS を探索する

Linux x86_64、Compute Capability 7.0 以上の NVIDIA GPU、CUDA 12.6 以降に対応するドライバーが必要です。Apple Silicon では CPU 版を使用してください。[nvMolKit のインストール手順](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/v0.8.0/docs/index.rst)と[配布対象](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/v0.8.0/pyproject.toml)を参照してください。

以下は CUDA 12.8 対応環境の例です。リポジトリ直下で実行し、`cu128` はドライバーがサポートする PyTorch の CUDA 12 系に合わせます。PyPI の nvMolKit 0.8.0 は RDKit 2026.9.2 に依存するため、CPU 版と環境を分けておくと便利です。

```bash
nvidia-smi
uv venv --python 3.12 .venv-gpu
source .venv-gpu/bin/activate
uv pip install --torch-backend=cu128 '.[gpu]' pytest
python -c 'from fastmapper.gpu import gpu_available; assert gpu_available(), "GPU unavailable"'
python -m pytest -q tests/test_gpu.py::test_gpu_real_device
```

動作確認後、[実行例](../README.md)のバックエンドに `--backend gpu` を指定します。小さな系列では CUDA の初期化やデータ転送が支配的になる場合があります。速度比較には同じ RDKit、入力、乱数シード、CPU 並列度を使い、初回起動と繰り返し実行を分けて測定してください。

## 探索条件と制限

- [nvMolKit 0.8.0 の findMCS](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/v0.8.0/nvmolkit/mcs.py) に選んだペアだけを渡します。ホスト側の呼び出しは最大 4,096 ペア、GPU 内のバッチは 512 ペアです。
- 元素、形式電荷、結合次数、原子と結合の環所属を照合し、連結した共通部分の結合数を最大化します。各ペアの原子・結合対応から候補 SMARTS を作ります。時間切れの部分解は採用しません。
- 初期 SMARTS、完全環・縮合環、キラリティー、二重結合の立体化学、3D 距離の制約はこの GPU API の対象外です。RBFE 用の対応を確定する前に CPU で検証します。
- `require_gpu=True` を指定しています。原子数または結合数が 128 以上、原子の隣接原子数が 8 超、探索キュー超過などではエラーを返します。その場合は `--backend cpu` で実行できます。
