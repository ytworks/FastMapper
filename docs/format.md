# FastMapper 全原子データ形式 v2

*This guide is available in Japanese only. The [English README](../README.md) gives an overview.*

別のエンジンで入力を組み立てる場合、計画ディレクトリの `common/` にある
`manifest.json`、`ligands.sdf`、`protein.pdb` を一緒に扱います。
`fastmapper-fep` は照合用に `pairs/` の SDF と JSON も読みます。
JSON は UTF-8、座標の単位は Å、電荷の単位は素電荷です。

## 受容体とリガンド

`manifest.json` の `schema_version` は整数 2、`index_base` は 0、`units` は
`angstrom` です。`sha256` は各入力ファイル名からファイル全体の SHA-256
ダイジェスト（16進表記）への対応です。組み合わせが違う場合は停止してください。

- `protein.pdb` は参照ポーズと同じ座標系です。最初のモデルから水と共結晶
  リガンドを除去し、占有率で代替位置を選び、既存の水素と配列・鎖境界を残しています。
  `protein` には除去した残基と未対応のヘテロ残基を記録します。占有率が負の原子は入力エラーです。
  代替位置の選択後に残る占有率 0 の原子は、共結晶リガンドの判定には使い、
  ポーズの採点からは除きます。受容体に残したものを `protein.zero_occupancy_atoms` に
  記録します。`input_line` と `segment` は入力 PDB の先頭から 1 始まりで数えた
  行番号と鎖区間番号、`residue` は残基名・鎖 ID・残基番号と挿入コード、
  `atom` は原子名です。警告が出たら、計算前に座標を確認してください。
  占有率が 0 でも、未対応の金属や補因子がある場合はエンジン準備を停止します。欠損の補完、
  タンパク質の水素付加、部分電荷、溶媒、塩、境界条件はエンジン側で設定します。
- `ligands.sdf` は適格なリガンドごとに 1 レコードです。分子名を
  `ligands` のキー（例 `L00001`）として使います。元 ID は各レコードの
  `FastMapper_ID` と `ligands[key].id` にあります。キーの数字は連続とは限りません。
  `ligands[key]` には `smiles`、`formal_charge`、`intermediate`、`undefined_stereo`
  も含みます。未確定の立体は実行前に解消します。
- `excluded_inputs` は不適格で共通 SDF に入らなかった ID の配列です。
  重複構造の別名は計画ディレクトリの `report.json` にあります。

## 変換と原子番号

`edges` が計画した変換です。`alternatives` には同じ基準を通過した入力分子間の
予備候補を記録します。選択済みの `tag` はゼロ埋め文字列で、計画ディレクトリの
`pairs/<tag>.sdf`、`pairs/<tag>.json` と対応します。予備候補の `tag` は
`null` です。大きい `quality` を優先します。`budget` は予備候補への差し替えを
含めた変換総数の上限です。

`a` から `b` の向きは両脚で共通です。ペア SDF の 1 レコード目が A、2 レコード目が B
です。各分子は重原子の直後に水素を並べています。インデックスは各レコードの
先頭原子を 0 とし、溶媒やタンパク質を含む系全体の番号とは区別します。

| フィールド | 意味 |
|---|---|
| `atom_pairs` | 重原子対応の配列。各要素は `[Aの添字, Bの添字]` |
| `unmapped_a`, `unmapped_b` | 対応に含まれない各側の重原子の添字 |
| `all_atom_pairs` | 全重原子対応と、対応する親に結合した同位体の一致する水素の対応 |
| `all_unmapped_a`, `all_unmapped_b` | 対応に含まれない各側の全原子の添字 |

各側で対応と未対応は重複せず、対象の原子をすべて含みます。全原子の表を
読み出す例です。作業ディレクトリは計画ディレクトリです。

```python
import json
from pathlib import Path
from rdkit import Chem

root = Path("common")
plan = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
assert (plan["schema_version"], plan["index_base"], plan["units"]) == (2, 0, "angstrom")
mols = {m.GetProp("_Name"): m for m in
        Chem.SDMolSupplier(str(root / "ligands.sdf"), removeHs=False)}
for edge in plan["edges"]:
    a, b = mols[edge["a"]], mols[edge["b"]]
    pairs = edge["all_atom_pairs"]
    for side, mol in enumerate((a, b)):
        indices = [pair[side] for pair in pairs]
        unmatched = edge["all_unmapped_a" if side == 0 else "all_unmapped_b"]
        assert sorted(indices + unmatched) == list(range(mol.GetNumAtoms()))
    print(edge["tag"], edge["a"], edge["b"], len(pairs))
```

## エンジンへの引き渡し

エンジンが原子を並べ替える場合は SDF との対応を記録し、系の実効対応を元の
添字に戻して検査します。未対応原子は変換で消失または出現する側として扱います。
結合長拘束により水素の対応が外れる場合は、変更とその理由を記録します。

`common/charges/<engine>.json` はエンジン準備後に作成されます。`charges` の
キーは採用分子の別名（昇順）、値は SDF と同順の全原子部分電荷配列です。力場、電荷法と
単位を確認して使用してください。エンジンが採用した辺は各エンジンの
`report.json` の `prepared` にあり、`R` で始まるタグは予備候補です。
`a`、`b` で manifest の変換を特定し、`result.all_atom_pairs` で実効対応を確認できます。
`failed`、`pruned` の辺は本計算から外し、連結成分ごとに結果を解釈します。

0.2.1 以降のエンジン別レポートには、`receptor` に鎖数、配列を確認した鎖数、
未構築の末端残基数と警告が入ります。`smoke_requested` は試運転の指定、
`smoke_tested` は最終採用辺のうち両脚両端で試運転を完了したカテゴリです。
`manifest_sha256` と採用時の `charges_sha256` は共有電荷ファイルの復旧に使います。
全ペア棄却時にはレポートのみを出力します。
