# 西大井で測る、車線の中心からの横ずれ (2026-12-07)

KeiPilot Mc v0.13.0 は、白線のない一方通行を、対面通行の道の左半分として走ります。その計測と、同じ計測を別の機械でやり直す手順です。道具は `tools/lat_offset.py` です。町は [nishioi-town.md](nishioi-town.md) の西大井です。

## 何を測るか

- 自車が、走っている車線の中心から横にどれだけずれているか (`KeiEnv.lat`、+ が左) を、1 歩 (0.1 秒) ごとに記録します。
- それを道路の種類 (一方通行かどうか、種類、路面の幅) ごとに平均します。
- 数えるのは、道路の車線の上で、車線の両端から 12 m 以上離れ、2 m/s (時速 7.2 km) 以上で走っている歩だけです。交差点の曲がりと、止まっているところを除くためです。
- 一方通行の車線は、道路の中心線の上にあります。幅 4.5 m の一方通行を対面通行の左半分として走ると、ずれは +1.125 m になります。

## 測り方

```bash
gh release download v0.13.0 -R southern-star/keisim -p keipilot_mc.pt -D runs   # まだなければ
A="--agent model --ckpt runs/keipilot_mc.pt --brake_hold --red_hold --yield_hold 4 1 3.5 4 0.5 0.5 10 --start_hold --osm_town osm_nishioi --routes 60 --workers 6"
uv run python tools/lat_offset.py run runs/lat_offset/mc $A                          # 町のまま (生活道路に白い外側線がある)
uv run python tools/lat_offset.py run runs/lat_offset/mc_noedge --res_edge none $A   # 生活道路の外側線を消す
uv run python tools/lat_offset.py report runs/lat_offset/mc runs/lat_offset/mc_noedge --json runs/lat_offset/report.json
```

- `run` は `scripts/evaluate.py` をそのまま動かし、各ワーカーの中で `KeiEnv.step` を包んで横ずれを記録します。出力フォルダ (最初の引数) のあとは `evaluate.py` の引数です。
- 条件: 西大井 (`data/osm/osm_nishioi.json`、リポジトリにあるのでネットワークは要りません)、600 m × 60 ルート (エピソード 100〜159)、KeiSim の描画、Mc の標準の安全層と `--start_hold`。
- 出力は全部、出力フォルダの下です (`eval.json`、`steps/`、`lat/`、`failures/`、`run.json`)。`runs/eval` と `runs/failures` には書きません。`runs/lat_offset/` は git の対象外です。
- `--res_edge none` は、生活道路 (`config.ROAD_KINDS["residential"]`) の外側線を、町を作る前に消します。街路 (`street`) の線は変わりません。
- `report` は、フォルダごとの詳しい数字と、フォルダを横に並べた表を出します。`--json` で数字を保存します。
- **Mac の GPU で走らせるとき**は、出力フォルダのあとに `--device mps` を付けます。`evaluate.py` のモデルは、CUDA がなければ CPU で動くためです (`bench/run_script.py` の `KEI_DEVICE` と同じ仕組みで、`KEI_DEVICE` も読みます)。`--device mps` は、この計測を作った PC (CUDA) では試していません。`--device cpu` は 1 ルートで確かめました。
- かかる時間: RTX 3060 の PC で、60 ルートが 6 ワーカーで約 16 分です。

## 結果 (2026-12-07、RTX 3060 の PC)

重みは `runs/keipilot_mc16/last.pt` (Release v0.13.0 の `keipilot_mc.pt` を書き出す前の、学習時のチェックポイント) です。モデルは CUDA の bf16 で動いています。

| 道路 | 町のまま | 生活道路の外側線なし |
|---|---|---|
| 一方通行の生活道路 4.5 m | +0.13 m (7 本、372 m) | **+1.08 m** (6 本、170 m) |
| 一方通行の街路 4.0 m (縁石と歩道がある) | +0.31 m (3 本、83 m) | +0.29 m (3 本、83 m) |
| 対面通行の生活道路 7.5 m | +0.00 m (76 本、8378 m) | +0.04 m (75 本、6879 m) |
| 対面通行の街路 7.5 m | −0.01 m (53 本、8770 m) | −0.01 m (50 本、8157 m) |
| 完走 (60 ルート中) | 52 | 45 |
| 衝突 (車 / 歩行者) | 6 / 0 | 7 / 4 |

- 外側線のない一方通行では、どの道でも +1.00〜+1.21 m です (20 歩以上走った 5 本)。左半分の中央 (+1.125 m) を走っています。このとき、車 (幅 1.85 m) の左側面から路面の左端までは 0.25 m です。
- 外側線があると、ほぼ中央 (+0.13 m) を走ります。
- 対面通行の道では、線があってもなくても、車線の中央です。
- Mc の学習データには、一方通行の道がありません。グリッドの町と札幌に一方通行はなく、西大井は学習に使っていません。白線のない細い対面通行の道 (路地、6.0 m) はあります。

## ほかの機械の結果と比べるとき

- **同じ重みと同じコードなら、同じ PC では 1 歩ずつ一致します。** main (f7e14d3) のこの道具に 12-07 と同じ重みを入れ、エピソード 100〜105 (町のまま) と 101〜104 (外側線なし) を走らせると、横ずれの記録も `evaluate.py` の歩ごとの記録も 12-07 と全部同じでした。12-07 の計測は、main の cda0ef9 (2026-12-03) のコードで、同じ中身の 2 本のスクリプト (走行の記録と集計) を使って行いました。
- **Release の `keipilot_mc.pt` は半精度** (`scripts/export_weights.py`) なので、学習時のチェックポイントとは丸めの分だけ違います。エピソード 100〜105 では、6 本とも 1〜3 秒目から横ずれが 1 mm 違い、5 本は同じように完走、1 本 (エピソード 100) は完走が「動けず」に変わりました。
- 機械が違うと、モデルの計算の精度も違います (CUDA は bf16、MPS と CPU は fp32)。ルートごとの結果は一致しません。比べるのは、上の表の道路の種類ごとの平均です。
- 上の表を Release の重みで測り直すことは、まだしていません (60 ルート × 2 条件)。
