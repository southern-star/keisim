# Scenic Drives で海岸や峠を走る

[参考映像](https://x.com/mosesbabychrist/status/2131727771646771258)の、岩肌の横を抜けて海が開けるカーブをヒントにした架空の道路です。6コースとも左側通行、片側1車線で、交差点はありません。道路と車線を KeiSim で作り、KeiView でその線形に合わせて斜面・水辺・植生を生成します。

![海岸の断崖を起点から約325 mの位置で俯瞰した画面](scenic_coast.jpg)

## すぐに見る

単体版の `ScenicDrives.html` があれば、WebGL 2 対応のブラウザで直接開けます。道路、描画コード、Three.js が入っているので、サーバーやモデルの準備は不要です。動きを減らす設定の端末では、再生ボタンを押して始めます。

最初は「海岸の断崖」を追走します。右上でコースとカメラを選び、ドラッグで視線を動かせます。上の写真と同じカーブは、俯瞰にして距離表示を **0.31 km** 付近に合わせると見られます。

| 操作 | 動作 |
| --- | --- |
| Space | 再生・一時停止 |
| C | 追走 → 車載 → 俯瞰 → サイド |
| ← / → | 30 m 戻る・進む |
| R | 現在地に最も近い対向車線の位置から逆方向に走る |
| H / F | 操作パネルの表示切り替え・全画面切り替え |
| Esc | 視線を初期位置に戻してパネルを表示 |
| 下部の倍率 / 保存ボタン | 1倍・2倍・0.5倍の切り替え / 選択中の町データを JSON で保存（広い画面のみ） |

再生中の車は、書き出した車線の中心を設定速度でたどります。終点で反対車線に視点が切り替わります。ハンドル操作や KeiPilot の推論による走行はこのプレーヤーには含みません。

| コース | Python・URL 用の名前 | 道路中心線の長さ | 設定速度 |
| --- | --- | ---: | ---: |
| 海岸の断崖 | `coast` | 1,341 m | 45 km/h |
| 針葉樹の森 | `forest` | 1,138 m | 50 km/h |
| 雪の峠 | `alpine` | 1,157 m | 35 km/h |
| 赤い砂漠 | `desert` | 1,315 m | 60 km/h |
| 湖畔の砂利道 | `lake` | 930 m | 35 km/h |
| 夕暮れの岬 | `sunset` | 1,243 m | 50 km/h |

走行区間は各車線の両端に 12 m ずつ余裕を設けます。左右の車線でカーブの内外が変わるため、区間の長さは進行方向によってもわずかに変わります。

## リポジトリから開く

以下のコマンドはすべてリポジトリのルートで実行します。6つの JSON は `web/towns/` に同梱しています。

```sh
npm --prefix web ci
node web/tools/serve.mjs 5174
```

- [自動再生](http://localhost:5174/drive.html) で撮影用のカメラを選べます。[海岸を俯瞰して一時停止](http://localhost:5174/drive.html?town=coast&cam=2&s=325&pause=1) の `s` は車線の始点からの距離をメートルで指定します。
- [通常の KeiView](http://localhost:5174/?town=scenic_coast_v1) の町メニューからも開けます。歩行時の高さは道路上を基準にしており、路外の崖や水面には追従しません。

## KeiSim の車両モデルで走る

`uv sync --frozen` で環境を用意します。次の例は他車・歩行者を止め、内蔵のエキスパートが海岸を走り切れるかを調べます。`scenic_route(town, reverse=True)` で帰りの車線を選べます。

```python
from keisim.config import EnvConfig
from keisim.env import KeiEnv
from keisim.scenic import scenic_route, scenic_town

town = scenic_town("coast")
cfg = EnvConfig()
cfg.traffic.max_vehicles = cfg.traffic.max_peds = 0
cfg.render_rgb = cfg.render_seg = False
env = KeiEnv(cfg)
try:
    env.reset(town_seed=town, route=scenic_route(town), episode_seed=1)
    for _ in range(3000):
        obs, reward, done, info = env.step(env.expert_action())
        if done:
            break
    print(info["status"], env.infractions)
finally:
    env.close()
```

3D 車載画像には Node.js、上記の npm パッケージ、Chrome または Chromium を使います。環境の作成前に `cfg.renderer = "keiview"` を指定します。`reset` の直後に次の2行を入れると、最初のカメラのカラー画像、クラスID、16ビット深度コードが得られます。毎ステップの観測にも画像を入れるときは `cfg.render_rgb = cfg.render_seg = True` にします。

```python
views, depths = env.render_cameras_depth()
(bgr, seg), depth = views[0], depths[0]
```

## カーブと標高を変える

1. [keisim/scenic.py](../keisim/scenic.py) で `DRIVES["coast"]` の `line` を編集します。各点はメートル単位の **(北, 東)** で、北の値を増やす順に並べます。点の間は自然3次スプラインで補間します。通常の KeiSim 座標への変換は `centre_line` が行います。
2. `levels` は **(北, 標高)** です。南から北へ 20 m を超える間隔を取り、坂を緩める区間を確保します。`lane`、`shoulder` はメートル、`speed` は km/h です。
3. 次のコマンドで変更を反映します。引数の `coast` を省くと全コースを書き出します。

```sh
uv run scripts/export_town.py --scenic coast
node web/tools/check.mjs --town scenic_coast_v1
node web/tools/pack_drive.mjs ../ScenicDrives.html
```

Python の KeiView レンダラーは別途 `web/.towns/` に町名でキャッシュします。コースを変更したときは `uv run scripts/export_town.py --scenic coast --out web/.towns` でそちらも更新し、環境を作り直してください。

## 互換性と拡張の範囲

- `scenic_town` と `scenic_route` の戻り値は通常の `Town` と `Route` です。道路、車線、路面標示、ガードレールは KeiSim のデータを使います。
- JSON は `keisim-town` v1 のままです。既存の `lane_graph` に両方向の車線を格納し、任意の `scenic` フィールドに `theme` と `levels` を追加しています。景観や坂を描くにはこの拡張を含む KeiView が必要です。通常の町には `scenic` を追加しません。
- ラベル画像のクラスは通常の町と同じです（`keisim/config.py` の `SEM_NAMES`）。水のクラスはないため、海と遠くの山並みは terrain、ガードレールと視線誘導標は pole にしています。
- ブラウザ版 KeiPilot の周りの車は、道の終わりの手前で止まります。自車のカメラから見えない車はすぐ別の場所へ移り、見えている車は 2 秒止まってから反対車線へ向きを変えます（`web/src/traffic.js` の `END`。カーブの試験コースも同じです）。
- 標高は道路、車両の姿勢、車載カメラに反映します。KeiSim の運動と接触判定は従来の平面上で行います。標準の CPU 描画は平面のままです。雪や砂利による摩擦の変化、勾配による加減速、崖からの落下、路外の木や岩との衝突は扱いません。平地を前提とする ReconView は坂道では無効です。
- 将来ヘアピンや立体交差に対応するには、各道路の始点からの距離に対して標高と横断勾配を定義し、車線に沿って路面の法線を計算する方式が適します。物理側では同じ標高曲線から進行方向の勾配を求め、区間ごとの路面摩擦と合わせて車両モデルに渡せます。

## 検証と動画出力

```sh
uv run python -m pytest -q tests/test_scenic.py
TEST_SCENIC_WEBGL=1 uv run python -m pytest -q tests/test_scenic.py -k keiview
for theme in coast forest alpine desert lake sunset
do
    node web/tools/check.mjs --town "scenic_${theme}_v1" || exit 1
done
```

単体版の作成後、Chrome と FFmpeg があれば 6コースのハイライトを 24 fps で書き出せます。カメラと区間は [render_drive.mjs](../web/tools/render_drive.mjs) の `shots` で指定します。

```sh
node web/tools/render_drive.mjs ../ScenicDrives.html --movie --width=1600 | \
  ffmpeg -f image2pipe -framerate 24 -vcodec mjpeg -i pipe:0 \
  -c:v libx264 -crf 18 -preset fast -pix_fmt yuv420p -movflags +faststart ../ScenicDrives.mp4
```
