# 実在の都市をKeiSim Nextで再現する手法（RTX 3060版）

新しい都市は、OpenStreetMapの地図だけでも走れる町になります。リポジトリに同梱の札幌の地図で試したところ、町のデータ作りは12秒、画面側の変更は1行でした。KeiPilotは再学習なしで、約1分の走行を11回、計2.7 kmを接触なしで走りました（2026-12-25、Mac mini）。ただし札幌は有利な条件です。隣り合う北・東・南の3区画を、KeiPilotの学習に使っています。初めての都市では、接触や停止が増えるかもしれません。

街並みを実物に近づけるには、3D都市モデルか車載動画を足します。元になる実装は[KeiSim Next](../web/next/README.md)で、[公開中の画面](https://southern-star.github.io/keisim/next/)から銀座や大森駅前を見られます。

まだ試していないことは、[最後の節](#まだ確かめていないこと)にまとめています。

## RTX 3060でできること

町作りにGPUは要りません。GPUを使うのは、画面の描画、KeiPilotの推論、必要な場合の追加学習です。

| 作業 | GPU | RTX 3060での数字 |
| --- | --- | --- |
| 地図から町のデータを作る | 使わない | 未計測。Mac miniで12秒（地図の取得を除く） |
| ブラウザでKeiPilotを動かす | WebGPU | 推論22〜32 ms（従来のKeiSimで実測） |
| 従来の画面でカメラ画像を描く | WebGL | 1コマ約17 ms、6並列で約90コマ/秒 |
| 追加学習（1カメラ版、収集から仕上げまで） | CUDA | 約2時間 |
| KeiSim Nextの描画 | WebGL | 未計測。Mac miniでは60 fps |

推論、描画、学習の数字は[README](../README.md)にある実測です。KeiSim Nextの画面は従来より重いので、RTX 3060ではまず銀座で速さを確かめてください。Chromeの開発者ツールのコンソールに `KS.fps` と入れると、いまのfpsが出ます。重いときは画面が自動で解像度を下げます。固定したいときは、URLに `scale=0.8` を足します。

## 全体の流れ

```mermaid
flowchart TD
    map["<b>地図（必須）</b><br>OpenStreetMap<br>道・信号・建物の輪郭"]
    model["<b>3D都市モデル（任意）</b><br>PLATEAU<br>建物の高さ・歩道の形"]
    video["<b>車載動画（任意）</b><br>見本として見るだけ<br>店先・電柱・標示の位置"]
    script["<b>書き出しスクリプト</b><br>Python、GPU不要"]
    town["<b>町のデータ</b><br>web/towns/ のJSON"]
    browser["<b>ブラウザが街を組み立てる</b><br>Three.js、画像素材なし"]
    drive["<b>KeiPilotが試走する</b><br>接触と停止を数える"]
    publish["<b>公開する</b><br>GitHub Pages、出典を画面に出す"]
    map --> script
    model --> script
    video --> script
    script --> town --> browser --> drive --> publish
    drive -- "止まる・当たる → データを直す" --> script
```

必ず要るのは地図だけです。3D都市モデルと動画は、街並みを実物に近づけたいときに足します。どの方法でも最後は同じ形式の町のデータになるので、画面、車の物理、KeiPilotはそのまま使えます。

## 準備

必要なのは、Git、Node.js 18以上、[uv](https://docs.astral.sh/uv/getting-started/installation/)（Pythonの環境を作る道具）、ChromeかEdgeです。

1. ソースとモデルを取り、画面を開きます。モデルは約30 MBです。

   ```bash
   git clone https://github.com/southern-star/keisim.git
   cd keisim/web
   npm ci
   mkdir -p models
   curl -L -o models/keipilot_mc.onnx https://github.com/southern-star/keisim/releases/download/v0.15.0/keipilot_mc.onnx
   node next/tools/serve.mjs
   ```

2. Chromeで `http://localhost:5180/next/?place=ginza` を開きます。
3. 右下の「KeiPilotの視界」の下に `webgpu` と出ていれば、推論はWebGPUで動いています。`wasm` ならCPUです。
4. Chromeの `chrome://gpu` を開き、WebGLとWebGPUがRTX 3060で動いていることを確かめます。

追加学習もするときだけ、`keisim` のフォルダで `bash setup.sh` を実行します。`nvidia-smi` を見て、合うCUDA版のPyTorchを選びます。

**Linuxで画面を出さずに試走するとき:** 画面なしのChromeは、そのままではWebGPUがCPUで動き、[推論1回に6秒](../web/README.md)かかります。`web/next/tools/shot.mjs` には `--vulkan 1` を付けてください。Chromeを次の4つのフラグで起動し、推論がGPUで動きます。`page.mjs` の `open()` を使う道具（`lost_check.mjs` など）は、Linuxではいつもこの4つで起動します。

```text
--use-angle=vulkan
--enable-features=Vulkan
--disable-vulkan-surface
--disable-gpu-compositing
```

自分の道具で使うときも、4つを一緒に付けてください。4つ目がないと、Chromeはページの最初の1枚を組み立てるときに、画面の合成をGPUからCPUへ切り替えます。そのとき、それまでにWebGLで描いた絵を捨てます。

**Windowsで試走するとき:** `shot.mjs` はChromeの場所を自動で見つけられません。環境変数 `CHROME` に `chrome.exe` の場所を入れてください。この文書のコマンドはbash用なので、Git Bashで実行します。

## 方法の選び方

初めての都市は、手順Aの地図だけで走れる町を作り、見せたい通りだけBかCで作り込むのが確実です。

| | A 地図だけ | B 3D都市モデル | C 車載動画 |
| --- | --- | --- | --- |
| 作例 | 西大井、札幌 | 銀座 | 大森駅前 |
| 広さ | 約1.0〜1.2 km四方 | 約430 m四方 | 1周約830 m |
| 実物どおり | 道のつながり、一方通行、信号、建物の位置と大きさ（長方形に直す） | 道と信号に加えて、建物の輪郭・高さ・階数、車道と歩道の形 | 道と信号に加えて、建物の輪郭と、映った範囲の店先、電柱、並木、標示の位置 |
| 想像で補う | 道幅（種別ごとの決まった値）、家の外観、塀、電柱 | 外壁、窓、看板、店の中 | 映らない裏側、店名、店の中 |
| 新しく書くもの | ほぼなし | 書き出し約420行と、街の組み立て | 書き出し約430行、読み取った数字、街の組み立て |
| 向く場所 | 住宅街 | PLATEAUがある都市の中心部 | 特徴のある1本の通り |

## 手順A 地図から町を作る

町の範囲を決めてコマンドを1回実行し、画面側のファイル名を1か所変えれば走れます。札幌駅の北2〜3 km、約1 km四方で確かめた手順です。

1. **範囲を決めます。** 南・西・北・東の順に、緯度と経度を4つ用意します。約1 km四方なら、緯度の差は0.009度、経度の差は0.011〜0.012度ほどです。
2. **町のデータを作ります。** `keisim` のフォルダで実行します。初回だけ地図を取りに行き、`data/osm/` に保存します。2回目からは通信しません。

   ```bash
   uv run scripts/import_osm.py --bbox 43.088 141.360 43.097 141.372 --name osm_mytown --out web/towns --routes 1
   ```

3. **出力を読みます。** `expert: 1/1 routes completed` なら、手本の運転手が道をたどれています。失敗したら、範囲を少しずらします。
4. **画面が読む町を変えます。** [`web/next/src/world/town/town.js`](../web/next/src/world/town/town.js) の `URL_TOWN` を、`town_osm_mytown.json` に書き換えます。
5. **開きます。** `http://localhost:5180/next/?place=nishioi&lane=100&s=12` です。`lane` が出発する車線の番号、`s` が車線の始まりからの距離（m）です。車線の数を超える番号では起動しません。札幌は756本でした。

### 公開する前に直す表示

画面には西大井の名前が残っています。次の4か所を、新しい都市に合わせます。

| 場所 | 内容 |
| --- | --- |
| `web/next/src/main.js` の `credit` | 画面右上の地名と出典 |
| `web/next/src/main.js` の `document.title` | ブラウザのタブの名前 |
| `web/next/src/ui/hud.js` の `PLACES` | 左上のプルダウンの名前 |
| `web/next/src/world/town/print.js` の `addr` | 電柱などの町名板 |

西大井を残したまま都市を足すなら、`main.js` の `PLACE` の一覧にも名前を加え、`openTown` に渡す `url` を場所ごとに分けます。

### 知っておくこと

- 高速道路と国道（OpenStreetMapの `motorway` と `trunk`）は入りません。その次の主要道（`primary`）も既定で外れますが、コマンドの最後に `--drop` だけを足すと残ります。
- 行き止まりの道は外れます。札幌では、残った道は約18 kmでした。
- KeiPilotは日本の左側通行で学習しています。右側通行の国では、このままでは使えません。

## 手順B・C 街並みを実物に寄せる

実物から取るのは寸法と位置だけにして、外壁や看板の絵は式で描きます。写真や3Dモデルの素材は使っていません。

### B 3D都市モデルを使う（銀座の例）

1. [PLATEAU](https://www.mlit.go.jp/plateau/)から、範囲にかかる建物（bldg）と道路（tran）のCityGMLを取ります。銀座は4ファイル、約54 MBでした。
2. 道のつながりと一方通行の向きは、OpenStreetMapから取ります。
3. 車道と歩道の形、建物の輪郭・高さ・階数は、PLATEAUから取ります。外壁の写真と建物名は使いません。
4. 町のJSONと、建物だけの小さなファイルに書き出します。銀座は434 kBと160 kBです。
5. 外壁、窓、店の中、看板、街灯をブラウザで組み立てます。

見本は [`scripts/export_ginza.py`](../scripts/export_ginza.py) と [`web/next/src/world/ginza/`](../web/next/src/world/ginza) です。

### C 車載動画を見本にする（大森駅前の例）

1. 動画を画面で見て、横断歩道の縞の幅（0.45 m）を物差しにします。
2. 路面の模様の動きから、車が進んだ距離を出します。
3. 左右の壁を立面図のように並べ、建物の境目、階の高さ、店先、電柱、並木の位置を数字で書き出します。
4. 測った距離は少しずつずれるので、地図の建物の角に合わせて直します。
5. 映らない裏側は地図の輪郭から想像で作り、想像であることを明記します。

見本は [`scripts/omori_survey.py`](../scripts/omori_survey.py)（読み取った数字）、[`scripts/export_omori.py`](../scripts/export_omori.py)、[`web/next/src/world/omori/`](../web/next/src/world/omori) です。

BとCは組み合わせられます。赤坂では、建物の輪郭と高さを3D都市モデルから、外壁と店先を動画から取りました（[`scripts/akasaka_survey.py`](../scripts/akasaka_survey.py)、[`scripts/export_akasaka.py`](../scripts/export_akasaka.py)）。高さを目測しなくて済み、測った距離のずれも建物の順番に合わせて直せます。

丸の内も同じ組み合わせです（[`scripts/marunouchi_survey.py`](../scripts/marunouchi_survey.py)、[`scripts/export_marunouchi.py`](../scripts/export_marunouchi.py)）。片側に何車線もある広い道と、東京駅やお濠のような一点ものの建物を足すときの見本になります。

六本木は、それに坂を足した例です（[`scripts/roppongi_survey.py`](../scripts/roppongi_survey.py)、[`scripts/export_roppongi.py`](../scripts/export_roppongi.py)、[`web/next/src/physics/land.js`](../web/next/src/physics/land.js)）。国土地理院の標高タイルを4 m間隔の格子にして町のデータの `terrain` に入れると、路面、建物、街灯、人、ほかの車がその高さに載ります。`terrain` のない町は、いままでどおり平らです。

浅草は、寺の門や塔、アーケードの屋根、川と橋を足した例です（[`scripts/asakusa_survey.py`](../scripts/asakusa_survey.py)、[`scripts/export_asakusa.py`](../scripts/export_asakusa.py)、[`web/next/src/world/asakusa/`](../web/next/src/world/asakusa)）。3D都市モデルでは、通りをまたぐアーケードの屋根も建物として入っています。そのまま置くと道をふさぐので、書き出すときに屋根と建物を分けています。

レインボーブリッジは、街ではなく橋と高架の1本道を作った例です（[`scripts/rainbow_survey.py`](../scripts/rainbow_survey.py)、[`scripts/export_rainbow.py`](../scripts/export_rainbow.py)、[`web/next/src/world/rainbow/`](../web/next/src/world/rainbow)）。道の線は地図、高さと幅はPLATEAUの橋（brid）から取り、走れるように滑らかにしています。モデルの面には三角形だけでなく四角形も入っています。三角形だけを拾うと、壁の半分以上が抜けます。

渋谷は、スクランブル交差点（車を全部止めて、人が斜めにも渡る）を足した例です（[`scripts/shibuya_survey.py`](../scripts/shibuya_survey.py)、[`scripts/export_shibuya.py`](../scripts/export_shibuya.py)、[`web/next/src/world/shibuya/`](../web/next/src/world/shibuya)）。信号に人だけの順番を1つ足し（書き出しの `SCRAMBLE`）、どの縞を誰が渡るかを `walk.js` の `SCRAMBLE` に書きます。地図の道の線は、交差点の直前で細かく折れていることがあります。そのまま使うと白線が波打ち、KeiPilotが青でも出ませんでした。書き出すときに、折れた点を省きます（`EASE`）。もう1つ分かったのは、KeiPilotが止まって動かないとき、まず疑うのは自分が想像で置いた物だということです。角の手前に置いた配送車1台と「止まれ」を外すと、カメラの絵を変える工夫が2つ要らなくなりました。曲がりそこねるときは、伝えている指示を疑います。地図で道が2本だけの角には「直進」と伝わります。ほかにも道が口を開けている角なら、交差点の `arms` を3にして「左折」「右折」と伝えます（`CORNERS`）。ほかの車が青でも動かないときは、手で描いた歩道の縁が車線に近すぎないかを確かめます。渋谷では縁が車線の0.6 m横まで張り出し、そこで青を待つ人の前で、曲がる車が交差点の中に止まっていました。車線の中心から1.75 m以内は、必ず車道にします（`CLEAR`）。

### 歩く人を足す

人の動きは [`web/next/src/world/ginza/crowd.js`](../web/next/src/world/ginza/crowd.js) を共通で使います。新しい街では、[`omori/walk.js`](../web/next/src/world/omori/walk.js) のように、歩ける場所と1 mあたりの人数を渡します。大森駅前は127人で60 fpsでした（Mac mini）。

### 起動時に作る絵の決まり

路面や外壁の模様、木、看板の絵は、起動時に計算してグラフィックスカードの上に置きます。ドライバの再起動やPCのスリープがあると、ブラウザがその中身を捨てることがあります。描き直して走り続けられるように、新しい絵は次のどちらかを通して作ってください（[`web/next/src/engine/bake.js`](../web/next/src/engine/bake.js)）。

- カードの上に直接描く絵は `keep()`。`Baker` の `tile` と `spray` は、中で通しています。
- 2Dのcanvasに描く看板や標識は `printed()`。見本は [`rainbow/print.js`](../web/next/src/world/rainbow/print.js) です。

場所を足したら [`lost_check.mjs`](../web/next/tools/lost_check.mjs) の一覧に名前を加え、`web` のフォルダで確かめます。どちらも通していない絵があると、`FAIL` と一緒に名前が出ます。

```bash
node next/tools/lost_check.mjs ginza
```

## KeiPilotが走れるかの確かめ方

出発地点と他車の台数を変えて、60秒の走行を12回走らせます。周回できる道なら、通しの1周も2回走らせます。見た目がよくても、KeiPilotが何かを見間違えて動かなくなることがあるためです。

次の内容を `web/drive.js` に保存します。

```javascript
KS.fade = 1; let n = 0, still = 0, m = 0, p = [KS.V.car.x, KS.V.car.y];
await KS.run(60, { pictures: false, each: () => {
  const c = KS.V.car, d = Math.hypot(c.x - p[0], c.y - p[1]);
  n++; if (c.v < 0.3) still++; if (d < 3) m += d; p = [c.x, c.y]; return false;
} });
KS.frame(20);
return { 距離m: Math.round(m), 停止率: Math.round(100 * still / n), 接触: KS.touch.log, 走り直し: KS.restarts };
```

`web` のフォルダで実行します。`lane` を変えて繰り返します。`&cars=40` のように足すと、他車の台数も変わります。最後の画面は `run1-0.png` に残ります。

```bash
node next/tools/shot.mjs run1 "$(cat drive.js)" --q "place=nishioi&pilot=1&intro=0&lane=100&s=12" --limit 115
```

| 数えるもの | 見方 |
| --- | --- |
| 接触 | 0が目標。起きたら、直前の数秒を再生して原因を分ける |
| 走り直し | 動けなくなった回数。同じ場所で続くなら、見間違いを疑う |
| 停止率 | 信号待ちや前の車を待つ時間も含む。大森駅前は19%、銀座は11〜20% |
| 描画の速さ | ふつうに開いた画面で見る。60 fpsが目安 |

- 直す前と後は、同じ出発地点と同じ他車の台数で比べます。
- 同じ条件でも、西大井などでは走り方が毎回少し変わります。1回の差で判断しません。
- Mac miniでは6本まで同時に走らせました。RTX 3060では2本から始めてください。

## 公開する

リポジトリをフォークし、`main` に入れると、GitHub Pagesに自動で載ります（[`.github/workflows/pages.yml`](../.github/workflows/pages.yml)）。最初に次の2つを済ませてください。

1. GitHubの Settings → Pages で、Sourceを GitHub Actions にします。
2. 自分のフォークにReleaseを1つ作り、[keipilot.onnx](https://github.com/southern-star/keisim/releases/tag/v0.10.0)（v0.10.0）と[keipilot_mc.onnx](https://github.com/southern-star/keisim/releases/tag/v0.15.0)（v0.15.0）を付けます。`keipilot.onnx` がどのReleaseにもないと、サイトは公開されません。

公開したら、画面に出典が出ているかを確かめます。

## はまりどころ

止まって動かない原因の多くは、KeiPilotの見間違いでした。モデルは変えず、KeiPilotのカメラにだけ見せ方を変えるか、町のデータを直して解決しています。見せ方を変えた所は、いずれなくすために [camera_gaps.md](camera_gaps.md) に記録しています。新しく足すときも、`web/next/src/gaps.js` とこの記録に入れてください。

| 起きたこと | 原因 | 直し方 |
| --- | --- | --- |
| 青信号でも発進しない | 前に伸びた自分の影を物と見た | KeiPilotのカメラにだけ、路面の影を薄く見せる |
| 信号のない角で待ち続ける | 向かいの赤い看板を赤信号と見た | 看板の地の色に赤と紫を使わない |
| 雨上がりの夜に動かない | 路面に映る灯りを物と見た | KeiPilotのカメラにだけ、濡れ具合を3割に抑える |
| 駐車車両の後ろで止まる | 駐車帯の白線を道の中央と見た | 線の始まりに斜めの導入線を足す |
| 脇道の車と互いに待つ | どちらも相手を優先した | 町のデータに優先順位を書く（交差点の `minor`） |
| 渡っている人に当たる | 徐行のあと、目の前の人へ加速した | 車がほぼ止まるまで、人のほうが待つ |
| 止まった車の左を擦る | KeiPilotの癖 | 直っていない。走行の記録に残す |
| 青信号を黄信号と読む | 信号のそばの黄色い銀杏の葉 | KeiPilotのカメラにだけ、葉をくすんだ色で見せる。交差点の近くに植えない |
| 広い交差点で青信号を見送る | 手前の角にある、横の道の赤信号を自分の信号と見た | KeiPilotのカメラにだけ、斜め横から見た信号の灯りを消す（`marunouchi.js` の `signals.view`） |
| 青と読めているのに発進をためらう | 正面の高層ビルがくっきり重なっていた | 信号の手前でだけ、KeiPilotのカメラに薄いもやを足す（`lowSun.haze`） |
| 検証では止まるのに、画面で走らせると赤信号を越える | コマ数が低く、KeiPilotの判断が遅れていた。検証用の走行は毎回答えを待つので気づけない | コマ数が低いときは1コマに撮る画像を増やす（`pilot.js` の `capture`）。実際の画面でも赤信号で止まるかを見る |
| 高いビルの陰で路面が紺色、日なたで茶色に見える | 空と太陽の光の色を、計算どおりそのまま当てていた | 光の色を白に寄せる（`main.js` の `plain`） |
| 突き当たりの交差点で青信号を見送る | 向かい側の白い工事囲いを行き止まりと見た。足元の石畳も一因 | 囲いを置かない。KeiPilotのカメラにだけ、石畳を普通の舗装に見せる（`roppongi.js` の `setts`） |
| 誰もいない角で長く止まる | 向かいの建物が道に落とす濃い影 | KeiPilotのカメラにだけ、日なたと影の差を小さくして見せる（`main.js` の `pilot.day.sun`） |
| 広い車線の左端に寄って走る | 路側の白線がなく、縁石を車線の端と見た | 縁石との間が0.9 mを超えるところに白線を引く |
| 決めた周回から外れる | 並んだ車線へ移り、そこから別の道へ曲がった | 周回の間だけ、隣の車線への移動を閉じる（`town.js` の `guide`） |
| 人が車道にはみ出し、車が待ち続ける | 歩道のない区間にも人を割り当てた | 歩道の幅を測り、ない側はほとんど歩かせない（`roppongi/walk.js` の `paved`） |
| 狭い坂で対向車と互いに待つ | すれ違えない幅を、両方向の車が使った | ほかの車だけ片方向にする（`roppongi.js` の `others`）。地図のデータは変えない |
| 角で待つ車に触れる | 譲る車が曲がり角の中ほどまで出て待った | 待つ位置を停止線の近くに戻す（`roppongi_survey.py` の `WAIT`） |
| 対向車のそばで長く止まる | 赤い舗装の道で、すれ違いをためらった | KeiPilotのカメラにだけ、赤い舗装を普通の舗装に見せる（`asakusa.js` の `signals.view`） |
| 細い道から広い道へ出る信号で、青を見送る | 停止線が交差点から離れすぎていた | 交差点の半径を小さくして、停止線を近づける（`asakusa_survey.py` の `RADII`） |
| 広い交差点の右折で大回りし、左の車線に入る | KeiPilotに伝わるのは「右折」と、曲がった先の1点だけで、案内線の形は伝わらない | その1点を3 m内側へ寄せて渡す（`asakusa.js` の `inward`） |
| 右折の手前で中央線をはみ出し、対向車と向き合って止まる | 「右折」と聞くと、早くから右折専用車線に入るように寄る | 角の22 m手前までは「直進」と伝える（`inward` の `LATE`） |
| 右折待ちの間に対向車も止まり、青を何度も見送る | 上下の車線が接していて、互いに相手を進路の上と見なす | 上下の車線の間を1.2 m空ける（`export_asakusa.py` の `median`）。線は中央の1本だけにする。2本線と斜線の帯にすると、KeiPilotが避けて隣の車線へ移った |
| 空いた道を直進中に、隣の車線へ移る | 対向車や中央の標示から離れようとし、行き先の1点では引き戻せない | 直進のときも1点を30 m先・4 m右へずらす（`inward` の `along`）。3 mでは足りず、5 m以上では反対へ寄りすぎた |
| 道が5本集まる交差点で、青を見送る | 向きの近い2つの道の信号機が同じ場所に重なり、緑と赤が同時に見える | 片方を別の角へ移し（`asakusa_survey.py` の `LIGHT`）、KeiPilotには自分に向いた方だけを見せる |
| 赤で待っているのに再出発する | 信号機を「前にある」と見なす距離が、広い交差点の向こう側に届かない | `new Signals(…)` の最後の値を、停止線から信号機までの距離より大きくする（浅草は68 m） |
| 右折の終わりで、赤信号の対向車を待ち続ける | まだ「右折」と伝わっていて、対向車に譲っている | 曲がり終わりの5 mは「直進」と伝える（`inward` の `REST`） |
| 直進してくる対向車の前へ右折で出る | KeiPilotの判断ミス。優先側の車は、ぶつかる直前まで減速しなかった | 右折車が待つ位置を越えて進んできたら、直進車が早めに減速する（`traffic.js` の `keen`。KeiPilotのミスは残る） |
| 止まった車の前で歩行者が足踏みする | 「車から離れる」処理が、鼻先を回って行きたい人を元の側へ押し戻す | 止まっている車なら、行き先の側へ回り込ませる（`crowd.js`） |
| 名所の建物が小さく見える、人がくぐれない | 全体の高さは合っていても、通り口や提灯の下端の高さが合っていない | 3D都市モデルの軒と棟の高さに合わせ、人を立たせて見比べる |
| 曲がり終わりで対向車と待ち合い、動けなくなる | KeiPilotは対向車に譲り、対向車は交差点の中のKeiPilotが出るのを待った | 進路の外で止まっている車は待たずに、青で出る（`traffic.js` の `passStill`） |
| 脇道から出るとき、横から来た車の前へ出る | KeiPilotのカメラは前向きで、真横の車が写らない。相手の車も気づいていなかった | 町のデータの交差点に `minor`（譲る側の道）を書くと、優先側の車が出てくる車に気づいて待つ（浅草は `asakusa_survey.py` の `SIDE`） |
| 急な角の途中で、誰もいないのに止まり続ける | 正面に建物が迫り、進むか止まるかが五分五分のまま固まった | 曲がった先の1点を3 m外側へ寄せて渡す（`inward` の `sharp`） |
| 右折の途中で、渡り始めた人に触れる | 歩行者が、車はまっすぐ進むものとして見ていた | 曲がる向きも含めて先を見てから渡らせる（`walk.js` の `wary`） |
| 停止線が消える | 車線の線を切りそろえる処理が、斜めに交わる道の停止線まで切った | 停止線と分かる線は切らない（`export_roppongi.py` の `trim_lines` に `keep=True`） |
| 横断待ちの人が車道の中に立つ | 角で車道が広がるのに、決まった幅で縁石の位置を決めていた | 実際の縁石の線を探して、その外に立たせる（`crowd.js` の `kerbAt`、`walk.js` の `kerbs`） |
| 看板や植え込みが車道に出る | 目測の位置を、そのまま置いた | 書き出すときに車道と重ねて調べ、外へ寄せるか省く |
| 隣どうしの店に同じ看板が並ぶ | 建物ごとに無作為に選んでいた | 通りの順に並べてから割り当てる（`asakusa/houses.js` の `names`） |
| 遠くの高層ビルが市松模様に見える | 下りたブラインドの白が、離れるほど窓全体の色になった | 距離でブラインドの明るさを落とす（`ginza/facade.js` の `calm`） |
| 店の扉がちらつく | ガラスと枠の板が同じ面に重なっていた | 1 cm以上ずらす（`omori/front.js` の `neat`） |
| 坂の途中で建物の下が浮く、埋まる | 建物の底を1点の高さで決めた | 低い側に合わせて台座を足し、入口は敷地の高さに置く |
| 人が車道を歩き続ける | 道の中央の島を歩道の縁と見なした | 縁石を探し始める位置を、中央の島より外にする（`walk.js` の `from`） |
| Linuxで推論が1回6秒 | 画面なしのChromeがCPUで推論した | `shot.mjs` に `--vulkan 1` を付ける（[準備](#準備)） |
| スリープやドライバの再起動のあと、木・看板・路面の模様が消える | 起動時に作った絵はカードの上にしかなく、ブラウザがその中身を捨てた | 絵を `keep()` か `printed()` を通して作る（[決まり](#起動時に作る絵の決まり)） |
| SSHから起動すると約10倍遅い | 仮想の画面でCPUが描いた | `DISPLAY` をデスクトップの画面に合わせ、ログインしたままにする |

SSHの件は、従来の画面をRTX 3060機で動かしたときの記録です。環境変数の取り方は [round19_gpu.sh](multicam/rounds/round19_gpu.sh) にあります。

## データの権利

コードはMITライセンスですが、町のデータは元の地図の条件を引き継ぎます。公開する画面には出典を出してください。同梱している地図の扱いは [data/osm/README.md](../data/osm/README.md) にあります。

| 元データ | 条件と書き方 |
| --- | --- |
| OpenStreetMap | 「© OpenStreetMap contributors」と[著作権のページ](https://www.openstreetmap.org/copyright)へのリンクを出す。町のデータもODbLで公開する |
| PLATEAU | 「出典：国土交通省 PLATEAUウェブサイト」と、都市名・年度、加工したことを書く。利用条件は配布ページで確かめる |
| 国土地理院 標高タイル | 「国土地理院 標高タイル（基盤地図情報数値標高モデル）を加工して作成」と書く |
| 車載動画 | 見本として見るだけにする。保存も切り抜きもしない |

動画を見本にした大森駅前では、店名と看板を架空にし、写った人と車のナンバーは再現していません。高さは目測、映らない所は想像と明記しました。

## Claude Codeへの頼み方

KeiSim Nextの街は、Claude Codeと対話しながら作りました。`keisim` のフォルダで開き、角括弧の中を書き換えて貼り付けてください。

```text
このリポジトリのKeiSim Next（web/next）に、新しい都市 [都市名と範囲] を足してください。

進め方:
1. docs/other_city.md と web/next/README.md を読む
2. OpenStreetMapの地図だけで走れる町を作り、KeiPilotで60秒を12回走らせる
3. 接触、走り直し、停止率を表で報告し、止まる場所はKeiPilotのカメラの絵を見て原因を分ける
4. 走れるようになってから、[見せたい通り] の街並みを作り込む

守ること:
- 外からデータを取る前に、名前、取得元、大きさを示して確認を取る
- 店名と看板は架空にする。想像で補った所はREADMEに書く
- ほかの場所の走り方と画面が変わっていないか、変更前と比べる
- モデルは再学習しない
- コミットと公開は、頼まれたときだけ行う

環境: RTX 3060、[OS]、Chrome。推論がWebGPUで動いているかを最初に確かめる
```

追加学習を考えるのは、データと見せ方を直しても同じ失敗が残るときだけで十分です。ここまでの6つの場所は、どれも公開済みのモデル（v0.15.0）のまま走っています。

## まだ確かめていないこと

- RTX 3060でのKeiSim Nextの描画の速さと、同時に試走できる本数。
- 新しい範囲の地図を取りに行く部分。札幌では同梱の地図を読ませました。
- Windowsでの試走。
- フォークからの公開。手順は `pages.yml` から読み取ったものです。
