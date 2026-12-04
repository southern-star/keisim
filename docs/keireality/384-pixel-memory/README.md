# KeiReality 384×192 カメラ画素メモリ実験

**追尾視点の絵を、まず運転用カメラが実際に撮った画素から描く実験です。仕上げの重みは実験用のプレリリース[keireality-pixel-memory-rm3](https://github.com/southern-star/keisim/releases/tag/keireality-pixel-memory-rm3)で配布しています。ライブ画面では、起動時に`--pixel-memory`を付けると「カメラ画素メモリ実験」として選べます。** 走った距離ごとにカメラ画素を覚えておき、見たことのある場所はその画素で、見たことのない場所だけ従来の表示で埋めます。その絵を土台にして384×192の仕上げを学習し直すと、v1.2.0-alpha.1に対して町40・41の追尾視点でL1が14〜16%下がり、白線のコントラストが7〜9%上がり、静止物のちらつきが11〜13%減りました。描画はRTX 3060で1視点5.3 ms、走行中の表示1枚は現行の77 msから66 msになりました。

![町41の16.0秒。左上が正解、右上が現行のv1.2.0-alpha.1、左下が土台だけ替えたもの、右下がこの実験](town41-chase-16s.png)

## 何を変えたか

1. **カメラ画素メモリ**（`keireality/pixel_memory.py`）。1 m進むごとにその時のカメラの色・推定距離・動く物のマスクを1枚残し、40枚まで持ちます。視点を描くときは各フレームを推定距離で視点へ写し、路面は平面として読みます。いったん描いた面は、1.5倍以上近くから見たフレームが来るまで入れ替えません。距離推定のふだんの誤差で1画素以上ずれる所には使いません。学習は不要で、実行時にある情報（カメラの色、距離推定、運転モデル自身の領域分け、移動量）だけを使います。
2. **384の仕上げを学習し直し**。上の絵を256×128の土台にして、仕上げの小さなネットワーク（14,763パラメータ）をリリースと同じ手順・同じ損失で学習しました。ステップ数だけ3倍（2,160）です。背景補正と車の境界深度の重みはv1.2.0-alpha.1のままです。
3. **速くする**。全フレームをまとめて1回で処理する形に書き直し（`PixelMemoryFast`、`PixelMemoryLean`）、さらに`torch.compile`に通しました（`PixelMemoryCompiled`）。あわせて、同じ視点の下絵を1コマに3回描いていた重複を1回にしました（`remember_reference`）。こちらは現行の表示にもそのまま効きます。

以下、R＝v1.2.0-alpha.1、RM3＝この実験（メモリの土台＋学習し直した仕上げ）、R3＝現行の土台のまま仕上げだけ3倍のステップで学習し直した対照です。

## 画質

町40・41、384×192の正解画像と比較、各320コマ、2町の平均です。[町ごとの測定値](native384.json)

| | L1 ↓ | SSIM ↑ | 白線コントラスト ↑ | 車の輪郭コントラスト ↑ | 静止物のちらつき ↓ | 建物のちらつき ↓ | 植生のちらつき ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 追尾 R | 0.1031 | 0.468 | 0.698 | 0.377 | 0.0348 | 0.0390 | 0.0527 |
| 追尾 **RM3** | **0.0877** | **0.503** | **0.754** | **0.417** | **0.0305** | **0.0382** | 0.0527 |
| 追尾 R3 | 0.1028 | 0.474 | 0.775 | 0.414 | 0.0337 | 0.0376 | 0.0492 |
| 旋回 R | 0.1257 | 0.424 | 0.695 | 0.223 | 0.0517 | 0.0463 | 0.0993 |
| 旋回 **RM3** | **0.1160** | **0.459** | **0.739** | **0.241** | **0.0471** | **0.0451** | **0.0986** |
| 旋回 R3 | 0.1257 | 0.433 | 0.753 | 0.241 | 0.0498 | 0.0448 | 0.0947 |

設定を選ぶのに使っていない4町（20400〜20403、256×128の従来の手順、4町の平均）でも同じ向きです。画質6条件は4町とも、追尾・旋回の両方で6/6でした。[町ごとの測定値](fresh.json)

| | L1 ↓ | SSIM ↑ | 輪郭の一致 ↑ | 静止物のちらつき ↓ | 車が去った跡のL1 ↓ |
|---|---:|---:|---:|---:|---:|
| 追尾 R | 0.1006 | 0.460 | 0.179 | 0.0193 | 0.1045 |
| 追尾 **RM3** | **0.0795** | **0.515** | **0.204** | **0.0168** | **0.0822** |
| 旋回 R | 0.1212 | 0.399 | 0.131 | 0.0510 | 0.1126 |
| 旋回 **RM3** | **0.1075** | **0.453** | **0.165** | **0.0462** | **0.0899** |

良くなるのは路面・白線・歩道です（追尾のL1：路面0.055→0.019、白線0.134→0.053、歩道0.081→0.049）。建物・植生・車そのものはほとんど変わりません。

## 弱い点

- **植生のちらつきが町41の追尾で2.5%増えます**（町40は2.4%減）。Rに対して悪くなった項目はこれだけです。
- **同じ3倍のステップで比べると、メモリには代償があります**。R3に対してRM3は白線コントラストが2〜3%、植生のちらつきが4〜10%、建物のちらつきが0.5〜2%悪く、L1（追尾−14〜16%、旋回−7〜8%）、SSIM（＋6%）、静止物のちらつき（−5〜10%）は良くなります。
- **リリースの仕上げは720ステップでは学習不足でした**。現行の土台のまま3倍にするだけで白線コントラストが7〜12%上がり、ちらつきが3〜4%減ります（R3）。代わりに絵は少し甘くなります。
- 学習し直した仕上げは、メモリの絵を少しぼかします（位置合わせに依存しない鮮鋭さの比：土台だけ替えた場合0.46→RM3 0.37、Rは0.34）。画素単位で正解と比べる損失がぼけを好むためです。
- 近くの建物・木・車の見えない側は従来の表示のままです。距離推定が建物で約11%ずれるので、そこにはカメラ画素を使えていません。

## 速度

RTX 3060、町41を再生。メモリの描画だけ（256×128、1視点）：

| 実装 | 中央値 | 95% | 元の実装との差 |
|---|---:|---:|---|
| `PixelMemory`（元の実装） | 449 ms | 527 ms | — |
| `PixelMemoryFast` | 28.7 ms | 34.1 ms | 0画素（1,048万画素で完全一致） |
| `PixelMemoryLean` | 19.3 ms | 20.1 ms | 描く範囲が25画素、色が97画素 |
| `PixelMemoryCompiled` | 5.3 ms | 5.7 ms | 同上（丸めの範囲） |

表示1枚（384×192、観測の取り込み＋描画＋CPUへの転送、実行時と同じ組み方）：

| | 単体の再生 | 走行中（町41、320コマ、KeiViewのカメラとKeiPilotが同じGPUを使用） |
|---|---:|---:|
| R | 65.0 ms（95%：68.3） | 77.1 ms（95%：85.1）、再計測77.2 ms（83.5） |
| R＋下絵を1回だけ描く | 47.8 ms（49.6） | 64.0 ms（82.4） |
| RM3＋元のメモリ実装 | 546 ms（613） | — |
| **RM3＋`PixelMemoryCompiled`＋下絵を1回だけ描く** | **53.5 ms（56.6）** | **65.5 ms（82.3）** |

走行中の4回はどれも制御9.99 Hz、制御処理の95パーセンタイル63〜68 msで、リリースと同じ合格条件（9.9 Hz以上、100 ms以下、先頭16コマを除く）を満たしました。違反は0、走行そのものはメモリを入れても変わりません（2回目のRの走行とコマ単位で同じ）。カメラ画像から絵が出るまでの遅れは中央値で126 ms→112 msです。95パーセンタイルがほとんど動かないのは、遅いコマが次のコマのカメラ描画とGPUを取り合っているためと見ています（切り分けは未実施）。走行中の計測は1町・各1走行です。[単体の測定値](timing.json) ・ [走行中の測定値](closed-loop-town41.json) ・ [まとめ](summary.json)

![走行中の最終コマ。上がR、下がRM3](closed-loop-town41.jpg)

速い実装で町40・41を採点し直すと、全項目が元の実装の値と0.1%以内で一致しました。

`PixelMemoryCompiled`は最初の1枚でコンパイルが走ります（そのマシンで初めてなら約32秒、2回目以降はキャッシュから約3秒）。`warm()`で走行前に済ませられます。コンパイルなしの`PixelMemoryLean`でも同じ絵が出ます。

## 未対応

- Android版にはつないでいません。ライブ画面（`serve_reality_closed_loop.py`）では`--pixel-memory`を付けたときだけ選べ、既定の表示方式は変えていません。
- 仕上げの重みは実験用のプレリリースで、KeiRealityの配布版が取得するファイルの一覧（`scripts/download_reality_release.py`）には入れていません。

## 配布した重みで走らせる

仕上げの重みはプレリリース[keireality-pixel-memory-rm3](https://github.com/southern-star/keisim/releases/tag/keireality-pixel-memory-rm3)にあります。v1.2.0-alpha.1の13ファイルと組み合わせて、計測用のスクリプトで走らせます。Linux、CUDA 13に対応するNVIDIA GPUとドライバー、uv、Python 3.12、Node.js 20、WebGL 2が使えるChromeまたはChromiumが必要です。

```bash
git clone --depth 1 --branch keireality-pixel-memory-rm3 https://github.com/southern-star/keisim.git
cd keisim
uv sync --frozen --extra cu130
npm ci --prefix web --no-audit --no-fund
.venv/bin/python scripts/download_reality_release.py --tag keireality-384-v1.2.0-alpha.1
mkdir -p runs/reality/pixel_memory/fit384/Mr3
curl -L -o runs/reality/pixel_memory/fit384/Mr3/head.pt https://github.com/southern-star/keisim/releases/download/keireality-pixel-memory-rm3/pixel-memory-384-head.pt
.venv/bin/python scripts/time_reality_pixel_memory_closed_loop.py --town 41
```

最後のコマンドは町41を4回、各32秒走らせ、`runs/reality/pixel_memory/closed_loop/town41/`に各走行の最後の絵と時間の記録を書きます。

学習データ・モデル・仮想環境のない新しいクローンでこの手順をそのまま実行しました（RTX 3060、各320コマ）。4回とも合格条件を満たし、違反は0でした。[測定値](clean-clone-town41.json)

| 走行（実行順） | 制御 | 制御処理 中央値／95% | 表示1枚 中央値／95%／最大 | カメラ画像から絵まで 中央値 | 絵の枚数 |
|---|---:|---:|---:|---:|---:|
| R | 9.990 Hz | 56.8／63.6 ms | 77.2／86.9／92.9 ms | 126.4 ms | 317/320 |
| **RM3＋`PixelMemoryCompiled`＋下絵を1回だけ描く** | 9.988 Hz | 53.3／61.3 ms | **65.0**／81.0／94.3 ms | 110.6 ms | 318/320 |
| R＋下絵を1回だけ描く | 9.990 Hz | 57.6／66.2 ms | 63.9／80.2／100.4 ms | 114.0 ms | 320/320 |
| R（再計測） | 9.991 Hz | 56.8／63.8 ms | 78.9／87.6／93.0 ms | 127.3 ms | 320/320 |

メモリのコンパイルは走行前に23秒かかりました（そのマシンで初回）。2回目以降の3回は、133コマ目からカメラ画像が1回目と変わり、車の位置が最大17 mmずれました（3回どうしの差は約1 mm）。表示は運転に入力していないので、表示の方式の違いではなく、KeiViewのカメラ画像の揺れと見ています。

## ライブ画面で見る

`--pixel-memory`を付けて起動すると、ライブ画面の表示方式に「カメラ画素メモリ実験」が加わります（`scripts/reality_pixel_memory_live.py`）。重みの置き場所は上と同じです。このオプションはプレリリースのタグより後に入ったので、`experiment/keireality`ブランチで動かします。

```bash
.venv/bin/python scripts/serve_reality_closed_loop.py --vehicle-edge-experiment --pixel-memory
```

起動時にメモリのコンパイルが走ります（そのマシンで初回は約26秒、2回目以降は約5秒）。[町41をメモリ版で走らせる](http://127.0.0.1:8768/?town=41&mode=memory384&run=1)。停止して表示方式を「車の境界深度実験」に替えれば、同じ町をv1.2.0-alpha.1と見比べられます。

![ライブ画面。町41、7.8秒、カメラ画素メモリ実験](live-town41.jpg)

開発用の環境（RTX 3060）で町41を走らせ、ブラウザで確かめました。384×192の絵が毎秒10枚出て、走行中に視点を−36°・＋36°・正面へ動かせました。

| ライブ画面の表示（直近30コマ） | 制御 | 制御処理 95% | 生成 | 観測開始から生成完了まで |
|---|---:|---:|---:|---:|
| カメラ画素メモリ実験 | 9.99 Hz | 65〜68 ms | 10.0 fps | 116〜125 ms |
| 車の境界深度実験（同じサーバーで続けて走行） | 9.99 Hz | 66 ms | 10.0 fps | 131 ms |

起動直後を含む全走行の制御は、サーバー起動後の最初の走行（メモリ版、39.5秒）が9.75 Hz、続く2回（車の境界深度実験、メモリ版、各20秒）がどちらも9.98 Hzでした。違反は3回とも0です。各1走行で、合格条件を測る計測ではありません（計測は上の節）。

## 再現する

KeiRealityの開発用データ（`data/reality`と`runs/reality`の下の収録・選定結果）がある環境で動かします。書き込み先は`runs/reality/pixel_memory/`だけです。仕上げの重みもこの手順で作り直せます（GPUでの学習は毎回同じ値にはなりません。乱数の種を変えた3回の差は選定用の町でL1 0.0920〜0.0921でした）。

```bash
# 仕上げの入力を両方の土台で作る（町0〜7、約10分、約10 GB）→ 学習 → 選定用の町6・7で採点
.venv/bin/python scripts/prepare_reality_pixel_memory_384.py
.venv/bin/python scripts/fit_reality_pixel_memory_384.py --name Mr3 --base M --steps 2160
.venv/bin/python scripts/fit_reality_pixel_memory_384.py --name Er3 --base E --steps 2160
.venv/bin/python scripts/fit_reality_pixel_memory_384.py --score Mr3 Er3 --out selection_steps.json

# 町40・41（384×192の正解）と未使用の4町（256の手順）
HEADS="--head RM3=runs/reality/pixel_memory/fit384/Mr3/head.pt --head R3=runs/reality/pixel_memory/fit384/Er3/head.pt"
.venv/bin/python scripts/eval_reality_pixel_memory_384.py --towns 41 40 $HEADS --memory-class PixelMemoryCompiled --once
.venv/bin/python scripts/eval_reality_pixel_memory_384.py --grid fresh --towns 20400 20401 20402 20403 $HEADS --memory-class PixelMemoryCompiled --once

# 速度：メモリだけ（元の実装との一致も確認）、表示1枚、走行中（KeiViewが必要）
.venv/bin/python scripts/bench_reality_pixel_memory.py --town 41 --ticks 160
.venv/bin/python scripts/time_reality_pixel_memory.py --town 41 --ticks 160 --worker
.venv/bin/python scripts/time_reality_pixel_memory_closed_loop.py --town 41
```

256×128の土台だけの比較（仕上げなし）は`scripts/eval_reality_pixel_memory.py`です。テストは`tests/test_reality_pixel_memory.py`（小さな合成シーンで、速い実装が元の実装と同じ絵を出すことを確認）。

## 測定に使った仕上げの重み

| ファイル | SHA-256 |
|---|---|
| `runs/reality/pixel_memory/fit384/Mr3/head.pt`（[プレリリース](https://github.com/southern-star/keisim/releases/tag/keireality-pixel-memory-rm3)の`pixel-memory-384-head.pt`） | `0656d3fd6651fa44545b4e95bb51373ccb041d6e0bdc8e3e1fb30af6a51bcd42` |

[選定用の町での採点](selection.json)
