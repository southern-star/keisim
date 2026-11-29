# KeiReality 384×192 車の境界深度実験

**推奨版は背景補正版 v1.1.0 です。** v1.2.0-alpha.1 は、広角・望遠の2台のカメラが捉えた車の縁で、車体と奥の背景の距離を描き分けるPC向けプレリリースです。町41の＋36°では車の輪郭が弱くなりました。[推奨版 v1.1.0](https://github.com/southern-star/keisim/releases/tag/keireality-384-v1.1.0) ・ [実験版の配布ページ](https://github.com/southern-star/keisim/releases/tag/keireality-384-v1.2.0-alpha.1)

## 町40・41の比較動画

各町で同じ32秒の走行を再生し、視点を−36°から＋36°まで往復させました。動画の左上がシミュレータの正解画像、右上が運転用の広角カメラ、左下が推奨版、右下が実験版です。どの枠も同じ時刻を示します。[町40の比較動画（MP4）](https://github.com/southern-star/keisim/releases/download/keireality-384-v1.2.0-alpha.1/town40-native-sweep.mp4) ・ [町41の比較動画（MP4）](https://github.com/southern-star/keisim/releases/download/keireality-384-v1.2.0-alpha.1/town41-native-sweep.mp4)

| 推奨版に対する車の輪郭コントラストの変化 | 町40 | 町41 |
|---|---:|---:|
| 旋回全体 | ＋0.21% | ＋1.43% |
| −36° | ＋12.42% | ＋5.02% |
| ＋36° | ＋2.35% | **−6.01%** |

町41の＋36°では、見えている車の境界121組でコントラストが **0.06383 → 0.06000（相対6.01%低下）** となり、許容幅の1%を超えました。動画の15.6秒に121組のうち61組が映っています。白線のコントラストは両町の全25角度で許容範囲内でした。[15.6秒の車の輪郭を拡大](town41-plus36.png) ・ [全角度の比較図](angles.png) ・ [町40の測定値](town40-native.json) ・ [町41の測定値](town41-native.json)

従来の画質6条件は両町で6/6でした。RTX 3060でKeiPilotと同時に各320コマ走らせると、先頭16コマを除いた制御は両町とも9.99 Hz、制御処理の95パーセンタイルは町40で60.6 ms、町41で63.7 msでした。発進直後を含む制御はそれぞれ9.97 Hzと9.87 Hzです。町41の輪郭が基準を下回ったため、今回の未使用4町×32秒の評価は見送りました。[判定結果](summary.json)

## 実験版を起動する

Linux、CUDA 13に対応するNVIDIA GPUとドライバー、uv、Python 3.12、Node.js 20、WebGL 2が使えるChromeまたはChromiumを用意します。次の手順で実験版の重みと設定を取得し、KeiPilotと一緒に起動します。

```bash
git clone --depth 1 --branch keireality-384-v1.2.0-alpha.1 https://github.com/southern-star/keisim.git
cd keisim
uv sync --frozen --extra cu130
npm ci --prefix web --no-audit --no-fund
.venv/bin/python scripts/download_reality_release.py --tag keireality-384-v1.2.0-alpha.1
.venv/bin/python scripts/serve_reality_closed_loop.py --vehicle-edge-experiment
```

起動後は下の町を選ぶと「車の境界深度実験」で発進します。画面下の「生成視点」を右端に動かすと＋36°です。停止後に「384×192 背景補正」を選んで再走すると、同じ町を推奨版と見比べられます。[町40でライブ走行](http://127.0.0.1:8768/?town=40&mode=edge384&run=1) ・ [町41でライブ走行](http://127.0.0.1:8768/?town=41&mode=edge384&run=1)

## 重みと設定のSHA-256

ダウンロード時に13ファイルのサイズとSHA-256を照合します。うち11ファイルはv1.1.0と共通です。実験版で追加する2ファイルは次のとおりです。[13ファイルの一覧](https://github.com/southern-star/keisim/releases/download/keireality-384-v1.2.0-alpha.1/keireality-384-v1.2.0-alpha.1.json) ・ [比較動画を含む配布物のSHA256SUMS](https://github.com/southern-star/keisim/releases/download/keireality-384-v1.2.0-alpha.1/SHA256SUMS)

| ファイル | SHA-256 |
|---|---|
| `vehicle-edge-depth.pt`（重み） | `50251e379e9c9c40177703b2b762b218ba24d861e58a4e572d3ea98ed748b4c9` |
| `vehicle-edge-deployment.json`（実行時の設定） | `4d9a7811cd0d7eaea9892537be2a1bbc7031f0e3dcc9ab949ac7acc867104088` |
