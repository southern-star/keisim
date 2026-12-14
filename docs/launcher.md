# KeiBench ランチャー（テストをボタンで始める）

`scripts/evaluate.py` の走行を、コマンドではなく窓のボタンで始めて止めるための道具です（`scripts/launcher.py`）。
Python 付属の Tk だけで動くので、入れるものはありません。

## 起動

- Windows: リポジトリの一番上の `launcher.cmd` をダブルクリックする。
- コマンドから: `uv run scripts/launcher.py`

## 画面

| 場所 | 中身 |
|---|---|
| プリセット | よく使う走らせ方をフォームに入れる（下の表）。押したあとで個々の項目を変えられる。「既定に戻す」は evaluate.py の既定の状態 |
| タブ「走らせる」 | 運転するもの（expert / model / onnx / remote）、Pi のアドレス、ONNX ファイル、リグ、実時間、窓で見る、シャドー、カメラの描画、結果のファイルなど |
| タブ「コースと町」 | コース（スイート）、ルートの選択（何も選ばなければ全部）、実在の町（OSM）、町の種類（道路の種類: roadtypes、suburban、bigjunction など）、天気、混雑、最大ステップ数、路面・歩行者・信号灯の描き方 |
| タブ「安全層」 | brake_hold、red_hold、start_hold、yield_hold（値を空にすると既定の値） |
| タブ「交通」 | 横断歩道、自転車、路上駐車、飛び出しなど |
| タブ「その他」 | 上のタブにない evaluate.py のオプションすべて。evaluate.py にあとから足したオプションも、ここに自動で出る |
| コマンドの行 | フォームから作ったコマンド。「コピー」で PowerShell に貼って同じ走行ができる。値の誤り（数でないなど）は、その下に赤字で出て、開始できない |
| 開始 / 停止 | 停止は evaluate.py と、それが起動したもの（KeiView の node と Chrome）をすべて止める。evaluate.py は 1 ルート終わるたびに、それまでの結果を `<結果のファイル>.partial.json` に書くので、止めたりエラーで終わったりした走行も、終わったルートの結果が残る（ランチャーは「途中までの結果」として要点を出す）。最後まで走ると、いつもの結果のファイルを書いて `.partial.json` は消える。Pi のサーバーはそのまま次の走行を受ける |
| Pi の接続確認 | `scripts/pi_check.py` をフォームの Pi のアドレス（と ONNX ファイル）で走らせる |
| 進み具合と結果 | 終わったルートの数のバーと、今のルートの経過時間（実時間なら 1 ルートの最長時間も）。終わると、結果のファイルの要点（完走、DS、違反、返事の遅れ、往復の時間、Pi と Hailo の温度、シャドーの差）が出る。出力はその下にそのまま出る |

各項目にマウスを乗せると、evaluate.py のそのオプションの説明と既定の値が出ます。項目の右の灰色の字が、コマンドのオプション名です。
選択肢には日本語の説明が付きます（例: 運転するもの「remote — Raspberry Pi で推論」）。コマンドに入るのは先頭の値だけです。
コースの説明（ルートの数、町の種類、長さ、実時間での 1 ルートの最長時間、路上駐車などの特徴）は evaluate.py の設定から作るので、コースが増えてもそのまま出ます。

| 運転するもの | 中身 |
|---|---|
| expert | お手本の運転。シミュレーターが正解（周りの車、信号、経路）を知っていて運転する。モデルは使わない |
| model | PC で PyTorch のモデル（`.pt` のチェックポイント、`--ckpt`）。torch が要る |
| onnx | PC の CPU で ONNX のモデル（`--onnx`）。Pi に載せるのと同じファイルを PC で回す |
| remote | Raspberry Pi で推論。PC は画像を送って、Pi のサーバー（今は Hailo 版の Mc）が返す操作量で走る |

## プリセット（KeiPilot Mc）

| ボタン | 中身 |
|---|---|
| Pi・実時間（KeiView） | Pi（`tcp://192.168.50.2:5555`）、`wide_narrow`、Mc の安全層、KeiView、`--realtime`。H5 と同じ条件（20 ルートで約 65 分） |
| Pi・実時間で見る（1 ルート） | 上に `--view 5` と 1000:9000 だけ |
| Pi・ロックステップ + シャドー | Pi、`wide_narrow`、Mc の安全層、`--shadow --onnx runs/keipilot_mc_drive.onnx --onnx_threads 2`。H4 と同じ条件 |
| PC の ONNX | `--agent onnx --onnx runs/keipilot_mc.onnx`、`wide_narrow`、Mc の安全層（Pi なし） |

Mc の安全層は `--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10` です。

## 細かい振る舞い

- ルートを選んで結果のファイルを空にしておくと、`runs/launcher/<日時>.json` に書く（evaluate.py は、ルートを選んだ走行に `--out` を求めるため）。フォームの欄は空のまま。
- フォームの中身は `runs/launcher.json` に残り、次に開いたときに戻る。
- KeiView の Chrome: 環境変数 `CHROME` がなければ、見つかった Chrome を渡す（`Program Files (x86)` にあっても動く）。
- 実時間の走行では、PC の 1 ステップが 0.1 秒に間に合わないことがある。走らせている間は、PC でほかの重い作業をしない。
- テスト: `uv run pytest tests/test_launcher.py`（窓は開かない。フォームとコマンドの対応、evaluate.py の既定との一致、停止で子のプロセスまで止まること、結果の要点）。
