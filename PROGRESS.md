# PROGRESS.md — KeiPilot on Raspberry Pi 5（PILS）

設計図: `KeiPilot_RasPi_Handoff.md`（`main` の fbff447 を読んで書かれたもの）。手順と表は `docs/raspi.md`。
作業ブランチ: `raspi/pils`（fbff447 から。まだコミットしていない。ブランチと PR の扱いは未定）。新しい記録を上に足す。
機械: Windows 機は Core i5-7300HQ / GTX 1050 Ti / Windows 10。Pi は Raspberry Pi 5 4 GB / Debian 13 / アクティブクーラー。有線直結（PC 192.168.50.1、Pi 192.168.50.2）。

Hailo-8L の段階（H0〜）: 設計図は `docs/raspi_hailo_design.md`（`main` の e7e22d1）。作業ブランチは `raspi/hailo`（`main` の 54cc98e から）。
開発の Linux 機は Core i5-10400F / 32 GB / RTX 3060 12 GB / Ubuntu 22.04（DFC 用）。Linux 機から Pi へは家の LAN（Wi-Fi）で入る。閉ループの PC は Windows 機のまま。

## 2026-12-16 ダッシュボード D5: 自動起動と CPU だけの構成（通過）

**再起動の確認**: Pi を再起動し、画面に触らずに待った。2 分後の時点で「PC 待ち」が全画面で出ていた。

| 見たもの | 結果 |
|---|---|
| `keipilot-server`、`keidash`、`keidash-kiosk` | 3 つとも自動で起動。走行 2 本のあとも再起動（落ちて開き直し）は 0 回 |
| `ai-hat-drive` | サービスは止まったまま（`disabled`）。前の全画面表示も出ない |
| ポート | 0.0.0.0:5555（`act`）、127.0.0.1:5556（テレメトリ）、127.0.0.1:8090（画面） |
| 優先度 | `pi_dash.py` と Chromium の全プロセスが `SCHED_IDLE` |
| 画面の切り替わり | PC 待ち → まもなく開始 → 走行中 → PC 待ち（前回 1000:9000 の 1,868 ステップ、16.7 ms つき） |

再起動後の走行（Hailo、1000:9000、実時間、KeiView、README 5 章の安全層。中央値 / p95 / 最大 [ms]）:

| 走行 | 1 ティック | Pi `ms.total` | 往復 | `render_miss` | PC の 1 ステップ（中央値 / p95） | 終わりの温度 |
|---|---|---|---|---:|---|---|
| 1 本目（走行中に画面を 6 枚撮った） | 100 % | 16.7 / **18.9** / 41.1 | 26.7 / 36.8 / 96.8 | 31 | 75.7 / 90.4 | 48.8 °C |
| 2 本目（撮らない） | 100 % | 16.6 / **18.9** / 35.1 | 26.1 / 35.2 / 71.0 | 37 | 81.9 / 94.2 | 51.6 °C |
| 参考: D4 のあり（2 本） | 100 % | 16.5〜16.6 / 18.5〜18.8 / 37.0 | 22.5〜23.2 / 28.9〜29.3 / 59.0 | 4〜8 | 63.3〜66.0 / 70.6〜77.4 | 50〜52 °C |

- どちらも完走、DS 1.00、違反なし、`throttled` 0x0。Pi の処理時間は D4 と同じ。
- **往復と `render_miss` は D4 より悪い**。延びたのは Pi の外（PC の 1 ステップと、往復から Pi の分を引いた残り）。画面を撮らなくても同じだった。
  2 本目の直後に見ると、PC で iCloud 写真が 4 コアのうち約 1.4 コアを使っていた。走行中の使用量は測っていないので、原因とは言い切れない。

**入れ方**（`deploy/pi/dash.sh on|off|status`、sudo は要らない）: `off` のあとの設定ファイルは、入れる前と中身がまったく同じ。`on` を 2 回続けても結果は変わらない。

**CPU だけの構成**（`--onnx runs/keipilot_mc_drive.onnx --threads 4`、ほかの条件は同じ。各 2 本、値は 2 本の幅）:

| ダッシュボード | 2 / 3 ティック | Pi `ms.total`（中央値 / p95） | Chromium の CPU | 描かれるまで（中央値 / p95） |
|---|---|---|---|---|
| なし | 61.0〜62.2 % / 37.5〜39.0 % | 132.4〜132.6 / 134.5〜134.9 | — | — |
| あり（補間あり） | 残り / 45.3〜45.5 % | 138.6〜138.7 / 142.7〜142.9 | 0.18 コア | 44 / 54〜56 |
| あり（補間なし） | 残り / **41.8〜42.5 %** | 135.6〜136.9 / 138.9〜140.4 | 0.10 コア | 43 / 52〜54 |
| あり（補間なし、毎秒 3 回） | 残り / 41.2〜41.7 % | 134.7〜134.9 / 138.3〜138.7 | 0.05 コア | 71〜72 / 187 |

- 8 本とも完走、違反なし、`throttled` 0x0、終わりの温度 67.5〜70.3 °C。
- **影響は残る**: 補間なしでも、中央値で 3〜4 ms、3 ティックの割合で 3〜5 ポイント増える。推論だけで約 3.1 コアを使い続けるため。成績を比べる走行では `dash.sh off` にする。
- 毎秒 3 回に落としても差は 1〜2 ms 程度で、表示の遅れは p95 187 ms に延びる。そこで既定は「CPU だけなら補間なし、回数はそのまま」にした。
  計測は `?tween=0` を付けて行った。自動で切れることはブラウザで確かめたが、その形での走行は測っていない。

設計図からの違い:

- 画面は、デスクトップの自動起動からユーザーユニット（`keidash-kiosk`）を始める形にした。優先度の指定と、落ちたときの開き直しのため。
- `keipilot-server` の元のユニットは書き換えず、`--telemetry` を足す差分ファイル（drop-in）を置いた。
- `.gitattributes` で `deploy/pi/` の改行を LF に固定した（Windows から送っても動くように）。

Pi に残っているもの: `~/.config/autostart/ai-hat-drive.desktop` は中身を変えずに `~/.config/autostart-off/` へ移してある。
差し替える前の 3 ファイル（`remote.py`、`safety.py`、`pi_server.py`）は `~/keisim-before-dash.tgz`。計測に使った `~/keisim-dash` はもう使っていない。

していないこと: 長時間（数時間）の連続表示。画面のケーブルを抜き差ししたときの動き。実際の走行での譲り保持と、赤と右矢印の表示（見本だけ）。

## 2026-12-16 ダッシュボード D4: 残りの表示、記録と再生（通過）

足したもの（`keipilot/dash/index.html`、`scripts/pi_dash.py`。サーバー側とプロトコルは D1 のまま）:

- 速度と目標 [km/h]。安全層が目標を下げているときは、モデルが出した値も「モデルは 36 km/h」と出す。
- ナビの矢印（`command`）、信号の読み（`tl` と、その `tl_probs`。5 クラス目は赤と右矢印）、真上から見た経路（10 点、20 m 先まで）。
- 安全層のランプ: ブレーキ保持（BrakeHold）、赤信号保持（RedHold。`start_hold` だけでも）、譲り保持（YieldHold）。使っていなければ「なし」、ほかは「待機」か「作動中」（`held`）。
- 処理時間の内訳（Hailo、CPU、前後）と更新回数。どれも直近 2 秒の値（時間は中央値）。CPU だけの構成では推論を 1 行で出す。
- `--record FILE`: サーバーのメッセージを 1 行 1 JSON で残す（同じ名前のファイルには上書きしない。書けなくなっても表示は続く）。
  `--replay FILE`: 元の間隔で流し、終わると最初から繰り返す。

設計図からの違い: 再生の間隔は最大 10 秒（サーバーの停止や時計の補正で止まらないように）。文字の更新はおよそ 10 回/秒まで（70 ms より短い間隔では変えない）。

計測（条件は D3 と同じ。画面側は SCHED_IDLE、走行は 1000:9000 を実時間で。中央値 / p95 / 最大 [ms]）:

| 走行（順） | 1 ティック | Pi `ms.total` | うち tail | 往復 | `render_miss` | Chromium の CPU |
|---|---|---|---|---|---|---|
| あり 1 | 100 % | 16.5 / **18.8** / 34.2 | 9.8 / 11.6 / 26.9 | 22.5 / 28.9 / 59.0 | 4 | 0.20 |
| なし 1 | 100 % | 16.1 / 17.9 / 32.5 | 9.6 / 10.9 / 25.6 | 22.6 / 28.2 / 69.8 | 6 | — |
| あり 2 | 100 % | 16.6 / **18.5** / 37.0 | 9.9 / 11.4 / 30.2 | 23.2 / 29.3 / 54.0 | 8 | 0.20 |
| なし 2 | 100 % | 17.4 / 18.0 / 33.9 | 10.5 / 10.9 / 26.8 | 22.7 / 28.8 / 61.8 | 4 | — |
| あり、記録しながら | 100 % | 16.7 / **18.8** / 35.4 | 10.0 / 11.7 / 26.3 | 25.2 / 29.8 / 62.2 | 5 | 0.20 |

- p95 の増加は +0.9、+0.6、+0.9 ms（基準は 3 ms 以内）。どの走行も完走、DS 1.00、違反なし。
- 表示の遅れ: 描くフレームまで中央値 5.3〜5.9 ms、p95 18.8〜19.9 ms、最大 35 ms。
- `pi_dash.py` の CPU は 0.4 % コア（記録しながらでも同じ）。走行の終わりの温度は、あり 50〜52 °C、なし 48 °C、`throttled` 0x0。
- 休みなく続けて送る `pi_check.py`（100 回）では、p95 がなし 19.4〜19.5 ms に対して、あり 20.6〜23.2 ms と差が大きい。10 Hz の走行の数字ではない。

記録と再生: 記録は 2,242 行、2.3 MB（約 4 分）。走行の 1,869 ステップが抜けなく入っていた。Pi の上で再生し、元の時刻からのずれは 0.1 秒以内。
この走行で作動したのは、ブレーキ保持 27 ステップ、赤信号保持 455 ステップ。**譲り保持は一度も作動せず**、ランプは見本（`--demo`）でだけ確かめた。赤と右矢印の表示も見本だけ。

計測のあとに直したもの（計測はし直していない）: ランプは、解除のあとも 0.5 秒ついたままだったのを、解除と同時に消えるようにした（1 ステップだけの作動は 0.3 秒つける）。100 % の数字が枠より広いのも直した。

テスト: `tests/test_pi_dash.py` 8 本（記録と再生、更新回数、記録の失敗）と `tests/test_telemetry.py` 8 本が PC で通った。Pi では `test_pi_dash.py` の 8 本。
画面は 1024×600、800×480、1280×720、1920×1080、600×1024 で描いて、はみ出しがないことを見た。

実際の走行（上の「記録しながら」）を PC で再生した画面。ブレーキ保持と、赤信号保持:
![](docs/raspi/dash_drive.png)
![](docs/raspi/dash_drive_red.png)

Pi の状態: 元のサーバーと元の全画面ブラウザに戻した。D4 版は `~/keisim-dash` に置いてある。

## 2026-12-16 ダッシュボード D3: 実機と影響の計測（画面側を SCHED_IDLE にして通過）

D2 の絵の方向は本人の了承をもらった。Pi の画面（1024×600）に D2 のダッシュボードを全画面で映し、実時間の 1000:9000 を、ありとなしを混ぜて 11 本走らせた。

条件: Hailo の構成（`keipilot_mc_drive`、tail 4 スレッド。「1 コアに固定」だけ 3 スレッド）、`--renderer keiview`、README 5 章の安全層、`ai-hat-drive` は停止。
「なし」は D0 と同じ状態（元のサーバー、接続できない画面の Chromium）。「あり」は D1 版のサーバー（`--telemetry`）、`pi_dash.py`、全画面の Chromium。
Pi の時間は中央値 / p95 / 最大 [ms]。CPU は前後の差から（1.0 = 1 コア）。

| 走行（順） | 1 ティック | Pi `ms.total` | うち tail | 往復 | `render_miss` | Chromium の CPU |
|---|---|---|---|---|---|---|
| あり 1 | 100 % | 18.2 / **23.2** / 42.1 | 10.1 / 14.9 / 32.9 | 24.8 / 31.9 / 54.7 | 4 | 0.19 |
| なし 1 | 100 % | 16.1 / 18.0 / 40.4 | 9.6 / 11.0 / 33.5 | 22.3 / 28.0 / 57.1 | 7 | — |
| あり 2 | 100 % | 16.9 / **21.0** / 33.7 | 10.1 / 14.1 / 26.8 | 24.1 / 34.5 / 56.4 | 6 | 0.17 |
| なし 2 | 100 % | 17.5 / 17.9 / 40.0 | 10.6 / 10.9 / 29.1 | 25.3 / 30.0 / 51.6 | 6 | — |
| 5 Hz に落とす | 100 % | 16.6 / 20.2 / 32.6 | 9.8 / 13.2 / 25.9 | 25.2 / 30.3 / 51.2 | 6 | 0.14 |
| 補間をやめる（`?tween=0`） | 100 % | 16.4 / 18.4 / 33.8 | 9.8 / 11.3 / 26.8 | 22.3 / 27.4 / 46.5 | 5 | 0.07 |
| **SCHED_IDLE 1** | 100 % | 16.6 / **18.5** / 31.4 | 9.9 / 11.4 / 24.5 | 21.9 / 27.6 / 47.9 | 5 | 0.16 |
| 1 コアに固定（推論は 3 コア） | 100 % | 18.2 / 20.4 / 44.3 | 11.5 / 13.2 / 35.5 | 23.7 / 28.6 / 51.4 | 4 | 0.18 |
| **SCHED_IDLE 2** | 100 % | 16.7 / **19.3** / 37.1 | 10.0 / 12.2 / 30.1 | 22.2 / 27.0 / 51.7 | 8 | 0.16 |
| なし 3 | 100 % | 16.1 / 18.0 / 34.7 | 9.6 / 11.0 / 23.8 | 24.7 / 29.1 / 51.5 | 63 | — |
| **SCHED_IDLE 3** | 100 % | 16.5 / **19.3** / 36.2 | 9.8 / 12.1 / 29.1 | 22.0 / 27.5 / 59.4 | 243 | 0.13 |

どの走行も完走、DS 1.00、違反なし。

通過条件:

- 遅れ 1 ティックが 99 % 以上: どの構成も 100 %。
- `ms.total` の p95 の増加が 3 ms 以内: **そのままでは満たせなかった**（なし 3 本の平均 18.0 ms に対して、1 回目は +5.2 ms で超過、2 回目は +3.0 ms でぎりぎり）。延びたのは CPU の 4 コアを全部使う tail で、head（Hailo）はほぼ変わらない。
  `pi_dash.py` と Chromium を `CPUSchedulingPolicy=idle`（SCHED_IDLE）で動かすと +0.5、+1.3、+1.3 ms になり、満たした。
- 表示の遅れ（サーバーの `t` から）: SCHED_IDLE で、ページに届くまで中央値 0.9 ms、描くフレームまで 5.4〜5.7 ms、p95 18.6〜19.8 ms、最大 36 ms（目安は中央値 50 ms 以内）。

決めたこと: **画面側は SCHED_IDLE で動かす**。設計図の 2 つの対策（5 Hz、1 コアに固定）より p95 が小さく、動きもなめらかなまま。`?tween=0`（補間なし）は、CPU だけの構成（D5）の予備に残す。

そのほか:

- `pi_dash.py` の CPU は 0.4 % コア、labwc は 2.5 % コア（なしのときは 0）。走行の終わりの温度は、あり 50〜54 °C、なし 50〜51 °C、Hailo はどちらも 36〜39 °C。`throttled` は 0x0。
- D1 で 1 回だけ出た 294 ms は、今回の 11 本と `pi_check.py` では出なかった（最大 44.3 ms）。
- 最後の 2 本の `render_miss`（63 と 243）は PC の描画の数字で、ダッシュボードなしの走行でも増えている。PC では iCloud 写真が約 1.4 コアを使っていた。
- Chromium の翻訳の案内が画面の右上に重なった。`--disable-features=Translate` では消えず、ページに `translate="no"` と `google: notranslate` を書いて消えた。
- 計測を始める前に Pi の電源が一度切れたが、本人が電源を誤って抜いたもの。ファイルは無事で、計測はすべてそのあとに行った。

実機の画面（走行中、右折）: ![](docs/raspi/dash_pi.png)

Pi の状態: 元のサーバーと元の全画面ブラウザに戻した。D2 版は `~/keisim-dash` に置いてある。

## 2026-12-16 ダッシュボード D2: 最小の画面

作ったもの（Pi にはまだ置いていない。開発機の `--demo` で確かめた）:

- `scripts/pi_dash.py`: テレメトリを SUB で受けて最新の 1 通だけを持ち、`/` でページ、`/events` で SSE を配る。既定は `127.0.0.1:8090`。
  `--demo [run | wait | down]` で、作り物の走り（省くと 3 つの画面を順に）を流す。`--sub`、`--steer_ratio`（既定は最大の舵で 450°）、`--max_hz`（既定 20）。
- `keipilot/dash/index.html`: 1 ファイル。外から何も読み込まない。動かすのは `transform` と `opacity` だけ。
- どの画面を出すかは `pi_dash.py` が決める。走行中、待機中（PC 待ち、走行の準備中、PC からの入力が 5 秒止まった）、サーバー停止（3 秒何も来ない）。
  ページが `pi_dash.py` とつながらないときは、ページ自身がそう表示して、自動でつなぎ直す。

| 走行中 | 待機中 | サーバー停止 |
|---|---|---|
| ![](docs/raspi/dash_run.png) | ![](docs/raspi/dash_wait.png) | ![](docs/raspi/dash_down.png) |

確かめたこと:

- `tests/test_pi_dash.py` の 5 件（`--demo` の `/` が 200、`/events` の最初のイベント、画面の切り替わり、角度、本物の PUB からの受信とサーバーの起動し直し）と `tests/test_telemetry.py` の 8 件が PC で通った。
- Chrome で、ハンドルの書き換えは 1 秒に 10.0 回（データの頻度どおり）。1024×600、800×480、1280×720、1920×1080、600×1024 で、文字のはみ出しなし。
- `pi_dash.py` を止めるとページに「表示サーバーに接続できません」と出て、起動し直すと自動で戻る。

設計図に足したもの:

- 切れ量の棒（左いっぱい〜右いっぱい）。左 346° はハンドルの絵だけだと右 14° に見え、左 142° と右 242° もほぼ同じに見えるため。

走らせていないもの: Pi の Chromium での表示と、運転への影響の計測（D3）。

## 2026-12-16 ダッシュボード D1: テレメトリ（通過条件を満たした）

本人の返事: 画面の切り替えは案 A（`pi_dash.py` は 8090 番。keisim 側の自動起動を足し、`ai-hat-drive.desktop` は中身を変えずに自動起動のフォルダーの外へ移す）。実際に切り替えるのは D5。

作ったもの:

- `keipilot/telemetry.py`（新規）: `step` と `status` の組み立て、`Publisher`（ZeroMQ PUB、`NOBLOCK`、`SNDHWM` 8、例外は最初の 1 回だけログに出して捨てる）、仮想ハンドルの角度の換算（既定は #138 と同じ、最大の舵で 450°）。
- `keipilot/remote.py`: `AgentServer.last_act`（直前の要求が `act` なら、その中身）、`on_health`（温度を読むスレッドから呼ぶ）、`serve(after_reply=…)`（返事を送ったあとに呼ぶ）。PC への返事は変えていない。
- `keipilot/safety.py`: `apply_safety` が `p["held"]` に、目標をモデルより下げた層を記録する。
- `scripts/pi_server.py --telemetry [ADDR]`: 既定は無効。ADDR を省くと `tcp://127.0.0.1:5556`。番号が使われているなどで開けないときは、テレメトリなしで動く。

テスト（`tests/test_telemetry.py`、8 件）:

- テレメトリあり・なしで、返事のフレームが同じ（時刻で決まる `ms` の値と `health` を除く）。代役のエージェントで 400 ステップ、本物の Mc で 8 ステップ。
- 受け手がいないとき、つないだまま読まないとき、送信が毎回失敗するときも、サーバーは答え続ける。
- `held` を足す前の式と、5,000 通りの入力で目標速度が完全に一致する。
- PC: `test_telemetry.py`、`test_remote.py`、`test_onnx_agent.py` の 20 件が通った。`test_hailo_agent.py` は PC に `onnx` がないので走らない。
- Pi（`.venv-hailo`）: `test_telemetry.py`、`test_hailo_agent.py`（Hailo の実物を含む）、`test_remote.py` の 18 件が通った。

Pi の実機（Hailo の構成、tail 4 スレッド、`ai-hat-drive` は停止、`--telemetry` つき）:

| | D0 の基準値（2 回） | D1（受け手 1 つ） |
|---|---|---|
| 1000:9000 実時間: 遅れ 1 ティック | 100 % / 100 % | 1865 / 1865（100 %） |
| Pi `ms.total` 中央値 / p95 / 最大 | 16.0 / 17.8 / 37.2、16.0 / 17.8 / 36.1 ms | 16.0 / 17.9 / 33.4 ms |
| 往復 中央値 / p95 | 25.0 / 34.4、23.2 / 29.0 ms | 25.9 / 34.3 ms |
| `render_miss`（PC の描画） | 21 / 1868、8 / 1866 | 45 / 1866 |
| 結果 | 完走、違反なし | 完走、違反なし |

- `step` は 1,866 通すべて届いた（抜けなし、1 通 約 1.1 KB）。届くまでの時間は中央値 0.4 ms、p95 3.9 ms、最大 7.9 ms。
- 1 通を投げる時間は、Pi で中央値 0.09 ms、p95 0.13 ms、最大 0.52 ms。返事のあとなので `ms.total` にも往復にも入らない。
- `held` はこの走行で BrakeHold 26、RedHold 455、YieldHold 0 ステップ。
- `pi_check.py`: PC（`raspi/dash`）と Pi のコードは `8cdc06ace209` で一致。`main` と `pils/launcher` は `1f0599ee1ac5` のままなので、Pi を入れ替えると、そちらからは不一致と出る（通信仕様は同じなので走る。上の走行の PC 側は `pils/launcher`）。
- 分からなかったこと: D1 版を最初に起動した直後の `pi_check.py --n 100` で、Pi の `ms.total` が 1 回だけ 294 ms になった。サーバーを起動し直しても、その後の約 2,000 回の `act` でも再現しなかった。D3 の計測でも最大値を見る。

Pi の状態: D1 版は `~/keisim-dash` に置いただけ。5555 番で動いているのは、元の `~/keisim` の `keipilot-server`（`1f0599ee1ac5`、テレメトリなし）のまま。

## 2026-12-16 ダッシュボード D0: 調査と基準値（Pi の設定は何も変えていない）

設計図は「KeiPilot Pi ダッシュボード（仮称 KeiDash）設計図」（`main` の 25c4dba を読んで書かれたもの）。作業ブランチは `raspi/dash`（`main` の ab54571 から）。
計測は Windows 機の `pils/launcher`（29e01c0）で行った。サーバーのコード（`CODE_FILES`）は `main` と同じで、PC と Pi のハッシュはどちらも `1f0599ee1ac5`。

全画面ブラウザ:

- 起動元は `~/.config/autostart/ai-hat-drive.desktop`（labwc のデスクトップの自動起動）。`~/ai-hat-drive/deploy/kiosk.sh` を呼ぶ。systemd の `ai-hat-drive.service` とは別なので、サービスを無効にしても立ち上がる。
- `kiosk.sh` は `http://127.0.0.1:8080/api/status` を最長約 40 回（1 秒おき）待ってから、Chromium で `http://127.0.0.1:8080` を開く。
  主なフラグは `--kiosk --incognito --no-first-run --noerrdialogs --disable-session-crashed-bubble --lang=ja --password-store=basic --user-data-dir=$XDG_RUNTIME_DIR/ai-hat-drive-chromium --app=…`。
- 8080 番は `ai-hat-drive` の画面の番号。そのサーバーは止めてあるので、画面は「This site can't be reached」（`ERR_CONNECTION_REFUSED`）のまま。
- 画面は HDMI-A-2、1024×600、横向き、60 Hz。タッチ（`wch.cn USB2IIC_CTP_CONTROL`）とマウスがある。
  `~/.config/labwc/rc.xml` のタッチの割り当て先は HDMI-A-1 で、今つながっている HDMI-A-2 と違う。タッチの位置が合うかは確かめていない。
- Chromium 152、Wayland。`chrome://gpu` は Compositing、Rasterization、Canvas、WebGL とも Hardware accelerated（V3D 7.1.7、Mesa 26.2.2）。
  全画面のブラウザそのものではなく、別プロファイルで一時的に開いた Chromium で読んだ。

基準値（ダッシュボードなし。Hailo の構成、`keipilot_mc_drive`、tail 4 スレッド、`ai-hat-drive` は停止。接続できない画面の Chromium は開いたまま）:

| | `pi_check.py --n 100` | 1000:9000 実時間 1 回目 | 2 回目 |
|---|---|---|---|
| 遅れ 1 ティックの割合 | — | 1867 / 1867（100 %） | 1865 / 1865（100 %） |
| Pi `ms.total` 中央値 / p95 / 最大 | 16.1 / 19.3 / 22.0 ms | 16.0 / 17.8 / 37.2 ms | 16.0 / 17.8 / 36.1 ms |
| うち head 中央値 / p95 | 5.2 / 8.4 ms | 5.1 / 5.3 ms | 5.2 / 5.3 ms |
| うち tail 中央値 / p95 | 9.4 / 9.7 ms | 9.5 / 10.8 ms | 9.5 / 10.9 ms |
| 往復 中央値 / p95 / 最大 | 21.9 / 27.3 / 29.0 ms | 25.0 / 34.4 / 504.6 ms | 23.2 / 29.0 / 59.9 ms |
| `render_miss` | — | 21 / 1868 | 8 / 1866 |
| Pi / Hailo の温度（最後） | 43.3 / 30.5 °C | 44.4 / 32.5 °C | 49.4 / 34.3 °C |
| `pi_server.py` の CPU（前後の差） | — | 1.1 コア分 | 1.1 コア分 |
| 全画面 Chromium の CPU（同上） | — | 0.1 % 未満 | 0.1 % 未満 |
| 結果 | — | 完走、DS 1.00、違反なし | 完走、DS 1.00、違反なし |

- 走行は `--renderer keiview --realtime --rig wide_narrow` に README 5 章の安全層（`--brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10`）。`--view` なし。
- 1 回目の往復の最大 504.6 ms は、同じ走行の Pi の最大が 37.2 ms なので、Pi の推論の外（PC か通信）で起きている。計測中、PC では iCloud 写真が約 1.4 コアを使っていた。
- D3 の基準は、この表から「1 ティックが 99 % 以上、走行の `ms.total` の p95 が 20.8 ms 以内」になる。

設計図と違っていたところ:

- `ai-hat-drive.service` は無効（disabled、2026-12-11 に本人の判断で）。再起動しても立ち上がらない。
- Hailo 版の `pi_server.py` は、ユーザーサービス `keipilot-server` として起動時に立ち上がる（設計図 7 章の 5 は済み）。`--telemetry` を使うときは、このユニットの `ExecStart` を変える。
- 8080 番は `ai-hat-drive` のものなので、`pi_dash.py` の既定は 8090 番にする案。
- KeiView の画面には、すでに仮想のハンドルと棒がある（#138、最大の舵で 450°、ロックトゥロック 2.5 回転）。ステアリング比 15（516°）ではなく、これに合わせる案（比で約 13.1）。
- Pi の `~/keisim` は git のリポジトリではない（ファイルを送って置いたもの）。`pidstat` は入っていないので、CPU は `/proc` の差で測る。

## 2026-12-10 H6: やらない（Hailo の段階はここまで）

本人の判断で H6（`ai-hat-drive` の YOLO と同じ Hailo で同時に動かす）はやらない。Hailo-8L の段階は H5 で終わり。

- `ai-hat-drive` と Hailo を共用するには、両方が HailoRT のマルチプロセスのサービス経由で Hailo を開く必要がある。
  `ai-hat-drive` がそうなっているかは確かめていない（Pi に Wi-Fi でつながらなかった）。
- 終わったときの Pi:
  - Hailo 版の `pi_server.py` が 5555 番で動いている（`setsid nohup`、コード `1f0599ee1ac5`）。
  - `ai-hat-drive.service` は止まったまま。自動起動（enabled）のままなので、Pi を再起動すると立ち上がり、Hailo を取り合う。
  - Hailo 版のサーバーも再起動では立ち上がらない。立ち上げ方は docs/raspi.md の H4 の節にある。

## 2026-12-10 H5: 実時間（遅れはすべて 1 ティック。完走 19 / 20、違反なし。締めた）

本人の判断で、この結果で H5 を締めた（完走しなかった 1004:9001 は、expert も進めなかった打ち切りなので回し直さない）。

結果:

- **効いた返事 37,915 回のすべてが 1 ティック遅れ（100 %）**。基準の 95 % を満たした。
- 違反はなかった。
- 完走は 19 / 20。完走しなかった 1004:9001 は、前の車が動かず、expert も進めなかった打ち切りだった（`expert_go_s` 0）。詳しくは下に書く。

やったこと:

- Pi の `health`（1 秒に 1 回、`act` の返事に付く）に、Hailo のチップの温度 `hailo_c` を足した。
  - `HailoHead.temperature()`: サーバーが握っている VDevice の物理デバイスから、`get_chip_temperature()` の 2 つのセンサーの高いほうを読む。
    サーバーが Hailo を握っている間は、別のプロセスから `Device()` を開けない。
  - `HailoAgent.health()` → `{"hailo_c": …}`（fp32 の代わりの head では `{}`）。
  - `AgentServer` は、エージェントが `health()` を持っていれば、その値も混ぜる。読み取りに失敗しても、その分を外すだけでサーバーは止まらない。
  - `evaluate.py --view` に Hailo の温度を出す。
  - テストを足した: `tests/test_hailo_agent.py`。混ぜ方と、失敗したときに外れることを確かめる。Pi では本物の温度が 0〜125 °C に入ることを確かめる。
  - Pi で、推論しながら別スレッドで 1 秒に 20 回（サーバーの 20 倍）読んだ。500 回の推論の間に 162 回読み、失敗は 0。
    推論の時間は、読まないとき 14.81 / 18.51 ms、読むとき 14.77 / 17.06 ms（中央値 / p95）で変わらなかった。Hailo は 30.3〜30.7 °C。
- `hello` の `code` は `1f0599ee1ac5` に変わった。本人の了承で H4 の記録といっしょにコミットして push し（`d9d74e9`）、Windows 機で取り込んでもらった。
- Windows 機（有線）で `pi_check.py` と、test スイート 20 ルートの実時間を走らせてもらった（`--renderer keiview --realtime`、`--view` なし、M5 と同じ条件）。
  結果は `runs/eval/keipilot_mc_drive_hailo_pi_hold_red_start_yh_4_1_3.5_4_0.5_0.5_10_test_keiview_rt.json`、`runs/hailo/h5_pi_check.json`。

M5 の 2 つ（Pi の CPU）と並べる:

| | Mc（M5、CPU） | Mc drive（M5 のあと、CPU） | **Mc drive（H5、Hailo）** |
|---|---:|---:|---:|
| 完走 | 20 / 20 | 19 / 20 | **19 / 20** |
| DS / 違反 | 1.000 / なし | 0.956 / なし | **0.996 / なし** |
| 完走しなかったルート | — | 1002:9001（`blocked`、歩行者、`expert_go_s` 0） | 1004:9001（`timeout`、前の車、`expert_go_s` 0） |
| 平均速度 | 12.44 km/h | 11.96 km/h | 12.67 km/h |
| 信号の通過 | 101 | 97 | 100 |
| 壁時計 | 64.6 分 | 64.1 分 | 64.3 分 |
| 模擬時間 / 壁時計 | 0.997 | 0.994 | 0.999 |
| **遅れ（効いた返事の割合）** | 2: 37 %、3: 63 % | 1: 0.1 %、2: 59 %、3: 41 %、4: 1 回 | **1: 100 %**（37,915 回） |
| 観測から車に渡るまで（中央値 / p95 / 最大） | 299.8 / 311 / 499 ms | 200.8 / 312 / 468 ms | **100.0 / 105.6 / 291 ms** |
| hold（新しい操作量がなかったティック） | 38.6 % | 29.0 % | **0** |
| 捨てた観測 | 38.6 % | 28.9 % | **0** |
| 最初の返事までの全制動 | 45 ティック | 41 ティック | 20 ティック（ルートごとに 1） |
| `act` の往復（中央値 / p95 / 最大） | 162.5 / 177 / 229 ms | 140.1 / 153 / 233 ms | **21.8 / 28.8 / 226 ms** |
| Pi の中（中央値 / p95） | 155.4 / 158.2 ms | 132.9 / 135.3 ms | **16.6 / 17.9 ms**（head 5.19、tail 9.92） |
| ネットワーク分（中央値 / p95） | 6.6 / 21.0 ms | 6.7 / 20.2 ms | 4.6 / 11.8 ms |
| PC の 1 ステップ（中央値 / p95） | 76.8 / 105 ms | 77.6 / 110 ms | 72.7 / 96.3 ms |
| KeiView の描画（中央値 / p95） | 47.2 / 67.2 ms | 47.6 / 66.9 ms | 44.6 / 61.5 ms |
| `render_miss` | 1,546（4.1 %） | 1,645（4.4 %） | 275（0.7 %） |
| Pi の温度 | 72.5 °C（終わり） | 69.2 °C（終わり） | 46.1〜51.0 °C（ルートの終わりごと） |
| Hailo の温度 | — | — | 31.5〜35.5 °C（同） |

- **遅れは設計図の目標どおり 1 ティックになった**。Pi は 1 ティック 100 ms のうち約 17 ms 働き、往復は約 22 ms。
  - 観測を捨てることも、前の操作量を保つこともなくなった。
  - 観測から車に渡るまでは、どのルートも中央値 100.0 ms。
  - 観測から車に渡るまでが一番長かったのは 1004:9001 の 291 ms と 1000:9000 の 267 ms。どちらも PC の 1 ステップがティックを越えたとき（同じ 291 ms と 267 ms）で、PC 側。
    ティックを越えたときは世界ごと待つので、遅れのティック数は 1 のまま。
  - `act` の往復の最大 226 ms は 1000:9000 の 1 回で、`net` の最大 206 ms と重なる（ネットワークか PC 側。Pi の中は最大 37 ms）。
- **完走しなかった 1004:9001**（RC 0.93、578.8 / 621 m、400 秒の打ち切り）:
  - 打ち切りの前の 90 秒のうち 82.7 秒は止まっていた。その間 expert も、ずっと「前の車」（`vehicle` 827 ステップ）を理由に止まる判断で、「進む」と判断したことは一度もない（`expert_go_s` 0、`cause: traffic`）。
  - 最後の交差点（4）の手前で、動かない車の後ろに並んだ形。交差点の中ではない（`standoff` ではない）。
  - それまでの赤信号待ちは 38.1 s、33.0 s、41.3 s。ほかの回（CPU の実時間 318 s、H4 のロックステップ 275 s、M5 316 s、どれも完走）と待ちが少しずつ違い、出会う交通が変わった。
  - CPU の実時間で止まった 1002:9001 と同じく、expert も進めなかった打ち切りで、モデルの判断の誤りではない。この回では 1002:9001 は完走した（140.9 s）。
- 両方の回で完走した 18 ルートのうち 17 ルートで、ルートの時間の差は CPU の実時間と 5 秒以内。違ったのは 1000:9000（Hailo 186.9 s、CPU 231.1 s、M5 の Mc 191.5 s）。
  交差点で止まっていた時間は 70.4 s と 73.9 s でほぼ同じなので、CPU の回はどこか別のところで遅れた（調べていない）。
- `render_miss` は 275（M5 の 2 つは約 1,600）。ルートあたり 0〜61 で、多いのは 1004:9001（61）、1001:9001（45）、1001:9003（38）。
  PC の 1 ステップと KeiView の描画も M5 より少し短かった。PC 側のことで、理由は調べていない。
- 温度: Pi は 46〜51 °C で、CPU だけのとき（69〜73 °C）より 20 °C 以上低い。Hailo は 31〜36 °C。
  `get_throttled` は 0xe0000（起動してからの印だけで、M5 と同じ）。走っている間の Pi のクロックは 1,900〜2,400 MHz。
- `pi_check.py`（Windows 機から有線、シャドーなし、50 回）:
  - 往復 21.1 / 24.1 ms、`net` 4.3 / 5.7 ms、Pi の中 16.5 / 19.5 ms（head 5.69、tail 9.39）。
  - `code` は同じ。元の ONNX との差は H4 と同じ（path 3.6 mm）。Hailo 29.9 °C。

設計図と違えたところ・気づいたこと:

- 結果は、Pi 経由で Wi-Fi で取ろうとしたが、Wi-Fi が混んでいて取れなかった（Linux 機からルーターまでの ping が平均 0.54 秒、Pi へは 6 割が落ちた）。本人がファイルを直接渡してくれた。
  Pi のサーバーのログ（`runs/hailo/h5_server.log`）は Pi に残したまま。ルートごとの温度は結果の JSON にある。
- H6（`ai-hat-drive` と同時に動かす）をやるかどうかは、H5 のあとに決める約束（`ai-hat-drive` はそれまで止めたまま）。

## 2026-12-10 H4: Pi のエージェントとロックステップ（基準を満たした: 20 / 20 完走、違反なし）

H3 の仮の基準は、数を見たうえで本人がそのまま本決まりにした（信号の一致 99 % 以上、`target_speed` の差の p95 0.5 m/s 以内、`path` の差の p95 0.3 m 以内）。

結果: test スイート 20 ルートのロックステップ（KeiSim の描画、有線の Windows 機から `--agent remote --shadow --onnx runs/keipilot_mc_drive.onnx`）で、**20 / 20 完走、DS 1.00、違反なし**。
完走しなかったルートはないので、`blocked_by` を見る必要はなかった。結果は `runs/eval/keipilot_mc_drive_hailo_pi_hold_red_start_yh_4_1_3.5_4_0.5_0.5_10_test.json`。

| 実行 | 完走 | DS | 違反 | 距離 | 平均速度 | 信号 | 壁時計 | Pi の 1 ステップ（中央値 / p95） |
|---|---|---|---|---|---|---|---|---|
| PC（ONNX、fp32、M3） | 20 / 20 | 1.00 | なし | 12.149 km | 12.68 km/h | 101 | 65 分 | — |
| Pi の CPU（fp32、M3） | 20 / 20 | 1.00 | なし | 12.149 km | 12.68 km/h | 101 | 145 分 | 158.1 / 161.9 ms |
| **Pi の Hailo（H4）** | **20 / 20** | **1.00** | **なし** | 12.148 km | 12.54 km/h | 101 | **82 分** | **17.8 / 19.1 ms** |

- ステップ数は 13 ルートで M3 の Pi（fp32）と同じ、6 ルートで 1〜7 ステップ違った。
- 1 ルートだけ大きく違った: **1001:9002** は 2,271 ステップ（M3 は 1,791、+48 秒）。
  - 交差点 17 の赤信号待ちが 12.6 秒（M3 は 10.2 秒）で、そのぶん交差点 12 で次の赤に捕まり 22.2 秒止まった。
  - expert もそこでは赤で止まる場面で（`red_light` 240 ステップ）、無駄な停止は 0.1 秒。量子化の小さな差が信号の周期とずれて広がったもので、運転の誤りではない。
    v0.10 の M3 でも同じルートがずれた。平均速度の差（12.54 と 12.68 km/h）はほぼこのルートのぶん。

シャドーの差（Pi の Hailo の返事と、同じ観測での Windows 機の fp32 の `OnnxAgent`）を H3 と並べる。
H3 は実機の Hailo、保留したフレームのうち KeiSim の 256 枚。H4 は 37,270 ステップで、中央値はルートごとの中央値の平均、p95 と最大はルートの中で一番大きいもの。

| | H3（保留フレーム） | H4（閉ループ） |
|---|---|---|
| 信号（`tl`）の一致 | 100 % | 99.93 %（25 ステップが違う） |
| `target_speed_raw` の差（中央値 / p95 / 最大） | 0.0014 / 0.022 / 0.22 m/s | 0.0024 / 0.040 / 1.83 m/s |
| `path` の差（ステップごとの一番離れた点。中央値 / p95 / 最大） | 0.006 / 0.033 / 0.17 m | 0.009 / 0.127 / 0.39 m |

- ルートごとの p95 の中央値は `path` 0.042 m、`target_speed_raw` 0.022 m/s で、H3 とほぼ同じ。`path` の p95 が大きいのは 1004:9002（0.127 m）と 1004:9000（0.093 m）。
- H3 の基準（path 0.3 m、target_speed_raw 0.5 m/s）の内側は **37,167 / 37,270 ステップ（99.72 %）**。外れた 103 ステップのうち:
  - `path` で外れたもの 2 ステップ（1003:9002 の 0.34 m と 0.33 m）
  - `target_speed_raw` で外れたもの 101 ステップ。そのうち 90 は 0.50〜0.55 m/s で、基準をわずかに越えたもの。最大は 1000:9003 の 1.83 m/s。
    1004:9003（39 ステップ）と 1001:9002（29 ステップ）にかたまっている。
- 安全層を通したあとの `target_speed` は、6 ルートで最大の差が 1 m/s を越えた（最大 10.0 m/s）。一方の安全層だけが止めたステップで、ルートごとの p95 は 0.054 m/s 以下。
  `stand_m` は最後まで同じだった。車を動かしたのは Pi の返事で、その結果が上の 20 / 20 完走、違反なし。

1 ステップの時間（ロックステップの 37,270 ステップ。ルートごとの中央値の平均 / 一番大きい p95）:

- Pi の中: 合計 17.84 / 19.13 ms（pre 1.29、head 5.28 / 5.35、tail 10.85 / 11.86、post 0.27）。M3 の CPU は 158.06 / 161.88 ms。終わりの Pi の温度は 48.3 °C（M3 は 66.4 °C）。
- 往復 55.7 / 71.2 ms、`net` 38.1 ms。M3（`net` 8.3 ms）より大きいのはシャドーのため。
  `--shadow` は Windows 機の fp32（Mc、2 スレッド）を Pi の返事と並べて走らせ、PC 側が終わってから往復時間を読む。Pi が速くなったので PC 側の約 55 ms が見えている。
- シャドーなしの `pi_check.py`（Windows 機から有線、50 回）:
  - 往復 22.3 / 26.5 ms、`net` 5.3 / 8.1 ms、Pi の中 16.5 / 19.3 ms（head 5.65、tail 9.45）。
  - `code` と元の ONNX の sha256 は一致した。

やったこと:

- `keipilot/onnx_agent.py`: `OnnxAgent` に `_images()`（画像の渡し方）と `infer()`（モデルを回す）の 2 つの口を足した。中身は今までと同じで、CPU の動きは変わらない（`tests/test_remote.py`、`tests/test_onnx_agent.py` が通る）。
- `keipilot/hailo_agent.py`:
  - `HailoAgent(OnnxAgent)`: `_images()` で画像を RGB uint8 にし、`infer()` で Hailo の head → ORT の tail を回す。`stand_m`、安全層、`PlanFollower`、`decode` は `OnnxAgent` のまま。
    `act()` の `ms` に `head`、`tail` が入る。tail の sha256 を split の JSON と照らす。
  - `hello`（`info()`）は元のモデルの `inputs`（`imgs` (1, 2, 3, 160, 320)、`cond`、`speed`、`stand`）と `outputs` を返すので、PC の `RemoteAgent` は変えずに動く。
    `backend: "hailo"`、`hailort`、`hef_sha256`、`tail_sha256`、`source`、`source_sha256` を足した。`sha256` は HEF のもの（古い `--shadow` が元の ONNX と取り違えないように）。
  - `OnnxHead`: fp32 の head を ORT で回す、`HailoHead` の代わり。Hailo のない機械のテスト用。
- `keipilot/remote.py`:
  - `CODE_FILES` に `keipilot/hailo_agent.py` を足した。
  - `timing_summary` に `pi_head`、`pi_tail` を足した。
  - `ShadowAgent` は、Pi が Hailo なら `source_sha256` と照らす。許容差は引数にし、Hailo の既定は H3 の基準（path 0.3 m、target_speed_raw 0.5 m/s）。
    `summary` に、path の点の距離（ユークリッド）、`target_speed_raw`、`target_speed` の分布（中央値、p95、最大）と、信号の一致数を足した。
- `scripts/pi_server.py --hailo HEF --tail ONNX`（`--onnx` と排他）。
- `scripts/pi_check.py`: Hailo なら `backend` と 3 つの sha256 を出し、`--onnx` を元の ONNX として照らし、差を出す（合否なし）。往復時間に head と tail を足した。
- `scripts/pi_bench.py --hailo HEF --tail ONNX`: `HailoAgent` の `act()` 全体を、スレッド数ごとに測る。
- `scripts/evaluate.py`:
  - `--shadow` は、Pi が Hailo なら元の ONNX を受け付ける。
  - タグは `<元の名前>_hailo_pi`（結果は `runs/eval/keipilot_mc_drive_hailo_pi_hold_red_start_yh_4_1_3.5_4_0.5_0.5_10_test.json`）。
  - 全体の `remote` に `backend` と 3 つの sha256 を、`shadow` に分布と信号の一致の割合を足した。
- `tests/test_hailo_agent.py`（新規、4 件）:
  - fp32 の head を使った `HailoAgent` が、元の ONNX の `OnnxAgent` と安全層込みでステップごとに完全に一致する
  - split と違う tail を断る
  - ループバックの LAN で `hello` の中身が正しく、`ShadowAgent` が元の ONNX を受け付けて差 0 になる（head 以外の ONNX は断る）
  - Pi でだけ: 本物の Hailo で H3 の基準の内側
- Pi の `.venv-hailo` に pytest を入れた（Linux 機で落とした wheel、`runs/hailo/pytest_wheels/`、オフライン）。
- DFC がリポジトリの直下に書いたログ（`hailo_sdk.*.log`、`allocator.log`）は `runs/hailo/dfc_logs/` に移した。

数値:

- テスト: Linux 機で `tests/test_hailo_agent.py`、`test_remote.py`、`test_onnx_agent.py` が 12 件通った（4 件は Hailo と torch の重みがないので飛ばした）。
  Pi で `tests/test_hailo_agent.py` が 4 件とも通った（本物の Hailo を含む）。
- Pi で `HailoAgent.act()` 全体（`pi_bench.py --hailo --tail`、`obs.npz`、Mc の安全層、500 回、中央値 / p95 ms）:

  | スレッド | pre | head（Hailo） | tail（ORT） | post | 合計 |
  |---:|---:|---:|---:|---:|---:|
  | 1 | 0.99 / 1.03 | 5.06 / 5.11 | 19.23 / 19.56 | 0.24 / 0.26 | 25.53 / 25.96 |
  | 2 | 0.99 / 1.03 | 5.11 / 5.57 | 12.18 / 12.28 | 0.24 / 0.28 | 18.54 / 20.30 |
  | 4 | 0.99 / 1.05 | 5.30 / 6.69 | 9.44 / 9.94 | 0.25 / 0.25 | **16.08 / 18.32** |

  CPU だけの seg なし（M5、約 130 ms）の約 1/8。温度は Pi の CPU 40.6 → 51.0 °C、Hailo 31 °C。
- `pi_check.py`（Linux 機から Wi-Fi、`tcp://192.168.1.224:5556`、30 回）: `hello` の `code` は Linux 機と同じ（`a95bd8a51995`）。
  - 元の ONNX との差（`obs.npz`）は path 3.6 mm、`target_speed` 0.0006 m/s、`yield_tta` 0.012 s。
  - Pi の中の時間は合計 19.7 ms（head 5.4、tail 12.2）。
  - 往復は中央値 3,041 ms、最大 12,303 ms で、Wi-Fi では使えない（1 ステップ 307,200 バイトの画像）。1 回目は 10 s の待ちを越えて止まった。
- Pi の tail は、`pi_bench` の 9.4 ms に比べて `pi_check` では 12.2 ms だった。`pi_check` は要求のあいだに Pi が空くので、CPU のクロックが 1,500 MHz に下がっていた。H5 の実時間で見る。

設計図と違えたところ・気づいたこと:

- Hailo 版は `hello` の `sha256` を HEF のものにした（設計図は決めていない）。元の ONNX の sha256 は `source_sha256` にある。
- Pi の 5555 番では、前日から CPU 版の `pi_server.py --onnx runs/keipilot_mc_drive.onnx` が動いたままだった。本人の判断で止め、Hailo 版を 5555 番で起動した
  （`setsid nohup`、ログは Pi の `runs/hailo/h4_server.log`）。`&` で起動したものは SIGINT を受け付けないので、SIGTERM で止めた。
- ロックステップは Wi-Fi では無理なので、有線の Windows 機で回した。コードは本人の判断で `raspi/hailo` にコミットして push し（`fa22dfc`）、Windows 機で取り込んでもらった。
  結果は Windows 機から Pi に送ってもらい、Linux 機が Wi-Fi で取ってきた。Wi-Fi はこのとき ping の 47 % が落ちる状態で、つながるまで数分かかった。
- H5 に向けて: ロックステップの tail は 10.85 ms で、`pi_bench`（9.44 ms）より 1.4 ms 遅い。要求のあいだに Pi の CPU のクロックが下がるため（終わりは 1,900 MHz）。
  Pi の中の合計は 18 ms で、100 ms のティックには十分に余る。

## 2026-12-10 H3: 精度（関門 2）

やったこと:

- `scripts/hailo_accuracy.py`（新規）: 比較の画像（`compare_keisim.npz` と `compare_keiview.npz`、512 フレーム、画像 1,024 枚）で、量子化した head と tail をつないだ最終出力を、
  切る前の `keipilot_mc_drive.onnx`（fp32、ORT）と比べる。tail に渡す `cond`、`speed`、`stand` は、画像と一緒に保存した値を `OnnxAgent.feeds` と同じ式で作る。
  head の出力の出どころは次の 3 つから選ぶ。split の JSON にある 3 つの ONNX の sha256 を照らしてから走る。
  - `--hef`: Pi の Hailo
  - `--emulated`: DFC のエミュレーター
  - `--head_onnx`: fp32 の head。比べ方そのものの確かめで、差はすべて 0 になる
- 記録するもの:
  - 設計図のもの: head の SNR、信号の argmax の一致、`target_speed`（`decode_speed`）の差、`path` の点ごとの距離、`yield_tta` の差。全体と、描画ごと（KeiSim / KeiView）。
  - 設計図にないもの: 安全層のしきい値の向こう側に読みがずれた数。停止、RedHold の 0.8、YieldHold の 4 s、信号「なし」の 0.5 で、値は Mc の設定（`pi_bench.py` の `SAFETY`）。差の大きいフレームも残す。
- `scripts/hailo_compile.py --emulate`: 量子化したモデルを DFC のエミュレーターで比較の画像に流し、`<name>_head_emulated.npz` に書く。
  量子化したもの（`SDK_QUANTIZED`）に加え、`--emulate_fp` で DFC が変形したモデルの浮動小数点のもの（`SDK_FP_OPTIMIZED`）も書く。
  `--emulate_only` は前の HAR を読むだけで、コンパイルし直さない。設計図 6 章どおり `hailo_compile.py` に入れた。ただし tail をつないで比べるのは `hailo_accuracy.py` の側（DFC の環境には keisim がないため）。
- `tests/test_hailo_accuracy.py`（新規、3 件）:
  - fp32 の head で比べると差がすべて 0 になること
  - split と違うファイルを断ること
  - 関門の境目の扱い

数値（比較の画像 512 フレーム。HEF は H2 の `keipilot_mc_drive_head.hef`（`2f92b003…`）、比べる相手は `keipilot_mc_drive.onnx`（`210d308b…`））:

| head の出どころ | SNR proj3 / proj4 dB | 信号の一致 | target_speed の差 中央値 / p95 / 最大 m/s | path の差 中央値 / p95 / 最大 m | yield_tta の差 p95 / 最大 s |
|---|---:|---:|---:|---:|---:|
| **Pi の Hailo-8L** | 28.2 / 26.5 | **100 %** | 0.002 / **0.024** / 0.222 | 0.003 / **0.022** / 0.175 | 0.210 / 0.848 |
| DFC のエミュレーター（量子化） | 28.2 / 26.6 | 100 % | 0.002 / 0.026 / 0.185 | 0.003 / 0.023 / 0.176 | 0.209 / 0.661 |
| DFC のエミュレーター（浮動小数点） | 122.7 / 75.5 | 100 % | 0.000 / 0.000 / 0.001 | 0.000 / 0.000 / 0.000 | 0.001 / 0.006 |
| Pi の Hailo-8L、混ぜる前の較正（`_noshuffle`） | 27.8 / 25.5 | 100 % | — / 0.027 / 0.323 | — / 0.024 / 0.184 | 0.245 / 0.593 |

- **関門 2: 満たした。** 信号の一致 100 %（基準 99 % 以上）、`target_speed` の差の p95 0.024 m/s（基準 0.5 以内）、`path` の差の p95 0.022 m（基準 0.3 以内）。
  どれも仮の基準の 1/20 以下。
- 描画ごと（Pi）: KeiSim は SNR 28.1 / 26.8 dB、速さの p95 0.022、path の p95 0.016。KeiView は 28.2 / 26.2 dB、0.026、0.027。KeiView の `proj4` がやや低いが、出力の差は同じ程度。
- 信号は、expert の状態で赤 169、黄 6、青 55、なし 282 フレーム。どれも 100 % 一致し、`tl_probs` の差の最大は 0.126。
- 安全層のしきい値（Pi。fp32 でかかるフレーム → 量子化で反対側に行ったフレーム）は次のとおり。
  - 停止（停止の確率 0.5）: 83 → 0
  - RedHold（0.8）: 173 → 0
  - 信号「なし」（0.5）: 283 → 0
  - YieldHold（4 s）: 106 → **1**。町 1020、エピソード 9151、ステップ 90 で、fp32 が 4.14 s、Hailo が 3.93 s と読んだ。
    fp32 で 4 s の ±0.25 s にあるフレームが 12 あり、そのうち 1 つが越えた。閉ループでは、速さ 3.5 m/s 未満、モデル自身の減速などの条件も重なってはじめて効く。
- 量子化の誤差はほぼすべて 8 bit の丸めから来る。DFC がモデルを変形しただけ（浮動小数点）では、ほぼ一致する（122.7 / 75.5 dB）。
- Pi の Hailo とエミュレーターは近いが、ビットでは一致しない。フレームごとの SNR の差は最大 0.56 dB、`yield_tta` の差は最大 0.53 s。エミュレーターは目安で、判定は実機の数で行った。
- 較正を混ぜた効果は小さいが、どの数も良い方へ動いた（SNR +0.4 / +1.0 dB、`target_speed` の最大 0.323 → 0.222）。
- 時間: Pi で 512 フレームに 159 s（ほとんどが fp32 の基準を CPU で回す時間）、Linux 機で約 26 s。終わったときの Pi の CPU は 63.7 °C。

設計図と違えたところ・気づいたこと:

- 量子化の設定を変えて試す（設計図の「届かなければ 2〜3 回」）ことはしなかった。初回で届いたため。
- 安全層のしきい値のずれは、設計図の記録項目にないが足した。H4、H5 で閉ループの違いを読むときの手がかりにする。
- エミュレーターの出力（`keipilot_mc_drive_head_emulated.npz`）は 524 MB。Linux 機の `runs/hailo/` にだけ置く。
- Pi から Linux 機への 66 KB の `scp` が 10 分以上止まった（Wi-Fi）。`ssh ... cat` で取り直した。
  `_noshuffle` のフレームごとの記録（`h3_head_noshuffle_frames.npz`）は Pi にだけある。

走らせていないもの: H4（`HailoAgent`、ロックステップ）。閉ループでの影響は H4、H5 で測る。

## 2026-12-10 H2: コンパイルと速さ（関門 1）

やったこと:

- `scripts/hailo_calib.py`（新規）: expert で走らせ、10 ステップ（1 秒）ごとにだけリグの画像を描いて保存する（RGB、uint8、(N, 2, 160, 320, 3)）。
  一緒に、そのステップで `OnnxAgent.act` が受け取る `command`、`target_point`、`speed`、`stand_m`（H3 で tail を回すため）と、
  内訳を見るための expert の信号の状態、天気、太陽の高さを保存する。町は test スイートと同じ classic、交通も同じ。test スイートのルートは受け付けない。
- 集めた画像（町は test スイートと重ならない）:

  | ファイル | 描画 | 町 × エピソード | フレーム（画像） | 信号（なし / 赤 / 青 / 黄） | 天気 | 止まっている | 時間 |
  |---|---|---|---:|---|---|---:|---:|
  | `calib_keisim.npz` | KeiSim | 1005〜1009 × 9150, 9151, 9154, 9156 | 512（1,024） | 379 / 84 / 45 / 4 | くもり 260、昼 122、夕方 104、霧 26 | 65 | 54 s |
  | `calib_keiview.npz` | KeiView | 1005〜1009 × 9152, 9153 | 512（1,024） | 245 / 200 / 54 / 13 | KeiView の光（太陽 22〜62°） | 163 | 130 s |
  | `compare_keisim.npz` | KeiSim | 1020〜1024 × 9150, 9151, 9154, 9156 | 256（512） | 150 / 79 / 21 / 6 | 昼 139、くもり 65、霧 26、夕方 26 | 56 | 39 s |
  | `compare_keiview.npz` | KeiView | 1020〜1024 × 9152, 9153 | 256（512） | 132 / 90 / 34 / 0 | KeiView の光 | 60 | 108 s |

  較正（1005〜1009）と比較（1020〜1024）は町も分けた。KeiView は Linux 機の Chrome（RTX 3060、ANGLE）で描いた。
- `scripts/hailo_compile.py`（新規、DFC の環境で走らせる）: head の ONNX → HAR → `normalization`（split の JSON の値）を入れて 8 bit に量子化 → `hailo8l` の HEF。
  使った較正の画像、モデルスクリプト、DFC の版、HEF の出力と元の ONNX のノードの対応を `<name>_head_compile.json` に書く。
- `keipilot/hailo_agent.py`（新規）: `HailoHead`。HailoRT の InferModel で、リグの画像 2 枚をバッチ 2 として 1 回で流し、
  `proj3`、`proj4` を float32 の NCHW で返す（Hailo は 1 枚ごとに (h, w, C) で返すので並べ替える）。出力は大きさで `proj3`、`proj4` に振り分ける（コンパイラーが名前を付け直すため）。
  スケジューラーは `ROUND_ROBIN`（H0）。`normalize()` は元のグラフと同じ前処理（fp32 の head を横で回すため）。`HailoAgent` は H4。
- `scripts/pi_bench.py --hailo HEF`: head だけを 1 回 2 枚で、転送と dequantize と並べ替えを込みで測る。`--head_onnx` で fp32 の head（ORT）との SNR も出す。
- `tests/test_hailo_calib.py`（新規、3 件）: 保存した画像が同じステップで環境が描いたもの（BGR → RGB）と一致し、`command` などと `stand_m` も合うこと、
  test スイートのルートを断ること、`normalize` が元の前処理と同じこと。

数値:

- コンパイル（DFC 3.33.1、`hailo8l`、RTX 3060）: 最適化レベルは既定の 2。較正は 2 つの較正ファイルの画像 2,048 枚を混ぜたもの（seed 0）。
  DFC はそのうち先頭の 64 枚で活性の幅を測り、先頭の 1,024 枚で量子化を意識した微調整（4 エポック）をした。
  時間は読み込み 1.2 s、最適化 139.5 s、コンパイル 127.5 s。1 コンテキストに収まった。
  `keipilot_mc_drive_head.hef` は 19.4 MB（`2f92b003…`）。出力は `conv18` ← `/proj3/Conv`（10, 20, 256）、`conv22` ← `/proj4/Conv`（5, 10, 256）。
  DFC が較正の画像で出した SNR は 28.3 dB、27.9 dB。
- **関門 1: 満たした。** Pi（`.venv-hailo`、HailoRT 4.23.0）で `pi_bench.py --hailo` を走らせた。条件は `obs.npz` の画像 2 枚を 1 回で、1,000 回（前に 10 回）。
  head は **中央値 4.87 ms**、p95 5.05、平均 4.89、最大 5.20 ms で、基準の 40 ms に十分収まった。
  - 同じ観測で、fp32 の head（ORT）と比べた SNR は `proj3` 27.3 dB、`proj4` 23.3 dB。Hailo が本当に画像を処理したこと、出力の振り分けと並べ替えが合っていることの確かめ。精度の判定は H3。
- `hailortcli benchmark`（乱数の入力、10 秒ずつ）:

  | バッチ | FPS（hw_only / streaming） | HW の遅れ |
  |---:|---:|---:|
  | 2 | 942.8 / 942.8 | 3.39 ms |
  | 1 | 942.8 / 943.1 | 3.09 ms |

  Python から測った 4.87 ms との差（バッチ 2 で約 1.5 ms）は、ホスト側の仕事（バッファーの受け渡し、float32 への dequantize、並べ替え、Python）。
- 温度: Pi の CPU は 39.5 → 38.9 °C、Hailo のチップ（`get_chip_temperature`）は 31.9 → 32.8 °C。`get_throttled` は 0xe0000（起動してからの印だけ）。
- 1 ステップの見込み: head 約 5 ms、tail 約 9 ms（H1、4 スレッド）、前後約 1 ms で、約 15 ms になる。設計図 3.4 章の見込み（約 55 ms 以内）よりかなり短い。実際は H4 で測る。
- Linux 機のテスト: `tests/test_hailo_split.py`、`tests/test_hailo_calib.py` の 7 件が通った。

設計図と違えたところ・気づいたこと:

- **DFC は較正の画像を先頭から使う**（無作為に選ばない）。活性の幅は先頭の `calibset_size`（64）枚、微調整は先頭の `dataset_size`（1,024）枚で決める
  （`hailo_model_optimization` の `stats_collection.py`、`finetune/qft.py` の `take` → `shuffle`）。
  並べたままだと、最初のファイルの最初のエピソード（KeiSim、町 1005）だけで幅が決まる。そのため `hailo_compile.py` で混ぜてから渡すようにした。
  - 混ぜる前の版も参考に残した（`keipilot_mc_drive_head_noshuffle.hef`、`_noshuffle_compile.json`、`compile_noshuffle.log`）。
    DFC の SNR は 28.1 / 28.4 dB、Pi で 4.86 / 4.98 ms、`obs.npz` での fp32 との SNR は 26.8 / 22.6 dB。1 観測だけでは差は分からない。H3 で比較の画像で比べる。
  - 最初に試しで作った版（最適化レベル 0、較正 64 枚）も Pi で 4.88 ms、SNR 27.2 / 21.2 dB だった。速さはどの版もほぼ同じ。この版は消した。
- 正規化（`normalization`）はモデルスクリプトで head の前に入れた。Hailo には RGB の uint8（160, 320, 3）をそのまま渡す。
- KeiView の光は KeiSim の天気ではない（太陽の向き、露出、もやをエピソードごとに KeiView が選ぶ）。そのため KeiView のフレームの天気は `keiview` と記録し、太陽の高さを別に残した。
  KeiView の太陽は 22〜62° で、低い太陽（20° 未満）は KeiSim の夕方（較正 104 フレーム）にしかない。
- 天気の偏りを減らすため、KeiSim は 1 エピソード 26 フレームまで（比較は 13、KeiView は 52 と 26）にして、エピソードを増やした。
  最初の版（1 エピソード 52 フレーム）は、較正に霧がなく、比較に夕方がなかったので作り直した。
- 較正と比較の `.npz` は Linux 機にだけある。H3 で Pi に送るなら約 60 MB（Wi-Fi の調子しだい）。
- Pi の `~/keisim` の `keipilot/onnx_agent.py` などは、中身は同じで改行が CRLF（Windows から送ったもの）。sha256 は違うが、ずれではない。
- `HailoHead` は 1 回の呼び出しで画像 2 枚を同期で流す。非同期（`run_async`）は使っていない。H5 で必要になったら考える。

走らせていないもの: H3（比較の画像での精度）、tail をつないだ `HailoAgent`（H4）、DFC の層ごとのプロファイラー（関門を満たしたので不要）。

## 2026-12-10 H1: グラフを切る

やったこと:

- `scripts/hailo_split.py`（新規、`uv run --with onnx`）: `keipilot_mc_drive.onnx` を畳み込みの部分（head）と残り（tail）に切り、`runs/hailo/` に書く。
  - head（`keipilot_mc_drive_head.onnx`、sha256 `a2c18a67…`、48 ノード、45.5 MB）: 入力 `x`（1, 3, 160, 320）は stem の Conv の入力（正規化したあとの画像 1 枚）。
    出力 `proj3`（1, 256, 10, 20）、`proj4`（1, 256, 5, 10）。Conv 22、Relu 17、Add 8、MaxPool 1 だけ。fp16 の重みと `Cast` 34 個を fp32 の重みに畳んだ（値は同じ）。
  - tail（`keipilot_mc_drive_tail.onnx`、sha256 `c57f6d17…`、478 ノード、7.2 MB）: 入力 `proj3`（2, 256, 10, 20）、`proj4`（2, 256, 5, 10）、`cond`、`speed`、`stand`。
    出力は元と同じ 4 つ。`Shape` から実行時に作っていた形（`imgs` の形からのものを含む）24 個を定数に畳んだので、画像を入力に取らず、`Shape` ノードもない。fp16 の重みと `Cast` は元のまま。
  - `keipilot_mc_drive_split.json`: 元と head、tail の sha256、切れ目の名前と形、平均と標準偏差、DFC に渡す `normalization`（× 255）、照合の結果。
  - 書く前に、ORT（fp32）で head（画像 1 枚ずつ）→ tail と元を照らし、`--tol`（1e-5）を超えたら書かない。
- `tests/test_hailo_split.py`（新規、4 件）: 照合の結果と sha256、head が DFC に渡せる形（演算の種類、fp32、入出力の形、正規化が元の `m.mean`、`m.std` と同じ）、
  tail が画像を取らないこと、スクリプトとは別の乱数で head + tail が元と同じになること。`tests/test_onnx_drive_only.py` と合わせて 6 件通った。

数値:

- 照合（`runs/raspi/m2/obs.npz` の wide_narrow の観測 1 個 + 乱数の入力 8 個）: `path`、`speed_probs`、`tl_probs`、`yield_tta` の差はすべて **0.0**（ビットで一致）。信号の argmax も全部一致。
  基準（`path` 1e-5 m、`tl_probs` 1e-5）は満たした。前処理（÷255、平均、標準偏差）は numpy で元のグラフと同じ順に計算した。
- Pi の上でも、head + tail と元の出力の差は 0.0（乱数の入力 1 個、ORT 1.32.0、aarch64）。head と tail の sha256 は Linux 機と同じ。
- Pi の CPU（`.venv`、Python 3.12、ORT 1.32.0、乱数の入力、中央値 / p95）。それぞれ単独で 100 回:

  | スレッド | 元の drive（画像 2 枚） | head（画像 1 枚） | tail |
  |---:|---:|---:|---:|
  | 1 | 283.2 / 284.4 ms | 131.7 / 132.2 ms | 18.5 / 18.6 ms |
  | 2 | 152.8 / 153.8 ms | 70.4 / 71.2 ms | 11.8 / 12.0 ms |
  | 4 | 130.1 / 131.8 ms | 45.4 / 47.3 ms | 8.9 / 9.0 ms |

  4 スレッドで head 2 枚分は約 91 ms、tail は 8.9 ms。設計図 3.2 章の見込み（head 約 120 ms、tail 約 10 ms）の範囲。元の drive は M5 のあとの 131 ms と同じ。
- 1 回ごとに元の drive、head 2 枚、tail を交互に回すと（4 スレッド、100 回）、head 2 枚 120.7 / 127.8 ms、tail 21.1 / 37.4 ms、元の drive 165.1 / 176.1 ms と延びた。
  重み（head 45 MB、元 30 MB）を交互に読むのでキャッシュが冷える。tail の実際の時間は H4（Hailo のあと）で測る。
- 温度は 36.7 → 51.0 °C、41.7 → 58.7 °C。`get_throttled` は 0xe0000（起動してから一度あった印だけ。今の制限はない）。

設計図と違えたところ・気づいたこと:

- 切れ目の形（`/proj3/Conv_output_0` など）は ONNX の形の推論では決まらない（`Reshape` の形を実行時に作るため）。ORT で一度流して形を読んだ。
- head の名前は `x`、`proj3`、`proj4` に付け替えた。tail の入力も `proj3`、`proj4`。元のテンソル名は JSON に残した。
- 出力ファイルの名前は、元のファイル名に `_head`、`_tail`、`_split` を付けたもの（設計図の `head.onnx`、`tail.onnx` から変えた。どのモデルから切ったかが分かるように）。
- Pi の時間は、使い捨てのスクリプト（Pi の `~/keisim/runs/hailo/h1_split_bench.py`、`h1_alone_bench.py`、リポジトリには入れていない）で測った。
  `pi_bench.py` に Hailo の構成（`--hailo`、`--tail`）を足すのは H2（設計図 6 章）。
- CPU だけで比べても、切ったもの（head 2 回 + tail、約 100 ms）は元の drive（130 ms）より速い（4 スレッド、単独）。使い道はないが記録しておく。
- Linux 機から Pi への `scp` が、この回は約 150 KB/s しか出なかった（head の 45 MB に約 5 分）。朝の 111 MB はすぐ終わったので、Wi-Fi の調子に波がある。

走らせていないもの: H2 以降。tail だけを使う `HailoAgent` はまだない（H4）。

## 2026-12-10 H0: Hailo-8L の足場

設計図 10 章の決めごと（本人に確認）:

- 閉ループの PC は Windows 機のまま（H4、H5 も Windows 機から）。Linux 機から Pi へは家の LAN（Wi-Fi）で入る（H0〜H3 の転送と測定）。
- ブランチは `main` から `raspi/hailo`（PR #112 はマージ済み。`raspi/pils` の PR #113 とは混ぜない）。
- H3 の基準は仮のまま。H3 の数値を見て決め直す。H6 は H5 のあとで決める（`ai-hat-drive.service` はそれまで止めたまま）。
- DFC は 3.33.1（HailoRT 4.23 と組）。Pi の Python は 3.13 の別の環境（設計図 5 章の第一案）。
- PCIe は、決める前に測ったら Gen 3 で動いていた（下）。決めることがなくなった。

やったこと（Linux 機）:

- clone、`uv sync --extra cpu --extra pi`（torch 2.14.0+cpu、onnxruntime 1.32.0、numpy 2.5.3、`--with onnx` で onnx 1.23.2）。
- `keipilot_mc.onnx`（v0.13.0、sha256 `6ea5593f…0081`）から `scripts/onnx_drive_only.py` で `keipilot_mc_drive.onnx`（847 → 806 ノード、30.0 MB）。
  sha256 `210d308b08134012dc57cffd4ddf0199f412689e163e9e06ed7f1e5bd7ba590a`。Pi にある、Windows 機で作ったものと一致した。
- `uv run --with onnx pytest tests/test_onnx_drive_only.py`: v0.10 の `keipilot.onnx` で 2 件通った。
  `KEIPILOT_ONNX=runs/keipilot_mc.onnx` では 1 件目（運転の出力が同じ）は通り、2 件目は画像 1 枚で `act` するので `ValueError`（テストがカメラ 1 台を前提にしている。モデルの問題ではない）。
- DFC 3.33.1（`hailo_dataflow_compiler-3.33.1-py3-none-linux_x86_64.whl`、sha256 `7a8f825b…9f5e`）を keisim の隣の `../hailo_dfc/.venv`（Python 3.10.12）に入れた。
  `hailo --version` → `Hailo Dataflow Compiler v3.33.1`。TensorFlow 2.18.0、numpy 1.26.4、onnx 1.16.0。
  `pygraphviz` が必須で、ビルドに `libgraphviz-dev` が要った（本人が `sudo apt install`）。
  TF 2.18 は CUDA 12.5 と cuDNN 9 でビルドされていて、システムの cuDNN 8 では GPU が見えない。`tensorflow[and-cuda]==2.18.0` で CUDA の wheel を環境の中に入れた（環境は 6.1 GB）。
- DFC の流れの確かめ: head と同じ形の小さな ONNX（3×160×320 → 2 出力、Conv / Relu / MaxPool / Add だけ。重みは乱数）を、
  `hailo parser onnx` → `hailo optimize --use-random-calib-set` → `hailo compiler --hw-arch hailo8l` で HEF にした（1 コンテキスト）。
  GPU ありで optimize 1 分 26 秒（量子化を意識した fine-tuning、1,024 件）、compile 約 10 秒。
- その HEF を Pi の HailoRT 4.23 で動かせた: `hailortcli run` 5,305 FPS。Python（InferModel、ROUND_ROBIN）で画像 1 枚 0.64 ms、バッチ 2 で 0.92 ms（中央値、500 回）。
  DFC 3.33.1 と HailoRT 4.23 の組で、コンパイルから Pi での実行までが通ることを確かめた（出力の値は乱数の較正なので比べていない）。

やったこと（Pi）:

- `~/keisim/.venv-hailo`: `uv venv --python /usr/bin/python3.13 --system-site-packages .venv-hailo`。`.python-version`（3.12）と今の `.venv` はそのまま。
  入れたもの: numpy 2.5.3、onnxruntime 1.32.0、opencv-python 5.0.0.93、pyzmq 27.3.0、imageio-ffmpeg 0.6.0（`uv export --extra pi` の版）。
  cp313 aarch64 の wheel は Linux 機で落として送った（Pi の Wi-Fi のダウンロードは前に止まったため）。Pi の `~/keisim/runs/hailo/wheels313` に置いた。
- この環境で `hailo_platform` 4.23.0（システムの `python3-hailort`）を import でき、`VDevice` が開けた。`keipilot.onnx_agent`、`keipilot.remote` も import できる。
- 付属の `/usr/share/hailo-models/resnet_v1_50_h8l.hef`（224×224、3 コンテキスト）で動作を確かめた: `hailortcli benchmark` で HW のレイテンシー 15.4 ms、47 FPS。
  Python（InferModel、1 枚ずつ 20 回）の中央値 21.0 ms。
- PCIe: `/sys/bus/pci/devices/0001:01:00.0/current_link_speed` が 8.0 GT/s、幅 x1（Gen 3）。`config.txt` に `pciex1_gen` の行はない（設計図の「既定は Gen 2」とは違った）。
- 無負荷の温度 36.2 °C。

気づいたこと:

- **`VDevice.create_params()` のスケジューラーの既定が「なし」（0）**。そのままだと InferModel の `run` が `HAILO_STREAM_NOT_ACTIVATED` を出し、時間も 0.1 ms（何も走っていない）になった。
  `params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN` で動いた。`hailo_agent.py` で明示する。
- **DFC の版**: DFC 5.x は Hailo-10 と Hailo-15 だけ（Model Zoo v5 の README）。Hailo-8L は DFC 3.x。DFC 3.34.0 は HailoRT 4.24.0 と組（Model Zoo v2.19、v2.20）で、
  Pi の apt（2026-12-10）には HailoRT 4.23.0 しかない。3.33.1 は Model Zoo v2.18 と組。
- Pi では `hailort.service`（マルチプロセスのサービス）が動いている。今の使い方（プロセスから直接 `VDevice`）には影響しない。
- `ai-hat-drive.service` は止まっている（inactive）が、自動起動（enabled）のまま。Pi を再起動すると立ち上がり、Hailo を取り合う。
- **DFC は画面を出している GPU を選ばない**: `nvidia-smi` でメモリーの使用が 5 % 以下の GPU だけを選び、なければ CPU に落ちて最適化レベルを 0 にする（警告だけで止まらない）。
  RTX 3060 は画面とリモートデスクトップで 708 MiB（5.8 %）使っていた。`CUDA_VISIBLE_DEVICES=0` を付けると選び方を飛ばして GPU を使う。H2 以降のコマンドには必ず付ける。
- **HEF の出力の形**: `FCR`（高さ、幅、チャンネルの順。(10, 20, 32) のように返る）で、名前は DFC が付け直す（`conv6`、`conv7`）。
  tail には NCHW に並べ替えて渡す（設計図 8 章の落とし穴のとおり）。どの出力が `proj3`、`proj4` かは、HAR の名前の対応で決める。
- 1 回の呼び出しの固定のかかり（転送、スケジューラー、Python）は 1 ms 未満（小さな HEF で画像 2 枚 0.92 ms）。
- Linux 機のディスクの空きは 45 GB（98 %）。較正の画像（H2）を置く前に見ておく。

走らせていないもの:

- H1 以降のすべて。DFC のエミュレーション（量子化したモデルを Linux 機で回す）は H3 で使うが、まだ試していない。
- Hailo の温度は読んでいない（読み方は H2 で確かめる）。
- `ai-hat-drive.service` が動いているときの Hailo（H6）。

## 2026-12-09 M5 のあと: seg を外した ONNX と、PC で見る `--view`

seg を外した ONNX:

- Pi のプロファイル（Mc、159 ms）: 92 % が畳み込み（ResNet-18 × 2 が 77 %、seg ヘッドと FPN が 14 %）、デコーダーと出力ヘッドは 6 %。
  公開の ONNX は、`seg` を要求しなくても seg ヘッドまで計算していた。
- `scripts/onnx_drive_only.py`（新規）: `seg` の出力と、それだけが使うノードと重みを取り除く（`uv run --with onnx`）。PC で運転の出力が完全に同じ（差 0.0）ことを確かめた。
  `OnnxAgent` は seg のないファイルで `with_seg` を求められるとはっきりエラーを出す。`pi_check.py` は seg のないファイルに対応。
- Pi の推論（4 スレッド）: Mc 155.7 → 131.4 ms、v0.10 59.4 → 52.2 ms。`pi_check`: 固定観測で `path` の差 0.0001 mm、往復 138 ms。
- Mc drive を Pi で実時間（KeiView、20 ルート）: 19/20、違反なし、11.96 km/h。遅れは 2 ティック 59 %、3 ティック 41 %（M5 は 37 % と 63 %）、中央値 201 ms（M5 は 300 ms）。
  完走しなかった 1002:9001 は、歩行者が前に居続けて 90 秒止まった打ち切り（expert もその間一度も進むと判断していない）。M5 の回では同じルートを完走している。

`--view`（Pi には何も足さない）:

- `keisim/liveview.py`（新規）と `evaluate.py --view [HZ]`: カメラと経路（expert とモデル）、俯瞰図、速度と信号、Pi の時間と温度、遅れのティック数を窓に出す。
  ループは画像と経路のコピーと俯瞰図だけを取り（約 7 ms）、描画と表示は別スレッド。実時間では次のティックまで 15 ms 以上あるときだけ取る。
  `RealtimeClock` に今の操作量の遅れ（`late`、`fresh`）と `slack()` を足した。
- Mc drive の 1000:9000（実時間）: `render_miss` は窓なし 16、ループの中で取った最初の形 84、待ち時間で取るいまの形 27。表示は約 3.2 枚 / 秒。
- `tests/test_liveview.py`（2 件、窓は開かない）、`tests/test_onnx_drive_only.py`（2 件）。

気づいたこと:

- 最初の形では最後のステップ（`done`）の観測に `command` がなく落ちたので、最後のステップでは取らないようにした。
- v0.10 での `--view` の負荷は測っていない（PC の 1 ステップに余裕があるので小さい見込み）。`demo.py` には `--view` を足していない（`--show` はもとからある、ループの中で描く形）。

## 2026-12-09 M5: 実時間

やったこと:

- `keipilot/realtime.py`（新規、PC 側のみ）: `RealtimeLink`（`act()` を別スレッドで回し、いつも最新の観測を送り、古いものは捨てる。`dt` は前回送った観測からの模擬時間）と、
  `RealtimeClock`（0.1 秒のティック、届いている最新の操作量を渡す、なければ保つ、最初の返事までは全制動、ティックに遅れた PC のステップを数える）。Pi のコードは変えていない。
- `evaluate.py --realtime`（1 ワーカー、`--act_delay` / `--shadow` / `--videos` とは併用不可、タグ `_rt`、ルートごとと全体の `realtime` 記録）。
- `demo.py --realtime`（最初の返事までのフレームは書かない。終わりに `realtime` の記録を表示）。PC の ONNX で 60 ティック走ることを確かめた。
- `tests/test_realtime.py`（8 件）。raspi 関係のテスト（`test_realtime`、`test_act_delay`、`test_remote`、`test_onnx_agent`）21 件が通った。

数値（Pi、KeiView、test スイート 20 ルート、`docs/raspi.md` M5）:

- v0.10: 20/20、DS 1.000、違反なし、12.54 km/h。遅れは 1 ティック 37,641 回、2 ティック 2 回。捨てた観測 0、hold 7。往復 62.5 ms（Pi 59.6 ms）。
- Mc: 20/20、DS 1.000、違反なし、12.44 km/h。遅れは 2 ティック 37 %、3 ティック 63 %（中央値 300 ms）。観測の 39 % を捨て、39 % のティックで前の操作量を保った。往復 162.5 ms。
- ティックに遅れた PC のステップ: v0.10 324（0.9 %、KeiView の描画が 200 ms 前後に延びた 3 ルートに集中）、Mc 1,546（4.1 %、描画が重い町 1001 と 1002 に多い）。
- Pi の温度は v0.10 で 68.6 °C、Mc で 72.5 °C。温度制限には入らなかった。

設計図と違えたところ・気づいたこと:

- 観測は「次のティックの頭にカメラが撮った」ものとして、そのティックの頭で送る（PC はその前のティックで描き終えている）。描画が隠れるので、遅れは M4 の見積もり（描画込み）より短い。Mc は 3 の見込みに対して実測は 2〜3。
- PC のステップがティックを越えたら取り戻さず、次のティックを置き直す（世界ごと待つ）。そのため Pi の遅れのティック数は変わらず、模擬時間 / 壁時計が下がる（v0.10 で最小 0.883）。
- KeiView の描画が延びた原因（Chrome、GPU、ほかのプロセス）は調べていない。
- 走らせていないもの: `demo.py --realtime` を Pi につないだ回、交通の多いスイート、N ≥ 4 の遅れ。

## 2026-12-09 M4: 遅れの事前評価（PC のみ）

やったこと:

- `evaluate.py` / `demo.py` に `--act_delay N`（`keisim.control.Delay`、最初の N ステップは全制動、タグ `_ad<N>`、expert には使えない）。N = 0 では何も挟まない。
- `tests/test_act_delay.py`（1 件）: N = 3 で最初の 3 ステップは止まったまま、N = 0 では動き出す。
- test スイート 20 ルートを `--agent onnx` で N = 1, 2, 3（v0.10、Mc）。N = 0 は M3 の結果。

数値（`docs/raspi.md` M4）:

- v0.10: N = 0, 1, 3 は 20/20、N = 2 は 19/20（1004:9001 が渋滞で `blocked`。expert もその間一度も進むと判断していない）。違反はどこにもなし。
- Mc: N = 0〜3 のすべてで 20/20、違反なし。N = 3 は平均速度 −2 %、全ステップ +4 %。
- 実時間での見込み（M0 の描画 + M3 の往復）:
  - v0.10: 観測から操作量まで約 88 ms（p95 94 ms）で 1 ステップ遅れ。温度制限中はときどき 2 ステップ。
  - Mc: 約 226 ms（p95 241 ms）で 3 ステップ遅れ。新しい操作量は約 2 ティックに 1 回になる。

気づいたこと:

- このスイートでは 300 ms の遅れまで成績が崩れず、どこから崩れるかは測れていない。Mc の予想（3 ステップ）は測った範囲の端にあたる。
- `--act_delay` は「毎ステップ新しい操作量が N ステップ遅れて届く」形で、実時間の Mc（操作量の更新が約 2 ティックに 1 回）より少し有利な近似。

## 2026-12-09 M3: LAN ロックステップ

準備: ユーザーが有線の EEE を切り（Pi 側 `ethtool --set-eee eth0 eee off`）、`ai-hat-drive.service` を止めた。1 秒おきの ping の落ちは 0 % になった。

やったこと:

- `keipilot/remote.py`（新規、torch なし）: 通信仕様 v1。Pi 側の `AgentServer` / `ImageSource` / `LanImageSource` / `serve`、PC 側の `RemoteAgent` / `ShadowAgent`。
  `hello` に `code`（Pi で `act()` を決めるファイル群のハッシュ）を足した。tar で送っているので、PC と Pi のコードが同じかをこれで確かめる。
- `scripts/pi_server.py`、`scripts/pi_check.py`（新規）。`evaluate.py` / `demo.py` に `--agent remote`、`--remote`、`--remote_timeout`、`--shadow`。
  `--agent remote` は `--workers 1` のみ（`--workers` の既定を None にし、remote 以外では今までどおり 5 にする）。タグは `<モデル名>_pi`。
- `OnnxAgent` に `set_safety`（`configure` 用）と `act(…, ms=)`（内訳の時間）。`pi_bench.py` もこれを使うようにした。
- `tests/test_remote.py`（6 件）。PC の pytest 全体（`CHROME` なし）: 208 件通過、3 件失敗、8 件スキップ（26 分 56 秒）。
  M1 より通過が 6 件増え（新しいテスト）、失敗の 3 件とスキップは作業前と同じ Windows 由来のもの。

数値（`docs/raspi.md` M3）:

- `pi_check.py`（v0.10）: コードとモデルのハッシュは PC と同じ。往復 62.7 ms（Pi の処理 60.2 ms、ネットワーク分 2.4 ms）。固定観測の `path` の差 0.0002 mm。
- test スイート 20 ルート（KeiSim の描画）:
  - v0.10: PC の ONNX、Pi とも 20/20 完走、DS 1.00、違反なし。
  - Mc: PC の ONNX、Pi とも 20/20 完走、DS 1.00、違反なし。
  - Pi の回の壁時計は v0.10 57 分、Mc 145 分。
- シャドー: v0.10 37,815 ステップ、Mc 36,778 ステップの 100 % が基準内（`path` 1 cm、`target_speed_raw` 0.05 m/s）。最大差は `path` 0.011 mm、操作量 6e-6。
- PC だけの回と違ったルート: v0.10 の 1001:9002（2271 / 2242 ステップ）、Mc の 1000:9003（2028 / 2015 ステップ）。どちらも両方 success。
- KeiView で描いたロックステップの 1 ステップ（1000:9000）:
  - v0.10: 99.6 ms。描画 17 ms、往復 62 ms（Pi 60 ms、ネットワーク 2.5 ms）。
  - Mc: 241.5 ms。描画 50 ms、往復 162 ms（Pi 157 ms、ネットワーク 5 ms）。

設計図と違えたところ・気づいたこと:

- `hello` の返事に `safety` と `code` を足し、どの返事にも `ok` を付けた（設計図では `reset` と `bye` だけ）。
- 温度と `get_throttled` は別スレッドで 1 秒ごとに読み、`act` は最新値を写すだけにした。`act` の中で `vcgencmd` を呼ぶと、そのステップの `total` が延びた（p95 78 → 62 ms）。
- `--shadow` では、PC の推論を Pi の推論と重ねる（送ってから PC で推論し、そのあと受ける）。そのため `rtt` は PC のほうが遅いとその待ちを含む上限値になる。通信の内訳は `--shadow` なしで測った。
- 57 分の v0.10 の評価で、Pi は 85 °C でソフト温度制限に入った（推論の p95 79 ms）。ロックステップなので走りは変わらないが、実時間（M5）では効いてくる。
- Pi と PC の時計が約 17 秒ずれている（tar の時刻の警告）。今のところ時刻を突き合わせる計測はない。

## 2026-12-09 M2: Pi 単体

やったこと:

- コードはコミットせず、作業ツリーを tar で Pi の `~/keisim` に送った（ユーザーの判断。ブランチの扱いは未定のまま）。重み 2 つ（`runs/*.onnx`）も一緒に送った。
- Pi に uv 0.13.13、`uv sync --extra pi --locked`。`uv.lock` は aarch64 Linux でもそのまま解決できた。Python 3.12.16、onnxruntime 1.32.0（PC と同じ版）。
  Pi で `tests/test_onnx_agent.py` を走らせ、torch なしで import できるテストが通った（残りは torch と `.pt` がないのでスキップ）。
- `scripts/pi_bench.py`（新規、torch なし）: スレッド数別の時間（前処理・推論・後処理）、固定観測の保存と出力の比較、連続運転（`--soak`、`--rate`）。
- `keipilot/onnx_agent.py`: `run` を `output_names` と `decode` に分けた（ベンチで推論と後処理を分けて測るため。計算は同じ。M1 のテスト 6 件は PC で再び通った）。

数値（`docs/raspi.md` M2）:

- 1 ステップ（4 スレッド、中央値 / p95）: v0.10 **59.6 / 65.0 ms**、Mc **154.7 / 162.3 ms**。前処理と後処理は合わせて約 1 ms。PC（i5-7300HQ）の約 3 倍。
- PC と Pi の出力差（固定観測、全スレッド数）: `path` は v0.10 0.0002 mm、Mc 0.0001 mm。`seg` は全セル一致。スレッド数を変えても出力は同じだった。
- 10 分間、Mc 4 スレッド全力: 103 秒で 80 °C、123 秒でソフト温度制限、最高 85.1 °C、最低 2146 MHz、1 ステップは最大 +6 %（166 ms）。電圧低下はなし。
- 10 分間、v0.10 4 スレッド 10 Hz（温かい状態から）: 79 秒で 80 °C、194 秒からソフト温度制限（600 秒中 167 秒）、最高 84.5 °C。中央値は 60.4〜63.7 ms でほぼ変わらない。
- 約 35 秒ごとに 1 ステップが 100〜222 ms に延びる。原因は Pi に常駐する `ai-hat-drive.service` が `obd_worker` を起動し直すこと（SSH をつながない回でも同じ周期で出た）。

設計図と違えたところ・気づいたこと:

- **Mc は Pi の CPU で 100 ms に収まらない**（見込み 80〜130 ms に対して 155 ms）。2 → 4 スレッドで 178 → 155 ms としか縮まない。M5 の実時間では約 2 ステップ遅れになる。
- **有線直結で EEE（省電力イーサネット）が悪さをしている**: 1 秒おきの ping が約半分落ち、SSH が切れることがあった。0.2 秒おきなら落ちない。
  M3 の前に片側で EEE を切りたい（管理者権限が要るのでユーザーの作業。コマンドは `docs/raspi.md`「EEE を切る」）。M0 で「Windows のファイアウォール」と書いた Pi → PC の ping 落ちもこれだった可能性が高い。
- **Pi の Wi-Fi で GitHub / astral.sh からのダウンロードが止まった**。設計図の「パッケージ取得は Wi-Fi 側」はそのままでは通らず、SSH の逆向き SOCKS トンネル（PC の回線）で入れた。
- Pi には別のプロジェクトの `ai-hat-drive.service` が常駐している。止めずに測った。M3 以降は `sudo systemctl stop ai-hat-drive.service` で止めて測りたい（ユーザーの判断。`disable` はしない）。
- アクティブクーラーがあっても、4 コアで回し続けると 10 Hz でも 80 °C を越えてソフト温度制限がかかる。中央値への影響は小さいが、長い評価では温度も記録する。

## 2026-12-09 M1: ONNX エージェント（PC の中）

やったこと:

- `keipilot/safety.py` を新設し、安全層 3 つと `STAND_V` / `STAND_CAP` / `stand_update` を移した。`agent.py` と `data.py` は再エクスポートする。
  安全層をかける順序は `apply_safety` 1 か所にまとめ、`KeiPilotAgent.act` もこれを呼ぶ（計算と順序は前と同じ）。
- `keipilot/onnx_agent.py`: 条件特徴と `decode_speed` の numpy 版、`OnnxAgent`。
- `scripts/evaluate.py`、`scripts/demo.py` に `--agent onnx`（`--onnx`、`--onnx_threads`）。`--rig` は必須で、画像の枚数が合わなければエラー。タグは `<名前>_onnx`。
- `pyproject.toml` に extra `pi`（onnxruntime、pyzmq）。`uv.lock` を更新した（既存のパッケージの版は変わらず、uv の新しい書式で条件式が書き直された）。
- `tests/test_onnx_agent.py`（6 件）。

数値（`docs/raspi.md` M1）:

- 閉ループ 80 ステップ（1000:9000、expert が運転、同じ観測）で `KeiPilotAgent`（CPU fp32）と `OnnxAgent` の差: `path` は v0.10 0.42 mm / Mc 0.30 mm、`target_speed_raw` は 0.0006 / 0.0009 m/s。
- `--agent onnx` で 1000:9000 を完走: v0.10（front、`--brake_hold --red_hold`）、Mc（wide_narrow、標準の安全層）とも success、DS 1.00、違反なし。
- torch を import せずに `keipilot.safety` と `keipilot.onnx_agent` が読み込める（新しいインタープリターで `sys.modules` を見るテスト）。
- 既定の動きが変わっていないこと: `--agent model --ckpt runs/keipilot.pt --rig front --brake_hold --red_hold --only 1000:9000` を fbff447 の作業ツリーと今のコードで走らせ、
  結果の JSON は壁時計を除く 19 項目がすべて同じだった（success、1856 ステップ、599.2 m）。
- pytest（作業前と同じく `CHROME` なし）: 202 件通過、3 件失敗、8 件スキップ。作業前より通過が 6 件増え（新しいテスト）、失敗とスキップは作業前と同じ件・同じ理由。

設計図と違えたところ・気づいたこと:

- `decode_speed` の一致は「誤差 1e-6 以内」でなく「相対 1e-6 以内」で判定した。8 m/s 付近で 1.9e-6 の差が出て、これは float32 の刻み 2 つ分（ビンの和の順序の違い）。
- 公開の `keipilot.onnx`（v0.10）には `yield_tta` の出力がない（`keipilot.pt` には yield ヘッドがある）。v0.10 の標準の安全層は YieldHold を使わないので影響はない。
- `speed` / `stand` / `route` の入力がある ONNX にその値を渡せないときはエラーにした。PyTorch 版は「不明」の埋め込みを使うが、ONNX のグラフには入っていない。

## 2026-12-09 M0: Windows 機の足場

- uv 0.13.13（winget）、`uv sync --extra cpu`（torch 2.14.0+cpu）、`npm install`、重み 4 ファイル。expert のデモ（`--renderer keiview`、200 ステップ）が 15.1 it/s で完走した。
- `gl = "hw"`、`ANGLE (NVIDIA GeForce GTX 1050 Ti, D3D11)`。設計図の「GTX 1050」は 1050 Ti だった。
- `web/tools/ego_server.mjs` は Chrome を `C:/Program Files/Google/...` でしか探さない。この機械の Chrome は `Program Files (x86)` にあるので `CHROME` で指定した（コードはまだ直していない）。
- 描画時間（Chrome、RGB のみ、280 ステップ、中央値 / p95）: env.step は front 35.9 / 39.7 ms、wide_narrow 72.7 / 83.0 ms。表は `docs/raspi.md` M0。
- 作業前の pytest（`CHROME` なし）: 196 件通過、3 件失敗、8 件スキップ、26 分 48 秒。
  失敗の 3 件は Windows が原因で、今回の作業とは関係ない: `test_depth.py::test_collect_with_depth_in_keiview`（`collect.py` の `fork`）、
  `test_fill.py::test_chase_camera_is_the_pages` と `test_future_aux.py::test_train_runs_with_and_without_the_head`（子プロセスの出力を cp932 で読む）。
  KeiView のテストは「KeiView did not start」でスキップされた（ブラウザが見つからないため）。

走らせていないもの: M2 以降（このときは Pi 側の環境はまだなかった）。

---

# PROGRESS.md — KeiView の車と歩行者の作り直し

設計図: `CarRedesign_Handoff.md`（車）、`PedRedesign_Handoff.md`（歩行者）。
作業ブランチ: `car-ped-redesign-p0`（`main` の babe835 から。2026-11-23 に PR #69 で `main` へマージ）。新しい記録を上に足す。
絵は `docs/cars/` と `docs/people/` に JPEG（品質 0.9）で置いてある。撮ったときは PNG で、コミットの前に変換した（PNG のままだと 130 MB あったため）。

## 2026-11-23 別の PC での確かめ（pytest、RTX 3060 での計測、歩行者のデモ動画）

ここまでの作業をした PC では Python を走らせられなかったので、RTX 3060 の PC で確かめた。
同じ日に PR #69 として `main` にマージした（`41fbebd`）。

### pytest

- ブランチのまま（`b2586b1`）: 89 通過、1 スキップ。スキップした `test_keiview_draws_the_rig` も、`web/node_modules` を置いて走らせると通った。
- `main`（ReconView、PR #66〜#71）をマージしたあと（`5e2fcc7`）: 121 通過、4 スキップ、失敗 0。
  スキップは `runs/keipilot_mc14/last.pt` がない 2 件と `onnxruntime` がない 2 件で、この作り直しとは関係しない。
- マージの衝突は 2 か所。どちらも両方を残した。
  - `keisim/render/keiview.py`: `KeiViewRenderer` の引数に `main` の `depth_stitch` とこちらの `peds`。
  - `web/src/world/actors.js`: `main` の `detail()`（ReconView の split 表示の自車）と、こちらの `detailModel()`・`setBrake()`。
    `detail()` はこちらの `makeDetail()` を通るので、`?cardetail=2` では自車も作り直した車になる（画面では見ていない）。

Python 側の確かめ（pytest のほかに）

- 既定（`keiview_peds="plain"`）の KeiView の絵は、もとの `main`（`babe835`）とビット単位で同じ（13 フレーム × 2 台、RGB とラベル、2 回とも）。
- `keiview_peds="detail"` で変わるのは歩行者の画素だけ。不正な値は `ValueError`。
- マージの前後で、既定・`detail` どちらの絵も同じ（52 / 52 の配列）。
- `collect.py`・`evaluate.py`・`demo.py` の `--help` に `--keiview_peds` が出る。`tools/` の 4 本はコンパイルが通る。
- マージ後の `node tools/check.mjs --town 1000`、`golden.mjs`（既定と `cardetail=1` の 6 / 6 フレームが `main` と同じ）、
  `cars_check.mjs`、`people_check.mjs`: すべて RESULT: OK。

### RTX 3060 での計測

ANGLE（OpenGL 4.5）。ほかの仕事が同じ PC で動いていないときに測った。値は中央値で、括弧はいちばん速い回どうし。

歩行者（`node tools/people_bench.mjs`、45 m 以内に 20 人、いちばん遠い人 41 m）

| 条件 | 簡易 | 詳細 | 差 |
|---|---|---|---|
| エゴモードの 1 フレーム、歩行中、320 × 160・画質 medium（`--w 320 --h 160 --q medium`） | 5.15 ms | 6.01 ms | **+0.87 ms**（+0.84） |
| エゴモードの 1 フレーム、歩行中、1280 × 720・画質 high（既定） | 25.26 ms | 25.82 ms | +0.56 ms（+0.74） |
| 描くだけ、320 × 160・画質 medium | 2.71 ms | 3.58 ms | +0.87 ms（+0.84） |
| 描くだけ、1280 × 720・画質 high | 2.76 ms | 3.56 ms | +0.80 ms（+0.71） |
| `actors.update()`（姿勢の計算） | 0.028 ms | 0.18 ms | +0.15 ms |

設計図の「RTX 3060 で 3 ms 以内」を満たす。描画呼び出しは 1280 × 720 で 909 → 1253。

車（`node tools/cars_bench.mjs`、1280 × 720・画質 high、36 台、エゴモードのページ）

| 車 | 1 フレーム | 車の分 | 今の詳細モデルとの差 |
|---|---|---|---|
| なし | 2.85 ms（2.84） | — | — |
| 簡易 | 4.90 ms（4.72） | 2.05 ms | — |
| 今の詳細モデル（`cars.js`） | 3.75 ms（3.69） | 0.90 ms | — |
| 作り直し、`solid` | 4.14 ms（4.06） | 1.29 ms | **+10.4 %** |
| 作り直し、`tint` | 4.01 ms（3.95） | 1.16 ms | +6.9 % |
| 作り直し、`clear` | 4.03 ms（3.94） | 1.18 ms | +7.5 % |

不変条件 8 の 10 % を、`solid` だけがわずかに超える。ただし不変条件 8 はパイロットモードでの値で、これはエゴモードのページの同じ場面。

### 歩行者のデモ動画

- `kv_pedestrian.mp4` と同じルート（町 1000、エピソード 9001）は、今のシミュレーションでは歩行者の前で止まる場面がない。
  テストの 20 ルートを調べ、エキスパートが歩行者の前で止まる町 1003・エピソード 9000（昼）を撮った。
- ステップ 230〜400 の 17 秒（10 fps）。298〜343 でエキスパートが歩行者の前に止まる。エキスパートの運転なので左右は同じシミュレーション。
- 1280 × 640。左が簡易、右が詳細。上はモデルのカメラの 100° を 640 × 320・画質 medium（モデルの入力の 2 倍）、下は望遠 40°。
- 動画はリポジトリに入れていない（`runs/ped_demo/ped_plain_vs_detail_1003_9000.mp4`、git の管理外）。

### 走らせていないもの・確かめていないこと（2026-11-23）

- パイロットモードでの車の計測: `pilot_check.mjs` に `cardetail` を渡す選択肢がない。
- 内蔵 GPU での計測: この PC には RTX 3060 しかない。
- `evaluate.py`・`collect.py` を `--keiview_peds detail` で最後まで走らせること。単眼のリグでの `detail`。
- ReconView の split 表示と `?cardetail=2` の組み合わせ。
- 45 m の境目で簡易と詳細が入れ替わる瞬間は、動画に映る範囲でしか見ていない。

## 2026-11-22 車 P3・歩行者 P3

### 車 P3: 車型を増やす + 働く車と小物

作ったもの

- **車型は 8 → 21。** KeiSim の寸法の区分（`cars.js` の `carType` の 8 つ）は変えず、区分の中をハッシュで分ける（`cars2.js` の `SUBTYPES` と `carType2()`）。
  設計図の表は 20 と数えているが、表の行を数えると 21 になる（軽 SUV は 2 つの区分にまたがって 1 車型）。

  | 区分 | 車型（表の割合） |
  |---|---|
  | 軽 H ≤ 1.68 | 軽ハッチ `keihatch` 55、軽セダン型 `keisedan` 25、軽 SUV `keisuv` 20 |
  | 軽 H > 1.68 | 軽ハイトワゴン `keiwagon` 60、軽バン `keivan` 25、軽 SUV `keisuv` 15 |
  | 軽（白・銀） | 軽トラ `keitruck`（今の規則のまま） |
  | L < 4.35 | コンパクト `compact` 55、トールワゴン `tallwagon` 25、小型 SUV `smallsuv` 20 |
  | L ≥ 4.35 | セダン `sedan` 45、ステーションワゴン `wagon` 25、くさび形ハッチ `hatch` 30 |
  | 背高 H < 1.86 | SUV `suv` 60、角形 4WD `fourwd` 20、背高タクシー `talltaxi` 20 |
  | 背高 H ≥ 1.86 | ミニバン `minivan` 65、ワンボックス `onebox` 35 |
  | トラック | アルミバン `truck` 45、平ボディ `flatbed` 25、冷凍車 `reefer` 15、宅配車 `delivery` 15 |

- 新しい 10 車型（乗用）は側面形状の行と `STYLE` を足しただけで、ロフトの仕組みは同じ。軽バンとワンボックスは前ドアが前輪の上に来る。
  軽バンは 40 % が後ろの側面窓のない鉄板（パネルバン）。
- トラック 3 種はキャブが共通で、キャブの後ろだけ違う: 平ボディ（荷台とあおり、鳥居、積み荷 3 種: なし・資材・シート）、
  冷凍車（箱の前上に冷凍機）、宅配車（箱に基調色の帯）。
- **背高タクシーの色。** 「黒・紺・白のときだけ」なので、その色の SUV 区分では 55 %、ほかの色では 0 % にして、
  KeiSim の色の分布で均すと表の 20 % になるようにした（SUV と 4WD の割合も色ごとに調整）。
- **働く車と小物**（`chooseTrim()`、すべてハッシュと色で決まる）
  - タクシー: 背高タクシーは全部。セダンは黒・紺・白の 15 %。屋根に行灯、ドアに黄色の帯。
  - 郵便風: 赤系の軽バン。側面に白い帯。
  - パトカー風: 白いセダンの 3 %。屋根とピラーとドアの上半分を黒、屋根に赤色灯（マテリアル `beacon` を `actors.js` に 1 個）。文字や紋章はない架空の塗装。
  - 教習車: セダンの 2 %。屋根に表示板。
  - 初心者マーク・高齢者マーク: 働く車でない乗用車の 6 %、前後に 1 枚ずつ（黄と緑の平らな形）。
  - ルーフキャリア: SUV、角形 4WD、軽バンの 15 %。軽バンは半分がはしご付き。
  - 行灯、赤色灯、表示板、キャリアは箱からはみ出してよい部品として印を付けた（ドアミラーと同じ扱い）。
- `web/src/gallery_cars.js`: `?types=1`（区分ごとに全車型を並べる）、`?work=` `?mark=` `?carrier=` `?panel=` `?load=`。

検査（`node tools/cars_check.mjs`、RESULT: OK）

| 基準 | 結果 |
|---|---|
| 1 既定の絵 | エゴモード既定・`?cardetail=1` とも 6/6 フレームが `origin/main` と完全一致 |
| 2 箱 | 500 台すべて 0.0 mm。合わせ込みの補正は最大 0.62 % |
| 3 再現性 | 500/500 台 |
| 4 車型 | 500 台に 21 車型すべてが出る。区分の中の割合は、2 万台で表から最大 3.2 ポイント（基準 8）。500 台だけでは最大 8.8 ポイント |
| 4 同じ見た目 | 500 台中 0 台（基準 3 % 以下） |
| 5 平面形 | 乗用 16 車型 172 台で 94.5〜96.6 %。トラック 5 種は荷台と箱が四角なので判定から外したまま |
| 6 ラベル | `solid` と `clear` の両方で、車を描くと変わる 27,817 画素がすべてクラス 11 |
| 目安 | 1 台 最大 5,954 三角形（角形 4WD、目安 6,000）。メッシュは `cardetail=1` より最大 3 個多い（基準 +5） |
| 7 車輪、8 速さ | まだ（P4、P5） |

500 台に出た働く車と小物: タクシー 13、パトカー風 1、教習車 2、初心者 12、高齢者 14、キャリア 1、パネルバン 1、資材 2、シート 3。
**郵便風とはしご付きキャリアは 500 台に 1 台も出なかった**（赤系の軽バンは、区分と色の割合から見積もって全体の 0.2 % ほど）。ギャラリーで強制して形は確かめた。

計測（`node tools/cars_bench.mjs`、条件は前回と同じ。歩行者側の作業が同じ PC で動いている最中の値）: 今の詳細モデル 14.93 ms（最速 12.06）、
作り直し `clear` 15.20 ms（最速 12.70）。今の詳細モデルより 2〜5 % 重い。

絵（`docs/cars/`）

- `p3_types_<区分>_0..1.jpg`: その区分の車型を左から表の順に（前と後ろ）。`p3_all_0..1.jpg`: 全区分、各組の左が今、右が作り直し。
- `p3_work_taxi_0.jpg`、`p3_work_patrol_0.jpg`、`p3_work_school_0.jpg`、`p3_work_post_0..1.jpg`（赤い軽バン、はしご付きキャリア）
- `p3_mark_beginner_0..1.jpg`、`p3_mark_elder_0.jpg`、`p3_carrier_0.jpg`、`p3_flatbed_load1_0.jpg`、`p3_flatbed_load2_0.jpg`
- 働く車と小物の絵は、ギャラリーで全車に強制して撮ったもの（実際に出るのは上の割合）。

設計図と違えたところ・気づいたこと・決めてほしいこと

- **割合の判定は 2 万台でしている。** 設計図は「500 台で ±8 ポイント」だが、500 台では 1 区分が 30 台前後しかなく、
  偶然だけで 8 ポイント以上ずれる（今回の 500 台は最大 8.8）。「全車型が 500 台に出る」は 500 台で判定している。
- **平ボディは鳥居を H まで高くした。** 外接箱を L × W × H に合わせる基準のため。キャブより 0.2〜0.5 m 高い鳥居になる。
- **「軽セダン型」は低い屋根にできない。** 高さは KeiSim が決める（1.6〜1.68 m）ので、鼻を長くし前後のガラスを寝かせて見分けている。
- 宅配車の帯は基調色なので、白い車では箱と見分けがつかない。
- 郵便風の出る割合が低い。増やすなら、軽バンのうち赤系の割合ではなく「軽バンの何 % を赤い郵便風にする」と決める必要があるが、
  それは車体の基調色を変えることになり、不変条件 7（基調色は KeiSim の色のまま）に触れる。
- 三角形の余裕は角形 4WD で残り 46。P4 で車輪を別メッシュにするときに数え直す。

次（P4）: 車輪の回転と舵、ウインカー、夕方と霧の前照灯。

### 歩行者 P3: 配線

作ったもの

- `web/src/world/actors.js`（歩行者の部分だけ）: `ctx.pedDetail` のとき、簡易モデル（`makePed`）と新モデル（`makePerson`）を同じグループに入れ、
  カメラからの距離で切り替える。
  - `PED_DETAIL_DIST`（45 m）以内は新モデル、それより遠くと `view('model')`（KeiPilot のフレーム）は簡易。
  - 細い部品（杖、コード）は自転車と同じ `BIKE_FINE_DIST` 以内だけ出す。
  - 姿勢は毎回 `phase` から。前回の呼び出しからの時間は `ctx.time`（エゴモードの `q.t`）の差で、立ち姿への移りにだけ使う。
    時刻が戻ったときは「前回なし」として扱い、間が空いたときは 1 秒で頭打ち。
  - 遠くて簡易を出している人には姿勢の計算をしない。
  - `peddetail` を付けないときのオブジェクト構成は今と同じ。
- `web/src/main.js`: `ctx.pedDetail = params.get('peddetail') === '1'`（1 行）。
- `web/tools/ego_server.mjs`: `--peds plain|detail`（`--roads` と同じ流し方で、URL に `peddetail=1` を付ける）。
- **`web/src/world/people.js`: 裾を `SkinnedMesh` から、JavaScript で頂点を動かす普通のメッシュに替えた。**
  町の中で測ると、`SkinnedMesh` の裾 8 枚で 1 フレーム約 1.8 ms かかり、人の残り全部と同じくらい重かった（骨のテクスチャと専用のシェーダーのため）。
  骨 5 本・重みは同じで、見た目は替える前と同じ（下の表）。P2 で挙げた「P3 で `SkinnedMesh` の後始末が要る」は、これで要らなくなった。
- `web/tools/people_scene.mjs`（新規）: 検査と計測に使う、歩道のある道と歩行者の並び。
- `web/tools/people_bench.mjs`（新規）: 1 ページの中で簡易と詳細を交互に切り替えて測る。
- `web/tools/people_check.mjs`: ブラウザを使う検査を足した（`--no-browser` で省ける）。
- `web/README.md`: `--roads detail` の行の下に `--peds detail` の 1 行。

Python の変更（`keiview_roads` と同じ箇所すべて。どれも同じ形の数行）

| ファイル | 変更 |
|---|---|
| `keisim/config.py` | `EnvConfig.keiview_peds: str = "plain"` |
| `keisim/env.py` | `KeiViewRenderer(..., peds=self.cfg.keiview_peds, ...)` |
| `keisim/render/keiview.py` | 引数 `peds="plain"`（末尾に追加）、値の検査、`detail` なら `--peds detail` |
| `scripts/collect.py` | `--keiview_peds`、`cfg.keiview_peds`、`plain` 以外ならメタに記録 |
| `scripts/demo.py` | `--keiview_peds`、`cfg.keiview_peds` |
| `scripts/evaluate.py` | `--keiview_peds`、`cfg.keiview_peds`、出力名の接尾辞 `_kvpeds`、ジョブの引数に `keiview_peds` |
| `tools/kv_tta_survey.py`、`replay_kv_freeze.py`、`replay_kv_shadow.py`、`replay_kv_stop.py` | `cfg.keiview_peds = "plain"` を 1 行ずつ |

Python で確かめたこと・確かめていないこと

- 確かめた: 10 ファイルすべて `py -m py_compile`（3.13）が通る。Python 3.9 で `EnvConfig().keiview_peds` が `"plain"` を返す。
- 確かめた: `ego_server.mjs` を直接起動し、同じリクエストに対して、指定なしと `--peds plain` は同じ絵（ハッシュ一致）、`--peds detail` は違う絵を返す。
- **確かめていない: `pytest`、`KeiViewRenderer` の起動（この PC の Python に `cv2` がなく import できない）、`collect.py` `demo.py` `evaluate.py` の実行。**
  Python から `--peds detail` がサーバーに届くところは、コードを読んだだけ。
- シミュレーション（当たり判定、乱数、`ped` の並び）には触っていない。

検査（`node tools/people_check.mjs`、RESULT: OK。P0〜P2 の項目もすべて OK のまま。車の P3 と合わせた最終の木で走らせ直した）

| 基準 | 結果 |
|---|---|
| 1 既定の絵 | `node tools/golden.mjs`: エゴモード既定・`?cardetail=1` とも 6/6 フレームが `origin/main` と完全一致 |
| 3 ラベル | 歩行者 24 人を描くと変わる 4,660 画素がすべてクラス 12。その 100.0 % で RGB も変わる（ラベルと絵の姿勢がずれていない） |
| 距離の切り替え | 45 m 以内の 20 人はすべて詳細、それより遠い 4 人はすべて簡易 |
| `view('model')` | 24 人すべて簡易。`view('main')` で詳細に戻る |
| 大きさ | 10 m 先の同じ人の画素の行数、簡易 / 詳細: 40/42、47/48、33/32、40/41、34/34（基準 4 行は自分で置いた） |
| エゴモードの立ち姿 | 同じ `phase` のフレームが 0.5 秒続くと両足がそろう。時刻が戻っても、何分も空いても壊れた数値は 0 |
| 後始末 | 全員を作り直す 2 回目と 5 回目で、ジオメトリ 574・テクスチャ 37 のまま |
| 裾の替え前後 | ギャラリーの静止画 4 枚のうち 2 枚が完全一致、残り 2 枚は 84 万画素中 7〜8 画素が最大 13 階調違うだけ |
| 7 | `node tools/check.mjs --town 1000`: RESULT: OK |

基準 6 速さ（`node tools/people_bench.mjs`、GTX 1050 Ti、45 m 以内に 20 人。基準は RTX 3060 で 3 ms 以内）

| 条件 | 簡易 | 詳細 | 差 |
|---|---|---|---|
| エゴモードの 1 フレーム、歩行中、320 × 160・画質 medium | 11.59 ms | 14.00 ms | **+2.41 ms**（いちばん速い回どうしで +2.15） |
| 描くだけ、1280 × 720・画質 high | 8.99 ms | 11.64 ms | +2.65 ms（同 +1.01） |
| `actors.update()`（姿勢の計算） | 0.05 ms | 0.32 ms | +0.27 ms |

- 裾を替える前は、描くだけで +6.48 ms（いちばん速い回どうしで +3.61）だった。
- 1280 × 720 のエゴフレームも測ったが、絵の読み戻しが 50 ms 近くかかり、差は −3.69〜+0.96 ms とばらついて読めなかった。
- 計測中、同じ PC で車の作業が動いていた。RTX 3060 では測っていない。

絵（`docs/people/`）

- `p3_town_plain_0..1.jpg`、`p3_town_detail_0..1.jpg`: 町 1000 の歩道の同じフレーム（0 は最初、1 は 1 秒後で、立っている人が立ち姿に落ち着いたところ）
- `p3_town_zoom_plain_0.jpg`、`p3_town_zoom_detail_0.jpg`: 同じ場面の望遠
- `p3_town_compare_0..1.jpg`: 上が簡易、下が詳細の 1 枚（1 が望遠）

設計図と違えたところ

- **デモ動画（`kv_pedestrian.mp4` と同じ場面）は撮っていない。** Python のシミュレーションをこの PC で走らせられないため。
  代わりに、町の歩道に 16 人を置いた同じフレームの静止画を新旧で撮った。
- **裾は `SkinnedMesh` をやめた。**
- 細い部品を消す距離は設計図にないので、自転車の `BIKE_FINE_DIST` に合わせた。
- 遠い人の姿勢を計算しない。近づいた最初のフレームは「前回なし」と同じ扱いで歩きの姿勢になる。

気づいたこと・決めてほしいこと

- **詳細な歩行者の重さは描画呼び出しの数で決まっている。** 1 人あたり 14〜16 メッシュ × 3 パス。さらに軽くするなら、剛体をまとめる必要がある
  （姿勢を頂点で動かす形になり、作り直しに近い）。
- **`evaluate.py` の出力名に `_kvpeds` を足した。** `_kvdetail`（路面）と同じ扱いだが、名前はこちらで決めた。
- `evaluate.py` のジョブの引数に `keiview_peds` が増える。保存済みの結果 JSON にはこのキーがないが、読むときは既定の `plain` になる。
- 45 m の境目で簡易と詳細が入れ替わる瞬間の見え方（色や体格の差）は、動かしては見ていない。
  類型によっては服の色が変わる（会社員は緑のシャツの人が黒いコートになる、など。設計図の「固定パレット」のとおり）。

歩行者は設計図の P3 まで終わった。残りは、Python を走らせられる環境での `pytest` とデモ動画。

### 走らせていないもの・確かめていないこと（2026-11-22）

- `uv run pytest`、Python からの実行全般（上の「確かめていない」のとおり）。
- `node tools/pilot_check.mjs`: `web/models/keipilot.onnx` がない。パイロットモードの既定（`cardetail` 1）の分岐は変えていない。
- デモ動画、RTX 3060 での計測、パイロットモードと内蔵 GPU での車の計測。
- 歩行者の動きは静止画でしか見ていない。

## 2026-11-21 車 P2 の残り・歩行者 P2

### 車 P2 の残り: 運転者、ホイール、塗り分け、ナンバー、ハイライトの試し

作ったもの

- **運転者。** 右席に胴・頭・腕の暗い影。路上駐車の車には乗せない。
  見分け方: ブラウザの路上駐車は `drawList` の id が `PARKED_ID`（100000）以上なので、行は足さずに id で見分ける。
  ほかに、行の 13 番目の項目が 0 なら「乗っていない」として扱う（任意の項目。なければ乗せる）。
  **Python のエゴモードは車の行に見分けがないので、路上駐車の車にも運転者が乗る。** 消すには `keiview.py` が 13 番目の項目を
  送る必要がある（Python 側は変えていない）。
  運転者は別メッシュにせず車内のメッシュに焼き込み、乗る・乗らないで別のモデルを作る（描画呼び出しを増やさないため）。
- **ホイール 5 種**: 鉄 + キャップ `cap`、5 本スポーク `spoke5`、10 本スポーク `spoke10`、ディッシュ `dish`、黒 `black`。トラックは `steel`。
  車型ごとの一覧からハッシュで選ぶ。タイヤは回転体で作り直し、側面に段（肩が側壁より 1.2 cm 出る）を付けた。
  回転体にしたので三角形は減った（SUV で 1 台あたり約 270。合計の変化からの概算。運転者とナンバーの数字に回した）。
- **塗り分け**: 軽の 2 トーン屋根（20 %。白、淡い色の車は黒）、SUV の黒い屋根（15 %）、黒いピラー（残りの 25 %。濃い色の車は除く）。
  屋根とピラーのマテリアルを替えるだけで、三角形は増えない。車体の基調色は KeiSim の色のまま。
- **ナンバー**: 4 桁の数字（7 セグメント風の平らな線。上位の 0 は点）とハイフン、上に 1 本線。数字はハッシュから。
  軽は黄色、トラックは緑に白い数字（マテリアル `plateG` を `actors.js` に 1 個）、ほかは白。タクシーの緑は P3。
- **ハイライト**（`cardetail=2` の既定。`?carshine=0` で消す）: 車体色のトゥーンマテリアルに足す明るい帯。
  面が横向きから上向きに変わるところ（肩、屋根の縁、ボンネットの縁）に、日が当たっているときだけ出る。
  濃い色でも淡い色でも同じ明るさになるようにした（P0 で挙げた「濃い色の日なた側が一色に見える」への手当て）。
- `web/src/gallery_cars.js`: `?wheels=1`、`?paint=1`、`?shine=1,0`、`?driver=0`。

検査（`node tools/cars_check.mjs`、RESULT: OK）

| 基準 | 結果 |
|---|---|
| 1 既定の絵 | エゴモード既定・`?cardetail=1` とも 6/6 フレームが `origin/main` と完全一致 |
| 2 箱 | 500 台すべて 0.0 mm。合わせ込みの補正は最大 0.62 % |
| 3 再現性 | 500/500 台（車型、顔、ホイール、塗り分け、ナンバー、三角形数、頂点） |
| 運転者 | 500/500 台で、駐車として作ると運転者の分だけ三角形が減る。ブラウザでも id 7 と id 100007 の同じ車が 5,692 と 5,560 三角形 |
| 5 平面形 | 乗用 6 車型で 94.5〜96.2 % |
| 6 ラベル | `solid` と `clear` の両方で、車を描くと変わる 27,675 画素がすべてクラス 11 |
| 目安 | 1 台 最大 5,848 三角形（SUV、目安 6,000）。メッシュは `cardetail=1` より最大 3 個多い（基準 +5） |
| 4 多様さ、7 車輪、8 速さ | まだ（P3、P4、P5）。ホイールと塗り分けの出方は `cars_check` が車型ごとに出す |

計測（`node tools/cars_bench.mjs`、条件は前回と同じ。歩行者側の作業が同じ PC で動いている最中の値）

| 条件 | 中央値 | いちばん速い回 |
|---|---|---|
| 今の詳細モデル | 13.64 ms | 10.86 ms |
| 作り直し、`clear` | 14.48 ms | 11.31 ms |

今の詳細モデルより 4〜6 % 重い。P2 の部品を入れる前（5〜10 %）から増えていない。描く三角形は 5,742,143（前回 5,740,091）。

絵（`docs/cars/`）

- `p2_wheel_cap|spoke5|spoke10|dish|black_0.jpg`: ホイール 5 種
- `p2_paint_keiwagon_0.jpg`、`p2_paint_suv_0.jpg`: 左から 1 色、白い屋根、黒い屋根、黒いピラー
- `p2_plate_0..1.jpg`（前と後ろ）、`p2_plate_truck_0.jpg`（緑）
- `p2_shine_176|36|40|236_0.jpg`: 赤、青、黒、白。**手前がハイライトあり**、奥がなし（日なた側から）
- `p2_all_0..1.jpg`: 全車型。各組の左が今、右が作り直し

気づいたこと・決めてほしいこと

- ~~ハイライトを既定にするか。~~ → 既定に決まり、切り替えた（2026-11-22）。切り替え後も `cars_check.mjs` は RESULT: OK（既定の絵と `cardetail=1` は完全一致）。
  黒と青でははっきり効き、白ではほとんど見えない。日陰側には出ない。
- **Python のエゴモードで、路上駐車の車から運転者を消すかどうか。** 消すなら `keiview.py` に 1 項目足す（描画への受け渡しだけで、
  シミュレーションは変わらない）。この PC では pytest を走らせられないので手を付けていない。
- 三角形の余裕は SUV で残り約 150。P3 の屋根の付属物（行灯、ルーフキャリア）は入るが、P4 で車輪を別メッシュにすると数え方が変わる。
- ホイールは車体のメッシュに焼き込んだまま（回転は P4）。

次（P3）: 車型を 20 に増やす、働く車と小物。

### 歩行者 P2: 歩きの癖

作ったもの

- `web/src/world/people.js`: 類型ごとの歩きの係数 `HABITS` と、個人差を足す `habitOf()`。`makePerson()` の返り値に `habit` と `caneLen` を足した。
  `personHabit(h, cols, id)` と `HABITS` を export。個人差は見た目とは別の乱数列から取るので、P1 の見た目（類型、部品、色）は変わらない。
- `gaitOf(fit, habit)`: 腰の上下動、骨盤のひねり、腰の高さは足の届く範囲を変えるので、歩きの解と一緒に解く。
- 「歩幅やや大」: 遊脚が着地点より先まで振り出てから戻る。接地中の足の動きは変えていない。
- 手に持つ物: 腕より位相 0.7 rad 遅れて振り子のように揺れる。揺れの大きさは物ごと（レジ袋 1.1、手さげ 0.8、スクールバッグ 0.55、鞄 0.45、傘 0.4）。
- 杖: 反対側の足が着くときに突き、周期の 36 % のあいだ地面のその場所に立つ。手は杖の上に IK で乗せる。立ち姿では体の横に立てる。
- スマホを見る人は頭を 0.3 rad 下げる。買い物客は荷物を持つ側の肩が下がる。高齢者の前傾は立ち姿でも 65 % 残る。
- 裾（スカート・コート）: 骨 5 本の `SkinnedMesh` にした。上の輪は骨盤と一緒に回り、中ほどの輪と下端は前と後ろの骨で動く。メッシュ数は変わらない。
- 肩: 肩関節を下げ、胴の肩の楕円を広げて腕の付け根の球とつないだ（P1 の「上着の肩に角が立つ」）。
- 走る子ども: シャツの裾を長く広くした。スカートは脚に押される量を半分までに抑えた（膝は裾から出る）。
- `web/src/gallery_people.js`: `?sync=1`（全員の位相と速さをそろえる）、`?file=1`（類型を縦一列に並べ、真横から見比べる）。

類型ごとの係数（`HABITS`）と、検査で測った出方（類型ごとに 6 人の平均）

| 類型 | bob | arm | lean | tw | lift | reach | crouch | drop | 腰の上下 | 腕の振り | 前傾 | 足の振り出し | 肩の下がり |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 小学生 | 1.3 | 1.35 | 0 | 1.1 | 1.3 | 0 | 0 | 0.02 | 1.75 % h | 98° | 7.4° | 1.93 % h | 0.0° |
| 中高生 | 1 | 1 | 0 | 1 | 1 | 0 | 0 | 0.02 | 2.38 % h | 50° | 1.8° | 0.85 % h | 1.1° |
| 会社員 | 0.9 | 1.12 | −0.022 | 1.25 | 0.95 | 1 | 0 | 0.015 | 2.14 % h | 55° | 0.6° | 1.95 % h | 0.9° |
| 買い物客 | 1 | 0.95 | 0.005 | 0.95 | 1 | 0 | 0 | 0.055 | 2.41 % h | 46° | 2.3° | 0.79 % h | 3.2° |
| 高齢者 | 0.55 | 0.5 | 0.11 | 0.7 | 0.6 | 0 | 0.005 | 0.02 | 1.30 % h | 24° | 8.0° | 0.87 % h | 1.1° |
| 作業員 | 1 | 1 | 0 | 1 | 1 | 0 | 0 | 0.02 | 2.45 % h | 47° | 2.3° | 0.74 % h | 1.1° |
| 普段着 | 1 | 1 | 0 | 1 | 1 | 0 | 0 | 0.02 | 2.43 % h | 46° | 2.1° | 0.68 % h | 1.1° |

- 個人差: bob、arm、tw は類型の値の ±10 %、lean は ±0.01 rad、lift は ±5 %。
- 右 5 列の測った値は、最後の小さな修正（裾と子どものシャツ）の前の回のもの。その後の回でも判定は OK だが、数値は読み直していない。
- 小学生の腕の振りと前傾が大きいのは、係数に加えて走りになるため。

検査（`node tools/people_check.mjs`、RESULT: OK。車の P2 と合わせた最終の木で走らせ直した）

| 基準 | 結果 |
|---|---|
| 1 既定の絵 | `node tools/golden.mjs`: エゴモード既定・`?cardetail=1` とも 6/6 フレームが `origin/main` と完全一致 |
| 2 再現性 | 200/200 人が 2 回とも同じ |
| 4 足が滑らない（類型ごと 6 人） | 小学生 1.0、中高生 1.2、会社員 1.2、買い物客 1.2、高齢者 1.4、作業員 1.2、普段着 1.2 cm（基準 3 cm） |
| 4 足が滑らない（P0 からの組） | 大人 最大 1.4 cm、子ども 最大 1.1 cm |
| 癖が類型で違う | 腕の振り: 小学生 > 中高生 > 高齢者。高齢者は上下動が小さく前傾。会社員は直立で足を先まで振り出す。買い物客は肩が下がる |
| 個人の癖 | 42 人で、2 回とも同じ、類型の値の 10 % 以内、腕の振りは 42 通り |
| 杖（6 人） | 接地中の先のずれ 最大 0.5 cm（基準 3 cm）、接地は周期の 37 %、握りと杖の頭のずれ 最大 8.3 mm（基準 15 mm は自分で置いた） |
| 手に持つ物（14 人、5 種） | 同じ側の脚にいちばん近づいて 4.5 cm（めり込みなし。基準は自分で置いた） |
| 裾 | 裾のある 22 人で、脚のはみ出し 0.0 cm |
| 目安 | 最大 2,416 三角形（買い物客）、メッシュ最大 16 個 |
| 膝 | 大人 接地中 15〜35°（35° は高齢者）、子ども 30〜67° |
| 3 ラベル画像、6 速さ | まだ（P3 の配線が要る） |

絵（`docs/people/`）

- `p2_types_0..5.jpg`: 7 類型を縦一列で真横から、1 周期を 6 コマ（左から小学生、中高生、会社員、買い物客、高齢者、作業員、普段着、乗り手）
- `p2_cane_0..5.jpg`: 杖の 1 周期。`p2_elder_stand_0.jpg`: 高齢者の立ち姿
- `p2_tote_0..5.jpg`: 手さげの 1 周期。`p2_box_0..1.jpg`: 箱
- `p2_skirt_0..5.jpg`: スカートの 1 周期
- `p2_shoulders_0.jpg`: 上着の肩。`p2_kid_0..1.jpg`: 走る子ども
- `p2_all_0..1.jpg`: ギャラリーの全景（1 枚目は歩き、2 枚目は前の列が止まった時刻）

設計図と違えたところ

- **裾は「円錐台 1 個」を骨で曲げる形にした。** 行列だけの円錐台だと歩幅で釣鐘形になるため。メッシュは 1 個のままだが `SkinnedMesh` になった。
- **「歩幅やや大」は遊脚の振り出しと骨盤のひねりで見せた。** 1 歩の長さは KeiSim と同じ。
- **杖の接地は周期の 36 %。** 足と同じ 56 % にすると、1 歩 0.75 m のあいだ杖が前後 26° まで倒れる。
- **走る子どものスカートは脚を覆いきらない。** 押される量を抑えたので、膝が裾から出る。

気づいたこと・決めてほしいこと

- **P3 の配線で `SkinnedMesh` の後始末が要る。** `actors.js` の `drop()` はジオメトリしか捨てないので、裾の骨のテクスチャ（`skeleton.dispose()`）を
  足す必要がある。エゴモードのラベル画像と裾の組み合わせも P3 まで確かめられない。
- **走る子どものシャツの腰に、濃い色の小さな点が残る。** 骨盤が裾の面を突き抜ける。裾を広げて減らしたが、消えてはいない。
- **走る子どものスカートは後ろへ箱形に張り出すコマがある。**
- **高齢者の歩幅は KeiSim のまま 0.75 m。** 前傾と小さい腕の振りで年配に見せているが、歩幅そのものは若い人と同じ。
- **スカートの断面を四角寄りにした。** 腿の外側まで覆うため。真上から見ると角が立つ。

次（P3）: `actors.js` の距離切り替え、`ego_server.mjs --peds`、`EnvConfig.keiview_peds`、デモ動画。Python 側に手が入る段階。

### 走らせていないもの・確かめていないこと

- `uv run pytest`: この PC に uv がない（Python 3.9）。Python 側のファイルは変えていない。
- `node tools/pilot_check.mjs`: `web/models/keipilot.onnx` がない。パイロットモードの既定（`cardetail` 1）の分岐は変えていない。
- `node tools/check.mjs --town 1000`: RESULT: OK（最終の木で）。
- 歩行者の動きは 1 周期 6 コマの静止画で確かめた。歩きから立ち姿への移りの途中と、持ち物の揺れの滑らかさは見ていない。
  傘、スクールバッグ、レジ袋の揺れは検査の数値だけで、絵では手さげと鞄しか見ていない。
- 車の計測はエゴモードのページ。パイロットモードと内蔵 GPU では測っていない。

## 2026-11-21 車 P2 の一部: 透けるガラスの試しと車内

Astra のデザイン案（ガラスが透けて車内と向こう側が見える）を受けて、P2 のうち車内とガラスだけを先に作った。
塗り分け、ホイール、運転者、ナンバーの数字、ハイライトはまだ。

作ったもの

- `web/src/world/carglass.js`（新規）: `cardetail=2` 用の透けるガラス `carGlass2(M, kind)`。`cars.js` の `carGlass()` と同じ見え方
  （空の映り込み、斜めのハイライト）で、色の濃さと空の映り込みの量を変えられる。`tint`（少し透ける）と `clear`（よく透ける）。
  `solid` は `cars.js` のガラスそのもの。**奥行きを書き込む**点だけ違う（下の「ラベル」）。
- `web/src/main.js`: `?carglass=solid|tint|clear`。**`cardetail=2` の既定は `clear`**（絵を見てもらって決まった。`cardetail=1` は今のガラスのまま）。
- `web/src/world/actors.js`: ガラスの切り替えと、座席用のマテリアル `seat` を 1 個。透けるガラスは輪郭線の下描きから外す
  （外さないと車内の輪郭線が出ない）。
- `web/src/world/cars2.js`: 暗い箱だった車内を作り直した。
  - ベルトラインから下の桶（床は車輪の上の高さ。タイヤが室内に出ないように）、屋根の内張り、ピラーの内側の面
  - 前席 2、後席のベンチ（ミニバンは 3 列、トラックは 2 席）、ヘッドレスト、ダッシュボード、右ハンドル
  - 座席の高さは屋根とリアガラスに合わせて決める（セダンの寝たリアガラスを突き抜けない）
- `web/src/gallery_cars.js`: `?glass=solid,tint,clear`（同じ車を 3 種のガラスで並べる）、`?lines=0`（車内の輪郭線なし）。
- `web/tools/cars_bench.mjs`（新規）: 町の中でフレーム時間を測る。1 ページの中で条件を順に切り替えるので、条件どうしが同じ外乱を受ける。

測った結果（`node tools/cars_bench.mjs`、GTX 1050 Ti、1280 × 720、画質 high、町 1000、70 m 以内に車 36 台 = 走行 24 + 駐車 12）

| 条件 | 1 フレーム（中央値） | いちばん速い回 | 描画呼び出し | 三角形 |
|---|---|---|---|---|
| 車なし | 8.61 ms | 8.52 ms | 393 | 5,195,293 |
| 今の詳細モデル（`cardetail=1`） | 11.78 ms | 10.68 ms | 1,329 | 5,418,373 |
| 作り直し、`solid` | 12.65 ms | 11.50 ms | 1,452 | 5,742,171 |
| 作り直し、`tint` | 12.41 ms | 11.12 ms | 1,416 | 5,740,091 |
| 作り直し、`clear` | 12.93 ms | 11.16 ms | 1,416 | 5,740,091 |

- **ガラスを透かすこと自体の負荷は測れない大きさ。** 3 種の差は回ごとのばらつき（同じ条件で 11〜13 ms）より小さく、
  いちばん速い回では透ける 2 種のほうが `solid` より速い（輪郭線の下描きからガラスが抜けて、描画呼び出しが 36 減るため）。
- **作り直した車そのものは、今の詳細モデルより 1 フレームあたり 5〜10 % 重い**（この場面で +0.6〜1.2 ms）。
  描く三角形が 1 台あたり約 9,000 増え（影と輪郭線の下描きの分も含めた数）、メッシュが 1 台あたり約 1 個増えたため。
  基準 8（10 % 以内）の際にいる。P2 の残りで三角形とメッシュを増やすなら、P5 までに減らす手当てが要る
  （候補: 座席を `trim` と同じ材質にしてメッシュを 1 個減らす、遠い車は車内を省く）。
- 計測はエゴモードのページ。パイロットモード（基準 8 の条件）はこの PC にモデルがなく走らせていない。内蔵 GPU でも測っていない。

検査（`node tools/cars_check.mjs`）

| 基準 | 結果 |
|---|---|
| 1 既定の絵 | エゴモード既定・`?cardetail=1` とも 6/6 フレームが `origin/main` と完全一致 |
| 2 箱、3 再現性、5 平面形 | P1 と同じ（0.0 mm、500/500、94.5〜96.3 %） |
| 6 ラベル | `solid` と `clear` の両方で、車を描くと変わる 27,701 画素がすべてクラス 11。画素数も同じ（ガラスを透かしてもラベル画像は変わらない） |
| 目安 | 1 台 最大 5,902 三角形（SUV、目安 6,000）。メッシュは `cardetail=1` より最大 2 個多い（基準 +5） |

絵（`docs/cars/`）

- `p2_glass_<車型>_0..2.jpg`: 左から `solid`、`tint`、`clear`。斜め前、斜め後ろ、真横（軽トラは 2 枚、トラックは 1 枚）。
- `p2_glass_nolines_0.jpg`: `clear` で車内の輪郭線を出さない版（比べる相手は `p2_glass_compact_0.jpg` の右端）。
- `p2_town_solid_0.jpg` `p2_town_tint_0.jpg` `p2_town_clear_0.jpg`: 町の中の同じフレーム（検査用の配置なので車は歩道にいる）。

気づいたこと・決めてほしいこと

- ~~どのガラスを `cardetail=2` の既定にするか。~~ → `clear` に決まり、切り替えた。切り替え後も `cars_check.mjs` は RESULT: OK（既定の絵は完全一致、ラベルは `solid` と `clear` で同じ 27,701 画素）。
- **車内の輪郭線を出すか。** 出すとセル調にそろうが、座席の線で窓の中がにぎやかになる（`?lines=0` で比べられる）。
- **ガラスの奥行き。** 今のガラスは奥行きを書かないので、ラベル画像は「ガラスのすぐ後ろに暗い箱がある」ことに頼っていた。
  透けるガラスは奥行きを書くようにし、後ろに何があってもガラスの画素がクラス 11 になるようにした。
  その代わり、ガラス越しのほかの半透明のもの（別の車のガラスなど）は、描く順によっては隠れる。絵では気づかなかった。
- **運転者がいないと、透けたときに空の車が走って見える。** 設計図の P2 に「右席に胴と頭の影（走っている車だけ）」がある。次に入れたい。
- 三角形の余裕は SUV で残り約 100。運転者（約 60）は入るが、ホイール 5 種とナンバーの数字までは入らない。

## 2026-11-21 車 P1・歩行者 P1（P0 の絵の確認を受けて）

### 車 P1: 8 車型をロフトに移す + 顔

作ったもの

- `web/src/world/cars2.js`: 8 車型すべてがロフト。`cars.js` の車体には戻らない（`import` は `carType` だけ）。
  - 乗用の 6 車型（compact、keihatch、keiwagon、sedan、suv、minivan）は `design()` の表の 6 行を写し、車型ごとの `STYLE`
    （角の丸み、絞り、フェンダー、ガラスの倒れ込み、いちばん後ろのピラーの幅）を足した。
  - 軽トラと 2 t トラックは**キャブだけロフト**（設計図どおり）。荷台・あおり・鳥居・箱・フレームは今と同じ箱。
    キャブの側面形状は `cars.js` の `buildKeiTruck` / `buildTruck` の寸法から同じ形式の行にした。
  - 車型ごとの差: セダンは太い C ピラーとトランク、軽ワゴンとミニバンはスライドドアのレールと前の三角窓（仕切りはガラスと一緒に傾く）、
    SUV は樹脂の裾（アーチの縁、サイドシル、前後のバンパー下）とルーフレール。
- `web/src/world/carface.js`（新規）: 顔の部品。すべてロフトの皮に貼った部品で、車ごとに `hash(id, L, W, H, 色)` で選ぶ。
  - 前照灯 5 形: 横長 `wide`、つり目 `slant`、細目 `slim`、丸目 `round`、縦型 `tall`。レンズの中に暗い枠と明るい芯。
  - グリル 4 種: 横桟 `bars`、六角 `hex`、一本線 `line`、なし `none`。
  - デイライト（全体の 40 %）: 前照灯の下の線 `brow` か、バンパーの角の縦線 `fang`。ない車の半分にフォグランプ。
  - バンパー: 下の開口（広い・狭い）、ナンバーのくぼみ（暗い縁）。
  - 尾灯 5 種: `tall` `slim` `wrap` に、横一文字 `bar` と L 字 `ell`。白い後退灯の区画つき。制動の仕組みはそのまま（`tails`）。
  - 車型ごとに前 4 種・後ろ 3 種（軽トラとトラックは前 3 種・後ろ 3 種: 角形・丸目・縦型／横箱・縦箱・丸 2 灯）。
- `web/src/gallery_cars.js`: `?faces=1`（車型ごとに 1 台を、顔を順に替えて並べる）。
- `web/src/world/actors.js`: ギャラリー用の `detailModel` に顔の指定を通す引数を足しただけ。

検査（`node tools/cars_check.mjs`、RESULT: OK）

| 基準 | 結果 |
|---|---|
| 1 既定の絵 | エゴモード既定・`?cardetail=1` とも 6/6 フレームが `origin/main` と完全一致（RGB とラベル） |
| 2 箱 | KeiSim の分布の 500 台すべて（8 車型）で外接箱と L × W × H の差 0.0 mm。合わせ込みの補正は最大 0.60 % |
| 3 再現性 | 500/500 台が 2 回とも同じ（車型・顔・三角形数・頂点） |
| 5 平面形 | 乗用 6 車型 72 台で L × W の 94.5〜96.3 %。トラック 97.7〜98.2 %、軽トラ 97.8〜98.0 % は荷台と箱が四角なので判定から外した |
| 6 ラベル | `?cardetail=2` で車を描くと変わる 27,701 画素がすべてクラス 11 |
| 目安 | 1 台 最大 5,640 三角形（SUV）。メッシュは `cardetail=1` より最大 1 個多い（基準 +5） |
| 4 多様さ、7 車輪、8 速さ | まだ（P3、P4、P5）。顔は 500 台で全種類が出ている（`cars_check` が車型ごとの数を出す） |

車型ごとの三角形数の最大: compact 5,216、keihatch 4,766、keiwagon 4,826、sedan 5,116、suv 5,640、minivan 5,344、keitruck 3,436、truck 4,240。

絵: `docs/cars/p1_faces_<車型>_0.jpg`（前）と `_1.jpg`（後ろ）: その車型の顔を左から順に。`p1_all_0..1.jpg`: 全車型、各組の左が今、右が作り直し。

気づいたこと・決めてほしいこと

- **平面形の基準はトラックに当てはまらない。** 荷台と箱を四角のままにする限り 97 % を超える。P3 で荷台の種類を増やすときに、
  トラックを基準から外すか、箱の角を丸めるかを決める。
- **ナンバーの 4 桁の数字と、トラックの緑のナンバーは P2 に回した。** 設計図の 4.4 にあるが、段階の表では P2 が「ナンバー」。
  緑は新しいマテリアルが要る（`actors.js` に 1 行）。今は軽が黄色、ほかは白。
- **六角グリルはナンバーと重なる。** グリルがバンパーまで下がる形なので、ナンバーはグリルの上に載る（実車にもある形）。
- **面に貼る部品の幅。** 角を回り込む帯は 7 cm 以下の刻みにしないと、丸い皮の内側にもぐって縞になる。SUV の裾とトラックのバンパーで起きたので直した。
- **軽トラの鳥居を 4 cm 下げた。** 今のモデルは H + 4 cm まであり、箱の基準（1 cm）を超えるため。前後のはみ出し（バンパーとナンバーで約 5 cm）も箱に収めた。
- **2 t トラックのフレームを細くした。** 今のモデルは幅の 94 % あって前輪と重なる。幅 46 % にし、荷台の下にサイドガードとタンクを足した。
- `design()` の表の二重管理は 6 行になった。P5 で `cardetail=2` に切り替えたあと `cars.js` を残すかどうかで、表の置き場所を決めたい。
- P0 で挙げた「肩の線が見えない」「濃い色の日なた側が一色」は P2（ハイライトの試し）のまま。

次（P2）: 塗り分け、ホイール 5 種、車内、運転者、ナンバーの数字、ハイライトの試し。

### 歩行者 P1: 類型と部品

作ったもの

- `web/src/world/people.js`: `personHash(id, round(h*100), q8(shirt))` から乱数列を作り、類型と全部品を決める `lookOf()`。
  `makePerson()` の返り値に `type` と `look` を足した。`personLook` `personType` `PERSON_TYPES` `TYPE_BANDS` `KID_BELOW` を export。
- 類型は設計図の身長帯と重みのまま。1.40 m 未満は小学生、表のどの帯にも入らない 1.40〜1.50 m は買い物客か普段着。
- 体型の係数 3 つ: 肩幅、胴回り、頭の大きさ（頭身）。
- 胴の表面に沿う帯で、シャツの V、ネクタイ、リボン、反射帯、肩ひも、斜めがけのひも、ポケットを貼る。
- 裾（スカート・コート）は骨盤の位置に付けた釣鐘形 1 個。毎フレーム行列だけで前後に広げ、下端を前後にずらして両脚を収める。
- 腕は最小限: 手さげの腕は振りを 0.28 倍、杖 0.12 倍、斜めがけ側 0.55 倍。スマホと箱は胴の前の定位置へ `twoBone`。
- `web/src/gallery_people.js`: 既定が 7 類型 × 4 人の列。`?only=office,elder`、`?rows=`、`?has=box,cap`（部品で絞る）。右端に自転車の乗り手。

類型と部品

| 類型 | 2 万人での割合 | 服 | 持ち物 |
|---|---|---|---|
| 小学生 | 1.40 m 未満の全員 | 半そで、半ズボンかスカート、黄色い帽子 2 種 | ランドセル 85 % |
| 中高生 | 11.1 % | ブレザー、詰襟、ニットベスト、スカートかスラックス | スクールバッグ、斜めがけ、リュック、スマホ |
| 会社員 | 21.1 % | スーツ、コート 15 %、スカート 20 % | ビジネスバッグ、斜めがけ、傘、スマホ |
| 買い物客 | 18.1 % | 普段着 5 種 | エコバッグかレジ袋、斜めがけ |
| 高齢者 | 9.0 % | ベスト 70 %、ゆったりしたズボン、白髪 | 杖 44 %、手さげ、斜めがけ |
| 作業員・配達員 | 9.1 % | 作業着と反射ベスト、または制服 | 箱 37 %、工具バッグ、ヘルメットか帽子 |
| 普段着 | 31.6 % | パーカー、シャツ、T シャツ、コート、ワンピース、ベスト | リュック、斜めがけ、スマホ、傘、ヘッドホン |

- 髪・かぶり物 11: 短髪、ボブ、ロング、ポニーテール、お団子、ツインテール、キャップ、つば広、チューリップ帽、ヘルメット、フード
- 上 6、下 4、靴 3 は設計図どおり
- 持ち物 12: ランドセル、リュック、斜めがけ、スクールバッグ、ビジネスバッグ、手さげ、レジ袋、杖、傘（たたんで持つ）、スマホ、箱、ヘッドホン
- ほかに眼鏡、マスク、白い靴下、タイツ
- `fine`（輪郭線なし）: 杖、傘の柄と石突き、ヘッドホンのコード

検査（`node tools/people_check.mjs`、RESULT: OK）

| 基準 | 結果 |
|---|---|
| 1 既定の絵 | `node tools/golden.mjs`（車と歩行者の P1 が両方入った木で）: エゴモード既定・`?cardetail=1` とも 6/6 フレームが `origin/main` と完全一致 |
| 2 再現性 | 200/200 人が 2 回とも同じ（類型、部品、頂点、色） |
| 4 足が滑らない | 大人 最大 1.2 cm、子ども 最大 1.1 cm（基準 3 cm） |
| 5 類型 | id 0〜199: 中高生 23、会社員 40、買い物客 45、高齢者 20、作業員 17、普段着 55。身長帯の外は 0 人 |
| 5 子ども | 1.00〜1.35 m の 40 人が全員小学生、見た目は 40 通り |
| 5 同じ見た目 | 200 人中 0 人（基準 5 % = 10 人）。部品と色の一致で判定、身長は見ない |
| 目安 | 1,200 人で最大 2,384 三角形（買い物客）、メッシュ最大 16 個（会社員、普段着）。基準 2,500・16 |
| クラス | すべて 12（持ち物、細い部品も） |
| 頭身 | 大人 7.02〜7.47、子ども 5.36〜5.96 |
| 立ち姿の身長 | 差は最大 0.4 cm。帽子・お団子・ヘッドホンは +0.7〜3.4 cm |
| 裾 | 裾のある 22 人で、脚のはみ出し 0.0 cm（基準 3 cm は自分で置いた） |
| 3 ラベル画像、6 速さ | まだ（P3 の配線が要る） |

絵（`docs/people/`）: `p1_types_0..2.jpg`（全景の前・後ろ・横）、`p1_stand_0.jpg`（全員の立ち姿）、
`p1_kid` `p1_student` `p1_office` `p1_shopper` `p1_elder` `p1_worker` `p1_casual` の `_0..1.jpg`（類型ごとの前と斜め後ろ）、
`p1_kid_stand_0.jpg`、`p1_box_0..1.jpg`、`p1_cane_0..1.jpg`、`p1_umbrella_0.jpg`。

設計図と違えたところ

- **頭を大きくした分、胴を縮めた。** 身長を KeiSim の値に保つため。胴は大人で 0.291〜0.30 h、子どもで約 0.25〜0.27 h。
  脚は歩幅のために変えていないので、子どもは脚長に見える。
- **裾の動きを P1 で入れた。** 固定の円錐だと歩幅で脚が突き抜けるため。裾は骨盤のひねりに付いていかず、正面向きのまま前後に伸びる。
- **物を持つ腕の扱いも P1 で最小限入れた。** そうしないと鞄が脚にめり込む。肩を下げる、杖を足に合わせて突くなどの癖は P2 のまま。
- **手に持つ物は 1 人 1 個。** 「持ち物」の剛体が 1 個のため。背負う物、斜めがけ、スマホは胴や前腕に付けたので併用できる。
- **高齢者の色。** 設計図の色の規則に高齢者がないので、ベストは固定パレット、袖と襟は `shirt`、下は `pants` にした。
- **作業員の差し色。** 反射ベストは黄緑かオレンジの固定色にし、`shirt` はヘルメットの帯、帽子、制服の胸の帯に使った。
- **眼鏡は `fine` ではなく頭のメッシュ。** メッシュ 16 個に収めるため。
- 詰襟で鞄のない人には差し色が出ない。

気づいたこと・決めてほしいこと

- **杖の先は地面を滑る。** 手から少し前の地面へ伸ばしているだけ。足に合わせて突くのは P2。
- **スカートは歩幅が大きいと釣鐘形に広がる。** 1 メッシュを行列だけで動かす方法の限界。気になるなら P2 で前後 2 枚に分ける（メッシュ +1 で 17 個になり、目安を超える）。
- **上着の肩に角が立つ。** 上腕の付け根の球が肩より上に出る。P0 と同じ寸法だが、上着を太らせた分だけ目立つ。
- 走る子どもは上体が前に倒れるので、シャツの裾の後ろから半ズボンがのぞく。
- 飛び出しの子どもは KeiSim 側で下が `PANTS[0]`、肌が `SKIN[1]` の固定なので、スカートも半ズボンも全員同じ濃紺になる。
- 類型の割合は身長帯の重なりで決まる（上の表）。重みを変えれば動かせる。

次（P2）: 類型ごとの歩きの係数、持ち物のある腕、裾の動き。

### 走らせていないもの・確かめていないこと

- `uv run pytest`: この PC に uv がない（Python 3.9）。Python 側のファイルは変えていない。
- `node tools/pilot_check.mjs`: `web/models/keipilot.onnx` がない。パイロットモードの既定（`cardetail` 1）の分岐は変えていない。
- `node tools/check.mjs --town 1000`: RESULT: OK。
- 歩行者は静止画でしか見ていない。歩きから立ち姿への移りや裾の揺れ方を、動かして見る確認はしていない。
- 車は、町の中ではエゴモードの静止画 3 枚で崩れがないことを見ただけ。パイロットモードで走らせてはいない（速さは P5）。

## 2026-11-21 車 P0・歩行者 P0（どちらも「ここで一度止めて、絵を確認してもらう」の段階）

### 共通の土台

- `web/src/gallery.js`: `?gallery=cars` / `?gallery=people`。町を読まず、平らな地面にモデルを並べる。
  ドラッグで回す、ホイールで距離、右ドラッグ（Shift+ドラッグ）で注視点、Space で一時停止。`?cam=az,el,dist[,x,y,z]`。
- `web/tools/gallery_shot.mjs`: ギャラリーの静止画を撮る（`--cams` `--t` `--query`）。
- `web/tools/golden.mjs`: 作業前の木（既定 `origin/main` を `git archive` で一時フォルダに展開）と今の木を同じブラウザで描き、
  エゴモード既定と `?cardetail=1` の RGB・ラベルをフレームごとに比べる。車 9 台・歩行者 6 人・自転車 3 台のいる 6 フレーム。
- `web/src/main.js`: `?gallery=`、`?cardetail=2` の入口だけ足した。既定の分岐は変えていない。

### 車 P0

作ったもの

- `web/src/world/carbody.js`: 断面ロフトの土台。平面形の輪郭（前面・前の角・側面・後ろの角・後面）に沿って側面の皮を一周させ、
  上をデッキ（ボンネット・棚・屋根）でふさぐ。格子ごとに平滑化グループを持ち、グループの境目が折り目になる。
  皮の上に部品を貼る `patch()`（面に沿わせて数 mm 浮かせる）と、面の座標 `surface()`（鼻先・側面・後端）。
- `web/src/world/cars2.js`: `buildCar2(kind, L, W, H, rgb, id)`。**compact だけロフト**、ほかの 7 車型は今の `cars.js` をそのまま返す。
  側面形状は `design()` の表（compact の行を写した）。足した数値は `STYLE.compact`:
  角の丸み 前 0.36 m・後 0.30 m、絞り 前 6 %・後 4.5 %、フェンダーの山 1.6 cm、裾の絞り 3.5 cm、肩の倒れ 3.6 cm、
  ガラスの倒れ込み 11.5 cm、フロントガラスの弓なり 4.5 cm、リア 3 cm。
- ホイールアーチは側面の下端を 9 点の弧で切り欠き、内側を暗いライナーと壁でふさいだ。
- ピラーはロフトの面の塗り分け（A・C は車体色の角、B とドアの桟は黒）。グリル、前照灯、下の開口、尾灯、ハイマウント、
  ドアの継ぎ目と取っ手、アーチの縁は皮に貼った部品。前照灯と尾灯は角を回り込む。
- `web/src/world/actors.js`: `ctx.carDetail === 2` のとき `buildCar2`。ギャラリー用に `detailModel` と `setBrake` を足した。

検査（`node tools/cars_check.mjs`、RESULT: OK）

| 基準 | 結果 |
|---|---|
| 1 既定の絵 | エゴモード既定・`?cardetail=1` とも 6/6 フレームが `origin/main` と完全一致（RGB とラベル） |
| 2 箱 | KeiSim の分布の 500 台のうちロフトの 142 台（compact）で、外接箱と L × W × H の差 0.0 mm。合わせ込みの補正は最大 0.47 % |
| 3 再現性 | 500/500 台が 2 回とも同じ |
| 5 平面形 | 真上からの面積は L × W の 95.1〜95.6 %（基準 90〜97 %） |
| 6 ラベル | `?cardetail=2` で車を描くと変わる 29,191 画素がすべてクラス 11 |
| 目安 | 1 台 最大 5,184 三角形（今の compact は 2,220）。メッシュ数は `cardetail=1` と同じ |
| 4 多様さ、7 車輪、8 速さ | まだ（P3、P4、P5） |

絵: `docs/cars/p0_compact_0..4.jpg`（前・斜め前・真横・真上・斜め後ろ）、`p0_pair_0..2.jpg`（左が今、右が作り直し）、`p0_three_0.jpg`。

気づいたこと・決めてほしいこと

- **折り目の出し方。** ボンネットの縁（フェンダーとの境と前縁）とルーフの前後の縁は折り目にして輪郭線を出した。
  肩のキャラクターラインは面の向きが 20° ほど変わるだけなので、今の太陽の高さでは陰影の段にも輪郭線にもならない
  （輪郭線が出るのは向きの差が 45° を超えたあたりから）。肩を線として見せたいなら、P2 のハイライト帯か、もっと強い折り目が要る。
- **濃い色の日なた側は一色に見える。** トゥーンの明部が 1 階調なので、丸みは白・銀など淡い色でないと陰影に出ない。P2 のハイライトの判断材料。
- **細い縁は輪郭線を破線にする。** 8 mm の縁を付けた前照灯で起きたので縁をやめた。P1 の顔の部品も同じ扱いにする。
- **三角形数が 2.3 倍。** 断面の間隔 12 cm 以下の指定がそのまま効いている。作るのは 1 台 16 ms（今は 5 ms）。描画の重さは P5 で測る。
- 車輪・車内・ミラーは今の `cars.js` と同じ簡単な形のまま（P2、P4）。車輪は車体と同じメッシュに焼き込んである。
- `cars.js` に触らない約束なので、`design()` の表は `cars2.js` に写した。P1 で 8 車型を移すと二重管理が 8 行になる。

次（P1）: 残り 7 車型をロフトに移す（トラックと軽トラはキャブだけ）、4.4 の顔。

### 歩行者 P0

作ったもの

- `web/src/world/people.js`: `makePerson(ctx, mat, h, cols, id)` → `{ g, fine, pose }`。剛体 15 個（持ち物と裾は空のグループ）。
  寸法は `riderFit()` の比率。足先の軌道から `twoBone` で膝を解く。`pose({ phase, moving, dt, stand })` は変形だけ。
- `web/src/world/bikes.js`: `limb` `collector` `twoBone` `setBone` に `export` を付けただけ。
- `web/src/gallery_people.js`: 6 列 × 4 行がその場で歩く。前の列は 4 秒歩いて 2 秒止まる。右端に自転車の乗り手。
  `?walk=0`（全員立ち姿）、`?kids=1`（後ろの列を子どもに）、`?stop=0`、`?seed=`、S キー。

検査（`node tools/people_check.mjs`、RESULT: OK）

| 基準 | 結果 |
|---|---|
| 1 既定の絵 | 上の `golden.mjs` と同じ（歩行者 6 人のいる 6 フレームが完全一致） |
| 2 再現性 | 200/200 人が 2 回とも同じ |
| 4 足が滑らない | 立脚のつま先のずれ: 大人（1.50〜1.85 m）最大 1.2 cm、子ども（1.00〜1.35 m）最大 1.1 cm（基準 3 cm） |
| 目安 | 2,036 三角形、メッシュ 13 個（基準 2,500・16） |
| クラス | すべて 12 |
| 立ち姿 | 最初の呼び出しは歩きの姿勢。位相が 0.1 秒 × 3 回変わらなければ立ち姿 |
| 3 ラベル画像、5 多様さ、6 速さ | まだ（P3、P1、P3） |

絵: `docs/people/p0_grid_0.jpg`、`p0_walk_0..2.jpg`、`p0_side_0..1.jpg`、`p0_stand_0..1.jpg`、`p0_rider_0..1.jpg`、`p0_kids_0.jpg`。

設計図と違えたところ

- **足先の前後は正弦ではない。** 接地中の足を KeiSim の進み（1 m で 4.2 rad）と同じ速さでまっすぐ後ろへ送る。正弦のままだと滑る。
  `sin(phase) > 0` で左足が前、という今の簡易モデルとの対応は保った。
- **歩幅は脚の長さで変わる。** KeiSim の 1 歩 0.748 m は全員同じなので、1.65 m より低い人は腰を落とし、つま先まで使って届かせる。
  1.3 m より低い子どもは接地が周期の半分を切り、両足が浮く瞬間のある走りになる。
  「骨盤を前に送って補う」を文字どおりやると接地した足が滑るので、そうしなかった。
- 手足は `bikes.js` の `limb` より軽い自前の形（関節の球が片側だけ）。2,500 三角形に収めるため。P1 の服と持ち物に約 460 三角形残っている。
- 子どもは大人を縮めた体型のまま（頭を大きくするのは P1）。蹴り出しのつま先は地面に最大 2.6 cm 沈む。

次（P1）: 7 類型と部品。

### 走らせていないもの

- `uv run pytest`: この PC に uv がない（Python 3.9）。Python 側のファイルは変えていない。
- `node tools/pilot_check.mjs`: `web/models/keipilot.onnx` がない。パイロットモードの既定（`cardetail` 1）の分岐は変えていない。
- `node tools/check.mjs --town 1000`: RESULT: OK。
