# KeiPilot on Raspberry Pi 5 — 有線 LAN のクローズドループ（PILS）

KeiPilot の推論を Raspberry Pi 5 に載せ、Windows 機の KeiSim / KeiView とクローズドループを組む。
Pi は `KeiPilotAgent.act()` の中身（前処理・推論・`stand_m`・安全層・制御器）をすべて持つ ECU の役。
設計図は `KeiPilot_RasPi_Handoff.md`、作業の記録は `PROGRESS.md`。この文書は M0〜M5 の進みに合わせて書き足す。

```
Windows 機 (GTX 1050 Ti)                         Raspberry Pi 5 (4 GB)
┌────────────────────────────────┐              ┌────────────────────────────────┐
│ KeiEnv  物理・交通・ルート       │   有線 LAN   │ scripts/pi_server.py (ZeroMQ REP)│
│ KeiView headless Chrome (GPU)  │  REQ ─────→  │  keipilot/onnx_agent.py         │
│ RemoteAgent.act()              │  画像 K 枚    │   前処理 → ONNX Runtime (CPU)    │
│ 評価・ログ・動画                │  ナビ・車速   │   → keipilot/safety.py          │
│ (照合用) OnnxAgent             │  ←───── REP  │   → PlanFollower                │
└────────────────────────────────┘  操作量・計画 └────────────────────────────────┘
  192.168.50.1/24                                  192.168.50.2/24（eth0、NetworkManager の pils-eth）
```

## 構成

| | Windows 機 | Raspberry Pi 5 |
|---|---|---|
| CPU / メモリ | Core i5-7300HQ（4 コア）、16 GB | Cortex-A76 × 4、4 GB |
| GPU | GTX 1050 Ti（ANGLE / D3D11） | — |
| OS | Windows 10 Pro 22H2 | Raspberry Pi OS Desktop 64-bit（Debian 13 trixie、カーネル 6.18） |
| 冷却・電源 | — | アクティブクーラー、電源の制限なし |
| Python | 3.12.2（uv） | 3.12.16（uv が入れたもの。システムは 3.13.5） |
| numpy / onnxruntime | 2.5.3 / 1.32.0 | 2.5.3 / 1.32.0（CPU と Azure のプロバイダーのみ） |

## 手順

### Windows 機

```powershell
git clone https://github.com/southern-star/keisim.git; cd keisim
uv sync --extra cpu --extra pi          # torch は CPU 版（照合用）、onnxruntime と pyzmq
cd web; npm install; cd ..
gh release download v0.10.0 -R southern-star/keisim -p "keipilot.pt" -p "keipilot.onnx" -D runs
gh release download v0.13.0 -R southern-star/keisim -p "keipilot_mc.pt" -p "keipilot_mc.onnx" -D runs
$env:CHROME = 'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe'   # KeiView を使うとき（下の注）
```

- uv は `winget install astral-sh.uv` で入れた。入れた直後のシェルでは PATH に `%LOCALAPPDATA%\Microsoft\WinGet\Links` を足す。
- **KeiView のブラウザ**: `web/tools/ego_server.mjs` が Windows で探すのは `C:/Program Files/Google/Chrome/Application/chrome.exe` だけ。
  Chrome が `Program Files (x86)` にある機械や Edge しかない機械では `CHROME` を指定する（web/README の「Edge も探す」は `shot.mjs` と `golden.mjs` の話）。

### ONNX エージェント（PC の中、M1）

```powershell
uv run scripts/evaluate.py --agent onnx --onnx runs/keipilot.onnx --rig front --brake_hold --red_hold --onnx_threads 4
uv run scripts/evaluate.py --agent onnx --onnx runs/keipilot_mc.onnx --rig wide_narrow --brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10
uv run scripts/demo.py --agent onnx --onnx runs/keipilot_mc.onnx --rig wide_narrow
```

- ONNX ファイルはリグを持たないので `--rig` を必ず与える。モデルの画像の枚数とリグのカメラの台数が違えばエラー。
- 結果のタグは `<ONNX ファイル名>_onnx`（`runs/eval/keipilot_onnx_hold_red_test.json` など）。`--agent model` の JSON を上書きしない。

### Pi への接続

- 有線は直結。PC `192.168.50.1/24`、Pi `192.168.50.2/24`（ゲートウェイなし。Pi の外への経路は Wi-Fi のまま）。
- Pi の設定（sudo が要る。一度だけ）:
  `sudo nmcli connection add type ethernet ifname eth0 con-name pils-eth ipv4.method manual ipv4.addresses 192.168.50.2/24 ipv4.never-default yes ipv6.method disabled connection.autoconnect yes`
- PC の `~/.ssh/config` に `keipi`（有線）と `keipi-wifi`（無線）の別名を置き、鍵 `~/.ssh/id_ed25519_keipi` で入る。
- **有線の省電力（EEE）**: 両側の NIC で Energy Efficient Ethernet が有効だと（Pi は `Tx LPI 250 ms`）、1 秒おきの ping は向きによらず約半分が落ちる。
  0.2 秒おきなら 0 %。リンクの断（`carrier_changes`）も受信エラーもないので、アイドルのあとの最初のパケットが落ちているとみられる。
  SSH が途中で切れたり接続に時間がかかったりもした。M3 の前に片側で EEE を切る（下の「EEE を切る」）。

#### EEE を切る

どちらか片側で切れば、リンクは EEE なしで張り直される。どちらも管理者権限が要る。

```powershell
# PC（管理者の PowerShell）。永続。NIC が一度切れて張り直される
Set-NetAdapterAdvancedProperty -Name 'イーサネット' -DisplayName '省電力型イーサネット(EEE)' -DisplayValue '無効'
Set-NetAdapterAdvancedProperty -Name 'イーサネット' -DisplayName 'Advanced EEE' -DisplayValue '無効'
```

```bash
# Pi（再起動で戻る）
sudo ethtool --set-eee eth0 eee off
```

### Pi の環境（M2）

コードはまだコミットしていないので、PC の作業ツリーを tar で送った（git の管理下にあるファイルと新しいファイルのうち、`keisim/`、`keipilot/`、`scripts/`、`tests/`、`pyproject.toml`、`uv.lock`、`.python-version` と `runs/*.onnx`）。

```bash
# Pi
curl -LsSf https://astral.sh/uv/install.sh | sh
cd ~/keisim && uv sync --extra pi --locked     # uv.lock は aarch64 Linux でもそのまま解決できた
uv run scripts/pi_bench.py runs/keipilot.onnx
```

- 入ったもの: numpy 2.5.3、opencv-python 5.0.0.93、onnxruntime 1.32.0、pyzmq 27.3.0、imageio-ffmpeg 0.6.0（torch なし）。`libgl1` は Desktop 版なので最初から入っていた。
- **Pi の Wi-Fi でのダウンロードが止まった**（GitHub と releases.astral.sh で `Connection reset`、PyPI の応答に 15 秒）。
  PC の回線を SSH の逆向き SOCKS トンネルで貸して入れた:

  ```bash
  # PC（Git Bash）: Pi の 127.0.0.1:1080 が PC 経由で外に出る
  ssh -f -N -o ServerAliveInterval=1 -o ExitOnForwardFailure=yes -R 127.0.0.1:1080 keipi
  # Pi
  export ALL_PROXY=socks5h://127.0.0.1:1080 HTTPS_PROXY=socks5h://127.0.0.1:1080
  ```
- Pi には別のプロジェクトの `ai-hat-drive.service`（`drive_logger`、`~/ai-hat-drive`）が常駐している。M2 では止めずに測った。
  平均の CPU は 0.6 % だが、約 35 秒ごとに推論を 2〜3 倍に延ばす（M2「10 分間の連続運転」）。

## M0: Windows 機の描画時間

条件: Chrome 158（`CHROME` で指定）、`gl = "hw"`、`ANGLE (NVIDIA GeForce GTX 1050 Ti, D3D11)`。town 1000 / episode 0 を expert で 300 制御ステップ走らせ、最初の 20 を除いた 280 ステップ。
`KeiView 内` は `kv.last_ms`（ego_server が測る描画時間）、`Python から` は `KeiEnv.render_cameras` の壁時計（要求・描画・受信・デコード）、`env.step` は 1 制御ステップ全体（物理 2 回 + 描画）。単位 ms、中央値 / 95 パーセンタイル。

| リグ | 画像 | KeiView 内 | Python から | env.step |
|---|---|---|---|---|
| front | RGB | 17.1 / 18.4 | 26.0 / 28.3 | **35.9 / 39.7**（最大 73.9） |
| front | RGB + ラベル | 22.1 / 24.4 | 33.6 / 38.1 | 43.0 / 47.8 |
| wide_narrow | RGB | 40.0 / 43.3 | 63.8 / 74.1 | **72.7 / 83.0**（最大 145.6） |
| wide_narrow | RGB + ラベル | 72.2 / 74.7 | 100.7 / 107.7 | 109.5 / 116.7 |

- Edge 158 での RGB のみ: front の env.step 37.6 / 42.4、wide_narrow 78.9 / 84.5。Chrome とほぼ同じ。
- 街の読み込みは約 15 秒（RTX 3060 は約 8 秒）。
- 閉ループで描くのは RGB のみ（`evaluate.py` は `render_seg = False`）。太字の行が実際の負荷。
- 見込み（RTX 3060 の数倍）より速かった。front は 1 ステップ 36 ms で、100 ms のうち 60 ms 以上を通信と Pi に回せる。
  wide_narrow は 73 ms（p95 83 ms、ときどき 100 ms を越える）で、Mc の実時間は PC 側だけでもぎりぎり。
- 計測スクリプトと JSON は `runs/raspi/m0/`（git の外）。

## M1: ONNX エージェント（PC の中）

- `keipilot/safety.py`: `BrakeHold`、`RedHold`、`YieldHold`、`STAND_V`、`STAND_CAP`、`stand_update`、`apply_safety`（安全層をかける順序。`KeiPilotAgent.act` と `OnnxAgent.act` が共有）。torch なし。
  `keipilot.agent` と `keipilot.data` から今までどおり import できる。
- `keipilot/onnx_agent.py`: 条件特徴と `decode_speed` の numpy 版、`OnnxAgent`（`act` / `plan` / `reset`、`agent.model` に `n_cams` や `route_input` など）。
  入力名と出力名でモデルを判別する。`speed` / `stand` / `route` の入力がある ONNX に値を渡せないとエラーにする
  （PyTorch 版の「不明」埋め込みはグラフに入っていないため）。
- `--agent onnx`（`--onnx PATH`、`--onnx_threads N`）を `evaluate.py` と `demo.py` に足した。
- extra `pi = ["onnxruntime>=1.20", "pyzmq>=26"]`。Windows では onnxruntime 1.32.0、pyzmq 27.3.0（XNNPACK プロバイダーはない）。

### 公開の ONNX

| ファイル | 入力 | 出力 |
|---|---|---|
| `keipilot.onnx`（v0.10） | `img (1,3,160,320)`、`cond`、`speed`、`stand` | `path`、`speed_probs`、`tl_probs (1,4)`、`seg (1,40,80)` |
| `keipilot_mc.onnx`（v0.13） | `imgs (1,2,3,160,320)`、`cond`、`speed`、`stand` | `path`、`speed_probs`、`tl_probs (1,5)`、`seg (2,40,80)`、`yield_tta (1,)` |

`keipilot.pt`（v0.10）は yield ヘッドを持つ（`aux_yield: True`）が、公開の `keipilot.onnx` には `yield_tta` がない。
v0.10 の標準の安全層（`--brake_hold --red_hold`）は YieldHold を使わないので影響はない。`OnnxAgent` で `yield_hold` を指定するとエラーになる。

### PyTorch との一致（`tests/test_onnx_agent.py`）

| 比べたもの | v0.10 | Mc |
|---|---|---|
| 条件特徴（乱数 256 個、境目を含む） | 1e-6 以内 | ← |
| `decode_speed` | 相対 1e-6 以内、止まりの判定は同じ | ← |
| 閉ループ 80 ステップの `path` の最大差 | 0.42 mm | 0.30 mm |
| 同 `target_speed_raw` の最大差 | 0.0006 m/s | 0.0009 m/s |
| 同 操作量の最大差（参考） | 0.0008 | 0.0004 |

閉ループの比較は test スイートの 1 ルート目（town 1000、episode 9000、KeiSim の描画）を expert が運転し、同じ観測を `KeiPilotAgent`（CPU、fp32）と `OnnxAgent`（2 スレッド）に与えた。
安全層は README 5 章の設定。乱数画像（学習の分布の外）では差が大きく、経路で v0.10 3.6 mm、Mc 9.4 mm だった。

- `decode_speed` の差は 8 m/s 付近で 1.9e-6（float32 の刻み 2 つ分。ビンの和を足す順序の違い）。設計図の「誤差 1e-6 以内」は絶対誤差では float32 で届かないので、相対 1e-6 で判定した。

### 1 ルートの完走（`--agent onnx`、KeiSim の描画、`--workers 1`、`--onnx_threads 4`）

| モデル | リグ | 安全層 | ルート | 結果 | 壁時計 |
|---|---|---|---|---|---|
| `keipilot.onnx` | front | `--brake_hold --red_hold` | 1000:9000 | success、DS 1.00、違反なし | 166 s |
| `keipilot_mc.onnx` | wide_narrow | Mc の標準 | 1000:9000 | success、DS 1.00、違反なし | 333 s |

## M2: Pi 単体の推論時間

`scripts/pi_bench.py`（torch なし）。`OnnxAgent.act` と同じ順序で 1 制御ステップを回し、3 つに分けて測る。
`前処理` は `stand_update` と入力づくり（BGR → RGB float32、条件特徴）、`推論` は ONNX Runtime（`path`、`speed_probs`、`tl_probs`、`yield_tta`。`seg` と `depth` は運転では取らないので除く）、`後処理` は `decode_speed`・安全層（README 5 章の標準）・`PlanFollower`。
入力は下の固定観測。ウォームアップ 10 回のあと 200 回。単位 ms、中央値 / 95 パーセンタイル。

```bash
uv run scripts/pi_bench.py --save_input runs/raspi/m2/obs.npz          # PC: 固定観測を描く
uv run scripts/pi_bench.py runs/keipilot.onnx runs/keipilot_mc.onnx --input runs/raspi/m2/obs.npz \
    --dump runs/raspi/m2/out_pi.npz --json runs/raspi/m2/bench_pi.json  # Pi（PC でも同じ）
uv run scripts/pi_bench.py --compare runs/raspi/m2/out_pc.npz runs/raspi/m2/out_pi.npz
uv run scripts/pi_bench.py runs/keipilot_mc.onnx --threads 4 --input runs/raspi/m2/obs.npz --soak 600 \
    --soak_csv runs/raspi/m2/soak_mc_t4.csv                             # 10 分間の連続運転（全力）
uv run scripts/pi_bench.py runs/keipilot.onnx --threads 4 --input runs/raspi/m2/obs.npz --soak 600 --rate 10 \
    --soak_csv runs/raspi/m2/soak_v010_t4_10hz.csv                      # 10 分間、制御周期と同じ 10 Hz
```

### Raspberry Pi 5（2.4 GHz、アクティブクーラー）

| モデル | スレッド | 前処理 | 推論 | 後処理 | 合計 | 終了時の温度 |
|---|---:|---:|---:|---:|---:|---:|
| `keipilot.onnx`（v0.10） | 1 | 0.3 / 0.3 | 165.4 / 165.7 | 0.3 / 0.3 | 165.9 / 166.3 | 59.8 °C |
| | 2 | 0.3 / 0.3 | 89.4 / 89.7 | 0.3 / 0.3 | 89.9 / 90.3 | 64.2 °C |
| | 3 | 0.3 / 0.3 | 66.2 / 66.6 | 0.3 / 0.3 | 66.7 / 67.2 | 69.7 °C |
| | 4 | 0.3 / 0.3 | 59.1 / 64.4 | 0.3 / 0.3 | **59.6 / 65.0** | 73.6 °C |
| `keipilot_mc.onnx`（Mc） | 1 | 0.7 / 0.7 | 329.4 / 330.1 | 0.3 / 0.3 | 330.3 / 331.0 | 64.2 °C |
| | 2 | 0.7 / 0.8 | 177.2 / 178.0 | 0.3 / 0.3 | 178.2 / 179.1 | 68.1 °C |
| | 3 | 0.7 / 0.7 | 159.7 / 160.7 | 0.3 / 0.3 | 160.7 / 161.7 | 71.9 °C |
| | 4 | 0.7 / 0.8 | 153.7 / 161.3 | 0.3 / 0.3 | **154.7 / 162.3** | 76.3 °C |

### 同じ条件の Windows 機（i5-7300HQ、参考）

| モデル | 1 | 2 | 3 | 4 スレッド |
|---|---:|---:|---:|---:|
| `keipilot.onnx` | 56.9 / 59.1 | 30.1 / 32.4 | 22.5 / 25.2 | 23.3 / 49.5 |
| `keipilot_mc.onnx` | 112.4 / 116.7 | 58.4 / 64.7 | 43.3 / 51.1 | 46.3 / 76.4 |

### 読み取れること

- 前処理と後処理は合わせて 1 ms 前後。時間のほとんどは推論。
- **v0.10 は 4 スレッドで 60 ms（p95 65 ms）**。100 ms の制御周期に通信と PC 側の描画を足しても収まる見込み。
- **Mc は 4 スレッドでも 155 ms（p95 162 ms）**。見込み（80〜130 ms）より遅く、100 ms には収まらない。
  2 → 4 スレッドで 178 → 155 ms としか縮まない（v0.10 は 90 → 60 ms）。実時間（M5）では約 2 ステップ遅れの操作になる。
- Pi は Windows 機の約 3 倍（1 スレッド同士で v0.10 2.9 倍、Mc 2.9 倍）。

### PC と Pi の出力（固定観測）

固定観測は test スイートの 1 ルート目（town 1000、episode 9000）を expert が 30 ステップ走らせたところ（7.31 m/s、command 1）。
KeiSim の描画で front と wide_narrow の両方を PC で描き、`runs/raspi/m2/obs.npz` に保存して Pi に送った。新しいセッションの 1 回目の出力を比べた。

| 出力 | v0.10 | Mc |
|---|---|---|
| `path` の最大差 | 2.2e-7 m（0.0002 mm） | 1.3e-7 m（0.0001 mm） |
| `speed_probs` | 5.5e-10 | 1.2e-7 |
| `tl_probs` | 3.2e-10 | 2.2e-11 |
| `yield_tta` | — | 9.5e-7 s |
| `seg` の違うセル | 0 % | 0 % |

スレッド数 1〜4 のどれでも同じ値（どちらの機械でも、スレッド数で出力は変わらなかった）。通過条件の 1 mm を十分に下回る。

### 10 分間の連続運転

`vcgencmd get_throttled` のビット: 0x1 電圧低下、0x2 クロック上限、0x4 スロットリング、0x8 ソフト温度制限（いま）。0x10000 以上の同じ並びは「起動してから起きたことがある」（再起動まで消えない）。

**Mc、4 スレッド、全力（休みなし）**: 最も熱くなる条件。開始 63 °C、室温は測っていない。

| 経過 | 温度 | `get_throttled` | ARM クロック | 1 ステップ（中央値 / p95） |
|---|---|---|---|---|
| 60 s | 77.4 °C | 0x0 | 2400 MHz | 157.1 / 157.5 ms |
| 103 s | 80 °C に達した | | | |
| 123 s | | 0x80000（ソフト温度制限が起きた） | | |
| 300 s | 83.4 °C | 0xe0008（ソフト温度制限中） | 2311 MHz | 160.0 / 162.2 ms |
| 600 s | 85.1 °C | 0xe0006（クロック上限・スロットリング中） | 2201 MHz | 163.8 / 167.2 ms |

- **スロットリングは起きた**。80 °C を越えてから約 20 秒でソフト温度制限がかかり、600 秒のうち 236 秒は 2400 MHz を下回った（最低 2146 MHz）。
  1 ステップは 157 ms から最大で中央値 166 ms（+6 %）に延びた。最高 85.1 °C。
- 電圧低下（0x1 / 0x10000）は一度も出ていない。電源は足りている。
- ファンは回っていた（終了直後 68 °C で 7558 rpm、PWM 175/255）。この冷却では 4 コア全力を 10 分は保てない。
- 実際の運転は 10 Hz で、v0.10 なら 1 周期 100 ms のうち約 60 ms しか計算しない。その条件は次の表。

**v0.10、4 スレッド、10 Hz**（制御周期どおりに 100 ms ごとに 1 ステップ）: Mc の回の直後に始めたので温かい状態から（開始 66 °C）。

| 経過 | 温度 | `get_throttled` | 1 ステップ（その 1 秒の中央値 / p95） |
|---|---|---|---|
| 60 s | 77.9 °C | 0xe0000（下位は 0、制限なし） | 60.4 / 62.4 ms |
| 79 s | 80 °C に達した | | |
| 194 s | | 0xe0008（ソフト温度制限中、初回） | |
| 300 s | 80.7 °C | 0xe0008 | 60.5 / 64.3 ms |
| 600 s | 84.0 °C | 0xe0008 | 63.7 / 109.3 ms |

- 10 Hz でも 80 °C を越え、600 秒のうち 167 秒はソフト温度制限がかかっていた。最高 84.5 °C。
  それでも中央値はほとんど変わらない（制限中の 1 秒ごとの中央値の平均 60.9 ms、制限なし 60.7 ms）。全 6001 ステップ。
- ARM クロックの読みは参考にならない。CPU の調速は `ondemand`（1500〜2400 MHz）で、10 Hz ではステップの合間に下がるため。
- **約 35 秒おきに 100 ms を越えるステップ**が出た（最大 206 ms。600 秒のうち 36 秒で p95 > 100 ms）。温度制限の前から出ていて、
  Mc の全力の回でも同じ周期で出ていた。SSH を一切つながずに 150 秒回しても同じだった（3、33、68、104、140 秒。最大 222 ms）。
  原因は Pi に常駐する別プロジェクトの `ai-hat-drive.service`（`drive_logger`）。約 35 秒ごとに `drive_logger.obd_worker --port /dev/rfcomm0` を新しいプロセスで起動し
  （OBD の Bluetooth への再接続とみられる）、その直後と 5 秒後に CPU を取る。M3 以降の計測では、このサービスを止めてから測る:
  `sudo systemctl stop ai-hat-drive.service`（戻すときは `start`。`disable` はしない）。

- 記録は `runs/raspi/m2/`（git の外）: `bench_pi.json`、`bench_pc.json`、`out_pi.npz`、`out_pc.npz`、`obs.npz`、`soak_mc_t4.csv`、`soak_v010_t4_10hz.csv`、`soak_v010_t4_10hz_quiet.csv`（SSH なしの 150 秒）と各 `.log`。

## M3: LAN ロックステップ

### 作ったもの

- `keipilot/remote.py`（torch なし）: 通信仕様 v1 の組み立てと解釈。
  - Pi 側: `AgentServer`（要求を `OnnxAgent` に渡す。拒否は `{"ok": false, "error": …}` で返し、落ちない）、`ImageSource` / `LanImageSource`（画像の取り口。V4L2 を足すときはここ）、`serve()`（REP のループ）。
  - PC 側: `RemoteAgent`（`act` / `reset` / `model` を LAN の向こうに置き換える。受信のタイムアウトでソケットを作り直し、原因の分かる `RemoteError` で止める）、`ShadowAgent`（`--shadow`）。
  - `hello` は設計図の項目に加えて `safety`（今の安全層）と `code`（Pi で `act()` を決めるファイル群 `CODE_FILES` のハッシュ、改行は LF にそろえる）を返す。コミットしないで tar で送っているので、PC と Pi のコードが同じかはこれで見る。
- `scripts/pi_server.py`（Pi）: `--onnx`、`--bind`（既定 `tcp://0.0.0.0:5555`）、`--threads`（既定 4）。エピソードの終わりに 1 ステップの時間を 1 行出す。
- `scripts/pi_check.py`（PC）: `hello`（コードとモデルのハッシュの照合）、固定観測 1 枚の照合、往復時間（`act` と `hello` を各 `--n` 回）。
- `evaluate.py` / `demo.py`: `--agent remote --remote tcp://HOST:5555 --rig …`、`--shadow --onnx PATH`、`--remote_timeout`（既定 5 秒）。
  `--agent remote` は `--workers 1` のみ（2 以上はエラー）。始める前に `hello` で Pi のモデルのカメラ台数と `--rig` を照らし合わせ、`--shadow` ならファイルの sha256 も照らし合わせる。
  タグは `<Pi のモデル名>_pi`（`runs/eval/keipilot_pi_hold_red_test.json`）。結果の各ルートに `remote`（時間の内訳）と `shadow`、全体に `remote`（Pi の情報と時間）と `shadow`（全ステップの集計と外れたステップの一覧）が付く。
- `OnnxAgent`: `set_safety`（`configure` が安全層を作り直す）と `act(…, ms=dict)`（前処理・推論・後処理の時間）。`pi_bench.py` もこれで測るようにした（数値の意味は M2 と同じ）。
- `tests/test_remote.py`（6 件）: 画像と数値の往復、`AgentServer` の返事が `OnnxAgent.act` と完全に同じこと（安全層つき、拒否のあとも状態が進まない）、ループバックの TCP で `RemoteAgent` + `ShadowAgent` が KeiSim を 2 エピソード運転して差が 0、タイムアウト、`evaluate.py` の引数の拒否、`evaluate.py --agent remote --shadow` を 60 ステップ。

### 手順

```bash
# Pi
uv run scripts/pi_server.py --onnx runs/keipilot.onnx          # Mc なら runs/keipilot_mc.onnx
```

```powershell
# PC
uv run scripts/pi_check.py --remote tcp://192.168.50.2:5555 --onnx runs/keipilot.onnx
uv run scripts/evaluate.py --agent remote --remote tcp://192.168.50.2:5555 --rig front --brake_hold --red_hold --shadow --onnx runs/keipilot.onnx --onnx_threads 2
uv run scripts/evaluate.py --agent remote --remote tcp://192.168.50.2:5555 --rig wide_narrow --brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10 --shadow --onnx runs/keipilot_mc.onnx --onnx_threads 2
```

- 安全層は PC のコマンド行が決め、`configure` で Pi に書き込む（Pi の `pi_server.py` には安全層の引数はない）。
- `--shadow` では、PC は観測を送った直後に自分の推論を始め、Pi の推論と重ねる（ロックステップのまま）。そのため PC の推論のほうが遅いと、`rtt` と `net` にその待ちが入る（上限値になる）。通信の内訳は `--shadow` なしか `pi_check.py` で測る。
- 計測の前に `ai-hat-drive.service` を止め、有線の EEE を切っておく（M2）。

### 1 枚の照合と往復時間（`pi_check.py`、v0.10、`--n 100`）

| | 中央値 | p95 | 最大 |
|---|---:|---:|---:|
| PC の送信準備（`prep`） | 0.03 ms | 0.05 ms | 0.10 ms |
| 往復（`rtt`） | 62.7 ms | 65.7 ms | 71.0 ms |
| Pi の `ms.total`（受信完了から送信直前） | 60.2 ms | 62.5 ms | 68.6 ms |
| うち推論 | 59.5 ms | 61.8 ms | 67.9 ms |
| ネットワーク分（`rtt` − `total`） | 2.4 ms | 3.7 ms | 5.5 ms |
| `hello` の往復（推論なし） | 2.1 ms | 3.1 ms | 7.1 ms |

- 画像 1 枚 153,600 バイト。1 Gbps の直結で、送って返事を受けるまでの通信は約 2.4 ms。
- 固定観測 1 枚の Pi と PC の差: `path` 2.2e-7 m（0.0002 mm）、`target_speed` 0、`seg` 全セル一致（M2 と同じ）。
- 最初の版では Pi の `total` の p95 が 78 ms あった。1 秒に 1 回の `vcgencmd`（1 回約 3 ms、プロセスを起動する）を `act` の中で呼んでいたため。
  温度の読み取りを別スレッドに移し、`act` は最新の値を写すだけにした（p95 62.5 ms）。`get_throttled` は sysfs から読めない。

### test スイート 20 ルート（KeiSim の描画）

PC の `--agent onnx`（`--workers 2 --onnx_threads 1`）と、Pi の `--agent remote --shadow`（`--onnx_threads 2`）。安全層は README 5 章の標準。

| モデル | 実行 | 完走 | DS | 衝突・信号無視などの違反 | 距離 | 平均速度 | 壁時計 |
|---|---|---|---|---|---|---|---|
| v0.10（front） | PC（ONNX） | 20 / 20 | 1.00 | なし | 12.152 km | 12.51 km/h | 28 分 |
| v0.10（front） | **Pi（LAN）** | **20 / 20** | **1.00** | **なし** | 12.152 km | 12.50 km/h | 57 分 |
| Mc（wide_narrow） | PC（ONNX） | 20 / 20 | 1.00 | なし | 12.149 km | 12.68 km/h | 65 分 |
| Mc（wide_narrow） | **Pi（LAN）** | **20 / 20** | **1.00** | **なし** | 12.149 km | 12.68 km/h | 145 分 |

違反（`infractions`。衝突や信号無視など）はどの回にもなく（IS 1.00）、信号は 4 回とも 101 か所を通った。

#### v0.10 のシャドー（Pi の返事と、同じ観測での PC の `OnnxAgent`）

- **37,815 ステップのすべてが基準内**（`path` 1 cm 以内かつ `target_speed_raw` 0.05 m/s 以内、100 %）。外れたステップはない。
- 最大差: `path` 1.1e-5 m（0.011 mm）、`target_speed_raw` 9.5e-6 m/s、参考の `target_speed` 9.5e-6 m/s、操作量 5.6e-6。
  安全層の状態が PC と Pi でずれたステップもなかった。
- PC だけの回と結果が違ったルートは 1 本: **1001:9002**（Pi 2271 ステップ、PC 2242 ステップ、どちらも success、DS 1.00、違反なし）。
  残りの 19 ルートはステップ数まで同じ。シャドーの差は 1e-5 程度なので、閉ループのどこかで操作量の最後の桁がずれ、それが広がったとみられる。

#### v0.10 の 1 ステップの内訳（20 ルート、37,815 ステップ。各ルートの中央値の平均 / 最大の p95）

| | 中央値 | p95 |
|---|---:|---:|
| Pi の推論 | 62.6 ms | 78.9 ms |
| Pi の `ms.total` | 63.3 ms | 79.7 ms |
| 往復（`rtt`） | 70.7 ms | 90.4 ms |
| ネットワーク分 | 6.8 ms | 19.2 ms |

- `pi_check.py` の 2.4 ms よりネットワーク分が大きいのは、`--shadow` と、同時に走らせた PC の評価で PC が混んでいたため（返事を受け取るのが遅れる）。通信そのものの値は `pi_check.py` の表を見る。
- 57 分走らせると Pi は 85 °C に達し、ソフト温度制限がかかった（終わりの `health`: 85.1 °C、0xe0008、2256 MHz）。推論の p95 が 79 ms に延びたのはこのため。ロックステップなので走りには影響しない。

#### Mc のシャドー

- **36,778 ステップのすべてが基準内**（100 %）。最大差: `path` 1.0e-5 m（0.010 mm）、`target_speed_raw` 1.1e-5 m/s、`target_speed` 9.1e-6 m/s、操作量 4.3e-6。
  YieldHold と start hold を含む安全層の状態も、最後までずれなかった。
- PC だけの回と結果が違ったルートは 1 本: **1000:9003**（Pi 2028 ステップ、PC 2015 ステップ、どちらも success、DS 1.00、違反なし）。残りの 19 ルートはステップ数まで同じ。
- 1 ステップの内訳（同じ集計）: Pi の推論 156.9 / 160.7 ms、`ms.total` 158.1 / 161.9 ms、往復 166.8 / 198.2 ms、ネットワーク分 8.3 / 38.6 ms（PC が混んでいたぶんを含む）。
  Mc は 1 ステップのうち PC の描画などで Pi が休む時間が長く、終わりの温度は 66 °C（いま制限なし）だった。

### KeiView で描いたときの 1 ステップ（`--renderer keiview`、1000:9000、`--shadow` なし）

PC で KeiView（Chrome、GTX 1050 Ti）が描き、Pi が運転する、この構成の本来の形。ロックステップなので、1 ステップは「描画と物理」と「Pi との往復」の和になる。単位 ms、中央値 / p95。

| | v0.10（front） | Mc（wide_narrow） |
|---|---:|---:|
| 描画（`kv.last_ms`、ego_server の中） | 17.4 / 36.9 | 50.2 / 53.7 |
| PC の送信準備（`prep`） | 0.02 / 0.04 | 0.03 / 0.05 |
| 往復（`rtt`） | 62.2 / 66.1 | 162.4 / 167.0 |
| Pi の `ms.total` | 59.6 / 62.2 | 157.0 / 159.3 |
| うち推論 | 58.9 / 61.6 | 155.9 / 158.2 |
| ネットワーク分（`rtt` − `total`） | 2.5 / 5.4 | 5.1 / 9.1 |
| **1 ステップの壁時計（平均）** | **99.6** | **241.5** |
| 結果 | success、DS 1.00、1855 ステップ | success、DS 1.00、1858 ステップ |

- 1 ステップの残り（v0.10 で約 20 ms、Mc で約 29 ms）は、描画の要求と画像の受け取り・デコード、物理、交通、評価の計算。
- 画像は v0.10 で 1 ステップ 153,600 バイト、Mc で 307,200 バイト。ネットワーク分は 2.5 ms と 5.1 ms で、帯域は問題にならない。
- **v0.10 はロックステップのままでも 1 ステップ約 100 ms**。描画と Pi の推論を重ねられる実時間（M5）なら、100 ms の周期に余裕を持って収まる見込み。
- **Mc は Pi の推論だけで 156 ms**。実時間では、最新の観測に対する操作量が約 2 周期遅れて届く（M4 で評価する）。

### 通過条件

| 条件 | 結果 |
|---|---|
| v0.10 と Mc の両方で、test スイートの 1 ルートが Pi の操作量で完走する | 両方とも 20 ルートすべて完走（KeiView でも 1 ルートずつ完走） |
| シャドーの差: `path` 1 cm 以内、`target_speed_raw` 0.05 m/s 以内のステップが 99 % 以上 | v0.10 37,815、Mc 36,778 ステップの 100 %。最大差は `path` 0.011 mm。外れたステップはなし |
| 20 ルートを `--agent onnx`（PC）と `--agent remote`（Pi）で比べる | 4 回とも 20 / 20 完走、違反なし。違いが出たルートは v0.10 の 1001:9002 と Mc の 1000:9003（ステップ数だけ） |

- 評価の JSON は `runs/eval/keipilot_{onnx,pi}_hold_red_test.json` と `runs/eval/keipilot_mc_{onnx,pi}_hold_red_start_yh_4_1_3.5_4_0.5_0.5_10_test.json`
  （ほかの評価結果と同じく `runs/eval/` は git の管理下。まだコミットしていない）。
  `runs/raspi/m3/`（`check_v010.json`、`kv_*_pi.json`、評価・サーバー・pytest のログ）は git の外。

## M4: 遅れの事前評価（PC のみ）

`--act_delay N`（`evaluate.py`、`demo.py`）: エージェントの操作量を N 制御ステップ遅らせて車に渡す（`keisim.control.Delay`。最初の N ステップは全制動 `[0, 0, 1]`）。
エージェント自身は今の観測で動く（`stand_m` や安全層の時間も今のまま）。`--agent model / onnx / remote` のどれでも使える。expert には使えない（expert の遅れは `--expert_delay`）。タグは `_ad<N>`。
N = 0 では何も挟まないので、既定の動きは変わらない。`tests/test_act_delay.py`: N = 3 で最初の 3 ステップ車が止まったままで、N = 0 では動き出すこと。

```powershell
uv run scripts/evaluate.py --agent onnx --onnx runs/keipilot.onnx --rig front --brake_hold --red_hold --onnx_threads 1 --workers 4 --act_delay 2
```

### test スイート 20 ルート（`--agent onnx`、KeiSim の描画、README 5 章の安全層）

N = 0 は M3 の `--agent onnx` の結果。

| モデル | N（遅れ） | 完走 | DS | 違反 | 平均速度 | 全ステップ | N = 0 とステップ数が同じルート |
|---|---|---|---|---|---|---|---|
| v0.10 | 0（0 ms） | 20 / 20 | 1.000 | なし | 12.51 km/h | 37,786 | — |
| v0.10 | 1（100 ms） | 20 / 20 | 1.000 | なし | 12.65 km/h | 37,518 | 2 |
| v0.10 | 2（200 ms） | **19 / 20** | 0.980 | なし | 12.50 km/h | 37,470 | 2 |
| v0.10 | 3（300 ms） | 20 / 20 | 1.000 | なし | 12.56 km/h | 37,915 | 1 |
| Mc | 0 | 20 / 20 | 1.000 | なし | 12.68 km/h | 36,765 | — |
| Mc | 1 | 20 / 20 | 1.000 | なし | 12.64 km/h | 37,120 | 2 |
| Mc | 2 | 20 / 20 | 1.000 | なし | 12.72 km/h | 37,238 | 2 |
| Mc | 3 | 20 / 20 | 1.000 | なし | 12.39 km/h | 38,375 | 2 |

- 衝突、信号無視などの違反はどの回にもない（IS 1.000）。
- 完走できなかったのは v0.10 の N = 2 の 1004:9001 だけ。前の車の後ろで 90 秒止まって打ち切り（`blocked`、`cause: traffic`）。
  その 90 秒の間 expert も一度も「進む」と判断していない（`expert_go_s 0`）ので、モデルの判断の誤りではない。
  遅れで進むタイミングが変わり、渋滞に入ったとみられる。N = 3 では同じルートを完走している。
- 遅れを入れるとステップ数は N = 0 とほとんどのルートで変わる（閉ループの軌跡は変わる）が、成績はほぼ変わらない。
  Mc の N = 3 だけ平均速度が 2 % 下がり、全ステップが 4 % 増えた。遅れの分だけ慎重になったとみられる。
- このスイート（600 m のルート、標準の交通）では、どちらのモデルも 300 ms までの遅れで走りが崩れない。どこから崩れるか（N = 4 以上）は測っていない。

### 実時間で何ステップ遅れになるか（M0、M2、M3 の実測から）

実時間（M5）では、ティック k の観測が描かれてから Pi に送られ、返ってきた操作量はその次に来るティックで車に渡る。
観測から操作量が届くまで = PC の描画と受け取り（M0 の「Python から」）+ 送信準備 + 往復（M3 の KeiView の回）。中央値 / p95。

| モデル | 描画と受け取り | 往復（Pi + 通信） | 合計 | 車に渡るのは | 遅れ |
|---|---:|---:|---:|---|---|
| v0.10（front） | 26.0 / 28.3 ms | 62.2 / 66.1 ms | **約 88 / 94 ms** | 次のティック（100 ms 後） | **1 ステップ**。Pi が温度制限に入ると（推論 p95 79 ms）p95 は 100 ms を越え、ときどき 2 |
| Mc（wide_narrow） | 63.8 / 74.1 ms | 162.4 / 167.0 ms | **約 226 / 241 ms** | 3 つ目のティック（300 ms 後） | **3 ステップ** |

- **v0.10 は実時間で走れる見込み**。予想される遅れ（1、ときどき 2 ステップ）は、上の表で成績が変わらなかった範囲に入る。
- **Mc は 3 ステップ遅れで、表の範囲の端**。N = 3 でも 20 / 20 完走したので走れる見込みはあるが、余裕は測っていない。
  さらに実時間の Mc は、Pi が 1 回に 157 ms かかるので、新しい操作量が届くのは約 2 ティックに 1 回になる（その間は前の操作量を保つ）。
  `--act_delay` は毎ステップ新しい操作量が N ステップ遅れて届く形なので、実時間の Mc より少し有利な近似になる。
- 実時間で PC が描画と物理を 100 ms ごとに回せるかは別の問題。M0 の wide_narrow は 1 ステップ 73 ms（p95 83 ms、ときどき 100 ms を越える）。

- 記録: `runs/eval/keipilot_onnx_hold_red_test_ad{1,2,3}.json`、`runs/eval/keipilot_mc_onnx_hold_red_start_yh_4_1_3.5_4_0.5_0.5_10_test_ad{1,2,3}.json`（未コミット）、
  `runs/raspi/m4/`（ログと集計の `table.py`、git の外）。

## M5: 実時間（`--realtime`）

### 作ったもの

- `keipilot/realtime.py`（新規、PC 側だけ。Pi のコードは変えていない。`hello` の `code` は M3 と同じ `a1bef10c553b`）:
  - `RealtimeLink`: エージェントの `act()` を別スレッドで回す。メインループが渡した観測のうち、**手が空いた時点で一番新しいもの**を送る。待っている間に次の観測が来たら古いほうは捨てる。
    `act` の `dt` は、前回送った観測からの模擬時間（捨てた分を含む）。スレッドで起きた例外は、メインループの次の `submit` / `latest` で上がる。
  - `RealtimeClock`: ティックを壁時計の 0.1 秒に合わせる。各ティックで、届いている一番新しい操作量を車に渡す。新しいものがなければ前回の操作量を保つ（hold）。最初の返事までは全制動。
    PC の 1 ステップ（描画と物理）がティックを越えたら `render_miss` に数え、次のティックをそこから 0.1 秒後に置き直す（まとめて取り戻さない）。
- `evaluate.py --realtime`: `--agent model / onnx / remote` のどれでも使える。1 ワーカーのみ。`--act_delay`、`--shadow`、`--videos` とは一緒に使えない。タグは `_rt`。
  ルートごとの `realtime` と、全体の `summary.realtime` を記録する: 遅れ（ティック数の分布と ms）、hold、全制動、捨てた観測、`act` の時間、PC の 1 ステップの時間、`render_miss`、模擬時間 / 壁時計。
- `demo.py --realtime`: 同じ仕組みで動画を作る。最初の返事までのフレームは書かない。動画の書き出しも PC の 1 ステップに入るので、`render_miss` は `evaluate.py` より増えうる。
- `tests/test_realtime.py`（8 件）: 速いエージェントは次のティックで効くこと、遅いエージェントは最新の観測を取り、車は前の操作量を保つこと、`dt` が模擬時間になること、スレッドの例外がループに出ること、`evaluate.py` の拒否と 40 ティックの実走。

**観測の時刻の決め方**（設計図に書いていないところ）: KeiSim は `env.step` の中で、次の状態の画像をそのティックのうちに描き終える。
その画像は「次のティックの頭にカメラが撮った」ものとして、次のティックの頭で初めて送る（先に送ると、模擬時間でまだ来ていない状態を Pi に見せることになる）。
このため描画の時間は先回りで隠れ、**遅れは「次のティックの頭から、操作量が車に渡るティックまで」**になる。最小は 1 ティック（そのティックの頭で送り、次のティックで効く）。

```powershell
uv run scripts/evaluate.py --agent remote --remote tcp://192.168.50.2:5555 --rig front --brake_hold --red_hold --renderer keiview --realtime
```

### test スイート 20 ルート（Pi、KeiView の描画、実時間、README 5 章の安全層）

| | v0.10（front） | Mc（wide_narrow） |
|---|---:|---:|
| 完走 | **20 / 20** | **20 / 20** |
| DS / 違反 | 1.000 / なし | 1.000 / なし |
| 平均速度 | 12.54 km/h（M3 のロックステップ 12.50） | 12.44 km/h（M3 12.68、M4 の N = 3 で 12.39） |
| 信号の通過 | 101 | 101 |
| 壁時計 | 64.6 分（37,671 ティック） | 64.6 分（37,995 ティック） |
| 模擬時間 / 壁時計 | 0.989（最小のルートで 0.883） | 0.997（最小 0.988） |
| **遅れ（効いた返事の数）** | **1 ティック: 37,641、2 ティック: 2** | **2 ティック: 8,612（37 %）、3 ティック: 14,668（63 %）** |
| 観測から車に渡るまで（中央値 / p95 / 最大） | 100.0 / 233 / 451 ms | 299.8 / 311 / 499 ms |
| hold（新しい操作量がなかったティック） | 7 | 14,670（39 %） |
| 捨てた観測 | 0 | 14,675（39 %） |
| 最初の返事までの全制動 | 21 ティック | 45 ティック |
| `act` の往復（中央値 / p95 / 最大） | 62.5 / 68.3 / 137 ms | 162.5 / 177 / 229 ms |
| Pi の `ms.total` | 59.6 / 62.8 ms | 155.4 / 158.2 ms |
| ネットワーク分 | 2.6 / 7.8 ms | 6.6 / 21.0 ms |
| KeiView の描画（`kv.last_ms`） | 29.2 / 217 ms | 47.2 / 67.2 ms |
| PC の 1 ステップ（描画と物理） | 45.6 / 233 / 451 ms | 76.8 / 105 / 334 ms |
| ティックに間に合わなかった描画（`render_miss`） | 324（0.9 %） | 1,546（4.1 %） |
| 終わりの Pi | 68.6 °C、`0xe0000`、2400 MHz | 72.5 °C、`0xe0000`、2400 MHz |

- **v0.10 は実時間で 20 ルートを完走し、操作量はほぼすべて次のティックで効いた**（1 ティック = 100 ms の遅れ）。2 ティックになったのは 2 回、捨てた観測は 0。
  Pi は 1 ティックのうち約 62 ms 働き、38 ms 空く。
- **v0.10 の `render_miss` 324 は PC 側**: 3 本のルート（1001:9003 で 110、1002:9000 で 158、1002:9001 で 47）に集中し、どれも KeiView の描画（Chrome の中）が 200 ms 前後に延びていた。
  ほかの 17 本は 0〜4。そのときの Pi の往復はふだんどおり。原因（Chrome、GPU、ほかのプロセス）は調べていない。
  ティックに遅れたときは世界ごと待つ（模擬時間が壁時計より遅れる）ので、Pi の遅れのティック数は変わらない。
- **Mc も実時間で 20 ルートを完走した**。Pi の 1 回が 1.6 ティックかかるので、遅れは 2 と 3 ティックが交互になる。
  例えば、ティック k の観測をスレッドが k + 0.6 で拾い、k + 2.2 に返ると k + 3 で効く（3 ティック）。次はそこで空いて k + 2 の観測（0.2 ティック前）を拾い、k + 3.8 に返って k + 4 で効く（2 ティック）。
  新しい操作量は平均 1.63 ティックに 1 回で、残りのティックは前の操作量を保つ。
- **M4 との突き合わせ**: M4 の見積もり（描画を含めた合計）は v0.10 で 1 ステップ、Mc で 3 ステップ。
  実測は v0.10 が 1、Mc が 2〜3（描画が先回りで隠れるぶん短い）。成績も、M4 の N = 3（20 / 20、12.39 km/h）と Mc の実時間（20 / 20、12.44 km/h）はほぼ同じ。
  M4 で心配した「操作量の更新が約 2 ティックに 1 回になる」ことは、このスイートでは成績に出なかった。
- **Mc の PC 側は 0.1 秒の際**: PC の 1 ステップは中央値 77 ms、p95 105 ms。描画が重い町（1001、1002 は中央値 58〜61 ms、ほかは 36〜46 ms）で `render_miss` が増え、ルートあたり最大 558。
  模擬時間 / 壁時計は 0.988 以上なので、実時間はほぼ保てている。
- **温度**: 実時間では Pi が休む時間があるので、v0.10 で 68.6 °C、Mc で 72.5 °C に収まり、ソフト温度制限に入らなかった（M3 のロックステップでは v0.10 が 85 °C で制限に入った）。

### 通過条件

| 条件 | 結果 |
|---|---|
| v0.10 で test スイートの 1 ルートが実時間で完走し、遅れの分布が記録されている | 20 ルートすべて完走。遅れは 1 ティック 37,641 回、2 ティック 2 回（`summary.realtime.latency_steps`） |
| Mc は走らせた結果と、M4 の表から見た説明がある | 20 / 20 完走、違反なし。遅れ 2〜3 ティックは M4 で成績が変わらなかった範囲（N ≤ 3）に入る |

- 記録: `runs/eval/keipilot_pi_hold_red_test_keiview_rt.json`、`runs/eval/keipilot_mc_pi_hold_red_start_yh_4_1_3.5_4_0.5_0.5_10_test_keiview_rt.json`（未コミット）、
  `runs/raspi/m5/`（ログ、git の外）。

## M5 のあと: seg を外した ONNX（Pi の推論を縮める）

Pi で ONNX Runtime のプロファイルを取ると（Mc、4 スレッド、20 回の平均 159 ms）、時間の 92 % は畳み込みの部分、Transformer のデコーダーと出力ヘッドは 6 %。

| 部分 | ms | 割合 |
|---|---:|---:|
| ResNet-18 × 2 台分（stem、layer1〜4） | 122 | 77 % |
| seg ヘッドと FPN（`seg_head`、`lat`、Resize） | 23 | 14 % |
| デコーダーと出力ヘッド | 10 | 6 % |

運転に使う出力（`path`、`speed_probs`、`tl_probs`、`yield_tta`）は seg に頼っていないが、公開の ONNX は `seg` を要求しなくても seg ヘッドまで計算する。
`scripts/onnx_drive_only.py` は、ONNX から `seg`（と `depth`）の出力と、それだけが使うノードと重みを取り除く。運転の出力は同じ重みの同じ計算なので、**値は完全に同じ**（PC で 1 と 4 スレッド、8 入力ずつ、差 0.0）。

```powershell
uv run --with onnx scripts/onnx_drive_only.py runs/keipilot_mc.onnx runs/keipilot_mc_drive.onnx
```

- `OnnxAgent` は seg のないファイルで `with_seg` を求められると、はっきりした `ValueError` を出す（`--videos` は使えない）。`pi_check.py` は seg のないファイルでは seg を比べない。
- `tests/test_onnx_drive_only.py`（2 件、`uv run --with onnx pytest …`）。

### Pi の推論時間（`pi_bench.py`、4 スレッド、固定観測、100 回）

| モデル | total（中央値 / p95） | 推論 |
|---|---:|---:|
| v0.10 `keipilot.onnx` | 59.4 / 63.6 ms | 58.8 ms |
| v0.10 `keipilot_drive.onnx` | **52.2 / 55.4 ms**（−7 ms、−12 %） | 51.7 ms |
| Mc `keipilot_mc.onnx` | 155.7 / 158.2 ms | 154.8 ms |
| Mc `keipilot_mc_drive.onnx` | **131.4 / 133.3 ms**（−24 ms、−16 %） | 130.4 ms |

`pi_check.py`（Mc の drive、`--n 50`）: コードとモデルのハッシュは PC と同じ、固定観測で `path` の差 0.0001 mm、往復 138 ms（Pi 132.8 ms、ネットワーク 5.1 ms）。

### Mc の drive を実時間で（Pi、KeiView、test スイート 20 ルート）

| | Mc（M5） | Mc drive |
|---|---:|---:|
| 完走 | 20 / 20 | **19 / 20** |
| DS / 違反 | 1.000 / なし | 0.956 / なし |
| 平均速度 | 12.44 km/h | 11.96 km/h |
| `act` の往復（中央値） | 162.5 ms | 140.1 ms |
| 遅れ（効いた返事の割合） | 2: 37 %、3: 63 % | **1: 0.1 %、2: 59 %、3: 41 %**、4: 1 回 |
| 観測から車に渡るまで（中央値 / p95） | 299.8 / 311 ms | **200.8** / 312 ms |
| 捨てた観測 / hold | 39 % / 39 % | 29 % / 29 % |
| `render_miss` | 1,546（4.1 %） | 1,645（4.4 %） |
| 終わりの Pi | 72.5 °C | 69.2 °C |

- **遅れの中心が 3 ティックから 2 ティックに移った**（中央値 300 → 201 ms）。新しい操作量は平均 1.41 ティックに 1 回（M5 は 1.63）。
- **完走できなかった 1 本は 1002:9001**（RC 0.12、`blocked`、`cause: traffic`）。打ち切りまでの 90 秒、expert も一度も「進む」と判断しておらず（`expert_go_s 0`）、理由はずっと `pedestrian`。
  歩行者が前に居続けた形で、モデルの判断の誤りではない。M5 の回では同じルートを完走している（タイミングで交通の動きが変わる、M4 の v0.10 N = 2 と同じ形）。
- 違反はなし。平均速度が少し低いのは、止まっていた 1 本を含むため。

## PC で見る（`--view`）

Pi は推論で手一杯なので、Pi には何も足さず、PC で走りを見られるようにした。`evaluate.py --view [HZ]`（既定 5、1 ワーカー）。

- 窓（OpenCV、960 × 480）: 前のカメラに expert の経路（緑）とモデルの経路（マゼンタ）、俯瞰図、速度と目標、信号（モデルと正解）、Pi の処理時間と往復、Pi の温度、
  実時間では「操作量が何ティック遅れか（hold か）」と PC が遅れたティック数。2 台のリグは 2 台目のカメラ、1 台ならモデルの信号の確率を棒で出す。
- Pi に追加で頼むものはない（seg も頼まない）。Pi の返事にもともとある経路、目標速度、信号だけを使う。
- 負荷を抑える仕組み（`keisim/liveview.py`）: ループは数回 / 秒だけ、画像と経路のコピーと俯瞰図（シミュレーターを読む唯一の部分）を取る（約 7 ms）。
  拡大、経路の投影、文字、表示は別スレッド（約 5〜11 ms）。表示が忙しいときに来た分は差し替えるだけで、ループは待たない。Esc か窓を閉じると表示だけ止まる。
  **実時間では、次のティックまで 15 ms 以上残っているときだけ取る**（物理のあとの待ち時間に入れる）。

Mc（drive、Pi、実時間、KeiView）の 1000:9000 で比べた（どれも完走）:

| | 窓なし | 窓あり（ループの中で取る） | 窓あり（待ち時間で取る、いまの形） |
|---|---:|---:|---:|
| `render_miss` | 16（0.7 %） | 84（4.5 %） | 27（1.4 %） |
| PC の 1 ステップ（中央値 / p95） | 68.8 / 81.7 ms | 73.7 / 95.4 ms | 67.9 / 79.8 ms |
| 表示した枚数 | — | 5 枚 / 秒 | 約 3.2 枚 / 秒 |
| 模擬時間 / 壁時計 | 0.998 | 0.950 | 0.967 |

- Mc は PC の 1 ステップがもともと 0.1 秒の際なので、窓の分の負荷が `render_miss` に出やすい。待ち時間で取る形にして、窓なしに近いところまで戻した。
- v0.10 は PC の 1 ステップが約 46 ms で余裕があるので、窓の影響はさらに小さい見込み（測っていない）。
- `tests/test_liveview.py`（2 件、窓は開かない）。

```powershell
uv run scripts/evaluate.py --agent remote --remote tcp://192.168.50.2:5555 --rig wide_narrow --brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10 --renderer keiview --realtime --view --only 1000:9000
```

## 分かったこと

- **Pi 5 の出力は PC と同じ**: 固定観測で `path` の差 0.0002 mm（M2）。閉ループでも全ステップで 0.011 mm 以内（M3 のシャドー、約 7.5 万ステップ）。
- **推論時間**: v0.10 は 60 ms、Mc は 157 ms（4 スレッド、M2）。ネットワーク（有線、ZeroMQ）は 1 ステップ 2.5〜7 ms で、画像 1〜2 枚の転送は問題にならない。
- **実時間で走れる**: v0.10 は 1 ティック遅れ、Mc は 2〜3 ティック遅れで、どちらも test スイートを 20 / 20 完走した（M5）。PC だけで遅らせた評価でも、どちらも 3 ステップまで成績が崩れない（M4）。
- **seg を外すと Pi の推論が縮む**: 出力はそのままで、Mc 156 → 131 ms、v0.10 59 → 52 ms。Mc の遅れは 2 ティックが中心になった。
- **崩れるところはまだ見ていない**: N ≥ 4 の遅れ、交通の多いスイート、長いルートは測っていない。
- **運用の注意**: 有線の EEE（約 50 % の落ち）、`ai-hat-drive.service`（約 35 秒ごとの推論の延び）、連続負荷での温度制限（85 °C）。どれも M2〜M3 で見つけた。

## 次の段階（HDMI）への申し送り

- **画像の取り口**: Pi 側の `AgentServer` は `ImageSource` から観測を受け取る形にしてある（今は `LanImageSource`、LAN で届いた画像）。
  HDMI の取り込みはここに別の `ImageSource` を足す。`act` の通信仕様（ナビ情報と車速を PC から送り、操作量を返す）はそのまま使える見込み。
- **遅れの数え方が変わる**: 今は「画像を送った時刻 = カメラが撮った時刻」としている。HDMI では PC の画面表示、取り込み、Pi の処理がそれぞれ遅れを足す。
  M5 の記録（`latency_steps`、`latency_ms`）と同じ形で、表示から取り込みまでの時間も測れるようにする。
- **余裕**: v0.10 は 1 ティック 100 ms のうち Pi が約 62 ms、取り込みに使える残りは約 38 ms。Mc はすでに 2〜3 ティック遅れなので、取り込みの分だけさらに遅れる。
  M4 の `--act_delay` で、N = 4、5 での成績を先に見ておくとよい。
- **PC の描画**: KeiView の描画は、ときどき 200 ms 前後に延びる（v0.10 の 3 ルート）。HDMI に表示する場合は画面のリフレッシュとも合わせる必要がある。
- **Pi の状態**: EEE はまだ再起動で元に戻る（`ethtool` の設定を NetworkManager に入れるか、毎回切る）。`ai-hat-drive.service` は止めたまま。どちらも本番の前に決める。
- **改善の候補（未実装）**: Mc で、スレッドが手の空いた時点の観測を拾う代わりに、いつもティックの頭の新しい観測を待って送ると、遅れは 2 ティックに揃う見込み（その代わり、新しい操作量は 2 ティックに 1 回になる。今は平均 1.63 ティックに 1 回）。
