# KeiPilot on Raspberry Pi 5 — 有線 LAN のクローズドループ（PILS）

KeiPilot の推論を Raspberry Pi 5 に載せ、Windows 機の KeiSim / KeiView とクローズドループを組む。
Pi は `KeiPilotAgent.act()` の中身（前処理・推論・`stand_m`・安全層・制御器）をすべて持つ ECU の役。
設計図は `KeiPilot_RasPi_Handoff.md`、作業の記録は `PROGRESS.md`。この文書は M0〜M5 の進みに合わせて書き足す。
Mc の畳み込みを Pi の Hailo-8L に移す段階（H0〜）は、末尾の「Hailo-8L」の節（設計図は `docs/raspi_hailo_design.md`）。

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
```

- uv は `winget install astral-sh.uv` で入れた。入れた直後のシェルでは PATH に `%LOCALAPPDATA%\Microsoft\WinGet\Links` を足す。
- **KeiView のブラウザ**: `web/tools/ego_server.mjs` は Windows で Chrome を `C:/Program Files/`、`C:/Program Files (x86)/`、`%LOCALAPPDATA%`（ユーザーごとのインストール）の順に探す。
  見つからない機械（Edge しかないなど）では `CHROME` にブラウザのパスを指定する（web/README の「Edge も探す」は `shot.mjs` と `golden.mjs` の話）。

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

## Pi の画面で見る（KeiDash）

Pi につないだ画面に、KeiPilot が今どう操作しているかを全画面で出す。ハンドル、アクセルとブレーキ、速度と目標、信号の読み、ナビ、経路、安全層、処理時間。
PC がつながっていないときは待機画面（「PC 待ち」）、サーバーが止まっているときはその旨を出す。カメラの画像は出さない。

![](raspi/dash_drive.png)

```
pi_server.py --telemetry ──PUB tcp://127.0.0.1:5556──→ pi_dash.py ──http://127.0.0.1:8090/（SSE）──→ Chromium（全画面）
  推論と PC への返事          返事を送ったあとに 1 通        最新の 1 通だけ持つ                          keipilot/dash/index.html
```

- **運転を待たせない**: テレメトリは PC に返事を送ったあとに出し、送信は待たない。受け手がいなければ捨てる。`pi_dash.py` と Chromium は別のプロセスで、
  どちらも `SCHED_IDLE`（ほかに仕事のないコアでだけ動く）。PC との `act` の通信は変わらない。
- どちらのポートも 127.0.0.1 だけ。LAN の機械からは見えない。

### 入れる、見る、戻す

`keipilot-server`（`pi_server.py` のユーザーユニット）が動いている Pi で。sudo は要らない。サーバーを再起動するので、走行中にはしない。

```bash
# Pi（keisim）
bash deploy/pi/dash.sh on          # 今から、次の起動からも自動で
bash deploy/pi/dash.sh status
bash deploy/pi/dash.sh off         # 入れる前とまったく同じ設定に戻す
systemctl --user stop keidash-kiosk        # 画面を閉じる（画面の × と同じ。start で戻る）
journalctl --user-unit keidash --user-unit keidash-kiosk --user-unit keipilot-server -f     # この Pi では journalctl --user だと何も出ない
```

`on` がすること:

| ファイル | 役目 |
|---|---|
| `~/.config/systemd/user/keipilot-server.service.d/10-telemetry.conf` | サーバーの起動コマンドに `--telemetry` を足す（元のユニットは書き換えない） |
| `~/.config/systemd/user/keidash.service` | `pi_dash.py`。起動時から動く |
| `~/.config/systemd/user/keidash-kiosk.service` | 全画面の Chromium。落ちたら開き直す |
| `~/.config/autostart/keidash.desktop` | デスクトップが出たら上の画面を始める |
| デスクトップとメニューの `keidash.desktop` | 「KeiDash」のアイコン。閉じた画面を開き直す |
| `~/.config/autostart-off/ai-hat-drive.desktop` | `ai-hat-drive` の全画面表示の自動起動を、中身を変えずに移したもの（画面を取り合うため）。`ai-hat-drive` のコードと設定は触らない |

再起動でも確かめた: Pi の電源が入ってから触らずに待機画面が出て、PC から走らせると「走行中」に切り替わり、終わると前回の結果つきの待機画面に戻る（D5）。

### 閉じる、電源を切る

画面の右上に 2 つのボタンがある（`pi_dash.py --buttons`。ユニットには入っている。付けなければボタンは出ない）。

- **×**: 画面を閉じてデスクトップに戻る。サーバーは動いたままで、走行中に閉じても運転は続く。デスクトップかメニュー（アクセサリ）の「KeiDash」で開き直せる。Pi を起動し直したときも出る。
- **電源**: 確かめてから Pi の電源を切る。何も押さなければ 20 秒で元の画面に戻る。走行中に切ると、PC 側の走行は途中で止まる。次に使うときは Pi 本体の電源ボタンを押す。

![](raspi/dash_power.png)

どちらも Pi の中の、この画面からの要求だけを受ける（ほかのサイトのページや LAN の機械からは押せない）。電源を切るのに sudo や設定の変更は要らない:
デスクトップにログインしているユーザーのサービスには、Raspberry Pi OS の既定で許されている。`--demo` ではボタンは出るが、押しても何も起きない。

### PC だけで見る、記録と再生

```powershell
uv run scripts/pi_dash.py --demo                       # 見本の走行。http://127.0.0.1:8090/ を開く
uv run scripts/pi_dash.py --replay drive.jsonl         # 記録を元の間隔で（終わると最初から）
```

```bash
# Pi: 走行を記録する（自動起動の pi_dash.py を止めて、手で動かす）。1 分で約 0.6 MB
systemctl --user stop keidash
.venv-hailo/bin/python scripts/pi_dash.py --record drive.jsonl       # Ctrl+C で終わり。あとで systemctl --user start keidash
```

`?tween=0` を URL に付けると、ステップのあいだの動きの補間をやめる（描画が減る）。サーバーが CPU だけの構成なら、付けなくてもそうなる。

### テレメトリの項目（`keipilot/telemetry.py`、1 通が 1 つの JSON）

| 種類 | 項目 |
|---|---|
| どちらも | `v`（1）、`type`、`t`（Pi の時刻 [s]）、`episode` |
| `step`（`act` に答えるたび） | `seq`、`t_sim`、`dt`、`speed` [m/s]、`command`（0 左、1 直進、2 右）、`target_point`、`steer`（−1〜1、正が左）、`throttle`、`brake`（0〜1）、`target_speed`（安全層のあと）、`target_speed_raw`（モデルのまま）、`held`（`brake` `red` `yield`: 目標を下げている安全層）、`tl`、`tl_probs`（赤、黄、青、なし、あれば赤と右矢印）、`yield_tta`、`stand_m`、`path`（10 点、前と左が正 [m]）、`ms`（`pre`、`infer`、`post`、`total`、Hailo は `head` と `tail` も） |
| `status`（1 秒に 1 回） | `state`（`idle`、`episode`）、`model`、`backend`（`hailo`、`onnx`）、`n_cams`、`safety`、`code`、`health`（温度、`throttled`、クロック） |

画面のハンドルは、操舵いっぱいで 450°（KeiView の表示と同じ）。出しているのは指令値で、車の操舵の遅れ 0.12 秒は含まない。

### 影響の計測（1000:9000、実時間、KeiView、README 5 章の安全層）

| 構成 | ダッシュボード | 本数 | 遅れ | Pi の `ms.total`（中央値 / p95） | 描かれるまで（中央値 / p95） |
|---|---|---:|---|---:|---:|
| Hailo | なし | 2 | 1 ティック 100 % | 16.1〜17.4 / 17.9〜18.0 ms | — |
| Hailo | **あり** | 2 | 1 ティック 100 % | 16.5〜16.6 / **18.5〜18.8 ms** | 5.3〜5.6 / 19 ms |
| CPU だけ | なし | 2 | 3 ティック 37.5〜39.0 %（残りは 2） | 132.4〜132.6 / 134.5〜134.9 ms | — |
| CPU だけ | あり（補間あり） | 2 | 3 ティック 45.3〜45.5 % | 138.6〜138.7 / 142.7〜142.9 ms | 44 / 54〜56 ms |
| CPU だけ | **あり（補間なし、既定）** | 2 | 3 ティック 41.8〜42.5 % | 135.6〜136.9 / 138.9〜140.4 ms | 43 / 52〜54 ms |
| CPU だけ | あり（補間なし、毎秒 3 回） | 2 | 3 ティック 41.2〜41.7 % | 134.7〜134.9 / 138.3〜138.7 ms | 71〜72 / 187 ms |

- どの走行も完走、違反なし。Hailo の構成では運転への影響は出ていない。
- **CPU だけの構成では、少し影響が残る**（1 ステップ 3〜4 ms、3 ティックの割合が 4 ポイントほど増える）。推論が 4 コアのうち 3 コア以上を使い続けるため。成績を比べる走行では `dash.sh off` にする。
- `SCHED_IDLE` にしないと、Hailo の構成でも p95 が 21.0〜23.2 ms に延びた（D3）。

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

## Hailo-8L（H0〜）

Mc の畳み込みの部分（head、ResNet-18 × 2 台分と `proj3`、`proj4`）を Pi 5 の AI HAT（Hailo-8L）に移し、残り（tail）は Pi の CPU の ONNX Runtime で回す。
設計図は `docs/raspi_hailo_design.md`、段階ごとの記録は `PROGRESS.md`。閉ループの PC は Windows 機のまま。開発（DFC）は x86-64 の Linux 機で、Pi へは家の LAN（Wi-Fi）で入る。

### 版の組み合わせ

| | 版 | メモ |
|---|---|---|
| Pi の HailoRT | 4.23.0（`hailort`、`hailort-pcie-driver`、`python3-hailort`、Raspberry Pi の apt） | ファームウェア 4.23.0、`Device Architecture: HAILO8L`。apt には 4.23.0 しかない（2026-12-10） |
| DFC（Linux 機） | 3.33.1 | HailoRT 4.23 と組（Model Zoo v2.18）。3.34.0 は HailoRT 4.24 と組。5.x は Hailo-10 / 15 だけで Hailo-8L には使えない |
| Pi の Python | 3.13.5（システム）の `~/keisim/.venv-hailo` | `hailo_platform` がシステムの 3.13 用のため。`.python-version`（3.12）と `.venv` はそのまま |
| DFC の Python | 3.10.12（`uv venv`、keisim と別） | TensorFlow 2.18.0、CUDA 12.5 / cuDNN 9.3 の wheel、RTX 3060 |
| PCIe | Gen 3（8.0 GT/s）、x1 | `config.txt` に `pciex1_gen` を書かなくても Gen 3 で動いていた |

### 手順

#### Linux 機（DFC）

DFC の wheel は Hailo の Developer Zone から入手する（登録が要る。Archive に古い版がある）。

```bash
sudo apt install libgraphviz-dev        # DFC が import する pygraphviz のビルドに要る
uv venv --python /usr/bin/python3.10 ../hailo_dfc/.venv      # keisim の隣、keisim の環境とは分ける
uv pip install --python ../hailo_dfc/.venv/bin/python ~/Downloads/hailo_dataflow_compiler-3.33.1-py3-none-linux_x86_64.whl "tensorflow[and-cuda]==2.18.0"
CUDA_VISIBLE_DEVICES=0 ../hailo_dfc/.venv/bin/hailo --version
```

- `tensorflow[and-cuda]` は、TF 2.18 が求める CUDA 12.5 と cuDNN 9 を環境の中に入れるため（システムの cuDNN 8 では GPU が見えない）。
- **DFC を動かすときは `CUDA_VISIBLE_DEVICES=0` を付ける**。DFC は `nvidia-smi` でメモリーの使用が 5 % 以下の GPU だけを選び、なければ CPU に落ちて最適化レベルを 0 にする（警告だけで止まらない）。
  画面を出している RTX 3060 は 708 MiB（5.8 %）使っていて外された。

#### Pi（Python 3.13 の環境）

Pi の Wi-Fi でのダウンロードは止まることがあるので、wheel は Linux 機で落として送る。

```bash
# Linux 機（keisim）
uv export --extra pi --no-hashes --no-dev --frozen --no-emit-project > pi_reqs.txt
uvx --from pip pip download -r pi_reqs.txt --platform manylinux_2_28_aarch64 --platform manylinux_2_17_aarch64 --platform manylinux2014_aarch64 \
  --platform linux_aarch64 --python-version 3.13 --implementation cp --abi cp313 --abi abi3 --abi none --only-binary=:all: -d wheels313
scp -r wheels313 pi_reqs.txt ai-hat@<Pi>:keisim/runs/hailo/
# Pi
cd ~/keisim
uv venv --python /usr/bin/python3.13 --system-site-packages .venv-hailo
uv pip install --python .venv-hailo/bin/python --no-index --find-links runs/hailo/wheels313 -r runs/hailo/pi_reqs.txt
```

- `hailo_platform` で Hailo を開くときは、`VDevice.create_params()` に `scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN` を入れる。
  既定は「なし」で、InferModel の `run` が `HAILO_STREAM_NOT_ACTIVATED` を出し、何も走らない（時間だけ 0.1 ms と出る）。
- Pi では `hailort.service`（マルチプロセスのサービス）が動いているが、プロセスから直接 `VDevice` を開く使い方には影響しない。
- `ai-hat-drive.service` は止めて測る。自動起動（enabled）のままなので、Pi を再起動すると立ち上がる。

### H0: 足場

| 確かめたこと | 結果 |
|---|---|
| Linux 機で作った `keipilot_mc_drive.onnx` | 806 ノード、30.0 MB、sha256 `210d308b08134012dc57cffd4ddf0199f412689e163e9e06ed7f1e5bd7ba590a`。Pi にある、Windows 機で作ったものと一致 |
| `uv run --with onnx pytest tests/test_onnx_drive_only.py`（v0.10 の ONNX） | 2 件通った |
| DFC | `hailo --version` → v3.33.1。GPU（RTX 3060）で optimize が走る |
| Pi の `.venv-hailo` | `hailo_platform` 4.23.0 を import でき、`VDevice` が開く。`keipilot.onnx_agent`、`keipilot.remote` も import できる |
| 付属の `resnet_v1_50_h8l.hef`（224×224、3 コンテキスト） | `hailortcli benchmark` で HW のレイテンシー 15.4 ms、47 FPS。Python で 1 枚ずつ中央値 21.0 ms |
| head と同じ形の小さな ONNX（乱数の重み、DFC 3.33.1、乱数の較正、1 コンテキスト） | Pi の HailoRT 4.23 で動いた。`hailortcli run` 5,305 FPS。Python で画像 1 枚 0.64 ms、バッチ 2 で 0.92 ms（中央値、500 回） |

- HEF の出力は `FCR`（高さ、幅、チャンネルの順）で、名前は DFC が付け直す（小さな ONNX では `conv6`、`conv7`）。tail には NCHW に並べ替えて渡す。
- 1 回の呼び出しの固定のかかり（転送、スケジューラー、Python）は 1 ms 未満。head の時間はほぼ Hailo の計算で決まる見込み（H2 で測る）。

### H1: グラフを切る

```bash
# Linux 機（keisim）: 元の ONNX と照らしてから書く（runs/raspi/m2/obs.npz があれば、それと乱数の入力 8 個で）
uv run --with onnx scripts/hailo_split.py runs/keipilot_mc_drive.onnx --out_dir runs/hailo
uv run --with onnx pytest tests/test_hailo_split.py
```

| ファイル | 入力 | 出力 | 中身 |
|---|---|---|---|
| `keipilot_mc_drive_head.onnx`（`a2c18a67…`、45.5 MB） | `x`（1, 3, 160, 320）: 正規化したあとの画像 1 枚 | `proj3`（1, 256, 10, 20）、`proj4`（1, 256, 5, 10） | Conv 22、Relu 17、Add 8、MaxPool 1。fp32 の重み |
| `keipilot_mc_drive_tail.onnx`（`c57f6d17…`、7.2 MB） | `proj3`（2, 256, 10, 20）、`proj4`（2, 256, 5, 10）、`cond`、`speed`、`stand` | `path`、`speed_probs`、`tl_probs`、`yield_tta` | 位置埋め込み、デコーダー、出力ヘッド。`Shape` なし |
| `keipilot_mc_drive_split.json` | | | sha256、切れ目、形、平均と標準偏差、DFC の `normalization`（× 255）、照合の結果 |

- head と tail の画像の並びは広角、望遠（リグの順）。head は画像 1 枚の形で、Pi ではバッチ 2 として流す。
- head には前処理（÷255、平均、標準偏差）を入れていない。DFC のモデルスクリプトの `normalization` に、JSON の `normalization_255`
  （平均 123.675, 116.28, 103.53、標準偏差 58.395, 57.12, 57.375）を入れ、Hailo には RGB の uint8 を渡す。
- 照合: 観測 1 個と乱数の入力 8 個で、head（1 枚ずつ）→ tail と元の出力の差は 4 つともちょうど 0（ORT、fp32）。Pi の上でも 0 だった。

Pi の CPU で、それぞれを単独で回した時間（ORT 1.32.0、`.venv`、乱数の入力、中央値 / p95 ms）:

| スレッド | 元の drive（画像 2 枚） | head（画像 1 枚） | tail |
|---:|---:|---:|---:|
| 1 | 283.2 / 284.4 | 131.7 / 132.2 | 18.5 / 18.6 |
| 2 | 152.8 / 153.8 | 70.4 / 71.2 | 11.8 / 12.0 |
| 4 | 130.1 / 131.8 | 45.4 / 47.3 | 8.9 / 9.0 |

- 4 スレッドで head 2 枚分は約 91 ms、tail は 8.9 ms。設計図 3.2 章の見込み（head 約 120 ms、tail 約 10 ms）の範囲。
- 元の drive、head 2 枚、tail を 1 回ずつ交互に回すと、head 2 枚 120.7 / 127.8 ms、tail 21.1 / 37.4 ms、元の drive 165.1 / 176.1 ms と延びた（4 スレッド、100 回）。
  重み（head 45 MB、元 30 MB）を交互に読むのでキャッシュが冷える。Hailo の構成では tail の前に CPU で重いものは回らないが、実際の tail の時間は H4 で測る。
- 温度は 36.7 → 51.0 °C、41.7 → 58.7 °C。`get_throttled` は 0xe0000（起動してから一度あった印だけ。今の制限はない）。

### H2: コンパイルと速さ（関門 1）

```bash
# Linux 機（keisim）: 較正と比較の画像（町は test スイートと別。KeiView は Chrome で描く）
T="1005 1006 1007 1008 1009"; C="1020 1021 1022 1023 1024"
uv run scripts/hailo_calib.py runs/hailo/calib_keisim.npz --per_episode 26 --towns $T --episodes 9150 9151 9154 9156 9157
uv run scripts/hailo_calib.py runs/hailo/calib_keiview.npz --renderer keiview --towns $T --episodes 9152 9153 9155
uv run scripts/hailo_calib.py runs/hailo/compare_keisim.npz --n 256 --per_episode 13 --towns $C \
    --episodes 9150 9151 9154 9156 9157
uv run scripts/hailo_calib.py runs/hailo/compare_keiview.npz --renderer keiview --n 256 --per_episode 26 --towns $C \
    --episodes 9152 9153 9155
uv run pytest tests/test_hailo_calib.py

# Linux 機（DFC の環境）: head → HEF（較正は 2 つの較正ファイルの画像 2,048 枚を混ぜて）
CUDA_VISIBLE_DEVICES=0 ../hailo_dfc/.venv/bin/python scripts/hailo_compile.py \
    runs/hailo/keipilot_mc_drive_split.json --calib runs/hailo/calib_keisim.npz runs/hailo/calib_keiview.npz

# Pi: 単体の速さ（HailoRT の CLI）と、Python から画像 2 枚を 1 回で（転送、dequantize、並べ替え込み）
hailortcli benchmark runs/hailo/keipilot_mc_drive_head.hef --batch-size 2
.venv-hailo/bin/python scripts/pi_bench.py --hailo runs/hailo/keipilot_mc_drive_head.hef --runs 1000 \
    --input runs/raspi/m2/obs.npz --head_onnx runs/hailo/keipilot_mc_drive_head.onnx --json runs/hailo/h2_bench.json
```

- 較正と比較の画像（`runs/hailo/`、Linux 機だけ）。町は test スイート（1000〜1004）と重ならず、較正（1005〜1009）と比較（1020〜1024）でも分けた。
  `images` は (N, 2, 160, 320, 3) の RGB uint8。tail を回すための `command`、`target_point`、`speed`、`stand_m` と、内訳の `tl_state`、`weather`、`sun_el` も入れた。

  | ファイル | 描画 | フレーム（画像） | 信号（なし / 赤 / 青 / 黄） | 天気 |
  |---|---|---:|---|---|
  | `calib_keisim.npz` | KeiSim | 512（1,024） | 379 / 84 / 45 / 4 | くもり 260、昼 122、夕方 104、霧 26 |
  | `calib_keiview.npz` | KeiView | 512（1,024） | 245 / 200 / 54 / 13 | KeiView の光（太陽 22〜62°） |
  | `compare_keisim.npz` | KeiSim | 256（512） | 150 / 79 / 21 / 6 | 昼 139、くもり 65、霧 26、夕方 26 |
  | `compare_keiview.npz` | KeiView | 256（512） | 132 / 90 / 34 / 0 | KeiView の光 |

- `hailo_compile.py` は較正の画像を**混ぜてから** DFC に渡す。DFC は渡された順に先頭から使う（活性の幅は先頭 64 枚、微調整は先頭 1,024 枚）ため。
- できたもの（`runs/hailo/`）:

  | ファイル | 中身 |
  |---|---|
  | `keipilot_mc_drive_head.hef`（`2f92b003…`、19.4 MB） | 入力 `keipilot_head/input_layer1`（160, 320, 3）uint8 RGB。出力 `conv18` = proj3（10, 20, 256）、`conv22` = proj4（5, 10, 256） |
  | `keipilot_mc_drive_head_compile.json` | DFC の版、head の sha256、モデルスクリプト、較正のファイルと sha256、時間、出力の対応 |
  | `keipilot_mc_drive_head_{parsed,quantized,compiled}.har` | DFC の途中の形（H3 で DFC のエミュレーターに使える） |
  | `keipilot_mc_drive_head_noshuffle.hef` ほか | 較正を混ぜる前の版（参考） |

- 最適化レベルは既定の 2（GPU がないと 0 に落ちる。`CUDA_VISIBLE_DEVICES=0` を付ける）。1 コンテキストに収まり、全体で約 4.5 分。
- `keipilot/hailo_agent.py` の `HailoHead`: 画像 2 枚をバッチ 2 で 1 回の `run` に流し、出力を float32 で受け取って NCHW に並べ替える。
  出力の名前はコンパイラーが付け直すので、大きさで `proj3`、`proj4` に振り分ける。Pi の HEF と ONNX は Linux 機から `scp` で送る（同じ sha256）。

Pi での速さ（Hailo-8L、HailoRT 4.23.0、`ai-hat-drive` は止めたまま）:

| 測り方 | 中央値 / p95 / 最大 ms | |
|---|---:|---|
| `pi_bench.py --hailo`（Python、画像 2 枚を 1 回で、転送込み、1,000 回） | **4.87 / 5.05 / 5.20** | 関門 1（40 ms 以内）を満たす |
| `hailortcli benchmark --batch-size 2` | HW の遅れ 3.39 | 942.8 FPS |
| `hailortcli benchmark --batch-size 1` | HW の遅れ 3.09 | 942.8 FPS |

- 同じ観測で fp32 の head（ORT）と比べた SNR は `proj3` 27.3 dB、`proj4` 23.3 dB（精度の判定は H3）。
- 温度は Pi の CPU 約 39 °C、Hailo のチップ約 32〜33 °C。

### H3: 精度（関門 2）

```bash
# Linux 機（DFC の環境）: 量子化した head をエミュレーターで比較の画像に流す（前の HAR を使う。約 15 s）
CUDA_VISIBLE_DEVICES=0 ../hailo_dfc/.venv/bin/python scripts/hailo_compile.py \
    runs/hailo/keipilot_mc_drive_split.json --emulate_only --emulate_fp \
    --emulate runs/hailo/compare_keisim.npz runs/hailo/compare_keiview.npz
# Linux 機（keisim）: エミュレーターの head + tail を fp32 の元と比べる（--context fp_optimized で浮動小数点のほう）
uv run scripts/hailo_accuracy.py runs/hailo/keipilot_mc_drive_split.json \
    --compare runs/hailo/compare_keisim.npz runs/hailo/compare_keiview.npz \
    --emulated runs/hailo/keipilot_mc_drive_head_emulated.npz --json runs/hailo/h3_emulated.json
uv run --with onnx pytest tests/test_hailo_accuracy.py

# Pi（.venv-hailo）: 実機の head + tail を fp32 の元と比べる（比較の画像を Linux 機から送っておく。約 60 MB）
.venv-hailo/bin/python scripts/hailo_accuracy.py runs/hailo/keipilot_mc_drive_split.json \
    --compare runs/hailo/compare_keisim.npz runs/hailo/compare_keiview.npz \
    --hef runs/hailo/keipilot_mc_drive_head.hef --json runs/hailo/h3_head.json --frames runs/hailo/h3_head_frames.npz
```

比較の画像 512 フレーム（KeiSim 256、KeiView 256）。相手は `keipilot_mc_drive.onnx`（fp32、ORT）:

| head の出どころ | SNR proj3 / proj4 dB | 信号の一致 | target_speed の差 p95 / 最大 m/s | path の差 p95 / 最大 m | yield_tta の差 p95 / 最大 s |
|---|---:|---:|---:|---:|---:|
| Pi の Hailo-8L（`keipilot_mc_drive_head.hef`） | 28.2 / 26.5 | 100 % | 0.024 / 0.222 | 0.022 / 0.175 | 0.210 / 0.848 |
| DFC のエミュレーター（量子化） | 28.2 / 26.6 | 100 % | 0.026 / 0.185 | 0.023 / 0.176 | 0.209 / 0.661 |
| DFC のエミュレーター（浮動小数点） | 122.7 / 75.5 | 100 % | 0.000 / 0.001 | 0.000 / 0.000 | 0.001 / 0.006 |
| 仮の基準 | | 99 % 以上 | p95 0.5 以内 | p95 0.3 以内 | （なし） |

- 関門 2 を満たした（どれも基準の 1/20 以下）。誤差はほぼすべて 8 bit の丸めから来る。DFC がモデルを変形しただけでは、ほぼ変わらない。
- 安全層のしきい値の反対側にずれたのは、YieldHold の 4 s の 1 フレーム（fp32 4.14 s、Hailo 3.93 s）だけ。停止、RedHold、信号「なし」は 0。
- Pi の Hailo とエミュレーターは近いが、ビットでは一致しない（フレームごとの SNR の差は最大 0.56 dB）。判定には実機の数を使う。
- `--head_onnx`（fp32 の head）で比べると、差はすべて 0 になる。比べ方そのものの確かめ。

### H4: Pi のエージェントとロックステップ

`keipilot/hailo_agent.py` の `HailoAgent` は `OnnxAgent` を継ぎ、モデルを回す部分（`infer()`）だけを「Hailo の head → ORT の tail」に替える。
`stand_m`、安全層、`PlanFollower`、`decode` はそのまま。`hello` は元のモデルの `inputs`、`outputs` を返すので、PC 側の `RemoteAgent` は変えなくてよい。
`backend: "hailo"`、`hef_sha256`、`tail_sha256`、`source_sha256` を足した。

```bash
# Pi（.venv-hailo）: サーバー（5555 番。ssh を切っても残すなら setsid nohup … &）
.venv-hailo/bin/python scripts/pi_server.py --hailo runs/hailo/keipilot_mc_drive_head.hef \
    --tail runs/hailo/keipilot_mc_drive_tail.onnx --threads 4
# Pi: act() 全体の時間、テスト（本物の Hailo を含む）
.venv-hailo/bin/python scripts/pi_bench.py --hailo runs/hailo/keipilot_mc_drive_head.hef \
    --tail runs/hailo/keipilot_mc_drive_tail.onnx --threads 1 2 4 --runs 500 --input runs/raspi/m2/obs.npz
.venv-hailo/bin/python -m pytest tests/test_hailo_agent.py

# Windows 機（有線）: 照合と、test スイート 20 ルートのロックステップ。--shadow は切る前の元の ONNX
uv run scripts/pi_check.py --remote tcp://192.168.50.2:5555 --onnx runs/keipilot_mc_drive.onnx
uv run scripts/evaluate.py --agent remote --remote tcp://192.168.50.2:5555 --rig wide_narrow --brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10 --shadow --onnx runs/keipilot_mc_drive.onnx --onnx_threads 2
```

- `--shadow` は、Pi が Hailo なら `hello` の `source_sha256` と照らす。差は量子化のぶんだけ出るので、許容差は H3 の基準（path 0.3 m、target_speed_raw 0.5 m/s）にした。
  結果の `shadow` には、path の点の距離、`target_speed_raw`、`target_speed` の分布と、信号の一致の割合が入る。
- 結果のタグは `keipilot_mc_drive_hailo_pi_…`（元の ONNX の名前 + `_hailo_pi`）。
- `pi_check.py` は、Pi が Hailo なら `--onnx` を元の ONNX として照らし、差を出すだけ（合否なし）。往復時間に head と tail が入る。

Pi での `HailoAgent.act()` 全体（`obs.npz`、Mc の安全層、500 回、中央値 / p95 ms）:

| スレッド | pre | head（Hailo） | tail（ORT） | post | 合計 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.99 / 1.03 | 5.06 / 5.11 | 19.23 / 19.56 | 0.24 / 0.26 | 25.53 / 25.96 |
| 2 | 0.99 / 1.03 | 5.11 / 5.57 | 12.18 / 12.28 | 0.24 / 0.28 | 18.54 / 20.30 |
| 4 | 0.99 / 1.05 | 5.30 / 6.69 | 9.44 / 9.94 | 0.25 / 0.25 | **16.08 / 18.32** |

- CPU だけの seg なしの ONNX（約 130 ms）の約 1/8。
- Wi-Fi（Linux 機から）では 1 ステップの画像 300 KB の往復に中央値 3 s かかる。ロックステップと実時間は有線の Windows 機で回す。

test スイート 20 ルートのロックステップ（KeiSim の描画、有線の Windows 機から `--shadow`）:

| 実行 | 完走 | DS | 違反 | 距離 | 平均速度 | 壁時計 | Pi の 1 ステップ（中央値 / p95） |
|---|---|---|---|---|---|---|---|
| Pi の CPU（fp32、M3） | 20 / 20 | 1.00 | なし | 12.149 km | 12.68 km/h | 145 分 | 158.1 / 161.9 ms |
| **Pi の Hailo（H4）** | **20 / 20** | **1.00** | **なし** | 12.148 km | 12.54 km/h | **82 分** | **17.8 / 19.1 ms** |

- 13 ルートは M3 とステップ数まで同じ。1001:9002 だけ 48 秒長い（赤信号待ちが少し延び、次の交差点で赤に捕まった。expert もそこで止まる）。
- シャドーの差（ルートごとの中央値の平均 / 一番大きい p95 / 最大）:
  - `path`（ステップごとの一番離れた点）: 0.009 / 0.127 / 0.39 m
  - `target_speed_raw`: 0.0024 / 0.040 / 1.83 m/s
  - 信号の一致: 99.93 %
  - H3 の基準の内側: 99.72 %（外れた 103 ステップの多くは `target_speed_raw` が 0.50〜0.55 m/s のもの）
- `--shadow` は PC 側の fp32 が終わってから往復時間を読むので、Pi が速いと往復には PC 側の時間（Windows 機の Mc で約 55 ms）が出る。
  リンクそのものはシャドーなしの `pi_check.py` で測る: 往復 22.3 / 26.5 ms、`net` 5.3 / 8.1 ms。

### H5: 実時間

Pi の `health`（`act` の返事に 1 秒に 1 回付く）に、Hailo のチップの温度 `hailo_c` を足した（`HailoAgent.health()`。サーバーが握っている VDevice から読む）。
推論しながら 1 秒に 20 回読んでも、推論の時間は変わらなかった。`evaluate.py --view` にも出る。

```powershell
# Windows 機（有線）: 照合（シャドーなし）と、test スイート 20 ルートの実時間（M5 と同じ条件）
uv run scripts/pi_check.py --remote tcp://192.168.50.2:5555 --onnx runs/keipilot_mc_drive.onnx --json runs/hailo/h5_pi_check.json
uv run scripts/evaluate.py --agent remote --remote tcp://192.168.50.2:5555 --rig wide_narrow --brake_hold --red_hold --start_hold --yield_hold 4 1 3.5 4 0.5 0.5 10 --renderer keiview --realtime
```

test スイート 20 ルート（Pi、KeiView の描画、実時間、README 5 章の安全層）:

| | Mc（M5、CPU） | Mc drive（CPU） | **Mc drive（Hailo）** |
|---|---:|---:|---:|
| 完走 | 20 / 20 | 19 / 20 | **19 / 20** |
| DS / 違反 | 1.000 / なし | 0.956 / なし | **0.996 / なし** |
| 平均速度 | 12.44 km/h | 11.96 km/h | 12.67 km/h |
| **遅れ（効いた返事の割合）** | 2: 37 %、3: 63 % | 1: 0.1 %、2: 59 %、3: 41 % | **1: 100 %** |
| 観測から車に渡るまで（中央値 / p95） | 299.8 / 311 ms | 200.8 / 312 ms | **100.0 / 105.6 ms** |
| 捨てた観測 / hold | 39 % / 39 % | 29 % / 29 % | **0 / 0** |
| `act` の往復（中央値 / p95） | 162.5 / 177 ms | 140.1 / 153 ms | **21.8 / 28.8 ms** |
| Pi の中（中央値 / p95） | 155.4 / 158.2 ms | 132.9 / 135.3 ms | **16.6 / 17.9 ms** |
| `render_miss` | 1,546（4.1 %） | 1,645（4.4 %） | 275（0.7 %） |
| Pi の温度 | 72.5 °C | 69.2 °C | 46〜51 °C |
| Hailo の温度 | — | — | 31〜36 °C |

- 操作量はすべて次のティックで効いた（設計図の目標）。Pi は 1 ティック 100 ms のうち約 17 ms 働く。
- 完走しなかった 1004:9001（400 秒の打ち切り）は、最後の交差点の手前で、動かない車の後ろに並んだ形。
  打ち切りの前の 90 秒、expert も「前の車」を理由に止まる判断で、`expert_go_s` は 0（expert も進めなかった）。
  CPU の回の 1002:9001（歩行者）と同じ形で、モデルの判断の誤りではない。ほかの回ではこのルートを完走している。
- シャドーなしの往復（`pi_check.py`）: 21.1 / 24.1 ms、`net` 4.3 / 5.7 ms。

### まとめ（H0〜H5）

| | Pi の CPU（seg なし） | Pi の Hailo-8L |
|---|---:|---:|
| Pi の 1 ステップ（中央値） | 133 ms | **16.6 ms**（head 5.2、tail 9.9） |
| 実時間の遅れ | 2〜3 ティック | **すべて 1 ティック** |
| test スイートのロックステップ | 20 / 20（M3、seg あり） | 20 / 20、違反なし（H4） |
| test スイートの実時間 | 19 / 20、違反なし | 19 / 20、違反なし（H5） |
| Pi の温度（実時間） | 69 °C | 46〜51 °C |

- 精度（H3、保留フレーム 512 枚）: 信号の一致 100 %、目標速度の差 p95 0.024 m/s、経路の差 p95 0.022 m。閉ループのシャドー（H4）でもほぼ同じ分布。
- 実時間で完走しなかった 1 本は、どちらも expert も進めなかった打ち切り（CPU は 1002:9001 の歩行者、Hailo は 1004:9001 の前の車）。
- H6（`ai-hat-drive` と同時に動かす）はやっていない（本人の判断）。共用には、両方が HailoRT のマルチプロセスのサービス経由で開く必要がある。
- Pi を再起動すると `ai-hat-drive.service` が立ち上がり（enabled）、Hailo を取り合う。Hailo 版の `pi_server.py` は自動では立ち上がらない。
  （その後、`ai-hat-drive.service` は無効にし、Hailo 版の `pi_server.py` はユーザーユニット `keipilot-server` として起動時に立ち上がるようにした。）

### モデルを新しい版にする（v0.15.0、2026-12-22）

Pi の `keipilot-server` は `runs/hailo/keipilot_mc_drive_head.hef` と `_tail.onnx` を読む（ユニットは Pi の中だけ）。
新しいリリースは H1〜H3 と同じ手順で作り、精度と速さを Pi で確かめてから、同じ名前のファイルを差し替える。
較正と比較の画像（`runs/hailo/calib_*.npz`、`compare_*.npz`）は画像だけなので、版が変わってもそのまま使える。

```bash
# Windows 機か Linux 機（keisim）: 運転用に切り出して head と tail に分ける（元との差が 0 であることを確かめて書く）
gh release download v0.15.0 -R southern-star/keisim -p keipilot_mc.onnx -D runs/hailo/v015
uv run --with onnx scripts/onnx_drive_only.py runs/hailo/v015/keipilot_mc.onnx runs/hailo/v015/keipilot_mc_drive.onnx
uv run --with onnx scripts/hailo_split.py runs/hailo/v015/keipilot_mc_drive.onnx --out_dir runs/hailo/v015
# Linux 機（DFC の環境）: head → HEF（H2 と同じ較正）。HEF を Pi の runs/hailo/v015/ に送る
CUDA_VISIBLE_DEVICES=0 ../hailo_dfc/.venv/bin/python scripts/hailo_compile.py \
    runs/hailo/v015/keipilot_mc_drive_split.json --calib runs/hailo/calib_keisim.npz runs/hailo/calib_keiview.npz
# Pi: サーバーを止めて（Hailo を空ける）速さと精度。通ったら前の版を退けて差し替える
systemctl --user stop keipilot-server
.venv-hailo/bin/python scripts/pi_bench.py --hailo runs/hailo/v015/keipilot_mc_drive_head.hef --runs 1000 \
    --input runs/raspi/m2/obs.npz --head_onnx runs/hailo/v015/keipilot_mc_drive_head.onnx --json runs/hailo/v015/h2_bench.json
.venv-hailo/bin/python scripts/hailo_accuracy.py runs/hailo/v015/keipilot_mc_drive_split.json \
    --compare runs/hailo/compare_keisim.npz runs/hailo/compare_keiview.npz \
    --hef runs/hailo/v015/keipilot_mc_drive_head.hef --json runs/hailo/v015/h3_head.json
cd runs/hailo && mkdir v013 && for f in keipilot_mc_drive_head.hef keipilot_mc_drive_head.onnx keipilot_mc_drive_tail.onnx \
    keipilot_mc_drive_split.json keipilot_mc_drive_head_compile.json; do mv $f v013/; cp v015/$f .; done
cp v015/keipilot_mc_drive.onnx . && systemctl --user start keipilot-server      # 戻すときは v013/ のものを同じ名前で戻す
```

| | v0.13.0（12-10） | **v0.15.0（mc22p）** |
|---|---:|---:|
| 運転用の ONNX（sha256） | `210d308b…` | `a4b30438…` |
| HEF（sha256、大きさ、コンパイル） | `2f92b003…`、19.4 MB | `af30fb26…`、18.9 MB、1 コンテキスト、約 5 分 |
| head と tail と元の差（観測 1 個と乱数 8 個、ORT） | 0 | 0 |
| head（Hailo、画像 2 枚、1,000 回、中央値 / p95） | 4.87 / 5.05 ms | 5.19 / 5.37 ms |
| SNR proj3 / proj4（Pi の Hailo、比較の 512 フレーム） | 28.2 / 26.5 dB | 27.2 / 26.8 dB |
| 信号の一致 | 100 % | 100 % |
| target_speed の差 p95 / 最大 | 0.024 / 0.222 m/s | 0.025 / 0.428 m/s |
| path の差 p95 / 最大 | 0.022 / 0.175 m | 0.022 / 0.271 m |
| yield_tta の差 p95 / 最大 | 0.210 / 0.848 s | 0.284 / 1.002 s |
| 安全層のしきい値の反対側にずれたフレーム | YieldHold 1 | RedHold 1、YieldHold 3（停止と信号「なし」は 0） |

- 関門 2（信号 99 % 以上、target_speed p95 0.5 以内、path p95 0.3 以内）を満たした。
- 1 本（1000:9000、実時間、KeiView、README 5 章の安全層）: 完走、違反なし、遅れはすべて 1 ティック。Pi `ms.total` 17.0 / 19.4 / 34.0 ms
  （v0.13 は 16.6 / 18.7 / 32.9）。PC 側の `render_miss` は 718（v0.13 は 27）、PC のネットワーク分 19.0 ms（同 6.6 ms）、描画 47.3 ms（同 38.9 ms）。
  走らせたあとの PC の CPU は 100 % で iCloudPhotos が多く使っていた。Pi 側の数は変わらないので、PC 側の負荷と見ている（確かめてはいない）。
