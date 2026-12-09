# KeiPilot Mc on Raspberry Pi 5 + Hailo-8L — 設計図

Claude Code 向けの引き継ぎ文書です。対象リポジトリは `southern-star/keisim`、開発は **x86-64 の Linux 機**で行います。
この文書は、ブランチ `raspi/pils` のコミット `f58f776`（2026-12-09、PR #112）の内容と、その時点の Pi の状態を読んで書きました。
それより先に進んでいたら、3 章の「確認した事実」をまず現物と照らしてください。

前の段階（Pi の CPU での PILS、M0〜M5）の記録は `docs/raspi.md` と `PROGRESS.md` にあります。この文書はその続きです。

---

## 1. 目的

KeiPilot **Mc**（カメラ 2 台、リグ `wide_narrow`）の推論のうち、重い畳み込みの部分を Pi 5 の AI HAT（**Hailo-8L**）に移し、
実時間（10 Hz）のクローズドループで、操作量が **1 ティック（100 ms）遅れ**で車に届くようにします。

- 対象は Mc だけです。カメラ 1 台の v0.10 は範囲外（学習の主体はすでに Mc）。
- 学習済みの Mc をそのまま使います。学習はやり直しません。Hailo のための変更は 8 bit 量子化だけです。
- PC と Pi の通信仕様（v1、`keipilot/remote.py`）は変えません。Pi 側のエージェントを差し替えるだけです。

### 今の到達点（Pi の CPU、seg なしの ONNX）

| | 値 |
|---|---|
| Pi の推論（4 スレッド） | 131 ms（`keipilot_mc_drive.onnx`） |
| 実時間の遅れ | 2 ティック 59 %、3 ティック 41 %（中央値 201 ms） |
| test スイート 20 ルート（実時間、KeiView） | 19 / 20、違反なし（1002:9001 は歩行者で 90 秒止まった打ち切り。expert も進むと判断していない） |

### 今回の範囲

1. Mc の ONNX を「畳み込みの部分（head）」と「残り（tail）」に分ける
2. head を Hailo-8L 用の HEF にコンパイルし、Pi で速さを測る（**関門 1**）
3. 8 bit にした head の出力が fp32 とどれだけ違うかを、保存した画像で測る（**関門 2**）
4. Pi 側のエージェント（Hailo + CPU）を作り、ロックステップと実時間で 20 ルートを走らせる

### 範囲外

- モデルの作り直し（入力解像度、バックボーンの変更、量子化を意識した学習）。関門 2 で精度が足りなければ、その判断材料を報告して止まる。
- HDMI 取り込みの段階（`docs/raspi.md` の申し送り）。
- `ai-hat-drive.service` との Hailo の共用は、最後の任意の段階（H6）で測るだけ。

---

## 2. 全体構成

```
x86-64 Linux 機（開発）                              Raspberry Pi 5 + Hailo-8L
┌───────────────────────────────────┐              ┌───────────────────────────────────┐
│ scripts/hailo_split.py            │  head.hef    │ scripts/pi_server.py --hailo ...  │
│   drive.onnx → head.onnx + tail   │  tail.onnx   │   keipilot/hailo_agent.py         │
│ scripts/hailo_calib.py            │ ──────────→  │     画像 2 枚 → Hailo（head）      │
│   KeiSim / KeiView の画像を集める │  (scp)       │     特徴 → ONNX Runtime（tail）     │
│ scripts/hailo_compile.py（DFC）   │              │     → 安全層 → PlanFollower        │
│   head.onnx → head.hef、精度の比較 │              │                                   │
└───────────────────────────────────┘              └───────────────────────────────────┘
                                                              ↑ 有線 LAN（通信仕様 v1、変更なし）
                                                   ┌───────────────────────────────────┐
                                                   │ 閉ループの PC（Pi と有線でつながる機械）│
                                                   │ evaluate.py --agent remote ...    │
                                                   └───────────────────────────────────┘
```

- Hailo のコンパイラー（Dataflow Compiler、DFC）は **x86-64 の Linux でしか動きません**。Pi（ARM）では動かない。Pi にあるのは実行側（HailoRT）だけです。
- 閉ループの PC は、Pi と有線でつながっている機械です。今は Windows 機（192.168.50.1）。Linux 機を代わりにつなぐなら、10 章で決める。

---

## 3. 確認した事実

### 3.1 Mc の ONNX（`keipilot_mc_drive.onnx`、`scripts/onnx_drive_only.py` で seg を外したもの）

- 入力: `imgs` (1, 2, 3, 160, 320)、`cond` (1, 7)、`speed` (1, 3)、`stand` (1, 3)。出力: `path`、`speed_probs`、`tl_probs`（5 クラス）、`yield_tta`。opset 17。
- 画像の前処理はグラフの中にある:
  `imgs` → `/Reshape`（2, 3, 160, 320）→ `/Div`（÷255）→ `/Sub`（`m.mean` = 0.485, 0.456, 0.406）→ `/Div_1`（`m.std` = 0.229, 0.224, 0.225）→ `/stem/stem.0/Conv`。
  画像は RGB の 0〜255（`OnnxAgent` の `bgr_to_input` が BGR から並べ替える）。カメラの順は広角、望遠。
- 畳み込みの部分: ResNet-18（BatchNorm は畳み込みに畳まれている）。ノードは Conv、Relu、MaxPool、Add だけ。Conv は 22 個（ResNet-18 の 20 個と `proj3`、`proj4`）。
- **切れ目**: `/proj3/Conv_output_0`（2, 256, 10, 20）と `/proj4/Conv_output_0`（2, 256, 5, 10）。
  そのあとで `Reshape` してカメラごとの位置埋め込み `m.pos3`（2, 256, 10, 20）、`m.pos4`（2, 256, 5, 10）を足し、Transformer のデコーダー（3 層、`LayerNormalization`、`Softmax`、`Erf`）に入る。
- **重みは fp16 で保存**され、122 個の `Cast` ノードで fp32 に戻している（`scripts/export_onnx.py` の `fp16_weights`）。
- `/proj3` などの出力は `Shape` ノードにも読まれている（`Reshape` の形を実行時に作る）。`imgs` の `Shape` から作られる形もある。

### 3.2 Pi で時間がかかっているところ（ONNX Runtime のプロファイル、元の `keipilot_mc.onnx`、4 スレッド、20 回の平均 159 ms）

| 部分 | ms | 割合 |
|---|---:|---:|
| ResNet-18 × 2 台分（stem、layer1〜4） | 122 | 77 % |
| seg ヘッドと FPN（seg なしの ONNX では消える） | 23 | 14 % |
| デコーダーと出力ヘッド | 10 | 6 % |

演算の種類では 88 % が畳み込み。seg なしの ONNX の 131 ms のうち、head にあたる部分は約 120 ms、tail は約 10 ms（見込み。分けてから測る）。

### 3.3 Pi の Hailo

- `/dev/hailo0`、`lspci`: `0001:01:00.0 Co-processor: Hailo Technologies Ltd. Hailo-8 AI Processor`。`hailortcli fw-control identify`: `Device Architecture: HAILO8L`、ファームウェア 4.23.0。
- 入っているもの: `hailort` 4.23.0、`hailort-pcie-driver` 4.23.0、`python3-hailort` 4.23.0-1、`hailo-all` 5.1.1、`hailo-tappas-core` 5.1.0、`hailo-models` 1.0.0-2。
- `python3-hailort` は**システムの Python 3.13** 用。keisim の Pi の環境（`~/keisim/.venv`）は uv が入れた **Python 3.12.16**。
- `ai-hat-drive.service`（別プロジェクト、`~/ai-hat-drive`）も Hailo を使う（`config.json` の `"hef": "/usr/share/hailo-models/yolov8s_h8l.hef"`）。今は止めてある。
- Pi の `~/keisim` は git のクローンではない（PC から送ったファイル）。ONNX は `~/keisim/runs/` にある。

### 3.4 ここから読み取れる見込み（実測ではありません）

- head は Hailo が得意な形（Conv、ReLU、MaxPool、Add だけ）なので、コンパイルは通る見込みが高い。
- 1 ステップに画像 2 枚（バッチ 2）。転送は入力 2 × 153,600 バイト（uint8）と、出力 2 × 64,000 要素。PCIe の転送は数 ms 以内の見込み。
- tail（約 10 ms）と前後の処理（約 1 ms）を CPU に残すので、head が 2 枚で 40 ms 以内なら、1 ステップは約 55 ms 以内になり、実時間で 1 ティック遅れに収まる。
- いちばんの不確かさは **8 bit 量子化による精度**。信号（5 クラス）の判定、`path` の細かさ、`yield_tta` が崩れないかは測るまで分からない。

---

## 4. 設計判断

### 4.1 ONNX のグラフを切る（PyTorch を使わない）

公開の `keipilot_mc.pt` は半精度の書き出しで、学習時のチェックポイントとは別物です（PR #109 の説明）。
head と tail は、`keipilot_mc_drive.onnx`（公開の ONNX から seg を外しただけ、値は同じ）を `onnx.utils.extract_model` で切って作ります。
こうすると、PC と Pi の CPU で検証済みのファイルと同じ重みを使えます。

### 4.2 正規化は Hailo に持たせる

head の入口は、前処理（÷255、平均、標準偏差）を除いた `/stem/stem.0/Conv` の入力にします。
正規化は DFC のモデルスクリプトの `normalization`（平均 = 0.485, 0.456, 0.406 × 255、標準偏差 = 0.229, 0.224, 0.225 × 255）で入れ、Hailo には **uint8 の RGB** をそのまま渡します。
入力の量子化の誤差がなくなり、転送も 4 分の 1 になる。

### 4.3 位置埋め込みから先は CPU（tail）

head の出口は `proj3`、`proj4` の Conv の出力です。カメラごとの位置埋め込みの足し算、`Reshape`、デコーダー、出力ヘッドは tail として ONNX Runtime で回します。
デコーダーの `LayerNormalization`、`Softmax`、`Erf` は量子化で崩れやすく、時間も 6 % しかないので、Hailo に入れる理由がない。

### 4.4 HEF は画像 1 枚の形、1 ステップに 2 回（バッチ 2）

head は画像 1 枚（3, 160, 320）の形でコンパイルし、広角と望遠を 1 回の呼び出しでバッチ 2 として流します。
2 台のカメラは同じ重みの ResNet-18 を通る（`n_cams` をバッチに畳んでいる）ので、HEF は 1 つで足ります。

### 4.5 Pi 側は `OnnxAgent` の推論の部分だけを差し替える

`keipilot/hailo_agent.py` の `HailoAgent` は `OnnxAgent` を継ぎ、`act()` の中の `self.session.run(...)` にあたる部分だけを「Hailo で head → ORT で tail」に替えます。
`stand_m`、安全層、`PlanFollower`、`decode` はそのまま使う。`ms` の内訳は `pre`、`head`（Hailo）、`tail`（ORT）、`post`。

### 4.6 通信仕様は変えず、`hello` に中身を足す

`pi_server.py --hailo head.hef --tail tail.onnx` で起動します（`--onnx` の代わり）。
`hello` の返事に `backend: "hailo"`、`hef_sha256`、`tail_sha256`、`source_sha256`（切る前の `keipilot_mc_drive.onnx` の sha256）を足します。
`model`、`n_cams`、`inputs`、`outputs` は今までどおり返すので、PC 側（`RemoteAgent`）は変えなくても動く。

### 4.7 シャドーは「元の fp32 との差」を測るものにする

Hailo の出力は PC の fp32 と一致しないので、M3 の「1 cm 以内」の基準は使えません。
`--shadow --onnx runs/keipilot_mc_drive.onnx` は、Pi の `hello` の `source_sha256` とファイルの sha256 が合えば受け付け、差を**分布として**記録します（合否は 7 章の基準で別に決める）。
`ShadowAgent` に、sha256 の照合先を `source_sha256` にする分岐と、許容差を引数にする変更が要る。

### 4.8 較正の画像は test スイートの町を避ける

8 bit の較正（calibration）に使う画像は、test スイート（町 1000〜1004、エピソード 9000〜9003）と重ならない町とエピソードで集めます。
KeiSim と KeiView の両方の描画を混ぜる（閉ループの評価は KeiView、M3 のロックステップは KeiSim）。

---

## 5. Pi 側の Python 環境

`python3-hailort` はシステムの Python 3.13 用、keisim の環境は Python 3.12 です。次のどちらかにします（H0 で確かめて決める）。

1. **Python 3.13 の別の環境を作る**（第一案）: `uv venv --python /usr/bin/python3.13 --system-site-packages .venv-hailo` を作り、
   numpy、onnxruntime、pyzmq、opencv-python をその環境に入れる。`uv.lock` が 3.13 でも解決できるか（numpy 2.5.3、onnxruntime 1.32.0 の cp313 の wheel）を確かめる。
   `.python-version`（3.12）は変えない。Pi のサーバーだけをこの環境で起動する。
2. **Python 3.12 用の HailoRT の wheel を Developer Zone から入れる**: HailoRT 4.23 の cp312 aarch64 の wheel があるかを確かめる。

どちらの場合も、`hailo_platform` を import できて、`VDevice` で Hailo を開けることを H0 で確かめます。

---

## 6. 追加・変更するファイル

| ファイル | 内容 |
|---|---|
| `scripts/hailo_split.py`（新規） | `keipilot_mc_drive.onnx` → `head.onnx`（`/stem/stem.0/Conv` の入力 → `proj3`、`proj4` の出力、画像 1 枚の形、fp16 の重みを fp32 に畳む）と `tail.onnx`（`proj3`、`proj4` の出力 2 枚分と `cond`、`speed`、`stand` → 4 つの出力、形をバッチ 1 で固定し `Shape` を定数に畳む）。メタ情報の JSON（元の sha256、切れ目の名前、形、平均と標準偏差）も書く。切ったあとに、head + tail が元のファイルと同じ値になるかを ORT で確かめる |
| `scripts/hailo_calib.py`（新規） | 較正と精度の比較に使う画像を集める。expert で走らせ、広角と望遠の画像（RGB、uint8）を `npz` に保存する。町、エピソード、描画（KeiSim / KeiView）、枚数を引数で指定 |
| `scripts/hailo_compile.py`（新規、Linux 機、DFC） | `head.onnx` → HAR → 量子化（較正の画像）→ HEF（`hailo8l`）。量子化したモデルのエミュレーションで、取っておいた画像に対する head の出力と、tail まで通した最終出力を fp32 と比べて JSON に書く |
| `keipilot/hailo_agent.py`（新規） | `HailoAgent(OnnxAgent)`。HailoRT の Python（InferModel の API）で head、ORT で tail。`hailo_platform` がない環境では import しない |
| `keipilot/remote.py` | `CODE_FILES` に `keipilot/hailo_agent.py`。`ShadowAgent` に `source_sha256` との照合と、許容差の引数 |
| `scripts/pi_server.py` | `--hailo HEF --tail ONNX`（`--onnx` と排他）。`hello` に `backend`、`hef_sha256`、`tail_sha256`、`source_sha256` |
| `scripts/pi_bench.py`、`scripts/pi_check.py` | Hailo の構成も測れるようにする（`--hailo`、`--tail`）。`pi_check` の比較は fp32 との差を出すだけ（合否なし） |
| `tests/test_hailo_split.py`（新規） | head + tail が元の ONNX と同じ値になる（onnx と onnxruntime だけで、どの機械でも走る） |
| `tests/test_hailo_agent.py`（新規） | Pi でだけ走る（`hailo_platform` と HEF がなければスキップ）。`HailoAgent.act` が動き、出力の形が `OnnxAgent` と同じ |
| `docs/raspi.md`、`PROGRESS.md` | 「Hailo-8L」の節と、段階ごとの記録 |

HEF、`head.onnx`、`tail.onnx`、較正の画像は `runs/` に置き、git に入れない（`runs/*` は無視されている）。

---

## 7. マイルストーンと受け入れ基準

各段階のあとで止まり、`PROGRESS.md` と `docs/raspi.md` に記録して、本人の確認を待ってください。
**関門 1（H2）と関門 2（H3）で基準に届かなければ、その先には進まず、数値と原因の見立てを報告して止まる**。

### H0: 足場

- Linux 機: keisim を clone、`uv sync --extra cpu --extra pi`、Mc の ONNX を取得し、`scripts/onnx_drive_only.py` で `runs/keipilot_mc_drive.onnx` を作る。
  sha256 を記録する（Windows 機で作ったものと同じになるはず）。
- Linux 機: DFC を入れる（Developer Zone から、HailoRT 4.23 と組の版）。DFC 用の Python 環境は keisim の環境と分ける。
- Pi: 5 章の環境を作り、`hailo_platform` から Hailo を開ける。PCIe のリンク速度を確かめる（10 章）。
- 基準: Linux 機で `pytest tests/test_onnx_drive_only.py` が通る。DFC の `hailo --version` が出る。Pi で `VDevice` が開ける。

### H1: グラフを切る

- `scripts/hailo_split.py` で `head.onnx` と `tail.onnx` を作る。
- 基準: 保存した観測（`runs/raspi/m2/obs.npz`）と乱数の入力 8 個で、head + tail（ORT、fp32）と元の `keipilot_mc_drive.onnx` の出力の差が `path` 1e-5 m 以内、`tl_probs` 1e-5 以内。`tests/test_hailo_split.py` が通る。
- Pi の CPU で head と tail を別々に ORT で回し、時間を測る（3.2 章の見込みの確かめ）。

### H2: コンパイルと速さ（関門 1）

- `scripts/hailo_calib.py` で較正の画像を集める（目安: 1,024 枚 × 2 台、KeiSim と KeiView を半分ずつ、test スイート以外の町）。別に比較用の 512 枚 × 2 台。
- `scripts/hailo_compile.py` で HEF を作る（まず既定の最適化レベル）。
- Pi で測る: `hailortcli benchmark head.hef`（または `hailortcli run`）と、Python からバッチ 2 で 1,000 回。
- **基準**: Python から測った head（画像 2 枚、転送込み）が**中央値 40 ms 以内**。届かなければ、層ごとの時間（DFC のプロファイラー）とともに報告して止まる。

### H3: 精度（関門 2）

- 比較用の画像で、量子化した head（DFC のエミュレーションと、Pi の実機の両方）+ tail の最終出力を、fp32（`keipilot_mc_drive.onnx`）と比べる。
  `cond`、`speed`、`stand` は画像と一緒に保存した値を使う。
- 記録するもの: head の出力の SNR（`proj3`、`proj4`）、`tl_probs` の argmax の一致率、`target_speed` の差の分布、`path` の各点の差の分布（中央値、p95、最大）、`yield_tta` の差の分布。
- **仮の基準**（本人と確認して決め直す）: 信号の argmax の一致 99 % 以上、`target_speed` の差の p95 が 0.5 m/s 以内、`path` の差の p95 が 0.3 m 以内。
- 届かなければ、DFC の量子化の設定（最適化レベル、敏感な層を 16 bit にする、較正の枚数）を変えて 2〜3 回まで試し、それでも届かなければ報告して止まる。

### H4: Pi のエージェントとロックステップ

- `keipilot/hailo_agent.py`、`pi_server.py --hailo`、`pi_check.py` の対応。
- `pi_check.py`: `hello` の `backend`、各 sha256、1 枚の比較（fp32 との差）、50 回の往復時間。
- test スイート 20 ルートをロックステップ（KeiSim の描画）と `--shadow --onnx runs/keipilot_mc_drive.onnx` で走らせる。
- 基準: 20 / 20 完走、違反なし（M3 の Mc と同じ）。完走しなかったルートは `blocked_by` を見て、expert も進めなかった打ち切り（`expert_go_s` が 0）かどうかを書く。シャドーの差の分布を H3 と並べて記録する。

### H5: 実時間

- test スイート 20 ルートを `--realtime --renderer keiview` で走らせる（必要なら `--view` で見る）。
- 基準: 効いた返事の **95 % 以上が 1 ティック遅れ**。完走と違反は H4 と同じ基準。
  CPU の seg なし（19 / 20、2 ティック 59 %、3 ティック 41 %）と並べた表を作る。`render_miss`（PC 側）、Pi の温度、Hailo の温度（読めれば）も記録する。

### H6（任意）: `ai-hat-drive` と同時に動かす

- HailoRT のマルチプロセスのサービス（スケジューラー）で、`ai-hat-drive` の YOLO と同時に動かしたときの head の時間と、実時間の遅れの分布を測る。
- 基準はなし（測って報告する）。`ai-hat-drive` の設定は変えず、本人の許可を得てから起動する。

---

## 8. 落とし穴

- **fp16 の重みと `Cast`**: 公開の ONNX は重みを fp16 で持ち、`Cast` で fp32 に戻している。DFC に渡す前に、`Cast` を外して fp32 の重みに畳む（値は変わらない）。
- **正規化を二重にしない**: head から `/Div`、`/Sub`、`/Div_1` を外したうえで、モデルスクリプトの `normalization` を入れる。外し忘れると、正規化が 2 回かかっても動いてしまい、精度だけが落ちる。
- **色の並び**: 観測は BGR、モデルは RGB。Hailo に渡す前に並べ替える（`bgr_to_input` と同じ）。
- **カメラの順**: バッチの 0 番目が広角、1 番目が望遠。tail の位置埋め込みもこの順。
- **出力の並び**: HailoRT は既定で NHWC を返すことがある。tail は NCHW（2, 256, 10, 20）を受け取るので、並べ替えるか、出力の形式を指定する。出力は float32 に戻して（dequantize）渡す。
- **tail の形**: `/proj3/Conv_output_0` などは `Shape` ノードにも読まれ、`imgs` の `Shape` から作る形もある。`extract_model` だけでは `imgs` が入力に残る。形をバッチ 1 で固定し、`Shape` からの計算を定数に畳む。
- **較正の画像の偏り**: 赤信号、黄信号、交差点での譲り合い、夜や雨の天気が少ないと、そこだけ精度が落ちる。較正の画像の内訳（信号の状態、天気）を記録する。
- **Hailo は 1 つのプロセスしか開けない**（マルチプロセスのサービスを使わない限り）。`ai-hat-drive.service` が動いていると、`VDevice` が開けないか、時間が延びる。H5 までは止めたまま測る。
- **Python の版**: 5 章。システムの Python 3.13 に入った `hailo_platform` を、Python 3.12 の環境からは import できない。
- **比べる相手**: 比べるのは `keipilot_mc_drive.onnx`（fp32）。元の `keipilot_mc.onnx` とは `seg` の有無だけが違い、運転の出力は同じ。
- **PC 側も 0.1 秒の際**: Mc の PC の 1 ステップは中央値 68〜77 ms、`render_miss` は 1〜4 %。実時間の結果には、PC が遅れたティック数を必ず添える。
- **温度**: Pi の CPU は M3 のロックステップで 85 °C に達して温度制限に入った。Hailo に移すと CPU は空くが、Hailo 自体の温度も見ておく。

---

## 9. 環境メモ

### x86-64 Linux 機（開発、DFC）

```bash
git clone https://github.com/southern-star/keisim.git && cd keisim && git switch raspi/pils   # PR #112 がマージ済みなら main
uv sync --extra cpu --extra pi
gh release download v0.13.0 -R southern-star/keisim -p "keipilot_mc.onnx" -D runs
uv run --with onnx scripts/onnx_drive_only.py runs/keipilot_mc.onnx runs/keipilot_mc_drive.onnx
```

- DFC は Developer Zone から入手する（登録が要る）。対応する OS、Python の版、メモリー、GPU の要件は、入手する版の文書で確かめる。
- KeiView で較正の画像を集めるなら、Node.js と `web/` の `npm install`、Chrome が要る（`docs/raspi.md` の手順）。KeiSim の描画だけなら要らない。

### Raspberry Pi 5

- SSH: 有線 `192.168.50.2`（PC 側の別名 `keipi`）、ユーザー `ai-hat`。sudo はパスワードが要るので、本人に打ってもらう。
- 再起動のあとは、有線の EEE を切り直す（`sudo ethtool --set-eee eth0 eee off`）。
- コードは `~/keisim`（git のクローンではない）。HEF と tail は `~/keisim/runs/` に置く。
- Hailo の確認: `hailortcli fw-control identify`、`hailortcli benchmark <hef>`。

---

## 10. 決まっていないこと（作業前に本人に確認）

1. **Linux 機**: x86-64 か、OS と版、GPU の有無。Pi と有線でつなぐか（閉ループの PC を Windows 機から替えるか）。
2. **DFC の版**: HailoRT 4.23 と組の版を Developer Zone で確かめる。Pi の HailoRT を上げる必要が出たら、`ai-hat-drive` への影響を本人に確認する。
3. **Pi の Python 環境**: 5 章のどちらにするか。
4. **PCIe のリンク速度**: Pi 5 の PCIe は既定で Gen 2。`/boot/firmware/config.txt` に `dtparam=pciex1_gen=3` を足すと Gen 3 になる（sudo と再起動が要り、Pi の設定を変えるので本人が決める）。H2 の結果を見てからでよい。
5. **`ai-hat-drive` との共用**: H6 をやるか、本番で同時に動かす必要があるか。
6. **H3 の基準**: 仮の基準のままでよいか。
7. **ブランチ**: `raspi/pils` で続けるか、`raspi/hailo` を切るか。

---

## 11. 報告の形

- `PROGRESS.md`: 段階ごとに、やったこと、数値、設計図と違えたところ、走らせていないもの。これまでの書き方に合わせる。
- `docs/raspi.md`: 「Hailo-8L」の節。手順（Linux 機、Pi のコマンド）、H1〜H5 の表、分かったこと。
- 数値には、測った条件（モデルのファイルと sha256、HEF の作り方、スレッド数、リグ、ルート、回数、描画）を必ず添える。見込みと実測は分けて書く。
