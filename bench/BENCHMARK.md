# KeiSim / KeiPilot ベンチマーク

同じ手順・同じ条件で、別のマシン（Mac mini M6、RTX 3060 機など）の速さとメモリを並べて比べるためのものです。
測り方はすべて `bench/run_all.sh` に書いてあり、結果は `bench/results/<マシン名>/` に置きます。

## 測り方（どのマシンでも同じ手順）

```bash
bash setup.sh                       # uv の環境。nvidia-smi があれば CUDA 版の torch、なければ CPU 版（macOS の CPU 版は MPS も使えます）
SCALE=1 bash bench/run_all.sh rtx3060   # 結果は bench/results/rtx3060/。SCALE=1 は 8 章の試験も行う（4 万フレームを集めます）
python3 bench/summarize.py bench/results/macmini-m6 bench/results/rtx3060   # 2 台を並べた表
```

* 重み（KeiPilot Mc v0.13.0, `runs/keipilot_mc.pt`）がなければ、`run_all.sh` が Release からダウンロードします。
* ほかの重い処理を止めた、静かなマシンで実行してください。メモリはシステム全体の増加量で測ります。
* `WORKERS`（データ収集と評価のプロセス数）の既定は 10 です。比べるときは、どのマシンでもこの値にそろえてください。
* `SKIP_CPU_EVAL=1` で、時間のかかる CPU での評価を省けます。
* 「アクセラレータ」は、CUDA があれば CUDA、なければ MPS です（`bench/common.py: accel()`）。
* 各段階のコマンド、ログ、生の JSON は `bench/results/<マシン名>/` に残ります。表は `summary.md` です。測ったコミットは `commit.txt`、ライブラリの版は `packages.txt` にあります。

共通の条件は次のとおりです。

* **モデル**：KeiPilot Mc v0.13.0（15.1M パラメータ、カメラ 2 台：180° 円筒の広角＋50° の狭角、各 320×160。速度・停止距離の入力と 5 クラスの信号ヘッドつき）。
* **時間**：`time.perf_counter()` で測ります。GPU の処理は、計測区間の最後にデバイスを同期（`torch.cuda.synchronize()` / `torch.mps.synchronize()`）してから時刻を取ります。

### 1. シミュレータの速さ（`bench/sim_speed.py`）

| 値 | 条件 |
|---|---|
| 町の生成 / テクスチャ＋メッシュ | town 1000、1 回 |
| 描画なし（実時間の何倍） | 1 プロセス、town 1000 ep 1、エキスパートが運転。物理＋交通＋エキスパートの 600 制御ステップ。**3 回の中央値** |
| RGB カメラ（実時間の何倍） | 既定の前方カメラ 1 台、RGB のみ、320×160（SSAA ×2）、300 ステップ。3 回の中央値 |
| RGB＋セマンティックラベル | 同上で、ラベル画像も描画。300 ステップ、3 回の中央値 |

1 制御ステップは模擬時間で 0.1 秒なので、ステップ/秒 ÷ 10 が「実時間の何倍」です。手順は `scripts/bench_speed.py` と同じで、`runs/eval/speed.json` は上書きしません。

### 2. 推論（`bench/bench_infer.py`）

CPU とアクセラレータの両方で測ります。

| 値 | 条件 |
|---|---|
| `agent.plan` bs1 | `KeiPilotAgent.plan()` に、実際の観測（town 1000 ep 1、モデルのカメラ 2 台）を 1 回渡す時間です。閉ループでの 1 ステップにあたり、BGR→テンソル、モデル、デコード、CPU へのコピーを含みます。精度はエージェントの既定どおりで、**CUDA は bf16 autocast、MPS と CPU は fp32** です。ウォームアップ 10 回のあと、**100 回の中央値** |
| forward bsB（B＝1, 8, 32） | モデルの forward だけです（`torch.no_grad`、セグメンテーションヘッドなし、ランダムな uint8 画像）。fp32 と、アクセラレータでは bf16 autocast も測ります。ウォームアップ 5 回のあと、bs1 は 100 回、bs8 と bs32 は 30 回の中央値。frames/s ＝ B ÷ 中央値 |

### 3. 学習 1 ステップ・計算だけ（`bench/bench_train_step.py`、アクセラレータのみ）

* モデルは学習モード、channels_last です。データは合成バッチ（ランダムな uint8 画像をカメラ 2 台分、160×320）で、**bs 32**、DataLoader は使いません。
* 1 ステップは、forward（セグメンテーションヘッドあり）、全出力の平均を足した損失、backward、AdamW の step です。
* fp32、bf16 autocast、fp16 autocast（GradScaler なし。速さを見るためだけ）で測ります。
* ウォームアップ 3 回のあと、**10 ステップの中央値**です。
* 損失は `train.py` の本物の損失とは違います。データ読み込みを除いた、純粋な計算の速さを見るためのものです。

### 4. データ収集（`scripts/collect.py`）

* `--mode expert --rig wide_narrow --frames 4000 --workers 10 --town_lo 0 --town_hi 40 --seed 1` で、カメラ 2 台分を JPEG で保存します。
* **3 回の中央値**で、時間はプロセスの起動から終了まで（`uv run` の起動を含む）です。
* 1 回目のデータ（約 90 MB）を、次の学習に使います。

### 5. 学習（`scripts/train.py` そのまま。`bench/run_script.py` で時間を記録）

* 4 章のデータ 4000 フレーム、`--bs 32 --workers 6 --max_iters 60 --epochs 1 --speed_input --mem_input --aux_weight 0.5 --tl_visible --init runs/keipilot_mc.pt` です。
* 1 反復の時間は、optimizer の step ごとに（デバイスを同期してから）記録した時刻の間隔です。データ読み込みを含み、検証は含みません。最初の 10 反復を除いた、**残り 49 間隔の中央値**です。
* 精度は `train.py` のままで、**CUDA は bf16 autocast、MPS と CPU は fp32** です。MPS では、bf16（`KEI_AMP=bf16`、`run_script.py` が autocast を MPS に向けます）も測ります。
* 検証損失（val loss）は、60 反復後の検証データでの値です。精度の違いで学習がおかしくなっていないかの目安です。

### 6. 閉ループ評価（`scripts/evaluate.py`、`bench/run_script.py` 経由）

* `--agent model --rig wide_narrow --suite test --start_hold --workers 10` で、`OMP_NUM_THREADS=1`（ワーカーごとに torch のスレッドを 1 本）にします。
* test スイートは、学習に使っていない町 1000〜1004 の 20 ルート × 600 m です。
* エージェントは、アクセラレータ（`KEI_DEVICE`）と CPU の 2 通りで走らせます。各ワーカーが自分のモデルを持ちます。
* 時間は `evaluate.py` 自身が測る、スイート全体の時間で、**1 回**です。「模擬時間の何倍」は、20 ルートの模擬時間の合計を全体の時間で割った値です。
* 完走数と DS（Driving Score）は、結果が CPU とアクセラレータで（精度が違っても）変わらないかの確認です。

### 7. ピークメモリ（`bench/memwatch.py`）

各段階のコマンドを `memwatch.py` の下で動かし、0.5 秒ごとに記録します。値は、開始直前からの増加量のピークです。

| 値 | macOS | Linux |
|---|---|---|
| sys（実際に使った量） | vm_stat の active＋wired＋圧縮。MPS のバッファ（ユニファイドメモリ）も含む | MemTotal − MemAvailable |
| anon（ファイルキャッシュを除く） | 匿名＋wired＋圧縮 | AnonPages＋Shmem |
| GPU | —（sys に含まれる） | nvidia-smi の memory.used（GPU 0） |

プロセスの RSS 合計も記録していますが、共有ページを重複して数え、MPS のバッファは数えないので、表には載せていません。

### 8. 学習メモリとデータ量（`SCALE=1` のとき）

* 4000 フレームと 40000 フレーム（`--seed 7`、town 0〜200、約 0.9 GB）で、`--mmap` のありとなしを比べます。
* 本番に近い **bs 48、ローダ 8 本、40 反復** です。
* `bench/dataset_bytes.py` で、メインプロセスが持つ配列と、DataLoader のワーカーに渡るコピーの 1 フレームあたりの大きさも測ります。

### 比べるときの注意

* **精度がマシンによって違います。** `keipilot/agent.py` と `train.py` は、CUDA では bf16 autocast を使い、MPS と CPU では fp32 で動きます（autocast が `"cuda"` に固定されているため）。表の値は、各マシンでふだんどおりに動かしたときの速さです。精度をそろえて比べたいときは、Mac の `mps_bf16` の行（学習）と、forward の bf16 の行（推論）を使ってください。
* **macOS では DataLoader のワーカーを spawn で起動します**（Linux は fork）。spawn ではデータセットがワーカーごとに pickle してコピーされるので、`--mmap` なしの学習メモリは、Linux よりずっと大きくなります（8 章）。
* RTX 3060 の VRAM は 12 GB なので、GPU メモリが足りない場合があります（Mac はメインメモリを共有します）。

## 結果：Mac mini（Apple M6, 2026-12-07）

| 項目 | 値 |
|---|---|
| マシン | Mac mini, Apple M6, 12 コア, 32 GB, macOS 27.2.1 |
| ソフトウェア | Python 3.12, torch 2.14.0（MPS）, opencv 5.0.0, numpy 2.5.3（全体は `results/macmini-m6/packages.txt`） |
| コミット | `results/macmini-m6/commit.txt` |
| 実行 | `SCALE=1 bash bench/run_all.sh macmini-m6`（36 分） |

すべての値は [results/macmini-m6/summary.md](results/macmini-m6/summary.md) にあります。主なものは次のとおりです。

**1. シミュレータ（1 プロセス、3 回の中央値）**

| | |
|---|---|
| 町の生成 / テクスチャ＋メッシュ | 0.04 s / 0.39 s |
| 描画なし | 921 steps/s ＝ **実時間の 92.1 倍** |
| RGB カメラ 1 台 | 349 steps/s ＝ **34.9 倍** |
| RGB＋ラベル | 328 steps/s |

**2. 推論（中央値）**

| | CPU | MPS fp32 | MPS bf16 |
|---|---|---|---|
| `agent.plan` bs1（閉ループの 1 ステップ） | 11.9 ms | **8.2 ms** | — |
| forward bs1 | 79 fps | 180 fps | 169 fps |
| forward bs8 | 26 fps | 359 fps | 412 fps |
| forward bs32 | 28 fps | 397 fps | **479 fps** |

**3〜5. 収集と学習**

| | 値 |
|---|---|
| 学習 1 ステップ・計算だけ（MPS, bs 32） | fp32 880 ms / bf16 829 ms / fp16 902 ms |
| データ収集 4000 フレーム（10 ワーカー、3 回の中央値） | 13.7 s（293 フレーム/秒） |
| `train.py` MPS fp32（bs 32、49 間隔の中央値） | 0.926 s/反復（34.6 サンプル/秒）、val loss 0.454 |
| `train.py` MPS bf16 | 0.868 s/反復（36.9 サンプル/秒）、val loss 0.458 |
| `train.py` CPU | 2.866 s/反復（11.2 サンプル/秒）、val loss 0.468 |

`train.py` の MPS（0.93 s）は計算だけの値（0.88 s）に近いので、データ読み込みではなく計算が律速です。bf16 で速くなるのは約 6 % だけです。

**6. 閉ループ評価（test 20 ルート、10 ワーカー、1 回）**

| エージェント | 時間 | 模擬時間に対して | 完走 / DS |
|---|---|---|---|
| MPS | **185 s** | **19.9 倍** | 20/20 / 1.000 |
| CPU | 327 s | 11.2 倍 | 20/20 / 1.000 |

**7. ピークメモリ（GB、開始前からの増加。sys / anon）**

| 処理 | sys / anon |
|---|---|
| シミュレータ | 0.4 / 0.4 |
| データ収集（10 ワーカー） | 2.2 / 2.9 |
| 推論ベンチ | 3.3 / 3.2 |
| 評価 CPU / MPS（10 ワーカー） | 3.7 / 5.5、6.4 / 8.3 |
| 学習 CPU / MPS fp32 / MPS bf16（bs 32、ローダ 6＋検証 4） | 5.9 / 9.6、**12.4 / 15.0**、11.6 / 14.6 |

計測時は、ほかのプログラムがすでに約 7 GB を使っていました。

**8. 学習メモリとデータ量（MPS、bs 48、ローダ 8 本。sys / anon）**

| データ | `--mmap` なし | `--mmap` あり |
|---|---|---|
| 4000 フレーム（90 MB） | 12.5 / 16.5 | 11.1 / 13.3 |
| 40000 フレーム（916 MB） | **18.2 / 19.1** | 12.5 / 14.7 |

| 1 フレームあたり | メインプロセス | ワーカー 1 本に渡るコピー |
|---|---|---|
| `--mmap` なし | 23.5 KB | 23.5 KB |
| `--mmap` あり | 0.20 KB | 0.21 KB |

* `--mmap` なしでは、データが 0.8 GB 増えるとメモリが約 6 GB 増えます。spawn で、ワーカー（学習 8 本＋検証 4 本）ごとにデータがコピーされるためです。
* 本番規模（13 回目：28.8 GB、116 万フレーム）の見積もりは次のとおりです。
  * `--mmap` なし：28.8 GB ×（メイン 1＋ワーカー 12）で、300 GB を超えます。macOS ではまったく動きません。
  * `--mmap` あり：約 12 GB（モデル、MPS、ワーカー）＋ 0.2 KB × 116 万 × 13 プロセス（約 3 GB）で、**約 15 GB** です。画像は SSD から読み、ファイルキャッシュは OS が必要に応じて解放します。32 GB の Mac mini で動く見込みです（ただし実測はしていません）。
* 本番の学習では `--mmap` を必ず付けてください（round 12 以降のスクリプトは付けています）。

**テスト**

`uv run pytest` は 194 成功 / 2 失敗 / 10 スキップでした。失敗の 2 件（`test_export_walk`, `test_bundled_sapporo_export_unchanged`）は、書き出した町の JSON が同梱の参照ファイルと完全一致するかを見るテストです。1400 区画のうち 1 つの座標が 0.01 m 丸めで違うだけ（528.73 対 528.72）で、Apple Silicon と x86 の浮動小数点の差と見られます。決定論的リプレイは True です。

## 結果：RTX 3060 機

（未計測。`SCALE=1 bash bench/run_all.sh rtx3060` の結果をここに追記し、`python3 bench/summarize.py bench/results/macmini-m6 bench/results/rtx3060` の表を貼ってください。）

## ファイル

| ファイル | 内容 |
|---|---|
| `run_all.sh` | 全段階を同じ条件で実行する |
| `sim_speed.py` | 1. シミュレータ |
| `bench_infer.py` | 2. 推論 |
| `bench_train_step.py` | 3. 学習 1 ステップ（計算だけ） |
| `run_script.py` | `train.py` / `evaluate.py` をそのまま実行するラッパー。エージェントのデバイス（`KEI_DEVICE`）、MPS の bf16（`KEI_AMP`）、optimizer step の時刻の記録（`KEI_STEP_TIMES`） |
| `memwatch.py` | 7. ピークメモリ（macOS / Linux、NVIDIA の GPU メモリ） |
| `dataset_bytes.py` | 8. 1 フレームあたりのバイト数 |
| `summarize.py` | 結果の表（複数のマシンを並べられる） |
| `common.py` | 共通の処理（アクセラレータの判定、同期、マシン情報） |
