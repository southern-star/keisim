# 2 台で 1 周を回すための補助スクリプト

Mac mini（KeiSim 描画の収集と閉ループ評価、MPS）と RTX 3060 機（学習と KeiView の収集・評価）で KeiPilot Mc の 1 周を分けて回すためのものです。
最初の試しの周が [`docs/multicam/rounds/round16p.sh`](../../docs/multicam/rounds/round16p.sh)（Mac 側）と [`round16p_gpu.sh`](../../docs/multicam/rounds/round16p_gpu.sh)（3060 機側）です。

| ファイル | 動かす機械 | 中身 |
|---|---|---|
| `twopc.sh` | Mac（3060 機側のスクリプトも `stage` と `mark_run` に使う） | `source` して使う関数。下の表 |
| `gpu_run.sh` | 3060 機 | GPU の仕事を 1 本ずつ流すラッパー。ロック `/tmp/keisim-gpu.lock` を取り、GPU のメモリーの使用が 6000 MiB 未満になるまで待ってから走らせ、GPU のメモリー不足で落ちたら空くのを待って最大 6 回まで走らせ直す |
| `town_check.py` | Mac | OSM の箱から作った町の一方通行の本数と長さ、そのうち KeiSim が外側線を描かない道の長さ。学習用の箱を決める前の確認 |
| `times_report.py` | どちらでも | `stage` が書いた時間の表から、段階ごとの時間と、基準線を除いた 1 周の時間を出す |

## `twopc.sh` の関数

| 関数 | すること |
|---|---|
| `rsh 'コマンド'` | 3060 機のリポジトリでコマンドを実行（`ssh kei3060`、`bash -l` で `uv` の PATH を通す） |
| `same_code` | 両機が同じコミットで、追跡しているファイルに変更がないことを確かめる |
| `push_set data/組` | 完成した組（`.done` がある）を 3060 機へ送る。`.done` は最後に送る。3060 機の側は消さない |
| `pull_run runs/版` | 3060 機の学習結果を取ってきて、`DONE`（`last.pt` の sha256）で確かめる。まだなら 2 を返す |
| `mark_run runs/版` | 学習した機械で `DONE` を書く（`train.py` が 0 で終わったあと） |
| `remote_bg 名前 'コマンド'` | 3060 機でコマンドを ssh から切り離して走らせる（Mac が眠っても続く）。ログ `logs/twopc/名前.log`、終了コード `logs/twopc/名前.status`。走っている間は二重に起こさない |
| `remote_wait 名前` | `remote_bg` の仕事が終わるのを待ち、その終了コードを返す |
| `wait_remote_file パス [名前]` | 3060 機にファイルができるまで待つ。名前を付けると、その仕事がファイルを作らずに終わったら諦める |
| `stage 段階 コマンド...` | コマンドを走らせ、実時間を `runs/twopc/times.tsv` に足す（周・機械・段階・開始・終了・秒・終了コード） |

環境変数: `KEI_REMOTE`（既定 `kei3060`。`local` にすると、`KEI_REMOTE_DIR` の絶対パスのディレクトリを 3060 機の代わりにする。試験用）、`KEI_REMOTE_DIR`（既定 `keisim`）、`KEI_TIMES`、`KEI_ROUND`（既定 `r16p`）、`KEI_POLL`（待つときの間隔、既定 60 秒）。

## 準備（1 回だけ）

1. Mac の `~/.ssh/config` に 3060 機を `kei3060` として書き、`ssh kei3060 true` がパスワードなしで通るようにする。
2. 両機を同じコミットにそろえる（`git pull`）。スクリプトはコミットが違うと止まります。
3. Mac に `runs/keipilot_mc.pt`（v0.13.0 = mc16）があり、3060 機の `runs/keipilot_mc16/last.pt`（なければ `runs/keipilot_mc.pt`）と sha256 が同じこと。違うとスクリプトが止まります。
4. 3060 機でほかの GPU の仕事（Alpamayo2Edge など）も、できれば `flock /tmp/keisim-gpu.lock コマンド` で走らせる。

## 試しの周 16p の流れ

Mac で `bash docs/multicam/rounds/round16p.sh 2>&1 | tee logs/round16p.log` を走らせるだけです。止まったら同じコマンドで走らせ直すと、できているところは飛ばします。

1. 確認: コミット、mc16 の重み、学習用の箱（`osm_tky_w`、西大井の西隣）に一方通行が `MIN_KM`（既定 0.7 km。西大井は 1.41 km）以上あるか。初回は OSM を取りに行くので Wi-Fi が要ります。通ったら OSM のキャッシュを 3060 機にも送り、3060 機で `round16p_gpu.sh` を起こします。
2. Mac で KeiSim 描画の収集（エキスパート 1 万、mc16 の DAgger 1.5 万フレーム）→ 3060 機へ送る。同時に 3060 機は同じ箱で KeiView 描画の収集（エキスパート `KV_EXPERT` = 5000、mc16 の DAgger `KV_DAGGER` = 1 万。0 で省く）。両方そろったらすぐ mc17p を学習します（15 回目と同じ設定、4 × 20 万サンプル、新しい組は重み 2）。

KeiView の組を足しているのは、KeiSim が西大井のような町の一方通行にも外側線を描く（`town_check.py` で西大井の一方通行 25 本はすべて線あり）のに対し、KeiView は描かないためです。白線のない一方通行での左寄りに効くのは KeiView の組のほうかもしれません。
3. その間に Mac で基準線: mc16 を 15 回目の KeiSim の全スイート、西大井 60 ルート、左寄り（`DRIFT_CMD`）で測る。1 回だけです。
4. 学習が終わったら重みを取り、mc17p を同じスイートで測る。3060 機は mc17p の KeiView の全スイートとカーブのコース、続けて mc16 の KeiView（`--start_hold` つき、1 回だけ）を測ります。
5. 3060 機の分が終わるのを待ち、時間の表を合わせて `runs/twopc/times_r16p.txt` に出します。Mac の評価結果 `runs/eval/mac/` は 3060 機にも送ります。

左寄りの計測は、GPU PC のセッションのスクリプトが main に入ったら `DRIFT_CMD` で渡します。重みのパスが `CKPT`、書き出す JSON が `OUT` という環境変数で渡ります。未設定なら飛ばします。

Mac の結果（`runs/eval/mac/`、MPS の fp32）と 3060 機の結果（CUDA の bf16）は混ぜて比べません。KeiSim のスイートは Mac どうし、KeiView のスイートは 3060 機どうしで mc16 と mc17p を比べます。
