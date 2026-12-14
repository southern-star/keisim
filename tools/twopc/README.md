# 2 台で 1 周を回すための補助スクリプト

Mac mini（KeiSim 描画の収集と閉ループ評価、MPS）と RTX 3060 機（学習と KeiView の評価）で KeiPilot Mc の 1 周を分けて回すためのものです。
最初の試しの周が [`docs/multicam/rounds/round16p.sh`](../../docs/multicam/rounds/round16p.sh)（Mac 側）と [`round16p_gpu.sh`](../../docs/multicam/rounds/round16p_gpu.sh)（3060 機側）です。

| ファイル | 動かす機械 | 中身 |
|---|---|---|
| `twopc.sh` | Mac（3060 機側のスクリプトも `stage` と `mark_run` に使う） | `source` して使う関数。下の表 |
| `gpu_run.sh` | 3060 機 | GPU の仕事を 1 本ずつ流すラッパー。ロック `/tmp/keisim-gpu.lock` を取り、GPU のメモリーの使用が 6000 MiB 未満になるまで待ってから走らせ、GPU のメモリー不足で落ちたら空くのを待って最大 6 回まで走らせ直す |
| `town_check.py` | Mac | OSM の箱から作った町の一方通行の本数と長さ、そのうち KeiSim が外側線を描かない道の長さ（`--res_edge none` で生活道路の外側線を消したとき）。学習用の箱を決める前の確認 |
| `times_report.py` | どちらでも | `stage` が書いた時間の表から、段階ごとの時間と、基準線を除いた 1 周の時間を出す |
| `compare.py` | どちらでも | 2 つの版の `evaluate.py` の結果をスイートごとに並べ、成功数とその差を出す（機械ごとのディレクトリの組で別の表。カーブのコースは `--curve`） |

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
3. 3060 機に mc16 の学習時の重み `runs/keipilot_mc16/last.pt` があること（1.08 m を測った重み）。Mac にはスクリプトがこれをコピーし、sha256 を確かめます。リリースの `runs/keipilot_mc.pt` は半精度に書き出したもので、中身が違うので使いません。
4. PR #110（`tools/lat_offset.py`、横ずれの計測）が main に入っていること。ないとスクリプトが止まります。
5. 3060 機でほかの GPU の仕事（Alpamayo2Edge など）も、できれば `flock /tmp/keisim-gpu.lock コマンド` で走らせる。
6. 3060 機のリポジトリが `~/keisim` でなければ、Mac で `KEI_REMOTE_DIR` にその場所を入れる（ホームからの相対パスか絶対パス。例: `KEI_REMOTE_DIR=workspace/keisim bash docs/multicam/rounds/round16p.sh`）。
7. 3060 機で、ssh から入った対話でないシェルに `node` が見えること（KeiView の評価が使います）。Mac から `ssh kei3060 'bash -lc "command -v node"'` で確かめます。nvm で入れた node は `~/.bashrc` でしかパスが通らず、このシェルからは見えません。`~/.local/bin` のような、ログインシェルのパスにある場所にリンクを置きます（`ln -s "$(command -v node)" ~/.local/bin/node`）。`round16p_gpu.sh` は、見えなければ最初に止まります。

## 試しの周 16p の流れ

Mac で `bash docs/multicam/rounds/round16p.sh 2>&1 | tee logs/round16p.log` を走らせるだけです。止まったら同じコマンドで走らせ直すと、できているところは飛ばします。

1. 確認: コミット、mc16 の重み（3060 機からコピー）、学習用の箱（`osm_tky_w`、西大井の西隣）に、生活道路の外側線を消したとき（`--res_edge none`）線のない一方通行が `MIN_KM`（既定 0.5 km。西大井は 18 本 1.03 km）以上あるか。初回は OSM を取りに行くので Wi-Fi が要ります。通ったら OSM のキャッシュを 3060 機にも送り、3060 機で `round16p_gpu.sh` を起こします。
2. Mac で KeiSim 描画の収集 → 3060 機へ送る。生活道路の外側線を消した町（`collect.py --res_edge none`）でエキスパート 1 万と mc16 の DAgger 1.5 万フレーム、町のままで mc16 の DAgger 1 万フレームです。3 組そろったらすぐ 3060 機が mc17p を学習します（15 回目と同じ設定、4 × 20 万サンプル、新しい組は重み 2）。

題材は、西大井で生活道路の外側線を消すと mc16 が線のない一方通行を対面通行の左半分のように走り、車線の中心から左へ 1.08 m 寄ること（KeiSim、60 ルート、12-07。線ありでは +0.13 m、一方通行の街路は +0.31 m）。Mc の学習データには一方通行がそもそもありません。線を消した組で左寄りを直し、町のままの組で線のある道を崩さないようにします。

KeiView の組（3060 機、`KV_EXPERT`・`KV_DAGGER`）は既定で 0（作らない）です。直したい左寄りは KeiSim のもので、KeiView の収集は 3060 機で学習の前に並ぶので周が延び、2 つの描画の新しい組を混ぜるとどちらが効いたのか分からなくなるためです。KeiView での左寄り（Hills の坂）は別の周で扱います。
3. その間に Mac で基準線: mc16 を 15 回目の KeiSim の全スイートと、西大井 60 ルートの横ずれ（`tools/lat_offset.py`、町のままと外側線なしの 2 通り、`runs/eval/mac/lat/`）で測る。1 回だけです。
4. 学習が終わったら重みを取り、mc17p を同じスイートと横ずれで測る。3060 機は mc17p の KeiView の全スイートとカーブのコース、続けて mc16 の KeiView（`--start_hold` つき、1 回だけ）を測ります。
5. 3060 機の分が終わるのを待ち、時間の表を合わせて `runs/twopc/times_r16p.txt` に、mc16 と mc17p の横ずれを並べて `runs/twopc/lat_r16p.txt` に出します。Mac の評価結果 `runs/eval/mac/` は 3060 機にも送ります。

Mac の結果（`runs/eval/mac/`、MPS の fp32）と 3060 機の結果（CUDA の bf16）は混ぜて比べません。KeiSim のスイートは Mac どうし、KeiView のスイートは 3060 機どうしで mc16 と mc17p を比べます。

## 17 回目の流れ（`round17.sh`、`round17_gpu.sh`）

Mac で `bash docs/multicam/rounds/round17.sh 2>&1 | tee logs/round17.log` を走らせます。16p と同じく、止まったら同じコマンドで続きから走ります。題材は路上駐車と大きな交差点、mc17p → mc18p です。

1. 確認: 両機が同じコミットか、Mac に `node` があるか（KeiView を 1 スイート走らせます）、mc17p の重みが両機で同じか。通ったら 3060 機で `round17_gpu.sh` を起こします。
2. Mac で KeiSim の組を集めて 3060 機へ送ります。3060 機はその間に KeiView の mc17p の DAgger を 2 組（駐車と大きな交差点、5000 フレームずつ。`KV_PK`・`KV_BJ` で変えられ、0 で作りません）集め、全部そろったら mc18p を学習します（16p と同じ設定、新しい組は重み 2）。KeiView の収集の時間はまだ測っていないので、そのぶん周が延びます。
3. 学習を待つ間に、Mac で mc17p の KeiView の long3c を測ります（ない場合だけ。12-11 に Mac で測った結果を `runs/eval/mac/keipilot_mc17p_hold_red_start_yh_4_1_3.5_4_0.5_0.5_10_long3c_keiview.json` に置いておくと、この約 1 時間を省けます）。
4. mc18p を Mac で 16p と同じ KeiSim の全スイート、西大井の横ずれ、続けて KeiView の long3c（KeiSim と同時に走らせると両方 1.7 倍ほど遅くなったので、あとに順に）。3060 機は残りの KeiView のスイートとカーブのコースです。
5. 3060 機の分を待ち、時間の表 `runs/twopc/times_r17.txt`、mc17p と mc18p の比較 `runs/twopc/compare_r17.txt`（Mac の表と 3060 機の表は別）、横ずれ `runs/twopc/lat_r17.txt` を出します。

mc17p は 16p で測った結果をそのまま基準にします。16p のあと Raspberry Pi の PR（#111〜#113、#115）で `evaluate.py` のループが書き換わったので、3 の間に mc17p の parked を Mac でもう一度走らせ、16p と同じ結果かを `runs/twopc/same_r17.txt` に書きます（違っても止めません）。比べるのは同じ機械の結果どうしで、KeiView の long3c は Mac どうしです。
