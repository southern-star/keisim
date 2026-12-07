# GPU のある PC での測定 (ナビゲーション P4)

ナビゲーションの P4 ([../learned_map.md](../learned_map.md)) のうち、GPU と KeiView が要る測定のお願いです。
スクリプトは [p4c.sh](p4c.sh) です。5 つの段階に分けてあり、上から順に走らせます。

2026-12-04〜07 に、段階 0〜4 を走らせました。結果は [../learned_map.md](../learned_map.md) の 10〜12 章にあります。

- 段階 1 は、KeiView が遅いので、KeiView の正解の 4 つの表だけにしました。nav の直した案内と覚えた地図、札幌と西大井の直した案内です。
- mc14d の走らせない表は、西大井の直した案内だけを、段階 4 で作りました。
- 段階 3 の mc14d の組は、広角カメラを切らずに走らせました (`WIDE_SEE` なし)。

| 段階 | コマンド | 中身 | 時間 (見積もり) |
|---|---|---|---|
| 0 | `p4c.sh smoke` | テストと、2 ルートずつの試し | 30 分くらい |
| 1 | `p4c.sh walk` | 走らせない表: 見えた地図を、KeiView の正解と mc14d から作る | 4〜8 時間 |
| 2 | `p4c.sh drive` | モデル (mc16) で走らせる表: KeiSim の描画で、地図の案内、直した案内、覚えた地図 | 11 時間くらい |
| 3 | `p4c.sh drive_kv` | モデルで走らせる表: KeiView で、カメラから作る見えた地図 | 8 時間くらい |
| 4 | `p4c.sh ground` | mc14d の見えた地図の 2 つの直しを試す (12-05 に足したもの) | 3 時間くらい |

いちばん大事なのは 1 です。時間が足りないときは、1 だけ、または 1 と 2 で止めてかまいません。

## 1. 何を知りたいか

P4c (12 章) は、見えた地図 (車のまわりの地面の格子) を、リグのカメラから作ります。
GPU のない PC では、KeiSim の描画の正解の種類 (深度なし、地面は平ら) からしか作れませんでした。
その結果は、オラクル (町の正解の地面) とほとんど同じでした。ずれの推定の誤差が 0.1〜0.2 m 大きく、遠くの脇の道が薄く見えるだけです。

ここで知りたいのは、次の 3 つです。

- **KeiView の深度と、モデルの間違いが、どれだけ効くか** (段階 1)。KeiView の正解の種類と深度 (`truth`) と、ReconView の mc14d の種類と深度 (`model`) から作ります。モデルでは、木の影が道路に見える、車の下の道路が見えない、などが起きるはずです (13 章)。
- **直した案内と覚えた地図で、モデルが本当によく走るか** (段階 2)。P4a (10 章) と P4b (11 章) の表は、走らせずに、案内の目標点とコマンドの正しさだけを測っています。
- **ほかの車に隠れることが、どれだけ効くか** (段階 3)。段階 1 には、ほかの車がいません。

## 2. 準備

### コード

いまの main で走らせてください。PR #90 (格子のマスの読み方を直したもの) が入っている必要があります。入っていないと、段階 1 の表が、もう測ってある表 (オラクルと KeiSim の種類) と比べられません。

```bash
git fetch origin
git switch main
git pull
grep -q "def cell_of" keisim/localmap.py && echo ok
```

最後の行で `ok` と出れば、#90 が入っています (スクリプトも最初に確かめます)。

### 要るもの

- KeiView: `web/` で `npm install` 済みで、GPU で描ける Chrome。
- `runs/keipilot_mc14d/last.pt`: ReconView S2 ([../recon/s2.sh](../recon/s2.sh)) の、深度のヘッドつきの mc14。
- `runs/keipilot_mc16/last.pt`: 走らせるモデル (v0.13.0)。別のモデルは `MODEL=runs/keipilot_xxx/last.pt` で選べます。ルートの入力のあるモデル (nav2 や、のちの回のもの) なら、目的地で止める形 (`--stop_at_goal`) で走らせます (スクリプトが自動で決めます)。

### 走らせるとき

- **学習の回 (mc17 など) が走っていないときに**走らせてください。同じチェックアウトを使うので、ブランチを変えると、走っている回のコードも変わります。
- **KeiView と KeiSim の評価を同時に走らせないでください。** 12-01 に、メモリーが足りずに止められました (31 GB のうち 29 GB)。この 5 つの段階も、1 つずつ走らせます。
- メモリーが足りないときは、ワーカーを減らします: `WORKERS=4` (段階 1、2。既定は 6)、`KV_WORKERS=2` (段階 3。既定は 3)。減らしたら、報告に書いてください。
- 途中で止まっても、走らせ直せば、できている表 (段階 1) と条件 (段階 2、3 は条件ごとの JSON) は飛ばします。段階 1 の表は、1 つの表がすべて終わったときに書かれるので、途中の表は最初からになります。
- ログは `logs/` (git に入りません) に残してください。1 つずつ、前の段階が終わってから走らせます。

```bash
mkdir -p logs
bash docs/learned_map/p4c.sh smoke 2>&1 | tee -a logs/p4c_smoke.log
bash docs/learned_map/p4c.sh walk 2>&1 | tee -a logs/p4c_walk.log
bash docs/learned_map/p4c.sh drive 2>&1 | tee -a logs/p4c_drive.log
bash docs/learned_map/p4c.sh drive_kv 2>&1 | tee -a logs/p4c_drive_kv.log
bash docs/learned_map/p4c.sh ground 2>&1 | tee -a logs/p4c_ground.log
```

それぞれ、最後に `P4C_SMOKE_DONE`、`P4C_WALK_DONE`、`P4C_DRIVE_DONE`、`P4C_DRIVE_KV_DONE`、`P4C_GROUND_DONE` と出れば終わりです。出ずに止まったら、エラーで止まっています (`tee` を通すと終了コードは見えません)。

## 3. 段階ごとに

### 0. smoke

- `tests/test_camera_map.py`、`tests/test_depth.py`、`tests/test_fusion.py` を走らせます。GPU のない PC でスキップした 3 本 (KeiView か mc14 が要るもの) も、ここでは走るはずです (onnx と onnxruntime が入っていなければ、ONNX の 1 本はスキップのままでかまいません)。
- 西大井の 2 ルート (誤差のない地図と drop20) を、走らせずに、KeiView の正解と mc14d の見えた地図で測ります (`runs/p4c_smoke/walk_*`)。
- mc16 で、西大井の 2 ルートを、直した案内で走らせます。KeiSim の描画でオラクルの見えた地図と、KeiView で mc14d の見えた地図です (`runs/p4c_smoke/drive`)。最後まで走れば十分です (着いたかどうかは問いません)。

最後に表が出ます。KeiView の正解 (`walk_truthkv`) は、GPU のない PC で KeiSim の種類から作ったもの (下の「KeiSim の種類」) に近くなるはずです。

| 条件 | 見えた地図 | 目標点のずれ (tp m) | ずれの推定の誤差 (offset m) | 見つけた交差点 (junctions found) |
|---|---|---|---|---|
| map | オラクル | 1.4 | 0.12 | 0 |
| map | KeiSim の種類 | 1.4 | 0.33 | 0 |
| drop20 | オラクル | 1.6 | 0.13 | 2 |
| drop20 | KeiSim の種類 | 1.7 | 0.35 | 2 |

**次のときは、段階 1 に進まずに知らせてください。** 種類か深度の読み方がおかしい見込みが大きいです。

- KeiView の正解で、offset が 1 m 以上、tp が 3 m 以上、または誤差のない地図 (map) で交差点を見つけた。
- mc14d で、offset が 2 m 以上か、tp が 5 m 以上。mc14d には比べるものがないので、数字をそのまま報告してください。
  - そのときは、`tools/ground_check.py` で、mc14d の種類と深度を KeiView の正解と比べてください (1 つのルートで数分)。距離ごとに、正解の道路をモデルが何と言ったか、深度の誤差、格子のずれが出ます。同じルートを、オラクル、正解、モデルの見えた地図で走らせずに測り、50 m ごとの案内の誤差 (tp、pts、goal、offset) と、見つけたものも出ます。

    ```bash
    uv run tools/ground_check.py --osm_town osm_nishioi --episode 100 --out runs/p4c_smoke/ground_check_nishioi_100
    uv run tools/ground_check.py --town 1010 --episode 9990 --out runs/p4c_smoke/ground_check_1010
    ```

    出た表 (端末に出るもの) と、`pose_*.png` (上: 画像、正解の種類、モデルの種類、正解の深度、モデルの深度。下: オラクル、正解、モデルの格子) を送ってください。
  - offset が外れるところを調べるときは、`--trace 120` で、ルートの最初の 120 m のキーフレームごとに、測ったずれ、その広がりと点数、正解のずれの近くの点数、地図の線の上の車の場所の誤差が出ます。`--out` があれば、ずれが初めて 3 m を超えたところ、その 1 つ前、いちばん外れたところの格子に、地図の道路を重ねた絵 (`trace_*m.png`、赤: 地図のまま、黄: 推定したずれで戻した地図) も出ます。`--wide_see 20` で、広角カメラのモデルの種類を 20 m までしか使わない見えた地図も、同じように測ります。
- テストが失敗した、またはどこかでエラーで止まった。

### 1. walk (走らせない表)

3 つの場所 (nav スイートの 20 本、札幌と西大井の 20 本ずつ) で、12 の表を作ります。

| | KeiView の正解 | mc14d |
|---|---|---|
| 直した案内 (P4a) | `walk_<場所>_lmtruthkv` | `walk_<場所>_lmmodel` |
| 覚えた地図 (P4b) | `walk_<場所>_memory_lmtruthkv` | `walk_<場所>_memory_lmmodel` |

(`<場所>` は `nav`、`osm_sapporo`、`osm_nishioi`。どれも `runs/eval/navmap/` の下。)

時間の見積もり: GPU のない PC (4 コア、3 ワーカー) で KeiSim の種類から作ったときは、12 の表のうちの半分 (KeiSim の種類の 6 つ) に 3.6 時間かかりました。6 ワーカーで、KeiView が 1 つのリグを 15 ms くらいで描ければ、全部で 4〜8 時間のはずです。表ごとにかかった時間が `saved ... (N s)` と出るので、報告に入れてください。

### 2. drive (KeiSim の描画で走らせる表)

mc16 で、地図の誤差のスイート (`scripts/navmap_suite.py`) を、nav スイートと西大井で走らせます。

- 案内は 3 つです。地図の案内 (P2。町の車線のルートの案内 `route` も比べるために)、オラクルの見えた地図で直した案内 (P4a)、それに覚えた地図を入れたもの (P4b)。
- 覚えた地図のために、最初に、ほかの車の走行で覚えたものを作ります (`runs/p4c_memory/`。git には入れません)。1 つの場所で数十分かかります。
- 地図の条件は、時間のために 10 から 6 に減らしてあります: map、shift5、shift10、drop20、oneway20、all (西大井は OSM の地図 `osm` も)。
- 出るもの: `runs/eval/navmap/mc16_nav`、`mc16_nav_fused`、`mc16_nav_fused_memory`、`mc16_osm_nishioi`、`mc16_osm_nishioi_fused`、`mc16_osm_nishioi_fused_memory` (それぞれ条件ごとの JSON と table.md)。

時間の見積もり: mc16 の long3c (20 本、1 本 2.4 km) は、6 ワーカーで 38 分でした。nav スイート (1.2 km) で 1 つの条件 20 分、西大井 (800 m) で 13 分くらいなので、全部で 11 時間くらいです。

### 3. drive_kv (KeiView で走らせる表)

mc16 を KeiView で、西大井で走らせます (`KV_TOWNS="nav osm_nishioi"` で nav スイートも。時間は 2 倍くらい)。

- 見えた地図は 4 つです。地図の案内 (比べるため)、オラクル、KeiView の正解、mc14d。
- ここには、ほかの車がいます。カメラの見えた地図では、ほかの車が道路を隠します (オラクルでは隠しません)。
- 地図の条件は map、shift10、drop20、osm です。
- 出るもの: `runs/eval/navmap/mc16kv_osm_nishioi`、`mc16kv_osm_nishioi_fused`、`mc16kv_osm_nishioi_fused_lmtruth`、`mc16kv_osm_nishioi_fused_lmmodel`。

時間の見積もり: mc16 の long3c を KeiView で 3 ワーカーで走らせると 91 分でした。西大井で 1 つの条件 30 分くらいで、16 で 8 時間くらいです。見えた地図をカメラから作る分、もう少しかかるかもしれません。

`WIDE_SEE=20` をつけると、mc14d の組 (最後の 4 つ) を、広角カメラの地面を 20 m までにして走らせます (`..._fused_lmmodel_wide20`)。ほかの組の条件は、できていれば飛ばします。段階 4 の表で、20 m までのほうがよければ、こちらで走らせます。

### 4. ground (mc14d の見えた地図の直し)

smoke で、mc14d の見えた地図だと、ずれの推定が 20 m くらい外れました (西大井のルート 100 と 101)。理由は 2 つです ([../learned_map.md](../learned_map.md) 3.2 節、4.1 節)。

- mc14d は、広角カメラの遠く (20〜40 m) の地面を、いちばんまちがえます。正しい交差点の近くに建物をばらまき、正しいずれの点数を下げました。
- 一度確かだと思い込むと、探す範囲 (窓) が ±5 m くらいに狭くなり、正しいずれに届きません。

そこで、2 つ直しました。

- 窓の中のどこにも合わず、±25 m の広い窓でならはっきり合う (点数 1000 以上) ときは、ずれを忘れて、そちらを取ります。いつも働きます (オプションはありません)。忘れるのはルートを走る車だけで、ほかの車の走行 (覚えた地図) では忘れません。表の「score」が 1000 に届かないと忘れないので、そこも見てください。
- 広角カメラの地面を、深度で M m までにするオプション `--wide_see M` を足しました。既定は今までどおり 40 m までです。

この段階では、次のものを作ります。

- `tools/ground_check.py --trace 120 --wide_see 20` を、西大井のルート 100 (誤差のない地図、drop20) と 101 (drop20) で走らせます。`runs/p4c_ground/trace_*` と `trace_*.txt` に出ます。表の「offset error」に `!` があれば、そのキーフレームでずれを忘れています。
- 走らせない表を、西大井の 20 本、drive_kv と同じ条件 (map、shift10、drop20、osm) で、2 つ作ります。広角カメラの地面を切らないもの (`walk_osm_nishioi_lmmodel`) と、20 m で切るもの (`walk_osm_nishioi_lmmodel_wide20`) です。KeiView のワーカーは `KV_WORKERS` (既定は 3) です。

時間の見積もり: ground_check は 1 ルートで数分です。表は、KeiView で西大井を描くのが 1 km あたり 110 秒くらい (1 プロセス) なので、1 つの表で 1 時間くらいです。

## 4. うまくいかないとき

- エラーで止まったら、走らせ直す前に、ログの最後の 50 行くらいを添えて知らせてください。
- コードやスクリプトを直さないと進めないときは、直す前に知らせてください。ワーカーの数を変えるのはかまいません。
- KeiView が立ち上がらないときは、`web/` の `npm install` と、`tests/test_depth.py` の KeiView のテストを見てください。

## 5. 送ってほしいもの

- 結果のフォルダ (`runs/eval/navmap/` の下の、上の段階 1〜4 で出たもの) だけを、走らせたコミットから新しいブランチ `navigation-p4-gpu` を作ってコミットし、push してください。PR は出さなくてかまいません。表を読んで、`docs/learned_map.md` はこちらで書きます。
  - `runs/p4c_smoke/`、`runs/p4c_memory/`、`logs/` は、git に入らないので、そのままでかまいません。
  - `docs/` とコードは変えないでください。
- 短い報告:
  - 走らせたコードのコミット (`git rev-parse HEAD`) と、どの段階まで走らせたか。
  - 段階 0 の表 (`runs/p4c_smoke/` の 4 つの table.md)。
  - 段階 4 の ground_check の出力 (`runs/p4c_ground/trace_*.txt` の 3 つ)。
  - 表ごとの時間 (`saved ... (N s)` の行、`grep saved logs/p4c_*.log`)。
  - 変えたこと (ワーカーの数、`MODEL`、`KV_TOWNS`) と、気づいたこと (エラー、止まったルート、おかしな数字)。
