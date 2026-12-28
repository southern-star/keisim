# KeiPilot Mc の学習の各回のスクリプト

KeiPilot Mc (v0.11.0、v0.12.0) を作ったときに、実際に走らせたスクリプトです。上から順に走らせました ([../../multicam.md](../../multicam.md) の 3 章)。
作業中は `runs/mc_work/` に置き、systemd のユーザー unit で動かしていました。最初の行の `cd` だけ、リポジトリの直下に移るように書き換えています。

| スクリプト | 中身 | できるモデル |
|---|---|---|
| `round1.sh` | エキスパートのデータ (格子の町と札幌の学習区画) → mc1 → mc1 の DAgger → mc2 | mc1, mc2 |
| `sapporo_more.sh` | 札幌の評価を 300 ルートに (v0.10 と mc2) | — |
| `round2.sh` | mc2 の DAgger (歩行者・追従と信号・右折・札幌、KeiView の組) → mc3 | mc3 |
| `round3.sh` | mc3 の DAgger、固まったらエキスパートに渡す → mc4 | mc4 |
| `round4.sh`, `round4b.sh` | エキスパートのラベル 6 (止まれのあとの徐行) で mc4 の DAgger → mc5、外し方を変えた mc5b | mc5, mc5b |
| `round5.sh`, `round5_fix.sh` | `--ego_patience 3` で mc5b の DAgger → mc6 | mc6 |
| `round6.sh` | `--stand_pert` で mc6 の DAgger → mc7 | mc7 |
| `round7.sh` | mc7 の DAgger と 2 現示の町の高密度の DAgger → mc8 | mc8 |
| `yieldhold.sh`, `yieldhold3.sh` | 安全層 YieldHold の評価 (2 つ目の版と、いまの版) | — |
| `suburban0.sh` | 片側 2 車線の町での mc8 と v0.10 の出発点の評価 | — |
| `round8.sh` | 片側 2 車線の町の DAgger → mc9 | mc9 |
| `round9.sh` | ランプの手前の食い違うフレームを捨てた DAgger → mc10 | mc10 |
| `round10.sh` | エキスパートのラベル 7 で mc10 の DAgger → mc11 | mc11 |
| `round11.sh` | ガードレールの急カーブの事例 → mc12 (= v0.11.0) | mc12 |
| `round12.sh` | 横断歩道を渡る人・大きな交差点の街 (bigjunction)・自転車の事例を 1 回で → mc13。クラウドで書いた案を、11-14 から 11-16 に手元で走らせました。`MMAP=1` で、古い組を半分にしない形 (`train.py --mmap`) | mc13 |
| `round13rt.sh` | 右折で対向車と向かい合う場面の DAgger (片側 2 車線・大きな交差点・2 現示・札幌、KeiView) → mc14rt。先に `evaluate.py` の向かい合い (standoff) で、前の回の行き詰まりを数え直します。mc14rt は mc13 と差がなく、向かい合いも減らなかったので採用していません。走らせたときの名前は `round13.sh` と mc14 で、下の `round13.sh` と重なるので変えました | mc14rt |
| `round13.sh` | 路上駐車と飛び出し (`--parked 4 --dart_out 0.6`) の事例 → mc14。2 現示・道の種類 (roadtypes)・郊外の街のエキスパート、mc13 の DAgger (駐車車両の後ろで固まったら 4 秒でエキスパートに渡す)、KeiView のエキスパート。クラウドで書いた案を、11-19 08:12 から 11-20 10:06 に手元で走らせました (約 26 時間)。評価の最後に、mc13 の自転車の 3 スイートを今のコードで測り直します (PR #53・#55 のあと)。mc14 = v0.12.0 | mc14 |
| `round14.sh` | 3 章の要素 (二段階右折と追い越しをする自転車、歩道の自転車、見えにくい右折、右折矢印) と、mc14 の路上駐車の DAgger → mc15。11-27 から 11-29 に手元で走らせました。mc15 はプレリリース `mc15` です | mc15 |
| `round15.sh` | 見えている信号だけのラベルと赤＋右矢印のクラス (`train.py --tl_visible`)、信号のない優先交差点 (止まれつき) の街のエキスパートと mc15 の DAgger → mc16。設計は [round15_design.md](round15_design.md)。11-29 19:27 から 12-01 10:49 に手元で走らせました (途中でメモリー不足で止められ、走らせ直しました)。mc16 = v0.13.0 | mc16 |
| `round16p.sh`, `round16p_gpu.sh` | 2 台で回す試しの周 (Mac mini が収集と KeiSim の評価、RTX 3060 機が学習と KeiView の評価。補助は [../../../tools/twopc/](../../../tools/twopc/README.md))。題材は外側線のない一方通行の生活道路での左寄り (西大井、KeiSim で +1.08 m): 西大井の西隣の箱 (`osm_tky_w`) を KeiSim で、生活道路の外側線を消してエキスパートと mc16 の DAgger、町のままで mc16 の DAgger → mc17p。横ずれは `tools/lat_offset.py` (PR #110) で線ありと線なしの両方を測ります。各段階の実時間を記録します。12-08 12:54 から 12-10 01:05 に走らせました（線なしの左寄り 1.08 m → 0.32 m、1 周約 14.6 時間） | mc17p |
| `round17.sh`, `round17_gpu.sh` | 2 台で回す 17 回目: 路上駐車と大きな交差点 (mc17p は KeiSim の parked 8/20、KeiView の parked ほぼ 0/20、bigjunction 8/20)。13・14 回目のやり方で、Mac が KeiSim の組 (2 現示の駐車エキスパート 8k、mc17p の DAgger 2 現示 12k・道の種類 6k、大きな交差点の見えにくい右折のエキスパート 8k・mc17p の DAgger 12k)、3060 機が KeiView の mc17p の DAgger (駐車 5k・大きな交差点 5k) → mc18p。評価は 16p と同じ全部で、KeiView の long3c だけ Mac に移しました (KeiSim のあとに順に)。mc17p は 16p の結果を基準にします。並べた表は `tools/twopc/compare.py`。12-11 10:14 から 12-12 00:44 に走らせました (結果と弱点は [../../roadmap.md](../../roadmap.md) の 2h) | mc18p |
| `round18.sh`, `round18_gpu.sh` | 2 台で回す 18 回目: 右折と赤からの発進 (mc18p は見えにくい右折で深く入って向かい合い 1 → 4 本、右折した先の横断歩道の違反 mc16 7 → mc18p 16 件、赤で着いて青で動き出さない unsig_kv の街 4005)。Mac が KeiSim の組 (大きな交差点の見えにくい右折と横断歩道の人のエキスパート 8k・mc18p の DAgger 12k、郊外の街の同じ DAgger 8k、2 現示の赤からの発進の mc18p の DAgger 12k)、3060 機が KeiView の mc18p の DAgger (右折 5k・赤からの発進 5k) → mc19p。右折は `--via_right 0.6`、`--crosswalk_spawn 1.5`、`--focus_crosswalk 8`、赤からの発進は `--focus_reasons red_light` と `--freeze_takeover 4`。`--expert_wait_back` はまだ使いません。評価は 17 回目と同じで、mc18p は 17 回目の結果を基準にします。3060 機の KeiView は、デスクトップの DISPLAY と XAUTHORITY を取って GPU で描きます。12-13 11:44 から 12-14 01:59 に走らせました。`round18_gpu.sh` の 33〜34 行目は出発点を `keipilot_mc19p` と書き間違えていて、`keipilot_mc18p` に直した写しで走らせました (結果と弱点は [../../roadmap.md](../../roadmap.md) の 2k) | mc19p |
| `round19.sh`, `round19_gpu.sh` | 2 台で回す 19 回目: 右折待ちの信号の読み (mc19p は右折で停止線の 3〜7 m 手前に止まって待つあいだ、赤を「信号なし」か「青」と読み、RedHold が働かないまま赤で出る。赤信号のあったルート 5 → 8 本、新しい 5 本のうち 4 本は走らせ直しても同じ)。Mac が KeiSim の組 (大きな交差点の信号のある右折のエキスパート 6k・mc19p の DAgger 12k、郊外の街の同じ DAgger 8k、2 現示の街の mc19p の DAgger 10k)、3060 機が KeiView の mc19p の DAgger (大きな交差点 5k・2 現示 5k) → mc20p。どの組も `--focus_reasons red_light` で赤の場面を残し、`--stopped_keep 0.6` (既定 0.25) で止まって待つ場面を多めに残します。右折は `--via_right 0.8`。評価は 18 回目と同じで、mc19p は 18 回目の結果を基準にします。hidden_right・long3c・bigjunction・test2 (KeiSim) と hidden_right (KeiView) は両方のモデルで step log をとり、`tools/tl_stand_report.py` で、停止線の近くで赤のあいだ止まっているときの信号の読みと、赤を赤と読まずに出ようとした回数を比べます (`runs/twopc/tl_r19.txt`)。12-14 13:49 から 12-15 04:24 に走らせました (結果と弱点は [../../roadmap.md](../../roadmap.md) の 2l) | mc20p |
| `round20.sh`, `round20_gpu.sh` | 2 台で回す 20 回目: 札幌の止まれ・譲れと、赤で待ったあと曲がった先の横断歩道 (mc20p は v0.13.0 より札幌の衝突が 3 → 7 本、横断歩道の違反が 29 → 43 件。札幌の 5 本は譲れの位置で止まらずに入るか、止まったあと出だしが遅れてぶつかる。KeiView の右折で赤待ちのあと曲がった先の違反が 2 → 9 件)。Mac が KeiSim の組 (札幌の学習用の箱で優先交差点のエキスパート 6k・mc20p の DAgger 12k、unsig の街の mc20p の DAgger 8k、大きな交差点の信号のある右折で曲がった先に人のいる mc20p の DAgger 8k)、3060 機が KeiView の mc20p の DAgger (大きな交差点の右折 6k・2 現示 4k・札幌の箱 4k) → mc21p。優先交差点は 15 回目の `--focus_priority 40`、横断歩道は 18 回目の `--crosswalk_spawn 1.5 --focus_crosswalk 8` で、`--stopped_keep` は既定 (0.25) に戻します。評価は 19 回目と同じで、mc20p は 19 回目の結果を基準にします。札幌 (300 ルート、KeiSim) は mc20p も step log つきで走らせ直し、`tools/hold_delay_report.py` で、手本が止まってからモデルが止まるまでの遅れ、手本が止まっているのに 3 m/s を超えて進もうとした割合、手本が出てからモデルが出るまでの遅れを比べます (札幌は譲れ、KeiSim の bigjunction・hidden_right と KeiView の hidden_right・crosswalks は横断歩道。`runs/twopc/hold_r20.txt`)。12-15 11:49 から 12-16 03:47 に走らせました (結果と弱点は [../../roadmap.md](../../roadmap.md) の 2m) | mc21p |
| `round21.sh`, `round21_gpu.sh` | 2 台で回す 21 回目: 20 回目と同じ組・枚数・重みで、手本のラベルだけ新しくします (ラベルの版 8、どの組も `--expert_wait_back 2`)。12-17 11:21 から 12-18 01:54 に走らせました (結果は [../../roadmap.md](../../roadmap.md) の 2o)。終わりの目印のうち 2 つは、名前が `MC21P` のままです (評価しているのは mc22p) | mc22p |
| `round22.sh`, `round22_gpu.sh` | 2 台で回す 22 回目: 譲れで止まる瞬間 (札幌の譲れで 3 秒以内に止まるのが 3 回続けて 3 割ほど)。21 回目と同じ組・枚数・重みを mc22p の DAgger で集め直し、学習は `--give_stop_share 0.08` (手本が譲れで止まれと言うのに車が動いているフレームと前後 1.5 秒を、サンプルの 8% まで)。基準は mc22p の 21 回目の結果で、走らせ直しはありません (roadmap の 2p) | mc23p |
| `round23.sh`, `round23_gpu.sh` | 2 台で回す 23 回目 (12-24 に判定で止まり、評価はしていません): 譲る場面を約 10 倍に増やします (roadmap の 2q)。Mac が KeiSim の組 (札幌の学習用の 3 区画と西大井の西隣で、エキスパート 60k・mc22p の DAgger 120k、unsig の街の mc22p の DAgger 80k、大きな交差点の信号のある右折 8k)、3060 機が KeiView の mc22p の DAgger (大きな交差点の右折 6k・2 現示 4k・実在の街 12k) → mc24p。mc22p の重みから始め、学習の組は mc23p の組に新しい組を足したものです。譲る左折から始まる経路 (`--via_left`) と、誰も来ない左折の間引き (`--left_empty_keep`) を使います。学習のあと、取り分けた組 (`data/ho9_gw_*`) の見落としが `GATE` (既定 0.31) 以下のときだけ評価に進み、超えたら 2 台とも `R23_GATE_STOP` で止まります (それでも進めるなら `GATE=1` を付けて同じコマンド)。札幌と西大井の結果は、ラベルの版 9 で測り直した mc22p と一緒に `runs/eval/mac/label9/` と 3060 機の `runs/eval/label9/` に置きます | mc24p |
| `round24.sh`, `round24_gpu.sh` | 2 台で回す 24 回目: 23 回目の学習だけをやり直します (集め直しなし)。23 回目の mc24p は、譲れの見落としが 46 → 39 % で、判定 (31 %) に届きませんでした。譲れの読みを「5 秒以内に車が来るか」と「いつ来るか」に分けて学習します (`train.py --give_soon 3`、roadmap の 2q)。mc22p の重みから、mc24p と同じ組・重みで学習し、見落とし 31 % 以下・空振り 10 % 以下かを判定して、そこで止まります (評価は含みません)。12-24: 見落とし 37 % で不合格 | mc25p |
| `round25.sh`, `round25_gpu.sh` | 2 台で回す 25 回目: 路上駐車です (roadmap の 2r)。駐車車両の後ろに立たせてから手本に返す場面 (`--stand_parked`) を中心に、Mac が KeiSim の組 (道の種類が混ざる街と 2 現示の街で、手本 25k・15k、mc22p の DAgger 10k ずつ)、3060 機が KeiView の DAgger 3k ずつを集めます → mc26p。mc22p の重みから始め、学習の組は mc24p の組に新しい組を足したものです。学習のあと、KeiSim の路上駐車 40 本で `NEED` (既定 33、mc22p は 26) 本以上完走するかを判定して、そこで止まります (全部の評価は含みません)。12-24: 33 本で合格 (9 本良くなり 2 本悪くなった) | mc26p |
| `round25_eval.sh`, `round25_eval_gpu.sh` | mc26p の全部の評価 (12-25 に済み、2 台で 14 時間)。`round25.sh` の判定に合格したあとで、別に始めます。スイートと報告は `round23.sh` の評価の部分と同じで、比べる相手は mc22p (v0.15.0) です。3060 機は KeiView の路上駐車を最初に、1 歩ずつの記録を付けて走らせます。結果は `runs/twopc/compare_r25e.txt` など | mc26p |
| `round26.sh`, `round26_gpu.sh` | 2 台で回す 26 回目: KeiView の路上駐車と、曲がった先の人です (roadmap の 2s)。Mac が人の組 (KeiSim で手本 24k・mc26p の DAgger 16k、KeiView で手本 12k) と、学習に使わない物差し 20k (`data/ho26_*`、街の番号 500〜899) を集めます。3060 機は KeiView の路上駐車の組 (手本 24k・mc26p の DAgger 6k) を集めて mc26p の重みから学習します → mc27p。学習のあと 4 つの条件 (`tools/round26_gate.py`) で判定して、そこで止まります (全部の評価は含みません)。まだ走らせていません | mc27p |
| `round27.sh`, `round27_gpu.sh` | 2 台で回す 27 回目: 組を変えずに、学習を 5 倍の長さにします (roadmap の 2t)。3060 機が mc26p の重みから 2 本を学習します (mc27p の組と設定のまま、乱数だけ変えた mc27ps1 と、20 エポックの mc28p)。その間に Mac が学習に使わない物差し 12 組・86k (`data/ho27_*`) を集め、中身を固定して、mc22p・mc26p・mc27p・mc27ps1・mc28p を同じフレームで測ります (`tools/ruler_report.py`)。物差しの判定 (`tools/round27_gate.py`) に合格したときだけ KeiSim の 100 本を走らせ、どちらでもそこで止まります (全部の評価は含みません)。まだ走らせていません | mc28p |
| `nav1.sh` | ナビゲーションの P3 ([../../navigation.md](../../navigation.md) の 6 章): mc14 を地図の誤差のスイートで測り、ルートの入力と目的地で止まるデータ (`--route_input 1 --nav_prob 0.7`) で mc14 → nav1、その DAgger → nav2。まだ走らせていません | nav1, nav2 |
| `v010_r11.sh` | 比べるための v0.10 の評価 (11 回目と同じコード・同じルート) | — |

* データは `data/mc_*` に集まります。1 回目から 11 回目までで約 120 組です。
* メモリー (32 GB) に収めるため、学習の前に古い組を半分にしています (`_half` の付いた組)。どの組を半分にしたかは各スクリプトにあります。
  - `train.py --mmap` を使うと、画像のバイトをディスクから読むので、この上限はなくなります (README の 5 章)。round 11 までは使っていません。
  - `round12.sh` と `round13.sh` は `MMAP=1` で `--mmap` を使い、古い組を半分にせずに学習します。
* コメントの `HANDOVER.md` は作業中のメモで、公開していません。
