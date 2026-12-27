# OpenStreetMap extracts of the real towns

Overpass API answers (`keisim/realworld.py` `fetch_osm`, the query of `overpass_query`) for the boxes of
`keisim.realworld.OSM_BOXES`. With these files here, `scripts/import_osm.py --name <name>`,
`scripts/evaluate.py --osm_town <name>` and `collect.py --osm_towns ...` need no network.

| file | box (south, west, north, east) | use |
|---|---|---|
| `osm_sapporo.json` | 43.088, 141.360, 43.097, 141.372 | evaluation town (held out), also `web/towns/town_osm_sapporo.json` |
| `osm_sapporo_n.json` | 43.097, 141.360, 43.106, 141.372 | training (KeiPilot v0.9) |
| `osm_sapporo_e.json` | 43.088, 141.372, 43.097, 141.384 | training |
| `osm_sapporo_s.json` | 43.079, 141.360, 43.088, 141.372 | training |
| `osm_nishioi.json` | 35.612, 139.719, 35.623, 139.732 | 品川区 西大井・二葉 (Tokyo): one-way streets, zero-shot evaluation, also `web/towns/town_osm_nishioi.json` (fetched 2026-10-25) |
| `osm_tky_w.json` | 35.612, 139.704, 35.623, 139.717 | 西大井の西隣 (Tokyo): the training box of round 16p (mc17p), its residential roads drawn without edge lines; not in `OSM_BOXES`, the rounds pass it as `osm_tky_w:<box>` ([round16p.sh](../../docs/multicam/rounds/round16p.sh)) (fetched 2026-12-08) |
| `osm_irohazaka.json` | 36.722, 139.485, 36.755, 139.545 | いろは坂 (Nikko; 第一, down, and 第二, up), the road of KeiSim Next's `?place=irohazaka`: `scripts/export_irohazaka.py` → `web/towns/town_irohazaka_v1.json`; roads, buildings and waterways of the box, not in `OSM_BOXES` (data of 2026-12-22) |
| `osm_ginza.json` | 35.6665, 139.7585, 35.6755, 139.7715 | 銀座 (Chuo, Tokyo), the back streets of KeiSim Next's `?place=ginza`: `scripts/export_ginza.py` → `web/towns/town_ginza_v1.json`; not in `OSM_BOXES` (data of 2026-12-23) |
| `osm_omori.json` | 35.5845, 139.7225, 35.5955, 139.7340 | 大森駅 (Ota and Shinagawa, Tokyo), the street of KeiSim Next's `?place=omori`: `scripts/export_omori.py` → `web/towns/town_omori_v1.json`; cut down to outlines and the few tags that are used, not in `OSM_BOXES` (data of 2026-12-25) |
| `osm_akasaka.json` | 35.6705, 139.7320, 35.6790, 139.7415 | 赤坂 (Minato, Tokyo), the streets of KeiSim Next's `?place=akasaka`: `scripts/export_akasaka.py` → `web/towns/town_akasaka_v1.json`; not in `OSM_BOXES` (data of 2026-12-25) |
| `osm_marunouchi.json` | 35.6785, 139.7570, 35.6880, 139.7690 | 丸の内 (Chiyoda, Tokyo), the streets of KeiSim Next's `?place=marunouchi`: `scripts/export_marunouchi.py` → `web/towns/town_marunouchi_v1.json`; not in `OSM_BOXES` (data of 2026-12-25) |
| `osm_roppongi.json` | 35.6575, 139.7255, 35.6655, 139.7355 | 六本木 (Minato, Tokyo), the streets of KeiSim Next's `?place=roppongi`: `scripts/export_roppongi.py` → `web/towns/town_roppongi_v1.json`; not in `OSM_BOXES` (data of 2026-12-26) |
| `osm_asakusa.json` | 35.7090, 139.7915, 35.7155, 139.8000 | 浅草 (Taito, Tokyo), the streets of KeiSim Next's `?place=asakusa`: `scripts/export_asakusa.py` → `web/towns/town_asakusa_v1.json`; not in `OSM_BOXES` (data of 2026-12-26) |
| `osm_rainbow.json` | 35.6245, 139.7515, 35.6505, 139.7875 | レインボーブリッジ (Minato and Koto, Tokyo), the road of KeiSim Next's `?place=rainbow`: `scripts/export_rainbow.py` → `web/towns/town_rainbow_v1.json`; motorways, streets, rails, water and greens, not in `OSM_BOXES` (data of 2026-12-26) |
| `osm_shibuya.json` | 35.6566, 139.6946, 35.6638, 139.7034 | 渋谷 (Shibuya, Tokyo), the streets round the scramble crossing of KeiSim Next's `?place=shibuya`: `scripts/export_shibuya.py` → `web/towns/town_shibuya_v1.json`; not in `OSM_BOXES` (data of 2026-12-27) |
| `osm_mizue.json` | 35.683, 139.895, 35.695, 139.910 | 瑞江・南篠崎 (Edogawa, Tokyo), the town of KeiSim Next's `?place=mizue`, from the map alone: `scripts/import_osm.py --bbox 35.685 139.896 35.694 139.908 --name osm_mizue --out web/towns` → `web/towns/town_osm_mizue.json` (the town's box is smaller than the file's); few buildings are mapped here (267 outlines in the town's box); not in `OSM_BOXES` (data of 2026-12-25) |

`osm_sapporo_restrictions.json` and `osm_nishioi_restrictions.json` are the turn restrictions (`type=restriction`
relations; `keisim/realworld.py` `fetch_restrictions`) of those two boxes, fetched on 2026-11-29 for the navigation
map (`keisim/osm_navmap.py`, docs/navigation.md). They are kept apart from the files above so that the towns built
from those stay as they were; the towns themselves have no turn restrictions. Sapporo's box has none; Nishioi's has 9.

The Sapporo files were fetched on 2026-10-20. Map data © OpenStreetMap contributors, available under the
[Open Database License (ODbL) 1.0](https://www.openstreetmap.org/copyright). These files, and the towns derived from
them (`web/towns/town_osm_*.json`, `web/towns/town_irohazaka_v1.json`, `web/towns/town_ginza_v1.json`, `web/towns/town_omori_v1.json`, `web/towns/town_akasaka_v1.json`, `web/towns/town_marunouchi_v1.json`, `web/towns/town_roppongi_v1.json`, `web/towns/town_asakusa_v1.json`, `web/towns/town_rainbow_v1.json`, `web/towns/town_shibuya_v1.json`), are derivative databases under the ODbL; the rest of this repository is MIT.

The heights of `town_irohazaka_v1.json` and the grids of `web/towns/irohazaka_v1.bin` are not OpenStreetMap's: they are made
from the elevation tiles of the Geospatial Information Authority of Japan
([国土地理院 標高タイル（基盤地図情報数値標高モデル）](https://maps.gsi.go.jp/development/ichiran.html) を加工して作成).

The outlines of the carriageways and sidewalks in `town_ginza_v1.json` and the buildings of `web/towns/ginza_v1.bin` are made
from the 3D city model of the Ministry of Land, Infrastructure, Transport and Tourism of Japan (出典：[国土交通省
PLATEAUウェブサイト](https://www.mlit.go.jp/plateau/)、3D都市モデル 東京都中央区 2025年度 を加工して作成). The files it is made from are not
in this repository; `scripts/export_ginza.py` says which they are.

The same goes for `town_akasaka_v1.json` and `web/towns/akasaka_v1.bin` (3D都市モデル 東京都港区 2025年度 を加工して作成), made by
`scripts/export_akasaka.py`, and for `town_marunouchi_v1.json` and `web/towns/marunouchi_v1.bin` (3D都市モデル 東京都千代田区 2025年度 を加工して
作成), made by `scripts/export_marunouchi.py`. `town_roppongi_v1.json` and `web/towns/roppongi_v1.bin` are made from both: the 3D city model
(3D都市モデル 東京都港区 2025年度 を加工して作成) and, for the heights of the land, the elevation tiles (国土地理院 標高タイル（基盤地図情報数値標高モデル）を加工して作成);
`scripts/export_roppongi.py` makes them. `town_asakusa_v1.json` and `web/towns/asakusa_v1.bin` are made from the 3D city models of two wards
(3D都市モデル 東京都台東区・墨田区 2025年度 を加工して作成) by `scripts/export_asakusa.py`. `town_rainbow_v1.json` and `web/towns/rainbow_v1.bin` are made
from 23 files of three wards (3D都市モデル 東京都港区・江東区・中央区 2025年度 を加工して作成; the bridge, the viaducts, the streets, the
water and the buildings) by `scripts/export_rainbow.py`, which names them. `town_shibuya_v1.json` and `web/towns/shibuya_v1.bin` are made from both
again: 7 files of the 3D city model (3D都市モデル 東京都渋谷区 2025年度 を加工して作成; the buildings, the streets, the viaduct and the footbridges) and the elevation
tiles (国土地理院 標高タイル（基盤地図情報数値標高モデル）を加工して作成), by `scripts/export_shibuya.py`.
