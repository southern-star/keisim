# Police traffic regulations for the real towns

A check of the OpenStreetMap extracts (`data/osm/`) against the traffic regulations the police publish, made on
2026-12-14 with `scripts/police_vs_osm.py` and `scripts/osm_lane_tags.py`. Nothing in KeiSim reads these files yet.

| file | what |
|---|---|
| `osm_nishioi_202610.csv` | the police records that touch the Nishi-Oi box (35.612, 139.719, 35.623, 139.732), October 2026 edition: one-way 56, turn restriction (指定方向外進行禁止) 95, U-turn ban 2, lane regulations 23. The original 170 columns, re-encoded to UTF-8 |
| `osm_nishioi_oneway_diff.csv` | every OSM way that the police or OSM call one-way: metres inside the box where the two agree, point opposite ways, or only one has it |
| `osm_nishioi_turn_diff.csv` | every exit arm of every junction approach with a police turn record: what the police allow, what the OSM road graph allows, and why they differ |

The OSM side is `data/osm/osm_nishioi.json` (fetched 2026-10-25) and `osm_nishioi_restrictions.json` (2026-11-29).
Nothing here was checked on the street.

## Making them again

    uv run scripts/police_vs_osm.py extract --zip typeD_tokyo.zip --name osm_nishioi
    uv run scripts/police_vs_osm.py compare --name osm_nishioi
    uv run scripts/police_vs_osm.py lanes --zip typeD_tokyo.zip --names osm_nishioi
    uv run scripts/osm_lane_tags.py

`typeD_<prefecture>.zip` comes from JARTIC's open data page (below; the catalogue of the month's links is
`https://www.jartic.or.jp/d/opendata/opendata.json`). JARTIC replaces the files at the start of each month and
keeps no older ones, so `osm_nishioi_202610.csv` is what keeps `compare` repeatable. The ZIPs are not in the
repository (Tokyo 39 MB, Hokkaido 8 MB).

## What the comparison found (Nishi-Oi)

One-way streets, by road length inside the box, local roads (tertiary, unclassified, residential):

| police | OSM | km |
|---|---|---|
| one-way | one-way, same direction | 4.31 |
| one-way | one-way, opposite direction | 0.23 |
| one-way | two-way | 3.45 |
| no record | one-way | 1.59 |
| no record | two-way | 19.54 |

- Of the 8.0 km the police mark one-way, OSM has the same direction on 54 % and no one-way tag on 43 %: 31 ways
  with 15 m or more (25 residential, 6 unclassified), and one service way.
- One street points the other way: way 70707694 (181 m), police record ...076810. The police's own turn record at
  its north end (...008605: straight on only, so no turn into the street) fits OSM's direction.
- Of the 1.59 km that only OSM has, 1.18 km is on 11 tertiary ways that look like the two carriageways of divided
  roads, which are not one-way regulations. The same holds for the 5.24 km on arterials.

Turn restrictions, per exit arm of the 94 approaches that have a police record (service-road arms left out):

| | OSM graph lets it through | OSM graph does not |
|---|---|---|
| police allow (121) | 118 | 3 |
| police ban (91) | 41 | 50 |

- All 50 are stopped by OSM's one-way tags, none by a restriction relation.
- 38 of the 41 are exits into a street that is one-way in the police data and two-way in OSM. The other 3, the 3
  the other way round, and 4 police exits with no OSM road to match were not resolved.
- One exit the police allow runs against a police one-way record (the two police data sets disagree there).
- None of OSM's 9 restriction relations matched a police turn record: 2 are on service roads, 4 are at the 第二京浜
  / 中原街道 junction (a police record is there, the automatic match failed), 2 are on 山手通り with no police turn
  record within 140 m but a lane-direction section (code 58) ending about 7 m away, 1 has a way as `via`.

So the town and the navigation map built from this extract treat 43 % of the length the police mark one-way as
two-way. The navigation checks of docs/navigation.md cannot see that, because the town and the map come from the
same extract.

## Lanes

- `turn:lanes` (which lane goes where) is on no way of the five OSM boxes; `lanes` is mostly on arterials
  (Nishi-Oi 95 % of their length, the Sapporo boxes 0 to 49 %). `scripts/osm_lane_tags.py` prints the table.
- The police format has a column for the directions of each lane (進行方向別通行区分, column 144). It is empty in
  every record of Tokyo (570,358) and Hokkaido (121,607). Other prefectures were not looked at.
- What the lane regulations do give: the section before a junction where lane directions are designated (codes 58
  and 119, typically 30 m long) and, for some, the number of lanes there (column 140).

| | Tokyo | Hokkaido |
|---|---|---|
| lane-direction sections (58 + 119) | 9,728 | 354 |
| with the number of lanes | 4,735 | 354 |
| inside the KeiSim boxes | Nishi-Oi 10 | the four Sapporo boxes 0 |

Of the 10 in Nishi-Oi, 8 are on arterials that `keisim.realworld.road_kind` leaves out of the town: 山手通り 4,
2 more whose nearest OSM way is the expressway tunnel under 山手通り, 第二京浜 1, 中原街道 1. The other 2 are on
tertiary roads the town keeps, and they carry no lane count. Where the police give a count (8), it is larger than
OSM's `lanes` on the nearest way in 6 (3 against 2, 4 against 2) and equal in 2. Hokkaido publishes no turn
restrictions (code 12) and no stop lines (code 92).

## Reading the Tokyo data

Found by checking the data. JARTIC's manual (https://www.jartic.or.jp/d/opendata/typeD_kisei_73_k_2.1.pdf) names
the columns and the codes; how the points of a record are laid out is not in it.

- A one-way section lists its points in the prohibited direction (column 39 = 1, "prohibited").
- The police coordinates sit about 3.7 m south-east of OSM (2.7 m east, 2.6 m south), the same everywhere in the
  box. Against the Geospatial Information Authority's road centrelines (one zoom-16 tile inside the box) the
  police lines are about 3.0 m south-east and OSM is within 1.0 m. `compare` measures the shift and removes it.
- A turn record has its place (column 23) on the approach, not at the junction's centre. With one allowed point
  (column 38), the entry point (column 34) is the centre and that point is the only exit. With several, they draw
  the turn arrow (place, centre, exit) and the entry point lies straight ahead.
- For the records with several points, going straight is counted as allowed. This is an inference: without it
  (`compare --listed-only`) eight exits ban going straight along the police's own one-way streets, and 27 exits
  instead of 3 are banned by the police, open in OSM and not explained by a one-way street that OSM lacks.

## Source and licence

出典：「交通規制情報」（公益財団法人日本道路交通情報センター）
（https://www.jartic.or.jp/service/opendata/ ）（2026年12月14日に利用）を加工して作成。

`osm_nishioi_202610.csv` is that data cut down to the box and re-encoded; the two `_diff.csv` lists are computed
from it. JARTIC's terms of use (https://www.jartic.or.jp/d/opendata/riyou_kiyaku.pdf) allow copying, changing and
commercial use with the source named and the changes stated, and are compatible with CC BY 4.0.

The `_diff.csv` lists also carry OpenStreetMap way ids, classes, names and positions. Map data © OpenStreetMap
contributors, [Open Database License (ODbL) 1.0](https://www.openstreetmap.org/copyright); like the files of
`data/osm/`, they are derivative databases under the ODbL. The rest of this repository is MIT.
