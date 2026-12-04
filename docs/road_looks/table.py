"""KeiPilot Mc v0.13.0 on KeiView's 150 routes with the road looks (docs/road_looks/run.sh): per look and suite,
completed / collision / red light (routes, as in the README's tables) and DS, against the committed plain runs;
then, per look, the routes that fail (or have a collision or a red light) with only one of plain and the look, and
a two-sided sign test on them. Runs not done yet are left out (the totals only count suites done for that look).
    uv run python docs/road_looks/table.py"""
import json, math, os

T = "keipilot_mc16_hold_red_yh_4_1_3.5_4_0.5_0.5_10"
O = "runs/eval/road_looks"
SUITES = {   # name: (committed plain run, file of a look's run)
    "long3c": (f"runs/eval/{T}_long3c_keiview.json", "{}_long3c.json"),
    "long3c dense": (f"runs/eval/{T}_long3c_dense_keiview.json", "{}_long3c_dense.json"),
    "suburban": (f"runs/eval/{T}_suburban_keiview.json", "{}_suburban.json"),
    "ramp_routes": (f"runs/eval/{T}_ramp_routes_keiview.json", "{}_ramp_routes.json"),
    "Sapporo 100": (f"runs/eval/osm_sapporo/{T}_keiview_pat3.json", "{}_sapporo_ep100.json"),
    "Sapporo 200": (f"runs/eval/osm_sapporo/{T}_ep200_keiview_pat3.json", "{}_sapporo_ep200.json"),
    "Sapporo 300": (f"runs/eval/osm_sapporo/{T}_ep300_keiview_pat3.json", "{}_sapporo_ep300.json"),
}
LOOKS = {"pave": "舗装", "wet": "雨上がり", "both": "舗装＋雨上がり"}
HIT = ("vehicle", "pedestrian", "static")


def load(f):
    if not os.path.exists(f):
        return None
    return {(r.get("town"), r["episode"]): r for r in json.load(open(f))["results"]}


def row(res):
    n = len(res)
    done = sum(r["status"] == "success" for r in res.values())
    hit = sum(any(i["type"] in HIT for i in r["infractions"]) for r in res.values())
    red = sum(any(i["type"] == "red_light" for i in r["infractions"]) for r in res.values())
    return n, done, hit, red, sum(r["DS"] for r in res.values())


def sign_p(a, b):
    """Two-sided sign test: a routes worse only with one, b only with the other."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def cell(c):
    n, done, hit, red, ds = c
    return f"{done} / {hit} / {red}  (DS {ds / n:.3f})" if n else "—"


plain = {s: load(p) for s, (p, _) in SUITES.items()}
runs = {lk: {s: load(os.path.join(O, f.format(lk))) for s, (_, f) in SUITES.items()} for lk in LOOKS}
looks = [lk for lk in LOOKS if any(runs[lk].values())]
print("| 完走 / 衝突 / 信号無視 | ルート | 標準 (v0.13 の公表値) | " + " | ".join(LOOKS[lk] for lk in looks) + " |")
print("|---|---|---|" + "---|" * len(looks))
tot = {lk: [0] * 5 for lk in looks}
tot_plain = {lk: [0] * 5 for lk in looks}       # the plain runs of the suites done for that look
for s in SUITES:
    cells = []
    for lk in looks:
        r = runs[lk][s]
        if r is None:
            cells.append("—")
            continue
        c = row(r)
        cells.append(cell(c))
        tot[lk] = [x + y for x, y in zip(tot[lk], c)]
        tot_plain[lk] = [x + y for x, y in zip(tot_plain[lk], row({k: plain[s][k] for k in r if k in plain[s]}))]
    print(f"| {s} | {len(plain[s])} | {cell(row(plain[s]))} | " + " | ".join(cells) + " |")
print("| **計 (測った分)** | | " + " / ".join(f"{LOOKS[lk]}の分: {cell(tot_plain[lk])}" for lk in looks)
      + " | " + " | ".join(f"**{cell(tot[lk])}**" if tot[lk][0] else "—" for lk in looks) + " |")

print()
for lk in looks:
    fail = [0, 0]
    bad = [0, 0]           # a collision or a red light
    for s in SUITES:
        r = runs[lk][s]
        if r is None:
            continue
        for k, x in r.items():
            if k not in plain[s]:
                continue
            y = plain[s][k]
            fx, fy = x["status"] != "success", y["status"] != "success"
            bx = any(i["type"] in HIT + ("red_light",) for i in x["infractions"])
            by = any(i["type"] in HIT + ("red_light",) for i in y["infractions"])
            fail[0] += fy and not fx; fail[1] += fx and not fy
            bad[0] += by and not bx; bad[1] += bx and not by
    print(f"{LOOKS[lk]}: {tot[lk][0]} routes; not completed only plain {fail[0]}, only {LOOKS[lk]} {fail[1]} "
          f"(p = {sign_p(*fail):.2f}); a collision or a red light only plain {bad[0]}, only {LOOKS[lk]} {bad[1]} "
          f"(p = {sign_p(*bad):.2f})")
