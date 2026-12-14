"""Rebuild the neon map with python3 -B web/tools/yoimachi_map.py (numpy and OpenCV)."""
import json
import math
from pathlib import Path
import sys

import numpy as np

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB.parent))
from keisim.config import town_config
from keisim.roadnet import RoadSpec, Town
from scripts import export_town as exporter


def make_city():
    cfg = town_config("bigjunction")
    core = Town(3008, cfg)

    class City(Town):
        def _plan_scrambles(self):
            plan = super()._plan_scrambles()
            for j in core.junctions:
                plan.pop(j.id, None)
                if j.scramble:
                    plan[j.id] = j.green
            return plan

    # Preserve the 25 junction and 39 road IDs used by station architecture.
    # Restore trimmed ends before asking KeiSim to rebuild all turns at the old boundary.
    pos = [j.pos for j in core.junctions]
    edges = [(r.a, r.b, np.vstack((pos[r.a], r.center, pos[r.b])), r.spec) for r in core.roads]
    ids = {(i, j): 5*i+j for i in range(5) for j in range(5)}
    rng = np.random.default_rng(479)
    axes = ([-943,-736,-542,-338,-200,0,106,297,512,747,963],
            [-951,-744,-533,-316,-146,0,205,314,530,738,954])
    for i in range(-3,8):
        for j in range(-3,8):
            if (i,j) not in ids:
                ids[i,j] = len(pos)
                pos.append(pos[12] + [axes[0][i+3],axes[1][j+3]] + rng.uniform(-13,13,2))
    for (i,j),a in ids.items():
        for dx,dy in [(1,0),(0,1)]:
            b = ids.get((i+dx,j+dy))
            if b is None or max(a,b) < 25:
                continue
            axis = j if dx else i
            if axis in (-2,2,6):
                kind = "main"
            elif axis in (0,4,-3,7):
                kind = "street"
            else:
                kind = "residential" if (i + 2*j) % 4 else "alley"
            edges.append((a,b,np.array([pos[a],pos[b]]),RoadSpec.of_kind(kind,cfg)))
    city = City.from_graph(3008, cfg, pos, edges, range(len(pos)), buildings=[], name="宵街")
    for old, new in zip(core.junctions, city.junctions):
        if old.signalized and old.phases == new.phases:
            new.green, new.offset = old.green, old.offset
    city.extra_lots = False
    assert city.junctions[12].scramble and len(city.junctions[12].arms) == 4
    return city


def frontages(city):
    # Record frontage and setback as we generate the blocks. Use small local masks
    # instead of testing every building against every road in the 4 km² export.
    space = exporter.FreeSpace(city)
    rng = np.random.default_rng(8706)
    lots = []
    for rd in city.roads:
        for side in (-1,1):
            s = 4.
            while s < rd.length-10:
                w = min(float(rng.uniform(9,17) if rd.id<39 else rng.uniform(13,25)), rd.length-s-2.)
                mid = s+w*.5
                s += w+rng.uniform(.8,2.3)
                d = float(rng.uniform(10,19))
                setback = float(rng.uniform(.9,2.3))
                yaw = float(rd.poly.heading(mid))
                n = side*np.array([-math.sin(yaw), math.cos(yaw)])
                x,y = rd.poly.interp(mid) + n*(rd.walk_outer + setback + d/2)
                footprint = space.rect(x,y,yaw,w+.4,d+.4)
                if not space.free(footprint):
                    continue
                space.mark(footprint)
                lots.append(dict(x=round(x,2),y=round(y,2),yaw=round(yaw,5),l=round(w,2),w=round(d,2),
                                 h=round(rng.uniform(9,53),1),road=rd.id,s=round(mid,2),
                                 side=side,setback=round(setback,2)))
    return lots


if __name__ == "__main__":
    city = make_city()
    print(city.summary(),flush=True)
    exporter.REGION_RES = .125
    exporter.REGION_EPS = .065
    data = exporter.export_town(city,walk=True)
    data["buildings"] = frontages(city)
    data["summary"] = city.summary().replace("buildings=0", f"buildings={len(data['buildings'])}")
    # Preserve coordinates of the original camera links.
    data["origin"] = [310.4,306.7]
    data["yoimachi"] = True
    target = WEB / "towns/town_yoimachi.json"
    target.write_text(json.dumps(data, ensure_ascii=False, separators=(",",":"), allow_nan=False)+"\n")
    print(data["summary"],target.stat().st_size,flush=True)
