"""丸の内 as driving videos show it: what the houses and the things along the way round look like, for export_marunouchi.py.

The blueprint is two clips of Turing's driving footage from central Tokyo (https://tur.ing/driving-footage/, the 52nd and the
53rd of the page), looked at and described here in words and numbers. Nothing of the video itself is in this repository: no
picture is cut out of it, people, number plates and lettering are not taken over.

How the videos were tied to the plan (minutes:seconds; most of it runs at double speed):

    大名小路, north     clip 53 at 12:06 (the station) .. 12:24 and 0:04, clip 52 at 12:40 .. 13:06
    永代通り, west      clip 53 at 0:10 (the corner) .. 0:48 (大手門)
    行幸通り, east      clip 53 at 11:15 (内堀通り) .. 11:41 (日比谷通り) .. 11:58 (the station)
    the station         clip 52 at 12:05 .. 12:22, along its front from the south

内堀通り is driven southward here; the videos have it only northward and north of 大手門: its houses, the moats beside it, the castle
wall with its turret and the gate are made up after the map, its middle strip and lawns after what the videos show further
south. Made up too: 日比谷通り, 丸の内仲通り and the side streets, whatever stands behind the first row, the backs of the houses,
the lawns, trees and benches on the square before the station, the skyline in the south and the trees before it.

Places are given as (street, side, s): the line of the street (STREETS of export_marunouchi.py), 1 left or -1 right of the way
it is listed, metres along it. Colours are linear rgb."""

STATION = (273, -140)                 # about where the middle of the station lies
SQUARE = [(208, 28), (262, 18), (300, -8), (268, -150), (232, -212), (205, -232), (146, -212), (150, -112), (196, 10)]      # before it: paved
# lawns let into it on both sides of the way to the porch (made up): the side towards that way first; bare trees in a row, benches of stone
BEDS = [[(183.4, -82.6), (236.5, -96.9), (240.7, -81.4), (187.6, -67.1)], [(228.2, -127.8), (175.1, -113.5), (170.9, -129.0), (224.0, -143.3)]]

GRANITE, SAND, WHITE = (0.46, 0.45, 0.42), (0.50, 0.44, 0.35), (0.64, 0.63, 0.59)
DARK, STEEL, BROWN = (0.055, 0.058, 0.062), (0.24, 0.25, 0.26), (0.30, 0.19, 0.12)
SEA, SMOKE, SKY = (0.10, 0.145, 0.16), (0.075, 0.085, 0.095), (0.13, 0.19, 0.24)

# a point in the house, and its looks. pod, top: (windows, wall, colour of the wall, of the glass) below and above the height cut;
# base: what the ground floor is, gf metres high.
HOUSES = [
    # ------------------------------------------------------------------ before the station: its porch, the roofs over the stops
    (262, -120, dict(pod=("punch", "tile", (0.30, 0.118, 0.078), DARK), top=("punch", "tile", (0.30, 0.118, 0.078), DARK), cut=0, base="porch", gf=5.0)),
    (232, -153.6, dict(pod=("punch", "conc", WHITE, DARK), top=("punch", "conc", WHITE, DARK), cut=0, base="canopy", gf=5.0)),
    # ------------------------------------------------------------------ 大名小路
    (140, 14, dict(pod=("piers", "metal", (0.13, 0.125, 0.12), SEA), top=("curtain", "metal", STEEL, SMOKE), cut=32, base="arcade", gf=7.0)),
    (99, -167, dict(pod=("punch", "tile", SAND, SMOKE), top=("ribbon", "tile", (0.56, 0.51, 0.43), SMOKE), cut=32, base="stone", gf=7.0)),
    (155, 104, dict(pod=("punch", "tile", (0.46, 0.215, 0.105), SMOKE), top=("ribbon", "conc", WHITE, SEA), cut=28, base="arcade", gf=5.5, trim=WHITE)),
    (160, 205, dict(pod=("piers", "conc", (0.55, 0.54, 0.50), SEA), top=("curtain", "metal", (0.42, 0.42, 0.41), SMOKE), cut=30, base="colonnade", gf=8.0)),
    (264, 80, dict(pod=("piers", "conc", (0.62, 0.60, 0.54), SMOKE), top=("grid", "conc", (0.70, 0.69, 0.655), SMOKE), cut=26, base="colonnade", gf=7.0)),
    (266, 170, dict(pod=("punch", "tile", BROWN, DARK), top=("punch", "tile", BROWN, DARK), cut=0, base="glass", gf=5.0)),
    (309, 113, dict(pod=("ribbon", "conc", GRANITE, SMOKE), top=("ribbon", "conc", GRANITE, SMOKE), cut=0, base="stone", gf=5.0)),
    (309, 180, dict(pod=("grid", "tile", (0.40, 0.33, 0.25), SMOKE), top=("grid", "tile", (0.40, 0.33, 0.25), SMOKE), cut=0, base="glass", gf=5.0)),
    # ------------------------------------------------------------------ 永代通り, on the left
    (54, 245, dict(pod=("piers", "conc", (0.52, 0.45, 0.35), DARK), top=("curtain", "metal", (0.33, 0.33, 0.32), SMOKE), cut=31, base="colonnade", gf=7.0)),
    (96, 222, dict(pod=("punch", "conc", SAND, DARK), top=("punch", "conc", SAND, DARK), cut=0, base="stone", gf=5.5)),
    (-45, 280, dict(pod=("curtain", "metal", DARK, SMOKE), top=("curtain", "metal", DARK, SMOKE), cut=0, base="glass", gf=6.0)),
    (-136, 295, dict(pod=("ribbon", "conc", (0.44, 0.42, 0.38), SEA), top=("ribbon", "metal", (0.40, 0.41, 0.41), SEA), cut=30, base="stone", gf=5.5)),
    # ------------------------------------------------------------------ and on the right
    (223, 323, dict(pod=("piers", "metal", (0.07, 0.07, 0.072), SMOKE), top=("curtain", "metal", (0.10, 0.105, 0.11), SMOKE), cut=24, base="glass", gf=8.0)),
    (142, 319, dict(pod=("blank", "conc", GRANITE, SMOKE), top=("blank", "conc", GRANITE, SMOKE), cut=0, base="stone", gf=6.0)),
    (117, 373, dict(pod=("grid", "metal", (0.42, 0.44, 0.46), SKY), top=("grid", "metal", (0.42, 0.44, 0.46), SKY), cut=0, base="stone", gf=6.0)),
    (68, 344, dict(pod=("grid", "metal", (0.45, 0.46, 0.47), SKY), top=("grid", "metal", (0.45, 0.46, 0.47), SKY), cut=0, base="stone", gf=6.0)),
    (-37, 389, dict(pod=("punch", "tile", (0.38, 0.28, 0.19), DARK), top=("punch", "tile", (0.38, 0.28, 0.19), DARK), cut=0, base="stone", gf=5.0)),
    (-89, 402, dict(pod=("piers", "conc", (0.56, 0.51, 0.43), DARK), top=("piers", "conc", (0.56, 0.51, 0.43), DARK), cut=0, base="colonnade", gf=7.0)),
    (299, 292, dict(pod=("ribbon", "metal", (0.40, 0.42, 0.44), SKY), top=("ribbon", "metal", (0.40, 0.42, 0.44), SKY), cut=0, base="glass", gf=5.0)),
    (180, 433, dict(pod=("ribbon", "conc", (0.52, 0.51, 0.48), SMOKE), top=("ribbon", "conc", (0.52, 0.51, 0.48), SMOKE), cut=0, base="stone", gf=5.0)),
    # ------------------------------------------------------------------ 内堀通り and the hotel (made up)
    (-150, 239, dict(pod=("ribbon", "tile", (0.58, 0.52, 0.43), SMOKE), top=("ribbon", "tile", (0.58, 0.52, 0.43), SMOKE), cut=0, base="colonnade", gf=6.0)),
    (-67, 220, dict(pod=("grid", "tile", (0.47, 0.41, 0.33), SMOKE), top=("grid", "tile", (0.47, 0.41, 0.33), SMOKE), cut=0, base="stone", gf=6.0)),
    # ------------------------------------------------------------------ 行幸通り
    (-4, 19, dict(pod=("piers", "metal", (0.30, 0.29, 0.27), SEA), top=("curtain", "metal", (0.40, 0.42, 0.43), SEA), cut=30, base="glass", gf=7.0)),
    (24, 68, dict(pod=("ribbon", "conc", SAND, SMOKE), top=("ribbon", "conc", SAND, SMOKE), cut=0, base="stone", gf=5.5)),
    (32, 143, dict(pod=("piers", "conc", (0.42, 0.40, 0.36), SMOKE), top=("ribbon", "metal", (0.30, 0.31, 0.32), SMOKE), cut=31, base="arcade", gf=6.0)),
    (-23, -103, dict(pod=("ribbon", "conc", (0.55, 0.52, 0.47), SMOKE), top=("ribbon", "conc", (0.55, 0.52, 0.47), SMOKE), cut=0, base="stone", gf=6.0)),
    (-39, -160, dict(pod=("curtain", "metal", (0.20, 0.21, 0.22), SEA), top=("curtain", "metal", (0.20, 0.21, 0.22), SEA), cut=0, base="glass", gf=6.0)),
    # ------------------------------------------------------------------ south of the way round
    (-92, -266, dict(pod=("piers", "conc", (0.56, 0.53, 0.47), DARK), top=("piers", "conc", (0.56, 0.53, 0.47), DARK), cut=0, base="stone", gf=7.0)),
    (-78, -217, dict(pod=("piers", "conc", (0.56, 0.53, 0.47), DARK), top=("piers", "conc", (0.56, 0.53, 0.47), DARK), cut=0, base="stone", gf=7.0)),
    (-157, 64, dict(pod=("curtain", "metal", STEEL, SEA), top=("curtain", "metal", STEEL, SEA), cut=0, base="glass", gf=5.0)),
]

# what stands in rows along the kerb: kind, street, side, from, to, step, metres behind the edge of the carriageway, more
# (trees: height; hedges: height)
ROWS = [
    *[("ginkgo", "daimyo", 1, a, b, 9.5, 1.5, 11.5) for a, b in ((152, 262), (284, 462))], *[("ginkgo", "daimyo", -1, a, b, 9.5, 1.5, 10.5) for a, b in ((284, 462), (492, 620))],
    ("ginkgo", "daimyo", 1, 492, 620, 9.5, 1.5, 11.0), ("ginkgo", "daimyo", 1, 0, 90, 9.5, 1.5, 10.5),
    *[("ginkgo", "eitai", 1, a, b, 8.5, 1.5, 13.5) for a, b in ((112, 194), (214, 312), (354, 412), (454, 490))], *[("ginkgo", "eitai", -1, a, b, 9.5, 1.5, 11.5) for a, b in ((112, 312), (354, 490))],
    *[("ginkgo", "hibiya", e, a, b, 9.5, 1.5, 11.0) for e in (1, -1) for a, b in ((0, 104), (146, 310), (330, 440))], ("ginkgo", "hibiya", 1, 490, 640, 9.5, 1.5, 11.0),
    ("bare", "uchibori", 1, 96, 260, 11, 1.6, 9.0), ("bare", "uchibori", -1, 96, 395, 12, 1.6, 7.5), ("pine", "uchibori", -1, 0, 60, 10, 2.5, 7.0), ("pine", "uchibori", -1, 118, 390, 17, 11.5, 6.5),
    ("ginkgo", "east", 1, 262, 440, 10, 1.5, 10.5), *[("ginkgo", "first", e, 20, 210, 11, 1.2, 8.0) for e in (1, -1)], *[("bare", "naka", e, 14, 330, 9, 1.0, 8.0) for e in (1, -1)],
    ("ginkgo", "west", 1, 20, 215, 10, 1.5, 10.5),
    *[("hedge", "daimyo", e, a, b, 0.5, 0.62, 0.62) for e in (1, -1) for a, b in ((284, 462),)], ("hedge", "daimyo", 1, 152, 262, 0.5, 0.62, 0.62),
    *[("hedge", "eitai", e, a, b, 0.5, 0.62, 0.72) for e in (1, -1) for a, b in ((112, 194), (214, 312), (354, 490))],
    *[("lamp", k, e, a, b, 34, 0.8) for k, e, a, b in (("daimyo", 1, 120, 620), ("daimyo", -1, 137, 620), ("eitai", 1, 20, 500), ("eitai", -1, 37, 500), ("hibiya", 1, 10, 640), ("hibiya", -1, 27, 640), ("east", 1, 30, 440), ("west", 1, 20, 440), ("uchibori", 1, 90, 560), ("uchibori", -1, 105, 560))],
    *[("lantern", "east", -1, a, b, 26, 1.4) for a, b in ((30, 210), (258, 430))], *[("lantern", "west", -1, a, b, 26, 1.4) for a, b in ((30, 190), (240, 420))],
]
# on the islands in the middle of the streets
MIDDLE = [("hedge", "eitai", 20, 510, 0.5, 0.62), ("hedge", "uchibori", 85, 540, 0.5, 0.6), ("mast", "uchibori", 110, 540, 42), ("hedge", "hibiya", 0, 640, 0.5, 0.55)]
# single things: kind, street, s, metres to its left
THINGS = [("gantry", "eitai", 448, 0), ("shelter", "east", 400, -9.5), ("shelter", "daimyo", 330, 11.5)]

# What closes the view to the south, beyond the sheets of the model (made up): rows of houses as boxes, each row from here to there,
# a house every so many metres, their heights from and to; and before them the trees of a park.
SKYLINE = [((-1250, -640), (-110, -900), 58, 30, 60), ((-1330, -900), (-60, -1190), 98, 62, 128)]
YONDER = [(-820, -400), (-560, -530), (-400, -585), (-40, -660)]
BANK = [(-200, 352), (-236, 262), (-246, 214), (-281, 98), (-322, 98), (-290, 214), (-275, 262), (-235, 352)]      # grass between 内堀通り and the moat
PARK = [(-60, 150), (-118, -80), (-190, -330), (-700, -330), (-700, 420), (-190, 420), (-222, 196)]      # gravel, where nothing else is
# The moats, with the edges that carry the high wall of the castle (numbers of the points they begin at); the land behind it.
MOATS = [
    [(-214, 352), (-222, 316), (-252, 262), (-268, 214), (-303, 98), (-352, 116), (-430, 134), (-430, 160), (-352, 141), (-318, 131), (-309, 148), (-299, 214), (-279, 300), (-275, 352)],
    [(-196, 470), (-203, 392), (-232, 392), (-222, 470)],
    [(-222, 196), (-229, 172), (-118, 150), (-136, 27), (-91, 19), (-55, 162), (-120, 180)],
    [(-157, -58), (-104, -73), (-160, -270), (-216, -270)]]
WALLS = {"castle": [(-600, 200), (-430, 160), (-352, 141), (-318, 131), (-309, 148), (-299, 214), (-279, 300), (-275, 352), (-246, 392), (-232, 392), (-222, 470), (-222, 560), (-600, 560)], "h": 6.5,
         "turret": [-331, 145, -0.27], "gate": [-253, 401, -0.27]}


def tree(x, y):
    """What kind of tree a tree of the map is, and how high (made up after the videos)."""
    odd = int(abs(x * 7 + y * 13)) % 5
    if x > 165 and y < 45:            # before the station
        return "bare", 8.0
    if -275 < x < -85 and -75 < y < 60:
        return ("ginkgo", 11.0) if odd == 0 and y > -20 else ("bare", 12.5)
    if -60 < x < 150 and -120 < y < 0:
        return ("bare", 9.5) if odd < 2 else ("ginkgo", 10.5)
    if x < -165 and y < 90:           # the outer garden of the palace
        return "pine", 7.0 + odd * 0.6
    return ("bare" if odd < 2 else "ever"), 8.0
