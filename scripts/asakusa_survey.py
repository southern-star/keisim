"""浅草 as a driving video shows it: what the houses and the things along its streets look like, for export_asakusa.py.

The blueprint is one clip of Turing's driving footage (https://tur.ing/driving-footage/, the 23rd of the page), looked at and
described here in words and numbers. Nothing of the video itself is in this repository: no picture is cut out of it, the names on
the shops are made up, people, number plates, posters, cartoon figures and lettering are not taken over.

How the video was tied to the plan (seconds; it runs at five times its speed):

    オレンジ通り         0.2 (just north of 雷門通り) .. 5.4 (the zebra at the arcade of 新仲見世) .. 9.0-10.6 (浅草公会堂) .. 12
    伝法院通り           14.4 (the gate of 伝法院) .. 19: one block only, the car turns to the south there
    浅草中央通り         20.6 .. 29.1, down to the arcade of 新仲見世

What the video does not show is made up: 雷門通り with 雷門 and the roofs over its sidewalks, 馬道通り, 伝法院通り east of 浅草中央通り
with 仲見世, 浅草中央通り south of the arcade, 江戸通り, the bridge and the river, the grounds of 伝法院 and 浅草寺, the backs of the
houses. Where the arcades and the roofs stand and how high the houses are is the 3D city model's.

Places are given as (street, side, s): the line of the street (STREETS of export_asakusa.py), L or R of the way it is listed,
metres along it. Colours are linear rgb. ground: what the ground floor consists of, from left to right as one stands before it.
Large houses have pod, top, cut, base and gf instead, as in marunouchi_survey.py."""

from scripts.roppongi_survey import DARK, SEA, SMOKE, big

RADII = {"Z": 27.0, "O": 13.0, "G": 14.0, "M": 10.0, "D": 8.0, "C": 7.0, "A": 9.5}
RADIUS = {}

O, W, G, P, L_, N, Z = "food", "wall", "glass", "shop", "lobby", "recess", "shutter"
BRICK, ORANGE, CREAM, PALE, WOOD = (.30, .115, .065), (.48, .20, .085), (.60, .54, .40), (.60, .565, .49), (.16, .085, .045)
RED = (.40, .045, .035)

HOUSES = [
    # ------------------------------------------------------------------ オレンジ通り, on the left (driven to the north)
    ("orange", "L", 20, dict(win="balcony", wall="paint", skin=(.60, .54, .44), ground=[(0, .45, W), (.45, .75, L_), (.75, 1, "garage")])),
    ("orange", "L", 35, dict(win="bars", wall="metal", skin=(.05, .045, .042), ground=[(0, 1, "wood")], flag="v3")),
    ("orange", "L", 43, dict(win="punch", wall="tile", skin=(.42, .25, .20), ground=[(0, .7, O), (.7, 1, L_)], awning=(.30, .10, .07))),
    ("orange", "L", 51, dict(win="ribbon", wall="paint", skin=(.56, .60, .63), ground=[(0, .3, L_), (.3, 1, P)], trim=(.05, .16, .34))),
    ("orange", "L", 56, dict(win="punch", wall="paint", skin=(.60, .57, .48), ground=[(0, 1, O)], trim=(.62, .42, .05))),
    ("orange", "L", 60, dict(win="slit", wall="metal", skin=(.04, .065, .055), ground=[(0, 1, P)])),
    ("orange", "L", 63, dict(win="punch", wall="paint", skin=(.55, .53, .48), ground=[(0, 1, Z)], trim=RED)),
    ("orange", "L", 67, dict(win="ribbon", wall="paint", skin=PALE, ground=[(0, 1, O)], corner=O, flag="v1")),
    ("orange", "L", 82, dict(win="ribbon", wall="paint", skin=CREAM, ground=[(0, .5, O), (.5, 1, P)], awning=(.07, .06, .06), trim=(.60, .28, .06), corner=P)),
    ("orange", "L", 99, dict(win="blank", wall="metal", skin=(.035, .033, .032), ground=[(0, 1, O)], board="gold", corner=O, trim=(.56, .47, .30))),
    ("orange", "L", 107, dict(win="curtain", wall="paint", skin=(.63, .62, .58), ground=[(0, .35, "wood"), (.35, 1, P)], trim=(.62, .24, .04), corner=P)),
    ("orange", "L", 122, dict(win="punch", wall="tile", skin=(.27, .12, .08), ground=[(0, .75, P), (.75, 1, L_)], board="blue", awning=(.30, .32, .33))),
    ("orange", "L", 129, dict(win="punch", wall="tile", skin=(.23, .055, .045), ground=[(0, 1, P)], awning=(.36, .35, .33), awn=1.2)),
    ("orange", "L", 135, dict(win="punch", wall="tile", skin=(.26, .065, .05), ground=[(0, 1, P)], awning=(.36, .35, .33), awn=1.2)),
    ("orange", "L", 139, dict(win="net", wall="paint", skin=(.5, .5, .48), ground=[(0, 1, W)])),
    ("orange", "L", 142, dict(win="punch", wall="paint", skin=(.58, .56, .50), ground=[(0, 1, O)], stack=3)),
    ("orange", "L", 148, dict(win="ribbon", wall="tile", skin=(.52, .49, .43), ground=[(0, .3, L_), (.3, 1, P)], flag="v6")),
    ("orange", "L", 162, dict(win="ribbon", wall="paint", skin=(.60, .585, .54), ground=[(0, .7, P), (.7, 1, L_)], awning=(.05, .14, .34), corner=P)),
    ("orange", "L", 169, dict(win="punch", wall="tile", skin=(.46, .41, .34), ground=[(0, 1, O)], awning=(.05, .14, .34))),
    ("orange", "L", 174, dict(win="punch", wall="paint", skin=CREAM, ground=[(0, 1, "wood")], corner="wood")),
    # ------------------------------------------------------------------ and on the right
    ("orange", "R", 5, dict(win="punch", wall="tile", skin=(.42, .20, .10), ground=[(0, 1, P)], awning=(.44, .45, .45), corner=P, trim=(.05, .16, .36))),
    ("orange", "R", 12, dict(win="ribbon", wall="tile", skin=(.44, .24, .13), ground=[(0, 1, O)], flag="v2")),
    ("orange", "R", 18, dict(win="punch", wall="tile", skin=(.50, .47, .41), ground=[(0, .3, L_), (.3, 1, P)], corner=P)),
    ("orange", "R", 28, dict(win="curtain", wall="metal", skin=(.07, .075, .08), ground=[(0, 1, G)], corner=G)),
    ("orange", "R", 38, dict(win="blank", wall="paint", skin=(.36, .36, .35), ground=[(0, .6, W), (.6, 1, Z)])),
    ("orange", "R", 43, dict(win="punch", wall="paint", skin=(.55, .53, .49), ground=[(0, 1, P)], trim=RED)),
    ("orange", "R", 62, dict(win="balcony", wall="paint", skin=(.64, .63, .60), ground=[(0, .4, L_), (.4, .7, "garage"), (.7, 1, P)])),
    ("orange", "R", 68, dict(win="punch", wall="paint", skin=CREAM, ground=[(0, 1, O)])),
    ("orange", "R", 71, dict(win="ribbon", wall="paint", skin=(.55, .50, .41), ground=[(0, 1, O)], awning=(.48, .49, .49), corner=O)),
    ("orange", "R", 81, dict(win="ribbon", wall="paint", skin=(.62, .61, .57), ground=[(0, .3, O), (.3, .55, O), (.55, 1, "market")], trim=(.62, .60, .56), corner="market")),
    ("orange", "R", 98, dict(win="punch", wall="tile", skin=(.50, .16, .07), ground=[(0, .5, P), (.5, 1, Z)], awning=(.62, .61, .58), corner=P)),
    ("orange", "R", 104, dict(win="punch", wall="tile", skin=(.10, .28, .29), ground=[(0, 1, O)], flag="v7")),
    ("orange", "R", 109, dict(win="punch", wall="tile", skin=(.55, .42, .12), ground=[(0, .4, L_), (.4, 1, P)], flag="v5")),
    ("orange", "R", 116, dict(win="punch", wall="tile", skin=(.50, .22, .08), ground=[(0, 1, O)])),
    ("orange", "R", 120, dict(win="slit", wall="paint", skin=(.63, .62, .58), ground=[(0, 1, P)], corner=P)),
    ("orange", "R", 155, big("ribbon", "tile", BRICK, DARK, "glass", 4.6)),      # 浅草公会堂: brick, dark ribbons of windows
    # ------------------------------------------------------------------ 伝法院通り: across from the wall of the temple
    ("denpo", "R", 84, dict(win="punch", wall="paint", skin=(.40, .39, .37), ground=[(0, 1, P)], awning=(.05, .15, .36))),
    ("denpo", "R", 88, dict(win="blank", wall="metal", skin=(.05, .042, .036), ground=[(0, 1, "wood")])),
    ("denpo", "R", 95, dict(win="punch", wall="paint", skin=(.62, .61, .57), ground=[(0, .5, P), (.5, 1, "wood")], awning=(.05, .15, .36), corner="wood")),
    ("denpo", "R", 115, dict(win="balcony", wall="tile", skin=ORANGE, ground=[(0, .35, P), (.35, .55, L_), (.55, 1, P)], awning=(.60, .24, .05), corner=P, trim=(.04, .038, .036))),
    # what follows is made up: old fronts of wood under deep awnings, as the street is known for
    ("denpo", "R", 128, dict(win="bars", wall="paint", skin=WOOD, ground=[(0, .3, "wood"), (.3, .5, L_), (.5, 1, "wood")], awning=(.09, .06, .045))),
    ("denpo", "R", 144, dict(win="punch", wall="paint", skin=(.60, .57, .50), ground=[(0, 1, "wood")], awning=(.18, .05, .035))),
    ("denpo", "R", 149, dict(win="bars", wall="paint", skin=(.20, .11, .06), ground=[(0, 1, "wood")], flag="v0")),
    ("denpo", "R", 160, dict(win="blank", wall="paint", skin=WOOD, ground=[(0, 1, "wood")], awning=(.10, .07, .05))),
    ("denpo", "R", 165, dict(win="punch", wall="tile", skin=(.46, .40, .32), ground=[(0, 1, "wood")], awning=(.36, .06, .045))),
    ("denpo", "R", 195, dict(win="ribbon", wall="paint", skin=(.55, .51, .43), ground=[(0, 1, "wood")], awning=(.18, .05, .035), corner="wood")),
    ("denpo", "R", 201, dict(win="bars", wall="paint", skin=(.22, .12, .065), ground=[(0, 1, "wood")])),
    ("denpo", "R", 204, dict(win="punch", wall="paint", skin=PALE, ground=[(0, 1, O)], awning=(.07, .12, .20))),
    ("denpo", "R", 208, dict(win="slit", wall="paint", skin=(.30, .27, .23), ground=[(0, 1, "wood")])),
    ("denpo", "R", 211, dict(win="bars", wall="paint", skin=WOOD, ground=[(0, 1, "wood")], awning=(.10, .07, .05))),
    ("denpo", "R", 215, dict(win="punch", wall="tile", skin=(.44, .36, .27), ground=[(0, 1, O)], corner=O)),
    ("denpo", "R", 250, dict(win="punch", wall="tile", skin=(.36, .24, .17), ground=[(0, .5, O), (.5, 1, P)], corner=O)),
    ("denpo", "R", 258, dict(win="balcony", wall="paint", skin=PALE, ground=[(0, 1, P)])),
    *[("denpo", "L", s, dict(win="bars", wall="paint", skin=c, ground=[(0, 1, "wood")], awning=a)) for s, c, a in (
        (127, (.14, .075, .04), (.10, .07, .05)), (132, (.52, .49, .42), (.20, .05, .035)), (136, WOOD, (.06, .10, .17)), (140, (.20, .11, .06), (.10, .07, .05)),
        (143, (.55, .52, .45), (.20, .05, .035)), (146, WOOD, (.10, .07, .05)), (149, (.24, .13, .07), (.05, .11, .07)), (152, (.50, .46, .38), (.10, .07, .05)),
        (155, WOOD, (.20, .05, .035)), (158, (.18, .10, .055), (.06, .10, .17)))],
    ("denpo", "L", 198, dict(win="punch", wall="paint", skin=PALE, ground=[(0, 1, O)], awning=(.18, .05, .035), corner=O)),
    ("denpo", "L", 203, dict(win="slit", wall="tile", skin=(.34, .26, .19), ground=[(0, 1, "wood")], flag="v4")),
    ("denpo", "L", 210, dict(win="punch", wall="tile", skin=(.50, .45, .36), ground=[(0, .4, "wood"), (.4, 1, O)], awning=(.10, .07, .05))),
    ("denpo", "L", 221, dict(win="ribbon", wall="paint", skin=(.56, .54, .48), ground=[(0, .4, O), (.4, .6, L_), (.6, 1, P)])),
    ("denpo", "L", 233, dict(win="bars", wall="paint", skin=(.17, .09, .05), ground=[(0, 1, "wood")], awning=(.07, .12, .20))),
    # ------------------------------------------------------------------ 浅草中央通り, on the left (driven to the south)
    ("central", "L", 5, dict(win="punch", wall="paint", skin=(.58, .55, .47), ground=[(0, .55, Z), (.55, 1, P)], trim=(.05, .042, .036))),
    ("central", "L", 12, dict(win="balcony", wall="paint", skin=(.55, .51, .43), ground=[(0, .6, "wood"), (.6, 1, L_)], awning=(.09, .06, .045))),
    ("central", "L", 26, dict(win="punch", wall="paint", skin=(.50, .49, .45), ground=[(0, 1, O)], awning=(.05, .17, .09), corner=O)),
    ("central", "L", 33, dict(win="punch", wall="tile", skin=(.32, .10, .065), ground=[(0, .7, O), (.7, 1, L_)], awning=(.26, .32, .37))),
    ("central", "L", 40, dict(win="slit", wall="tile", skin=(.38, .33, .27), ground=[(0, .3, L_), (.3, 1, P)])),
    ("central", "L", 55, dict(win="ribbon", wall="tile", skin=(.46, .43, .38), ground=[(0, 1, O)], awning=(.06, .05, .048), corner=O)),
    ("central", "L", 59, dict(win="punch", wall="paint", skin=(.60, .55, .44), ground=[(0, 1, P)], awning=(.58, .52, .38))),
    ("central", "L", 62, dict(win="punch", wall="paint", skin=(.52, .52, .50), ground=[(0, 1, P)], awning=(.05, .15, .36))),
    ("central", "L", 66, dict(win="punch", wall="paint", skin=CREAM, ground=[(0, 1, "home")])),
    ("central", "L", 75, dict(win="slit", wall="paint", skin=(.60, .59, .55), ground=[(0, .3, P), (.3, .75, "garage"), (.75, 1, L_)], awning=(.56, .42, .07), corner=W)),
    # ------------------------------------------------------------------ and on the right
    ("central", "R", 26, dict(win="punch", wall="paint", skin=(.44, .43, .40), ground=[(0, .5, Z), (.5, 1, "home")])),
    ("central", "R", 31, dict(win="punch", wall="tile", skin=(.42, .38, .31), ground=[(0, 1, "garage")])),
    ("central", "R", 43, dict(win="ribbon", wall="paint", skin=(.56, .52, .43), ground=[(0, .7, "garage"), (.7, 1, L_)])),
    ("central", "R", 57, dict(win="blank", wall="metal", skin=(.06, .06, .062), ground=[(0, .4, W), (.4, 1, O)])),
    ("central", "R", 64, dict(win="punch", wall="paint", skin=(.50, .48, .43), ground=[(0, 1, Z)])),
    ("central", "R", 67, dict(win="punch", wall="paint", skin=(.60, .59, .55), ground=[(0, 1, Z)], trim=RED)),
    ("central", "R", 75, dict(win="punch", wall="tile", skin=(.40, .36, .31), ground=[(0, .4, O), (.4, 1, P)], corner=O)),
    # south of the arcade (made up)
    ("central", "L", 90, dict(win="ribbon", wall="tile", skin=(.42, .34, .25), ground=[(0, .6, O), (.6, 1, P)], corner=O, flag="v8")),
    ("central", "L", 98, dict(win="bars", wall="paint", skin=WOOD, ground=[(0, 1, "wood")], awning=(.10, .07, .05))),
    ("central", "L", 134, dict(win="punch", wall="paint", skin=(.56, .53, .46), ground=[(0, .5, O), (.5, 1, "wood")], awning=(.18, .05, .035))),
    ("central", "L", 167, dict(win="ribbon", wall="tile", skin=(.45, .42, .36), ground=[(0, .4, O), (.4, .6, L_), (.6, 1, P)], corner=P)),
    ("central", "R", 101, dict(win="punch", wall="tile", skin=(.36, .20, .13), ground=[(0, 1, O)], flag="v0")),
    ("central", "R", 125, dict(win="punch", wall="paint", skin=(.58, .55, .48), ground=[(0, .5, "wood"), (.5, 1, O)], awning=(.07, .12, .20))),
    ("central", "R", 145, dict(win="slit", wall="tile", skin=(.28, .25, .22), ground=[(0, .7, O), (.7, 1, L_)])),
    ("central", "R", 168, dict(win="ribbon", wall="paint", skin=(.55, .53, .49), ground=[(0, .6, P), (.6, 1, L_)], corner=P)),
    # ------------------------------------------------------------------ 雷門通り and the streets round the bridge (made up)
    ("kaminari", "R", 369, dict(stacked=1)),      # across from 雷門: a tower like a pile of houses with sloping roofs, wooden louvres before its glass
    ("kaminari", "L", 324, dict(win="punch", wall="tile", skin=(.47, .36, .25), ground=[(0, .42, O), (.42, .58, L_), (.58, 1, P)], awning=(.34, .07, .05), corner=P, board="gold", flag="v2")),      # and on its other side
    ("kaminari", "L", 352, dict(win="blank", wall="tile", skin=(.56, .54, .49), ground=[(0, 1, G)])),      # beside 雷門: a public building of one storey
    ("kaminari", "R", 252, big("grid", "conc", (.50, .48, .44), SMOKE, "glass", 5.0)),
    ("kaminari", "R", 300, big("ribbon", "tile", (.42, .33, .24), SMOKE, "glass", 5.0)),
    ("kaminari", "R", 226, big("ribbon", "conc", (.52, .50, .46), SMOKE, "glass", 5.0)),
    ("kaminari", "L", 231, big("ribbon", "tile", (.50, .44, .36), SMOKE, "glass", 5.0)),
    ("kaminari", "L", 392, big("curtain", "metal", (.36, .38, .39), SEA, "glass", 5.0)),
    ("kaminari", "L", 430, big("punch", "tile", (.46, .40, .32), SMOKE, "glass", 5.0)),
    ("kaminari", "L", 304, big("grid", "conc", (.55, .53, .48), SMOKE, "glass", 5.0)),
    ("kaminari", "L", 142, big("ribbon", "tile", (.48, .43, .36), SMOKE, "glass", 5.0)),
    ("umamichi", "L", 305, big("piers", "conc", (.56, .51, .41), SMOKE, "arcade", 6.0)),      # the terminus with its department store
    ("edo_n", "R", 32, big("ribbon", "tile", (.44, .36, .28), SMOKE, "glass", 5.0)),
]

# houses that are built as something else: (x, y) within them
STATION = (274, 19)
GATE = (79.0, -95.8, -5.0)            # 雷門: where its middle is, and the heading of its long side in degrees (the outline in PLATEAU)
# 仲見世: the houses along this line, on both sides of it, that are as low as these are its shops (their look is made up)
NAKAMISE = ((81.5, -69.0), (96.4, 112.0))
# the grounds of 伝法院 and 浅草寺: what stands in there is drawn with the slopes of its roofs from the 3D city model, under grey tiles
PRECINCT = [(-97, 104), (-84, 99.4), (-60, 97.5), (36, 97.4), (56, 98), (62, 112), (92, 113), (94, 145), (97, 176), (112, 178), (160, 176), (176, 178), (203, 186), (206, 262), (214, 330),
            (-60, 330), (-52, 262), (-22, 262), (-58, 236), (-92, 216), (-104, 200), (-100, 150)]
PAGODA, HALL, INNER = (48, 233), (112, 291), (104, 215)
# groves in there (a tree every seven metres where nothing stands), and the pond of the garden from the map
GROVES = [[(-94, 106), (-70, 99.6), (-54, 100.2), (-54, 178), (-90, 198), (-98, 150)], [(-32, 100.5), (52, 100.5), (54, 118), (88, 118), (90, 176), (30, 190), (-54, 192), (-54, 178)],
          [(128, 182), (200, 190), (204, 262), (180, 256), (170, 200), (128, 196)], [(20, 260), (60, 262), (62, 330), (14, 330)], [(-50, 200), (20, 204), (20, 236), (-46, 232)]]
# the wall along 伝法院通り, big sandy blocks on both sides of the gate (lines on the plan), and cones joined by bars before it
WALL = [[(-92, 106.4), (-85.6, 103.9), (-79, 102.0), (-71, 100.1), (-59.7, 99.2), (-49.6, 99.0)], [(-32.8, 98.6), (-29.2, 98.4), (5.6, 97.2), (36.6, 97.1)]]
CONES = [[(-59, 98.2), (-50.4, 97.9)], [(-32, 97.6), (-21, 97.2)]]
# trees behind the wall that one sees from the street: x, y, kind, height
TREES = [(-60, 102, "ever", 9.0), (-70, 104, "ginkgo", 12.5), (-80, 106, "ever", 8.0), (-31, 101.5, "ever", 9.5), (-23, 104, "ginkgo", 11.0), (-14, 102.5, "ever", 8.5), (-4, 103, "ever", 9.5), (6, 102.5, "bare", 8.5),
         (15, 103, "ever", 9.0), (24, 101.5, "ever", 8.0), (45, 103, "ginkgo", 10.5)]

# m past its stop line at most where a car gives way at the end of these streets
WAIT = {"central": 1.5}
# The streets which end without a light at another one: who drives past there looks out for a car that comes out of them.
SIDE = ("central", "orange")
# right turns over a wide junction: so many metres straight on first, as a car does that turns round its middle: from, to
DEEP = {("umamichi", "kaminari"): 14.0}
# before the bridge (made up): the light for 馬道通り, its pole and its lamps, stands straight ahead on the corner beside the bridge
LIGHT = ((203.4, -157.8), (201.2, -155.2))

# low walls, fences and the like along the streets: kind, street, s, metres to the left of its middle, to s, more
THINGS = [
    # オレンジ通り: benches before planters, small evergreens, notices on the sidewalk
    *[("bench", "orange", s, d) for s, d in ((9, 5.6), (31, 5.6), (52, 5.6), (100, 5.6), (124, 5.6), (150, 5.6), (24, -5.6), (52, -5.6), (76, -5.6), (112, -5.6), (140, -5.6), (158, -5.6))],
    *[("aboard", "orange", s, d) for s, d in ((4, 6.6), (38, 6.6), (46, 6.6), (57, 6.6), (70, 6.6), (80, 6.6), (99, 6.6), (106, 6.6), (128, 6.6), (146, 6.6), (164, 6.6), (6, -6.4), (13, -6.4), (44, -6.4), (69, -6.4), (79, -6.4), (99, -6.4), (105, -6.4), (117, -6.4))],
    ("cone", "orange", 47, -5.4), ("cone", "orange", 50.5, -5.4), ("cone", "orange", 54, -5.4), ("vending", "orange", 139.6, 7.0, 1), ("vending", "orange", 140.8, 7.0, 3), ("vending", "orange", 48.5, -7.4, 0),
    ("hedge", "orange", 7, 6.6, 13, .8), ("hedge", "orange", 134, -7.2, 144, .8), ("hedge", "orange", 160, -7.2, 174, .8), ("car", "orange", 47.5, -10.5, "hatch", "white"), ("car", "orange", 51.5, -10.5, "kei", "silver"), ("car", "orange", 9, 10.5, "van", "white"),
    ("sign", "orange", 170, 4.7, "nopark", 1), ("sign", "orange", 20, 4.7, "limit30", 1), ("sign", "orange", 84, 4.7, "crossing", 1), ("sign", "orange", 97, -4.7, "crossing", -1), ("sign", "orange", 175.5, 4.7, "tomare", 1),
    ("letterbox", "orange", 92, -6.0), ("tall", "orange", 7.5, 5.0),
    # 伝法院通り: the arch, red posts with lanterns, what stands before the shops
    ("arch", "denpo", 52, 0), ("arch", "denpo", 167.5, 0), *[("redlamp", "denpo", s, d) for s, d in ((64, 3.6), (80, -3.4), (96, 3.6), (112, -3.4), (128, 3.4), (144, -3.2), (160, 3.4), (200, 3.0), (214, -3.0), (228, 3.0), (242, -3.0), (256, 3.0), (270, -3.0))],
    *[("aboard", "denpo", s, d) for s, d in ((86, -3.2), (94, -3.2), (110, -3.4), (127, -3.2), (134, 3.4), (147, -3.2), (153, 3.4), (163, -3.0), (196, 3.0), (203, -3.0), (212, 3.0), (222, 3.0), (248, -3.0))],
    ("bikes", "denpo", 70, -4.6, 79), ("tree", "denpo", 72, -6.4), ("tree", "denpo", 81, -6.2), ("vending", "denpo", 120.5, -4.4, 2),
    # 浅草中央通り: poles with wires, plants, racks of kimonos, bicycles
    *[("pole", "central", s, d, t) for s, d, t in ((10, -3.4, 0), (36, -3.4, 1), (62, -3.4, 0), (92, -3.4, 0), (118, -3.4, 1), (144, -3.4, 0), (170, -3.4, 0))],
    *[("lantern", "central", s, d) for s, d in ((4, 3.3), (24, -3.3), (44, 3.3), (68, -3.3), (100, 3.3), (126, -3.3), (152, 3.3), (176, -3.3))],
    *[("aboard", "central", s, d) for s, d in ((15, 3.2), (27, 3.2), (34, 3.2), (54, 3.2), (61, 3.2), (97, 3.2), (104, -3.2), (124, -3.2), (136, 3.2), (160, 3.2))], ("rack", "central", 63, 3.5), ("rack", "central", 65.5, 3.5), ("bikes", "central", 47, 3.6, 53),
    ("hedge", "central", 5, -3.7, 22, 1.1), ("vending", "central", 68, -3.8, 1), ("cone", "central", 49, -3.2), ("sign", "central", 79, 3.2, "tomare", 1), ("sign", "central", 179, 3.2, "tomare", 1),
    # 雷門通り (made up): rickshaws beside the gate, a letterbox
    ("rickshaw", "kaminari", 325, 9.7), ("rickshaw", "kaminari", 329, 9.7), ("rickshaw", "kaminari", 356, 9.7), ("letterbox", "kaminari", 296, 10.2), ("vending", "kaminari", 112, 12.0, 0), ("letterbox", "umamichi", 262, -9.6),
]

# rows along the kerbs: kind, street, side, from, to, step, metres behind the edge of the carriageway, more
ROWS = [
    # オレンジ通り: slim curved poles with banners, trimmed evergreens, bollards; thick pillars with a light on top at its ends and at the arcade
    ("curved", "orange", 1, 16, 84, 22, .6), ("curved", "orange", 1, 104, 172, 22, .6), ("curved", "orange", -1, 27, 84, 22, .6), ("curved", "orange", -1, 115, 172, 22, .6),
    ("pillar", "orange", 1, 5, 6, 2, .8), ("pillar", "orange", -1, 5, 6, 2, .8), ("pillar", "orange", 1, 87, 88, 2, .8), ("pillar", "orange", -1, 95, 96, 2, .8), ("pillar", "orange", 1, 172, 173, 2, .8), ("pillar", "orange", -1, 173, 174, 2, .8),
    ("shaped", "orange", 1, 11, 84, 11, .9), ("shaped", "orange", 1, 109, 170, 11, .9), ("shaped", "orange", -1, 33, 80, 11, .9), ("shaped", "orange", -1, 122, 172, 11, .9),
    *[("bollard", "orange", e, a, b, 3.0, .35) for e, a, b in ((1, 8, 24), (1, 36, 66), (1, 100, 111), (1, 120, 150), (-1, 8, 20), (-1, 34, 70), (-1, 102, 118), (-1, 126, 170))],
    # 雷門通り and the wide streets (made up): lamps and rails, street trees where no roof covers the sidewalk
    *[("lamp", "kaminari", e, a, 480, 30, .6) for e, a in ((1, 12), (-1, 27))], *[("rail", "kaminari", e, a, b, 3.0, .4) for e in (1, -1) for a, b in ((4, 170), (212, 262), (292, 335), (376, 446))],
    ("ginkgo", "kaminari", -1, 218, 330, 9.5, 1.3, 7.5), ("ginkgo", "kaminari", -1, 376, 446, 9.5, 1.3, 7.5),
    *[("lamp", "umamichi", e, a, 400, 30, .6) for e, a in ((1, 10), (-1, 25))], *[("rail", "umamichi", e, a, b, 3.0, .4) for e in (1, -1) for a, b in ((4, 166), (206, 370))],
    ("ginkgo", "umamichi", 1, 8, 166, 9.5, 1.3, 7.5), ("ginkgo", "umamichi", -1, 8, 166, 9.5, 1.3, 7.5), ("ginkgo", "umamichi", 1, 206, 282, 9.5, 1.3, 7.5),
    *[("lamp", "edo_n", e, a, 190, 30, .6) for e, a in ((1, 28), (-1, 42))], *[("ginkgo", "edo_n", e, 34, 188, 10, 1.4, 8.5) for e in (1, -1)], *[("rail", "edo_n", e, 26, 188, 3.0, .4) for e in (1, -1)],
    *[("ginkgo", "edo_s", e, 22, 100, 10, 1.4, 8.5) for e in (1, -1)], *[("lamp", "edo_s", e, 18, 100, 28, .6) for e in (1, -1)], *[("rail", "edo_s", e, 18, 100, 3.0, .4) for e in (1, -1)],
    *[("ever", "namiki", e, 12, 104, 9, 1.2, 6.5) for e in (1, -1)], *[("lamp", "namiki", e, 14, 104, 28, .6) for e in (1, -1)],
    ("curved", "naka", 1, 14, 118, 22, .6), ("curved", "naka", -1, 25, 118, 22, .6),
]

# zebras without signals: (street, metres along it from the junction it begins at): the one at the arcade of 新仲見世; people cross
# at 仲見世 too, but there is no paint
ZEBRAS = [("orange", 104.0), ("central", 97.0)]
PLAIN = [("denpo", 197.0)]
# red paving, with plain asphalt between: (street, from, to), metres along the line
PAVED_RED = [("orange", 9, 80), ("orange", 99, 176)]


def tree(x, y):
    """What kind of tree a tree of the map is, and how high (made up)."""
    odd = int(abs(x * 7 + y * 13)) % 7
    return ("ever" if odd < 4 else "ginkgo" if odd < 6 else "bare"), 7.0 + odd * 0.5
