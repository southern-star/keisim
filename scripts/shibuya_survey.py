"""渋谷 as a driving video shows it: what the houses and the things along its streets look like, for export_shibuya.py.

The blueprint is one clip of Turing's driving footage (https://tur.ing/driving-footage/, the 2nd of the page), looked at and
described here in words and numbers. Nothing of the video itself is in this repository: no picture is cut out of it, the names on
the shops are made up, people, number plates, posters, advertisements and lettering are not taken over.

How the video was tied to the plan (minutes and seconds of the clip):

    センター街, first block     0:00 (its mouth at the scramble crossing) .. 0:47 (the corner of the street from the department store)
    センター街, second block    0:47 .. 1:30 (the crossing in its middle) .. 2:22 (the corner with the take-away)
    the street to 井の頭通り    2:56 .. 3:27, and what stands across 井の頭通り at its end .. 4:58

What the video does not show is made up, and that is most of the lap: the scramble crossing with its screens, 神宮通り, 井の頭通り, the
street from the department store down to センター街, 宇田川通り and the street behind it, 文化村通り, 道玄坂, the station square. Where the
houses stand, how high they are and how many storeys they have is the 3D city model's, and so are the viaduct of the railway and the
bridge between the two halves of the department store; which corner has a screen, that the tower at 道玄坂下 has a round corner of
silver panels, and that a bronze dog sits on the station square is common knowledge; their colours and sizes are estimates. One house
of the model (the triangle on the left of the first block) is cut into the five fronts that one sees, with heights of my own.

Places are given as (street, side, s): the line of the street (STREETS of export_shibuya.py), L or R of the way it is listed,
metres along it. Colours are linear rgb. ground: what the ground floor consists of, from left to right as one stands before it.
Large houses have pod, top, cut, base and gf instead, as in marunouchi_survey.py."""

from scripts.roppongi_survey import SEA, SKY, SMOKE, big

# m: how large the junctions are at most
RADII = {"X": 21.0, "I": 13.0, "N": 14.0, "K": 9.0, "C": 8.0, "M": 8.5, "S": 9.0, "U": 9.0, "V": 7.0, "W": 9.0, "B": 12.0, "E": 8.0, "D": 12.0}
RADIUS = {}
# street, junction, m: nearer than this the points of the map's line are left out
EASE = [("dogen", "D", 34.0)]

O, W, G, P, L_, N, Z, T, S_ = "food", "wall", "glass", "shop", "lobby", "recess", "shutter", "market", "store"
WHITE, PALE, CREAM, GREY = (.66, .655, .63), (.60, .585, .54), (.60, .54, .42), (.42, .42, .41)
BLACK, BROWN, BRICK = (.045, .044, .046), (.16, .10, .065), (.30, .115, .065)
RED, PINK, BLUE, GREEN, YELLOW = (.40, .055, .045), (.52, .045, .16), (.035, .12, .40), (.045, .26, .11), (.62, .42, .04)

# a house of the model that is several: street, side, metres along it, where it is cut, and how high the pieces are
SPLIT = [("center", "L", 70, (59.5, 66.5, 74.0, 81.0), (24.0, 17.5, 21.0, 14.5, 24.0)), ("center", "L", 133, (133.2,), (21.0, 17.5))]

HOUSES = [
    # ------------------------------------------------------------------ センター街 from the crossing on, on the left
    ("center", "L", 56, dict(win="ribbon", wall="paint", skin=(.60, .585, .53), ground=[(0, 1, S_)], trim=BLUE, corner=S_, neon="blue", stack=4)),      # a long blue front with yellow panels, beige slabs above
    ("center", "L", 63, dict(win="balcony", wall="paint", skin=(.10, .085, .08), ground=[(0, 1, O)], trim=(.05, .045, .045), flag="v0", stack=5)),      # dark, iron rails, red and white signs one over the other
    ("center", "L", 70, dict(win="punch", wall="tile", skin=PALE, ground=[(0, 1, T)], awning=RED, trim=WHITE, flag="v3")),      # a chemist's
    ("center", "L", 77, dict(win="punch", wall="tile", skin=BRICK, ground=[(0, .6, "wood"), (.6, 1, O)], awning=RED, flag="v5")),      # brick, a pub
    ("center", "L", 85, dict(win="ribbon", wall="paint", skin=(.56, .52, .44), ground=[(0, .45, T), (.45, 1, P)], trim=CREAM, awning=(.05, .22, .12), led=("L", .12, .88, 5.0, 9.0, "ad1"), corner=P)),      # open shops under a cream band, a toy front in bright colours
    # ------------------------------------------------------------------ and on the right
    ("center", "R", 47, dict(tower="gate", **big("curtain", "metal", (.20, .21, .22), SEA, "glass", 5.6))),      # the glass corner house with the large screens (works.js)
    ("center", "R", 63, dict(win="blank", wall="paint", skin=CREAM, ground=[(0, .3, L_), (.3, 1, O)], trim=(.42, .20, .05), flag="v1", neon="blue")),
    ("center", "R", 69, dict(win="punch", wall="paint", skin=(.52, .50, .46), ground=[(0, 1, O)], awning=(.10, .06, .045), stack=2)),
    ("center", "R", 81, dict(win="ribbon", wall="metal", skin=(.40, .40, .42), ground=[(0, .4, T), (.4, .55, L_), (.55, 1, O)], trim=(.22, .10, .36), led=("L", .08, .60, 6.0, 12.2, "ad2"), flag="v2", stack=6)),      # pink screens, a karaoke house, toys under a violet band
    ("center", "R", 92, dict(win="curtain", wall="metal", skin=(.045, .20, .10), ground=[(0, .4, Z), (.4, 1, G)], trim=GREEN, corner=G)),      # the green shop at the corner
    # ------------------------------------------------------------------ the second block, on the left
    ("center", "L", 109, dict(win="blank", wall="paint", skin=WHITE, ground=[(0, .7, P), (.7, 1, L_)], disc="orange", corner=P, trim=(.55, .22, .03))),
    ("center", "L", 118, dict(win="blank", wall="paint", skin=(.62, .615, .59), ground=[(0, 1, Z)])),
    ("center", "L", 123.5, dict(win="punch", wall="tile", skin=(.40, .37, .33), ground=[(0, 1, O)], trim=(.60, .27, .03), stack=3)),
    ("center", "L", 130.5, dict(win="ribbon", wall="paint", skin=(.34, .075, .06), ground=[(0, .55, S_), (.55, 1, O)], led=("L", .1, .9, 5.0, 8.4, "ad3"), flag="v4")),
    ("center", "L", 135.5, dict(win="curtain", wall="metal", skin=(.05, .055, .06), ground=[(0, 1, P)], corner=P, awning=BLACK, neon="green")),
    # ------------------------------------------------------------------ and on the right
    ("center", "R", 104.5, dict(win="ribbon", wall="paint", skin=(.62, .58, .50), ground=[(0, 1, P)], corner=P, awning=(.58, .57, .54), trim=WHITE, stack=5)),
    ("center", "R", 112, dict(win="punch", wall="tile", skin=(.54, .49, .40), ground=[(0, 1, O)], awning=(.035, .06, .16), flag="v7")),
    ("center", "R", 117, dict(win="blank", wall="paint", skin=(.07, .06, .05), ground=[(0, 1, O)], trim=(.58, .40, .04))),
    ("center", "R", 122.5, dict(win="blank", wall="paint", skin=WHITE, ground=[(0, 1, P)], disc="blue")),
    ("center", "R", 134.5, dict(win="fins", wall="paint", skin=(.60, .595, .57), ground=[(0, .45, P), (.45, 1, T)], corner=P, awning=(.075, .07, .07), trim=WHITE, flag="v6")),
    # ------------------------------------------------------------------ the third, on the left
    ("center", "L", 156, dict(win="ribbon", wall="paint", skin=PINK, ground=[(0, .4, O), (.4, 1, S_)], corner=O, led=("R", .02, .55, 5.2, 11.0, "ad4"), trim=RED, neon="blue", stack=4)),      # magenta, a screen round its corner
    ("center", "L", 173, dict(win="punch", wall="tile", skin=(.27, .235, .20), ground=[(0, .5, O), (.5, .7, L_), (.7, 1, O)], flag="v1", stack=5)),
    ("center", "L", 183, dict(win="punch", wall="paint", skin=(.55, .50, .41), ground=[(0, 1, O)], trim=(.62, .30, .03), corner=O, flag="v9")),
    ("center", "L", 194, dict(win="ribbon", wall="tile", skin=(.46, .44, .41), ground=[(0, 1, O)], trim=RED, awning=(.05, .20, .10))),
    ("center", "L", 200, dict(win="ribbon", wall="paint", skin=GREY, ground=[(0, .3, O), (.3, .45, L_), (.45, 1, T)], trim=(.62, .38, .04), awning=(.07, .065, .065), corner=P, stack=4)),
    # ------------------------------------------------------------------ and on the right
    ("center", "R", 160, dict(win="ribbon", wall="paint", skin=(.63, .60, .53), ground=[(0, .7, G), (.7, 1, P)], corner=G, trim=(.54, .17, .04), flag="v8")),      # the café in the round corner
    ("center", "R", 171, dict(win="punch", wall="paint", skin=(.56, .52, .43), ground=[(0, .5, O), (.5, 1, O)], trim=YELLOW, stack=6, flag="v0")),
    ("center", "R", 182, dict(win="punch", wall="paint", skin=(.62, .61, .58), ground=[(0, .55, S_), (.55, 1, O)], bands=("b2",), flag="v5")),
    ("center", "R", 190, dict(win="blank", wall="paint", skin=BLACK, ground=[(0, 1, P)], neon="red")),
    ("center", "R", 196, dict(win="slit", wall="tile", skin=(.26, .12, .08), ground=[(0, 1, O)], trim=BROWN)),
    ("center", "R", 203.5, dict(win="punch", wall="paint", skin=WHITE, ground=[(0, 1, P)], corner=P, flag="v7", trim=(.05, .09, .22))),
    # ------------------------------------------------------------------ the corner with the take-away, and the street to 井の頭通り
    ("center_w", "R", 146, dict(win="curtain", wall="metal", skin=(.06, .07, .08), ground=[(0, .75, O), (.75, 1, L_)], corner=O, trim=(.17, .105, .065))),
    ("center_w", "R", 133, dict(win="punch", wall="paint", skin=WHITE, ground=[(0, 1, O)], stack=2)),
    ("center_w", "L", 145, dict(win="blank", wall="paint", skin=(.60, .58, .53), ground=[(0, .5, O), (.5, 1, T)], trim=RED, corner=O, led=("R", .1, .9, 4.2, 6.6, "ad5"))),
    ("yoko", "L", 52, dict(win="punch", wall="conc", skin=(.44, .435, .42), ground=[(0, .55, O), (.55, 1, L_)], led=("L", .15, .85, 6.0, 9.4, "ad1"), flag="v2", trim=RED)),
    ("yoko", "L", 61, dict(win="slit", wall="metal", skin=(.05, .05, .054), ground=[(0, 1, T)], trim=BLACK)),
    ("yoko", "L", 69, dict(win="curtain", wall="metal", skin=(.075, .08, .085), ground=[(0, 1, G)], corner=G)),
    ("yoko", "R", 50, dict(win="fins", wall="metal", skin=(.36, .355, .34), ground=[(0, .5, G), (.5, 1, P)])),
    ("yoko", "R", 61, dict(win="fins", wall="metal", skin=(.30, .30, .30), ground=[(0, 1, P)])),
    ("yoko", "R", 68, dict(win="curtain", wall="metal", skin=(.20, .24, .26), ground=[(0, 1, G)], corner=G)),
    ("yoko", "L", 4, dict(win="ribbon", wall="tile", skin=(.50, .48, .43), ground=[(0, .7, G), (.7, 1, L_)], corner=G, stack=5)),
    ("yoko", "L", 12, dict(win="punch", wall="tile", skin=(.30, .20, .14), ground=[(0, .6, O), (.6, 1, L_)], stack=5)),
    ("yoko", "L", 21, dict(win="balcony", wall="paint", skin=(.52, .51, .48), ground=[(0, .4, L_), (.4, 1, O)], flag="v3")),
    ("yoko", "L", 29, dict(win="curtain", wall="metal", skin=(.06, .07, .08), ground=[(0, 1, O)], trim=(.17, .105, .065))),
    ("yoko", "R", 14, dict(win="ribbon", wall="paint", skin=GREY, ground=[(0, .3, Z), (.3, .5, L_), (.5, 1, P)], corner=P, trim=(.05, .05, .055), stack=5)),
    # across 井の頭通り
    ("ino", "R", 173, dict(win="blank", wall="paint", skin=(.62, .60, .57), ground=[(0, .8, G), (.8, 1, L_)], corner=G, waves=1)),      # a wall of red and white waves over glass doors
    ("ino", "R", 158, dict(win="ribbon", wall="paint", skin=(.64, .635, .61), ground=[(0, .5, Z), (.5, 1, P)], led=("L", .06, .94, 4.4, 7.6, "ad2"))),
    ("ino", "R", 192, dict(win="curtain", wall="metal", skin=(.10, .19, .17), ground=[(0, .55, P), (.55, 1, L_)], corner=P, trim=BLUE, awning=(.26, .10, .05), flag="v6")),
    ("ino", "R", 216, big("curtain", "metal", (.13, .20, .19), SEA, "glass", 5.0)),
    ("ino", "R", 250, big("ribbon", "tile", (.50, .47, .41), SMOKE, "glass", 5.0)),
    # ------------------------------------------------------------------ the two halves of the department store (made up from here on)
    ("jingu", "L", 60, big("piers", "conc", (.64, .625, .58), SMOKE, "glass", 5.5)),
    ("jingu", "L", 125, big("ribbon", "conc", (.66, .645, .60), SMOKE, "glass", 5.5)),
    ("jingu", "L", 144, big("piers", "conc", (.58, .56, .52), SMOKE, "glass", 5.0)),
    ("jingu", "R", 35, dict(tower="long", **big("ribbon", "metal", (.46, .47, .47), SMOKE, "glass", 5.2))),      # along the crossing, screens on the corner cut off (works.js)
    ("jingu", "R", 70, big("curtain", "metal", (.30, .33, .35), SEA, "glass", 5.0)),
    ("jingu", "R", 84, big("ribbon", "tile", (.46, .37, .27), SMOKE, "glass", 5.0)),
    ("jingu", "R", 104, dict(win="ribbon", wall="paint", skin=PALE, ground=[(0, .4, P), (.4, .55, L_), (.55, 1, G)], trim=(.05, .14, .34), flag="v7")),
    ("jingu", "R", 120, big("curtain", "metal", (.16, .17, .18), SEA, "glass", 5.0)),
    ("jingu", "R", 147, big("grid", "conc", (.55, .54, .50), SMOKE, "glass", 5.5)),
    # ------------------------------------------------------------------ the street from there down to センター街
    ("ikea", "R", 9, big("curtain", "metal", (.085, .09, .10), SMOKE, "glass", 5.2)),
    ("ikea", "R", 24, dict(win="punch", wall="tile", skin=(.42, .38, .31), ground=[(0, .7, O), (.7, 1, L_)], stack=3)),
    ("ikea", "R", 33, dict(win="ribbon", wall="paint", skin=(.62, .58, .50), ground=[(0, 1, P)], corner=P)),
    # ------------------------------------------------------------------ 井の頭通り
    ("ino", "L", 105, dict(win="curtain", wall="metal", skin=(.12, .125, .13), ground=[(0, .7, P), (.7, 1, L_)], corner=P, flag="v3")),
    ("ino", "L", 127, dict(win="ribbon", wall="tile", skin=(.50, .30, .17), ground=[(0, .6, O), (.6, 1, L_)], corner=O, stack=5)),
    ("ino", "L", 144, dict(win="slit", wall="paint", skin=(.60, .59, .56), ground=[(0, .3, P), (.3, .45, L_), (.45, 1, P)], trim=(.05, .05, .055))),
    ("ino", "R", 82, big("curtain", "metal", (.22, .25, .27), SEA, "glass", 5.2)),
    ("ino", "R", 114, dict(win="punch", wall="tile", skin=(.55, .50, .41), ground=[(0, .5, O), (.5, 1, P)], corner=P, flag="v1")),
    ("ino", "R", 137, dict(win="ribbon", wall="paint", skin=(.40, .17, .10), ground=[(0, .4, P), (.4, .55, L_), (.55, 1, P)], corner=P, stack=4)),
    ("ino", "L", 204, dict(win="curtain", wall="metal", skin=(.18, .20, .22), ground=[(0, .3, L_), (.3, 1, G)], corner=G)),
    ("ino", "L", 218, dict(win="ribbon", wall="tile", skin=(.44, .42, .38), ground=[(0, .5, P), (.5, 1, L_)], corner=P, flag="v8")),
    # ------------------------------------------------------------------ 宇田川通り and behind it
    ("uda_s", "L", 6, dict(win="punch", wall="tile", skin=(.36, .22, .15), ground=[(0, .4, O), (.4, .6, L_), (.6, 1, P)], corner=P, stack=5)),
    ("uda_s", "L", 20, dict(win="ribbon", wall="paint", skin=(.60, .57, .49), ground=[(0, .5, O), (.5, 1, O)], corner=O, awning=(.05, .12, .26))),
    ("uda_s", "R", 14, dict(win="slit", wall="paint", skin=(.30, .31, .33), ground=[(0, .4, P), (.4, .6, L_), (.6, 1, O)], corner=O, trim=(.56, .20, .05), flag="v2")),
    ("uda_s", "R", 45, big("ribbon", "conc", (.54, .51, .45), SMOKE, "glass", 5.0)),
    ("uda_s", "L", 38, dict(win="punch", wall="paint", skin=(.24, .25, .27), ground=[(0, 1, O)], corner=O, trim=(.05, .05, .055))),
    ("uda_s", "L", 48, big("grid", "conc", (.50, .48, .44), SMOKE, "glass", 5.0)),
    ("uda_s", "L", 65, dict(win="balcony", wall="tile", skin=(.50, .43, .33), ground=[(0, .4, L_), (.4, 1, P)], corner=P)),
    ("uda_s", "R", 63, big("curtain", "metal", (.40, .41, .42), SKY, "glass", 5.0)),
    ("center_w", "L", 90, dict(win="punch", wall="paint", skin=(.56, .52, .44), ground=[(0, .35, O), (.35, .6, P), (.6, 1, O)], corner=O, stack=3, flag="v4")),
    ("center_w", "L", 100, dict(win="balcony", wall="paint", skin=(.52, .50, .46), ground=[(0, .4, L_), (.4, 1, O)])),
    ("center_w", "L", 110, dict(win="punch", wall="tile", skin=(.32, .13, .08), ground=[(0, .6, O), (.6, 1, Z)], awning=(.40, .22, .05))),
    ("center_w", "L", 130, dict(win="curtain", wall="metal", skin=(.18, .20, .22), ground=[(0, .3, P), (.3, .5, L_), (.5, 1, P)])),
    ("center_w", "R", 96, dict(win="punch", wall="tile", skin=(.46, .42, .36), ground=[(0, .3, O), (.3, .6, Z), (.6, 1, O)], corner=O)),
    ("center_w", "R", 116, dict(win="ribbon", wall="paint", skin=(.58, .57, .53), ground=[(0, .5, O), (.5, 1, P)], flag="v9")),
    # ------------------------------------------------------------------ 文化村通り down to 道玄坂下
    ("bunka", "L", 81, big("curtain", "metal", (.26, .28, .30), SEA, "glass", 5.0)),
    ("bunka", "L", 93, dict(win="ribbon", wall="tile", skin=(.56, .53, .47), ground=[(0, .7, P), (.7, 1, L_)], stack=6, flag="v0")),
    ("bunka", "L", 101, dict(win="slit", wall="metal", skin=(.09, .09, .10), ground=[(0, .7, O), (.7, 1, L_)], flag="v5")),
    ("bunka", "L", 108, dict(win="ribbon", wall="tile", skin=(.50, .48, .43), ground=[(0, .7, G), (.7, 1, L_)], corner=G, trim=(.05, .16, .34))),
    ("bunka", "L", 135, dict(win="ribbon", wall="paint", skin=GREY, ground=[(0, .6, P), (.6, .8, L_), (.8, 1, O)], corner=P, trim=(.10, .11, .13), awning=(.055, .06, .075), led=("L", .30, .72, 7.0, 13.0, "ad3"))),
    ("bunka", "L", 150, dict(win="punch", wall="paint", skin=CREAM, ground=[(0, 1, O)], corner=O, stack=2)),
    ("bunka", "L", 158, dict(win="punch", wall="tile", skin=(.33, .23, .17), ground=[(0, .6, O), (.6, 1, L_)], flag="v7", stack=5)),
    ("bunka", "L", 166, dict(win="curtain", wall="metal", skin=(.34, .35, .36), ground=[(0, .7, G), (.7, 1, L_)], stack=6)),
    ("bunka", "L", 180, big("ribbon", "conc", (.58, .56, .51), SMOKE, "glass", 5.0)),
    ("bunka", "L", 206, big("curtain", "metal", (.20, .21, .23), SEA, "glass", 5.0)),
    ("bunka", "L", 222, dict(win="punch", wall="tile", skin=(.42, .19, .11), ground=[(0, 1, O)], stack=5, flag="v1")),
    ("bunka", "L", 228, dict(win="ribbon", wall="paint", skin=(.62, .60, .55), ground=[(0, 1, P)], corner=P, led=("L", .1, .9, 6.0, 11.0, "ad5"))),
    ("bunka", "R", 66, dict(win="punch", wall="paint", skin=(.55, .51, .43), ground=[(0, .4, O), (.4, .55, L_), (.55, 1, O)], corner=O, stack=6)),
    ("bunka", "R", 79, dict(win="ribbon", wall="tile", skin=(.30, .27, .24), ground=[(0, .6, O), (.6, 1, L_)], flag="v4", stack=6)),
    ("bunka", "R", 87, dict(win="curtain", wall="metal", skin=(.15, .22, .25), ground=[(0, .65, P), (.65, 1, L_)], flag="v8")),
    ("bunka", "R", 100, dict(win="ribbon", wall="paint", skin=(.58, .55, .48), ground=[(0, .3, O), (.3, .45, L_), (.45, .75, P), (.75, 1, O)], trim=(.13, .16, .20), stack=5)),
    ("bunka", "R", 120, big("piers", "conc", (.52, .49, .44), SMOKE, "glass", 5.5)),
    ("bunka", "R", 165, dict(tower="round", **big("piers", "conc", (.60, .595, .57), SMOKE, "glass", 5.2))),      # the fashion house with a silver cylinder at its corner (works.js)
    ("bunka", "R", 180, dict(tower="with", **big("curtain", "metal", (.24, .26, .28), SEA, "glass", 5.2))),
    # ------------------------------------------------------------------ 道玄坂 and the crossing's other corners
    ("dogen", "L", 85, big("ribbon", "tile", (.40, .30, .22), SMOKE, "glass", 5.0)),
    ("dogen", "R", 235, dict(tower="corner", **big("ribbon", "conc", (.52, .50, .46), SMOKE, "glass", 5.2))),      # a screen on its corner cut off (works.js)
    ("dogen", "R", 209, dict(win="punch", wall="tile", skin=(.45, .43, .39), ground=[(0, .6, O), (.6, 1, L_)], stack=3)),
    ("dogen", "R", 180, dict(win="ribbon", wall="paint", skin=(.60, .55, .44), ground=[(0, .5, O), (.5, 1, P)], trim=(.05, .14, .34), stack=4)),
    ("dogen", "R", 170, dict(win="blank", wall="paint", skin=(.40, .10, .07), ground=[(0, .5, O), (.5, 1, O)], flag="v3")),
    ("dogen", "R", 148, dict(win="curtain", wall="metal", skin=(.24, .26, .28), ground=[(0, .7, G), (.7, 1, L_)], stack=6)),
]

# the bridge between the two halves of the department store: it is drawn as the bridge it is, not as a house in the street
OVERPASS = (122.5, 32.0)

# s: how long it is green at the junctions where everybody walks at once
GREEN_TIME = {"X": 27.0, "I": 21.0, "N": 21.0, "D": 21.0}
# m: the streets that have no sidewalk, and how much of them is left to the cars
NARROW = {"ikea": 4.0, "uda_s": 4.2, "center_w": 4.2}
# street, from, to, metres to the houses: there is no kerb, people and cars share one level
FLUSH = [("center", 24, 999, 7.0), ("ikea", 9, 999, 6.0), ("yoko", 9, 86, 6.5), ("center_w", 92, 999, 6.0)]
# street, from, to, metres on either side: laid with bricks; and their colour (the video: reddish grey in センター街, grey in the street beside it)
BRICKS = [("center", 26.5, 999, 9.0), ("ikea", 9, 999, 8.0), ("yoko", 9, 86, 8.0), ("center_w", 92, 999, 8.0)]
TINT = {"center": 1.0, "ikea": .75, "yoko": .25, "center_w": .4}
# white crosses on the bricks where lanes for people on foot meet the street: street, metres along it
CROSSES = [("center", 118), ("center", 160)]
# an island south of the crossing between the lanes from the bus stops and those to them (made up)
ISLES = [[(122.6, -103), (136.6, -104), (131.0, -122), (127.6, -150), (113.2, -150), (112.6, -138), (116.4, -121)]]
# the station square: paved, a dog of bronze on a pedestal (x, y, heading), trees in round beds and benches
PLAZA = [[(136, -90), (184, -90), (187, -200), (133, -200), (136, -150)], [(180, -85), (262, -75), (262, -88), (230, -95), (186, -102)]]
DOG = (149.5, -124.0, 2.6)
GREEN = [(-83.4, 95.0)]               # the police box stands on a small green island there (map and model)

# zebras, from kerb to kerb: ends of the middle line, half their width. The map has them; one diagonal is painted at the great crossing, two at the others
PAINTED = {
    "X": [((113.5, -64), (110.5, -88), 2.9), ((136.5, -58.6), (157.5, -63), 2.8), ((156.0, -93), (158.0, -70), 2.5), ((116.5, -89.5), (147.5, -96.5), 2.9), ((151, -92.5), (130.5, -63.2), 2.6)],
    "I": [((152, 15.4), (176, 13.8), 2.0), ((154, 44), (177, 44), 2.0), ((148.4, 20), (149, 35), 2.0), ((155.5, 36.6), (174.5, 13.4), 1.7), ((153.5, 15.4), (175.5, 39.6), 1.7)],
    "N": [((151, 87.5), (175, 87.5), 2.0), ((153, 119.8), (175, 119.4), 2.0), ((150, 117), (150, 88), 2.0), ((154, 118), (173.5, 89), 1.7), ((154, 89), (173.5, 118), 1.7)],
    "D": [((21, -73.6), (43, -59.4), 2.0), ((46, -59), (48.2, -86), 2.0), ((23.4, -72.5), (29.8, -94), 2.0)],
    "S": [((-17.4, 56.4), (-26, 59.6), 1.7), ((-30.6, 60), (-26.4, 72), 1.7)], "U": [((-60.4, 79), (-66.6, 86), 1.6)], "W": [((-112.6, 68), (-119, 56), 1.6)], "K": [((69.6, 53), (65.4, 39), 1.8)]}
ZEBRAS = []

# lights that would hang beside the one for another street: node, phase, where it came to hang, the pole, the head. At 道玄坂下 the two
# streets that meet at an acute angle saw each other's red (made up: 道玄坂's stands on the right)
LIGHTS = [("D", 0, (48.97, -68.52), (47.6, -87.3), (46.6, -83.9))]
# the lanes that come out on another street without a light: no 止まれ there. The map has none, and whether the
# video shows any was not noted; those that the program puts by itself were guesses, and before them KeiPilot stopped as it should and then did not set off again, for up to 47 s
OPEN = [("ikea", "C"), ("yoko", "M"), ("uda_s", "W"), ("yoko", "S")]
# m on both sides of the way round a corner that stay carriageway, and where. KeiPilot cuts corners by up to 1 m, at C by up to 1.5 m:
# there the pavement came within 1.4 m of that way, and it touched people walking on it
TURN = {"C": 2.7, **dict.fromkeys("MWKSUV", 2.1)}
# the same everywhere else: the outline of the station square, drawn by hand, came within 0.6 m of a lane, and the cars stood before those
# who waited there, in the middle of the scramble crossing, while the others had green
CLEAR = 1.75
# corners where other streets open too, though nothing drives there: KeiPilot is told to turn, as a navigator would say it (told to go
# straight on, with the point beyond the block, it cut the corner after a stop or turned too late)
CORNERS = ["V"]
# m past its stop line at most where a car gives way at the end of these streets
WAIT = {"yoko": 1.0, "ikea": 1.0, "uda_s": 1.0}
# the streets which end without a light at another one: who drives past there looks out for a car that comes out of them
SIDE = ("yoko", "ikea", "uda_s")

# single things along the streets: kind, street, s, metres to the left of its middle, more
THINGS = [
    # センター街: vans that deliver, half on the paving of the sides; posts of the hydrants, drums with posters round the lamps, boards
    ("car", "center", 77, 3.7, "van", "white"), ("car", "center", 125, -3.9, "van", "white"), ("car", "center", 170, 3.8, "van", "silver"), ("car", "center", 194, -3.8, "van", "white"),
    ("car", "yoko", 62, 3.9, "van", "white"),
    *[("hydrant", "center", s, d) for s, d in ((68, -4.0), (139, 4.2), (187, -4.2))],
    *[("aboard", "center", s, d) for s, d in ((61, 4.6), (64, -4.8), (71, 4.6), (82, -4.8), (87, 4.6), (111, -4.6), (118, -4.6), (122, 4.8), (131, 4.8), (158, -4.6), (168, -4.6), (174, 4.6), (180, 4.6), (184, -4.4), (198, 4.8))],
    ("vending", "center", 58.2, 4.9, 1), ("vending", "center", 59.4, 4.9, 3), ("vending", "center", 116, 5.4, 0), ("cone", "center", 80.5, 3.4), ("cone", "center", 173.5, 3.5),
    ("sign", "center", 208.5, 4.0, "leftonly", 1), ("sign", "center", 30, 4.6, "noentry", -1), ("sign", "center", 92, 3.6, "limit30", 1), ("sign", "center_w", 92, 3.6, "noentry", -1),
    *[("aboard", "yoko", s, d) for s, d in ((50, 4.4), (55, 4.4), (60, -4.6), (20, 4.4))], ("hydrant", "yoko", 57, -4.2),
    *[("aboard", "center_w", s, d) for s, d in ((88, 3.6), (95, -3.6), (112, 3.6), (120, -3.6), (133, -3.6), (142, 3.4))], ("bikes", "center_w", 122, 3.3, 127),
    *[("aboard", "uda_s", s, d) for s, d in ((8, 3.2), (22, 3.2), (38, 3.4))], ("vending", "uda_s", 17, -3.6, 2), ("bikes", "uda_s", 43, 3.0, 49),
    # the wide streets (made up)
    ("letterbox", "jingu", 58, -11.0), ("letterbox", "bunka", 170, 8.6), ("letterbox", "dogen", 236, 11.4), ("stop", "jingu", 62, 9.6), ("stop", "jingu", 50, -9.4),
    ("vending", "bunka", 147.6, 9.4, 0), ("bikes", "ino", 58, -7.0, 66), ("bikes", "bunka", 122, -8.0, 130), ("hedge", "bunka", 190, -8.4, 200, .8),
]

# rows along the kerbs: kind, street, side, from, to, step, metres behind the edge of the carriageway, more
ROWS = [
    # センター街 and the street beside it: white posts with pairs of round lanterns, banners on both sides
    *[("globe", "center", e, a, b, 24, .55) for e, a, b in ((1, 40, 96), (-1, 52, 96), (1, 114, 146), (-1, 126, 146), (1, 156, 212), (-1, 168, 212))], *[("globe", "yoko", e, a, 84, 24, .5) for e, a in ((1, 14), (-1, 60))],
    ("globe", "ikea", 1, 14, 50, 24, .3), ("globe", "center_w", 1, 96, 150, 26, .3),
    # rails at the kerbs of the others, lamps
    *[("rail", "ino", e, a, b, 3.0, .35) for e, a, b in ((1, 16, 62), (-1, 16, 118), (1, 90, 178), (-1, 134, 162), (-1, 182, 230))], *[("lamp", "ino", e, a, 230, 28, .55) for e, a in ((1, 24), (-1, 38))],
    *[("rail", "jingu", e, a, b, 3.0, .4) for e in (1, -1) for a, b in ((30, 96), (134, 172), (208, 270))], *[("lamp", "jingu", e, a, 270, 30, .6) for e, a in ((1, 34), (-1, 46))],
    *[("rail", "dogen", e, a, b, 3.0, .4) for e, a, b in ((1, 4, 176), (-1, 4, 172), (1, 210, 272), (-1, 212, 270))], *[("lamp", "dogen", e, a, 272, 28, .6) for e, a in ((1, 12), (-1, 26))],
    *[("rail", "bunka", e, a, b, 3.0, .4) for e, a, b in ((1, 4, 30), (1, 68, 118), (1, 144, 244), (-1, 4, 30), (-1, 72, 118), (-1, 144, 240))], *[("lamp", "bunka", e, a, 244, 28, .55) for e, a in ((1, 14), (-1, 28))],
    *[("rail", "oyama", e, 27, 58, 3.0, .4) for e in (1, -1)], *[("lamp", "oyama", e, 32, 130, 30, .6) for e in (1, -1)],
    ("zelkova", "bunka", 1, 72, 116, 9, 1.0, 7.0), ("zelkova", "bunka", 1, 146, 236, 9, 1.0, 7.0), ("zelkova", "bunka", -1, 146, 232, 9, 1.0, 7.0), ("zelkova", "dogen", 1, 8, 170, 9, 1.1, 7.5), ("zelkova", "dogen", -1, 8, 168, 9, 1.1, 7.5),
    ("zelkova", "koen", 1, 24, 88, 9, 1.0, 7.5), ("zelkova", "koen", -1, 24, 88, 9, 1.0, 7.5),
]
# round the dog on the square (made up): x, y, kind, height
TREES = [(156, -112, "ever", 7.5), (163, -121, "bare", 8.5), (154, -135, "ever", 8.0), (146, -142, "bare", 8.0), (166, -140, "ever", 7.0), (158, -104, "bare", 7.5)]


def tree(x, y):
    """What kind of tree a tree of the map is, and how high (made up): zelkovas with the last of their leaves along 神宮通り."""
    return ("zelkova" if x < 175 and y > -60 else "ever"), 7.5 + int(abs(x * 7 + y * 13)) % 4 * 0.6
