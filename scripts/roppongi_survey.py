"""六本木 as driving videos show it: what the houses and the things along the slopes look like, for export_roppongi.py.

The blueprint is four clips of Turing's driving footage (https://tur.ing/driving-footage/, the 17th, 18th, 46th and 55th of the
page), looked at and described here in words and numbers. Nothing of the video itself is in this repository: no picture is cut
out of it, the names on the shops are made up, people, number plates, posters and lettering are not taken over.

How the videos were tied to the plan (minutes:seconds; most of it runs at double speed):

    the back street      clip 55 at 0:04 (behind the round tower) .. 0:13 (zebra) .. 0:30 (hoarding) .. 0:56 (its lower end)
    芋洗坂, its top      clip 55 at 0:59 .. 1:08, clip 17 at 11:06 .. 11:24
    饂飩坂               clip 55 at 1:12 .. 1:20, clip 17 at 11:28 .. 11:39
    外苑東通り           clip 55 at 1:22 .. 1:36, clip 17 at 11:46 .. 12:04, clip 18 at 1:03 .. 1:30
    六本木通り           clip 17 at 12:06 (the big crossing) .. 12:52 (六丁目), seen on the left; the right side from across it
    けやき坂             clip 17 at 0:32 (its upper end) .. 0:57 (its lower end)

What the videos do not show is made up: テレビ朝日通り, 芋洗坂 below its top, 桜坂, the ring road, 六本木通り east of the big crossing, the
plaza over the tunnel, the backs of the houses, and everything behind the first row. The deck and the pillars of the expressway
are in no open data: their line is the map's, their shape is made up after the video.

Places are given as (street, side, s): the line of the street (STREETS of export_roppongi.py), L or R of the way it is listed,
metres along it. Colours are linear rgb. ground: what the ground floor consists of, from left to right as one stands before it.
Large houses have pod, top, cut, base and gf instead, as in marunouchi_survey.py."""

RADII = {"V": 7.5, "Y": 9.0, "U": 13.0, "B": 14.0, "K": 16.0}
RADIUS = {}

O, W, G, S, P, L_, N, Z = "food", "wall", "glass", "store", "shop", "lobby", "recess", "shutter"
DARK, SMOKE, SEA, SKY = (0.055, 0.058, 0.062), (0.075, 0.085, 0.095), (0.10, 0.145, 0.16), (0.13, 0.19, 0.24)
STONE, SAND, WHITE, BRICK = (0.46, 0.44, 0.40), (0.52, 0.45, 0.35), (0.64, 0.63, 0.59), (0.42, 0.205, 0.115)


def big(win, wall, col, pane=SMOKE, base="stone", gf=5.0, top=None, cut=0):
    return dict(pod=(win, wall, col, pane), top=top or (win, wall, col, pane), cut=cut, base=base, gf=gf)


HOUSES = [
    # ------------------------------------------------------------------ the back street behind 六本木通り, on the left
    ("back", "L", 30, dict(win="blank", wall="conc", skin=(.42, .41, .385), ground=[(0, 1, W)])),
    ("back", "L", 58, dict(win="blank", wall="tile", skin=(.40, .37, .32), ground=[(0, 1, W)])),
    ("back", "L", 109, big("curtain", "metal", (0.36, 0.38, 0.39), SEA, "stone", 5.0)),
    ("back", "L", 131, dict(win="blank", wall="metal", skin=(.05, .05, .055), ground=[(0, 1, O)], trim=(.60, .26, .03))),
    ("back", "L", 139, dict(win="blank", wall="paint", skin=(.10, .085, .07), ground=[(0, .7, O), (.7, 1, N)], awning=(.36, .05, .03), flag="v1")),
    ("back", "L", 149, dict(win="ribbon", wall="metal", skin=(.13, .13, .135), ground=[(0, .4, N), (.4, 1, W)])),
    ("back", "L", 159, dict(win="curtain", wall="metal", skin=(.045, .05, .055), ground=[(0, .6, G), (.6, 1, L_)])),
    ("back", "L", 175, dict(win="balcony", wall="paint", skin=(.56, .54, .50), ground=[(0, .5, L_), (.5, 1, "garage")])),
    ("back", "L", 205, dict(win="slab", wall="paint", skin=(.55, .53, .48), ground=[(0, .3, "garage"), (.3, .6, W), (.6, .8, L_), (.8, 1, Z)])),
    ("back", "L", 229, dict(win="curtain", wall="metal", skin=(.17, .105, .065), ground=[(0, .3, P), (.3, .55, O), (.55, 1, G)], awning=(.40, .055, .05))),
    ("back", "L", 266, big("curtain", "metal", (0.40, 0.41, 0.41), SEA, "glass", 5.0)),
    ("back", "L", 293, dict(win="ribbon", wall="tile", skin=(.14, .13, .125), ground=[(0, .65, S), (.65, 1, L_)])),
    ("back", "L", 308, dict(win="curtain", wall="metal", skin=(.06, .06, .065), ground=[(0, 1, P)])),
    ("back", "L", 317, dict(win="punch", wall="paint", skin=(.40, .43, .45), ground=[(0, .35, Z), (.35, 1, O)], stack=3)),
    # ------------------------------------------------------------------ and on the right
    ("back", "R", 74, big("piers", "conc", (0.44, 0.42, 0.38), SMOKE, "glass", 5.0, ("curtain", "metal", (0.36, 0.38, 0.40), SEA), 22)),
    ("back", "R", 106, dict(win="punch", wall="paint", skin=(.23, .062, .048), ground=[(0, .6, W), (.6, 1, O)], board="blue")),
    ("back", "R", 123, dict(win="slit", wall="tile", skin=(.13, .055, .045), ground=[(0, .7, "niche"), (.7, 1, O)], awning=(.20, .04, .045))),
    ("back", "R", 139, dict(win="curtain", wall="metal", skin=(.11, .115, .12), ground=[(0, .55, O), (.55, 1, P)], awning=(.03, .055, .16))),
    ("back", "R", 153, dict(win="balcony", wall="tile", skin=(.24, .24, .245), ground=[(0, .6, W), (.6, 1, L_)])),
    ("back", "R", 176, dict(win="punch", wall="tile", skin=(.18, .185, .20), ground=[(0, 1, W)])),
    ("back", "R", 186, dict(win="blank", wall="tile", skin=(.055, .06, .075), ground=[(0, .4, W), (.4, 1, O)])),
    ("back", "R", 194, dict(win="punch", wall="tile", skin=(.10, .10, .11), ground=[(0, 1, G)])),
    ("back", "R", 210, dict(win="slit", wall="tile", skin=(.12, .125, .135), ground=[(0, .3, "garage"), (.3, .6, W), (.6, 1, N)])),
    ("back", "R", 232, dict(win="slab", wall="paint", skin=(.58, .57, .53), ground=[(0, .75, "garage"), (.75, 1, L_)])),
    ("back", "R", 262, dict(win="ribbon", wall="paint", skin=(.60, .58, .54), ground=[(0, .3, L_), (.3, 1, "blinds")])),
    ("back", "R", 296, dict(win="punch", wall="tile", skin=(.20, .185, .175), ground=[(0, .5, W), (.5, 1, L_)])),
    ("back", "R", 324, dict(win="punch", wall="tile", skin=(.42, .235, .16), ground=[(0, .4, "garage"), (.4, .7, P), (.7, 1, O)], flag="v5")),
    # ------------------------------------------------------------------ 芋洗坂: what one sees from its top; further down made up
    ("imoarai", "R", 303, dict(win="ribbon", wall="paint", skin=(.60, .60, .57), ground=[(0, 1, P)], flag="v0", corner=P)),
    ("imoarai", "R", 294, dict(win="punch", wall="paint", skin=(.58, .57, .53), ground=[(0, .4, L_), (.4, 1, O)])),
    ("imoarai", "R", 273, dict(win="balcony", wall="paint", skin=(.62, .61, .57), ground=[(0, .3, O), (.3, .5, L_), (.5, 1, P)])),
    ("imoarai", "R", 250, dict(win="ribbon", wall="tile", skin=(.10, .13, .20), ground=[(0, 1, O)], stack=3)),
    ("imoarai", "R", 229, dict(win="punch", wall="tile", skin=(.46, .42, .36), ground=[(0, .3, O), (.3, .6, P), (.6, 1, O)])),
    ("imoarai", "R", 201, dict(win="ribbon", wall="tile", skin=(.38, .27, .18), ground=[(0, .3, "wood"), (.3, .6, O), (.6, 1, S)], flag="v3")),
    ("imoarai", "L", 314, big("grid", "metal", (0.12, 0.12, 0.125), SMOKE, "glass", 5.0)),
    ("imoarai", "L", 295, dict(win="ribbon", wall="metal", skin=(.30, .31, .32), ground=[(0, 1, P)])),
    ("imoarai", "L", 258, dict(win="curtain", wall="metal", skin=(.20, .21, .22), ground=[(0, .4, L_), (.4, 1, G)])),
    # ------------------------------------------------------------------ 饂飩坂 (listed uphill), on the right and on the left
    ("udon", "R", 20, dict(win="ribbon", wall="tile", skin=(.22, .13, .095), ground=[(0, 1, "wood")], trim=(.42, .035, .03), corner=O, stack=2)),
    ("udon", "R", 38, dict(win="ribbon", wall="tile", skin=(.54, .47, .36), ground=[(0, .6, "wood"), (.6, 1, N)])),
    ("udon", "R", 49, dict(win="ribbon", wall="tile", skin=(.50, .45, .37), ground=[(0, .5, Z), (.5, 1, O)])),
    ("udon", "R", 65, dict(win="curtain", wall="metal", skin=(.26, .03, .028), ground=[(0, 1, G)])),
    ("udon", "L", 14, dict(win="punch", wall="paint", skin=(.55, .52, .46), ground=[(0, 1, P)], awning=(.52, .42, .25))),
    ("udon", "L", 18, dict(win="slit", wall="paint", skin=(.50, .49, .46), ground=[(0, .5, Z), (.5, 1, O)], flag="v7")),
    ("udon", "L", 53, dict(win="punch", wall="tile", skin=(.40, .33, .25), ground=[(0, .5, W), (.5, 1, L_)])),
    ("udon", "L", 57, dict(win="blank", wall="paint", skin=(.60, .60, .58), ground=[(0, 1, W)])),
    # ------------------------------------------------------------------ 外苑東通り, on the left (driven to the north-west)
    ("gaien", "L", 79, dict(win="punch", wall="tile", skin=(.46, .43, .38), ground=[(0, .3, S), (.3, .5, L_), (.5, 1, O)], corner=S)),
    ("gaien", "L", 91, dict(win="ribbon", wall="metal", skin=(.35, .35, .34), ground=[(0, 1, "market")], trim=(.03, .30, .45), board="karaoke")),
    ("gaien", "L", 98, dict(win="slit", wall="tile", skin=(.24, .215, .19), ground=[(0, .7, O), (.7, 1, L_)], flag="v3", stack=5)),
    ("gaien", "L", 113, big("piers", "conc", (0.42, 0.41, 0.385), SMOKE, "arcade", 6.0)),
    ("gaien", "L", 129, dict(win="punch", wall="tile", skin=(.34, .33, .32), ground=[(0, .4, Z), (.4, .7, L_), (.7, 1, P)])),
    ("gaien", "L", 141, dict(win="ribbon", wall="tile", skin=(.40, .37, .33), ground=[(0, .5, P), (.5, .7, L_), (.7, 1, O)], stack=7, trim=(.30, .03, .03))),
    ("gaien", "L", 216, dict(win="ribbon", wall="paint", skin=(.62, .61, .58), ground=[(0, 1, S)], corner=S, screen=1)),
    ("gaien", "L", 223, dict(win="punch", wall="metal", skin=(.13, .13, .14), ground=[(0, 1, O)], stack=7)),
    ("gaien", "L", 233, dict(win="curtain", wall="metal", skin=(.30, .32, .33), ground=[(0, .6, P), (.6, 1, L_)])),
    ("gaien", "L", 282, big("curtain", "metal", (0.16, 0.165, 0.17), SMOKE, "glass", 6.0)),
    # ------------------------------------------------------------------ and on the right, across from the end of 饂飩坂
    ("gaien", "R", 12, dict(win="net", wall="conc", skin=(.30, .30, .30), ground=[(0, 1, W)], net=(.23, .23, .235), corner="wall")),
    ("gaien", "R", 43, dict(win="balcony", wall="tile", skin=(.22, .085, .055), ground=[(0, .5, L_), (.5, 1, P)])),
    ("gaien", "R", 50, dict(win="curtain", wall="metal", skin=(.58, .56, .50), ground=[(0, 1, P)])),
    ("gaien", "R", 61, dict(win="curtain", wall="metal", skin=(.05, .16, .17), ground=[(0, 1, S)], board="blue")),
    ("gaien", "R", 95, dict(win="punch", wall="tile", skin=(.15, .10, .08), ground=[(0, 1, O)], stack=5)),
    ("gaien", "R", 101, dict(win="ribbon", wall="tile", skin=(.42, .38, .32), ground=[(0, .7, P), (.7, 1, L_)], board="karaoke")),
    ("gaien", "R", 108, dict(win="slit", wall="metal", skin=(.09, .09, .095), ground=[(0, 1, O)], flag="v6", stack=5)),
    ("gaien", "R", 114, dict(win="punch", wall="tile", skin=(.30, .15, .09), ground=[(0, 1, O)], stack=6)),
    ("gaien", "R", 121, dict(win="ribbon", wall="paint", skin=(.50, .49, .46), ground=[(0, 1, P)])),
    ("gaien", "R", 127, dict(win="punch", wall="tile", skin=(.20, .17, .15), ground=[(0, 1, S)], stack=6)),
    ("gaien", "R", 133, dict(win="curtain", wall="metal", skin=(.24, .25, .26), ground=[(0, 1, P)], corner=P)),
    ("gaien", "R", 210, dict(win="curtain", wall="metal", skin=(.40, .39, .37), ground=[(0, .7, P), (.7, 1, L_)], corner=P, board="blue")),
    # ------------------------------------------------------------------ 六本木通り, on the left (driven to the south-west)
    ("roppongi", "L", 70, big("ribbon", "conc", (0.40, 0.39, 0.37), SMOKE, "stone", 5.0)),
    ("roppongi", "L", 146, dict(win="ribbon", wall="paint", skin=(.55, .50, .47), ground=[(0, .75, P), (.75, 1, L_)], awning=(.52, .13, .16), awn=1.2, corner=P)),
    ("roppongi", "L", 157, dict(win="punch", wall="tile", skin=(.42, .33, .16), ground=[(0, 1, O)], stack=6, trim=(.52, .34, .03))),
    ("roppongi", "L", 177, big("curtain", "metal", (0.10, 0.105, 0.11), SMOKE, "glass", 6.0)),
    ("roppongi", "L", 200, dict(win="punch", wall="tile", skin=(.34, .31, .27), ground=[(0, .5, O), (.5, .7, L_), (.7, 1, P)], stack=6)),
    ("roppongi", "L", 226, big("ribbon", "conc", (0.36, 0.36, 0.355), SMOKE, "glass", 5.0)),
    ("roppongi", "L", 256, dict(win="punch", wall="tile", skin=(.48, .43, .35), ground=[(0, .6, "garage"), (.6, 1, L_)])),
    ("roppongi", "L", 300, dict(win="slit", wall="tile", skin=(.09, .09, .095), ground=[(0, 1, L_)])),
    ("roppongi", "L", 309, dict(win="ribbon", wall="tile", skin=(.30, .22, .16), ground=[(0, .65, "wood"), (.65, 1, L_)], stack=7, trim=(.34, .05, .03))),
    ("roppongi", "L", 319, dict(win="curtain", wall="metal", skin=(.17, .18, .19), ground=[(0, 1, O)], flag="v2")),
    ("roppongi", "L", 552, big("ribbon", "metal", (0.40, 0.41, 0.41), SEA, "glass", 5.0)),
    ("roppongi", "L", 602, big("grid", "conc", (0.52, 0.50, 0.46), SMOKE, "stone", 5.0)),
    # ------------------------------------------------------------------ and on the right, seen from across it
    ("roppongi", "R", 157, dict(win="punch", wall="metal", skin=(.13, .14, .17), ground=[(0, 1, O)], stack=5)),
    ("roppongi", "R", 164, dict(win="ribbon", wall="tile", skin=(.36, .35, .33), ground=[(0, 1, P)], board="blue")),
    ("roppongi", "R", 178, dict(win="curtain", wall="metal", skin=(.18, .19, .20), ground=[(0, .6, S), (.6, 1, L_)], stack=6)),
    ("roppongi", "R", 226, big("ribbon", "conc", (0.50, 0.48, 0.44), SMOKE, "stone", 5.0)),
    ("roppongi", "R", 254, big("curtain", "metal", (0.24, 0.25, 0.26), SEA, "glass", 6.0)),
    ("roppongi", "R", 273, dict(win="punch", wall="paint", skin=(.56, .55, .52), ground=[(0, .7, S), (.7, 1, L_)])),
    ("roppongi", "R", 325, dict(win="blank", wall="metal", skin=(.13, .13, .14), ground=[(0, 1, "market")], board="karaoke", trim=(.40, .06, .20), stack=6)),
    ("roppongi", "R", 382, big("ribbon", "conc", (0.44, 0.43, 0.41), SMOKE, "glass", 5.0)),
    ("roppongi", "R", 415, dict(win="curtain", wall="metal", skin=(.20, .21, .22), ground=[(0, 1, P)])),
    ("roppongi", "R", 430, dict(win="punch", wall="tile", skin=(.44, .38, .30), ground=[(0, .6, P), (.6, 1, L_)])),
    ("roppongi", "R", 455, dict(win="ribbon", wall="tile", skin=(.30, .28, .26), ground=[(0, 1, P)])),
    ("roppongi", "R", 480, dict(win="curtain", wall="metal", skin=(.12, .13, .14), ground=[(0, 1, G)])),
    ("roppongi", "R", 588, big("piers", "conc", (0.50, 0.47, 0.42), SMOKE, "stone", 5.0)),
    ("roppongi", "R", 630, big("ribbon", "conc", (0.50, 0.48, 0.44), SMOKE, "colonnade", 6.0)),
    # ------------------------------------------------------------------ けやき坂 (driven to the east)
    ("keyaki", "L", 150, big("ribbon", "conc", (0.50, 0.47, 0.41), SEA, "stone", 5.0, ("curtain", "metal", (0.33, 0.36, 0.39), SEA), 40)),
    ("keyaki", "L", 203, big("blank", "conc", (0.62, 0.61, 0.57), SMOKE, "stone", 5.0)),
    ("keyaki", "L", 270, big("curtain", "metal", (0.62, 0.62, 0.60), SEA, "glass", 5.0)),
    ("keyaki", "R", 35, big("punch", "tile", (0.52, 0.45, 0.35), DARK, "stone", 6.0)),
    ("keyaki", "R", 90, big("punch", "tile", (0.50, 0.43, 0.33), DARK, "stone", 5.0)),
    ("keyaki", "R", 130, big("grid", "tile", BRICK, SMOKE, "stone", 5.0)),
    ("keyaki", "R", 256, big("grid", "tile", BRICK, SMOKE, "stone", 5.0)),
    ("keyaki", "R", 299, big("grid", "tile", (0.45, 0.24, 0.14), SMOKE, "stone", 5.0)),
    ("keyaki", "R", 314, big("grid", "tile", (0.45, 0.24, 0.14), SMOKE, "stone", 5.0)),
    ("keyaki", "R", 170, big("blank", "conc", SAND, SMOKE, "glass", 5.0)),
    ("keyaki", "R", 357, big("blank", "tile", (0.17, 0.095, 0.06), SMOKE, "glass", 4.5)),
    ("kan3", "R", 264, big("grid", "conc", (0.50, 0.48, 0.44), SMOKE, "stone", 5.0)),
]

# what is not built as a house: the round tower at 六丁目 (glass and pale panels, a wide dark brim), in place of the house there
DRUM = ("roppongi", "L", 435)
# a white tent of folded planes on the square across from 饂飩坂, which the 3D city model lacks: (street, from s, to s, d of its front, of its back)
TENT = ("gaien", 73.0, 90.0, -19.0, -33.0)

# a footbridge over けやき坂 with a planted edge (street, metres along it)
# m past its stop line at most where a car gives way at the end of these streets
WAIT = {"upper": 0.5, "foot": 2.0}
BRIDGE = ("keyaki", 168.0)

# low walls, banks of stone, hoardings and the like along the streets: kind, street, s, metres to the left of its middle, to s, more
THINGS = [
    # the back street
    ("wall", "back", 14, 6.2, 44, 0.9), ("hedge", "back", 14, 5.7, 44, 0.9), ("hedge", "back", 16, -4.6, 52, 0.9), ("hedge", "back", 58, -4.7, 90, 0.8), ("hedge", "back", 76, 5.0, 98, 0.75),
    ("hoarding", "back", 181, 3.5, 195), ("planter", "back", 133.5, 4.1, 137), ("hedge", "back", 165, 3.9, 170, 1.1), ("hedge", "back", 244, 3.8, 252, 1.0), ("planter", "back", 304, 3.5, 311), ("hedge", "back", 277, -3.9, 288, 0.9),
    ("rail", "back", 156, -3.35, 164), ("rail", "back", 183, -3.35, 191), ("rail", "back", 197, -3.35, 202), ("rail", "back", 316, -3.3, 322), ("bikes", "back", 162, 3.5, 165), ("bikes", "back", 312, 3.5, 315),
    ("aboard", "back", 128, 3.3), ("aboard", "back", 142, 3.2), ("aboard", "back", 141, -3.2), ("aboard", "back", 189, -3.3), ("aboard", "back", 226, 3.2), ("aboard", "back", 306, 3.2), ("aboard", "back", 319, 3.2), ("aboard", "back", 330, -3.2),
    ("van", "back", 220, -3.0, "white"), ("truck", "back", 246, -2.9), ("vending", "back", 172, -4.4, 1), ("vending", "back", 173.2, -4.4, 2), ("letterbox", "back", 291, -3.4), ("cone", "back", 168, -3.3), ("cone", "back", 171, -3.3),
    ("tree", "back", 164, -5.6), ("tree", "back", 170, -6.0), ("tree", "back", 206, -3.9), ("tree", "back", 246, 4.8), ("tree", "back", 60, -7.0), ("tree", "back", 80, -6.6), ("tree", "back", 281, -5.4), ("tree", "back", 48, 6.6),
    # where the slopes meet
    ("fence", "foot", 1, -4.0, 14), ("hedge", "foot", 3, 3.7, 14, 0.9), ("tree", "foot", 8, 5.2), ("letterbox", "foot", 3, -4.6), ("rail", "udon", 8, -3.0, 24), ("rail", "udon", 10, 3.0, 30), ("rail", "udon", 34, 3.0, 44),
    ("vending", "udon", 41, 3.7, 0), ("aboard", "udon", 17, 3.1), ("aboard", "udon", 27, -3.2), ("aboard", "udon", 49, -3.0), ("cone", "udon", 72, -3.1),
    # 芋洗坂 (made up below its top)
    *[("aboard", "imoarai", s, d) for s, d in ((62, 3.9), (112, -4.0), (142, -4.0), (172, -4.0), (204, -4.0), (228, 3.9), (254, -4.0), (272, 4.0), (286, -4.0), (297, 4.0))], ("vending", "imoarai", 97, 5.0, 1), ("vending", "imoarai", 98.2, 5.0, 3), ("vending", "imoarai", 186, 5.0, 0),
    *[("rail", "imoarai", a, d, b) for a, b, d in ((180, 196, 4.1), (200, 214, 4.1), (216, 238, 4.1), (100, 124, 4.1))], ("bikes", "imoarai", 142, 4.6, 150), ("van", "imoarai", 118, 5.4, "white"), ("tree", "imoarai", 222, 5.6), ("tree", "imoarai", 234, 5.6), ("tree", "imoarai", 206, 5.8),
    # 六本木通り: a hoarding where a house is being built
    ("hoarding", "roppongi", 262, 21.0, 296), ("vending", "roppongi", 210, 21.0, 0), ("letterbox", "roppongi", 192, 17.0), ("aboard", "gaien", 100, 12.2), ("aboard", "gaien", 84, 12.2), ("aboard", "gaien", 112, -12.2), ("aboard", "gaien", 126, -12.2),
]

# rows along the kerbs: kind, street, side, from, to, step, metres behind the edge of the carriageway, more
# (trees: height; hedges: height)
ROWS = [
    # zelkovas over けやき坂, their crowns touching, rust and gold in December; round tubs, white rails and lamps between them
    *[("zelkova", "keyaki", e, a, b, 9.5, 1.3, 13.0) for e, a, b in ((1, 84, 176), (1, 204, 388), (-1, 14, 60), (-1, 84, 388), (1, 12, 58))],
    *[("rail", "keyaki", e, a, b, 3.0, 0.45) for e in (1, -1) for a, b in ((14, 58), (84, 184), (200, 262), (274, 388))],
    *[("lamp", "keyaki", e, a, 390, 28, 0.8) for e, a in ((1, 22), (-1, 36))], *[("banner", "keyaki", e, a, 390, 28, 0.8) for e, a in ((1, 98), (-1, 112))],
    # 六本木通り: young ginkgos past the crossing, rails all along
    *[("ginkgo", "roppongi", e, a, b, 11, 1.4, 9.0) for e, a, b in ((1, 330, 410), (1, 165, 290), (-1, 165, 410), (1, 455, 650), (-1, 455, 650), (1, 8, 116), (-1, 8, 116))],
    *[("rail", "roppongi", e, a, b, 3.0, 0.4) for e in (1, -1) for a, b in ((4, 112), (168, 236), (246, 304), (314, 404), (448, 505), (560, 650))],
    *[("lamp", "roppongi", e, a, 650, 31, 0.7) for e, a in ((1, 12), (-1, 27))],
    *[("rail", "gaien", e, a, b, 3.0, 0.4) for e in (1, -1) for a, b in ((2, 46), (86, 168), (222, 300))], *[("lamp", "gaien", e, a, 300, 30, 0.7) for e, a in ((1, 10), (-1, 25))],
    ("ginkgo", "gaien", 1, 226, 300, 9, 1.3, 8.5), ("ginkgo", "gaien", -1, 226, 300, 9, 1.3, 8.5),
    # テレビ朝日通り and the rest (made up)
    ("ever", "tv", 1, 34, 226, 9.0, 1.3, 7.5), ("rail", "tv", 1, 30, 228, 3.0, 0.4), ("rail", "tv", -1, 36, 228, 3.0, 0.4), ("lamp", "tv", 1, 40, 320, 30, 0.7), ("rail", "tv", 1, 262, 322, 3.0, 0.4),
    ("ever", "kan3", 1, 10, 176, 9, 1.4, 8.0), ("ever", "kan3", -1, 70, 176, 9, 1.4, 8.0), ("lamp", "kan3", 1, 12, 270, 30, 0.7), ("lamp", "kan3", -1, 27, 270, 30, 0.7), ("rail", "kan3", 1, 60, 176, 3.0, 0.4), ("rail", "kan3", -1, 60, 176, 3.0, 0.4),
    ("lamp", "kan3n", 1, 34, 88, 28, 0.7), ("bare", "sakura", 1, 8, 54, 8, 0.9, 6.5), ("bare", "sakura", -1, 8, 54, 8, 0.9, 6.5)]

# zebras without signals: (street, metres along it)
ZEBRAS = [("back", 96.0), ("back", 198.0), ("udon", 14.0), ("imoarai", 62.0), ("keyaki", 206.0)]
# laid with stone: けやき坂 from here to there; painted red: the narrow part before the slopes meet (street, from, to)
SETTS = [("keyaki", 206, 392)]
RED = [("back", 288, 339), ("foot", 0, 20)]

# groves and lawns between the houses: beside 森タワー and its garden, the slope behind the round tower, and the hill across the lower
# crossing, where the city model has no houses (made up; no white hoarding there: across the end of the street KeiPilot
# took it for a barrier and stood at green)
GROVES = [[(-62, -96), (-20, -84), (2, -98), (-8, -118), (-48, -124), (-70, -112)], [(-118, 14), (-96, 14), (-84, -6), (-120, -8)],
          [(183, -160), (173, -212), (177, -240), (186, -286), (236, -286), (230, -236), (222, -150)]]


def tree(x, y):
    """What kind of tree a tree of the map is, and how high (made up)."""
    odd = int(abs(x * 7 + y * 13)) % 5
    return ("ever" if odd < 3 else "bare"), 7.0 + odd * 0.6
