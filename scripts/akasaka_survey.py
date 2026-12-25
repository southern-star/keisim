"""赤坂 as a driving video shows it: what the houses and the things along its three streets look like, for export_akasaka.py.

The blueprint is one clip of Turing's driving footage, 「赤坂の三つの通り」 (https://tur.ing/driving-footage/), looked at and
described here in words and numbers. Nothing of the video itself is in this repository: no picture is cut out of it, the names
on the shops are made up (web/next/src/world/akasaka/print.js), people and number plates are not taken over.

How the video was tied to the plan: the houses pass by in the order of the 3D city model, and side streets, gaps and odd ones
(the green corner house of two storeys, the long grey block, the house in its scaffold) say which is which:

    みすじ通り    s = 55 m at 5:25, 100 at 5:36, 134 at 5:56, 180 at 6:16, 228 at 6:42, 256 at 7:00
    一ツ木通り    s = 8 m at 8:10, 52 at 8:24, 96 at 8:47, 122 at 9:01 (the arch), 200 at 9:33, 263 at 9:58

What the video does not show is made up: みすじ通り south of its crossing with the cross street, エスプラナード赤坂通り, the backs of the
houses and everything behind them.

Places are given as (street, side, s): the line of the street (LINES of export_akasaka.py), L or R of the way it is driven, metres
along it. Colours are linear rgb. ground: what the ground floor consists of, from left to right as one stands before it."""

O, W, G, S = "food", "wall", "glass", "store"
ORANGE, DARK, BEIGE = (0.58, 0.125, 0.035), (0.055, 0.055, 0.06), (0.52, 0.46, 0.38)

HOUSES = [
    # ------------------------------------------------------------------ みすじ通り, on the left
    ("misuji", "L", 8, dict(win="ribbon", wall="tile", skin=(.33, .24, .17), ground=[(0, .4, "lobby"), (.4, 1, O)])),
    ("misuji", "L", 18, dict(win="fins", wall="metal", skin=DARK, ground=[(0, .35, "recess"), (.35, 1, O)])),
    ("misuji", "L", 30, dict(win="punch", wall="conc", skin=(.30, .31, .33), ground=[(0, .35, "lobby"), (.35, 1, "shutter")])),
    ("misuji", "L", 38, dict(win="curtain", wall="metal", skin=(.16, .17, .18), ground=[(0, .6, O), (.6, 1, "lobby")], stack=5)),
    ("misuji", "L", 48, dict(win="punch", wall="paint", skin=(.19, .23, .29), ground=[(0, 1, W)])),
    ("misuji", "L", 64, dict(win="punch", wall="paint", skin=(.34, .34, .32), ground=[(0, .22, "lobby"), (.22, 1, "wood")])),
    ("misuji", "L", 78, dict(win="ribbon", wall="tile", skin=(.17, .040, .036), ground=[(0, .3, "shutter"), (.3, 1, W)])),
    ("misuji", "L", 90, dict(win="slit", wall="tile", skin=(.17, .040, .036), ground=[(0, 1, W)])),
    ("misuji", "L", 112, dict(win="slit", wall="paint", skin=ORANGE, ground=[(0, .5, O), (.5, 1, "recess")])),
    ("misuji", "L", 127, dict(win="curtain", wall="metal", skin=(.20, .19, .18), ground=[(0, 1, G)])),
    ("misuji", "L", 142, dict(win="ribbon", wall="paint", skin=(.56, .48, .37), ground=[(0, 1, "garage")])),
    ("misuji", "L", 155, dict(win="punch", wall="tile", skin=(.17, .09, .10), ground=[(0, 1, O)], awning=(.55, .52, .47))),
    ("misuji", "L", 167, dict(win="blank", wall="metal", skin=(.05, .05, .055), ground=[(0, 1, O)])),
    ("misuji", "L", 191, dict(win="balcony", wall="tile", skin=(.50, .45, .38), ground=[(0, .5, "recess"), (.5, 1, W)])),
    ("misuji", "L", 214, dict(win="punch", wall="tile", skin=(.52, .47, .40), ground=[(0, .4, "recess"), (.4, .8, "shutter"), (.8, 1, W)], flag="v4")),
    ("misuji", "L", 224, dict(win="blank", wall="conc", skin=(.50, .48, .45), ground=[(0, 1, O)], awning=(.03, .10, .30))),
    ("misuji", "L", 236, dict(win="curtain", wall="metal", skin=(.028, .034, .030), ground=[(0, 1, G)], awning=(.05, .20, .45), corner="glass")),
    ("misuji", "L", 245, dict(win="punch", wall="tile", skin=(.14, .05, .04), ground=[(0, .45, W), (.45, 1, O)])),
    ("misuji", "L", 254, dict(win="ribbon", wall="tile", skin=(.46, .45, .43), ground=[(0, .55, W), (.55, 1, "shutter")], corner="wall", stack=4)),
    # ------------------------------------------------------------------ and on the right
    ("misuji", "R", 14, dict(win="fins", wall="metal", skin=(.05, .05, .055), ground=[(0, .3, "recess"), (.3, .7, "wood"), (.7, 1, "garage")])),
    ("misuji", "R", 29, dict(win="blank", wall="metal", skin=DARK, ground=[(0, 1, "recess")])),
    ("misuji", "R", 36, dict(win="slit", wall="metal", skin=(.42, .42, .41), ground=[(0, .5, "lobby"), (.5, 1, W)])),
    ("misuji", "R", 50, dict(win="ribbon", wall="conc", skin=(.50, .48, .45), ground=[(0, .50, "market"), (.50, .62, "recess"), (.62, 1, G)])),
    ("misuji", "R", 76, dict(win="punch", wall="tile", skin=(.50, .42, .32), ground=[(0, .2, "lobby"), (.2, 1, "garage")])),
    ("misuji", "R", 93, dict(win="ribbon", wall="tile", skin=(.46, .24, .14), ground=[(0, .25, "wood"), (.25, .6, W), (.6, 1, "garage")])),
    ("misuji", "R", 110, dict(win="slit", wall="tile", skin=(.07, .065, .06), ground=[(0, 1, "wood")])),
    ("misuji", "R", 121, dict(win="punch", wall="paint", skin=(.50, .50, .48), ground=[(0, .25, "lobby"), (.25, 1, O)], flag="v2")),
    ("misuji", "R", 150, dict(win="punch", wall="tile", skin=(.17, .16, .17), ground=[(0, .45, S), (.45, .7, "recess"), (.7, 1, W)])),
    ("misuji", "R", 174, dict(win="lattice", wall="metal", skin=(.40, .215, .07), ground=[(0, 1, O)], band="wood")),
    ("misuji", "R", 182, dict(win="blank", wall="paint", skin=(.40, .44, .47), ground=[(0, 1, S)])),
    ("misuji", "R", 189, dict(win="fins", wall="metal", skin=(.030, .030, .033), ground=[(0, .4, "recess"), (.4, 1, "wood")], flag="v0")),
    ("misuji", "R", 210, dict(win="ribbon", wall="tile", skin=(.47, .41, .34), ground=[(0, .16, "lobby"), (.16, .34, O), (.34, .55, "niche"), (.55, .8, O), (.8, 1, "garage")])),
    ("misuji", "R", 236, dict(win="ribbon", wall="tile", skin=(.16, .06, .045), ground=[(0, 1, O)], awning=(.11, .02, .02), awn=1.0)),
    ("misuji", "R", 250, dict(win="slit", wall="metal", skin=(.24, .24, .24), ground=[(0, 1, O)], flag="v5")),
    ("misuji", "R", 257, dict(win="curtain", wall="metal", skin=(.12, .12, .125), ground=[(0, 1, O)], awning=(.36, .10, .16), corner=O)),
    # ------------------------------------------------------------------ the cross street in the north (driven to the west)
    ("north", "L", 9, dict(win="ribbon", wall="tile", skin=(.46, .45, .43), ground=[(0, .4, W), (.4, 1, O)], corner="wall")),
    ("north", "L", 18, dict(win="punch", wall="tile", skin=(.44, .41, .36), ground=[(0, 1, O)])),
    ("north", "L", 24, dict(win="blank", wall="tile", skin=(.50, .50, .47), ground=[(0, 1, O)], stack=3)),
    ("north", "L", 31, dict(win="ribbon", wall="metal", skin=(.40, .38, .20), ground=[(0, 1, O)])),
    ("north", "L", 45, dict(win="ribbon", wall="paint", skin=(.36, .055, .045), ground=[(0, 1, O)], corner=O)),
    ("north", "R", 9, dict(win="punch", wall="tile", skin=(.42, .41, .39), ground=[(0, 1, O)], corner=O, stack=5)),
    ("north", "R", 18, dict(win="slit", wall="conc", skin=(.40, .40, .39), ground=[(0, .5, "shutter"), (.5, 1, "lobby")])),
    ("north", "R", 25, dict(win="net", wall="conc", skin=(.40, .40, .39), ground=[(0, 1, W)], net=(.045, .047, .05))),
    ("north", "R", 34, dict(win="punch", wall="paint", skin=(.52, .34, .28), ground=[(0, 1, O)])),
    ("north", "R", 45, dict(win="punch", wall="tile", skin=(.38, .16, .11), ground=[(0, .75, G), (.75, 1, "recess")], corner="glass")),
    # ------------------------------------------------------------------ 一ツ木通り, on the left
    ("hitotsugi", "L", 15, dict(win="punch", wall="tile", skin=(.13, .11, .10), ground=[(0, .7, S), (.7, 1, "lobby")])),
    ("hitotsugi", "L", 52, dict(win="slit", wall="paint", skin=ORANGE, ground=[(0, .3, "lobby"), (.3, 1, O)], stack=6)),
    ("hitotsugi", "L", 61, dict(win="punch", wall="paint", skin=ORANGE, ground=[(0, 1, O)], flag="v3")),
    ("hitotsugi", "L", 68, dict(win="curtain", wall="metal", skin=(.07, .08, .11), ground=[(0, .7, O), (.7, 1, "lobby")])),
    ("hitotsugi", "L", 83, dict(win="curtain", wall="metal", skin=(.05, .055, .06), ground=[(0, 1, O)], corner="wall")),
    ("hitotsugi", "L", 98, dict(win="slit", wall="tile", skin=(.54, .50, .42), ground=[(0, 1, "shop")], flag="v8")),
    ("hitotsugi", "L", 102, dict(win="blank", wall="metal", skin=(.07, .07, .075), ground=[(0, 1, O)], flag="v9")),
    ("hitotsugi", "L", 107, dict(win="punch", wall="paint", skin=(.20, .22, .26), ground=[(0, 1, O)])),
    ("hitotsugi", "L", 111, dict(win="ribbon", wall="tile", skin=(.50, .49, .47), ground=[(0, 1, O)])),
    ("hitotsugi", "L", 116, dict(win="ribbon", wall="tile", skin=(.11, .11, .12), ground=[(0, 1, "shop")], corner="shop")),
    ("hitotsugi", "L", 127, dict(win="balcony", wall="paint", skin=(.50, .19, .11), ground=[(0, 1, O)], stack=6, corner=O)),
    ("hitotsugi", "L", 134, dict(win="ribbon", wall="tile", skin=(.40, .37, .33), ground=[(0, .7, O), (.7, 1, "lobby")], flag="v6")),
    ("hitotsugi", "L", 144, dict(win="punch", wall="paint", skin=(.55, .52, .47), ground=[(0, .25, "lobby"), (.25, 1, O)])),
    ("hitotsugi", "L", 155, dict(win="punch", wall="paint", skin=(.40, .30, .46), ground=[(0, 1, O)])),
    ("hitotsugi", "L", 164, dict(win="slit", wall="tile", skin=(.50, .43, .34), ground=[(0, .5, O), (.5, 1, "lobby")], stack=6)),
    ("hitotsugi", "L", 182, dict(win="ribbon", wall="tile", skin=(.27, .27, .27), ground=[(0, .55, G), (.55, .8, S), (.8, 1, "recess")], trim=(.03, .03, .032))),
    ("hitotsugi", "L", 211, dict(win="ribbon", wall="metal", skin=(.12, .16, .11), ground=[(0, 1, "shop")], corner="shop", trim=(.05, .24, .06))),
    ("hitotsugi", "L", 223, dict(win="ribbon", wall="tile", skin=(.50, .40, .30), ground=[(0, .6, O), (.6, 1, "lobby")])),
    ("hitotsugi", "L", 234, dict(win="curtain", wall="tile", skin=(.34, .33, .31), ground=[(0, .5, O), (.5, 1, "shop")], flag="v2")),
    ("hitotsugi", "L", 245, dict(win="ribbon", wall="metal", skin=(.20, .24, .31), ground=[(0, 1, "garage")], board="blue")),
    ("hitotsugi", "L", 254, dict(win="punch", wall="paint", skin=(.13, .20, .33), ground=[(0, 1, O)])),
    ("hitotsugi", "L", 263, dict(win="ribbon", wall="paint", skin=(.50, .55, .57), ground=[(0, 1, "shop")], corner="shop", trim=(.03, .22, .30), board="karaoke")),
    # ------------------------------------------------------------------ and on the right
    ("hitotsugi", "R", 16, dict(win="punch", wall="tile", skin=(.34, .19, .14), ground=[(0, .4, S), (.4, .6, "lobby"), (.6, 1, G)], corner=S)),
    ("hitotsugi", "R", 37, dict(win="ribbon", wall="tile", skin=(.50, .44, .35), ground=[(0, .25, O), (.25, .45, "shop"), (.45, .75, O), (.75, 1, "niche")], stack=5)),
    ("hitotsugi", "R", 51, dict(win="slit", wall="tile", skin=(.52, .48, .42), ground=[(0, 1, "shop")])),
    ("hitotsugi", "R", 57, dict(win="punch", wall="tile", skin=(.50, .45, .39), ground=[(0, .5, "recess"), (.5, 1, O)], corner="wall", flag="v7")),
    ("hitotsugi", "R", 103, dict(win="ribbon", wall="tile", skin=(.40, .38, .35), ground=[(0, .75, "market"), (.75, 1, "recess")], corner="wall")),
    ("hitotsugi", "R", 113, dict(win="punch", wall="paint", skin=(.40, .16, .07), ground=[(0, 1, O)], corner=O)),
    ("hitotsugi", "R", 134, dict(win="ribbon", wall="tile", skin=(.35, .34, .33), ground=[(0, .18, S), (.18, .3, "lobby"), (.3, 1, G)], corner="wall")),
    ("hitotsugi", "R", 155, dict(win="punch", wall="paint", skin=(.55, .53, .49), ground=[(0, 1, O)], flag="v5")),
    ("hitotsugi", "R", 165, dict(win="balcony", wall="tile", skin=(.42, .38, .33), ground=[(0, .5, "recess"), (.5, 1, "lobby")])),
    ("hitotsugi", "R", 174, dict(win="punch", wall="tile", skin=(.46, .43, .38), ground=[(0, .5, "home"), (.5, 1, W)])),
    ("hitotsugi", "R", 180, dict(win="slit", wall="metal", skin=(.08, .08, .085), ground=[(0, 1, O)], corner=O, stack=2)),
    ("hitotsugi", "R", 195, dict(win="net", wall="conc", skin=(.30, .30, .30), ground=[(0, 1, W)], net=(.050, .050, .054), corner="wall")),
    ("hitotsugi", "R", 215, dict(win="punch", wall="tile", skin=(.40, .27, .15), ground=[(0, .4, "shop"), (.4, .6, "lobby"), (.6, 1, O)], stack=4)),
    ("hitotsugi", "R", 231, dict(win="punch", wall="tile", skin=(.42, .40, .37), ground=[(0, .35, O), (.35, .7, S), (.7, 1, "recess")], board="blue")),
    ("hitotsugi", "R", 251, dict(win="balcony", wall="tile", skin=(.44, .42, .40), ground=[(0, .6, "market"), (.6, 1, "lobby")], stack=6)),
    ("hitotsugi", "R", 262, dict(win="ribbon", wall="tile", skin=(.19, .045, .040), ground=[(0, .55, G), (.55, 1, O)], corner="glass")),
    # ------------------------------------------------------------------ on from there to 赤坂通り: houses on the left only
    ("biz", "L", 14, dict(win="bars", wall="metal", skin=(.55, .55, .53), ground=[(0, .3, "recess"), (.3, 1, S)], corner=S)),
    ("biz", "L", 31, dict(win="balcony", wall="tile", skin=(.31, .15, .09), ground=[(0, .4, G), (.4, 1, O)], corner=O)),
    ("biz", "L", 45, dict(win="punch", wall="tile", skin=(.20, .06, .05), ground=[(0, 1, O)], stack=6)),
    ("biz", "L", 50, dict(win="curtain", wall="metal", skin=(.07, .10, .15), ground=[(0, 1, O)], flag="v0")),
    ("biz", "L", 80, dict(win="curtain", wall="metal", skin=(.50, .50, .48), ground=[(0, .5, "shop"), (.5, 1, "lobby")], corner="shop")),
    ("biz", "L", 89, dict(win="punch", wall="tile", skin=(.55, .52, .46), ground=[(0, 1, "shop")])),
    ("biz", "L", 98, dict(win="ribbon", wall="tile", skin=(.54, .47, .37), ground=[(0, .7, "shutter"), (.7, 1, W)])),
    ("biz", "L", 105, dict(win="punch", wall="tile", skin=(.50, .48, .44), ground=[(0, .5, "lobby"), (.5, 1, "shop")])),
    ("biz", "L", 110, dict(win="curtain", wall="metal", skin=(.30, .31, .32), ground=[(0, 1, "shop")])),
    # ------------------------------------------------------------------ 赤坂通り, on the left (driven to the east)
    ("akasaka", "L", 16, dict(win="curtain", wall="metal", skin=(.12, .12, .13), ground=[(0, .7, "shop"), (.7, 1, "lobby")], corner="shop", stack=7)),
    ("akasaka", "L", 30, dict(win="punch", wall="tile", skin=(.21, .12, .09), ground=[(0, .5, "shop"), (.5, .7, "lobby"), (.7, 1, O)])),
    ("akasaka", "L", 51, dict(win="bars", wall="metal", skin=(.055, .05, .047), ground=[(0, .15, "lobby"), (.15, .85, "wood"), (.85, 1, W)])),
    # (the reds and red-browns of this street are duller than in the video: at the zebra further back KeiPilot took them for a red light)
    ("akasaka", "L", 81, dict(win="punch", wall="tile", skin=(.30, .19, .125), ground=[(0, .15, W), (.15, 1, O)], corner=O, flag="v4", trim=(.62, .20, .03))),
    ("akasaka", "L", 93, dict(win="balcony", wall="tile", skin=(.42, .41, .39), ground=[(0, .5, O), (.5, 1, "lobby")], stack=7)),
    ("akasaka", "L", 103, dict(win="ribbon", wall="metal", skin=(.36, .36, .35), ground=[(0, .4, O), (.4, 1, "shop")], corner=O, flag="v1")),
    ("akasaka", "L", 128, dict(win="ribbon", wall="tile", skin=(.34, .22, .14), ground=[(0, .4, "recess"), (.4, 1, S)], corner=S)),
    ("akasaka", "L", 150, dict(win="punch", wall="tile", skin=(.46, .43, .39), ground=[(0, .4, "blinds"), (.4, .6, "lobby"), (.6, 1, "blinds")], corner="wall")),
    # ------------------------------------------------------------------ and on the right
    ("akasaka", "R", 4, dict(win="curtain", wall="metal", skin=(.40, .10, .07), ground=[(0, .3, "lobby"), (.3, 1, O)], corner=O, board="karaoke")),
    ("akasaka", "R", 15, dict(win="punch", wall="tile", skin=(.36, .23, .19), ground=[(0, .7, O), (.7, 1, "lobby")], stack=6)),
    ("akasaka", "R", 26, dict(win="punch", wall="tile", skin=(.12, .10, .10), ground=[(0, 1, O)], flag="v9")),
    ("akasaka", "R", 42, dict(win="bars", wall="tile", skin=(.42, .33, .25), ground=[(0, 1, "recess")])),
    ("akasaka", "R", 51, dict(win="ribbon", wall="tile", skin=(.50, .42, .32), ground=[(0, 1, "shop")])),
    ("akasaka", "R", 60, dict(win="punch", wall="tile", skin=(.48, .43, .36), ground=[(0, .7, "shop"), (.7, 1, "lobby")], corner="shop")),
    ("akasaka", "R", 75, dict(win="curtain", wall="metal", skin=(.30, .30, .31), ground=[(0, 1, "wood")], corner=S)),
    ("akasaka", "R", 85, dict(win="bars", wall="metal", skin=(.50, .50, .49), ground=[(0, .55, S), (.55, 1, "blinds")])),
    ("akasaka", "R", 99, dict(win="curtain", wall="metal", skin=(.13, .055, .06), ground=[(0, .4, W), (.4, .7, "recess"), (.7, 1, G)], corner="wall")),
    ("akasaka", "R", 125, dict(win="curtain", wall="metal", skin=(.13, .19, .25), ground=[(0, .5, G), (.5, .7, "lobby"), (.7, 1, "shop")], corner="glass")),
    ("akasaka", "R", 136, dict(win="slit", wall="conc", skin=(.40, .37, .33), ground=[(0, 1, O)], corner=O)),
    ("akasaka", "R", 151, dict(win="diamond", wall="metal", skin=(.10, .15, .19), ground=[(0, 1, G)], corner="glass")),
    # ------------------------------------------------------------------ the street that ties them in the south (driven to the east)
    ("middle", "L", 9, dict(win="ribbon", wall="paint", skin=(.50, .55, .57), ground=[(0, 1, "shop")], corner="shop", trim=(.03, .22, .30))),
    ("middle", "L", 17, dict(win="slit", wall="conc", skin=(.42, .43, .44), ground=[(0, .5, "recess"), (.5, 1, O)], flag="v3")),
    ("middle", "R", 25, dict(win="punch", wall="tile", skin=(.26, .17, .12), ground=[(0, 1, O)], awning=(.03, .10, .30))),
    ("middle", "R", 33, dict(win="ribbon", wall="paint", skin=(.14, .14, .15), ground=[(0, 1, O)])),
    ("middle", "R", 43, dict(win="ribbon", wall="paint", skin=(.44, .10, .08), ground=[(0, .7, O), (.7, 1, "market")], corner="market", stack=3)),
]

# Houses of the video where the 3D city model has an empty plot: (street, side, from s, to s, front and back from the middle, storeys,
# height of a storey)
EXTRA = [("misuji", "L", 105.0, 120.5, 4.1, 15.0, 3, 3.2)]

# What stands along the streets: (what, street, s, metres to the left of its middle, more). On みすじ通り there is no kerb: the
# houses begin 3.7 m from the middle.
THINGS = [
    *[("disc", "misuji", s, d) for s, d in ((6, -3.0), (33, 3.05), (62, -3.05), (88, -3.0), (118, 3.0), (146, -3.0), (171, -3.0), (200, -3.0), (226, 3.0), (250, -3.0))],
    *[("disc", "north", s, d) for s, d in ((12, 2.9), (40, -2.9))],
    ("hoarding", "misuji", 43.5, 3.2, 52.5), ("vending", "misuji", 71, 3.45, 1), ("vending", "misuji", 72.2, 3.45, 3), ("cone", "misuji", 62, 3.0), ("cone", "misuji", 94.5, 3.2), ("cone", "misuji", 104, 3.2),
    ("van", "misuji", 100, 2.75, "white"), ("van", "misuji", 67, -2.7, "white"), ("bikes", "misuji", 22, -3.25, 27), ("planter", "misuji", 107, 4.2, 119), ("planter", "misuji", 143, -4.6, 160), ("planter", "misuji", 186, 4.6, 196),
    ("van", "misuji", 157, -2.7, "black"), ("truck", "misuji", 187, 2.6), ("hoarding", "misuji", 170, 3.2, 181), ("cone", "misuji", 198, 3.2), ("cone", "misuji", 208, 3.2), ("cone", "misuji", 221, 3.1),
    ("aboard", "misuji", 11, 3.0), ("aboard", "misuji", 40, 3.0), ("aboard", "misuji", 60, 3.0), ("aboard", "misuji", 124, 3.0), ("aboard", "misuji", 124, -3.0), ("aboard", "misuji", 158, 3.0), ("aboard", "misuji", 192, -3.0), ("aboard", "misuji", 225, 3.0),
    ("aboard", "misuji", 243, 2.9), ("aboard", "misuji", 248, -2.9), ("aboard", "misuji", 255, -2.8), ("vending", "misuji", 114, -3.45, 1), ("vending", "misuji", 115.2, -3.45, 0),
    ("aboard", "north", 17, 2.7), ("aboard", "north", 25, 2.8), ("aboard", "north", 33, 2.8), ("aboard", "north", 31, -2.8), ("aboard", "north", 13, -2.7), ("hoarding", "north", 21, -2.9, 30),
    # 一ツ木通り: posts of dark blue iron with a round shade, stumps of stone at the zebras, an arch over the street
    *[("disc", "hitotsugi", s, d, 1) for s, d in ((14, 3.0), (26, -3.0), (45, 3.0), (60, -3.0), (76, 3.0), (92, -3.0), (108, 3.0), (131, -3.0), (147, 3.0), (163, -3.0), (180, 3.0), (207, -3.0), (222, 3.0), (237, -3.0), (252, 3.0))],
    ("arch", "hitotsugi", 124.5, 0.0), *[("stump", "hitotsugi", s, d) for s in (2, 9, 112.5, 117.5, 194, 204, 253, 261) for d in (3.0, -3.0)],
    *[("maple", "hitotsugi", s, d) for s, d in ((79, -4.6), (166, -4.4), (216, -3.9), (55, 3.9), (188, 3.9), (232, 3.9))], *[("tree", "hitotsugi", s, -9.5) for s in (66, 73, 80, 87)], *[("tree", "hitotsugi", s, -14.5) for s in (69, 76, 83, 90)],
    *[("tub", "hitotsugi", s, -5.6) for s in (63, 71, 79, 87, 94)], ("letterbox", "hitotsugi", 24, 4.8), ("vending", "hitotsugi", 262, 5.3, 1), ("vending", "hitotsugi", 263.2, 5.3, 0), ("vending", "hitotsugi", 109.5, -5.7, 3),
    *[("aboard", "hitotsugi", s, d) for s, d in ((54, 4.8), (63, 4.6), (82, 4.8), (99, 4.8), (106, 4.7), (142, 4.8), (155, 4.8), (166, 4.8), (224, 4.8), (236, 4.6), (31, -4.7), (42, -4.7), (57, -4.8), (152, -4.8), (178, -4.8), (218, -4.7), (250, -4.8))],
    ("bikes", "hitotsugi", 112, 4.6, 117), ("bikes", "hitotsugi", 191, 5.0, 196),
    # the wide end of it, along the plaza
    *[("disc", "biz", s, 7.0, 1) for s in (18, 38, 60, 82, 104)], *[("tree", "biz", s, -8.2) for s in (62, 69, 76, 83, 90, 97, 104, 111)], *[("aboard", "biz", s, 8.0) for s in (33, 46, 52)], *[("stump", "biz", s, 6.4) for s in (10, 24, 58, 72)],
    # 赤坂通り: rails of black pipes along the kerb, lanterns with banners
    *[("lantern", "akasaka", s, d) for s, d in ((14, 5.4), (30, -5.4), (46, 5.4), (57, -5.4), (82, 5.4), (90, -5.4), (106, 5.4), (128, -5.4), (142, 5.4))],
    *[("rail", "akasaka", a, d, b) for a, b, d in ((14, 27, 5.25), (28, 56, 5.25), (80, 92, 5.25), (93, 104, 5.25), (124, 140, 5.25), (14, 28, -5.25), (30, 55, -5.25), (80, 104, -5.25), (124, 140, -5.25))],
    *[("camphor", "akasaka", s, d) for s, d in ((123, -5.9), (111, 5.9), (134, 5.9), (38, 5.9))], ("letterbox", "akasaka", 121, -6.6), ("bin", "akasaka", 105, 6.3),
]

# zebras without signals: (street, junctions of the block, metres along it). The one in biz is 8 m further on than in the
# video: right behind the bend, with its stop line, KeiPilot stopped before it and stood there for half a minute and more.
ZEBRAS = [("hitotsugi", 0, 115.0), ("hitotsugi", 0, 199.0), ("hitotsugi", 0, 251.5), ("biz", 0, 25.0), ("akasaka", 1, 53.0), ("akasaka", 2, 16.5)]
