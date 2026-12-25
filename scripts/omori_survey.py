"""What the driving video 「大森駅前の細道」 (Turing Inc., https://tur.ing/driving-footage/) shows of the street in front of 大森駅
(Omori, Tokyo), read off the screen and written down as numbers: where which house begins and ends, how high its storeys are,
what its ground floor is, where the trees, lamps, fences and machines stand. No picture of the video is kept or used, the
names on the signs are made up, and people and number plates are left out. scripts/export_omori.py builds the town from it.

How it was measured: the width of the stripes of the zebra (0.45 m, 0.9 m apart) and the length of the ◇ (5 m) give the scale of
the road; the pattern of the asphalt from frame to frame gives the speed, and the sum of it the way `e` [m] of every frame;
with that the walls on both sides can be drawn as an elevation, and lengths and heights read off it. The way measured like this
drifts (the car crawled at the zebra), so that e is tied to the outlines of the houses on the map: TIE.

Sides: + is left of the car, - is right, metres from its own line. Colours are linear RGB, by eye.
"""

# way measured in the video [m] -> way along the street on the map (OpenStreetMap way 126905217 from its node at 35.5926, 139.7310)
TIE = [(200, 210), (246, 256), (267, 277.5), (276, 286), (281, 291), (288.5, 297.2), (300, 309), (308.5, 316.2), (322, 329), (323.2, 331.2),
       (337.2, 345), (338, 347), (346, 354), (351, 358.5), (362, 366.8), (370.5, 377), (380, 386), (391, 392.5), (393, 393.3), (424, 424),
       (443, 441.5), (450, 450), (500, 500)]

# the car's line beside the middle of the street on the map, along the street
LINE = [(0, -0.6), (355, -0.7), (372, -0.8), (390, -0.9), (424, -1.1), (440, -1.5), (464, -1.5), (476, -0.5), (481.3, 0)]
# the edges of the asphalt, seen from the car's line
EDGE_L = [(0, 2.5), (355, 2.5), (366, 3.0), (378, 3.7), (436, 3.8), (442, 3.35), (466, 3.4), (481, 3.4)]
EDGE_R = [(0, 1.75), (355, 1.75), (362, 2.0), (378, 3.4), (395, 3.4), (412, 2.05), (426, 2.05), (434, 2.15), (481, 2.2)]
# the paint: solid lines along the street [from, to, d], the ◇ before the zebra, the zebra itself [from, to]
LINES = [(128, 238, 1.45), (252, 284, 1.45), (293, 359, 1.45), (384, 440, 1.25), (384, 428, -1.75), (440, 464, 1.35), (430, 464, -1.75)]
# not in the video: where the strip for parked cars begins, a slanting line that leads into its line [from, d, to, d]. Without it
# KeiPilot took that line for the middle of the road, kept to the left of it and stood behind the parked cars for good
LEAD_IN = [(371.0, 3.3, 384.0, 1.25)]
DIAMONDS, ZEBRA, STOP = [312.0, 331.5], (364.2, 367.8), 362.0

BEIGE, GREY, WHITE, BROWN, DARK, CREAM = (.42, .38, .32), (.36, .36, .35), (.62, .61, .58), (.24, .185, .15), (.07, .075, .085), (.55, .50, .41)
RUST, SLATE, TAN, PALE = (.26, .12, .085), (.16, .18, .21), (.46, .33, .22), (.52, .52, .50)

# Houses by their way on the map: n storeys, gf height of the ground floor, fh of the others, skin, wall (tile, paint, conc),
# win (punch, ribbon, curtain, fins, balcony, rail, blank, ...), ground: [e from, e to, what] along the street, plus what is
# written over it. `None` leaves a house out.
HOUSES = {
    # ------------------------------------------------ left of the street, north to south
    1543950459: dict(n=7, gf=3.6, fh=3.2, skin=PALE, wall="conc", win="ribbon"),                    # big plain block, cones and a hedge before it
    222471269: dict(n=6, gf=3.3, fh=3.0, skin=WHITE, wall="tile", win="punch"),
    221559149: dict(n=5, gf=3.3, fh=3.0, skin=CREAM, wall="tile", win="punch"),
    222245366: None,                                                                                # on the map a hotel, in the video a car park
    222245365: dict(n=9, gf=4.0, fh=3.3, skin=PALE, wall="paint", win="fins", tint=(.10, .22, .22)),
    221559199: dict(n=5, gf=3.4, fh=2.9, skin=(.44, .41, .37), wall="tile", win="punch", ground=[(267, 270, "niche"), (270, 276, "wall")]),
    221599558: dict(n=7, gf=3.3, fh=2.95, skin=(.30, .255, .22), wall="tile", win="balcony", ground=[(281, 284, "wood"), (284, 288.4, "wall")]),
    221599554: dict(n=6, gf=3.1, fh=3.15, skin=(.50, .49, .47), wall="metal", win="ribbon", ground=[(288.4, 295.6, "blinds"), (295.6, 300, "recess")]),
    221599555: dict(n=6, gf=3.0, fh=3.0, skin=WHITE, wall="paint", win="ribbon", ground=[(308.5, 309.6, "wall"), (309.6, 315.4, "wood"), (315.4, 317.0, "wall"), (317.0, 319.6, "wood"), (319.6, 322, "shutter")], band="b3"),
    221599552: dict(n=5, gf=3.3, fh=3.0, skin=(.55, .53, .49), wall="paint", win="ribbon", ground=[(323.2, 331, "market"), (331, 337.2, "market")], band="b0", flag=("v0", 322.9)),
    221599561: dict(n=7, gf=4.4, fh=3.0, skin=(.40, .35, .33), wall="tile", win="punch", ground=[(338, 345, "garage"), (345, 350.6, "lobby"), (350.6, 353, "wall"), (353, 358, "tile"), (358, 362, "store")], south="store", band="b1", board=("s0", 352.8, 355.7, 3.0, 4.6)),
    221599551: dict(n=6, gf=3.4, fh=3.0, skin=PALE, wall="paint", win="punch"),
    221680110: dict(n=7, gf=3.5, fh=2.95, skin=(.40, .36, .31), wall="tile", win="punch", ground=[(370.5, 376.6, "store"), (376.6, 380, "tile")], north="store", band="b2"),
    222246440: dict(n=9, gf=3.6, fh=3.1, skin=(.40, .41, .42), wall="paint", win="curtain", tint=(.05, .065, .08), ground=[(393, 401.4, "shop"), (401.4, 404, "recess"), (404, 412.5, "recess"), (412.5, 420.5, "food"), (420.5, 424, "recess")], band="b4", stack=(395.2, 6)),
    739089620: dict(n=9, gf=3.5, fh=3.0, skin=SLATE, wall="metal", win="net", ground=[(424, 430, "food")], band="b5"),
    739089623: dict(n=8, gf=3.5, fh=3.0, skin=(.10, .16, .24), wall="metal", win="net", ground=[(430, 443, "food")], band="b5", flag=("v1", 441.0)),
    222246453: dict(n=8, gf=4.4, fh=3.5, skin=TAN, wall="tile", win="ribbon", shops="store"),
    # ------------------------------------------------ right of it: built by hand in web/next/src/world/omori/station.js
    222295644: None, 222299343: None, 221599556: None, 222302053: None, 222302055: None, 1557639617: None, 1557639616: None, 1557639615: None, 221603579: None,
    222302471: dict(n=7, gf=5.2, fh=4.6, skin=(.62, .585, .50), wall="paint", win="slit", shops="shop"),
    222245652: None, 222245653: None, 222295994: None, 222296319: None,                             # on the map houses, in the video roofs for bicycles
    222473813: dict(n=2, gf=3.6, fh=3.2, skin=(.40, .34, .27), wall="paint", win="ribbon"),
    221599562: dict(n=2, gf=3.4, fh=3.2, skin=(.30, .29, .27), wall="paint", win="punch"),
    221599560: dict(n=2, gf=3.2, fh=3.0, skin=GREY, wall="paint", win="punch"),
    # ------------------------------------------------ 桜新道, from the same company's 「大森の長回し」 (5:33 - 6:10 of it)
    222246431: dict(n=9, gf=4.2, fh=3.3, skin=(.30, .31, .33), wall="metal", win="ribbon", shops="lobby"),
    222246432: dict(n=8, gf=3.8, fh=3.1, skin=SLATE, wall="tile", win="punch", shops="food"),
    222245854: dict(n=10, gf=4.0, fh=3.1, skin=(.13, .15, .19), wall="tile", win="punch", shops="shop"),
    222245857: dict(n=7, gf=3.8, fh=2.95, skin=(.50, .52, .55), wall="paint", win="balcony", shops="food"),
    221679543: dict(n=12, gf=5.0, fh=3.7, skin=(.33, .35, .36), wall="metal", win="ribbon", shops="lobby"),
    92831670: dict(n=11, gf=3.6, fh=2.9, skin=(.145, .11, .095), wall="tile", win="slab"),
    222246439: dict(n=10, gf=3.8, fh=2.95, skin=(.55, .47, .30), wall="tile", win="balcony", shops="shop"),
    222246441: dict(n=6, gf=3.8, fh=3.2, skin=(.30, .32, .30), wall="tile", win="punch", shops="food"),
    221680112: dict(n=10, gf=3.8, fh=3.0, skin=RUST, wall="tile", win="punch", shops="lobby"),
    221680107: dict(n=9, gf=3.8, fh=3.0, skin=RUST, wall="tile", win="punch", shops="shop"),
    221599557: dict(n=9, gf=3.6, fh=2.95, skin=RUST, wall="tile", win="balcony", shops="shop"),
    221559220: dict(n=10, gf=3.6, fh=2.95, skin=(.52, .46, .37), wall="tile", win="balcony", shops="store"),
    221679390: dict(n=8, gf=3.6, fh=3.1, skin=(.46, .46, .44), wall="paint", win="punch", shops="lobby"),
    221679392: dict(n=5, gf=3.6, fh=3.1, skin=WHITE, wall="paint", win="ribbon"),
    221599826: dict(n=8, gf=3.7, fh=3.0, skin=(.50, .47, .42), wall="tile", win="balcony", shops="food"),
    221599827: dict(n=12, gf=3.7, fh=2.95, skin=(.10, .095, .095), wall="tile", win="balcony", shops="lobby"),
    221600180: dict(n=13, gf=4.0, fh=2.95, skin=(.20, .16, .14), wall="tile", win="balcony", shops="lobby"),
    221600023: dict(n=9, gf=3.8, fh=3.2, skin=(.58, .59, .60), wall="paint", win="ribbon", shops="lobby"),
    221559648: dict(n=10, gf=3.8, fh=2.95, skin=(.40, .31, .24), wall="tile", win="balcony", shops="shop"),
    # east of the bus terminal
    222246494: dict(n=9, gf=3.8, fh=3.0, skin=WHITE, wall="paint", win="punch", shops="food", top="r0"),
    222411850: dict(n=5, gf=3.6, fh=3.1, skin=GREY, wall="paint", win="ribbon", shops="shop"),
    222411849: dict(n=10, gf=4.2, fh=3.4, skin=(.10, .13, .14), wall="metal", win="garden", shops="lobby"),
    222411848: dict(n=8, gf=4.2, fh=3.5, skin=PALE, wall="paint", win="ribbon", shops="lobby", top="r1"),
    1125542428: dict(n=9, gf=4.0, fh=3.3, skin=(.45, .45, .46), wall="tile", win="punch", shops="lobby", top="r2"),
}

# Along the street: what, e, d, and more numbers of its own. d is measured from the car's line.
THINGS = [
    # the cherry trees of the park, their crowns thin and orange in December
    *[("cherry", e, -d, h) for e, d, h in ((131, 2.9, 3.0), (140, 2.9, 3.1), (149, 2.9, 2.9), (158, 2.9, 3.1), (167, 2.9, 3.0), (176, 2.9, 3.0), (185, 2.9, 2.9), (194, 2.9, 3.1),
                                       (203, 2.9, 3.0), (212, 2.9, 3.1), (221, 2.9, 3.0), (230, 2.9, 2.9), (239, 2.9, 3.1), (247.5, 2.9, 3.0), (256.3, 2.8, 3.1), (265, 2.7, 3.0), (274, 2.8, 3.0),
                                       (283.2, 2.8, 3.1), (298.5, 2.8, 2.9), (307, 2.8, 3.0), (318.5, 2.8, 3.2), (327.3, 2.8, 3.0), (337.5, 2.9, 3.1))],
    ("green", 346.0, -3.1, 3.0, 1.9), ("green", 341.0, -7.6, 2.4, 2.2), ("green", 333.0, -8.4, 2.2, 2.0), ("green", 424.5, -4.6, 2.3, 1.7),
    # hedges [e from, e to, d, height]
    ("hedge", 124, 238, -2.35, 0.8), ("hedge", 250, 277.2, -2.35, 0.8), ("hedge", 281.4, 285.2, -2.35, 0.85), ("hedge", 286.2, 328.8, -2.35, 0.8), ("hedge", 336, 348, -2.35, 0.7), ("hedge", 350, 353, -2.35, 0.6),
    ("hedge", 291.0, 295.6, 2.75, 1.1), ("hedge", 191, 204, 3.1, 0.9), ("hedge", 379, 392, -4.9, 0.55), ("hedge", 256, 336, -8.6, 1.1),
    # lamps of the park and of the street
    *[("lamp", e, -2.9) for e in (136, 162, 188, 214, 240, 260.3, 281.3, 303.0, 341.5, 353.0)], ("bigpole", 324.2, -2.6),
    # poles with wires on the left [e, d, transformer]
    ("pole", 124.0, 2.6, 0), ("pole", 150.0, 2.6, 1), ("pole", 176.0, 2.6, 0), ("pole", 205.0, 2.6, 1), ("pole", 225.0, 2.6, 0), ("pole", 266.6, 2.55, 1), ("pole", 288.9, 2.5, 0), ("pole", 323.6, 2.45, 1), ("pole", 345.6, 2.45, 0), ("pole", 458.7, 3.75, 1),
    # signs [e, d, plates from above, facing: 1 the car, -1 the other way]
    # the stop sign stands 3 m further on in the video. There it stays in sight of a car at the line, and KeiPilot waited on
    ("sign", 288.9, 2.32, "limit30 nopark", 1), ("sign", 275.6, -2.2, "noentry", -1), ("sign", 276.3, -2.2, "leftonly", -1), ("sign", 357.6, -2.25, "tomare crossing", 1), ("sign", 466.0, 3.75, "leftonly nopark crossing", 1), ("sign", 134.0, -2.3, "noentry", -1),
    ("hydrant", 452.7, -2.6),
    ("ubar", 278.0, -2.2), ("ubar", 279.6, -2.2), ("bollard", 331.4, -2.2), ("bollard", 332.9, -2.2), ("bollard", 362.2, -2.35), ("bollard", 365.0, -2.5),
    ("board", 353.7, -2.8), ("guide", 369.5, -2.4), ("letterbox", 290.0, 2.75), ("vending", 351.6, 2.85, 0), ("aboard", 311.4, 2.75), ("aboard", 318.0, 2.75), ("aboard", 283.2, 2.8), ("aboard", 419.0, 4.0), ("aboard", 441.5, 3.9),
    ("planter", 283.4, 288.0, 2.8, 0.75, 1.0), ("planter", 353.2, 361.6, 2.95, 0.6, 0.55),
    # (four more stand in a row before the zebra, e 356.6 - 361.6. KeiPilot, who has never met a cone, takes them for a reason
    # to stand there for good, in whatever colour; they are left out)
    *[("cone", e, 2.3) for e in (200.0, 203.0)], *[("cone", e, 3.2) for e in (380.9, 382.8, 385.2, 388.6)],
    ("bikes", 359.8, 361.4, 2.6), ("bikes", 451.6, 455.2, 3.75), ("bikes", 436.6, 438.6, 4.3),
    ("louver", 380.2, 384.4, 4.25, 8.4), ("steelfence", 385.0, 390.6, 4.2, 2.2),
    # fences [e from, e to, d]
    ("guard", 387.5, 408.5, -3.45), ("guard", 409.5, 421.0, -2.35), ("net", 443.5, 468.5, 3.75),
    ("wallgate", 304.0, 308.4, 3.1),
    ("streetlamp", 445.0, 3.7), ("mirror", 420.3, -2.5), ("booth", 422.5, -4.4),
    *[("vending", e, -2.75, k) for k, e in enumerate((444.6, 446.0, 447.9, 449.5))], ("icebox", 451.3, -2.75),
    # standing vehicles [kind, e, d, colour, 1 along the street / 0 nose to it]
    ("car", "kei", 279.0, 4.7, "orange", 0), ("car", "van", 301.6, 4.9, "silver", 0), ("truck", 332.6, 2.28), ("car", "kei", 433.6, 3.0, "black", 1), ("car", "kei", 449.0, 3.0, "navy", 1),
    *[("car", k, 251.2 + 2.55 * i, 6.0, c, 0) for i, (k, c) in enumerate((("van", "white"), ("van", "black"), ("hatch", "black"), ("hatch", "white"), ("hatch", "silver"), ("van", "black")))],
]
