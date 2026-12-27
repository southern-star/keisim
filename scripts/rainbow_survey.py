"""レインボーブリッジ as a driving video shows it: the numbers read off it by eye, for export_rainbow.py and web/next/src/world/rainbow.

The blueprint is one clip of Turing's driving footage (https://tur.ing/driving-footage/, the 7th of the page), looked at and
described here in words and numbers. Nothing of the video itself is in this repository: no picture is cut out of it, people,
number plates and the lettering on lorries are not taken over.

The clip shows 40 seconds of the 首都高 11号台場線 towards 芝浦, low sun ahead on the left over the bay, from the bend north of
お台場 up to the joint where the hanging part of the bridge begins. At about 18 m/s that ties it to the plan: the second t is
near s = 1480 + 18 t metres along the map's line (WAYS of export_rainbow.py), and three things agree with it: the ramp of the
台場 entrance beside the road (8 .. 23 s), its nose (23 s) and the joint at the anchorage (39.8 s).

What it does not show is made up: everything before that bend (the tunnel, the 湾岸線 and the junction, where only the course, the
heights and the number of lanes are real), the bridge itself beyond the joint (its measures are the 3D city
model's), the bend at 芝浦, the other direction seen from behind, and all lettering that could not be read."""

# across the road, metres
LANE = 3.5                       # between the lines
SHOULDER = (0.75, 0.70)          # left and right of the two lanes, on the approaches
SHOULDER_BRIDGE = (1.5, 1.3)     # and on the bridge (the model's)
WALL = 0.40                      # a barrier of pale concrete
WALL_H = 0.95                    # its top above the road
DASH = (4.0, 6.0)                # line and gap between the lanes
MERGE_DASH = (2.5, 2.5, 0.40)    # line, gap, width along the lane from the entrance

# along the road, metres of the map's line
ZEBRA = (1885, 1925)             # the nose of the entrance: hatched, with orange posts
MERGE = (1905, 2075)             # the lane beside it, then it is over (taper of about 50 m)
FENCES = [(1330, 1512), (1932, 2194), (3080, 3560)]          # a wire fence 1.75 m high on the left wall; the last one is made up
FENCE = (1.75, 2.5)              # height above the wall, metres from post to post
JOINT = 2199                     # the toothed joint at the anchorage
LAMPS = (40.0, 10.4, 2.0)        # metres from pole to pole, height above the road, length of the arm: poles on both outer walls
# gantries: (s, over which side, signs [(from the middle of the carriageway, width, height, what)]). opp: they face the others
GANTRIES = [(1628, "both", "back"), (1945, "opp", "back"), (2118, "opp", "back"), (3300, "own", "front"), (3565, "own", "front")]
SIGNS = [(1712, "panel"), (1745, "warn"), (2062, "board"), (2128, "speed"), (2160, "exit")]      # on poles at the left wall

# over the three lanes of the 湾岸線, before the ramp leaves it. Made up: the clip begins behind the junction
AHEAD = [(-760, "soon"), (-300, "now"), (-30, "now")]

# colours, linear rgb
CONCRETE = (.52, .49, .43)       # the walls in the low sun, pale and warm
STEEL = (.60, .60, .57)          # towers and cables: off-white
ASPHALT = (.055, .054, .056)
SUN = (16.1, 300)                # solar time and day of the year that put the sun where it stands in the clip
