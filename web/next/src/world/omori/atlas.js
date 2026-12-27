// Where each printed thing of 大森駅前 lies on the canvas that print.js draws (pixels), and its uv rectangle.
export const W = 4096, H = 2048, PLATES = 24, TALLS = 10, BANDS = 12;
export const R = {};
for (let i = 0; i < BANDS; i++) R[`b${i}`] = [(i % 4) * 1024, Math.floor(i / 4) * 128, 1024, 128];
for (let i = 0; i < PLATES; i++) R[`t${i}`] = [(i % 12) * 256, 384 + Math.floor(i / 12) * 200, 256, 200];
for (let i = 0; i < TALLS; i++) R[`v${i}`] = [i * 150, 784, 150, 760];
for (let i = 0; i < 4; i++) R[`m${i}`] = [1500 + i * 250, 784, 250, 420];                              // vending machines
for (let i = 0; i < 6; i++) R[`p${i}`] = [2500 + i * 170, 784, 170, 240];                              // posters and menus
Object.assign(R, { r0: [0, 1560, 900, 220], r1: [920, 1560, 900, 220], r2: [1840, 1560, 900, 220], s0: [2760, 1560, 420, 230], guide: [3072, 384, 480, 380], notice: [3568, 384, 260, 380], stopname: [3840, 384, 250, 250], stoptable: [3840, 640, 250, 130],
  stop: [1500, 1220, 288, 252], limit30: [1800, 1220, 200, 200], nopark: [2010, 1220, 200, 200], noentry: [2220, 1220, 200, 200], leftonly: [2430, 1220, 200, 200], crossing: [2640, 1220, 200, 200], hydrant: [2850, 1220, 200, 200], oneway: [3060, 1220, 400, 132], parking: [3480, 1220, 200, 200], taxi: [3700, 1220, 200, 76],
  board: [1500, 1480, 300, 70], station: [2500, 1040, 900, 120], busfront: [3420, 1040, 420, 100], fan: [3540, 784, 220, 150], meter: [3780, 784, 120, 130], name: [3200, 1560, 480, 100], wall: [3200, 1680, 700, 110], cone: [3700, 1300, 60, 60], post: [3920, 784, 160, 260], park_band: [0, 1800, 1400, 136], park_yellow: [1420, 1790, 560, 250], park_red: [3950, 1300, 130, 712] });
for (let i = 0; i < 4; i++) R[`b${BANDS + i}`] = [1990 + (i % 2) * 975, 1800 + (i >> 1) * 124, 960, 120];      // more bands, for a town that has them
// and what 浅草 prints where this canvas is empty: four bands, a tall sign, three curtains of shop doors, the board over 雷門
Object.assign(R, { b16: [1808, 1424, 1024, 126], b17: [2850, 1424, 1024, 126], b18: [0, 1937, 900, 110], b19: [0, 1800, 1090, 134], v10: [3950, 1300, 130, 712], n0: [3520, 944, 198, 94], n1: [3720, 944, 198, 94], n2: [3681, 1553, 254, 122], plaque: [3841, 1057, 254, 110] });
// the pictures on the screens of 渋谷, where that town prints neither r0..r2, s0, park_* nor b12..b15, b18, b19; and the sign on its silver tower
Object.assign(R, { ad0: [0, 1560, 860, 484], ad1: [866, 1560, 860, 484], ad2: [1732, 1560, 500, 484], ad3: [2238, 1560, 500, 484], ad4: [2744, 1560, 440, 484], kei: [3568, 384, 260, 380] });
/** uv rectangles [u0, v0, u1, v1], v upwards, drawn slightly inside. */
export const ATLAS = Object.fromEntries(Object.entries(R).map(([k, [x, y, w, h]]) => [k, [(x + 1) / W, 1 - (y + h - 1) / H, (x + w - 1) / W, 1 - (y + 1) / H]]));
