// Where each printed thing of Ginza lies on the canvas that print.js draws (pixels), and its uv rectangle.
export const W = 4096, H = 2560, TENANTS = 68, TALLS = 24, BANDS = 12, BOARDS = 5;
export const R = {};
for (let i = 0; i < TENANTS; i++) R[`t${i}`] = [(i % 17) * 240, Math.floor(i / 17) * 180, 240, 180];
for (let i = 0; i < TALLS; i++) R[`v${i}`] = [i * 170, 720, 170, 900];
for (let i = 0; i < BANDS; i++) R[`b${i}`] = [(i % 4) * 1024, 1620 + Math.floor(i / 4) * 120, 1024, 120];
for (let i = 0; i < BOARDS; i++) R[`a${i}`] = [i * 620, 1980, 620, 580];
Object.assign(R, { stop: [3100, 1980, 288, 252], oneway: [3400, 1980, 360, 120], limit: [3400, 2110, 130, 130], noentry: [3540, 2110, 130, 130], taxi: [3680, 2110, 200, 76], menu: [3770, 1980, 150, 120], menu2: [3930, 1980, 150, 120], street0: [3100, 2250, 480, 90], street1: [3100, 2350, 480, 90], street2: [3100, 2450, 480, 90], street3: [3600, 2250, 480, 90], street4: [3600, 2350, 480, 90], street5: [3600, 2450, 480, 90] });
/** uv rectangles [u0, v0, u1, v1], v upwards, drawn slightly inside. */
export const ATLAS = Object.fromEntries(Object.entries(R).map(([k, [x, y, w, h]]) => [k, [(x + 1) / W, 1 - (y + h - 1) / H, (x + w - 1) / W, 1 - (y + 1) / H]]));
