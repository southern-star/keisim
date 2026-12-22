// Where each printed thing lies on the canvas that print.js draws (pixels), and its uv rectangle.
export const W = 2048, H = 1024;
export const R = { fan: [0, 0, 300, 204], stop: [320, 0, 480, 424], oneway: [0, 440, 600, 200], limit: [620, 440, 256, 256], noentry: [890, 440, 256, 256], vend: [1200, 0, 420, 768], park: [0, 660, 600, 300], ad: [1640, 0, 200, 560], ad2: [1850, 0, 190, 560], addr: [1640, 580, 110, 380], band: [1770, 580, 128, 256], vend2: [1160, 780, 0, 0], meter: [1200, 780, 200, 220], name: [620, 720, 260, 130], post: [900, 720, 260, 130], notice: [1420, 780, 200, 240] };
/** uv rectangles [u0, v0, u1, v1], v upwards, drawn slightly inside */
export const ATLAS = Object.fromEntries(Object.entries(R).map(([k, [x, y, w, h]]) => [k, [(x + 1) / W, 1 - (y + h - 1) / H, (x + w - 1) / W, 1 - (y + 1) / H]]));
