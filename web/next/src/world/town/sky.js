// How much of the sky the houses of a town leave open to its streets.

/** On a 2 m plan grid (r), for the light in the lanes. houses: [{x, y, yaw, l, t, top}], box: [x0, y0, x1, y1]. */
export function skyMap(houses, box, org) {
  const cs = 2, [x0, y0, x1, y1] = box, W = Math.ceil((x1 - x0) / cs), H = Math.ceil((y1 - y0) / cs), h = new Float32Array(W * H), D = new Float32Array(W * H * 4), dir = Array.from({ length: 8 }, (_, k) => [Math.cos(k * Math.PI / 4), Math.sin(k * Math.PI / 4)]), far = [1.5, 3, 5, 7.5, 11, 16, 24];
  for (const b of houses) { const c = Math.cos(b.yaw), s = Math.sin(b.yaw), R = Math.hypot(b.l, b.t) / 2; for (let j = Math.max(0, Math.floor((b.y - R - y0) / cs)); j <= Math.min(H - 1, Math.floor((b.y + R - y0) / cs)); j++) for (let i = Math.max(0, Math.floor((b.x - R - x0) / cs)); i <= Math.min(W - 1, Math.floor((b.x + R - x0) / cs)); i++) { const dx = x0 + (i + 0.5) * cs - b.x, dy = y0 + (j + 0.5) * cs - b.y; if (Math.abs(dx * c + dy * s) < b.l / 2 && Math.abs(-dx * s + dy * c) < b.t / 2) h[j * W + i] = Math.max(h[j * W + i], b.top); } }
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { let open = 0; for (const [ca, sa] of dir) { let t = 0; for (const d of far) { const q = Math.floor(i + ca * d / cs + 0.5), w = Math.floor(j + sa * d / cs + 0.5); if (q < 0 || w < 0 || q >= W || w >= H) break; t = Math.max(t, (h[w * W + q] - 0.8) / d); } open += 1 / (1 + t * t); } const o = ((H - 1 - j) * W + i) * 4; D[o] = h[j * W + i] ? 0.55 : 0.12 + 0.88 * open / 8; D[o + 2] = 0.10; D[o + 3] = 1; }
  return { D, W, H, rect: [x0 - org[0], org[1] - (y0 + H * cs), 1 / (W * cs), 1 / (H * cs)] };
}
