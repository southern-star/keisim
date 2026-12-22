// Deterministic value noise shared by the terrain, the road surface and the scatter. Plain JS: also runs under node.
export function hash2(x, y) {
  let h = Math.imul(x | 0, 1619) ^ Math.imul(y | 0, 31337);
  h = Math.imul(h ^ (h >>> 15), 0x1b873593);
  return ((h ^ (h >>> 13)) >>> 0) / 4294967296;
}
const fade = (t) => t * t * t * (t * (t * 6 - 15) + 10);
/** Value noise in [0, 1], C2 continuous. */
export function noise2(x, y) {
  const i = Math.floor(x), j = Math.floor(y), u = fade(x - i), v = fade(y - j);
  const a = hash2(i, j), b = hash2(i + 1, j), c = hash2(i, j + 1), d = hash2(i + 1, j + 1);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
export function fbm2(x, y, oct = 4, gain = 0.5, lac = 2.03) {
  let a = 1, s = 0, n = 0;
  for (let k = 0; k < oct; k++) { s += a * noise2(x + 17.3 * k, y - 9.1 * k); n += a; a *= gain; x *= lac; y *= lac; }
  return s / n;
}
export function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => { s = (s + 0x6d2b79f5) >>> 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
export const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
export const lerp = (a, b, t) => a + (b - a) * t;
export const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
