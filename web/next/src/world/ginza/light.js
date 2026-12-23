// The light of a town at night, worked out in the builder's thread: every shop front, sign, lit window and lamp gives light
// into the street (and only as far as the houses let it through), summed up on a grid over the streets, 2 m wide and in eight
// levels that lie the closer the lower. For each colour the light from all around (E / 4 of every source) and its direction.
export const LEVELS = 8, CELL = 2, height = (l) => 1.2 * (2 ** (l / 1.5) - 1);
const REACH = 30;

/** list: [x, y, z, nx, ny, nz, r, g, b, kind]: plan position, the way it faces (0, 0, 0: all round), kcd straight ahead. S: the streets
 *  (light is wanted there), houses: blocks.js. */
export function volume(list, S, houses, box) {
  const W = Math.ceil((box[2] - box[0]) / CELL), H = Math.ceil((box[3] - box[1]) / CELL), n = W * H, tall = new Float32Array(4 * n), D = Array.from({ length: 3 }, () => new Float32Array(n * LEVELS * 4)), w2 = 2 * W, h2 = 2 * H;
  // how high it is built, on 1 m
  for (const b of houses) { const x0 = Math.max(0, Math.floor(b.x - b.R - box[0])), x1 = Math.min(w2 - 1, Math.ceil(b.x + b.R - box[0])), y0 = Math.max(0, Math.floor(b.y - b.R - box[1])), y1 = Math.min(h2 - 1, Math.ceil(b.y + b.R - box[1])), p = b.ring; for (let j = y0; j <= y1; j++) for (let i = x0; i <= x1; i++) { const x = box[0] + i + 0.5, y = box[1] + j + 0.5; let inn = false; for (let a = 0, c = p.length - 1; a < p.length; c = a++) if ((p[a][1] > y) !== (p[c][1] > y) && x < (p[c][0] - p[a][0]) * (y - p[a][1]) / (p[c][1] - p[a][1]) + p[a][0]) inn = !inn; if (inn) tall[j * w2 + i] = Math.max(tall[j * w2 + i], b.h); } }
  const wanted = new Uint8Array(n); for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const x = box[0] + (i + 0.5) * CELL, y = box[1] + (j + 0.5) * CELL, t = tall[(2 * j) * w2 + 2 * i] + tall[(2 * j) * w2 + 2 * i + 1] + tall[(2 * j + 1) * w2 + 2 * i] + tall[(2 * j + 1) * w2 + 2 * i + 1]; wanted[j * W + i] = S.inside(x, y, 3) && t < 1 && S.pubSd(x, y) > -8 ? 1 : 0; }
  const Z = Array.from({ length: LEVELS }, (_, l) => Math.max(0.15, height(l)));
  for (const [x, y, z, nx, ny, nz, r, g, b, kind] of list) {
    const top = Math.max(r, g, b), reach = Math.min(REACH, Math.sqrt(top / 0.0004)), i0 = Math.max(0, Math.floor((x - reach - box[0]) / CELL)), i1 = Math.min(W - 1, Math.floor((x + reach - box[0]) / CELL)), j0 = Math.max(0, Math.floor((y - reach - box[1]) / CELL)), j1 = Math.min(H - 1, Math.floor((y + reach - box[1]) / CELL));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const k = j * W + i; if (!wanted[k]) continue; const dx = box[0] + (i + 0.5) * CELL - x, dy = box[1] + (j + 0.5) * CELL - y, d2 = dx * dx + dy * dy; if (d2 > reach * reach || nx * dx + ny * dy < -1.5 && kind !== 1) continue;
      // through the houses it does not go
      const d = Math.sqrt(d2), m = Math.floor(d / 1.1); let ok = true; for (let q = 1; q < m && ok; q++) { const t = q / m, a = Math.floor(x + dx * t - box[0]), c = Math.floor(y + dy * t - box[1]); if (a >= 0 && c >= 0 && a < w2 && c < h2 && q * 1.1 > 1.2 && tall[c * w2 + a] > 3) ok = false; } if (!ok) continue;
      const fade = Math.min(1, (reach - d) / 6);
      for (let l = 0; l < LEVELS; l++) { const dz = Z[l] - z, q2 = d2 + dz * dz + 1.1, q = Math.sqrt(q2), c = kind === 1 ? 1 : kind === 2 ? Math.max(0.05, -dz / q) ** 0.6 : Math.max(0, (nx * dx + ny * dy + nz * dz) / q); if (c <= 0) continue; const e = c * fade / q2 / 4, o = (l * n + k) * 4, u = -dx / q * e, v = -dz / q * e, w = dy / q * e; for (let a = 0; a < 3; a++) { const f = a === 0 ? r : a === 1 ? g : b, T = D[a]; T[o] += f * e; T[o + 1] += f * u; T[o + 2] += f * v; T[o + 3] += f * w; } }
    }
  }
  // what the ground and the walls send on, and the cells inside the walls filled from their neighbours so that nothing bleeds dark
  const out = new Uint16Array(n * LEVELS * 3 * 4), F = new Float32Array(1), I = new Uint32Array(F.buffer), half = (x) => { F[0] = x; const f = I[0], s = (f >> 16) & 0x8000, e = ((f >> 23) & 255) - 112; if (e <= 0) { if (e < -10) return s; const m = (f & 0x7fffff) | 0x800000; return s | (m >> (14 - e)); } return e > 30 ? s | 0x7bff : s | (e << 10) | ((f >> 13) & 1023); };
  for (let a = 0; a < 3; a++) { const T = D[a]; for (let l = 0; l < LEVELS; l++) { let done = wanted.slice(); for (let pass = 0; pass < 2; pass++) { const next = done.slice(); for (let j = 1; j < H - 1; j++) for (let i = 1; i < W - 1; i++) { const k = j * W + i; if (done[k]) continue; let m = 0, s0 = 0, s1 = 0, s2 = 0, s3 = 0; for (let v = -1; v <= 1; v++) for (let u = -1; u <= 1; u++) { const q = k + v * W + u; if (!done[q]) continue; const o = (l * n + q) * 4; m++; s0 += T[o]; s1 += T[o + 1]; s2 += T[o + 2]; s3 += T[o + 3]; } if (m) { const o = (l * n + k) * 4; T[o] = s0 / m; T[o + 1] = s1 / m; T[o + 2] = s2 / m; T[o + 3] = s3 / m; next[k] = 1; } } done = next; }
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const o = (l * n + j * W + i) * 4, q = ((a * LEVELS + l) * n + (H - 1 - j) * W + i) * 4; out[q] = half(T[o] * 1.28); out[q + 1] = half(T[o + 1]); out[q + 2] = half(T[o + 2]); out[q + 3] = half(T[o + 3]); } } }
  return { data: out, W, H, D: LEVELS * 3, rect: [box[0], box[1] + H * CELL, W * CELL, H * CELL] };
}
