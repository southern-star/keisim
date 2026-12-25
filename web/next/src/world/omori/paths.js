// Ways on foot through a town whose pavements are as the map has them: broken by lanes and lots, widened at corners, with
// hedges, steps, parked cars and pillars on them. The shortest way over a grid of half metres (A*), on the pavement where
// there is one and along the wall where there is none.
const H = 0.5, STEP = [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, Math.SQRT2], [1, -1, Math.SQRT2], [-1, 1, Math.SQRT2], [-1, -1, Math.SQRT2]];

/** S: the streets (streets.js); box: [x0, y0, x1, y1]; discs: [x, y, r] and quads: [[x, y] x 4] of what stands in the way. */
export function paths(S, box, discs, quads) {
  const [x0, y0] = box, W = Math.ceil((box[2] - x0) / H), N = W * Math.ceil((box[3] - y0) / H), shut = new Uint8Array(N), G = new Float32Array(N), from = new Int32Array(N), seen = new Int32Array(N), done = new Int32Array(N); let turn = 0;
  const cell = (x, y) => { const i = Math.floor((x - x0) / H), j = Math.floor((y - y0) / H); return i < 0 || j < 0 || i >= W || (j + 1) * W > N ? -1 : j * W + i; }, cx = (c) => x0 + (c % W + 0.5) * H, cy = (c) => y0 + (Math.floor(c / W) + 0.5) * H;
  const around = (ax, ay, bx, by, f) => { for (let x = ax; x <= bx + H; x += H) for (let y = ay; y <= by + H; y += H) { const c = cell(x, y); if (c >= 0 && f(cx(c), cy(c))) shut[c] = 1; } };
  for (const [x, y, r] of discs) { const R = r + 0.22; around(x - R, y - R, x + R, y + R, (u, v) => Math.hypot(u - x, v - y) < R); }
  for (const q of quads) { const xs = q.map((p) => p[0]), ys = q.map((p) => p[1]), m = 0.3; around(Math.min(...xs) - m, Math.min(...ys) - m, Math.max(...xs) + m, Math.max(...ys) + m, (u, v) => { let a = 1, b = 1; for (let i = 0; i < 4; i++) { const p = q[i], n = q[(i + 1) % 4], L = Math.hypot(n[0] - p[0], n[1] - p[1]) || 1, d = ((n[0] - p[0]) * (v - p[1]) - (n[1] - p[1]) * (u - p[0])) / L; if (d < -m) a = 0; if (d > m) b = 0; } return a || b; }); }
  /** What a metre costs there; want: how far from the kerb one likes to walk. */
  const cost = (c, want) => { const x = cx(c), y = cy(c), p = S.pubSd(x, y), r = S.roadSd(x, y); if (p < -0.9) return Infinity; return 1 + (shut[c] ? 30 : 0) + (p < 0.25 ? 25 * (0.25 - p) + 4 : 0) + (r > -0.25 ? 5 + 2 * Math.abs(Math.min(p, 3) - 0.4) : 0.3 * Math.abs(-r - want)); };
  const free = (c) => c >= 0 && !shut[c] && S.pubSd(cx(c), cy(c)) >= 0.35;
  /** The nearest place to stand; paved: rather off the asphalt, also some metres away. */
  function snap([x, y], paved) {
    let best = [x, y], b = 1e9; for (let i = -16; i <= 16; i++) for (let j = -16; j <= 16; j++) { const c = cell(x + i * H, y + j * H); if (!free(c)) continue; const d = Math.hypot(i, j) * H + (S.roadSd(cx(c), cy(c)) > -0.5 ? (paved ? 5 : 2) : 0); if (d < b) { b = d; best = i || j ? [cx(c), cy(c)] : [x, y]; } } return best;
  }
  const heap = [], key = []; const push = (c, k) => { let i = heap.length; heap.push(c); key.push(k); while (i > 0) { const p = (i - 1) >> 1; if (key[p] <= k) break; heap[i] = heap[p]; key[i] = key[p]; i = p; } heap[i] = c; key[i] = k; }, pop = () => { const top = heap[0], c = heap.pop(), k = key.pop(), n = heap.length; if (n) { let i = 0; for (;;) { let q = 2 * i + 1; if (q >= n) break; if (q + 1 < n && key[q + 1] < key[q]) q++; if (key[q] >= k) break; heap[i] = heap[q]; key[i] = key[q]; i = q; } heap[i] = c; key[i] = k; } return top; };
  /** The points to walk by from a to b (without a, with b last). */
  function way(a, b, want = 1.5) {
    const s = cell(...a), e = cell(...b); if (s < 0 || e < 0 || Math.hypot(b[0] - a[0], b[1] - a[1]) < 1.2) return [b]; turn++; heap.length = key.length = 0; const guess = (c) => Math.hypot(cx(c) - b[0], cy(c) - b[1]); G[s] = 0; seen[s] = turn; from[s] = -1; push(s, guess(s)); let left = 90000;
    while (heap.length && left-- > 0) { const c = pop(); if (c === e) break; if (done[c] === turn) continue; done[c] = turn; const i = c % W; for (const [dx, dy, l] of STEP) { const u = i + dx, n = c + dx + dy * W; if (u < 0 || u >= W || n < 0 || n >= N || done[n] === turn) continue; const g = G[c] + l * H * cost(n, want); if (g < Infinity && (seen[n] !== turn || g < G[n])) { seen[n] = turn; G[n] = g; from[n] = c; push(n, g + guess(n)); } } }
    if (seen[e] !== turn) return [b]; const P = [b]; for (let c = from[e]; c >= 0 && c !== s; c = from[c]) P.push([cx(c), cy(c)]); P.push(a); return thin(P.reverse()).slice(1);
  }
  /** Without the steps of the grid; no two points more than 12 m apart. */
  function thin(P) {
    const Q = P.map((p, i) => { if (i < 2 || i > P.length - 3) return p; const s = [0, 0]; for (let k = -2; k <= 2; k++) { s[0] += P[i + k][0] / 5; s[1] += P[i + k][1] / 5; } return s; }), out = [Q[0]]; let i = 0;
    while (i < Q.length - 1) { let j = i + 1; for (let k = i + 2; k < Q.length && k <= i + 24; k++) { const a = Q[i], b = Q[k], L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; let ok = true; for (let m = i + 1; m < k && ok; m++) ok = Math.abs((Q[m][0] - a[0]) * (b[1] - a[1]) - (Q[m][1] - a[1]) * (b[0] - a[0])) / L < 0.22; if (!ok) break; j = k; } out.push(Q[j]); i = j; } return out;
  }
  return { way, snap, shut, cell };
}
