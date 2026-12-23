// How the people move: from where somebody is, how fast they go and how far they have come in their stride to the place of
// every bone. The foot on the ground stays where it stands (it lands on the heel, rolls flat and leaves over the ball);
// knees and hips follow from there. Body axes: forward x, up y, right z, for somebody 1.70 m tall.
import { BONE, BONES, HAND, JOINT } from './figure.js';

const TAU = Math.PI * 2, clamp = (x, a, b) => Math.max(a, Math.min(b, x)), mix = (a, b, t) => a + (b - a) * t, smooth = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); }, frac = (x) => x - Math.floor(x);
const THIGH = Math.hypot(JOINT.shinR[0] - JOINT.thighR[0], JOINT.shinR[1] - JOINT.thighR[1]), SHIN = Math.hypot(JOINT.footR[0] - JOINT.shinR[0], JOINT.footR[1] - JOINT.shinR[1]), ANKLE = JOINT.footR[1], HEEL = -0.055, BALL = 0.105;
const STAND = 0.61;                                  // share of the cycle that a foot is on the ground

// 3 x 3 matrices, row by row
const mul = (A, B) => [A[0] * B[0] + A[1] * B[3] + A[2] * B[6], A[0] * B[1] + A[1] * B[4] + A[2] * B[7], A[0] * B[2] + A[1] * B[5] + A[2] * B[8], A[3] * B[0] + A[4] * B[3] + A[5] * B[6], A[3] * B[1] + A[4] * B[4] + A[5] * B[7], A[3] * B[2] + A[4] * B[5] + A[5] * B[8], A[6] * B[0] + A[7] * B[3] + A[8] * B[6], A[6] * B[1] + A[7] * B[4] + A[8] * B[7], A[6] * B[2] + A[7] * B[5] + A[8] * B[8]];
const app = (A, x, y, z) => [A[0] * x + A[1] * y + A[2] * z, A[3] * x + A[4] * y + A[5] * z, A[6] * x + A[7] * y + A[8] * z];
const Rx = (a) => { const c = Math.cos(a), s = Math.sin(a); return [1, 0, 0, 0, c, -s, 0, s, c]; }, Ry = (a) => { const c = Math.cos(a), s = Math.sin(a); return [c, 0, s, 0, 1, 0, -s, 0, c]; }, Rz = (a) => { const c = Math.cos(a), s = Math.sin(a); return [c, -s, 0, s, c, 0, 0, 0, 1]; };
/** Turns something that points along a in the rest pose so that it points along b, its hinge (z) kept level. */
const basis = (d) => { const l = Math.hypot(...d) || 1, y = [-d[0] / l, -d[1] / l, -d[2] / l]; let x = [y[1], -y[0], 0]; const m = Math.hypot(...x) || 1; x = x.map((v) => v / m); const z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]; return [x, y, z]; };
const aim = (a, b) => { const A = basis(a), B = basis(b), M = []; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) M.push(B[0][i] * A[0][j] + B[1][i] * A[1][j] + B[2][i] * A[2][j]); return M; };
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], REST = { thigh: sub(JOINT.shinR, JOINT.thighR), shin: sub(JOINT.footR, JOINT.shinR), arm: sub(JOINT.foreR, JOINT.armR), fore: sub(HAND, JOINT.foreR) };

/** The foot at u (0..1 of the cycle, 0: the heel lands): [ankle x from the hip, ankle height, pitch (+ toes up)]. reach: how
 *  far the body goes on in one cycle; w: 0 standing .. 1 walking. */
function foot(u, reach, lift) {
  const half = reach * STAND / 2; let x, y, a;
  if (u < STAND) {      // on the ground: it goes back as fast as the body goes on
    const t = u / STAND, gx = half - reach * u, up = 0.30 * (1 - smooth(t / 0.16)), off = 0.85 * Math.pow(clamp((t - 0.52) / 0.48, 0, 1), 1.7); a = up - off; const px = off > 0 ? BALL : HEEL, c = Math.cos(a), s = Math.sin(a);      // rolls about the heel, then about the ball
    x = gx + px - px * c - ANKLE * s; y = ANKLE * c - px * s;
  } else {
    const t = (u - STAND) / (1 - STAND), e = smooth(t) * 0.55 + t * 0.45, a0 = -0.85, a1 = 0.30, x0 = -half + BALL - BALL * Math.cos(a0) - ANKLE * Math.sin(a0), y0 = ANKLE * Math.cos(a0) - BALL * Math.sin(a0), x1 = half + HEEL - HEEL * Math.cos(a1) - ANKLE * Math.sin(a1), y1 = ANKLE * Math.cos(a1) - HEEL * Math.sin(a1); x = mix(x0, x1, e) + 0.02 * Math.sin(Math.PI * t); y = mix(y0, y1, smooth(t * 1.5)) + lift * Math.sin(Math.PI * clamp(t * 1.15, 0, 1)) * (1 - 0.45 * t); a = mix(a0, a1, smooth(t * 1.25));
  }
  return [x, y, a];
}

/** p: {x, y, z, yaw (three.js axes), phase, vel, stand (s), height, look (0..1, somebody's own), t}, k: how they are built
 *  {arms: 'free' | 'bag' | 'shoulder', heel, narrow, slow}. Writes BONES x 3 rows of four numbers from O[o]. */
export function pose(p, k, O, o) {
  const w = p.walk, s = p.height / 1.7, q = p.look, ph = frac(p.phase / TAU), reach = p.reach / s * (k.narrow ? 0.62 : 1), u = [ph, frac(ph + 0.5)], idle = 1 - w, t = p.t + q * 50, sway = Math.sin(t * 0.55 + q * 9) * idle, lean = q < 0.5 ? 1 : -1;
  // the hips: up over the standing leg, down between the steps
  const bob = -0.020 * Math.cos(4 * Math.PI * (ph - 0.06)) * w * (k.narrow ? 0.5 : 1), side = Math.sin(TAU * (ph - 0.055)), hz = (0.020 * side * w) + idle * 0.026 * lean * (0.7 + 0.3 * Math.sin(t * 0.21)), hy = JOINT.pelvis[1] - 0.030 * w - 0.010 * idle + bob + (k.heel || 0), tw = 0.10 * Math.cos(TAU * ph) * w * (k.narrow ? 0.5 : 1);      // the right leg forward: the pelvis turned to the left
  const P = mul(Ry(tw), Rx(0.045 * side * w + idle * 0.05 * lean)), hip = [0, hy, hz], put = (b, R, j) => { const r = JOINT_[b]; for (let i = 0; i < 3; i++) { const a = o + b * 12 + i * 4, A = R[3 * i], B = R[3 * i + 1], C = R[3 * i + 2]; L[a - o] = A; L[a - o + 1] = B; L[a - o + 2] = C; L[a - o + 3] = j[i] - (A * r[0] + B * r[1] + C * r[2]); } };
  put(BONE.pelvis, P, hip);
  // the trunk against the pelvis, a little forward; breathing and swaying when they stand
  const cx = -(0.030 + 0.03 * (q - 0.5)) * w - 0.012 * Math.sin(t * 1.3) * idle * 0.4 - (k.stoop || 0), C = mul(Ry(-tw * 1.1 + 0.05 * sway), mul(Rx(-0.03 * side * w - 0.035 * lean * idle), Rz(cx))), cj = add(hip, app(P, ...sub(JOINT.chest, JOINT.pelvis))); put(BONE.chest, C, cj);
  // the head: level, looking about
  const about = 0.22 * Math.sin(t * 0.31 + q * 20) * Math.sin(t * 0.13) + idle * 0.30 * Math.sin(t * 0.4 + q * 7), H = mul(Ry(about + (p.turn || 0)), Rz((k.phone ? -0.42 : -0.05) + 0.02 * Math.sin(4 * Math.PI * ph) * w)), hj = add(cj, app(C, ...sub(JOINT.head, JOINT.chest))); put(BONE.head, H, hj);
  // ---- the legs
  for (const [e, a, b, c, i] of [[-1, BONE.thighL, BONE.shinL, BONE.footL, 1], [1, BONE.thighR, BONE.shinR, BONE.footR, 0]]) {
    const J = add(hip, app(P, 0, JOINT.thighR[1] - JOINT.pelvis[1], e * JOINT.thighR[2])), f = foot(u[i], reach, 0.045), free = e === lean ? 0 : 1, sx = free * 0.05 * (q > 0.3 ? 1 : -0.6), fx = mix(sx, f[0], w), fy = mix(ANKLE, f[1], w) + (k.heel || 0) * (1 - 0), fa = f[2] * w, fz = e * mix(0.105 + 0.01 * free, k.narrow ? 0.05 : 0.072, w), toe = -e * mix(0.16 + 0.12 * free, 0.09, w);
    let dx = fx - J[0], dy = fy - J[1], dz = fz - J[2], d = Math.hypot(dx, dy, dz); const max = (THIGH + SHIN) * 0.9985; if (d > max) { const m = max / d; dx *= m; dy *= m; dz *= m; d = max; }
    const A = Math.acos(clamp((THIGH * THIGH + d * d - SHIN * SHIN) / (2 * THIGH * d), -1, 1)), g = Math.atan2(dx, -dy) + A, l = Math.hypot(dx, dy), th = [Math.sin(g) * THIGH, -Math.cos(g) * THIGH, dz * THIGH / d], kn = add(J, th), an = add(J, [dx, dy, dz]); void l;
    put(a, aim(REST.thigh, th), J); put(b, aim(REST.shin, sub(an, kn)), kn); put(c, mul(Ry(toe), Rz(fa - (k.heel ? 0 : 0))), an);
  }
  // ---- the arms: against the legs; a bag in the hand holds one still, a strap over the shoulder the other
  const sw = 0.42 * Math.cos(TAU * ph) * w * (0.75 + 0.5 * q) * (k.narrow ? 0.4 : 1); let hand = null, Rf = null;
  for (const [e, a, b] of [[-1, BONE.armL, BONE.foreL], [1, BONE.armR, BONE.foreR]]) {
    const J = add(cj, app(C, JOINT.armR[0] - JOINT.chest[0], JOINT.armR[1] - JOINT.chest[1], e * JOINT.armR[2] * (k.woman ? 0.90 : 1))), carry = k.item && e > 0, strap = k.strap && e < 0 && !p.rain, up = k.phone && e > 0 && !k.item ? 1 : 0, rain = p.rain && e < 0; let g = -e * sw * (carry ? 0.35 : strap ? 0.25 : 1) + 0.03, f = 0.22 + 0.24 * Math.max(0, g) + (carry ? -0.12 : 0) + (strap ? 1.0 : 0); if (strap) g -= 0.18; if (up) { g = 0.42; f = 1.72; } if (rain) { g = 0.30 + g * 0.1; f = 2.02; } if (k.obi) { g = 0.25 + g * 0.3; f = 1.15; }
    const ab = e * (0.10 + 0.05 * (k.puff ? 1 : 0) + 0.02 * idle), up1 = [Math.sin(g) * Math.cos(ab), -Math.cos(g) * Math.cos(ab), Math.sin(ab)], v = app(C, ...up1), LEN = Math.hypot(...REST.arm), E = add(J, v.map((x) => x * LEN)), g2 = g + f, in2 = e * (up || k.obi || rain ? -0.45 : 0.04), v2 = app(C, Math.sin(g2) * Math.cos(in2), -Math.cos(g2) * Math.cos(in2), Math.sin(in2)), m = (r) => [r[0], r[1], e * r[2]], R1 = aim(m(REST.arm), v), R2 = aim(m(REST.fore), v2); put(a, R1, J); put(b, R2, E); if (rain) put(BONE.brolly, mul(mul(Rx(0.10), Rz(0.20 + 0.03 * Math.sin(t))), Ry(q * 6)), add(E, v2.map((x) => x * Math.hypot(...REST.fore)))); if (e > 0) { hand = add(E, v2.map((x) => x * Math.hypot(...REST.fore))); Rf = R2; }
  }
  // what hangs from the right hand swings after it
  put(BONE.item, k.brolly && p.rain ? NONE : k.item ? mul(Ry(0.12 * q), Rz(0.10 * Math.sin(TAU * ph - 0.7) * w + (k.brolly ? 0.10 : 0))) : Rf, add(hand, [0, -0.012, 0]));
  // ---- into the world
  const co = Math.cos(p.yaw), si = Math.sin(p.yaw); for (let b = 0; b < BONES; b++) for (let c = 0; c < 4; c++) { const i = b * 12 + c, X = L[i], Y = L[i + 4], Z = L[i + 8], m = o + i; O[m] = s * (co * X + si * Z) + (c === 3 ? p.x : 0); O[m + 4] = s * Y + (c === 3 ? p.y : 0); O[m + 8] = s * (co * Z - si * X) + (c === 3 ? p.z : 0); }
}
const NONE = new Array(9).fill(0), L = new Float64Array(BONES * 12), JOINT_ = Object.entries(BONE).reduce((a, [k, i]) => { a[i] = JOINT[k]; return a; }, []); function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
