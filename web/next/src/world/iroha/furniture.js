// What stands along the pass: brown guardrails (a national park), marker posts, arrow boards round the outside of the
// bends and at every bend its letter of the いろは (20 letters up, 28 down). The boards are drawn here after no particular original.
import * as THREE from 'three';
import { makeMaterial } from '../../engine/core.js';
import { printed } from '../../engine/bake.js';
import { Geo } from '../plants.js';
import { mergeGeos } from '../forest.js';
import { OPEN } from './pass.js';
import { SLICE } from './ground.js';

export function furniture({ world, road, land, E }) {
  const len = road.len, row = (q, s) => E[q][((Math.round(s) % len) + len) % len], put = (g, m, o) => { const q = new THREE.Mesh(g, m); g.computeBoundingSphere(); world.add(q, o); };
  const paint = (name, col, rough = '.5') => makeMaterial({ name, side: THREE.DoubleSide, frag: `float g = fbm(vUv * vec2(3., 1.1) + vW.xz * .7), ru = smoothstep(.62, .78, fbm(vW.xz * 2.3 + vW.y * 3.)); s.albedo = mix(vec3(${col}) * (.75 + .45 * g), vec3(.11, .05, .022), ru * .6); s.rough = mix(${rough}, .85, ru); s.f0 = .04;` });
  const brown = paint('rail', '.105, .062, .036'), post = paint('rail-post', '.085, .052, .032'), white = makeMaterial({ name: 'marker', frag: 's.albedo = vec3(.70, .70, .67) * (.8 + .3 * fbm(vW.xz * 3. + vW.y * 5.)); s.rough = .45;' });
  const refl = makeMaterial({ name: 'reflector', frag: 's.albedo = vec3(.75, .28, .02); s.rough = .12; { vec3 V = normalize(uCam - vW); for (int i = 0; i < uLampN; i++) { vec3 L; vec3 E = lampLight(i, vW, L); s.emissive += E * vec3(1., .45, .05) * 60. * pow(sat(dot(L, V)), 400.); } }' });
  const pt = (s, k, o, h) => { const p = road.at(s), e = road.half(s) + o, d = k * e, x = p.x - Math.sin(p.th) * d, y = p.y + Math.cos(p.th) * d; return [x, road.design(x, y, s, d) + h, -y]; };
  // rails: where the land falls away, and round the outside of the bends unless a wall stands there
  const posts = [], marks = [], refs = [], seg = [], O = 0.40, prof = []; for (let i = 0; i <= 14; i++) { const u = i / 14; prof.push([0.045 * (1 - Math.cos(u * Math.PI * 4)) * 0.5 * (u > 0.02 && u < 0.98 ? 1 : 0.4) + 0.012, 0.44 + 0.35 * u]); }
  for (const q of [0, 1]) { const k = q ? 1 : -1, L = E[q]; let a = null; for (const e of L) { const p = e.p, X = p.x - Math.sin(p.th) * k * (e.e + 4), Y = p.y + Math.cos(p.th) * k * (e.e + 4), drop = land.open(X, Y) - e.z, out = p.kappa * k < -0.02, want = e.on === OPEN && e.h < 0.45 && (e.h < -0.5 || drop < -1.2 || (out && drop < 0.8)); if (want && a === null) a = e.s; if (!want && a !== null) { const n = seg.length && seg[seg.length - 1]; if (n && n[0] === q && a - n[2] < 9) n[2] = e.s; else seg.push([q, a, e.s]); a = null; } } if (a !== null) seg.push([q, a, len]); }
  for (const [q, a, b] of seg.filter((x) => x[2] - x[1] > 9)) {
    const k = q ? 1 : -1, all = Math.ceil((b - a) / 0.5), m = Math.max(1, Math.round((b - a) / SLICE)); for (let c = 0; c < m; c++) { const G = new Geo(), j0 = Math.round(all * c / m), n = Math.round(all * (c + 1) / m) - j0; for (let i = 0; i <= n; i++) { const j = j0 + i; const s = Math.min(b, a + j * 0.5), en = Math.min(j, all - j) / 2, fl = en < 2 ? 0.10 * (1 - en / 2) : 0, th = road.at(s).th; prof.forEach(([dx, h], i) => { const u = i / 14, tl = Math.sin(u * Math.PI * 4) * 0.8; G.v(pt(s, k, O + fl - dx, h), [Math.sin(th) * k * 0.8, -tl * 0.6, Math.cos(th) * k * 0.8], [u, s]); }); }
    for (let j = 0; j < n; j++) for (let i = 0; i < 14; i++) { const c = j * 15 + i; G.tri(c, c + 15, c + 1); G.tri(c + 1, c + 15, c + 16); } const g = G.build(); g.computeVertexNormals(); put(g, brown); }
    for (let s = a + 0.7, i = 0; s < b; i++) { const th = road.at(s).th, bend = Math.abs(road.at(s).kappa) > 0.05; posts.push([pt(s, k, O + 0.10, 0.30), th, [0.114, 1.04, 0.114]]); if (i % 2 === 0) refs.push([pt(s, k, O + 0.03, 0.86), th, [0.02, 0.10, 0.09]]); s += bend ? 2 : 3; }
  }
  for (const q of [0, 1]) for (let s = 14; s < len - 6; s += 30) { if (seg.some(([a, b, c]) => a === q && s > b - 2 && s < c + 2) || row(q, s).h > 0.5 || row(q, s).on !== OPEN) continue; const k = q ? 1 : -1, th = road.at(s).th; marks.push([pt(s, k, 0.32, 0.38), th, [0.08, 0.86, 0.08]]); refs.push([pt(s, k, 0.28, 0.72), th, [0.03, 0.10, 0.08]]); }
  // copies of one shape in one mesh for every 80 m square
  const inst = (list, geo, mat) => { const o = new THREE.Object3D(), cells = new Map(); for (const [p, th, sc] of list) { o.position.set(...p); o.rotation.set(0, th, 0); o.scale.set(...sc); o.updateMatrix(); const k = `${Math.floor(p[0] / 80)},${Math.floor(p[2] / 80)}`; if (!cells.has(k)) cells.set(k, []); cells.get(k).push(geo.clone().applyMatrix4(o.matrix)); } for (const c of cells.values()) put(mergeGeos(c), mat); };
  const cyl = new THREE.CylinderGeometry(0.5, 0.5, 1, 8), cube = new THREE.BoxGeometry(1, 1, 1), poles = [];

  // ------------------------------------------------------------------ boards
  const curves = road.T.data.iroha.curves, S = 256, cols = 8, rows = 7, F = '"Hiragino Mincho ProN","Yu Mincho","Noto Serif JP",serif', Fs = '"Hiragino Sans","Noto Sans JP","Yu Gothic",sans-serif', tx = printed(S * cols, S * rows, (c) => {
  curves.forEach((b, i) => { const x = (i % cols) * S, y = Math.floor(i / cols) * S; c.fillStyle = '#3a2415'; c.fillRect(x, y, S, S); c.strokeStyle = '#e9e2d2'; c.lineWidth = 5; c.strokeRect(x + 12, y + 12, S - 24, S - 24); c.fillStyle = '#f4efe2'; c.textAlign = 'center'; c.textBaseline = 'middle'; c.font = `700 142px ${F}`; c.fillText(b.kana, x + S / 2, y + 104); c.font = `700 27px ${Fs}`; c.fillText(`第${b.n}カーブ`, x + S / 2, y + 192); c.font = `600 22px ${Fs}`; c.fillText(`標高 ${Math.round(b.z)} m`, x + S / 2, y + 224); });
  { const x = 7 * S, y = 6 * S; c.fillStyle = '#f2b705'; c.fillRect(x, y, S, S); c.fillStyle = '#15130f'; for (let i = 0; i < 2; i++) { const u = x + 36 + i * 96; c.beginPath(); c.moveTo(u, y + 24); c.lineTo(u + 46, y + 24); c.lineTo(u + 106, y + S / 2); c.lineTo(u + 46, y + S - 24); c.lineTo(u, y + S - 24); c.lineTo(u + 60, y + S / 2); c.fill(); } }
  });
  const B = new Geo(), board = (P, yaw, w, h, cell, flip = false) => { const u0 = (cell % cols) / cols + 0.002, v1 = 1 - Math.floor(cell / cols) / rows - 0.003, u1 = u0 + 1 / cols - 0.004, v0 = v1 - 1 / rows + 0.006, r = [-Math.sin(yaw), 0, -Math.cos(yaw)], n = [Math.cos(yaw), 0, -Math.sin(yaw)], q = []; for (const [a, b] of [[-1, 0], [1, 0], [1, 1], [-1, 1]]) q.push(B.v([P[0] + r[0] * a * w / 2 + n[0] * 0.03, P[1] + b * h, P[2] + r[2] * a * w / 2 + n[2] * 0.03], n, [(a > 0) !== flip ? u1 : u0, b ? v1 : v0])); B.tri(q[0], q[1], q[2]); B.tri(q[0], q[2], q[3]); };
  const backs = []; const face = (P, yaw, w, h, cell, flip) => { board(P, yaw, w, h, cell, flip); backs.push([[P[0], P[1] + h / 2, P[2]], yaw, [0.03, h, w]]); };
  // on a post at the edge; on the face of a wall that is high enough
  const stand = (s, q, o) => { const k = q ? 1 : -1, e = row(q, s), out = o + Math.max(0, e.h) * 0.22, P = pt(s, k, 0.55 + out, 0); P[1] = e.h > 0.4 ? e.z + e.h : e.z - 0.05; if (e.h > 1.9) { const f = pt(s, k, 0.55 + 0.22 * 1.5 - 0.07, 0); f[1] = e.z; f.wall = true; return f; } return P; };
  curves.concat(road.T.data.iroha.turns).forEach((b, i) => { const q = b.turn > 0 ? 0 : 1, s = b.s0 + 2, P = stand(s, q, 0.22), yaw = road.at(s - 9).th + Math.PI; if (b.kana) { if (!P.wall) poles.push([[P[0], P[1] + 1.0, P[2]], 0, [0.075, 2.3, 0.075]]); face([P[0], P[1] + (P.wall ? 0.9 : 1.35), P[2]], P.wall ? road.at(s).th + (q ? -1 : 1) * Math.PI / 2 + (q ? -1 : 1) * 0.35 : yaw, 0.92, 0.92, i, false); }
    for (let u = b.s - 13; u <= b.s1 + 1; u += 4.2) { if (u < s + 1.5) continue; const Q = stand(u, q, 0.12), th = road.at(u - 6).th + Math.PI; if (!Q.wall) poles.push([[Q[0], Q[1] + 0.55, Q[2]], 0, [0.05, 1.3, 0.05]]); face([Q[0], Q[1] + 0.92, Q[2]], th, 0.42, 0.56, cols * rows - 1, b.turn > 0); } });
  world.add(Object.assign(new THREE.Mesh(B.build(), makeMaterial({ name: 'board', uniforms: { tB: { value: tx } }, fragPars: 'uniform sampler2D tB;', frag: 'vec3 c = texture(tB, vUv).rgb; s.albedo = c * c * .82; s.rough = .35; s.f0 = .04; { vec3 V = normalize(uCam - vW); for (int i = 0; i < uLampN; i++) { vec3 L; vec3 E = lampLight(i, vW, L); s.emissive += E * s.albedo * 7. * pow(sat(dot(L, V)), 60.); } }' })), { frustumCulled: false }), { shadow: false });
  inst(posts, cyl, post); inst(marks, cyl, white); inst(refs, cube, refl); inst(poles, cyl, post); inst(backs, cube, post);
  return { rails: seg.reduce((a, [, b, c1]) => a + c1 - b, 0) };
}
