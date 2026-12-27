// Every texture is made here, on the GPU, at start: tiling ground / asphalt / bark / rock from procedural height fields,
// and the leaf sprays by drawing real needles, pinnae and leaves into cut-out cards.
import * as THREE from 'three';
import { NOISE } from './glsl.js';

export const TILE = /* glsl */`
float pn(vec2 p, vec2 per){ vec2 i = floor(p), f = fract(p); f = f*f*f*(f*(f*6.-15.)+10.);
#define H(a) hash12(mod(i + a, per) + 13.7)
  return mix(mix(H(vec2(0)), H(vec2(1,0)), f.x), mix(H(vec2(0,1)), H(vec2(1,1)), f.x), f.y); }
#undef H
float pf(vec2 p, vec2 per, int n){ float a = .5, s = 0., w = 0.; for (int i = 0; i < n; i++) { s += a * pn(p + float(i) * 17., per); w += a; p *= 2.; per *= 2.; a *= .5; } return s / w; }
vec4 pvor(vec2 p, vec2 per){ vec2 i = floor(p), f = fract(p); float a = 9., b = 9.; vec2 id = vec2(0.); for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { vec2 g = vec2(x, y), c = mod(i + g, per), o = hash22(c + 3.1); float d = length(g + o - f); if (d < a) { b = a; a = d; id = c; } else if (d < b) b = d; } return vec4(a, b, id); }
float seg(vec2 p, vec2 a, vec2 b, out float t){ vec2 q = b - a; t = clamp(dot(p - a, q) / dot(q, q), 0., 1.); return length(p - a - q * t); }
`;

// each: float height(vec2 uv) and void look(vec2 uv, float h, out vec3 albedo, out float rough); uv in [0,1), tiling
export const RECIPES = {
  asphalt: { size: 1024, bump: 0.85, src: /* glsl */`
    float ston(vec2 u, float n, float keep, out vec2 id){ vec4 a = pvor(u * n + .3 * (pf(u * n, vec2(n), 2) - .5), vec2(n)); id = a.zw; float k = step(keep, hash12(a.zw + 2.7)); return k * smoothstep(.03, .5, a.y - a.x) * (.55 + .45 * hash12(a.zw)); }
    float height(vec2 u){ vec2 i; float a = ston(u, 72., .62, i), b = ston(u + .37, 120., .45, i), c = ston(u + .71, 210., .3, i); return max(a * .95, max(b * .74, c * .5)) * .72 + pf(u * 256., vec2(256.), 2) * .22 + pf(u * 5., vec2(5.), 3) * .10; }
    void look(vec2 u, float h, out vec3 c, out float r){ vec2 i, j; float a = ston(u, 72., .62, i) * .95, b = ston(u + .37, 120., .45, j) * .74; vec3 k = hash32((a > b ? i : j) + 5.); float st = smoothstep(.12, .42, max(a, b)); vec3 stone = mix(vec3(.105,.103,.10), vec3(.20,.19,.175), k.x * k.x) * mix(vec3(1.), vec3(1.08,.98,.9), k.y); c = mix(vec3(.034,.033,.033) * (.6 + .8 * pf(u * 300., vec2(300.), 2)), stone, st * .8); c *= .85 + .3 * pf(u * 7., vec2(7.), 3); r = mix(.92, .74, st); }` },
  litter: { size: 2048, bump: 2.4, src: /* glsl */`
    vec4 strokes(vec2 u, float n, float len, float wd, float sd){ vec2 p = u * n, i = floor(p); vec4 best = vec4(0.); for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) for (int k = 0; k < 3; k++) { vec2 g = i + vec2(x, y), c = mod(g, vec2(n)); vec3 h = hash32(c + sd + float(k) * 41.); vec3 q = hash32(c * 1.7 + sd * 2.3 + float(k) * 7.); float a = q.x * 6.2832, L = len * (.5 + .8 * q.y); vec2 m = g + h.xy, d = vec2(cos(a), sin(a)); float t; vec2 w = p - m; w += vec2(-d.y, d.x) * (dot(w, d) * dot(w, d)) * (q.z - .5) * 1.1; float dist = seg(w, -d * L, d * L, t); float barb = 1. + .9 * abs(sin(t * 60. * len)) * step(.5, h.x); float e = 1. - smoothstep(wd * .35 * barb, wd * barb, dist); if (e > 0. && h.z + .001 > best.y) best = vec4(max(e, best.x), h.z, q.y, dist / wd); } return best; }
    float height(vec2 u){ float h = pf(u * 6., vec2(6.), 6) * .42; vec4 a = strokes(u, 22., .62, .075, 1.), b = strokes(u, 34., .6, .07, 19.), c = strokes(u, 9., .75, .035, 43.); h = max(h, a.x * (.32 + .34 * a.y)); h = max(h, b.x * (.28 + .3 * b.y)); h = max(h, c.x * (.55 + .4 * c.y)); return h; }
    void look(vec2 u, float h, out vec3 c, out float r){ vec4 a = strokes(u, 22., .62, .075, 1.), b = strokes(u, 34., .6, .07, 19.), d = strokes(u, 9., .75, .035, 43.); c = mix(vec3(.030,.021,.013), vec3(.068,.046,.027), pf(u * 24., vec2(24.), 4)); vec3 n1 = mix(vec3(.105,.052,.022), vec3(.17,.10,.045), a.z), n2 = mix(vec3(.075,.040,.02), vec3(.14,.075,.034), b.z); c = mix(c, n2, b.x * .9); c = mix(c, n1, a.x * .92); c = mix(c, mix(vec3(.09,.075,.06), vec3(.15,.12,.09), d.z), d.x); c *= .5 + .8 * h; r = .82; }` },
  moss: { size: 1024, bump: 2.2, src: /* glsl */`
    float height(vec2 u){ vec4 a = pvor(u * 14. + .35 * (pf(u * 9., vec2(9.), 3) - .5), vec2(14.)); vec4 f = pvor(u * 90., vec2(90.)); float cl = 1. - smoothstep(0., .95, a.x); return cl * .55 + (1. - f.x) * .3 + pf(u * 120., vec2(120.), 2) * .25; }
    void look(vec2 u, float h, out vec3 c, out float r){ float n = pf(u * 11., vec2(11.), 4); c = mix(vec3(.022,.038,.008), vec3(.105,.135,.022), smoothstep(.35, .95, h) * .8 + n * .25); c = mix(c, vec3(.14,.13,.035), smoothstep(.62, .8, n) * .4); r = .92; }` },
  bark: { size: 1024, bump: 4.2, src: /* glsl */`
    float height(vec2 u){ vec2 q = u; q.x += .035 * (pf(u * vec2(5., 7.), vec2(5., 7.), 3) - .5) + .012 * (pf(u * vec2(12., 22.), vec2(12., 22.), 2) - .5); float a = abs(pf(q * vec2(11., 2.), vec2(11., 2.), 3) * 2. - 1.), b = abs(pf(q * vec2(26., 4.) + .3, vec2(26., 4.), 3) * 2. - 1.), c = pf(q * vec2(110., 9.), vec2(110., 9.), 3); return smoothstep(0., .34, a) * .56 + smoothstep(0., .4, b) * .27 + c * .22; }
    void look(vec2 u, float h, out vec3 c, out float r){ float n = pf(u * vec2(9., 5.), vec2(9., 5.), 4), f = pf(u * vec2(90., 6.), vec2(90., 6.), 3); c = mix(vec3(.030,.017,.011), vec3(.165,.098,.064), smoothstep(.18, .95, h)); c = mix(c, vec3(.17,.145,.12), smoothstep(.42, .75, n) * smoothstep(.5, .95, h) * .75); c *= .75 + .5 * f; r = .88; }` },
  rock: { size: 1024, bump: 3.6, src: /* glsl */`
    float height(vec2 u){ float a = 0., w = .5; vec2 per = vec2(4.); for (int i = 0; i < 6; i++) { a += w * (1. - abs(pn(u * per + float(i) * 5., per) * 2. - 1.)); per *= 2.; w *= .52; } vec4 v = pvor(u * 7. + .5 * (pf(u * 8., vec2(8.), 3) - .5), vec2(7.)); return a * .9 + .1 * smoothstep(.0, .3, v.y - v.x) * (.5 + .5 * hash12(v.zw)); }
    void look(vec2 u, float h, out vec3 c, out float r){ float n = pf(u * 9., vec2(9.), 5); c = mix(vec3(.07,.066,.06), vec3(.24,.225,.20), h * .7 + n * .35 - .1); c = mix(c, vec3(.17,.12,.08), smoothstep(.55, .75, pf(u * 5. + .4, vec2(5.), 4)) * .4); r = .78; }` },
};

const KEPT = [];
/** Everything that exists on the graphics card only has to go through here: draw() makes it now, and once more whenever the card has lost it (stage.js). It fills the same
 *  textures again, so that whoever uses them need not know. later: it is made elsewhere the first time. */
export function keep(draw, later = false) { KEPT.push(draw); if (!later) draw(); }
/** All of it once more, with a pause after each. on(): is the card still there? -> has it been there to the end? */
export async function again(on) { for (const draw of [...KEPT]) { await new Promise((r) => setTimeout(r)); if (!on()) return false; await draw(on); } return on(); }
/** A texture that paint(g) draws with the 2D canvas. The browser keeps the content of such a canvas on the card too, and loses it when its graphics process ends. */
export function printed(w, h, paint, aniso = 8) {
  const sheet = () => { const c = document.createElement('canvas'); c.width = w; c.height = h; paint(c.getContext('2d')); return c; }, t = new THREE.CanvasTexture(sheet()); t.anisotropy = aniso;
  keep(() => { t.image = sheet(); t.needsUpdate = true; }, true); return t;
}

export class Baker {
  constructor(renderer) {
    this.r = renderer; this.cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1); this.scene = new THREE.Scene();
    this.quad = new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3))); this.quad.frustumCulled = false; this.scene.add(this.quad);
    this.aniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  }
  target(w, h, o = {}) { const t = new THREE.WebGLRenderTarget(w, h, { type: THREE.UnsignedByteType, format: THREE.RGBAFormat, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, depthBuffer: false, anisotropy: this.aniso, ...o }); return t; }
  draw(frag, uniforms, target) {
    this.quad.material = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms, depthTest: false, depthWrite: false, vertexShader: 'out vec2 vUv; void main(){ vUv = position.xy*.5+.5; gl_Position = vec4(position.xy,0.,1.); }', fragmentShader: 'precision highp float; in vec2 vUv; layout(location=0) out vec4 o;\n' + frag });
    this.r.setRenderTarget(target); this.r.render(this.scene, this.cam); this.r.setRenderTarget(null); this.quad.material.dispose();
    return target.texture;
  }
  /** {a: sqrt(albedo) + height, n: normal xy, roughness, cavity} */
  tile(name) {
    const R = RECIPES[name], src = NOISE + TILE + R.src, S = R.size, a = this.target(S, S), n = this.target(S, S);
    keep(() => {
      const h = this.target(S, S, { type: THREE.HalfFloatType, generateMipmaps: false, minFilter: THREE.LinearFilter });
      this.draw(src + 'void main(){ o = vec4(height(vUv)); }', {}, h);
      this.draw(src + 'uniform sampler2D tH; void main(){ vec3 c; float r, h = texture(tH, vUv).r; look(vUv, h, c, r); o = vec4(sqrt(clamp(c, 0., 1.)), clamp(h, 0., 1.)); }', { tH: { value: h.texture } }, a);
      this.draw(src + `uniform sampler2D tH; void main(){ vec2 e = vec2(1. / ${S}.); float h = texture(tH, vUv).r, x = texture(tH, vUv + vec2(e.x, 0.)).r - texture(tH, vUv - vec2(e.x, 0.)).r, y = texture(tH, vUv + vec2(0., e.y)).r - texture(tH, vUv - vec2(0., e.y)).r; vec3 n = normalize(vec3(-vec2(x, y) * ${(R.bump * 4).toFixed(2)}, 1.)); float cav = 0.; for (int i = 0; i < 16; i++) { float a = float(i) * 2.4, q = (1. + float(i)) * 1.6; cav += max(0., texture(tH, vUv + vec2(cos(a), sin(a)) * q * e).r - h); } vec3 c; float r; look(vUv, h, c, r); o = vec4(n.xy * .5 + .5, r, clamp(1. - cav / 16. * 3.2, 0., 1.)); }`, { tH: { value: h.texture } }, n);
      h.dispose();
    });
    return { a: a.texture, n: n.texture };
  }
  /** Tiling 3D noise (fog, gusts). */
  volume(n = 48) {
    const d = new Uint8Array(n ** 3), lat = (p, s) => { const g = new Float32Array(p ** 3); let q = s; for (let i = 0; i < g.length; i++) { q = (Math.imul(q, 1664525) + 1013904223) >>> 0; g[i] = q / 4294967296; } return (x, y, z) => { x *= p; y *= p; z *= p; const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z), f = (t) => t * t * (3 - 2 * t), a = f(x - i), b = f(y - j), c = f(z - k), G = (u, w, o) => g[((o % p) * p + (w % p)) * p + (u % p)]; const m = (u, w, t) => u + (w - u) * t; return m(m(m(G(i, j, k), G(i + 1, j, k), a), m(G(i, j + 1, k), G(i + 1, j + 1, k), a), b), m(m(G(i, j, k + 1), G(i + 1, j, k + 1), a), m(G(i, j + 1, k + 1), G(i + 1, j + 1, k + 1), a), b), c); }; };
    const L = [lat(4, 1), lat(8, 2), lat(16, 3)];
    for (let z = 0, o = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, o++) { const a = x / n, b = y / n, c = z / n; d[o] = 255 * (0.55 * L[0](a, b, c) + 0.3 * L[1](a, b, c) + 0.15 * L[2](a, b, c)); }
    const t = new THREE.Data3DTexture(d, n, n, n); t.format = THREE.RedFormat; t.minFilter = t.magFilter = THREE.LinearFilter; t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping; t.unpackAlignment = 1; t.needsUpdate = true; return t;
  }
  /** Draw a flat plant (triangles in [0,1]^2 with colour, normal and depth) into {a: sqrt(colour) + coverage, n: normal, translucency}. */
  spray({ pos, col, nor }, w, h, mean) {
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
    const cam = new THREE.OrthographicCamera(0, 1, 1, 0, -1, 1), scene = new THREE.Scene(), card = () => this.target(w, h, { samples: 4, depthBuffer: true, wrapS: THREE.ClampToEdgeWrapping, wrapT: THREE.ClampToEdgeWrapping }), a = card(), n = card();
    const mk = (body) => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, side: THREE.DoubleSide, vertexShader: 'in vec3 color; out vec3 c, n; void main(){ c = color; n = normal; gl_Position = projectionMatrix * vec4(position, 1.); }', fragmentShader: `precision highp float; in vec3 c, n; layout(location=0) out vec4 o; void main(){ ${body} }` });
    const m = new THREE.Mesh(g), look = mk('o = vec4(sqrt(c), 1.);'), lean = mk('vec3 q = normalize(n); o = vec4(q.xy * .5 + .5, q.z * .5 + .5, 1.);'); m.frustumCulled = false; scene.add(m);
    keep(() => {
      const cc = new THREE.Color(), ca = this.r.getClearAlpha(), go = (t, material, clear) => { m.material = material; this.r.setRenderTarget(t); this.r.setClearColor(new THREE.Color().setRGB(...clear, THREE.LinearSRGBColorSpace), 0); this.r.clear(); this.r.render(scene, cam); }; this.r.getClearColor(cc);
      go(a, look, mean.map(Math.sqrt)); go(n, lean, [0.5, 0.5, 1]); this.r.setRenderTarget(null); this.r.setClearColor(cc, ca); g.dispose();
    });
    return { a: a.texture, n: n.texture };
  }
}

// ---------------------------------------------------------------------- plants as triangles in the unit square
export function sprayBuilder(rnd) {
  const pos = [], col = [], nor = [];
  const tri = (a, b, c, k, n) => { pos.push(...a, ...b, ...c); for (let i = 0; i < 3; i++) { col.push(...(k[i].length ? k[i] : k)); nor.push(...n); } };
  /** A blade from p along angle a: length L, half width w, colours base -> tip. */
  const blade = (p, a, L, w, c0, c1, z = 0, tilt = 0, roll = 0) => {
    const d = [Math.cos(a), Math.sin(a)], q = [-d[1], d[0]], m = 0.38;
    const A = [p[0] - q[0] * w * 0.4, p[1] - q[1] * w * 0.4, z], B = [p[0] + q[0] * w * 0.4, p[1] + q[1] * w * 0.4, z];
    const C = [p[0] + d[0] * L * m + q[0] * w, p[1] + d[1] * L * m + q[1] * w, z + 0.001], D = [p[0] + d[0] * L * m - q[0] * w, p[1] + d[1] * L * m - q[1] * w, z + 0.001], E = [p[0] + d[0] * L, p[1] + d[1] * L, z];
    const cm = c0.map((x, i) => (x + c1[i]) / 2), nn = (s) => { const v = [d[0] * tilt + q[0] * (roll + s * 0.35), d[1] * tilt + q[1] * (roll + s * 0.35), 1], l = Math.hypot(...v); return v.map((x) => x / l); };
    tri(A, D, C, [c0, cm, cm], nn(0)); tri(A, C, B, [c0, cm, c0], nn(0.5)); tri(D, E, C, [cm, c1, cm], nn(0));
  };
  const line = (p, q, w0, w1, c, z = 0.01) => { const dx = q[0] - p[0], dy = q[1] - p[1], l = Math.hypot(dx, dy) || 1, n = [-dy / l, dx / l]; const A = [p[0] + n[0] * w0, p[1] + n[1] * w0, z], B = [p[0] - n[0] * w0, p[1] - n[1] * w0, z], C = [q[0] - n[0] * w1, q[1] - n[1] * w1, z], D = [q[0] + n[0] * w1, q[1] + n[1] * w1, z]; tri(A, B, C, c, [0, 0, 1]); tri(A, C, D, c, [0, 0, 1]); };
  return { pos, col, nor, tri, blade, line };
}
const mix3 = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);

export const SPRAYS = {
  /** A conifer bough with flat two-ranked needles; grows along +y from the bottom centre. */
  bough(rnd, { sparse = 0 } = {}) {
    const S = sprayBuilder(rnd), twig = [0.09, 0.05, 0.03], n = 30, ax = (t) => [0.5 + 0.025 * Math.sin(t * 5 + 1), 0.015 + 0.955 * t];
    for (let i = 0; i < 24; i++) S.line(ax(i / 24), ax((i + 1) / 24), 0.0052 * (1 - i / 26), 0.0052 * (1 - (i + 1) / 26), twig, 0.02);
    const twigOf = (p, a, L, z) => {
      const m = Math.max(6, Math.round(L / 0.0062)); let q = p.slice(), an = a; const bend = (rnd() - 0.5) * 0.9, c0 = mix3([0.018, 0.045, 0.012], [0.03, 0.07, 0.02], rnd()), c1 = mix3([0.05, 0.10, 0.022], [0.085, 0.15, 0.035], rnd() ** 2);
      for (let k = 0; k < m; k++) {
        const t = k / m, r = [q[0] + Math.cos(an) * L / m, q[1] + Math.sin(an) * L / m]; S.line(q, r, 0.0015 * (1 - 0.6 * t), 0.0015 * (1 - 0.6 * t), mix3(twig, [0.06, 0.09, 0.03], t), z + 0.004);
        const nl = 0.0215 * Math.sin(Math.PI * Math.min(1, 0.16 + 0.95 * (1 - t) ** 0.8)) * (0.8 + 0.4 * rnd());
        for (const s of [-1, 1]) if (rnd() > sparse) S.blade(q, an + s * (1.02 - 0.45 * t + 0.25 * (rnd() - 0.5)), nl, 0.0021, c0, mix3(c0, c1, 0.35 + 0.65 * t), z + rnd() * 0.003, 0.25 * (rnd() - 0.5), s * 0.45);
        q = r; an += bend / m;
      }
      S.blade(q, an, 0.012, 0.002, c1, c1, z);
    };
    for (let i = 1; i <= n; i++) {
      const t = i / (n + 1), p = ax(t), L = 0.46 * Math.sin(Math.PI * Math.min(1, 0.2 + 0.86 * (1 - t) ** 0.72)) * (0.82 + 0.3 * rnd());
      const s = i % 2 ? 1 : -1, a = Math.PI / 2 - s * (1.12 - 0.42 * t + 0.16 * (rnd() - 0.5));
      if (rnd() < sparse) { S.line(p, [p[0] + Math.cos(a) * L * 0.6, p[1] + Math.sin(a) * L * 0.6], 0.0014, 0.0006, twig); continue; }
      twigOf(p, a, L, 0.001 * i);
      for (let k = 1; k <= 3; k++) { const u = k * 0.22; if (L > 0.16) twigOf([p[0] + Math.cos(a) * L * u, p[1] + Math.sin(a) * L * u], a + (k % 2 ? 1 : -1) * 0.75, L * 0.42 * (1 - u * 0.6), 0.001 * i - 0.004); }
    }
    twigOf(ax(0.97), Math.PI / 2, 0.05, 0.03);
    return S;
  },
  /** One fern frond along +y; the card is narrow. */
  frond(rnd) {
    const S = sprayBuilder(rnd), n = 46;
    for (let i = 0; i < 20; i++) S.line([0.5, i / 20 * 0.98], [0.5, (i + 1) / 20 * 0.98], 0.010 * (1 - i / 21), 0.010 * (1 - (i + 1) / 21), [0.10, 0.12, 0.035], 0.02);
    for (let i = 0; i < n; i++) {
      const t = 0.07 + 0.92 * i / n, L = 0.47 * Math.sin(Math.PI * Math.min(1, 0.22 + 0.8 * (1 - t) ** 0.75)) * (0.94 + 0.1 * rnd());
      for (const s of [-1, 1]) {
        const a = Math.PI / 2 - s * (1.36 - 0.3 * t), c0 = mix3([0.03, 0.075, 0.014], [0.05, 0.105, 0.02], rnd()), c1 = mix3([0.07, 0.15, 0.028], [0.11, 0.19, 0.04], rnd()), d = [Math.cos(a), Math.sin(a) * 0.30], m = 9;
        for (let k = 0; k < m; k++) for (const e of [-1, 1]) { const u = k / m, w = 0.0088 * (1 - u) ** 0.6 + 0.0015, q = [0.5 + d[0] * L * u, t * 0.985 + d[1] * L * u - 0.0022 * u * u * m]; S.blade(q, a + e * 0.85, w * 2.3, w * 0.62, c0, c1, 0.002 * (i % 3), 0.12, e * 0.35 + s * 0.2); }
        S.line([0.5, t * 0.985], [0.5 + d[0] * L, t * 0.985 + d[1] * L], 0.0022, 0.0006, [0.12, 0.17, 0.05], 0.012);
      }
    }
    return S;
  },
  /** A twig with broad leaves, seen from above. */
  leaves(rnd) {
    const S = sprayBuilder(rnd), bark = [0.075, 0.055, 0.04];
    const leaf = (p, a, L) => {
      const w = L * (0.27 + 0.06 * rnd()), d = [Math.cos(a), Math.sin(a)], q = [-d[1], d[0]], c = mix3([0.045, 0.11, 0.016], [0.10, 0.19, 0.03], rnd()), z = 0.02 + rnd() * 0.3, n = 8, tl = [rnd() - 0.5, rnd() - 0.5];
      for (const s of [-1, 1]) for (let k = 0; k < n; k++) {
        const f = (u) => Math.sin(Math.PI * u ** 0.72) * w * (1 - 0.12 * ((k % 2) * 0.5)), u0 = k / n, u1 = (k + 1) / n, P = (u, o) => [p[0] + d[0] * L * u + q[0] * o, p[1] + d[1] * L * u + q[1] * o, z];
        const N = [tl[0] * 0.5 + q[0] * s * 0.32, tl[1] * 0.5 + q[1] * s * 0.32, 1], l = Math.hypot(...N), nn = N.map((x) => x / l), e = mix3(c, [0.16, 0.24, 0.05], 0.25), v0 = mix3(c, [0.02, 0.05, 0.01], 0.25);
        S.tri(P(u0, 0), P(u1, 0), P(u1, s * f(u1)), [e, e, v0], nn); S.tri(P(u0, 0), P(u1, s * f(u1)), P(u0, s * f(u0)), [e, v0, c], nn);
      }
    };
    const grow = (p, a, L, depth) => {
      const n = 7; let q = p.slice(), an = a;
      for (let i = 0; i < n; i++) { const r = [q[0] + Math.cos(an) * L / n, q[1] + Math.sin(an) * L / n]; S.line(q, r, 0.0042 * (1 - i / n) * depth, 0.0042 * (1 - (i + 1) / n) * depth, bark, 0.01); const s = i % 2 ? 1 : -1; if (depth > 1 && i > 0) grow(r, an + s * (0.75 + 0.3 * rnd()), L * (0.62 - 0.05 * i), depth - 1); if (depth === 1 || i > 3) leaf(r, an + s * (0.8 + 0.3 * rnd()), 0.075 + 0.035 * rnd()); q = r; an += (rnd() - 0.5) * 0.35; }
      leaf(q, an, 0.09);
    };
    grow([0.5, 0.02], Math.PI / 2, 0.8, 2); grow([0.5, 0.3], Math.PI / 2 + 0.5, 0.5, 2); grow([0.5, 0.3], Math.PI / 2 - 0.55, 0.5, 2);
    return S;
  },
  /** A tuft of grass from the bottom edge. */
  grass(rnd) {
    const S = sprayBuilder(rnd);
    for (let i = 0; i < 46; i++) {
      let p = [0.5 + (rnd() - 0.5) * 0.36, 0], a = Math.PI / 2 + (p[0] - 0.5) * -2.4 + (rnd() - 0.5) * 0.5; const L = 0.5 + 0.48 * rnd(), n = 9, bend = (a > Math.PI / 2 ? 1 : -1) * (0.4 + 1.3 * rnd()), dry = rnd() < 0.28, c0 = dry ? [0.13, 0.10, 0.045] : [0.028, 0.058, 0.012], c1 = dry ? [0.29, 0.23, 0.11] : mix3([0.08, 0.14, 0.025], [0.15, 0.19, 0.045], rnd()), w = 0.0065 + 0.004 * rnd(), z = rnd() * 0.5;
      for (let k = 0; k < n; k++) { const q = [p[0] + Math.cos(a) * L / n, p[1] + Math.sin(a) * L / n], u = k / n, u1 = (k + 1) / n, W = (t) => w * (1 - t ** 1.7), nx = -Math.sin(a), ny = Math.cos(a); const A = [p[0] + nx * W(u), p[1] + ny * W(u), z], B = [p[0] - nx * W(u), p[1] - ny * W(u), z], C = [q[0] - nx * W(u1), q[1] - ny * W(u1), z], D = [q[0] + nx * W(u1), q[1] + ny * W(u1), z], N = [0.3 * (rnd() - 0.5), 0.3, 0.9]; S.tri(A, B, C, [mix3(c0, c1, u), mix3(c0, c1, u), mix3(c0, c1, u1)], N); S.tri(A, C, D, [mix3(c0, c1, u), mix3(c0, c1, u1), mix3(c0, c1, u1)], N); p = q; a += bend / n * (0.4 + 1.2 * u); }
    }
    return S;
  },
};
