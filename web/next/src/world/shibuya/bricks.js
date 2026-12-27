// The brick streets of 渋谷: センター街 and the lanes beside it, bricks laid herringbone from side to side and slabs before the houses, all on
// one level. In GLSL, for the ground of town/ground.js. list: data.shibuya.bricks, [x0, y0, x1, y1, half width, street].
const f = (v, n = 2) => { const s = Number(v).toFixed(n); return s === '-0.00' ? '0.00' : s; };

/** Finds the brick street at this place: k (its number, -1: none), bt (how red, 0..1), bu (along it), bv (to its left). */
function find(list, tint) {
  const same = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.05, n = list.length, on = list.map(([a, b, c, d, , st], i) => [list.some((q, j) => j !== i && q[5] === st && same([q[2], q[3]], [a, b])), list.some((q, j) => j !== i && q[5] === st && same([q[0], q[1]], [c, d]))]);
  return /* glsl */`const vec4 BL[${n}] = vec4[${n}](${list.map((q) => `vec4(${q.slice(0, 4).map((v) => f(v)).join(', ')})`).join(', ')}); const vec4 BK[${n}] = vec4[${n}](${list.map((q, i) => `vec4(${f(q[4])}, ${f(tint[q[5]])}, ${on[i][0] ? '4.0' : '0.0'}, ${on[i][1] ? '4.0' : '0.0'})`).join(', ')});
      vec2 bp = vec2(vW.x, -vW.z) + uOrg, bu = vec2(1., 0.), bv = vec2(0., 1.); int bk = -1; float bd = 1e3, bt = 0.; for (int i = 0; i < ${n}; i++) { vec2 e = BL[i].zw - BL[i].xy, q = bp - BL[i].xy; float l = length(e); e /= l; float t = dot(q, e), n = abs(q.x * e.y - q.y * e.x), o = max(-t, t - l); if (t < -BK[i].z || t > l + BK[i].w || n > BK[i].x) continue; float d = length(vec2(n, max(o, 0.))); if (d < bd) { bd = d; bk = i; bt = BK[i].y; bu = e; } } bv = vec2(-bu.y, bu.x);`;
}
/** The carriageway (in place of SETT in town/ground.js, whose names it uses). Bricks of 20 by 10 cm at 45 degrees to the street. */
export const LANE = (list, tint) => /* glsl */`{ ${find(list, tint)} if (bk < 0) discard;
      vec2 p = vec2(dot(bp, bu), dot(bp, bv)); p = vec2(p.x + p.y, p.y - p.x) * .70711 / .10; vec2 c = floor(p), q = p - c; int m = int(mod(c.x - c.y, 4.)); vec2 b, z, id; if (m < 2) { b = vec2(q.x + float(m), q.y); z = vec2(2., 1.); id = vec2(c.x - float(m), c.y); } else { b = vec2(q.x, q.y + (m == 2 ? 1. : 0.)); z = vec2(1., 2.); id = vec2(c.x, c.y - (m == 2 ? 1. : 0.)); }
      vec2 e = min(b, z - b); float w = max(fwidth(p.x), fwidth(p.y)), lod = smoothstep(.25, 1.1, w), j = mix(smoothstep(.035, .035 + w + .02, min(e.x, e.y)), .93, lod); vec3 hh = hash32(id);
      vec3 grey = mix(vec3(.150, .146, .140), vec3(.235, .228, .216), hh.x), red = mix(vec3(.200, .128, .104), vec3(.300, .205, .168), hh.x) * mix(vec3(1.), vec3(.86, .92, .96), step(.72, hh.y)); vec3 far = mix(vec3(.190, .185, .176), vec3(.243, .164, .135), bt); vec3 st = mix(mix(grey, red, bt), far, lod * .85);
      alb = st * mix(.52, 1., j) * (.78 + .42 * big) * (.92 + .16 * a.a) * (1. - .12 * track) * (.92 + .16 * mid); rough = mix(.90, mix(.62, .76, hh.z), j); cav = mix(.6, 1., j); h = mix(.1, .5 + .3 * hh.y, j); tn = normalize(vec3(tn.xy * .4 + (hh.xy - .5) * .05 * (1. - lod), 1.)); inP = 0.; }
    `;
/** The sides (paving of town/ground.js: changes c): long slabs of beige and grey across the street, some darker. */
export const SIDE = (list, tint) => /* glsl */` { ${find(list, tint)} if (bk >= 0) { vec2 p = vec2(dot(bp, bu), dot(bp, bv)) / vec2(.30, .60); p.x += .5 * mod(floor(p.y), 2.); vec2 id = floor(p), q = fract(p), w = fwidth(p) + .01, k = smoothstep(vec2(.012, .006), vec2(.012, .006) + w, min(q, 1. - q)); float j = mix(k.x * k.y, .95, smoothstep(.2, .7, max(w.x, w.y))); vec3 hh = hash32(id + 19.); c = mix(mix(vec3(.335, .305, .262), vec3(.40, .372, .330), hh.x), vec3(.245, .238, .228), step(.80, hh.y)) * mix(.62, 1., j) * (.80 + .35 * fbm(vW.xz * .6)); s.rough = .66; } }`;
/** Between the two: a band of pale granite, stones 60 cm long (band of town/ground.js: changes c). */
export const BAND = /* glsl */` if (u > 2.5) { vec2 p = vec2(S / .6, (u - 3.) / .22), q = fract(p), w = fwidth(p) + .01, k = smoothstep(vec2(.006, .02), vec2(.006, .02) + w, min(q, 1. - q)); c = mix(vec3(.30, .295, .285), vec3(.385, .378, .362), hash12(floor(p) + 5.)) * mix(.6, 1., mix(k.x * k.y, .95, smoothstep(.2, .7, max(w.x, w.y)))) * (.84 + .30 * fbm(vW.xz * .9)); s.rough = .62; }`;
