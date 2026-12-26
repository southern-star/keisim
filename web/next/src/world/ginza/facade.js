// The fronts of the houses of Ginza: one panel each, on which the shader builds the storeys, their windows and what lies
// behind the glass, seen in the right perspective (every room is a box that the ray through the pane is followed into).
// The builder's Kit (bricks.js) carries the parameters: A = tint and kind, B = seed and three numbers.
import * as THREE from 'three';
import { makeMaterial } from '../../engine/core.js';

export { CAFE, CURTAIN, FINS, GALLERY, JEWEL, LANTERN, LOBBY, MODE, PUNCHED, RIBBON, SLOTS } from './kinds.js';

/** day: blinds that catch the light of the sky. office: two more kinds of front, a deep grid of stone and piers with glass between.
 *  calm: fewer blinds are down, and far off they stand out less from the glass (a tower was a chessboard); shops lit for the day. */
export const facadeMaterial = (X, { day = false, office = false, calm = false } = {}) => makeMaterial({
  name: 'facade', shadowSide: THREE.DoubleSide, uniforms: { tTA: { value: X.a }, tTN: { value: X.n } }, sunTaps: 7,
  vertPars: 'in vec4 aA, aB; out vec4 vA, vB;', vertWorld: 'vA = aA; vB = aB;',
  fragPars: /* glsl */`in vec4 vA, vB; uniform mediump sampler2DArray tTA, tTN;
    const vec3 WARM = vec3(1., .66, .34), SOFT = vec3(1., .82, .60), COOL = vec3(.86, .97, 1.08);
    float line(float x, float w, float a){ return 1. - smoothstep(w - a, w + a, abs(x)); }      // 1 on a line of half width w; a: the pixel
    /** Where the ray from p on the pane leaves the box (0,0,0)..(sz); f: 0 side wall, 1 floor, 2 ceiling, 3 back. */
    vec3 leave(vec2 p, vec3 rd, vec3 sz, out int f){ vec3 r = vec3(rd.xy, max(rd.z, .02)); vec3 g = vec3(r.x > 0. ? sz.x - p.x : p.x, r.y > 0. ? sz.y - p.y : p.y, sz.z), t = g / max(abs(r), vec3(1e-4)); float k = min(t.x, min(t.y, t.z)); f = k == t.z ? 3 : k == t.x ? 0 : r.y > 0. ? 2 : 1; return vec3(p, 0.) + r * k; }
    /** An office, a bar, a dining room up in the house, kcd/m2. */
    vec3 room(vec2 p, vec3 rd, vec3 sz, vec3 h, float px){
      int f; vec3 q = leave(p, rd, sz, f); bool office = h.x > .55; vec3 lc = office ? mix(COOL, SOFT, h.y) : mix(WARM, SOFT, h.y * .6); float lum = office ? .075 + .05 * h.z : .022 + .035 * h.z; vec3 wall = office ? vec3(.8) : mix(vec3(.55, .34, .20), vec3(.62, .55, .46), h.z), c;
      if (f == 2) { vec2 g = q.xz / vec2(office ? 1.8 : 1.3, office ? 2.4 : 1.3) + h.xy, e = abs(fract(g) - .5); float on = office ? step(e.x, .08) * step(e.y, .30) : 1. - smoothstep(.05, .08, length(e)); c = wall * .45 + mix(office ? 7. : 16., office ? 1.0 : .5, smoothstep(.05, .5, px)) * mix(on, office ? .10 : .02, smoothstep(.05, .5, px)); }
      else if (f == 1) c = vec3(.16, .12, .09); else { c = wall * (.45 + .55 * smoothstep(0., sz.y, q.y)); vec3 k = hash32(floor(q.zx * vec2(.9, .7)) + h.xy * 91.); if (q.y < 1.0 + k.x * 1.1 && k.y > .35) c *= .18 + .5 * k.z; }
      return c * lc * lum / (1. + q.z * .10);
    }
    float box2(vec2 p, vec2 c, vec2 b, float r){ vec2 d = abs(p - c) - b + r; return length(max(d, 0.)) + min(max(d.x, d.y), 0.) - r; }
    /** Something shown at the window, on a plane: rgb and how solid. kind 0 a bag on a stand, 1 a dressed figure, 2 a bottle or a vase, 3 a jewel on velvet. */
    vec4 item(vec2 p, int kind, vec3 h, float a){
      vec3 c = h.x < .3 ? vec3(.05, .045, .05) : h.x < .5 ? vec3(.40, .17, .07) : h.x < .7 ? vec3(.62, .45, .24) : h.x < .85 ? vec3(.10, .20, .30) : vec3(.75, .72, .66); float s = 0.; vec3 o = vec3(0.);
      if (kind == 0) { float d = box2(p, vec2(0., .98), vec2(.17, .12), .04), k = abs(length((p - vec2(0., 1.10)) / vec2(1., 1.25)) - .095) - .010; float b = box2(p, vec2(0., .43), vec2(.21, .43), .01); o = c * (.7 + .5 * smoothstep(.86, 1.1, p.y)); s = 1. - smoothstep(-a, a, min(d, p.y > 1.08 ? k : 9.)); float t = 1. - smoothstep(-a, a, b); o = mix(o, vec3(.78, .75, .70) * (.35 + .65 * p.y), t * (1. - s)); s = max(s, t); }
      else if (kind == 1) { float w = p.y < .85 ? .045 + .02 * p.y : p.y < 1.45 ? .12 + .07 * smoothstep(.95, 1.4, p.y) - .05 * smoothstep(.85, 1.08, p.y) + .10 * smoothstep(1.02, .75, p.y) : .05; float x = p.y < .85 && h.y > .5 ? abs(abs(p.x) - .075) : abs(p.x); if (h.y <= .5 && p.y > .42 && p.y < 1.05) w = .13 + .16 * (1.05 - p.y); float d = p.y < .07 ? 9. : x - w; d = min(d, length((p - vec2(0., 1.63)) / vec2(.8, 1.)) - .105); d = min(d, box2(p, vec2(0., 1.42), vec2(.19, .035), .03)); d = min(d, box2(p, vec2(0., .04), vec2(.24, .03), .01)); s = 1. - smoothstep(-a, a, d); o = p.y > 1.49 || (h.y <= .5 ? p.y < .42 : p.y < .1) ? vec3(.70, .66, .60) : p.y > .98 ? c : mix(c, vec3(h.z) * .5, step(.5, h.y)); o *= .55 + .6 * smoothstep(-.2, .2, p.x) ; }
      else if (kind == 2) { float w = p.y < 1.0 ? .05 + .035 * sin((p.y - .72) * 9.) : .022; float d = max(abs(p.x) - w, max(.70 - p.y, p.y - 1.16)); s = 1. - smoothstep(-a, a, d); float b = 1. - smoothstep(-a, a, box2(p, vec2(0., .34), vec2(.18, .36), .01)); o = mix(c * 1.3, vec3(.30, .20, .13), b * (1. - s)); s = max(s, b); }
      else { float b = 1. - smoothstep(-a, a, box2(p, vec2(0., .40), vec2(.30, .45), .01)), v = 1. - smoothstep(-a, a, max(length((p - vec2(0., 1.02)) / vec2(.75, 1.1)) - .15, .84 - p.y)), g = abs(length((p - vec2(0., 1.03)) / vec2(.75, 1.)) - .085) - .006; o = mix(vec3(.16, .13, .11), vec3(.05, .05, .08), v); o = mix(o, vec3(3.2, 2.9, 2.4) * step(.35, vnoise(p * 130.)), (1. - smoothstep(-a, a, g)) * step(p.y, 1.04)); s = max(b, v); }
      return vec4(o, s);
    }
    /** What lies in a niche: p metres from the middle of its floor. A shop keeps to a few colours of its own. */
    vec4 ware(vec2 p, vec3 r, vec3 h, float a){
      float t = fract(h.x * 7. + floor(r.x * 3.) * .37); vec3 c = t < .3 ? vec3(.045, .04, .04) : t < .5 ? vec3(.42, .24, .12) : t < .65 ? vec3(.30, .05, .05) : t < .8 ? vec3(.62, .56, .46) : t < .9 ? vec3(.06, .09, .16) : vec3(.13, .16, .11); float d;
      if (r.z < .30) return vec4(0.);
      if (r.z < .72) { float w = .12 + .05 * r.y, e = .085 + .03 * r.x; d = min(box2(p, vec2(0., e), vec2(w, e), .025), p.y > 2. * e ? abs(length((p - vec2(0., 2. * e)) / vec2(1., 1.25)) - w * .5) - .008 : 9.); c *= .8 + .5 * smoothstep(0., 2. * e, p.y); c *= 1. - .35 * line(p.y - 1.35 * e, .004, a); }
      else if (r.z < .88) { float n = .05, i = floor(p.y / n), H = n * (2. + floor(3. * r.y)); d = max(abs(p.x) - .15, p.y - H); c = mix(c, vec3(.6, .57, .52), step(.5, fract(i * .5 + r.y))) * (1. - .55 * line(fract(p.y / n) * n, .006, a)); }
      else { float w = .045 + .035 * sin(clamp(p.y / .30, 0., 1.) * 3.6 + .4); d = max(abs(p.x) - w, p.y - .32); c = mix(c, vec3(.55, .52, .46), .5); }
      return vec4(c, 1. - smoothstep(-a, a, d));
    }
    /** The inside of a shop on the ground floor: p metres on the pane, sz its width, height and depth. */
    vec3 shop(vec2 p, vec3 rd, vec3 sz, int kind, vec3 h, float px){
      int f; vec3 q = leave(p, rd, sz, f), c; vec3 lc = kind == 11 ? vec3(1., .95, .88) : kind == 10 ? WARM : kind == 9 ? vec3(1., .88, .70) : mix(SOFT, vec3(1., .93, .84), h.x); vec3 wall = kind == 9 ? vec3(.10, .085, .08) : kind == 10 ? vec3(.42, .24, .13) : kind == 12 ? vec3(.50, .46, .40) : mix(vec3(.80, .76, .70), vec3(.66, .52, .36), step(.6, h.y));
      float far = smoothstep(.02, .35, px);
      if (f == 2) { vec2 tr = vec2(1.25, 1.9), g = q.xz / tr + h.yz, e = abs(fract(g) - .5) * tr; e.x = min(e.x, abs(e.x - .16)); float r = length(e); c = wall * .55 + mix(30. * (1. - smoothstep(.045, .06, r)), .15, far); if (kind == 12) c = wall * .5 + 5. * step(abs(q.x - sz.x * .5), .12) * step(.5, q.z); }
      else if (f == 1) { vec2 g = q.xz / .6; float j = mix(min(1., smoothstep(0., .03, min(abs(fract(g.x) - .5), abs(fract(g.y) - .5)))), 1., far); c = (kind == 10 ? vec3(.17, .095, .05) : kind == 9 ? vec3(.11, .10, .09) : vec3(.46, .43, .39)) * (.8 + .2 * j) * (.6 + .5 * exp(-q.z * .3)); }
      else {
        float u = f == 3 ? q.x : q.z; c = wall * (.55 + .5 * exp(-pow((q.y - sz.y * .55) / 1.1, 2.)));
        if (kind == 8 || kind == 9) {      // niches with light in them
          vec2 g = vec2(u / 1.15 + h.z, (q.y - .55) / .62), id = floor(g), k = abs(fract(g) - .5); vec3 r = hash32(id + h.xy * 57.); float in1 = step(k.x, .43) * step(k.y, .44) * step(0., g.y) * step(q.y, sz.y - .7); vec3 n = (kind == 9 ? vec3(.22, .19, .15) : vec3(1.05, 1., .92)) * (.55 + .75 * smoothstep(.0, 1., fract(g.y))); vec4 it = kind == 9 ? vec4(0.) : ware((fract(g) - vec2(.5, .06)) * vec2(1.15, .62), r, h, px * 1.6); c = mix(c, mix(n, it.rgb * (.6 + .5 * n), it.a * (1. - .6 * far)), in1); }
        else if (kind == 11) { vec2 g = vec2(u / 2.3 + h.z, q.y - 1.55); float id = floor(g.x), x = (fract(g.x) - .5) * 2.3; vec3 r = hash32(vec2(id, h.x * 77.)); vec2 b = vec2(.42 + .30 * r.x, .36 + .22 * r.y); if (abs(x) < b.x && abs(g.y) < b.y) c = abs(x) > b.x - .04 || abs(g.y) > b.y - .04 ? vec3(.05) : mix(vec3(dot(r, vec3(.33))), mix(r.zxy, r.xyz, smoothstep(-.4, .4, g.y + .3 * sin(x * 4. + r.x * 9.))), .55) * .7; else c = vec3(.92) * (.5 + .6 * exp(-dot(vec2(x, g.y - .2), vec2(x, g.y - .2)) * .9)); }
        else if (kind == 10) { float b = step(q.y, 1.0); c = mix(c, vec3(.13, .07, .04), b); vec2 g = vec2(u / .14, q.y / .42); vec3 r = hash32(floor(g) + 5.); if (f == 3 && q.y > 1.35 && q.y < 2.55) c = mix(vec3(.10, .055, .03), mix(vec3(.55, .30, .08), vec3(.12, .30, .16), r.x) * 1.2, step(abs(fract(g.x) - .5), .30) * step(fract(g.y), .35 + .4 * r.y) * (1. - .8 * far)) + vec3(.22, .11, .04) * smoothstep(.4, .0, fract(g.y)); }
        else { float d = step(abs(u - sz.x * .55), .55) * step(q.y, 2.15); c = mix(c * (.9 + .1 * step(.5, fract(q.y / .6))), vec3(.30, .30, .31) * (.8 + .4 * step(abs(u - sz.x * .55), .01)), f == 3 ? d : 0.); }
      }
      c /= 1. + q.z * .06; float lit = kind == 9 ? .16 : kind == 10 ? .075 : kind == 12 ? .085 : .17; vec3 rr = vec3(rd.xy, max(rd.z, .02));
      // what stands between the window and the back
      if (kind != 12) for (int i = 1; i >= 0; i--) {
        float z = i == 0 ? .75 + .35 * h.x : 3.1, gap = kind == 10 ? 1.9 : i == 0 ? 1.45 : 2.1; vec3 a = vec3(p, 0.) + rr * (z / rr.z); if (z > q.z || a.y < 0. || a.x < 0. || a.x > sz.x) continue; float id = floor(a.x / gap + h.z), x = (fract(a.x / gap + h.z) - .5) * gap; vec3 r = hash32(vec2(id, float(i) * 7. + h.y * 133.)); float w = px * (1. + z * .1) * .6;
        if (kind == 10) { float t = box2(vec2(x, a.y), vec2(0., .72), vec2(.42, .02), .005), l = box2(vec2(x, a.y), vec2(0., .36), vec2(.03, .36), .005), pd = length((vec2(x, a.y) - vec2(.0, 1.95)) / vec2(1., .8)) - .13; c = mix(c, vec3(.16, .085, .045), 1. - smoothstep(-w, w, min(t, l))); c = mix(c, vec3(9., 7.4, 4.6), 1. - smoothstep(-w, w, pd)); c = mix(c, vec3(.02), (1. - smoothstep(-w, w, abs(x) - .006)) * step(2.05, a.y)); }
        else if (i == 0 || r.z > .3) { int k2 = kind == 9 ? 3 : kind == 11 ? 2 : h.z < .5 ? (r.z > .82 ? 0 : 1) : r.z > .8 ? 2 : 0; vec4 it = item(vec2(x + (r.x - .5) * .3, a.y), k2, r, w); if (r.y > .12) c = mix(c, it.rgb * (kind == 9 ? 1.5 : 1.25) * (.55 + .6 * smoothstep(0., 1.8, a.y)), it.a); }
      }
      return c * lc * lit;
    }`,
  frag: /* glsl */`
    int m = int(vA.w * 255. + .5); vec3 tint = vA.rgb * vA.rgb; float seed = vB.x * 255., dist = distance(uCam, vW); vec2 uv = vUv; vec3 T = normalize(vec3(N.z, 0., -N.x)), B = cross(N, T), V = normalize(uCam - vW), rd = -vec3(dot(V, T), dot(V, B), dot(V, N)); rd.z = -rd.z; rd.z = abs(rd.z);
    float pw = max(length(vec2(dFdx(uv.x), dFdy(uv.x))), length(vec2(dFdx(uv.y), dFdy(uv.y)))); vec3 tn = vec3(0., 0., 1.); bool glass = false; vec3 inside = vec3(0.);${day ? ' float blind = 0.;' : ''}
    if (m >= 8) { vec3 sz = vec3(vB.z * 25.5, vB.y * 6., m == 12 ? 4.5 : 6.5), h = hash32(vec2(seed, 3.)); inside = shop(uv, rd, sz, m, h, pw) * vB.w * 2.${calm ? ' * (1. + 2.6 * smoothstep(3., 40., uSunE.g))' : ''}; glass = true; }
    else {
      float fh = vB.y * 6., bay = vB.z * 6., lit = vB.w; vec2 fl = vec2(floor(uv.x / bay), floor(uv.y / fh)), p = uv - fl * vec2(bay, fh); vec4 a = texture(tTA, vec3(uv * .59, 4.)), n = texture(tTN, vec3(uv * .59, 4.)); float grain = fbm(uv * vec2(1.4, .5) + seed), streak = fbm(vec2(uv.x * 5. + seed, uv.y * .15));
      vec2 lo, hi; float deep = .16, fine = .03;      // the opening in one bay of one storey, and how far its glass lies back
      if (m == 0) { lo = vec2(.035, .75); hi = vec2(bay - .035, fh - .06); deep = .07; } else if (m == 1) { lo = vec2(-1., 1.0); hi = vec2(bay + 1., fh - .75); deep = .20; } else if (m == 2) { lo = vec2(bay * .20, .85); hi = vec2(bay * .80, fh - .62); deep = .24; } else if (m == 5) { lo = vec2(bay * .38, .25); hi = vec2(bay * .62, fh - .25); deep = .30; } else if (m == 4) { lo = vec2(-1., .10); hi = vec2(bay + 1., fh - .30); deep = .45; }${office ? ' else if (m == 6) { lo = vec2(.36, .46); hi = vec2(bay - .36, fh - .40); deep = .42; } else if (m == 7) { lo = vec2(.50, 1.0); hi = vec2(bay - .50, fh - .28); deep = .55; }' : ''} else { lo = vec2(9.); hi = vec2(-9.); }
      vec3 wall = tint; float rough = .7; if (m == 0) { rough = .35; } else if (m == 2 || m == 1) { vec2 g = uv / vec2(.227, .06), e = abs(fract(g + vec2(.5 * mod(floor(g.y), 2.), 0.)) - .5), w = fwidth(g); float j = max(line(.5 - e.x, .02, w.x), line(.5 - e.y, .06, w.y)) * (1. - smoothstep(.2, .7, max(w.x, w.y))); wall *= (1. - .35 * j) * (.9 + .2 * mix(hash12(floor(g + vec2(.5 * mod(floor(g.y), 2.), 0.)) + seed), .5, smoothstep(.1, .5, w.y))); rough = .5; } else { vec2 g = uv / vec2(1.2, fh / 4.), e = abs(fract(g) - .5), w = fwidth(g); wall *= 1. - .45 * max(line(.5 - e.x, .006, w.x), line(.5 - e.y, .008, w.y)); wall *= .6 + a.rgb * a.rgb; rough = .55; }
      wall *= (.86 + .22 * grain) * (1. - .16 * smoothstep(.5, .8, streak));
${office ? '      bool sill = m == 7 && p.x > lo.x && p.x < hi.x; if (sill) { wall = mix(vec3(.045, .05, .055), tint, .16); rough = .3; }\n' : ''}      if (m == 3) {      // a skin that glows from inside
        vec3 h = hash32(vec2(seed, 11.)); vec3 lc = h.x < .4 ? vec3(1., .80, .52) : h.x < .75 ? vec3(1., .94, .86) : vec3(.72, .86, 1.1); float e; vec2 w = vec2(pw);
        if (h.y < .35) { vec2 g = vec2(uv.x + uv.y, uv.x - uv.y) / .85, k = abs(fract(g) - .5); float l = max(line(.5 - k.x, .045, pw), line(.5 - k.y, .045, pw)); vec3 r = hash32(floor(g) + seed); e = (.45 + .75 * r.x) * (1. - .85 * l); }
        else if (h.y < .7) { vec2 g = uv / vec2(.42, 1.3); g.y += .5 * mod(floor(g.x), 2.); vec2 k = abs(fract(g) - .5); float o = (1. - smoothstep(.30 - pw * 2., .30 + pw * 2., k.x)) * (1. - smoothstep(.42, .44 + pw, k.y)); e = mix(.10, 1.2, o) * (.6 + .5 * hash12(floor(g) + seed)); }
        else { vec2 g = uv / .26; g.x += .5 * mod(floor(g.y), 2.); vec2 id = floor(g); float pic = smoothstep(.30, .72, fbm(id * vec2(.045, .030) + seed)), r = mix(.10, .46, pic), d = length(fract(g) - .5), o = 1. - smoothstep(r - pw * 3., r + pw * 3., d); e = mix(.05, 1.5, mix(o, 3.1416 * r * r, smoothstep(.06, .20, pw))); }
        float fj = line(p.y - .04, .04, pw); s.albedo = tint * .7 + .1; s.emissive = lc * e * (1. - .8 * fj) * (.030 + .055 * h.z) * step(.02, lit) * (.7 + .3 * smoothstep(-2., 6., uv.y)); s.rough = .25; s.f0 = .045; s.coat = .5; s.coatRough = .05;
      } else {
        // the ray goes on to the glass, or meets the side of the opening on its way
        vec2 q = p + rd.xy / max(rd.z, .05) * deep, qx = q; if (m == 1 || m == 4) qx.x = clamp(q.x, 0., bay); bool open = p.x > lo.x && p.x < hi.x && p.y > lo.y && p.y < hi.y, pane = open && qx.x > lo.x && qx.x < hi.x && q.y > lo.y && q.y < hi.y;
        vec2 aa = vec2(pw); float shade = 1.;
        if (pane) {
          // curtain walls and strips have mullions; a room takes several bays
          float mull = m == 0 ? line(min(abs(q.x - .035), abs(bay - .035 - q.x)), .02, pw) : m == 1 ? line(min(q.x, bay - q.x), .03, pw) : m == 2 || m == 5 ? max(line(q.x - lo.x, .05, pw), max(line(hi.x - q.x, .05, pw), line(q.x - .5 * (lo.x + hi.x), .025, pw))) : line(min(q.x, bay - q.x), .03, pw); mull = max(mull, max(line(q.y - lo.y, .04, pw), line(hi.y - q.y, .04, pw)));${office ? ' if (m >= 6) mull = max(mull, line(q.x - .5 * bay, .03, pw));' : ''}
          float per = m == 2 || m == 5 ? 1. : 1. + floor(3. * hash12(vec2(seed, 5.))); float ri = floor(fl.x / per); vec3 h = hash32(vec2(ri + seed * 1.7, fl.y * 3.1 + seed)), hf = hash32(vec2(fl.y, seed + 40.)); vec3 sz = vec3(bay * per, fh - .45, 5. + 3. * h.y); vec2 rp = vec2(uv.x + q.x - p.x - ri * per * bay, max(q.y - .05, .01)); rp.x = clamp(rp.x, .01, sz.x - .01); bool on = mix(h.z, hf.x, .6) < lit * .8 + .1 * (lit - .5) && lit > .02;
          vec3 hh = vec3(hf.y > .35 ? step(.5, hf.z) * .4 + .3 * hf.z + .3 : h.x, hf.z, h.y); vec3 r = room(rp, rd, sz, hh, pw); float bl = hash12(vec2(ri * 7. + fl.y, seed + 9.)), drop = bl < ${office ? '.06' : calm ? '.20' : '.35'} ? hi.y - lo.y : bl < .7 ? (hi.y - lo.y) * (bl - .35) * 1.6 : 0.; if (hi.y - q.y < drop) r = (hh.x > .55 ? COOL : SOFT) * (.018 + .016 * h.y) * (.85 + .15 * mix(step(.25, fract(q.y / .05)), .8, smoothstep(.01, .05, pw)));${day ? ' blind = step(hi.y - q.y, drop) * (' + (office ? '.09 + .09 * h.x' : '.55 + .45 * h.x') + ') * (.8 + .2 * mix(step(.25, fract(q.y / .05)), .8, smoothstep(.01, .05, pw)))' + (calm ? ' * mix(1., .10, smoothstep(40., 320., dist))' : '') + ';' : ''}
          inside = r * (on ? 1. : .015) * (1. - mull); glass = mull < .5; if (!glass) { wall = m == 0 ? vec3(.10, .10, .105) : vec3(.05); rough = .4; inside = vec3(0.); }
        } else if (open) { bool side = qx.x <= lo.x || qx.x >= hi.x; shade = side ? .55 : q.y > hi.y ? .30 : .80; }
        else if (m == 0) { wall = mix(vec3(.05, .055, .06), tint, .35); float j = max(line(p.x, .02, pw), line(p.y - .72, .015, pw)); wall *= 1. - .5 * j; rough = .10; s.coat = 1.; s.coatRough = .03; }
        if (m == 4) { vec2 g = vec2(uv.x / .45, 0.); float cs = fract(g.x) - .5, thick = .06, lean = rd.x / max(rd.z, .05) * .40 / .45, lo2 = min(0., lean), hi2 = max(0., lean); float hid = 0., back = 1.; for (int i = -2; i <= 2; i++) { float c0 = float(i) - cs; if (step(lo2 - .07, c0) * step(c0, hi2 + .07) > 0.) { hid = 1.; back = min(back, clamp((abs(c0) - .07) / max(abs(lean), .01), 0., 1.)); } } float blur = smoothstep(.06, .3, pw); hid = mix(hid, clamp(.14 + abs(lean), 0., 1.), blur); back = mix(back, .4, blur);      // back: how deep between two fins the ray ends
          if (hid > 0.) { inside *= 1. - hid; if (hid > .5) { glass = false; wall = tint * mix(1.1, .32, sqrt(back)); shade = 1.; rough = .4; s.metal = .5; s.emissive += vec3(1., .76, .48) * .022 * back * lit; } } }
        s.albedo = wall * shade; s.rough = rough; s.f0 = .045; s.ao = mix(1., shade, .5); if (!glass && m != 0) tn = normalize(vec3((n.xy * 2. - 1.) * .35, 1.));
      }
    }
    if (glass) { vec2 wob = vec2(vnoise(vW.xz * .9 + vW.y) - .5, vnoise(vW.xz * 1.1 + vW.y * .9 + 7.) - .5) * .014; tn = normalize(vec3(wob, 1.)); s.albedo = vec3(.012)${day ? ' + vec3(.40, .39, .36) * blind' : ''}; s.rough = .02; s.f0 = .06; s.metal = 0.; s.ao = 1.; float fr = .06 + .94 * pow(1. - clamp(rd.z, 0., 1.), 5.); s.emissive += inside * (1. - fr); }
    s.N = normalize(T * tn.x + B * tn.y + N * tn.z);`,
});
