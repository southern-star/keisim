// Shared GLSL of the renderer. Light is in physical units scaled by 1/1000: illuminance in klx, luminance in kcd/m2,
// so that the camera's f-number, shutter and ISO mean what they say (src/camera/lens.js).
export const NOISE = /* glsl */`
#define PI 3.14159265359
#define sat(x) clamp(x, 0.0, 1.0)
float hash12(vec2 p){ vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec2 hash22(vec2 p){ vec3 q = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); }
vec3 hash32(vec2 p){ vec3 q = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973)); q += dot(q, q.yxz + 33.33); return fract((q.xxy + q.yzz) * q.zyx); }
float hash13(vec3 p){ p = fract(p * .1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
float vnoise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*f*(f*(f*6.-15.)+10.); return mix(mix(hash12(i), hash12(i+vec2(1,0)), f.x), mix(hash12(i+vec2(0,1)), hash12(i+vec2(1,1)), f.x), f.y); }
float fbm(vec2 p){ float a = .5, s = 0.; for (int i = 0; i < 5; i++) { s += a * vnoise(p); p = mat2(1.6, 1.2, -1.2, 1.6) * p + 3.7; a *= .5; } return s; }
float ign(vec2 p){ return fract(52.9829189 * fract(dot(p, vec2(.06711056, .00583715)))); }
vec2 octEnc(vec3 n){ n /= abs(n.x) + abs(n.y) + abs(n.z); vec2 e = n.z >= 0. ? n.xy : (1. - abs(n.yx)) * vec2(n.x >= 0. ? 1. : -1., n.y >= 0. ? 1. : -1.); return e; }
vec3 octDec(vec2 e){ vec3 n = vec3(e, 1. - abs(e.x) - abs(e.y)); float t = max(-n.z, 0.); n.xy += vec2(n.x >= 0. ? -t : t, n.y >= 0. ? -t : t); return normalize(n); }
`;

export const FRAME = /* glsl */`
uniform float uTime, uTimePrev, uFrame, uForwardFog;
uniform vec2 uRes;
uniform mat4 uVP, uPrevVP;
uniform vec3 uCam;
uniform vec2 uPaved;                  // on paved ground: share of the sun, depth of its shadows (1, 1; less for KeiPilot's cameras)
uniform vec3 uSunDir, uSunE;          // towards the sun; illuminance at the ground (klx)
uniform vec3 uSH[9];                  // sky radiance, convolved with the cosine lobe
uniform vec3 uShade;                  // what the shaded side of the sky sends instead (crowns, walls), as a share of the sky
uniform vec3 uGround;                 // light bounced off the ground (radiance)
uniform vec4 uFog;                    // density at the floor (1/m), scale height (m), floor height (m), noise amount
uniform vec3 uFogSky;                 // mean sky radiance scattered by the fog
uniform float uFogG;
uniform sampler2D tCanopy; uniform vec4 uCanopyRect;    // how much of the sky the crowns leave open, on a plan grid
uniform vec4 uTunnel;                  // the light in the tunnels (radiance of white), 1 where there are any
uniform sampler2D tSky;               // sky view table (azimuth from the sun, elevation)
`;

export const SKY = /* glsl */`
vec3 skyRadiance(vec3 d){
  float el = asin(clamp(d.y, -1., 1.)) / (PI * .5);
  float v = .5 + .5 * sign(el) * sqrt(abs(el));
  vec2 h = normalize(d.xz + 1e-6), sh = normalize(uSunDir.xz + 1e-6);
  float az = acos(clamp(dot(h, sh), -1., 1.)) / PI;
  return texture(tSky, vec2(az * .98 + .01, v)).rgb;
}
vec3 shIrr(vec3 n){                    // irradiance / pi: the radiance a white diffuse surface shows
  return max(vec3(0.), uSH[0] + uSH[1]*n.y + uSH[2]*n.z + uSH[3]*n.x + uSH[4]*(n.x*n.y) + uSH[5]*(n.y*n.z) + uSH[6]*(3.*n.z*n.z-1.) + uSH[7]*(n.x*n.z) + uSH[8]*(n.x*n.x-n.y*n.y));
}
float canopyOpen(vec3 W){              // 1 under open sky .. ~0.1 on the forest floor
  vec2 uv = (W.xz - uCanopyRect.xy) * uCanopyRect.zw;
#ifdef BAY
  if (uv.x < 0. || uv.y < 0. || uv.x > 1. || uv.y > 1.) return 1.;      // no woods round about
#else
  if (uv.x < 0. || uv.y < 0. || uv.x > 1. || uv.y > 1.) return .8;
#endif
  vec4 c = texture(tCanopy, uv);       // r: openness at the floor, g: floor height / 100 m, b: crown top / 100 m
  float t = sat((W.y - c.g * 100.) / max(4., (c.b - c.g) * 100.));
  return mix(c.r, 1., smoothstep(.25, 1., t));
}
float roofed(vec3 W){                  // 1 inside a tunnel. There the grid has the road's height in g and 1 - a in a
  if (uTunnel.w < .5) return 0.;
  vec4 c = texture(tCanopy, (W.xz - uCanopyRect.xy) * uCanopyRect.zw); return (1. - c.a) * smoothstep(7.55, 7.30, W.y - c.g * 100.);
}
float fogDensity(float y){ return uFog.x * exp(-max(0., y - uFog.z) / uFog.y); }
float hg(float c, float g){ float g2 = g*g; return (1. - g2) / (4. * PI * pow(1. + g2 - 2.*g*c, 1.5)); }
float fogPhase(float c){ return mix(hg(c, uFogG), hg(c, -.15), .35); }
/** Analytic fog between the camera and W, for the views without the volumetric pass and beyond its reach. */
vec4 fogBetween(vec3 A, vec3 W, float lit){
  vec3 D = W - A; float L = length(D); D /= max(L, 1e-4);
  float a = max(0., A.y - uFog.z), b = max(0., W.y - uFog.z), k = (b - a) / uFog.y;
  float od = uFog.x * exp(-a / uFog.y) * L * (abs(k) < 1e-3 ? 1. : (1. - exp(-k)) / k) + L * 1.6e-5;
  float T = exp(-od);
  vec3 s = uSunE * fogPhase(dot(D, uSunDir)) * lit + uFogSky;
  return vec4(s * (1. - T), T);
}
`;

export const SHADOW = /* glsl */`
uniform sampler2D tShadow;             // 2 x 2 atlas of cascades, plain depth
uniform mat4 uShadowM[4];
uniform vec4 uShadowI[4];              // half width (m), depth range (m), texel (m), 0
vec3 shadowUV(int c, vec3 W){ vec4 p = uShadowM[c] * vec4(W, 1.); return p.xyz * .5 + .5; }
float shadowTap(int c, vec2 uv, float z){
  vec2 o = vec2(float(c & 1), float(c >> 1)) * .5;
  return step(z, texture(tShadow, o + clamp(uv, .002, .998) * .5).r);
}
int cascadeOf(vec3 W, out vec3 p){
  for (int c = 0; c < 4; c++) { p = shadowUV(c, W); vec2 q = abs(p.xy - .5); if (max(q.x, q.y) < .485 && p.z < 1.) return c; }
  return -1;
}
float sunVis1(vec3 W){ vec3 p; int c = cascadeOf(W, p); if (c < 0) return .7; return shadowTap(c, p.xy, p.z - .25 / uShadowI[c].y); }
/** Sun visibility with the penumbra of the real sun (0.53 deg): sharp at contact, wide under the crowns. */
#ifndef SUN_SRCH
#define SUN_SRCH 6
#endif
#ifndef BAY
float sunShadow(vec3 W, vec3 Ng, vec2 px, int nT){
  vec3 p; float ndl = dot(Ng, uSunDir);
  int c = cascadeOf(W, p); if (c < 0) return .75;
  float tx = uShadowI[c].z;
  vec3 P = W + Ng * (tx * (1.8 + 4.5 * (1. - sat(ndl))) + .004);
  p = shadowUV(c, P);
  float range = uShadowI[c].y, w2 = 2. * uShadowI[c].x;
  float r0 = ign(px + 5.588238 * mod(uFrame, 64.)) * 2. * PI, zr = p.z - .03 / range;
  // blockers
  float zb = 0., nb = 0.; float srch = min(1.1, .35 + 6. * tx) / w2;
  for (int i = 0; i < SUN_SRCH; i++) {
    float a = r0 + float(i) * 2.399963, r = sqrt((float(i) + .5) / float(SUN_SRCH)) * srch;
    vec2 o = vec2(float(c & 1), float(c >> 1)) * .5, uv = p.xy + r * vec2(cos(a), sin(a));
    float z = texture(tShadow, o + clamp(uv, .002, .998) * .5).r;
    if (z < zr) { zb += z; nb += 1.; }
  }
  float dist = nb < .5 ? 26. : (zr - zb / nb) * range, pen = clamp(dist * .0093, tx * .9, 1.1) / w2, s = 0.;
  for (int i = 0; i < nT; i++) {
    float a = r0 + 1.7 + float(i) * 2.399963, r = sqrt((float(i) + .5) / float(nT)) * pen;
    s += shadowTap(c, p.xy + r * vec2(cos(a), sin(a)), zr - r * w2 * .35 / range);
  }
  return s / float(nT);
}
#else
// Each surface is compared with the map along its own plane. From a little above it, as before, a low sun draws the
// shadows in, the more the coarser the map: on the long straight decks they jumped where one cascade ends.
float sunShadow(vec3 W, vec3 Ng, vec2 px, int nT){
  vec3 p; float ndl = dot(Ng, uSunDir);
  int c = cascadeOf(W, p); if (c < 0) return .75;
  float tx = uShadowI[c].z;
  vec3 P = W + Ng * .004;
  p = shadowUV(c, P);
  float range = uShadowI[c].y, w2 = 2. * uShadowI[c].x; mat4 M = uShadowM[c]; vec2 g = vec2(dot(Ng, vec3(M[0][0], M[1][0], M[2][0])), dot(Ng, vec3(M[0][1], M[1][1], M[2][1]))) * uShadowI[c].x / max(ndl, .06); g *= min(1., 10. / max(length(g), 1e-3));
  float r0 = ign(px + 5.588238 * mod(uFrame, 64.)) * 2. * PI, zr = p.z - (.012 + tx * (.8 + .75 * length(g))) / range; g *= w2 / range;
  // blockers
  float zb = 0., nb = 0.; float srch = min(1.1, .35 + 6. * tx) / w2;
  for (int i = 0; i < SUN_SRCH; i++) {
    float a = r0 + float(i) * 2.399963, r = sqrt((float(i) + .5) / float(SUN_SRCH)) * srch;
    vec2 o = vec2(float(c & 1), float(c >> 1)) * .5, uv = p.xy + r * vec2(cos(a), sin(a));
    float z = texture(tShadow, o + clamp(uv, .002, .998) * .5).r;
    if (z < zr + dot(g, uv - p.xy)) { zb += z - dot(g, uv - p.xy); nb += 1.; }
  }
  float dist = nb < .5 ? 26. : (zr - zb / nb) * range, pen = clamp(dist * .0093, tx * 1.7, 1.1) / w2, s = 0.;
  for (int i = 0; i < nT; i++) {
    float a = r0 + 1.7 + float(i) * 2.399963, r = sqrt((float(i) + .5) / float(nT)) * pen;
    vec2 q = r * vec2(cos(a), sin(a)); s += shadowTap(c, p.xy + q, zr + dot(g, q));
  }
  return s / float(nT);
}
#endif
`;

export const BRDF = /* glsl */`
uniform samplerCube tEnv; uniform float uEnvMips, uEnvOn;
uniform sampler2D tAO; uniform float uAOOn;
uniform vec4 uLampP[6]; uniform vec4 uLampD[6]; uniform vec3 uLampC[6]; uniform int uLampN;   // headlamps: position + reach, axis + kind, luminous intensity (kcd)
struct Surf { vec3 albedo, N, Ng, emissive, trans; float rough, metal, ao, f0, coat, coatRough, wetSpec, sssWrap, envK; };
Surf newSurf(vec3 N){ Surf s; s.albedo = vec3(.5); s.N = N; s.Ng = N; s.emissive = vec3(0.); s.trans = vec3(0.); s.rough = .8; s.metal = 0.; s.ao = 1.; s.f0 = .04; s.coat = 0.; s.coatRough = .06; s.wetSpec = 0.; s.sssWrap = 0.; s.envK = 1.; return s; }
float D_GGX(float nh, float a){ float a2 = a*a, d = (nh*a2 - nh)*nh + 1.; return a2 / (PI * d * d); }
float V_Smith(float nv, float nl, float a){ float a2 = a*a; return .5 / max(1e-5, nl * sqrt(nv*nv*(1.-a2)+a2) + nv * sqrt(nl*nl*(1.-a2)+a2)); }
vec3 F_Schlick(vec3 f0, float vh){ return f0 + (1. - f0) * pow(1. - vh, 5.); }
vec3 envBRDF(vec3 f0, float r, float nv){ const vec4 c0 = vec4(-1., -.0275, -.572, .022), c1 = vec4(1., .0425, 1.04, -.04); vec4 q = r * c0 + c1; float a = min(q.x*q.x, exp2(-9.28*nv))*q.x + q.y; vec2 ab = vec2(-1.04, 1.04)*a + q.zw; return f0*ab.x + ab.y; }
vec3 envRadiance(vec3 R, float rough){ if (uEnvOn < .5) return skyRadiance(R); return textureLod(tEnv, vec3(R.x, R.y, R.z), sqrt(rough) * uEnvMips * .92 * smoothstep(0., .02, rough)).rgb; }
/** Light of the headlamps at W: a low beam with its cut-off (kind 0), a plain cone (kind 1). */
vec3 lampLight(int i, vec3 W, out vec3 L){
  vec3 d = uLampP[i].xyz - W; float r2 = dot(d, d), r = sqrt(r2); L = d / r;
  if (r > uLampP[i].w) return vec3(0.);
  vec3 ax = uLampD[i].xyz, right = normalize(cross(ax, vec3(0., 1., 0.))), up = cross(right, ax), q = -L;
  float f = dot(q, ax); if (f <= 0.) return vec3(0.);
  float h = dot(q, right) / f, v = dot(q, up) / f, k;
  if (uLampD[i].w < .5) { float cut = -.012 + .022 * smoothstep(-.02, .12, -h); k = exp(-h*h/.17) * smoothstep(cut + .006, cut - .012, v) * exp(-max(0., -v - .05) * 9.) + .012 * exp(-(h*h + v*v)/.2); }
  else k = exp(-(h*h + v*v) / .1);
  return uLampC[i] * k / max(r2, .05) * smoothstep(1., .8, r / uLampP[i].w);
}
vec3 lobe(Surf s, vec3 V, vec3 L, vec3 E, vec3 f0, vec3 dif){
  float nl = dot(s.N, L); vec3 H = normalize(V + L);
  float nv = max(1e-3, dot(s.N, V)), nh = sat(dot(s.N, H)), vh = sat(dot(V, H)), a = max(.002, s.rough * s.rough);
  float wrap = s.sssWrap, d = sat((nl + wrap) / ((1. + wrap) * (1. + wrap)));
  vec3 c = dif * d / PI;
  c += s.trans * (sat(-nl * .75 + .25) * .55 + 1.4 * pow(sat(dot(-V, L)), 6.)) / PI;
  if (nl > 0.) c += D_GGX(nh, a) * V_Smith(nv, nl, a) * F_Schlick(f0, vh) * nl;
  if (s.coat > 0.) { float ncl = sat(dot(s.Ng, L)), nch = sat(dot(s.Ng, H)), ac = max(.0015, s.coatRough * s.coatRough), Fc = (.04 + .96 * pow(1. - vh, 5.)) * s.coat; c = c * (1. - Fc) + min(400., D_GGX(nch, ac) * V_Smith(max(1e-3, dot(s.Ng, V)), max(ncl, 1e-3), ac)) * Fc * ncl; }
  return c * E;
}
`;

export const SHADE = /* glsl */`
#ifdef CITY
// A town at night: the light of its shops, signs and lamps (world/ginza/light.js) as a volume over the streets. For each colour
// the light from all around and where it comes from, eight levels one above the other, the colours one above the other too.
uniform highp sampler3D tCity; uniform vec4 uCityR, uCityC[7]; uniform float uCityK;
uniform float uEnvReach;      // m around the own car in which things may mirror what it has around it (0: everywhere). By night in a narrow street that is a wall of lanterns, and no picture for the next street
float cityE(vec4 t, vec3 n){ float r = length(t.yzw), k = min(r / max(t.x, 1e-9), .98), q = .5 + .5 * dot(t.yzw, n) / max(r, 1e-9), a = (1. - k) / (1. + k), p = 1. + 2. * k; return t.x * (a + (1. - a) * (p + 1.) * pow(q, p)); }
vec3 cityIrr(vec3 W, vec3 n){
  vec2 q = (W.xz - uCityR.xy) * uCityR.zw; if (uCityK <= 0. || q.x < 0. || q.y < 0. || q.x > 1. || q.y > 1.) return vec3(0.);
  float l = clamp(1.5 * log2(1. + max(W.y, 0.) / 1.2), 0., 7.) + .5, k = uCityK * exp(-max(0., W.y - 30.) / 14.) / PI;
  return k * vec3(cityE(texture(tCity, vec3(q, l / 24.)), n), cityE(texture(tCity, vec3(q, (l + 8.) / 24.)), n), cityE(texture(tCity, vec3(q, (l + 16.) / 24.)), n));
}
/** Under a car: how much of that light still gets there. uCityC: x, z, cos, sin of the cars near by. */
float cityUnder(vec3 W){ float o = 1.; for (int i = 0; i < 7; i++) { vec2 d = W.xz - uCityC[i].xy; if (dot(d, d) > 16. || uCityC[i].z == 0. && uCityC[i].w == 0.) continue; vec2 p = vec2(dot(d, uCityC[i].zw), dot(d, vec2(-uCityC[i].w, uCityC[i].z))), e = abs(p) - vec2(1.95, .78); float s = length(max(e, 0.)) + min(max(e.x, e.y), 0.); o *= mix(1., smoothstep(-.75, .55, s), smoothstep(.9, .1, W.y)); } return o; }
#endif
vec3 shade(Surf s, vec3 W, vec2 px, vec2 prevUV){
  vec3 V = normalize(uCam - W);
  float open = canopyOpen(W), roof = roofed(W);
  vec3 f0 = mix(vec3(s.f0), s.albedo, s.metal), dif = s.albedo * (1. - s.metal);
  float ssao = 1.;
  if (uAOOn > .5) { vec4 q = texture(tAO, prevUV); ssao = q.r; }
  float ao = min(s.ao, 1.) * ssao;
  float ndl = dot(s.Ng, uSunDir);
  vec3 c = vec3(0.);
  if (uSunE.g > 1e-4) {
    #ifdef LOW_SHADOW
    float sh = sunVis1(W + s.Ng * .06);
    #else
    float sh = (ndl > 0. || dot(s.trans, vec3(1.)) > 0.) ? sunShadow(W, ndl > 0. ? s.Ng : -s.Ng, px, SUN_TAPS) : 0.;
    #endif
    #ifdef PAVED
    sh = mix(1., sh, uPaved.y) * uPaved.x;
    #endif
    if (roof > 0.) sh *= 1. - roof;
    c += lobe(s, V, uSunDir, uSunE * sh, f0, dif) * mix(1., ssao, .35);
  }
  for (int i = 0; i < uLampN; i++) { vec3 L, E = lampLight(i, W, L); if (E.r > 1e-6) c += lobe(s, V, L, E, f0, dif); }
  // sky and bounced light: the crowns close the sky, let green light through and leave the ground's own bounce
  vec3 skyI = shIrr(s.N) * open + uSH[0] * (1. - open) * uShade;
  vec3 bounce = uGround * (.5 - .5 * s.N.y) * mix(.35, 1., open);
  if (roof > 0.) { skyI = mix(skyI, uTunnel.rgb * (.80 + .35 * s.N.y), roof); bounce *= 1. - roof; open *= 1. - roof; }
  float aoD = ao; vec3 aoC = pow(vec3(aoD), 1. / (1. + dif * 1.4));      // coloured inter-reflection in the creases
  c += (skyI + bounce) * (dif + s.trans * .55) * aoC;
  #ifdef CITY
  #ifdef PAVED
  aoC *= cityUnder(W);
  #endif
  c += cityIrr(W + s.Ng * .7, s.N) * (dif + s.trans * .5) * aoC;
  #endif
  // glossy environment
  float nv = sat(dot(s.N, V)); vec3 R = reflect(-V, s.N);
  float so = sat(pow(nv + ao, exp2(-16. * s.rough - 1.)) - 1. + ao);
  float vis = uEnvOn > .5 ? 1. : open;
  #ifdef CITY
  if (uEnvReach > 0.) vis *= smoothstep(2.4, 1., distance(W.xz, uCityC[0].xy) / uEnvReach);
  #endif
  c += envRadiance(R, s.rough) * envBRDF(f0, s.rough, nv) * so * vis * s.envK * mix(1., .45, smoothstep(.45, .8, s.rough));
  if (s.coat > 0.) { float nc = sat(dot(s.Ng, V)), Fc = (.04 + .96 * pow(1. - nc, 5.)) * s.coat; c = c * (1. - Fc) + envRadiance(reflect(-V, s.Ng), s.coatRough) * Fc * mix(ao, 1., .3) * vis; }
  c += s.emissive;
  if (uForwardFog > .5) { vec4 f = fogBetween(uCam, W, .28 + .5 * open); c = c * f.a + f.rgb; }
  return c;
}
`;
