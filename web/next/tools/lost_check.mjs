// The browser may take the graphics card away from the page in the middle of a drive: does the app draw everything once more? Chrome's graphics process is stopped. Every
// texture of the scene is read back from the card before and after, and has to be the same to the bit. One that is not has been made without keep() or printed() of
// src/engine/bake.js.   node next/tools/lost_check.mjs [forest,irohazaka,..]      (without places: all of them, one after the other)
import { open } from './page.mjs';
const places = (process.argv[2] || 'forest,irohazaka,bypass,nishioi,omori,ginza,akasaka,marunouchi,roppongi,asakusa,shibuya,rainbow,mizue,training').split(','); let bad = 0;

/** In the page: window.read() -> Map(texture, {name, sums: a number for every level of every layer}). */
function reader() {
  const { KS } = window, { THREE } = KS, r = KS.stage.r, g = r.getContext(), S = 1024;
  window.read = () => {
    const found = new Map(), out = new Map(), programs = {}, add = (t, name) => { if (t && t.isTexture && !t.isDepthTexture && !t.isCubeTexture && !found.has(t)) found.set(t, name); };      // shadows and reflections are drawn anew all the time
    for (const k in KS.F) add(KS.F[k].value, k); KS.stage.world.scene.traverse((o) => { for (const m of [o.material].flat()) if (m && m.uniforms) for (const k in m.uniforms) add(m.uniforms[k].value, `${m.name}.${k}`); });
    const program = (kind) => programs[kind] ??= (() => { const p = g.createProgram(); [[g.VERTEX_SHADER, 'void main(){ gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4. - 1., 0., 1.); }'], [g.FRAGMENT_SHADER, `precision highp float; precision highp ${kind}; uniform ${kind} t; uniform ivec4 at; out vec4 o; void main(){ ivec2 q = ivec2(gl_FragCoord.xy) + at.xy; o = texelFetch(t, ${kind === 'sampler2D' ? 'q' : 'ivec3(q, at.z)'}, at.w); }`]].forEach(([type, src]) => { const s = g.createShader(type); g.shaderSource(s, `#version 300 es\n${src}`); g.compileShader(s); g.attachShader(p, s); }); g.linkProgram(p); return p; })();
    g.getExtension('EXT_color_buffer_float'); const sheet = (format, type, px) => { const t = g.createTexture(), f = g.createFramebuffer(); g.bindTexture(g.TEXTURE_2D, t); g.texStorage2D(g.TEXTURE_2D, 1, format, S, S); g.bindFramebuffer(g.FRAMEBUFFER, f); g.framebufferTexture2D(g.FRAMEBUFFER, g.COLOR_ATTACHMENT0, g.TEXTURE_2D, t, 0); return { t, f, type, px, n: px.BYTES_PER_ELEMENT }; }, bytes = sheet(g.RGBA8, g.UNSIGNED_BYTE, new Uint8Array(S * S * 4)), floats = sheet(g.RGBA32F, g.FLOAT, new Float32Array(S * S * 4)), none = g.createVertexArray();
    g.bindVertexArray(none); for (const k of [g.DEPTH_TEST, g.BLEND, g.CULL_FACE, g.SCISSOR_TEST, g.STENCIL_TEST]) g.disable(k); g.colorMask(true, true, true, true); g.activeTexture(g.TEXTURE0); g.bindSampler(0, null); g.pixelStorei(g.PACK_ALIGNMENT, 4);
    for (const [t, name] of found) {
      const q = r.properties.get(t).__webglTexture; if (!q) continue; const { width: w, height: h, depth: d = 1 } = t.image, kind = t.isData3DTexture ? 'sampler3D' : t.isDataArrayTexture || d > 1 ? 'sampler2DArray' : 'sampler2D', to = t.type === THREE.UnsignedByteType ? bytes : floats, p = program(kind), at = g.getUniformLocation(p, 'at'), levels = t.minFilter === THREE.LinearMipmapLinearFilter ? Math.floor(Math.log2(Math.max(w, h))) : 0, sums = [];
      g.useProgram(p); g.bindTexture({ sampler2D: g.TEXTURE_2D, sampler2DArray: g.TEXTURE_2D_ARRAY, sampler3D: g.TEXTURE_3D }[kind], q); g.bindFramebuffer(g.FRAMEBUFFER, to.f);
      for (let l = 0; l <= (d > 64 ? Math.min(levels, 2) : levels); l++) for (let z = 0; z < (kind === 'sampler3D' ? Math.max(1, d >> l) : d); z++) { let a = 2166136261; for (let y = 0; y < Math.max(1, h >> l); y += S) for (let x = 0; x < Math.max(1, w >> l); x += S) { const u = Math.min(S, Math.max(1, w >> l) - x), v = Math.min(S, Math.max(1, h >> l) - y); g.viewport(0, 0, u, v); g.uniform4i(at, x, y, z, l); g.drawArrays(g.TRIANGLES, 0, 3); g.readPixels(0, 0, u, v, g.RGBA, to.type, to.px); for (const k of new Uint32Array(to.px.buffer, 0, u * v * to.n)) a = Math.imul(a ^ k, 16777619); } sums.push(a >>> 0); }
      out.set(t, { name, sums });
    }
    for (const s of [bytes, floats]) { g.deleteTexture(s.t); g.deleteFramebuffer(s.f); } for (const p of Object.values(programs)) g.deleteProgram(p); g.deleteVertexArray(none); r.resetState(); return out;
  };
}

for (const place of places) {
  let lost = false; const app = await open(`${place === 'forest' ? '' : `place=${place}&`}people=0`, { limit: 240, lost: () => { lost = true; } }), { page } = app;
  await page.evaluate(reader); await page.evaluate(async () => { const { KS } = window; if (KS.forest.settle) await KS.forest.settle(); KS.draw(1 / 30); window.first = window.read(); KS.draw(1 / 30); window.before = window.read(); });
  const t0 = Date.now(); await (await page.browser().target().createCDPSession()).send('Browser.crashGpuProcess'); while (!lost || await page.evaluate('KS.stage.lost || KS.stage.r.getContext().isContextLost()')) await new Promise((r) => setTimeout(r, 50)); const s = (Date.now() - t0) / 1000;
  const o = await page.evaluate(() => { window.KS.draw(1 / 30); const { first, before } = window, after = window.read(), same = (a, b) => !!a && !!b && a.sums.length === b.sums.length && a.sums.every((x, i) => x === b.sums[i]), still = [...before].filter(([t, a]) => same(a, first.get(t))); return { still: still.length, moving: before.size - still.length, gone: still.filter(([t, a]) => !same(a, after.get(t))).map(([, a]) => a.name) }; });
  if (o.gone.length || !o.still) bad++; console.log(`${o.gone.length || !o.still ? 'FAIL' : 'ok  '} ${place.padEnd(11)} ${o.still - o.gone.length} of ${o.still} textures are the same after it (${o.moving} more are drawn anew all the time); all was there again after ${s.toFixed(1)} s${o.gone.length ? `. Not the same: ${o.gone.join(', ')}` : ''}`); await app.close();
}
process.exit(bad ? 1 : 0);
