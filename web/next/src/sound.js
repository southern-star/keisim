// The car heard from where the camera is: engine orders, tyre roar by speed and surface, wind, gravel, tyre squeal.
// Everything is synthesised and driven by the vehicle model.
export class Sound {
  constructor() { this.on = false; }
  start() {
    if (this.ctx) return; const C = this.ctx = new AudioContext(), out = this.out = C.createGain(); out.gain.value = 0; out.connect(C.destination); const buf = C.createBuffer(1, C.sampleRate * 3, C.sampleRate), d = buf.getChannelData(0); let b = 0; for (let i = 0; i < d.length; i++) { b = 0.97 * b + 0.03 * (Math.random() * 2 - 1); d[i] = b * 6; } this.white = C.createBuffer(1, C.sampleRate * 2, C.sampleRate); const w = this.white.getChannelData(0); for (let i = 0; i < w.length; i++) w[i] = Math.random() * 2 - 1;
    const noise = (bf, type, f, q) => { const s = C.createBufferSource(), k = C.createBiquadFilter(), g = C.createGain(); s.buffer = bf; s.loop = true; k.type = type; k.frequency.value = f; k.Q.value = q; g.gain.value = 0; s.connect(k).connect(g).connect(out); s.start(Math.random() * 0.1, Math.random()); return { k, g }; };
    this.tyre = noise(buf, 'lowpass', 500, 0.6); this.wind = noise(this.white, 'bandpass', 500, 0.5); this.wet = noise(this.white, 'highpass', 2600, 0.4); this.squeal = noise(this.white, 'bandpass', 900, 14); this.forest = noise(this.white, 'bandpass', 3400, 0.7);
    this.eng = [0.5, 1, 2, 3, 4].map((o, i) => { const s = C.createOscillator(), g = C.createGain(); s.type = i < 2 ? 'triangle' : 'sawtooth'; g.gain.value = 0; s.connect(g); g.connect(this.lp || (this.lp = (() => { const f = C.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 700; f.connect(out); return f; })())); s.start(); return { s, g, o }; });
  }
  set(on) { if (on) this.start(); this.on = on; if (this.ctx) { this.ctx.resume(); this.out.gain.linearRampToValueAtTime(on ? 0.5 : 0, this.ctx.currentTime + 0.4); } }
  update(V, dist, inside) {
    if (!this.on) return; const t = this.ctx.currentTime, to = (p, x) => p.setTargetAtTime(x, t, 0.05), a = inside ? 0.55 : Math.min(1, 5 / Math.max(3, dist)), v = V.speed, f = V.we / (2 * Math.PI) * 2, slip = Math.max(...V.wheels.map((w) => (w.sv > 0.6 ? w.use * Math.min(1, w.sv / 3) : 0))), off = V.wheels.some((w) => Math.abs(w.g.d) > V.road.hw);
    this.eng.forEach(({ s, g, o }, i) => { to(s.frequency, f * o); to(g.gain, a * [0.05, 0.09, 0.03, 0.015, 0.01][i] * (0.35 + V.throttle)); }); to(this.lp.frequency, (inside ? 320 : 700) + 1500 * V.throttle);
    to(this.tyre.g.gain, a * Math.min(1, v / 14) * (off ? 1.1 : 0.5)); to(this.tyre.k.frequency, (inside ? 180 : 420) + v * 30); to(this.wind.g.gain, (inside ? 0.05 : 0.04) * (v / 14) ** 2); to(this.wet.g.gain, a * V.road.wet * Math.min(1, v / 12) * 0.16); to(this.squeal.g.gain, a * slip * slip * 0.5 * (1 - V.road.wet)); to(this.squeal.k.frequency, 780 + 30 * v); to(this.forest.g.gain, inside ? 0.002 : 0.009);
  }
}
