// The instruments: what the lens is set to, what the four tyres carry, what KeiPilot sees and wants.
import { ORDER, VIEWS } from '../camera/director.js';
import { clamp } from '../physics/noise.js';

const el = (tag, cls, html = '', parent = null) => { const e = document.createElement(tag); if (cls) e.className = cls; e.innerHTML = html; if (parent) parent.append(e); return e; };
const INK = 'rgba(246,241,230,', LIVE = '#7fe3c3', WARN = '#ff9a5c';

/** The roads there are, for the menu beside the title: [key, name], a key with a colon carries where to start. */
const PLACES = [['実在の道', [['nishioi', '西大井'], ['irohazaka:down', 'いろは坂・下り'], ['irohazaka:up', 'いろは坂・上り'], ['ginza', '銀座'], ['omori', '大森駅前'], ['akasaka', '赤坂'], ['marunouchi', '丸の内・東京駅前'], ['roppongi', '六本木'], ['asakusa', '浅草'], ['shibuya', '渋谷'], ['rainbow', 'レインボーブリッジ']]], ['架空の道', [['forest', '森'], ['bypass', '郊外のバイパス'], ['training', 'トレーニングタウン（試作）']]]];

export class Hud {
  constructor(root, api) {
    this.api = api; this.root = root; root.innerHTML = '';
    const top = el('header', 'top', '', root); this.title = el('div', 'title', '<b>KeiSim Next</b>', top); this.places(); el('span', '', '', this.title); this.lens = el('div', 'lens', '', top);
    this.speed = el('div', 'speed', '<div class="v"><b>0</b><i>km/h</i></div><div class="sub"></div>', root); this.scale = el('div', 'scale', '<i></i><span></span>', root);
    this.phys = el('canvas', 'phys', '', root); this.phys.width = 520; this.phys.height = 300; this.phys.setAttribute('aria-label', '四輪の荷重と摩擦、加速度');
    const p = el('section', 'pilot', '<h2>KeiPilotの視界</h2>', root); this.pv = [0, 1].map((k) => { const c = el('canvas', k ? 'narrow' : 'wide', '', p); c.width = 320; c.height = 160; return c; }); this.pinfo = el('p', 'pinfo', '', p); p.addEventListener('click', () => { this.seg = !this.seg; this.dirty = true; }); p.title = 'クリックで画像と認識結果を切り替え';
    const nav = el('nav', 'bar', '', root); this.btn = {}; ORDER.forEach((m, i) => { const b = el('button', '', m === 'auto' ? '自動' : VIEWS[m].name, nav); b.title = `キー ${i + 1}`; b.onclick = () => api.view(m); this.btn[m] = b; });
    this.gear = el('button', 'open', '条件', nav); this.panel = el('section', 'panel', '', root); this.gear.onclick = () => this.panel.classList.toggle('on'); this.buildPanel(); this.note = el('div', 'note', '', root); this.note.setAttribute('role', 'status'); this.trace = []; if (api.credit) el('p', 'credit', api.credit, root);
  }
  /** The menu of places. A page kept by the browser comes back with the place it shows, not with the one chosen last. */
  places() {
    const A = this.api, here = A.place0 === 'irohazaka' ? `irohazaka:${A.from0}` : A.place0, S = el('select', 'place', (A.place0 === 'mizue' ? [[PLACES[0][0], [...PLACES[0][1], ['mizue', '瑞江（地図だけ）']]], ...PLACES.slice(1)] : PLACES).map(([n, l]) => `<optgroup label="${n}">${l.map(([k, t]) => `<option value="${k}">${t}</option>`).join('')}</optgroup>`).join(''), this.title);
    S.setAttribute('aria-label', '走る場所'); S.title = '走る場所を切り替え'; S.autocomplete = 'off'; S.value = this.here = here; S.onchange = () => { const [k, from] = S.value.split(':'); S.blur(); if (from && A.place0 === k) { this.here = S.value; A.from(from); } else A.place(k, from); };
    S.addEventListener('pointerdown', () => { S.byHand = true; }); S.addEventListener('blur', () => { S.byHand = false; }); addEventListener('pageshow', () => { S.value = this.here; });
  }
  buildPanel() {
    const P = this.panel, group = (name, items, cur, fn) => { const d = el('div', 'row', `<span>${name}</span>`, P), bs = items.map(([k, t]) => { const b = el('button', k === cur ? 'on' : '', t, d); b.onclick = () => { bs.forEach((x) => x.classList.toggle('on', x === b)); fn(k); }; return b; }); return (k) => bs.forEach((b, i) => b.classList.toggle('on', items[i][0] === k)); };
    const A = this.api; el('a', '', '従来のKeiSimで走る →', el('div', 'row', '<span>画面</span>', P)).href = A.classic; this.setDrive = group('運転', [['pilot', 'KeiPilot'], ['manual', '手動']], 'pilot', A.drive); this.setGuard = group('安全層', [['on', 'オン'], ['off', 'オフ']], A.guard0, (k) => A.guard(k === 'on')); this.setSky = group('時刻', [['dawn', '夜明け'], ['morning', '朝'], ['noon', '昼'], ['dusk', '夕方'], ...(['ginza', 'training'].includes(A.place0) ? [['night', '夜']] : [])], A.sky0, A.sky); this.setRoad = group('路面', [['dry', '乾燥'], ['wet', '濡れ'], ['rain', '雨']], A.road0, A.weather); group('計画の表示', [['on', 'あり'], ['off', 'なし']], A.band0, (k) => A.band(k === 'on')); if (A.place0 === 'training') group('町', [['same', `${A.seed}番`], ['new', '別の町']], 'same', (k) => k === 'new' && A.another()); if (['ginza', 'omori', 'akasaka', 'marunouchi', 'training'].includes(A.place0)) group('人通り', [['1.6', '多い'], ['1', 'ふつう'], ['0', 'なし']], A.people0, A.people); group('音', [['off', 'なし'], ['on', 'あり']], 'off', (k) => A.sound(k === 'on')); const d = el('div', 'row', '<span>試す</span>', P); const b = el('button', '', '急ブレーキ', d); b.onclick = A.brake; const r = el('button', '', '最初から', d); r.onclick = A.restart; el('p', 'keys', '矢印キーかWASDで手動運転、Pで自動運転に戻る。Gで安全層を切り替え。1〜9で視点、ドラッグで自由視点、ホイールで寄り引き、Hで表示を消す。', P);
  }
  say(t, sec = 3) { this.note.textContent = t; this.note.classList.add('on'); clearTimeout(this.nt); this.nt = setTimeout(() => this.note.classList.remove('on'), sec * 1000); }
  mark(mode) { for (const k in this.btn) this.btn[k].classList.toggle('on', k === mode); }
  /** Every frame; s: the state main.js collects. */
  draw(s, dt) {
    const { V, pilot, dir, lens } = s; this.acc = (this.acc || 0) + dt; this.trace.push([V.accF[0], V.accF[1]]); if (this.trace.length > 70) this.trace.shift(); if (this.acc < 0.05) return; this.acc = 0;
    const v = V.speed * 3.6, intro = !!dir.intro; this.root.classList.toggle('intro', intro); this.speed.querySelector('b').textContent = Math.max(0, Math.round(v));
    const gear = V.speed < 0.2 && V.press > 0.02 ? '停止' : `${V.gear}速`, who = s.manual ? '手動運転' : pilot.session ? (pilot.held ? '安全層が減速中' : `目標 ${Math.round(pilot.target * 3.6)} km/h`) : 'モデル準備中'; this.speed.querySelector('.sub').innerHTML = `<span>${gear}</span><span>${Math.round(V.we * 9.549 / 10) * 10} rpm</span>${s.manual || pilot.guard ? '' : '<span>安全層オフ</span>'}<span class="${pilot.held && !s.manual ? 'warn' : ''}">${who}</span>`;
    this.title.querySelector('span').textContent = intro ? '' : VIEWS[dir.view] ? VIEWS[dir.view].name : ''; const iso = lens.iso(), nd = iso < 100 ? Math.log2(100 / iso) : 0, f35 = lens.f * 36 / lens.sensor[0]; this.lens.innerHTML = `<b>${Math.round(f35)}<i>mm</i></b><b><i>F</i>${lens.N.toFixed(1)}</b><b><i>1/</i>${Math.round(1 / lens.shutter)}</b><b><i>ISO</i>${nd ? 100 : Math.round(iso / 50) * 50}${nd > 0.4 ? `<i> ND${Math.round(nd)}</i>` : ''}</b><b>${lens.focus > 90 ? '∞' : lens.focus.toFixed(lens.focus < 3 ? 2 : 1)}<i>m</i></b>`;
    if (intro) { const h = innerHeight, m = dir.span(180, h), p = 10 ** Math.floor(Math.log10(m)), n = [5, 2, 1].find((k) => k * p <= m) * p; this.scale.querySelector('i').style.width = `${180 * n / m}px`; this.scale.querySelector('span').textContent = n >= 1 ? `${n} m` : n >= 0.01 ? `${Math.round(n * 100)} cm` : `${Math.round(n * 1000)} mm`; }
    this.wheels(V, s); if (pilot.fresh || this.dirty) { pilot.fresh = false; this.dirty = false; this.eyes(pilot); }
    if (pilot.session) this.pinfo.innerHTML = `<span>${this.seg ? '認識' : '画像'}</span><span>${pilot.backend || pilot.session.backend} ${pilot.inferMs ? pilot.inferMs.toFixed(0) : '-'} ms</span><span>車線からのずれ ${(s.dev * 100).toFixed(0)} cm</span>`; if (s.fps) this.fps = s.fps;
  }
  eyes(P) { P[this.seg ? 'segs' : 'views'].forEach((im, k) => { const g = this.pv[k].getContext('2d'); if (!this.seg) g.putImageData(im, 0, 0); else { const t = this.tmp || (this.tmp = Object.assign(document.createElement('canvas'), { width: 80, height: 40 })); t.getContext('2d').putImageData(im, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(t, 0, 0, 320, 160); } }); }
  wheels(V) {
    const c = this.phys, g = c.getContext('2d'); g.clearRect(0, 0, 520, 300); g.lineCap = 'round'; const X = [92, 228], Y = [82, 212];
    g.strokeStyle = `${INK}.35)`; g.lineWidth = 2; g.beginPath(); g.roundRect(120, 34, 80, 226, 26); g.stroke();
    V.wheels.forEach((o, i) => {
      const x = X[i % 2], y = Y[i >> 1], u = clamp(o.use, 0, 1), hot = u > 0.85 || o.absOn, r = 10 + 26 * Math.sqrt(clamp(o.Fz / 6500, 0, 1.4)); g.save(); g.translate(x, y); g.fillStyle = hot ? 'rgba(255,154,92,.28)' : `${INK}.13)`; g.beginPath(); g.arc(0, 0, r, 0, 7); g.fill(); g.strokeStyle = hot ? WARN : `${INK}.85)`; g.lineWidth = 3.5; g.beginPath(); g.arc(0, 0, r + 6, -Math.PI / 2, -Math.PI / 2 + u * Math.PI * 2); g.stroke();
      g.save(); g.rotate(-o.steer * 1.5); g.fillStyle = `${INK}.9)`; g.fillRect(-4.5, -13, 9, 26); g.restore(); const k = 0.0085; g.strokeStyle = hot ? WARN : LIVE; g.lineWidth = 4; g.beginPath(); g.moveTo(0, 0); g.lineTo(-o.Fy * k, -o.Fx * k); g.stroke();
      const sx = i % 2 ? 58 : -58, t = clamp(o.c / 0.07, -1, 1); g.strokeStyle = `${INK}.3)`; g.lineWidth = 3; g.beginPath(); g.moveTo(sx, -30); g.lineTo(sx, 30); g.stroke(); g.fillStyle = `${INK}.95)`; g.fillRect(sx - 7, -t * 28 - 2.5, 14, 5); g.restore();
    });
    const cx = 410, cy = 146, R = 84; g.strokeStyle = `${INK}.35)`; g.lineWidth = 2; for (const q of [0.5, 1]) { g.beginPath(); g.arc(cx, cy, R * q, 0, 7); g.stroke(); } g.beginPath(); g.moveTo(cx - R, cy); g.lineTo(cx + R, cy); g.moveTo(cx, cy - R); g.lineTo(cx, cy + R); g.stroke(); const px = (a) => [cx + a[1] / 9.81 / 1 * R, cy - a[0] / 9.81 * R]; g.strokeStyle = LIVE; g.globalAlpha = 0.5; g.lineWidth = 3; g.beginPath(); this.trace.forEach((a, i) => { const [x, y] = px(a); if (i) g.lineTo(x, y); else g.moveTo(x, y); }); g.stroke(); g.globalAlpha = 1; const [x, y] = px(V.accF); g.fillStyle = LIVE; g.beginPath(); g.arc(x, y, 7, 0, 7); g.fill();
    g.fillStyle = `${INK}.8)`; g.font = '500 20px "Helvetica Neue", "Hiragino Sans", sans-serif'; g.textAlign = 'center'; g.fillText('荷重と摩擦', 160, 292); g.fillText(`${(Math.hypot(V.accF[0], V.accF[1]) / 9.81).toFixed(2)} G`, cx, 292);
  }
}
