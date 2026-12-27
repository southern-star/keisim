// The town from above, north up: its streets, the way ahead, the car, and the place to drive to. A click sets it.
import { keep } from '../engine/bake.js';
const W = 196, H = 188, PAD = 9, INK = 'rgba(246,241,230,', LIVE = '#7fe3c3', WARN = '#ff9a5c';

export class TownMap {
  /** pick([x, y]) on a click (plan coordinates), clear() on a right click. */
  constructor(root, roads, { pick, clear }) {
    const fig = document.createElement('figure'), cv = document.createElement('canvas'), cap = this.cap = document.createElement('figcaption'), r = this.r = Math.min(2, devicePixelRatio || 1); fig.className = 'map'; cv.width = W * r; cv.height = H * r; cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', '町の地図。クリックで行き先を決めます'); fig.append(cv, cap); root.append(fig); this.g = cv.getContext('2d'); this.fig = fig;
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9; for (const R of roads) for (const [x, y] of R.center) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } const k = Math.min((W - 2 * PAD) / (x1 - x0), (H - 2 * PAD) / (y1 - y0)), ox = (W - k * (x1 - x0)) / 2, oy = (H - k * (y1 - y0)) / 2; this.at = ([x, y]) => [(ox + (x - x0) * k) * r, (H - oy - (y - y0) * k) * r];
    const plan = (e) => { const b = cv.getBoundingClientRect(); return [x0 + ((e.clientX - b.left) * W / b.width - ox) / k, y0 + (H - (e.clientY - b.top) * H / b.height - oy) / k]; }; cv.addEventListener('click', (e) => pick(plan(e))); cv.addEventListener('contextmenu', (e) => { e.preventDefault(); clear(); });
    keep(() => { this.base = document.createElement('canvas'); this.base.width = cv.width; this.base.height = cv.height; const b = this.base.getContext('2d'); b.lineCap = b.lineJoin = 'round'; b.strokeStyle = `${INK}.5)`; for (const R of roads) { b.lineWidth = (R.half_width > 3 ? 1.5 : 1) * r; this.line(b, R.center); } });
  }
  line(g, pts) { g.beginPath(); pts.forEach((p, i) => { const [u, v] = this.at(p); if (i) g.lineTo(u, v); else g.moveTo(u, v); }); g.stroke(); }
  /** car {x, y, yaw}; ahead: points of the route; goal: goalInfo() of the navigator, or null. */
  draw(car, ahead, goal) {
    const { g, r } = this, [u, v] = this.at([car.x, car.y]); g.clearRect(0, 0, W * r, H * r); g.drawImage(this.base, 0, 0); g.lineCap = g.lineJoin = 'round'; g.strokeStyle = LIVE; g.lineWidth = 2.6 * r;
    if (goal && goal.line.length > 1) { g.globalAlpha = 0.55; this.line(g, goal.line); g.globalAlpha = 1; } if (ahead.length > 1) this.line(g, ahead); if (goal) { const [a, b] = this.at(goal.xy); g.fillStyle = WARN; g.beginPath(); g.arc(a, b, 4.5 * r, 0, 7); g.fill(); g.strokeStyle = 'rgba(14,17,13,.8)'; g.lineWidth = 1.5 * r; g.stroke(); }
    g.save(); g.translate(u, v); g.rotate(-car.yaw); g.fillStyle = '#fff'; g.strokeStyle = 'rgba(14,17,13,.85)'; g.lineWidth = 1.5 * r; g.beginPath(); g.moveTo(8 * r, 0); g.lineTo(-5 * r, 5 * r); g.lineTo(-2.5 * r, 0); g.lineTo(-5 * r, -5 * r); g.closePath(); g.fill(); g.stroke(); g.restore();
    const t = !goal ? '地図をクリックで行き先' : goal.reached ? '到着' : `行き先まで ${goal.left === null ? '-' : goal.left > 950 ? `${(goal.left / 1000).toFixed(1)} km` : `${Math.max(0, Math.round(goal.left / 10) * 10)} m`}`; if (t !== this.t) this.cap.textContent = this.t = t;
  }
}
