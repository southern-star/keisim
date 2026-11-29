// The town map of the in-browser KeiPilot (src/pilot.js), north up: the roads, the car, the route ahead and, with a
// destination, the planned way there (src/nav.js setGoal, src/navplan.js). A click on it sets the destination, a
// right click (or a long press) clears it. All coordinates are KeiSim's (x east, y north).

const SIZE = 220;                     // CSS px (the canvas is drawn at the device's pixel ratio)
const PAD = 8;
const REDRAW_MS = 150;

/** lanes: src/nav.js buildLanes; onPick([x, y]) on a click, onClear() on a right click. */
export function createNavMap(lanes, { onPick, onClear }) {
  const fig = document.createElement('figure');
  fig.id = 'pilot-map';
  fig.innerHTML = `<canvas></canvas><figcaption>地図をクリック: 目的地 · 右クリック: 消す</figcaption>`;
  const cv = fig.querySelector('canvas');
  const g = cv.getContext('2d');
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  cv.width = cv.height = Math.round(SIZE * dpr);
  cv.style.width = cv.style.height = `${SIZE}px`;

  // the town's extent -> canvas pixels (one scale for x and y, centred)
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  const conns = new Set();
  for (const L of lanes) {
    for (const [x, y] of L.pts) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
    for (const o of L.next) conns.add(o.conn);
  }
  const k = (SIZE - 2 * PAD) * dpr / Math.max(x1 - x0, y1 - y0, 1);
  const ox = (SIZE * dpr - k * (x1 - x0)) / 2, oy = (SIZE * dpr - k * (y1 - y0)) / 2;
  const px = ([x, y]) => [ox + (x - x0) * k, SIZE * dpr - (oy + (y - y0) * k)];
  const world = (u, v) => [x0 + (u * dpr - ox) / k, y0 + (SIZE * dpr - v * dpr - oy) / k];

  // the roads, drawn once
  const base = document.createElement('canvas');
  base.width = base.height = cv.width;
  const b = base.getContext('2d');
  b.lineCap = b.lineJoin = 'round';
  b.strokeStyle = 'rgba(210, 214, 235, 0.55)';
  b.lineWidth = Math.max(1, 1.6 * dpr);
  for (const pts of [...lanes.map((L) => L.pts), ...[...conns].map((c) => c.pts)]) {
    b.beginPath();
    pts.forEach((p, i) => { const [u, v] = px(p); if (i) b.lineTo(u, v); else b.moveTo(u, v); });
    b.stroke();
  }

  function polyline(pts, color, width, dash = null) {
    if (pts.length < 2) return;
    g.save();
    g.strokeStyle = color; g.lineWidth = width * dpr; g.lineCap = g.lineJoin = 'round';
    if (dash) g.setLineDash(dash.map((d) => d * dpr));
    g.beginPath();
    pts.forEach((p, i) => { const [u, v] = px(p); if (i) g.lineTo(u, v); else g.moveTo(u, v); });
    g.stroke();
    g.restore();
  }

  let last = -1e9;
  /** Redraw (at most every REDRAW_MS): car {x, y, yaw}; ahead: the route's points ahead of the car; goal: src/nav.js
   *  goalInfo() (or null). */
  function draw(car, ahead, goal, force = false) {
    const now = performance.now();
    if (!force && now - last < REDRAW_MS) return;
    last = now;
    g.clearRect(0, 0, cv.width, cv.height);
    g.fillStyle = 'rgba(20, 22, 34, 0.78)';
    g.fillRect(0, 0, cv.width, cv.height);
    g.drawImage(base, 0, 0);
    if (goal) polyline(goal.line, 'rgba(255, 201, 60, 0.9)', 2.5, [5, 4]);
    polyline(ahead, 'rgba(110, 200, 255, 0.95)', 3);
    if (goal) {                                             // a pin
      const [u, v] = px(goal.xy);
      g.fillStyle = '#ffc93c'; g.strokeStyle = '#1d2230'; g.lineWidth = 1.5 * dpr;
      g.beginPath(); g.arc(u, v - 9 * dpr, 5 * dpr, Math.PI * 0.85, Math.PI * 2.15); g.lineTo(u, v); g.closePath();
      g.fill(); g.stroke();
    }
    const [u, v] = px([car.x, car.y]), c = Math.cos(car.yaw), s = -Math.sin(car.yaw), r = 6 * dpr;
    g.fillStyle = '#ff4fd8'; g.strokeStyle = '#fff'; g.lineWidth = 1.5 * dpr;
    g.beginPath();
    g.moveTo(u + c * r, v + s * r);
    g.lineTo(u - c * r * 0.7 - s * r * 0.6, v - s * r * 0.7 + c * r * 0.6);
    g.lineTo(u - c * r * 0.7 + s * r * 0.6, v - s * r * 0.7 - c * r * 0.6);
    g.closePath(); g.fill(); g.stroke();
  }

  const at = (e) => {                                      // (CSS may show the canvas smaller: phones)
    const R = cv.getBoundingClientRect();
    return world((e.clientX - R.left) * SIZE / R.width, (e.clientY - R.top) * SIZE / R.height);
  };
  let press = null, pressed = false;                       // touch: a long press clears (and is not a click)
  cv.addEventListener('click', (e) => {
    e.preventDefault();
    if (pressed) { pressed = false; return; }
    onPick(at(e));
  });
  cv.addEventListener('contextmenu', (e) => { e.preventDefault(); if (!pressed) onClear(); });
  cv.addEventListener('touchstart', () => {
    pressed = false;
    press = setTimeout(() => { press = null; pressed = true; onClear(); }, 600);
  }, { passive: true });
  cv.addEventListener('touchend', () => { if (press) clearTimeout(press); press = null; });

  return { el: fig, draw, world, px };
}
