// KeiSim Next: KeiPilot drives a car with real springs and tyres through a physically lit forest, seen through real lenses.
//   ?place=nishioi (12.5 km of real streets of Tokyo instead of the forest)  ?place=bypass (a suburban bypass between rice fields)
//   ?place=irohazaka (the real いろは坂, both roads as one ring with 48 hairpin bends; ?from=up starts at the foot of the ascent)
//   ?lap=1 (in the streets of Tokyo: round one measured block)
//   ?view=chase  ?sky=dawn|morning|noon|dusk  ?road=dry|wet|rain  ?intro=0  ?traffic=0  ?scale=0.8  ?drive=manual  ?safety=0
import * as THREE from 'three';
import { loadTown } from '../../src/town.js';
import { LOOP, buildTown, guide, openTown } from './world/town/town.js';
import { START, Truck, buildBypass, kindOf, openBypass, turning } from './world/bypass/bypass.js';
import { buildPass, openPass } from './world/iroha/iroha.js';
import { TownMap } from './ui/map.js';
import { buildLanes, createNavigator } from '../../src/nav.js';
import { createTraffic } from '../../src/traffic.js';
import { Contact } from './physics/contact.js';
import { Road, Terrain } from './physics/road.js';
import { Vehicle } from './physics/vehicle.js';
import { clamp } from './physics/noise.js';
import { Stage } from './engine/stage.js';
import { sunAt } from './engine/atmosphere.js';
import { F } from './engine/core.js';
import { buildForest, groundTextures } from './world/forest.js';
import { buildSky } from './world/sky.js';
import { Car } from './world/car.js';
import { Air, Band, Others } from './world/extras.js';
import { Lens } from './camera/lens.js';
import { Director, ORDER, VIEWS } from './camera/director.js';
import { Pilot } from './pilot.js';
import { Sound } from './sound.js';
import { Hud } from './ui/hud.js';

const Q = new URLSearchParams(location.search), PLACE = ['nishioi', 'bypass', 'irohazaka'].includes(Q.get('place')) ? Q.get('place') : 'forest', OPEN = PLACE === 'bypass', PASS = PLACE === 'irohazaka', TOWN = OPEN || PLACE === 'nishioi', TEST = Q.has('test'), boot = document.getElementById('boot');
const say = (k, t) => { boot.querySelector('i').style.width = `${k * 100}%`; boot.querySelector('.what').textContent = t; };
const SKIES = { dawn: [8.2, 3.3, 0.0070], morning: [9.5, 3.0, 0.0054], noon: [12.2, 2.0, 0.0038], dusk: [15.3, 3.0, 0.0056] };
// clearer air and a higher sun between the houses than under the crowns
const SKIES_TOWN = { dawn: [6.7, 1.5, 0.0022], morning: [9.0, 0.75, 0.0011], noon: [11.9, 0.65, 0.0009], dusk: [16.6, 1.5, 0.0020] };
// the plain in June: very clear air, so that the mountains stand behind it; low mist over the water at dawn. [.., height of the mist]
const SKIES_OPEN = { dawn: [5.0, 1.2, 0.0024, 7], morning: [9.0, 0.7, 0.00012, 60], noon: [11.9, 0.6, 0.0001, 60], dusk: [18.35, 1.3, 0.00022, 60] };
// late October in the mountains: dry, clear air with a little haze down the valley
const SKIES_PASS = { dawn: [6.6, 1.3, 0.00050, 90], morning: [9.4, 0.8, 0.00022, 160], noon: [11.6, 0.7, 0.00016, 160], dusk: [15.9, 1.4, 0.00042, 120] };
const ROADS = { dry: { wet: 0, rain: 0, overcast: 0, drops: 0 }, wet: { wet: 0.72, rain: 0, overcast: 0.12, drops: 0 }, rain: { wet: 1, rain: 1, overcast: 0.86, drops: 0.55 } };

async function main() {
  if (PLACE !== 'forest') document.title = `KeiSim Next — ${PASS ? 'いろは坂' : OPEN ? '郊外バイパス' : '西大井'}の自動運転`;
  say(0.02, '道を読み込み中'); const S0 = TOWN ? await (OPEN ? openBypass : openTown)(buildLanes) : null, P0 = PASS ? await openPass() : null, T = S0 ? S0.T : P0 ? P0.T : await loadTown('../towns/town_scenic_forest_v1.json'), org = T.origin;
  const road = S0 ? S0.streets : P0 ? P0.road : new Road(T), terrain = S0 ? road : P0 ? P0.land : new Terrain(road), stage = new Stage(document.getElementById('view')); let scale = Number(Q.get('scale')) || 1;
  const size = () => { const w = TEST ? Number(Q.get('w') || 1280) : innerWidth * devicePixelRatio, h = TEST ? Number(Q.get('h') || 720) : innerHeight * devicePixelRatio, k = TEST ? 1 : Math.min(1, Math.sqrt(1920 * 1080 / (w * h))) * scale; stage.setSize(Math.max(320, Math.round(w * k / 2) * 2), Math.max(180, Math.round(h * k / 2) * 2)); }; size(); addEventListener('resize', size);
  const state = { sky: SKIES[Q.get('sky')] ? Q.get('sky') : 'morning', road: ROADS[Q.get('road')] ? Q.get('road') : 'dry' }, lens = new Lens();
  const light = () => { const [h, haze, fog, deep = 60] = (OPEN ? SKIES_OPEN : PASS ? SKIES_PASS : TOWN ? SKIES_TOWN : SKIES)[state.sky], r = ROADS[state.road]; stage.setLight({ sun: sunAt(Number(Q.get('t')) || h, ...(OPEN ? [155, 36.4] : PASS ? [298, 36.7] : TOWN ? [285, 35.6] : [340])), haze: haze + r.overcast * 2, overcast: r.overcast }); stage.fog.density = fog * (1 + 0.5 * r.rain); if ((OPEN || PASS) && r.rain) stage.fog.density = OPEN ? 0.0016 : 0.0035; stage.fog.height = TOWN || PASS ? deep : 22; if (TOWN) F.uShade.value.set(0.20, 0.19, 0.175); if (PASS) F.uShade.value.set(0.17, 0.135, 0.075); stage.fog.base = stage.fog.density; road.wet = r.wet; F.uWet.value = r.wet; F.uRain.value = r.rain; F.uWind.value.set(0.8, 0.6, 0.55 + 0.5 * r.rain); lens.drops = r.drops; stage.post.reset = true; };
  if (TOWN) for (const k in VIEWS) { const l = VIEWS[k].lens; l.look *= OPEN ? 0.3 : 0.42; l.comp = (l.comp || 0) + (OPEN ? 0.8 : 0.45); }      // open daylight: a plainer, lighter print than in the forest
  if (PASS) for (const k in VIEWS) { const l = VIEWS[k].lens; l.look *= 0.7; l.comp = (l.comp || 0) + 0.2; }
  light(); say(0.04, '路面と樹皮を生成中'); await new Promise((r) => setTimeout(r)); const tex = groundTextures(stage.baker); buildSky(stage.world);
  const forest = await (OPEN ? buildBypass : PASS ? buildPass : S0 ? buildTown : buildForest)({ world: stage.world, road, terrain, streets: road, open: S0, renderer: stage.r, data: T.data, baker: stage.baker, textures: tex, progress: (k, t) => say(0.05 + k * 0.6, `${t}を生成中`) }); stage.ssr = forest.U;
  say(0.66, '車を組み立て中'); await new Promise((r) => setTimeout(r)); const car = new Car(stage.world, { paint: Q.get('paint') || 'red' }), V = new Vehicle(road, terrain), band = new Band(stage.world, road, org), air = new Air(stage.world), others = Q.get('traffic') !== '0' && OPEN ? new Others(stage.world, road, org, 6, { extra: [[0.62, 0.62, 0.60], [0.03, 0.10, 0.30]].map((c) => new Truck(stage.world, forest.moving, c)), kindOf }) : new Others(stage.world, road, org, Q.get('traffic') === '0' ? 0 : 4);
  const lanes = S0 ? S0.lanes : buildLanes(T.data), own = PASS ? P0.keepLeft(buildLanes, lanes) : lanes, nav0 = OPEN ? turning(() => createNavigator(T.data, lanes), lanes) : createNavigator(T.data, own), nav = PLACE === 'nishioi' && Q.get('lap') ? guide(nav0, LOOP.map((i) => lanes[i])) : nav0, laneAt = (i) => own[i], traffic = Q.get('traffic') === '0' ? null : createTraffic(T.data, lanes, { count: Number(Q.get('cars')) || (OPEN ? 80 : S0 ? 46 : PASS ? 72 : 7), seed: 3 }), SEE = OPEN ? 760 : 260, FIRST = OPEN ? START : LOOP[0];
  if (PASS) VIEWS.drone.lens.f = 20; const pilot = new Pilot({ stage, T, road, vehicle: V, nav, hide: [car.root, band.mesh, air.motes, air.leaves, air.rain, air.spray], params: Q }), dir = new Director({ road, terrain, trees: forest.trees, bushes: forest.bushes, org, lens }), sound = new Sound(); if (PASS) { dir.far = 16000; pilot.winds = true; }
  let time = 0, prev = 0, laneI = Q.get('lane') && !PASS ? Number(Q.get('lane')) : S0 ? FIRST : PASS ? 0 : 1, fade = 1, leaving = false, dev = 0, manual = Q.get('drive') === 'manual', panic = 0, trafT = 0, rows = [], stillT = 0, restarts = 0, hurt = 0; const touch = new Contact(S0 ? { streets: road, layout: forest.layout } : null, PASS ? road : null); const keys = new Set(), man = { steer: 0, accel: 0 }, camPrev = new THREE.Vector3(), camVel = new THREE.Vector3();

  if (TOWN) { air.leaves.geometry.instanceCount = 5; air.motes.geometry.instanceCount = 260; }
  if (TOWN) { pilot.soft = -5; pilot.signals = forest.signals; }      // with the guard off: there are stop lines to hold here
  function place(i, s0) { laneI = i; const p = nav.reset(laneAt(i), s0); if (S0) { road.route.begin(nav, laneAt(i)); forest.focus(p.x - org[0], org[1] - p.y); } V.reset(p, 0); car.fromVehicle(V, org); car.cut(); pilot.reset(); if (traffic) { traffic.reset({ ...p, v: 0 }); rows = traffic.drawList(p.x, p.y, SEE); } stage.cut = true; stage.post.reset = true; dir.hard = true; dir.next = 0; dir.hold = 0; if (!dir.intro) dir.view = null; /* every view starts anew at the car */ stillT = 0; leaving = false; panic = 0; hurt = 0; man.steer = 0; }
  /** The lane that goes the car's way at plan point (x, y): {lane, s} or null. */
  const laneNear = (x, y, yaw, max) => { for (const q of nav.planner.snap([x, y], max, max)) { const L = q.lane, i = Math.max(1, L.cum.findIndex((c) => c >= q.s)), a = L.pts[i - 1], b = L.pts[i], d = Math.atan2(b[1] - a[1], b[0] - a[0]) - yaw; if (Math.cos(d) > 0.7) return q; } return null; };
  /** Where to start again: the other direction of the forest road; on the pass and in town a little further along the way. */
  const home = () => { if (PASS) { const s = step.home ? begin : V.wheels[0].g.s + 30; step.home = false; return P0.spot(s); } if (!S0) return [1 - laneI, 22]; if (!step.home) for (let m = hurt > 0 ? 24 : 5; m < 90; m += 9) { const p = road.at(road.route.s + m), q = laneNear(p.x, p.y, p.th, 3); if (q && q.lane.len > 20 && q.s < q.lane.len - 11) return [q.lane.id, Math.max(3, q.s)]; } step.home = false; return [FIRST, 30]; };
  /** Off the planned way but on a street (another turn was taken, or the driver chose one): the way goes on from here. */
  const reroute = () => { const e = V.car, q = laneNear(e.x, e.y, e.yaw, 2.6); if (!q || q.s > q.lane.len - 2) return false; nav.reset(q.lane, q.s); road.route.begin(nav, q.lane); hud.say('ルートを引き直しました', 2); return true; };
  const ctx = () => { const g = V.wheels[0].g, p = road.at(g.s), k = S0 || PASS || laneI === 0 ? 1 : -1; return { p: car.body.position.clone(), q: car.body.quaternion.clone(), vel: new THREE.Vector3(V.v[0], V.v[2], -V.v[1]), fwd: new THREE.Vector3(1, 0, 0).applyQuaternion(car.body.quaternion), v: Math.max(0, V.speed), accF: V.accF, s: g.s, dir: k, steer: V.steer, kappa: p.kappa * k }; };

  /** Advance the world by dt. */
  function step(dt) {
    if (S0) { forest.signals.update(time); if (!forest.ready(90)) { fade = Math.max(0, fade - dt / 0.5); if (fade <= 0 || forest.wait) { forest.wait = true; return; } } else forest.wait = false; }      // the street is not built yet: dark, and time stands still
    time += dt; const c = V.car; let cmd;
    if (manual) { const L = keys.has('ArrowLeft') || keys.has('KeyA'), R = keys.has('ArrowRight') || keys.has('KeyD'), U = keys.has('ArrowUp') || keys.has('KeyW'), D = keys.has('ArrowDown') || keys.has('KeyS') || keys.has('Space'), lim = 0.55 / (1 + (c.v / 9) ** 1.6), goal = ((L ? 1 : 0) - (R ? 1 : 0)) * lim; man.steer += clamp(goal - man.steer, -dt * (goal ? 0.55 : 1.1), dt * (goal ? 0.55 : 1.1)); man.accel = D ? (keys.has('Space') ? -10 : -5) : U ? 3.2 : -0.35; cmd = { steer: man.steer, accel: man.accel, hold: !U && c.v < 0.2, hard: keys.has('Space') }; pilot.control(dt); }
    else cmd = pilot.control(dt);
    if (hurt > 0) { hurt += dt; cmd = { ...cmd, accel: -6, hard: true, hold: true }; if (hurt > 2.6) leaving = true; }
    if (panic > 0) { panic -= dt; cmd = { ...cmd, accel: -10.5, hard: true, hold: true }; } if (dir.intro) cmd = { ...cmd, accel: -2, hold: true };
    V.step(dt, cmd); trafT += dt; while (traffic && trafT >= 0.05) { trafT -= 0.05; const e = V.car; traffic.step(0.05, time, e, { s: nav.s, decision: PASS ? P0.same(nav.nextDecision()) : nav.nextDecision() }); rows = traffic.drawList(e.x, e.y, SEE); }
    const e = V.car; { const o = touch.find(e, rows); if (o) { if (!hurt && e.v > 0.4) { touch.log.push({ kind: o.kind, s: Math.round(road.project(e.x, e.y)[0]), v: +(e.v * 3.6).toFixed(0), t: +time.toFixed(1) }); hud.say(`${o.kind === 'car' ? '他車' : PASS ? 'ガードレールや擁壁' : '塀や建物'}に接触しました（${Math.round(e.v * 3.6)} km/h）${manual ? '' : '。少し先から再開します'}`, 4); if (!manual) hurt = 1e-3; } touch.push(V, o); } } dev = nav.track(e.x, e.y, e.v); if (S0) { road.route.follow(e.x, e.y); if (dev > 2.9 && time - (step.asked || 0) > 0.7) { step.asked = time; if (reroute()) dev = 0; } } stillT = e.v < 0.1 && !dir.intro ? stillT + dt : 0; if (S0) arrive(dt); if (PASS) letter(V.wheels[0].g.s); else if (!S0 && nav.s > lanes[laneI].len - 62) leaving = true; if (dev > 6 && !manual || stillT > (S0 && forest.signals.ahead(e.x, e.y, e.yaw) ? 150 : 45) && !manual || dev > 40) { leaving = true; if (!step.out) { step.out = true; restarts++; } }
    fade = clamp(fade + (leaving ? -dt / 0.9 : dt / 1.2), 0, 1); if (leaving && fade <= 0) { step.out = false; place(...home()); }
  }
  /** On the pass: the bend that begins here, by its letter, or the tunnel. */
  function letter(s) { const b = T.data.iroha.curves.find((c) => s > c.s0 - 14 && s < c.s1) || T.data.iroha.spans.find((c) => c.name && s > c.s0 - 14 && s < c.s1); if (b && b !== letter.b && !dir.intro) hud.say(b.kana ? `第${b.n}カーブ「${b.kana}」 標高 ${Math.round(b.z)} m` : `${b.name}（${Math.round(b.s1 - b.s0)} m）`, 2.6); letter.b = b; }
  /** At the place asked for: stand a while, then drive on. */
  function arrive(dt) { const g = nav.goalInfo(); pilot.goal = !g || g.left === null ? Infinity : g.reached ? 0 : Math.max(0, g.left); arrive.t = g && g.reached ? (arrive.t || 0) + dt : 0; if (arrive.t) stillT = 0; if (arrive.t > 7) { nav.clearGoal(); road.route.stale = true; arrive.t = 0; hud.say(OPEN ? 'このまま走り続けます' : '町の中を走り続けます'); } }
  function draw(dt) {
    if (!dt) dt = 1e-4; car.fromVehicle(V, org); { const R = rowsNow(); others.update(R, V.car, dt, stage.cut); if (forest.traffic) forest.traffic(R, others.slot); } const brake = V.press > 0.025 ? 1 : 0; car.lights({ brake, on: 1 }); band.update(manual || dir.intro ? null : pilot.plan && pilot.plan.path, V.car, pilot.held, dt);
    if (map && ++map.n % 9 === 0) map.draw(V.car, nav.slice(nav.s, nav.s + 240), nav.goalInfo()); lamps(); const c = ctx(), asp = stage.post.w / stage.post.h, cam = dir.update(dt, c, asp); if (dir.wasCut) { stage.cut = true; stage.post.reset = true; } camVel.copy(cam.position).sub(camPrev).divideScalar(dt); if (dir.wasCut || camVel.length() > 60) camVel.copy(c.vel); camPrev.copy(cam.position); air.update(dt, V, car, camVel, lens);
    stage.fog.floor = c.p.y - 5; if (PASS) cave(cam.position, c); forest.update(cam.position, c.p, stage.cut); if (stage.cut) car.cut(); stage.prepare(cam, c.p, { time, prev, hide: [car.root, band.mesh, air.motes, air.rain, air.spray, air.leaves], cut: stage.cut }); stage.cut = false; prev = time; if (!(dir.intro && dir.intro.t < dir.intro.sec - 1)) pilot.capture(time, car.body, TEST && KS.sync);
    lens.drops = ROADS[state.road].drops * (dir.view === 'driver' || dir.view === 'dash' ? -1 : dir.view === 'drone' ? 0.5 : 1); lens.look *= 1 - 0.75 * ROADS[state.road].overcast; lens.fade = fade * (dir.intro ? clamp(dir.intro.t / 1.2, 0, 1) : 1); stage.world.scene.updateMatrixWorld(); { const k = lens.look; stage.render(cam, lens.frame(dir.vel), dt); lens.look = k / (1 - 0.75 * ROADS[state.road].overcast); } car.roll(); others.roll(); sound.update(V, cam.position.distanceTo(c.p), dir.view === 'driver' || dir.view === 'dash');
  }
  /** In a tunnel: no mist and no rain. */
  function cave(eye, c) { const s = eye.distanceTo(c.p) < 40 ? road.project(eye.x + org[0], org[1] - eye.z, c.s, [0, 0])[0] : null, k = s === null ? 0 : clamp((road.inside(s) + 6) / 16, 0, 1); cave.k = k; stage.fog.density = stage.fog.base * (1 - 0.985 * k); if (k >= 0.5) air.rain.visible = false; air.leaves.visible = k < 0.5; }
  // the traffic runs at 20 Hz: draw it where it is between two of its steps
  const last = new Map(); function rowsNow() { return rows.map((r) => { const o = last.get(r[0]); if (!o || o.r !== r) last.set(r[0], { r, a: o ? o.r : r }); const { a } = last.get(r[0]), k = clamp(trafT / 0.05, 0, 1), dy = Math.atan2(Math.sin(r[3] - a[3]), Math.cos(r[3] - a[3])); if (Math.hypot(r[1] - a[1], r[2] - a[2]) > 3) return r; const q = r.slice(); q[1] = a[1] + (r[1] - a[1]) * k; q[2] = a[2] + (r[2] - a[2]) * k; q[3] = a[3] + dy * k; return q; }); }
  function lamps() { let n = 0; const dusk = F.uSunE.value.y < 34 || state.road === 'rain' || (PASS && road.inside(V.wheels[0].g.s) > -40), add = (body, C, k) => { for (const z of [-0.62, 0.62]) { if (n >= 6) return; const p = new THREE.Vector3(C.xf - 0.12, 0.68, z).applyQuaternion(body.quaternion).add(body.position), d = new THREE.Vector3(1, -0.012, z * 0.02).normalize().applyQuaternion(body.quaternion); F.uLampP.value[n].set(p.x, p.y, p.z, 90); F.uLampD.value[n].set(d.x, d.y, d.z, 0); F.uLampC.value[n].set(1, 0.95, 0.86).multiplyScalar(k); n++; } }; if (dusk) { add(car.body, car.C, 26); for (const o of others.lamps()) add(o.body, o.C, 20); } F.uLampN.value = n; }

  // ---------------------------------------------------------------- controls
  const api = {
    view(m) { if (dir.intro) { dir.intro = null; dir.scale = 0; } dir.setMode(m); hud.mark(m); }, drive(k) { manual = k === 'manual'; man.steer = V.steer; hud.setDrive(k); hud.say(manual ? '手動運転に切り替えました' : 'KeiPilotに運転を戻しました'); }, sky(k) { state.sky = k; light(); }, weather(k) { state.road = k; light(); }, band(on) { band.on = on; }, guard(on) { pilot.setGuard(on); hud.setGuard(on ? 'on' : 'off'); hud.say(on ? '安全層をオンにしました' : '安全層をオフにしました。緩やかに減速します'); }, guard0: pilot.guard ? 'on' : 'off', classic: `../index.html?pilot=mc&town=${{ nishioi: 'osm_nishioi', bypass: 'bypass_v1' }[PLACE] || 'scenic_forest_v1'}`, place0: PLACE, place(k) { const u = new URL(location.href); if (k === 'forest') u.searchParams.delete('place'); else u.searchParams.set('place', k); for (const q of ['lane', 'view', 'lap']) u.searchParams.delete(q); location.href = u; }, credit: PASS ? 'いろは坂（栃木県日光市） 地図データ <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">© OpenStreetMap contributors</a> ／ 標高 <a href="https://maps.gsi.go.jp/development/ichiran.html" target="_blank" rel="noopener">国土地理院 標高タイル（基盤地図情報数値標高モデル）</a>を加工' : OPEN ? '架空の道です（地名・店名も架空）' : TOWN ? '西大井・二葉（東京都品川区） 地図データ <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">© OpenStreetMap contributors</a>' : '', sound(on) { sound.set(on); }, band0: Q.get('band') === '0' ? 'off' : 'on',
    brake() { panic = 2.6; hud.say('急ブレーキ'); }, restart() { leaving = true; if (S0 || PASS) { step.home = true; nav.clearGoal(); } }, from0: Q.get('from') === 'up' ? 'up' : 'down', from(k) { begin = P0.START[k]; leaving = true; step.home = true; },
    goal(xy) { const q = nav.setGoal(xy, () => hud.say('目的地に着きました', 5), { stop: true, onOvershoot: () => { hud.say('目的地を通り過ぎました'); road.route.stale = true; } }); road.route.stale = true; hud.say(q ? '行き先へ向かいます' : 'そこへ行ける道がありません'); return q; }, noGoal() { if (nav.goalInfo()) { nav.clearGoal(); road.route.stale = true; hud.say('行き先を取り消しました'); } },
  }; if (api.band0 === 'off') band.on = false; const hud = new Hud(document.getElementById('ui'), api); hud.mark('auto'); hud.setSky(state.sky); hud.setRoad(state.road); hud.setDrive(manual ? 'manual' : 'pilot');
  const map = S0 ? Object.assign(new TownMap(document.getElementById('ui'), T.data.roads, { pick: api.goal, clear: api.noGoal }), { n: 0 }) : null;
  addEventListener('keydown', (e) => { if (e.metaKey || e.ctrlKey || e.altKey) return; const drive = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space'].includes(e.code); if (e.code === 'Space' && e.target.tagName === 'BUTTON') return; if (drive) { keys.add(e.code); if (!manual) api.drive('manual'); e.preventDefault(); } const n = Number(e.key); if (n >= 1 && n <= ORDER.length) api.view(ORDER[n - 1]); if (e.code === 'KeyP') api.drive('pilot'); if (e.code === 'KeyH') document.getElementById('ui').classList.toggle('off'); if (e.code === 'KeyB') api.brake(); if (e.code === 'KeyG') api.guard(!pilot.guard); }); addEventListener('keyup', (e) => keys.delete(e.code)); addEventListener('blur', () => keys.clear());
  const cv = document.getElementById('view'); let drag = null; cv.addEventListener('pointerdown', (e) => { if (dir.intro) { dir.intro = null; dir.scale = 0; dir.view = null; dir.next = 0; return; } drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); }); cv.addEventListener('pointerup', () => { drag = null; }); cv.addEventListener('pointermove', (e) => { if (!drag) return; const dx = e.clientX - drag[0], dy = e.clientY - drag[1]; if (dir.view !== 'orbit' && Math.hypot(dx, dy) < 6) return; if (dir.view !== 'orbit') { const p = dir.cam.position.clone().sub(car.body.position).applyQuaternion(car.body.quaternion.clone().invert()); dir.orbit = { yaw: Math.atan2(p.z, p.x), pitch: clamp(Math.asin(p.y / p.length()), 0.02, 1.4), dist: clamp(p.length(), 3, 14) }; api.view('orbit'); } dir.orbit.yaw += dx * 0.005; dir.orbit.pitch = clamp(dir.orbit.pitch + dy * 0.004, -0.02, 1.45); drag = [e.clientX, e.clientY]; });
  cv.addEventListener('wheel', (e) => { e.preventDefault(); const k = Math.exp(e.deltaY * 0.001); if (dir.view === 'orbit') dir.orbit.dist = clamp(dir.orbit.dist * k, 0.9, 40); else dir.zoom = clamp(dir.zoom / k, 0.6, 3); }, { passive: false });

  // ---------------------------------------------------------------- start
  let begin = PASS ? Number(Q.get('s')) || P0.START[Q.get('from')] || P0.START.down : 0;
  place(...(PASS ? P0.spot(begin) : [laneI, S0 ? Number(Q.get('s')) || 30 : 22])); if (S0) { say(0.68, OPEN ? '店と田んぼを組み立て中' : '家並みを組み立て中'); await forest.settle(); } const view = Q.get('view'); if (view && VIEWS[view]) { dir.setMode(view); hud.mark(view); }
  const loadPilot = () => pilot.load((k) => { say(0.7 + 0.25 * k, 'KeiPilotを読み込み中'); }).then(() => say(1, '出発')); const st = { V, pilot, dir, lens, get manual() { return manual; }, get dev() { return dev; }, fps: 0 };
  const KS = window.KS = { stage, F, THREE, road, terrain, forest, cam: dir.cam, lens, T, car, V, pilot, dir, nav, touch, others, traffic, air, band, hud, api, step, draw, place, state, light, sync: false, get time() { return time; }, get dev() { return dev; }, get restarts() { return restarts; }, get fade() { return fade; }, set fade(x) { fade = x; },
    /** test: put the car at s on the lane it is on (dir -1 / 1; on the pass: s along the ring), standing or rolling at v */
    park(s, d = -1, v = 0) { if (S0) place(laneI, s); else if (PASS) place(...P0.spot(s)); else place(d > 0 ? 0 : 1, d > 0 ? s : road.len - s); if (v) { V.reset({ ...V.car }, v); } car.fromVehicle(V, org); car.cut(); fade = 1; },
    /** eye and target in the car's axes (forward, up, right) */
    carLook(eye, to, o = {}) { const at = (a) => new THREE.Vector3(...a).applyQuaternion(car.body.quaternion).add(car.body.position), e = at(eye), q = at(to); KS.still(e, q, o); },
    look(eye, to, o = {}) { const at = ([s, d, h]) => dir.at(s, d, h); KS.still(at(eye), at(to), o); },
    still(e, q, o) { lens.set({ ...VIEWS.orbit.lens, ...o }); const cam = dir.cam; cam.position.copy(e); cam.up.set(0, 1, 0); cam.lookAt(q); cam.near = o.near || 0.05; cam.far = dir.far; cam.aspect = stage.post.w / stage.post.h; cam.fov = lens.fov(cam.aspect); cam.updateProjectionMatrix(); lens.focusOn(o.focus || e.distanceTo(q), 0, true); stage.cut = true; stage.post.reset = true; },
    intro() { dir.startIntro(ctx()); },
    /** draw n frames of a frozen scene from the camera set by carLook / look */
    frame(n = 1) { const cam = dir.cam, p = car.body.position; for (let i = 0; i < n; i++) { prev = time; time += 1 / 60; stage.fog.floor = p.y - 5; lamps(); forest.update(cam.position, p, stage.cut); air.update(1 / 60, V, car, new THREE.Vector3(), lens); if (PASS) cave(cam.position, ctx()); stage.prepare(cam, p, { time, prev, cut: stage.cut, hide: [car.root] }); stage.cut = false; lens.fade = 1; stage.render(cam, lens.frame(), 1 / 60); } stage.r.getContext().finish(); },
    /** run sec seconds of the closed loop in fixed steps, every model call awaited; each(t) may return true to stop */
    async run(sec, { fps = 30, each = null, pictures = true } = {}) { KS.sync = true; const n = Math.round(sec * fps); for (let i = 0; i < n; i++) { if (S0 && !forest.ready(110)) await forest.settle(); step(1 / fps); if (pictures || !pilot.lastT || time - pilot.lastT > 0.099) { draw(1 / fps); if (pilot.done) await pilot.done; } if (each && each(time)) break; } hud.acc = 1; hud.draw(st, 1); KS.sync = false; } };
  if (TEST && Q.get('pilot') !== '1') { boot.remove(); KS.ready = true; return; }
  await loadPilot(); KS.ready = true; if (TEST) { boot.remove(); return; }
  if (Q.get('intro') !== '0' && !view && !matchMedia('(prefers-reduced-motion: reduce)').matches) dir.startIntro(ctx()); else boot.style.opacity = 0;
  let lastT = performance.now(), slow = 0, fast = 0, avg = 16.7, lag = 0, ceil = 1, tried = false; const dts = [];
  function loop(now) {
    requestAnimationFrame(loop); const real = Math.min(0.1, Math.max(0.001, (now - lastT) / 1000)); lastT = now; if (document.hidden) return; dts.push(real); if (dts.length > 4) dts.shift(); const dt = Math.min(0.05, dts.reduce((a, b) => a + b, 0) / dts.length), early = dir.intro && dir.intro.t < dir.intro.sec - 1, w = early ? dt : pilot.pace(time, dt); step(w); draw(w); avg += (real * 1000 - avg) * 0.05; st.fps = 1000 / avg; KS.fps = st.fps; KS.scale = scale; hud.draw(st, dt);
    // keep the frame rate: trade resolution
    if (real > 0.09 || dir.intro || (pilot.nInfer || 0) < 15) { lag = 20; avg = Math.min(avg, 18); slow = 0; } else if (!Q.get('scale') && time > 3) { lag += ((pilot.inferMs || 0) - lag) * 0.03; if (avg > 19.5 || lag > 75) { slow++; fast = 0; } else { slow = 0; fast++; } if (slow > 45 && scale > 0.55) { scale *= 0.9; slow = 0; avg = 16.7; lag = 0; ceil = Math.min(ceil, tried ? scale : 1); tried = false; size(); }
      else if (fast > 220 && lag < 36 && scale < ceil * 0.98) { scale = Math.min(ceil, scale * 1.1); fast = 0; tried = true; size(); } }
  }
  requestAnimationFrame(loop); setTimeout(() => { boot.style.opacity = 0; setTimeout(() => boot.remove(), 1300); }, 300);
}
main().catch((e) => { console.error(String(e.stack || e)); boot.classList.add('err'); boot.querySelector('.what').textContent = `起動できませんでした。${/models\//.test(e.message) ? 'web/models/keipilot_mc.onnx がありません。READMEの手順で取得してください。' : e.message}`; });
