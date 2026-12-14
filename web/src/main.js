// KeiView bootstrap — a KeiSim town rendered with Sakuragaoka Station's cel-shading pipeline.
// Adapted from Sakuragaoka Station src/main.js (MIT, see vendor/sakuragaoka/LICENSE): renderer,
// sky, context, module build, batching, main loop, HUD and the headless-screenshot hooks.
import * as THREE from 'three';
import * as L from '../vendor/sakuragaoka/world/layout.js';
import { createContext } from '../vendor/sakuragaoka/core/ctx.js';
import { createRenderPipeline } from '../vendor/sakuragaoka/core/renderer.js';
import { createSky } from '../vendor/sakuragaoka/core/sky.js';
import { Player } from '../vendor/sakuragaoka/core/player.js';
import { batchStatic } from '../vendor/sakuragaoka/core/batch2.js';
import { HILLS_MODULES, NEON_MODULES, NEON_TOWN, loadTown } from './town.js';
import { installEgo, tagSemantics } from './ego.js';

export const MODULES = ['ground', 'roads', 'houses', 'trees', 'signals', 'poles', 'guardrails'];

const params = new URLSearchParams(location.search);
const SHOT = params.has('shot');
const ONLY = params.get('only') ? params.get('only').split(',').map(s => s.trim()).filter(Boolean) : null;
const SEED = params.get('town') || '1000';
const NEON = SEED === 'neon';
const isHills = (town) => town === 'hills' || town === 'hills2';
const HILLS = isHills(SEED);
const EGO = params.has('ego');                    // KeiSim ego-camera mode (src/ego.js)
// road surface detailing (src/world/roaddeco.js): opt-in, the default "plain" is the look the KeiView-trained models know
// (?roads=pave: only the kind of pavement of each road, src/world/pavement.js, without the signs and markings)
const ROADS = ['detail', 'pave'].includes(params.get('roads')) ? params.get('roads') : 'plain';
// wet roads after the rain (src/world/wetroad.js): opt-in with ?wet=1, works with either road look
const WET = NEON ? params.get('wet') !== '0' : params.get('wet') === '1';
if (HILLS && !EGO) params.set('pilot', 'mc');   // old links can still carry ?pilot=1
const PILOT = params.has('pilot');                // KeiPilot drives in the browser (src/pilot.js)
const PILOT_MC = params.get('pilot') === 'mc';     // ... with the multi-camera model (two cameras, src/rig.js)
const GALLERY = params.get('gallery');            // ?gallery=cars|people: models on a flat ground (src/gallery.js)
if (PILOT) {                                      // the intro board describes the driving demo, not the walk
  document.body.classList.add('pilot-mode');
  document.title = PILOT_MC ? 'KeiPilot Mc — マルチカメラで自動運転' : 'KeiPilot — ブラウザで自動運転';
  const set = (sel, html) => { const e = document.querySelector(sel); if (e) e.innerHTML = html; };
  set('#intro .kana', PILOT_MC ? 'KeiPilot Mc · マルチカメラで自動運転' : 'KeiPilot · ブラウザで自動運転');
  set('#intro .no', 'KeiSim<br>town');
  set('#townsum', `${PILOT_MC
    ? `<p>前向きのカメラ 2 台（180° の広角と 50° の望遠）の画像と自車の速度を見て運転する E2E モデル <b>KeiPilot Mc</b> が、
    ブラウザの中で KeiSim の街を走ります。広角は止まれの線から左右の優先道路を、望遠は遠くの信号と車を見ます。
    画面はカメラ 1 枚の版（<code>?pilot=1</code>）と同じ 100° の車載カメラで、右下にモデルが見ている 2 台の画像が出ます。</p>`
    : `<p>カメラ画像 1 枚と自車の速度だけを見て運転する E2E モデル <b>KeiPilot</b> が、ブラウザの中で KeiSim の街を走ります。
    信号を読み、前の車について走り、ナビの指示どおりに交差点を曲がります。</p>`}
    <ul><li>推論は onnxruntime-web（WebGPU、なければ WASM）。運転モデル（30 MB）を読み込みます。${PILOT_MC
      ? 'カメラ 1 枚の版より推論は約 2 倍、モデル用の描画は約 3 倍の重さです。' : ''}</li>
    <li>← ↑ → 次の交差点で曲がる方向　Space 一時停止　R 最初から　T 周りの車（画面のボタンでも操作できます）</li>
    <li>${params.get('overlay') === 'line' ? 'ピンクはモデルが描いた走行経路、水色はナビのルート。'
      : '水色の帯はモデルの計画です（幅は車幅の 1.85 m、長さは 3 秒で進む距離。安全層が速度を抑えているあいだは赤）。緑の線はナビのルート。'}右下はモデルへの入力画像と、モデルの領域分割です。</li>
    <li>周りの車は「周りの車」ボタン、T キー、<code>?traffic=0</code> で消せます（描画が重いとき。選んだ設定はこのブラウザに残ります）。</li>
    <li>右上の「路面」で、路上駐車（<code>?parked=4</code>）と自転車（<code>?bikes=8</code>）を選べます。
    周りの車は、駐車車両は対向車が来ないときに中央線を越えて、自転車は右へ寄って追い越します。
    モデルは路上駐車をまだ学習していないので、駐車車両の後ろで止まって待つことがあります。</li>
    <li>町は右上のメニューで選べます。town 1015 と 1018 は日本でふつうの二段階の信号で、右折は交差点の中で対向車の切れ目を待ちます。
    「札幌」と「西大井」は OpenStreetMap から作った実在の町です。札幌（東区の 1 km 角）はほとんどの交差点に信号がなく、細い道の車が優先道路に譲ります。
    西大井（品川区）は一方通行と止まれの多い東京の住宅地で、モデルは東京のデータなしで走ります（ゼロショット）。
    town 2000 と 2002 は片側2車線の幹線道路と、交差点の手前で分かれる左折のランプがある郊外の町です。
    「カーブ」と「弱点のカーブ」は、交差点のない 1 本道の試験コースです（白線とガードレールの有無を変えたもの。KeiSim の <code>keisim/curve_course.py</code>）。</li></ul>`);
  set('#loadlabel', '読み込み中…');
}
const TDIR = (params.get('tdir') || 'towns').replace(/[^\w.-]/g, '');
const TOWN_LABELS = { neon: '宵街', hills: 'KeiView Hills', hills2: 'KeiView Hills 2', osm_sapporo: '札幌', osm_nishioi: '西大井' };
const $ = (id) => document.getElementById(id);

const isTouch = matchMedia('(pointer: coarse)').matches;
const QUALITY = {
  high: { name: 'high', pixelRatio: Math.min(devicePixelRatio, 1.5), msaa: 4, shadowMap: 4096, shadowSize: 75, petals: 1.0 },
  medium: { name: 'medium', pixelRatio: Math.min(devicePixelRatio, 1.0), msaa: 4, shadowMap: 2048, shadowSize: 60, petals: 0.6 },
  low: { name: 'low', pixelRatio: Math.min(devicePixelRatio, 0.75), msaa: 0, shadowMap: 2048, shadowSize: 45, petals: 0.35 },
};
if (NEON && !PILOT && !EGO) {
  QUALITY.ultra = { ...QUALITY.high, name:'ultra', pixelRatio:Math.max(1.5,Math.min(devicePixelRatio,2)) };
}
let qName = params.get('q') || (PILOT ? 'medium' : null) || (() => { try { return localStorage.getItem('keiview.q'); } catch (e) { return null; } })() || (isTouch ? 'medium' : 'high');
if (!Object.hasOwn(QUALITY, qName)) qName = 'high';
const quality = { ...QUALITY[qName] };
if (SHOT) quality.pixelRatio = 1;

// ------------------------------------------------------------------ renderer & scene
const canvas = $('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance', stencil: false, preserveDrawingBuffer: SHOT });
renderer.setPixelRatio(1);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;
renderer.info.autoReset = false;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(58, innerWidth / innerHeight, 0.1, 2500);
const sunDir = new THREE.Vector3(...(HILLS ? [-.67, .86, .57] : L.SUN_DIR)).normalize();
const sky = createSky(scene, sunDir, quality);
const pipeline = createRenderPipeline(renderer, quality);
const audio = { start() {}, update() {}, loop: () => ({ setVolume() {}, setParam() {}, setPosition() {}, stop() {} }), play() {}, muted: true };
const ctx = createContext({ scene, camera, renderer, audio, quality, sunDir });
ctx.sky = sky;
ctx.mergeActors = PILOT;                         // pilot: each car one mesh per material (src/world/actors.js)
ctx.carDetail = PILOT ? params.get('cardetail') !== '0' : params.get('cardetail') === '1';   // detailed cars near the camera
                                                 // (src/world/cars.js): pilot by default, ego mode only on request (tests)
if (params.get('cardetail') === '2') ctx.carDetail = 2;   // the lofted cars of the redesign (src/world/cars2.js): on request
ctx.pedDetail = params.get('peddetail') === '1';          // the detailed pedestrians near the camera (src/world/people.js): on request
if (NEON) {
  const walk = !PILOT && !EGO;
  ctx.neon = { wet: WET, walk, traffic: walk && params.get('traffic') !== '0', pipeline };
  document.body.classList.add('neon');
  if (walk) {
    document.title = '宵街 － 五つの夜景 · KeiView';
    document.querySelector('#intro .kana').textContent = 'YOIMACHI';
    document.querySelector('#intro .no').textContent = 'KeiView';
    document.querySelector('#help .desk').innerHTML = '<kbd>WASD</kbd> 移動　<kbd>Shift</kbd> 加速　<kbd>F</kbd> 飛行　<kbd>1–9 / 0</kbd> 視点　<kbd>G</kbd> 巡回　<kbd>M</kbd> 地図　<kbd>P</kbd> 停止　<kbd>H</kbd> 表示　<kbd>Esc</kbd> 解放';
    document.querySelector('#help .touch').textContent = '左をドラッグで移動　右をドラッグで見回す';
    ctx.mergeActors = true;
    if (!params.has('cardetail')) ctx.carDetail = 2;
    if (!params.has('peddetail')) ctx.pedDetail = true;
  }
}
ctx.carShine = params.get('carshine') !== '0';            // the highlight band on their paint, unless ?carshine=0 (src/world/actors.js)
ctx.carGlass = params.get('carglass') || 'clear';         // their glass: see-through 'clear' (default) or 'tint', or 'solid' as cars.js (src/world/carglass.js)
window.__ctx = ctx; window.THREE = THREE;
// ego mode draws signal heads larger so the lamps stay visible at KeiSim's 320x160 camera resolution
ctx.signalScale = Number(params.get('sigscale') || (EGO || PILOT ? 2.2 : 1));

// The pilot draws the model's camera images into the canvas's drawing buffer (src/pilot.js): the buffer must hold the
// largest of them, whatever the window's size. null: no need (no pilot).
let minBuffer = null;
function resize() {
  let w = SHOT ? Number(params.get('w') || 1280) : innerWidth, h = SHOT ? Number(params.get('h') || 720) : innerHeight;
  if (PILOT) {                                    // KeiSim's 2:1 car camera, centred
    w = Math.min(innerWidth, 2 * innerHeight); h = Math.round(w / 2);
    canvas.style.left = `${Math.round((innerWidth - w) / 2)}px`; canvas.style.top = `${Math.round((innerHeight - h) / 2)}px`;
  }
  // a window too small for those images (a phone held upright: the canvas is 390 x 195, the wide camera's faces are
  // 230 high): the drawing buffer is larger than the canvas is shown, in the same proportions
  let bw = w, bh = h;
  if (minBuffer && w > 0 && h > 0 && (w < minBuffer.w || h < minBuffer.h)) {
    const k = Math.max(minBuffer.w / w, minBuffer.h / h);
    bw = Math.ceil(w * k); bh = Math.ceil(h * k);
  }
  // Keep the 4x MSAA colour buffer within 4K on a Retina desktop.
  let ratio = quality.pixelRatio;
  if (qName === 'ultra' && !SHOT) {
    const cap = Math.min(renderer.capabilities.maxTextureSize, 4096);
    const scale = Math.min(ratio, Math.sqrt(3840 * 2160 / (bw * bh)), cap / bw, cap / bh);
    bw = Math.floor(bw * scale); bh = Math.floor(bh * scale);
    ratio = 1;
  }
  renderer.setSize(bw, bh, !SHOT);
  if (bw !== w || bh !== h) { canvas.style.width = `${w}px`; canvas.style.height = `${h}px`; }
  camera.aspect = w / h; camera.updateProjectionMatrix();
  pipeline.setSize(bw, bh, ratio);
  ctx.wires.setResolution(pipeline.size.x, pipeline.size.y);
}
addEventListener('resize', resize);
resize();

// ------------------------------------------------------------------ fonts (signs, name plates)
async function loadFonts() {
  if (!document.fonts || !document.fonts.load) return;
  const faces = ['700 32px "Noto Sans JP"', '400 32px "Noto Sans JP"', '900 32px "Noto Sans JP"', '700 32px "Noto Serif JP"',
    '700 32px "Zen Maru Gothic"', '400 32px "Yusei Magic"', '400 32px "Yuji Syuku"'];
  const jp = '町丁目止まれ田中佐藤鈴木高橋渡辺山本小林中村伊藤加藤';
  await Promise.race([Promise.all(faces.map(f => document.fonts.load(f, jp).catch(() => null))), new Promise(r => setTimeout(r, 6000))]);
}

// ------------------------------------------------------------------ build
const errors = []; window.__errors = errors;
const stats = { modules: {} }; window.__stats = stats;
function setProgress(frac, label) {
  if (PILOT && !setProgress.model) frac *= 0.45;   // pilot: the town takes the first part of the bar, the model the rest
  const bar = $('bar'); if (bar) bar.style.transform = `scaleX(${frac})`;
  const lab = $('loadlabel'); if (lab && label) lab.textContent = label;
}
const LABELS = { scenic: 'ドライブルートと地形', ground: '地面', roads: '道路と歩道', hills: '坂の住宅街', homes: '庭と家並み', houses: '家並み', trees: '桜並木', signals: '信号機', poles: '電柱と電線',
  neon: '宵街の五つの夜景', roaddeco: '路面標示と道路の付属物', wetroad: '濡れた路面', pavement: '舗装', guardrails: 'ガードレール' };

let town = null;
async function build() {
  setProgress(0.02, `town ${SEED} を読み込み中…`);
  const townID = NEON ? NEON_TOWN : SEED;
  town = await loadTown(`./${TDIR}/town_${townID}.json`);
  ctx.town = town; window.__town = town;
  L.configureWorld({ play: town.play, heightAt: town.heightAt, farTown: town.farTown, farSkip: town.farSkip });
  // the curve test courses (keisim/curve_course.py): a short title, the menu's label (after ' · ') as what it is
  const curve = SEED.startsWith('curve_');
  const menu = document.querySelector(`#townsel option[value="${SEED}"]`);
  const variant = menu ? menu.textContent.split(' · ').pop() : SEED;
  const courseKm = (curve || town.data.scenic) && town.roads[0] ? (town.roads[0].len / 1000).toFixed(1) : '';
  const name = $('townname');
  if (name) name.textContent = town.data.scenic ? variant : TOWN_LABELS[SEED] || (curve ? (SEED.startsWith('curve_weak') ? '弱点のカーブ' : 'カーブ') : SEED.split('-')[0]);   // '1015-98782ab7': settings hash
  const real = !!(town.data && town.data.attribution);                      // a real town (keisim/realworld.py)
  if (PILOT && town.data.scenic) {
    $('townsum').textContent = `海岸や山道を走る試験コースです。交差点のない片側1車線の道を ${courseKm} km 走ります。`;
  } else if (PILOT && HILLS) {
    $('townsum').innerHTML = '<p>一方通行の坂道から出発します。地図をクリックすると、KeiPilot が目的地までのルートを選んで走ります。</p>';
  } else if (PILOT && real) {
    const kana = document.querySelector('#intro .kana'); if (kana) kana.textContent = 'KeiPilot · 実在の町';
    const sum = $('townsum');
    const about = {                                                        // per real town: where it is, what is special
      osm_sapporo: '実在の町です（札幌市東区、OpenStreetMap の道路と建物）。' +
        'ほとんどの交差点に信号はなく、細い道から来た車が優先道路の車に譲ります。周りの車も同じ規則で走ります。',
      osm_nishioi: '実在の町です（品川区 西大井・二葉、OpenStreetMap の道路と建物）。' +
        '一方通行と止まれの多い東京の住宅地で、信号は 1 か所だけです。モデルは東京のデータを見ずに走ります（ゼロショット）。',
    };
    if (sum) sum.insertAdjacentHTML('afterbegin', `<p class="tp">${about[SEED] || '実在の町です（OpenStreetMap の道路と建物）。'}</p>`);
  } else if (PILOT && town.data && town.data.lane_graph && town.data.junctions.some((j) => j.phases === 3)) {
    // big junctions (keisim TOWN_STYLES bigjunction): scramble crossings have a third phase, the people's
    const kana = document.querySelector('#intro .kana'); if (kana) kana.textContent = 'KeiPilot · 大きな交差点の町';
    const sum = $('townsum');
    if (sum) sum.insertAdjacentHTML('afterbegin', '<p class="tp">幹線道路は片側2車線で、中央にゼブラの帯（導流帯）があり、' +
      '信号の手前で右折専用車線に分かれます。ナビのルートは、次の交差点での動きに合わせて車線を変えます。' +
      '斜めの横断歩道がある交差点はスクランブル交差点で、車の青が 2 回終わるたびに、車が全部赤になる時間があります。' +
      '周りの車も同じ規則で走ります。信号は二段階です。</p>' +
      // towns exported with their walkways (scripts/export_town.py --walk): the people of src/pedestrians.js
      (town.data.walk ? '<p class="tp">人が歩道と路側帯を歩き、歩行者用の信号に合わせて横断歩道を渡ります。' +
        'スクランブル交差点では、車が全部赤の間に斜めにも渡ります。横断歩道のない所を渡る人もいます。' +
        '周りの車は人に譲ります。モデルは、横断歩道で人に譲ることと、人へのブレーキがまだ苦手です。</p>' : ''));
  } else if (PILOT && town.data && town.data.lane_graph) {             // 片側2車線 and ramps (src/lanes.js)
    const kana = document.querySelector('#intro .kana'); if (kana) kana.textContent = 'KeiPilot · 片側2車線とランプの町';
    const sum = $('townsum');
    if (sum) sum.insertAdjacentHTML('afterbegin', '<p class="tp">幹線道路は片側2車線です。ナビのルートは次の交差点での動きに合わせて車線を変え、' +
      'ランプのある交差点の左折は、手前で分かれるランプ（分流と合流）を通ります。ランプの手前から走り始めます。' +
      '周りの車も、移る先の車線の前後に余裕があるのを確かめてから車線を変え、ランプを使います。' +
      (PILOT_MC ? 'Mc 版は片側2車線の町で、車線変更とランプも学習しています。'
        : 'このモデルは車線変更とランプを学習していません（ゼロショット）。') + '信号は二段階です。</p>');
  } else if (PILOT && curve) {
    const kana = document.querySelector('#intro .kana'); if (kana) kana.textContent = 'KeiPilot · カーブの試験コース';
    const sum = $('townsum');
    const what = SEED.startsWith('curve_weak')
      ? '弱点の試験コースです。KeiPilot v0.10 が KeiSim で間違えたカーブ（ガードレールが内側・外側・両側、低いガードレール、180 度）を 1 本の道に並べています。'
      : '交差点のない 1 本道の試験コースです。半径 15〜150 m の左右のカーブが続きます。';
    if (sum) sum.insertAdjacentHTML('afterbegin', `<p class="tp">${what}この道は「${variant}」（${courseKm} km）です。` +
      '白線のない道の急カーブで、モデルがガードレールに引き寄せられないかを見ます。交差点がないので、ナビはいつも直進です。' +
      (PILOT_MC ? 'Mc 版は、ガードレールの急カーブをこの試験コースとは別の道で学習しています。' : '') + '</p>');
  } else if (PILOT && town.data && town.data.cfg && town.data.cfg.signal_mode === 'two_phase') {
    const kana = document.querySelector('#intro .kana'); if (kana) kana.textContent = 'KeiPilot · 二段階の信号の町';
    const sum = $('townsum');
    if (sum) sum.insertAdjacentHTML('afterbegin', '<p class="tp">この町の信号は二段階です（向かい合う方向が同時に青）。' +
      '右折は交差点の中の待ち位置まで進み、対向車が途切れてから曲がります。周りの車も同じ規則で走ります。</p>');
  }
  const sum = $('townsum');
  if (sum && !PILOT) sum.textContent = curve ? `${variant} · 交差点のない 1 本道 ${courseKm} km`
    : `${town.junctions.length} junctions · ${town.buildings.length} lots · ${town.trees.length} trees`;
  if (NEON && !PILOT && sum) sum.textContent = '中央交差点　·　一番街　·　西口　·　南口　·　灯り横丁';
  if (town.data.scenic && sum) {
    if (!PILOT) sum.textContent = `交差点のない片側1車線の道 · ${courseKm} km　`;
    const drive = document.createElement('a');
    drive.href = './drive.html?town=' + encodeURIComponent(town.data.scenic.theme);
    drive.textContent = '自動再生で景色を見る';
    sum.append(drive);
  }
  if (real) {                                                                // ODbL: the map's source stays visible
    const credit = '<a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">© OpenStreetMap contributors</a> (ODbL)';
    if (sum) sum.insertAdjacentHTML('beforeend', `<p>地図データ: ${credit}</p>`);
    const mc = $('mapcredit'); if (mc) { mc.innerHTML = `地図データ ${credit}`; mc.classList.add('on'); }
  }
  if (!town.data.scenic) await loadFonts();
  const looks = { plain: [], pave: ['pavement'], detail: ['roaddeco', 'pavement'] }[ROADS];
  const base = NEON ? NEON_MODULES : town.data.scenic ? ['scenic']
    : HILLS ? HILLS_MODULES : MODULES.concat(looks, WET ? ['wetroad'] : []);
  const mods = EGO || PILOT || ctx.neon?.traffic ? base.concat(['actors']) : base;   // pilot: the surrounding traffic
  if (town.data.hills?.homes) mods.push('homes');
  const list = ONLY ? mods.filter(m => ONLY.includes(m)).concat(ONLY.filter(m => !mods.includes(m))) : mods;
  let i = 0;
  for (const name of list) {
    setProgress((i + 1) / (list.length + 2), `${LABELS[name] || name} を準備中…`);
    await new Promise(r => setTimeout(r, 0));
    const t0 = performance.now();
    try {
      const mod = await import(`./world/${name}.js`);
      const before = ctx.staticRoot.children.length + ctx.dynamicRoot.children.length;
      const bS = ctx.staticRoot.children.length, bD = ctx.dynamicRoot.children.length;
      if (typeof mod.build !== 'function') throw new Error('module has no build(ctx) export');
      await mod.build(ctx);
      for (const o of ctx.staticRoot.children.slice(bS)) o.userData.module = name;
      for (const o of ctx.dynamicRoot.children.slice(bD)) o.userData.module = name;
      stats.modules[name] = { ms: Math.round(performance.now() - t0), objects: ctx.staticRoot.children.length + ctx.dynamicRoot.children.length - before };
    } catch (e) {
      console.error(`[module ${name}]`, e);
      errors.push({ module: name, message: String(e && e.stack || e) });
    }
    i++;
  }
  setProgress((list.length + 1) / (list.length + 2), '仕上げ中…');
  await new Promise(r => setTimeout(r, 0));
  const wm = ctx.wires.build(); if (wm) { wm.userData.labelSkip = true; scene.add(wm); ctx.wires.setResolution(pipeline.size.x, pipeline.size.y); }
  if (EGO) tagSemantics(ctx);
  stats.batch = batchStatic(ctx.staticRoot, { mat: ctx.mat, ...(NEON ? {farCell:80} : {}) });
  try { renderer.compile(scene, camera); } catch (e) { console.warn(e); }
  setProgress(1, '');
}

// ------------------------------------------------------------------ player / camera
const player = new Player(camera, canvas, ctx.physics, L.WORLD.play);
ctx.playerObj = player;
function applyView(v) {
  if (NEON) {
    stopTour();
    player.vel.set(0,0,0);
    player.look.dx = player.look.dy = 0;
  }
  player.fly = !!v.fly;
  player.setPose(v.x, v.z, v.yaw, v.pitch, v.y ?? null);
}
function stopTour() {
  const tour = ctx.neon?.tour;
  if (!tour) return;
  tour.active = false;
  player.look.dx = player.look.dy = 0;
  if ($('nightTour')) {
    const views = $('nightView');
    if (views.value === 'tour') views.selectedIndex = 0;
    views.querySelector('[value="tour"]')?.remove();
    $('nightTour').textContent = '街を巡る';
    $('nightTour').setAttribute('aria-pressed','false');
  }
}
function parseCam(s) {
  const v = s.split(',').map(Number);
  if (v.length === 4) player.setPose(v[0], v[1], v[2], v[3]);
  else if (v.length >= 5) player.setPose(v[0], v[2], v[3], v[4], v[1]);
}
window.__setCam = (x, y, z, yaw, pitch) => { if (y === null || y === undefined) player.setPose(x, z, yaw, pitch); else player.setPose(x, z, yaw, pitch, y); };
window.__view = (i) => {
  const v = town.views[i];
  if (v) {
    applyView(v);
    if ($('nightView')) $('nightView').value = i;
  }
  return v;
};

// ------------------------------------------------------------------ simulation
let simT = params.has('t') ? Number(params.get('t')) : NEON && !PILOT && !EGO ? 36 : 0;
function stepUpdates(dt, t) {
  ctx.time = t; ctx.shared.uTime.value = t;
  ctx.shared.uGust.value = 0.5 + 0.28 * Math.sin(t * 0.37) + 0.14 * Math.sin(t * 1.13 + 1.7) + 0.08 * Math.sin(t * 2.9 + 0.4);
  ctx.player.position.copy(player.pos);
  for (const fn of ctx._updates) { try { fn(dt, t); } catch (e) { if (!fn.__err) { fn.__err = 1; console.error('update error', e); errors.push({ module: 'update', message: String(e && e.stack || e) }); } } }
}
/** GPU benchmark: renders n frames back-to-back (forcing sync) and returns ms/frame + counts. */
window.__bench = (n = 30) => {
  const gl = renderer.getContext(); const px = new Uint8Array(4);
  pipeline.render(scene, camera, sunDir, simT); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
  const t0 = performance.now();
  for (let i = 0; i < n; i++) { renderer.info.reset(); sky.update(simT, camera); pipeline.render(scene, camera, sunDir, simT); }
  gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
  const ms = (performance.now() - t0) / n;
  return { ms: +ms.toFixed(2), calls: renderer.info.render.calls, triangles: renderer.info.render.triangles, geometries: renderer.info.memory.geometries, textures: renderer.info.memory.textures, programs: renderer.info.programs?.length };
};
window.__sim = (target) => { simT = target; stepUpdates(0, simT); };

// ------------------------------------------------------------------ HUD
function hudTick(t) {
  const clock = $('clock');
  if (clock) { const m = 2 + Math.floor(t / 60); clock.textContent = `${NEON ? '21' : '16'}:${String(Math.min(59, m)).padStart(2, '0')}`; }
}

// ------------------------------------------------------------------ main loop
let started = false, last = performance.now(), fpsAcc = 0, fpsN = 0, fps = 0;
let pilot = null, manual = false, paused = false;
function frame(now) {
  requestAnimationFrame(frame);
  const elapsed = (now - last) / 1000; last = now;
  const real = Math.min(0.1, elapsed);
  if (manual) return;
  let dt = SHOT ? 0 : real;
  if (pilot) dt = pilot.pace(dt);                 // the town waits for a slow model (src/pilot.js)
  if (!paused) simT += dt;
  if (pilot) pilot.update(dt, simT);
  else if (ctx.neon?.tour?.active) {
    const tour=ctx.neon.tour;
    if (!paused) tour.elapsed=(tour.elapsed+dt)%tour.duration;
    player.setPose(...tour.pose(tour.elapsed));
  } else if (!SHOT) player.update(dt);
  ctx.physics.refreshDynamic();
  stepUpdates(paused ? 0 : dt, simT);
  sky.update(simT, camera);
  renderer.info.reset();
  if (pilot) pilot.capture(simT, dt);             // the model's own 320x160 frame, before the main view
  pipeline.render(scene, camera, sunDir, simT);
  if (pilot) pilot.after(dt);
  if (!SHOT) hudTick(simT);
  // A slow machine can drop below 10 fps. The simulation step is capped, elapsed wall time isn't.
  fpsAcc += SHOT ? 0 : elapsed; fpsN++;
  if (fpsAcc > 0.5) {
    fps = fpsN / fpsAcc; fpsAcc = 0; fpsN = 0;
    const s = $('stats');
    if (s && !s.hidden) s.textContent = NEON
      ? `${fps.toFixed(1)} fps · ${pipeline.size.x} × ${pipeline.size.y} · ${(renderer.info.render.triangles / 1e6).toFixed(2)}M tris`
      : `${fps.toFixed(0)} fps · ${renderer.info.render.calls} calls · ${(renderer.info.render.triangles / 1e6).toFixed(2)}M tris`;
  }
  stats.fps = fps; stats.calls = renderer.info.render.calls; stats.triangles = renderer.info.render.triangles;
}

function start() {
  if (started) { player.requestLock(); return; }
  started = true;
  player.enabled = true;
  document.body.classList.add('playing');
  player.requestLock();
}

async function main() {
  if (GALLERY) {
    try {
      const { installGallery } = await import('./gallery.js');
      await installGallery({ kind: GALLERY, ctx, scene, camera, renderer, pipeline, sky, sunDir, params, shot: SHOT, canvas });
    } catch (e) { console.error(e); errors.push({ module: 'gallery', message: String(e && e.stack || e) }); }
    window.__ready = true; return;
  }
  try { await build(); } catch (e) {
    console.error(e); errors.push({ module: 'load', message: String(e && e.stack || e) });
    const lab = $('loadlabel'); if (lab) lab.textContent = String(e.message || e);
    window.__ready = true; return;
  }
  const extraPipeline = quality => {
    const p = createRenderPipeline(renderer, quality);
    return ctx.neon?.configurePipeline ? ctx.neon.configurePipeline(p) : p;
  };
  if (EGO) {
    const W = Number(params.get('w') || 320), H = Number(params.get('h') || 160);
    installEgo({ ctx, renderer, scene, camera, pipeline, sky, sunDir, W, H,
      makePipeline: () => extraPipeline(quality) });   // the cameras of a rig (q.cams), one per image size
    try { window.__egoWarmup(); } catch (e) { console.error(e); errors.push({ module: 'ego', message: String(e && e.stack || e) }); }
    document.body.classList.add('shot');
    window.__ready = true;
    return;
  }
  if (PILOT) {
    const lab = $('loadlabel');
    const status = (msg) => { if (lab) lab.textContent = msg; };
    try {
      const { installPilot } = await import('./pilot.js');
      // the model frame gets its own pipeline at KeiSim's medium quality, like ego mode (keisim keiview_quality)
      const modelPipeline = () => extraPipeline(QUALITY.medium);
      setProgress.model = true;
      const progress = (f) => setProgress(0.45 + 0.55 * Math.min(1, f));
      pilot = await installPilot({ ctx, scene, renderer, camera, sunDir, modelPipeline, mainSize: () => pipeline.size, params, status, progress,
        needBuffer: (w, h) => { minBuffer = { w, h }; resize(); },   // the size of its largest camera image
        renderMain: (cam) => pipeline.render(scene, cam, sunDir, simT) });   // the town from another camera (src/recon.js snapshot)
    } catch (e) {
      console.error(e); errors.push({ module: 'pilot', message: String(e && e.stack || e) });
      status(`運転モデルを読み込めませんでした: ${e.message || e}`);
      return;
    }
    document.body.classList.add('loaded', 'playing', 'pilot');
    wireMenus();
    window.__pilot = pilot;
    // tests (tools/pilot_check.mjs): drive `sec` seconds of simulated time, waiting for every model call; the
    // real-time frame loop stays off from the first call on
    window.__pilotRun = async (sec, dt = 0.05) => {
      manual = true;
      for (let k = Math.round(sec / dt); k > 0; k--) {
        simT += dt;
        pilot.update(dt, simT);
        ctx.physics.refreshDynamic();
        stepUpdates(dt, simT);
        sky.update(simT, camera);
        pilot.capture(simT, dt, true);                // read the model frame back at once (KeiSim's closed loop)
        pipeline.render(scene, camera, sunDir, simT);
        pilot.after(dt);
        await pilot.idle();
      }
      return pilot.state();
    };
    window.__sim(simT);
    requestAnimationFrame(frame);
    return;
  }
  if (params.get('cam')) parseCam(params.get('cam'));
  else if (params.get('view') && town.views[Number(params.get('view')) - 1]) window.__view(Number(params.get('view')) - 1);
  else applyView(town.views[0]);
  if (params.has('fly')) player.fly = true;
  window.__sim(simT);
  sky.update(simT, camera);
  requestAnimationFrame(frame);
  if (SHOT) {
    document.body.classList.add('shot');
    let n = 0; const wait = () => { if (++n > 6) { window.__ready = true; } else requestAnimationFrame(wait); }; requestAnimationFrame(wait);
    return;
  }
  document.body.classList.add('loaded');
  if (NEON) {
    started = player.enabled = true;
    document.body.classList.add('playing');
  } else {
    const go = $('go'); if (go) { go.disabled = false; go.focus(); go.addEventListener('click', start); }
  }
  canvas.addEventListener('click', () => { if (started) player.requestLock(); });
  document.addEventListener('pointerlockchange', () => { document.body.classList.toggle('locked', document.pointerLockElement === canvas); });
  addEventListener('keydown', (e) => {
    if (e.code === 'Enter' && !started) start();
    if (NEON && e.target.tagName === 'SELECT') return;
    if (!started) return;
    if (e.code === 'KeyH') document.body.classList.toggle('noui');
    if (NEON && e.code === 'KeyP' && !e.repeat) $('nightPause').click();
    if (NEON && e.code === 'KeyG' && !e.repeat) $('nightTour')?.click();
    if (NEON && e.code === 'KeyM' && !e.repeat) $('nightMap')?.click();
    if (NEON && e.code === 'Digit0') window.__view(9);
    if (ctx.neon?.tour?.active && /^(Key[WASDFEQ]|Arrow\w+|Space)$/.test(e.code)) stopTour();
    if (e.code === 'KeyR') window.__view(0);
    if (e.code === 'Backquote') { const s = $('stats'); if (s) s.hidden = !s.hidden; }
    const m = /^Digit([1-9])$/.exec(e.code); if (m) window.__view(Number(m[1]) - 1);
  });
  wireMenus();
  if (params.has('stats')) $('stats').hidden = false;
  if (errors.length) console.warn('module errors', errors);
}

function wireMenus() {
  function neonSurface(sel) {
    sel.innerHTML = '<option value="1">路面 · 雨上がり</option><option value="0">路面 · ドライ</option>';
    sel.value = WET ? '1' : '0';
    sel.addEventListener('change', () => {
      const u = new URL(location.href);
      u.searchParams.set('wet', sel.value);
      ctx.neon.setWet(sel.value === '1');
      history.replaceState(null, '', u);
      canvas.focus();
    });
  }
  if (NEON && !PILOT) {
    const views = document.createElement('select');
    views.id = 'nightView';
    views.setAttribute('aria-label', 'カメラの視点');
    town.views.forEach((v,i) => views.add(new Option(((i+1)%10) + ' · ' + v.label, i)));
    const initial = Number(params.get('view')) - 1;
    views.selectedIndex = town.views[initial] ? initial : 0;
    views.onchange = () => { window.__view(views.selectedIndex); canvas.focus(); };
    const pause = document.createElement('button');
    pause.id = 'nightPause'; pause.className = 'chip'; pause.textContent = '一時停止';
    pause.onclick = () => {
      paused = !paused;
      pause.textContent = paused ? '再生' : '一時停止';
      canvas.focus();
    };
    $('roadsel').before(views);
    const tour = ctx.neon.tour;
    if (tour) {
      const ride = document.createElement('button');
      ride.id='nightTour'; ride.className='chip'; ride.textContent='街を巡る';
      ride.setAttribute('aria-pressed','false');
      ride.onclick=()=>{
        if (tour.active) stopTour();
        else {
          tour.active=true; tour.elapsed=0;
          const option = new Option('巡回中', 'tour', false, true);
          option.disabled = true;
          views.add(option);
          if (paused) pause.click();
          player.vel.set(0,0,0); player.look.dx=player.look.dy=0;
          ride.textContent='巡回を終了'; ride.setAttribute('aria-pressed','true');
        }
        canvas.focus();
      };
      tour.installMap($('corner'), window.__view);
      $('corner').append(ride);
      if (params.get('tour')==='1') ride.click();
    }
    $('corner').append(pause);
    for (const [i, label] of ['高','中','低'].entries()) $('quality').options[i].text = '画質 · ' + label;
    $('quality').add(new Option('画質 · 極', 'ultra'), 0);
  }
  const q = $('quality');
  if (q) {
    q.value = qName;
    q.addEventListener('change', () => {
      if (PILOT || NEON) {
        const u = new URL(location.href);
        u.searchParams.set('q', q.value);
        if (NEON && !PILOT) {
          const ride = ctx.neon.tour.active;
          u.searchParams.set('tour', ride ? '1' : '0');
          if (!ride) u.searchParams.set('view', Number($('nightView').value) + 1);
        }
        location.href = u.toString();
        return;
      }
      try { localStorage.setItem('keiview.q', q.value); } catch (e) {}
      location.reload();
    });
  }
  const rsel = $('roadsel');
  if (rsel && town.data.scenic) rsel.hidden = true;
  else if (rsel && PILOT) {
    // pilot: not the detailed roads (the model knows the plain ones), but what stands or rides on them: parked cars
    // (?parked=N, src/parked.js) and bicycles (?bikes=N, src/bicycles.js). A count already in the URL is kept.
    const on = (k) => Number(params.get(k)) > 0;
    const opts = { plain: ['標準', false, false], parked: ['路上駐車', true, false], bikes: ['自転車', false, true],
      both: ['駐車＋自転車', true, true] };
    rsel.innerHTML = Object.entries(opts).map(([v, [t]]) => `<option value="${v}">路面: ${t}</option>`).join('');
    rsel.setAttribute('aria-label', 'Parked cars and bicycles');
    rsel.value = on('parked') ? (on('bikes') ? 'both' : 'parked') : on('bikes') ? 'bikes' : 'plain';
    rsel.addEventListener('change', () => {
      const u = new URL(location.href), [, pk, bk] = opts[rsel.value];
      for (const [k, want, n] of [['parked', pk, '4'], ['bikes', bk, '8']]) {
        if (!want) u.searchParams.delete(k); else if (!on(k)) u.searchParams.set(k, n);
      }
      location.href = u.toString();
    });
    // and the road's look: the pavement of each road (?roads=pave, src/world/pavement.js) and wet roads after the
    // rain (?wet=1, src/world/wetroad.js). Road variations the models have not been trained on: how they cope.
    const looks = { plain: ['標準', 'plain', false], pave: ['舗装', 'pave', false], wet: ['雨上がり', 'plain', true],
      both: ['舗装＋雨上がり', 'pave', true] };
    const lsel = document.createElement('select');
    lsel.id = 'looksel'; lsel.setAttribute('aria-label', 'Road look');
    if (ROADS === 'detail') looks.detail = ['作り込み' + (WET ? '＋雨上がり' : ''), 'detail', WET];   // from the URL only
    lsel.innerHTML = Object.entries(looks).map(([v, [t]]) => `<option value="${v}">見た目: ${t}</option>`).join('');
    lsel.value = Object.keys(looks).find((k) => looks[k][1] === ROADS && looks[k][2] === WET);
    if (!HILLS) rsel.after(lsel);
    if (NEON) neonSurface(lsel);
    else lsel.addEventListener('change', () => {
      const u = new URL(location.href), [, look, wet] = looks[lsel.value];
      if (look === 'plain') u.searchParams.delete('roads'); else u.searchParams.set('roads', look);
      if (wet) u.searchParams.set('wet', '1'); else u.searchParams.delete('wet');
      location.href = u.toString();
    });
  } else if (rsel && NEON) {
    neonSurface(rsel);
  } else if (rsel) {
    rsel.value = ROADS + (WET ? '-wet' : '');               // the road look, and the wet roads after the rain
    rsel.addEventListener('change', () => {
      const u = new URL(location.href), [look, wet] = rsel.value.split('-');
      u.searchParams.set('roads', look);
      if (wet) u.searchParams.set('wet', '1'); else u.searchParams.delete('wet');
      location.href = u.toString();
    });
  }
  const tsel = $('townsel');
  // pilot: not the walk-only towns (data-nopilot: the road-types town, whose narrow-road and give-way rules the
  // in-browser traffic does not have; town styles: keisim/config.py). The two-phase towns 1015 / 1018 stay.
  if (tsel && PILOT) for (const o of [...tsel.options]) if ('nopilot' in o.dataset) o.remove();
  // the single-camera model has never driven the big-junction towns with their people (data-mconly: docs/browser_peds.md B5)
  if (tsel && PILOT && !PILOT_MC) for (const o of [...tsel.options]) if ('mconly' in o.dataset && o.value !== SEED) o.remove();
  // Both Hills towns start KeiPilot Mc, so keep them out of the walk-through viewer.
  if (tsel && !PILOT) for (const o of [...tsel.options]) if (isHills(o.value) && o.value !== SEED) o.remove();
  if (tsel) {
    tsel.value = SEED;
    tsel.addEventListener('change', () => {
      const u = new URL(location.href);
      u.searchParams.set('town', tsel.value);
      if (NEON || tsel.value === 'neon') {
        for (const key of ['roads', 'wet', 'view', 'cam', 't']) u.searchParams.delete(key);
      }
      if (PILOT_MC) u.searchParams.set('pilot', 'mc');
      if (HILLS && isHills(tsel.value)) {
        // Both streetscapes share the graph. Carry over the actual map pick,
        // including a changed or cleared goal, and drive it from the same start
        // (also after the car has arrived: nav.goalInfo() is empty by then).
        const xy = pilot?.picked();
        if (xy) u.searchParams.set('goal', xy.join(','));
        else u.searchParams.delete('goal');
      } else if (HILLS || isHills(tsel.value)) u.searchParams.delete('goal');
      location.href = u.toString();
    });
  }
}
main();
