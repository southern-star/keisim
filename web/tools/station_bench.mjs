// Run both station presets with KeiPilot Mc. Compare the main render at matched camera poses.
// node web/tools/station_bench.mjs [--ep wasm|webgpu] [--realtime] [--out results.json] [--shots directory]
// --frames dir saves lossless busy checkpoints. --replay dir reuses their clock, camera and actor poses.
// --tree path/to/web runs the same measurement code against another version of the viewer.
// --realtime --baseline-tree path/to/old/web compares busy drives against a checkout with the same model.
// --realtime --entry checks the stop line and left turn on the separate south approach.
// --unbatched --frames DIR records reference frames on the current road geometry.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { launch } from './golden.mjs';
import { createServer } from './serve.mjs';

const args = process.argv.slice(2);
const option = (name) => args.includes(name) ? args[args.indexOf(name) + 1] : null;
const inference = option('--ep') ?? 'wasm';
assert(['webgpu','wasm'].includes(inference), '--ep must be webgpu or wasm');
assert(!args.includes('--entry') || (args.includes('--realtime') && !option('--baseline-tree')),
  '--entry needs --realtime and a viewer with the south approach');
assert(!args.includes('--unbatched') || !args.includes('--realtime'), '--unbatched is a checkpoint measurement');
const tree = option('--tree');
const modelFile = tree ? path.resolve(tree, 'models/keipilot_mc.onnx') : new URL('../models/keipilot_mc.onnx', import.meta.url);
const modelSHA256 = createHash('sha256').update(fs.readFileSync(modelFile)).digest('hex');
async function serveCheckout(dir) {
  const module = await import(pathToFileURL(path.resolve(dir, 'tools/serve.mjs')).href);
  return module.createServer();
}
const server = tree ? await serveCheckout(tree) : createServer();
const baselineTree = option('--baseline-tree');
const baselineServer = baselineTree ? await serveCheckout(baselineTree) : null;
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const browser = await launch('hw', 1280, 720);
const result = { viewport: [1280, 720], quality: 'medium', camera: 'main', inference, modelSHA256,
  browser: await browser.version(), runs: [] };
const checkpoints = [4, 16, 32, 48, 60], poses = [];
const median = (xs) => xs.slice().sort((a,b) => a-b)[Math.floor(xs.length/2)];

// Freeze the current traffic. Use the quiet run's camera for both readings at this checkpoint.
function measure(reference, replay, saveFrame) {
  const ctx = window.__ctx, cam = ctx.camera, actors = ctx.services.actors, T = window.THREE;
  const pose = { pos: cam.position.toArray(), quat: cam.quaternion.toArray() };
  const time = ctx.time;
  function trafficRows() {
    const pilot = window.__pilot, { x, y } = pilot.state().car;
    return [pilot.traffic.drawList(x,y), pilot.traffic.pedList(x,y), pilot.traffic.bikeList(x,y)];
  }
  const original = replay || saveFrame ? trafficRows() : null;
  try {
    if (reference) { cam.position.fromArray(reference.pos); cam.quaternion.fromArray(reference.quat); }
    cam.updateMatrixWorld(true);
    if (replay) window.__sim(replay.time);
    if (original) actors.update(...(replay?.actors || original));
    actors.view('main');
    const inFrame = {};
    for (const group of ['cars','peds','bikes']) {
      let count = 0;
      for (const {g} of actors[group].values()) {
        if (!g.visible) continue;
        const p = g.getWorldPosition(new T.Vector3());
        p.y += .85; p.project(cam);
        if (Math.abs(p.x) <= 1 && Math.abs(p.y) <= 1 && Math.abs(p.z) <= 1) count++;
      }
      inFrame[group] = count;
    }
    window.__bench(8);
    const samples = Array.from({length: 5}, () => window.__bench(16));
    const frame = saveFrame ? { time: ctx.time, camera: reference || pose, actors: replay?.actors || original } : null;
    const png = saveFrame ? ctx.renderer.domElement.toDataURL('image/png') : null;
    return { pose, inFrame, ms: samples.map(x => x.ms), calls: samples[0].calls, triangles: samples[0].triangles, frame, png };
  } finally {
    cam.position.fromArray(pose.pos); cam.quaternion.fromArray(pose.quat); cam.updateMatrixWorld(true);
    if (replay) window.__sim(time);
    if (original) actors.update(...original);
    actors.view('main');
  }
}

async function measureCheckpoints() {
  for (const crowd of ['quiet','busy']) {
    const page = await browser.newPage(), errors = [];
    try {
      page.on('pageerror', e => errors.push(e.message));
      // Take control of the simulation clock as soon as the normal pilot is ready.
      await page.evaluateOnNewDocument(() => Object.defineProperty(window, '__pilotRun', {
        configurable: true, set(run) { Object.defineProperty(window,'__pilotRun',{ value:run }); run(0); },
      }));
      const address = 'http://127.0.0.1:' + server.address().port;
      const query = new URLSearchParams({ town:'station', crowd, traffic:'1', ep:inference, ort:'node_modules/onnxruntime-web/dist/', q:'medium' });
      if (args.includes('--unbatched')) query.set('crowdBatch', '0');
      await page.goto(address + '/?' + query, {waitUntil:'domcontentloaded'});
      await page.waitForFunction(() => window.__pilotRun || window.__errors?.length, {timeout:120000});
      const initial = await page.evaluate(() => {
        if (window.__errors.length) throw Error(JSON.stringify(window.__errors));
        const gl = window.__ctx.renderer.getContext(), ext = gl.getExtension('WEBGL_debug_renderer_info');
        return { backend: window.__pilot.backend, crowdBatched: Boolean(window.__ctx.batchCrowd),
          gpu: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
          buffer:[gl.drawingBufferWidth,gl.drawingBufferHeight], start:window.__pilot.state().car,
          s:window.__pilot.state().s, goal:window.__pilot.picked(), distance:window.__pilot.state().goal.left };
      });
      assert.equal(initial.backend, inference, 'inference provider changed');
      const run = {crowd, ...initial, checkpoints:[]};
      result.runs.push(run);
      if (crowd === 'busy') {
        assert.deepEqual(initial.start, result.runs[0].start);
        assert.deepEqual(initial.goal, result.runs[0].goal);
        assert.equal(initial.distance, result.runs[0].distance);
      }
      console.log(crowd, initial.gpu, 'route', initial.distance.toFixed(1), 'm');
      let lastInference = 0;
      const modelDrawMs = [];
      for (let tick=1; tick<=900; tick++) {
        const state = await page.evaluate(async () => {
          const s = await window.__pilotRun(.1);
          return {s:s.s, goal:s.goal, car:s.car, simTime:s.t, infers:s.nInfer, captureMs:s.captureMs,
            resets:s.resets, traffic:s.traffic};
        });
        assert.equal(state.resets, 0, 'unexpected episode reset');
        const i = run.checkpoints.length, distance = state.s-initial.s;
        if (distance >= checkpoints[0] && distance <= checkpoints.at(-1) && state.infers > lastInference) {
          modelDrawMs.push(state.captureMs);
        }
        lastInference = state.infers;
        if (i < checkpoints.length && distance >= checkpoints[i]) {
          const replayDir = crowd === 'busy' && option('--replay');
          const framesDir = crowd === 'busy' && option('--frames');
          const replay = replayDir ? JSON.parse(fs.readFileSync(path.join(replayDir, checkpoints[i]+'.json'), 'utf8')) : null;
          const camera = replay?.camera || poses[i] || null;
          const { frame, png, ...sample } = await page.evaluate(measure, camera, replay, Boolean(framesDir));
          if (framesDir) {
            fs.mkdirSync(framesDir, {recursive:true});
            fs.writeFileSync(path.join(framesDir, checkpoints[i]+'.json'), JSON.stringify(frame));
            fs.writeFileSync(path.join(framesDir, checkpoints[i]+'.png'), Buffer.from(png.split(',')[1], 'base64'));
          }
          if (crowd === 'quiet') poses[i] = sample.pose;
          const row = {target:checkpoints[i], distance, simTime:state.simTime, ...sample, camera:camera || sample.pose, medianMs:median(sample.ms)};
          run.checkpoints.push(row);
          console.log(crowd, row.target, distance.toFixed(1), row.medianMs, row.calls, JSON.stringify(row.inFrame));
          if (option('--shots') && i === 0) {
            fs.mkdirSync(option('--shots'),{recursive:true});
            await page.screenshot({path:path.join(option('--shots'),crowd+'.jpg'),quality:86});
          }
        }
        if (!state.goal || state.goal.reached) {
          assert(!state.goal && distance >= initial.distance - .01 && state.car.x >= initial.goal[0] &&
            Math.abs(state.car.y - initial.goal[1]) <= 3, 'goal cleared before the frontage marker');
          run.finish = state;
          break;
        }
        if (tick % 100 === 0) console.log(crowd, 'simulation',state.simTime.toFixed(1),'s',distance.toFixed(1),'m');
      }
      assert(run.finish, 'did not pass the frontage within 90 simulated seconds');
      assert.equal(run.checkpoints.length, checkpoints.length);
      assert(modelDrawMs.length > 0);
      run.modelDrawMs = median(modelDrawMs);
      run.modelSamples = modelDrawMs.length;
      assert.deepEqual(await page.evaluate(() => window.__errors), []);
      assert.deepEqual(errors, []);
      console.log(crowd, 'passed frontage', run.finish.simTime, 's');
    } finally { await page.close(); }
  }
  const [quiet, busy] = result.runs;
  const mainMedian = run => median(run.checkpoints.map(p => p.medianMs));
  const low = mainMedian(quiet), high = mainMedian(busy);
  console.table(result.runs.map(run => ({
    traffic: run.crowd, cars: run.finish.traffic.n, walkers: run.finish.traffic.peds.n,
    bicycles: run.finish.traffic.bikes.n, mainMs: mainMedian(run),
    modelCaptureMs: +run.modelDrawMs.toFixed(2), calls: median(run.checkpoints.map(p => p.calls)),
    simulatedSeconds: +run.finish.simTime.toFixed(1),
  })));
  console.log(`Main render: ${(high - low).toFixed(2)} ms/frame difference, ${(high/low).toFixed(2)}x`);
}
try {
  if (args.includes('--realtime')) {
    const { realtimeRuns } = await import('./station_realtime.mjs');
    result.measurement = 'realtime';
    if (baselineServer) {
      const oldModel = fs.readFileSync(path.join(baselineTree, 'models', 'keipilot_mc.onnx'));
      assert.equal(createHash('sha256').update(oldModel).digest('hex'), modelSHA256);
      await new Promise(resolve => baselineServer.listen(0, '127.0.0.1', resolve));
    }
    const baseline = baselineServer ? 'http://127.0.0.1:' + baselineServer.address().port : null;
    result.route = args.includes('--entry') ? 'entry' : 'short';
    result.runs = await realtimeRuns(browser, 'http://127.0.0.1:' + server.address().port, inference, baseline, args.includes('--entry'));
  } else {
    await measureCheckpoints();
  }
  if (option('--out')) fs.writeFileSync(option('--out'), JSON.stringify(result,null,2) + '\n');
  if (result.route === 'entry') {
    for (const run of result.runs) {
      const t = run.proofOfTraffic;
      assert(run.entry.stoppedBeforeLine && run.entry.merged && run.passedFrontage && !run.resets &&
        t.contacts === 0 && t.peds.contacts === 0 && t.bikes.contacts === 0,
        `${run.crowd}: south approach did not complete a stop, merge and contact-free passage`);
    }
  }
} finally {
  await browser.close();
  if (baselineServer?.listening) { baselineServer.closeAllConnections(); baselineServer.close(); }
  server.closeAllConnections(); server.close();
}
