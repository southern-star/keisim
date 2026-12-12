import assert from 'node:assert/strict';

// Installed before navigation. Observe the page's first live frame through arrival.
// No stepping, GPU readback benchmarks or pauses during this run.
function observeDrive() {
  let start, previous, frames = 0, lastInference = 0, firstMoving, lastMoving;
  const gaps = [], inference = [], capture = [];
  const median = xs => xs.slice().sort((a,b) => a-b)[Math.floor(xs.length/2)];
  function observe(now) {
    const pilot = window.__pilot;
    if (!pilot) { requestAnimationFrame(observe); return; }
    const s = pilot.state();
    if (!start) {
      start = { wall:now, sim:s.t ?? 0, s:s.s, pose:s.car, distance:s.goal.left, goal:pilot.picked() };
    } else {
      gaps.push(now - previous);
      frames++;
    }
    previous = now;
    if (s.nInfer > lastInference) {
      lastInference = s.nInfer;
      inference.push(s.inferMs);
      capture.push(s.captureMs);
    }
    const distance = s.s - start.s;
    if (distance >= 4 && distance <= 60) {
      firstMoving ??= {wall:now, sim:s.t};
      lastMoving = {wall:now, sim:s.t};
    }
    if (!s.goal || s.goal.reached || s.resets || now - start.wall > 90000) {
      const wallSeconds = (now-start.wall)/1000, simSeconds = s.t-start.sim;
      const sorted = gaps.slice().sort((a,b) => a-b);
      const movingRate = firstMoving && lastMoving.wall > firstMoving.wall ?
        1000*(lastMoving.sim-firstMoving.sim)/(lastMoving.wall-firstMoving.wall) : null;
      window.__stationRun = {
        startPose:start.pose, goal:start.goal, plannedMeters:start.distance, distance, endPose:s.car,
        arrived:(!s.goal || s.goal.reached === true) && distance >= start.distance-3,
        wallSeconds, simSeconds, timeRatio:simSeconds/wallSeconds, movingRate, fps:frames/wallSeconds,
        p95FrameMs:sorted[Math.ceil(sorted.length*.95)-1], framesOver50ms:gaps.filter(g => g>50).length,
        nInfer:s.nInfer, decisionsPerSecond:s.nInfer/wallSeconds, medianInferenceMs:median(inference),
        medianCaptureMs:median(capture), backend:pilot.backend, proofOfTraffic:s.traffic, resets:s.resets,
        buffer:[window.__ctx.renderer.domElement.width,window.__ctx.renderer.domElement.height],
        errors:window.__errors,
      };
      return;
    }
    requestAnimationFrame(observe);
  }
  requestAnimationFrame(observe);
}

export async function realtimeRuns(browser, base, backend, baseline = null) {
  const runs = [];
  // Warm each version once, then alternate which version drives first in each pair.
  const schedule = baseline ? ['before','after','before','after','after','before','before','after']
    : ['quiet','busy','busy','quiet','quiet','busy'];
  for (const [index, entry] of schedule.entries()) {
    const crowd = baseline ? 'busy' : entry;
    const address = entry === 'before' ? baseline : base;
    const page = await browser.newPage(), errors = [];
    try {
      page.on('pageerror', e => errors.push(e.message));
      await page.evaluateOnNewDocument(observeDrive);
      const query = new URLSearchParams({town:'station', crowd, traffic:'1', q:'medium', ep:backend,
        ort:'node_modules/onnxruntime-web/dist/'});
      await page.bringToFront();
      await page.goto(address + '/?' + query, {waitUntil:'domcontentloaded'});
      await page.waitForFunction(() => window.__stationRun || window.__errors?.length, {timeout:180000});
      const run = await page.evaluate(() => window.__stationRun ?? {errors:window.__errors});
      assert.deepEqual(run.errors, []);
      assert.deepEqual(errors, []);
      assert.equal(run.backend, backend);
      assert(run.arrived && run.nInfer > 0 && run.resets === 0);
      if (runs.length) {
        assert.deepEqual(run.goal, runs[0].goal);
        assert.deepEqual(run.startPose, runs[0].startPose);
        assert.equal(run.plannedMeters, runs[0].plannedMeters);
      }
      console.log(entry, run.wallSeconds.toFixed(2),'wall s',run.simSeconds.toFixed(2),'town s',
        run.timeRatio.toFixed(3)+'x',run.fps.toFixed(1),'fps',run.decisionsPerSecond.toFixed(1),'decisions/s');
      runs.push({crowd, ...(baseline ? {version:entry, warmup:index < 2} : {}), ...run});
    } finally { await page.close(); }
  }
  return runs;
}
