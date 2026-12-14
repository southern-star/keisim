import assert from 'node:assert/strict';

// Observe the page's first live frame through passage of the frontage marker.
// No stepping, GPU readback benchmarks or pauses during this run.
function observeDrive(entryRoute) {
  let start, previous, frames = 0, lastInference = 0, firstMoving, lastMoving;
  let entry, stopSign, lastBikeContacts = 0;
  const gaps = [], inference = [], capture = [];
  const median = xs => xs.slice().sort((a,b) => a-b)[Math.floor(xs.length/2)];
  function observe(now) {
    const pilot = window.__pilot;
    if (!pilot) { requestAnimationFrame(observe); return; }
    const s = pilot.state();
    if (!start) {
      start = { wall:now, sim:s.t ?? 0, s:s.s, pose:s.car, distance:s.goal.left, goal:pilot.picked() };
      if (entryRoute) {
        const decision = pilot.nav.nextDecision();
        stopSign = window.__ctx.town.data.stop_signs.find(sign => sign.lane === decision.lane.id);
        if (!stopSign || decision.turn !== 'left') throw Error('Expected a signed left turn into the rotary');
        entry = { junction:decision.junction, lane:decision.lane.id, exitS:decision.sOut,
          minSpeedBeforeLine:null, stoppedBeforeLine:false, merged:false, bikeContacts:[] };
      }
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
    if (entry && s.traffic?.bikes?.contacts > lastBikeContacts) {
      lastBikeContacts = s.traffic.bikes.contacts;
      const near = pilot.traffic.riders.reduce((a,b) =>
        Math.hypot(b.x-s.car.x,b.y-s.car.y) < Math.hypot(a.x-s.car.x,a.y-s.car.y) ? b : a);
      entry.bikeContacts.push({t:s.t, distance, car:{...s.car},
        nearestRider:{id:near.id, x:near.x, y:near.y, yaw:near.yaw, v:near.v}});
    }
    if (entry && !entry.merged) {
      // The south approach points north. The post is abreast of the painted line.
      // Use the front bumper of the 4.5 m ego vehicle and the last 4 m before the line.
      const gap = stopSign.pole[1] - (s.car.y + 2.25 * Math.sin(s.car.yaw));
      if (gap >= 0 && gap <= 4 && s.s < entry.exitS) {
        entry.minSpeedBeforeLine = Math.min(entry.minSpeedBeforeLine ?? Infinity, s.car.v);
        if (s.car.v < .05) entry.stoppedBeforeLine = true;
      }
      if (s.s >= entry.exitS && s.car.x < -6 && Math.abs(s.car.y + 24) < 4) entry.merged = true;
    }
    if (distance >= 4 && distance <= 60) {
      firstMoving ??= {wall:now, sim:s.t};
      lastMoving = {wall:now, sim:s.t};
    }
    if (!s.goal || s.goal.reached || s.resets || now - start.wall > (entryRoute ? 150000 : 90000)) {
      const wallSeconds = (now-start.wall)/1000, simSeconds = s.t-start.sim;
      const sorted = gaps.slice().sort((a,b) => a-b);
      const movingRate = firstMoving && lastMoving.wall > firstMoving.wall ?
        1000*(lastMoving.sim-firstMoving.sim)/(lastMoving.wall-firstMoving.wall) : null;
      window.__stationRun = {
        startPose:start.pose, goal:start.goal, plannedMeters:start.distance, distance, endPose:s.car,
        // Both routes finish eastbound. Clearing a goal or resetting cannot by itself count.
        passedFrontage:!s.goal && !s.resets && distance >= start.distance-.01 &&
          s.car.x >= start.goal[0] && Math.abs(s.car.y-start.goal[1]) <= 3,
        ...(entry ? {entry} : {}),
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

export async function realtimeRuns(browser, base, backend, baseline = null, entryRoute = false) {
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
      await page.evaluateOnNewDocument(observeDrive, entryRoute);
      const query = new URLSearchParams({town:'station', crowd, traffic:'1', q:'medium', ep:backend,
        ort:'node_modules/onnxruntime-web/dist/'});
      if (entryRoute) query.set('stationRoute','entry');
      await page.bringToFront();
      await page.goto(address + '/?' + query, {waitUntil:'domcontentloaded'});
      await page.waitForFunction(() => window.__stationRun || window.__errors?.length, {timeout:210000});
      const run = await page.evaluate(() => window.__stationRun ?? {errors:window.__errors});
      assert.deepEqual(run.errors, []);
      assert.deepEqual(errors, []);
      assert.equal(run.backend, backend);
      console.log(entry, JSON.stringify({passed:run.passedFrontage, entry:run.entry, end:run.endPose, resets:run.resets,
        contacts:[run.proofOfTraffic.contacts,run.proofOfTraffic.peds.contacts,run.proofOfTraffic.bikes.contacts]}));
      assert(run.nInfer > 0);
      if (!entryRoute) assert(run.passedFrontage);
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
