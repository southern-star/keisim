// Check the pilot's visible actors and model view in the same scene, without loading a driving model.
// Use software rendering by default for byte comparisons across graphics drivers.
//   node tools/actors_check.mjs [--gl hw]
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { frames, launch, serveTree } from './golden.mjs';

const gl = process.argv.indexOf('--gl');
const browser = await launch(gl < 0 ? 'soft' : process.argv[gl + 1]);
const server = serveTree(fileURLToPath(new URL('../', import.meta.url)));
try {
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const page = await browser.newPage(), errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const url = 'http://127.0.0.1:' + server.address().port;
  await page.goto(url + '/index.html?shot=1&ego=1&town=1000&only=actors&w=320&h=160');
  await page.waitForFunction(() => window.__ready === true);
  const origin = await page.evaluate(() => window.__town.origin);
  for (const q of frames(6, ...origin)) {
    const result = await page.evaluate((frame) => {
      const ctx = window.__ctx, actors = ctx.services.actors;
      ctx.mergeActors = true;
      // Rebuild the pools for the reference and then switch the same detailed models back and forth.
      ctx.carDetail = ctx.pedDetail = false;
      actors.view('main');
      const plain = window.__ego({ ...frame, reset: true });
      ctx.carDetail = true;
      ctx.pedDetail = 'walkers';
      const main = window.__ego({ ...frame, reset: true });
      const showing = (on) =>
        actors.cars.size === frame.veh.length && actors.peds.size === frame.ped.length && actors.bikes.size === frame.bike.length &&
        [...actors.cars.values()].every((s) => s.detail.visible === on && s.plain.visible !== on) &&
        [...actors.peds.values()].every((s) => s.detail.g.visible === on && s.plain.visible !== on) &&
        [...actors.bikes.values()].every((s) => s.clothes.length && s.clothes.every((m) => m.visible === on));
      const near = showing(true);
      actors.view('model');
      const model = window.__ego({ ...frame, reset: false });
      const hidden = showing(false);
      actors.view('main');
      const restored = showing(true);
      ctx.camera.position.x += 150;
      actors.view('main');
      const far = showing(false);
      ctx.camera.position.x -= 150;
      return {
        detail: near && restored && far && main.rgb !== plain.rgb,
        hidden, rgb: model.rgb === plain.rgb, labels: model.sem === plain.sem,
        errors: window.__errors,
      };
    }, q);
    assert.deepEqual(result, { detail: true, hidden: true, rgb: true, labels: true, errors: [] }, 'scene at t=' + q.t);
  }
  assert.deepEqual(errors, []);
  console.log('OK: 6 actor scenes, detail switching and matching model RGB and labels');
} finally {
  await browser.close();
  server.close();
}
