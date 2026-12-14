// Integration check for the night district. CHROME=/path/to/chrome node tools/neon_check.mjs
import assert from 'node:assert/strict';
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';
import { createServer } from './serve.mjs';

const executablePath = [process.env.CHROME, '/usr/bin/google-chrome', '/usr/bin/chromium',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  'C:/Program Files/Google/Chrome/Application/chrome.exe'].find(p => p && fs.existsSync(p));
assert(executablePath, 'Set CHROME to the Chromium executable');
const server = createServer();
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const url = 'http://127.0.0.1:' + server.address().port + '/?town=neon';
let browser;
try {
  browser = await puppeteer.launch({ executablePath, headless: true,
    args: ['--no-sandbox', '--enable-webgl', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
    defaultViewport: { width: 1024, height: 576 },
  });
  const page = await browser.newPage(), errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => {
    if (m.type() === 'error' && !m.text().startsWith('Failed to load resource:')) errors.push(m.text());
  });
  // Use the server's local three.js and system fonts. No model download.
  await page.setRequestInterception(true);
  page.on('request', r => r.url().startsWith('http://127.0.0.1:') || r.url().startsWith('data:')
    ? r.continue() : r.abort());
  page.setDefaultTimeout(120000);
  const frames = () => page.evaluate(() => new Promise(resolve =>
    requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))));
  const image = () => page.screenshot({ clip: {x: 0, y: 382, width: 1024, height: 110} });
  const checkErrors = async () => assert.deepEqual([...errors, ...await page.evaluate(() => window.__errors)], []);

  await page.goto(url, { waitUntil: 'load' });
  await page.waitForSelector('body.playing #nightPause');
  await page.keyboard.press('p');
  await frames();
  await checkErrors();
  assert.equal(await page.$eval('#nightPause', b => b.textContent), '再生');
  assert.equal(await page.$eval('#roadsel', s => s.value), '1');
  assert.equal(await page.evaluate(() => window.__town.views.length), 10);
  const wet = await image();
  if (process.argv.includes('--shots')) {
    fs.mkdirSync('shots', {recursive:true});
    await page.screenshot({ path: 'shots/neon-hud.png' });
  }
  await page.select('#roadsel', '0');
  await frames();
  assert.match(page.url(), /wet=0/);
  assert.ok(!Buffer.from(wet).equals(await image()), 'Wet and dry should look different');
  await page.select('#roadsel', '1');
  await frames();
  assert.ok(Buffer.from(wet).equals(await image()), 'A paused wet/dry/wet comparison must restore the road');
  for (const digit of ['2','3','4','5','6','7','8','9','0','1']) {
    await page.keyboard.press(digit);
    assert.equal(await page.$eval('#nightView', s => s.selectedIndex), (Number(digit)||10)-1);
  }
  await page.keyboard.press('p');
  assert.equal(await page.$eval('#nightPause', b => b.textContent), '一時停止');
  await page.keyboard.press('g');
  await frames();
  assert.equal(await page.$eval('#districtMap', el=>el.hidden),false);
  const tourTime = () => page.evaluate(() => window.__ctx.neon.tour.elapsed);
  assert.ok(await tourTime() > 0);
  await page.keyboard.press('p');
  if (process.argv.includes('--shots')) await page.screenshot({ path:'shots/neon-tour.png' });
  const pausedAt = await tourTime();
  await frames();
  assert.equal(await tourTime(), pausedAt);
  await page.click('#districtMap button[aria-label="西口高層街へ移動"]');
  assert.equal(await page.evaluate(() => window.__ctx.neon.tour.active), false);
  assert.equal(await page.$eval('#nightView', s=>s.selectedIndex),6);
  await frames();
  assert.equal(await page.$eval('#districtMap', el=>el.hidden),true);
  for(const hidden of [false,true]) {
    await page.keyboard.press('m');
    assert.equal(await page.$eval('#districtMap', el=>el.hidden),hidden);
  }
  await page.keyboard.press('p');
  if (process.argv.includes('--shots')) {
    await page.setViewport({width:390,height:750});
    await page.select('#nightView', '1');
    await frames();
    await page.screenshot({path:'shots/neon-mobile.png'});
  }
  await checkErrors();
  console.log('PASS walk, pause, road A/B, ten cameras, tour and district map');
  await page.setViewport({width: 480,height: 270});
  let dry;
  for (const wet of [0,1]) {
    await page.goto(url + '&shot=1&ego=1&w=320&h=160&wet=' + wet);
    await page.waitForFunction(() => window.__ready);
    await checkErrors();
    const result = await page.evaluate(async () => {
      const [x,y] = window.__town.junctions.find(j=>j.id === 12).pos;
      return await window.__ego({cam:{pos:[x,y-14,1.5],fwd:[0,1,-.08],vfov:58},t:36,labels:true,depth:true});
    });
    const labels = Buffer.from(result.sem,'base64'), depth = Buffer.from(result.dep,'base64');
    assert.equal(labels.length,320*160);
    assert.equal(depth.length,2*labels.length);
    assert.equal(Buffer.from(result.rgb,'base64').length,3*labels.length);
    const n = labels.filter(l => l === 1).length;
    const counts = Array(13).fill(0);
    for (const id of labels) counts[id]++;
    assert(n > 4000 && labels.includes(2) && labels.includes(3) && labels.includes(5),
      'Missing surface class, label histogram ' + counts.join(', '));
    for (let i=0;i<labels.length;i++) if (labels[i]===1) assert(depth.readUInt16LE(i*2)>0);
    if (!wet) {
      dry = result;
    } else {
      assert.ok(dry.sem===result.sem && dry.dep===result.dep, 'Wet altered geometry');
      assert.ok(dry.rgb!==result.rgb, 'Wet did not affect RGB');
    }
    if (wet) {
      const rig = await page.evaluate(async () => {
        const [x,y] = window.__town.junctions.find(j=>j.id === 12).pos;
        const cam = {pos:[x,y-14,1.5],fwd:[0,1,-.08],vfov:58};
        const output = await window.__ego({cam, t:36, labels:true, depth:true, cams:[
          {...cam,w:320,h:160}, {...cam,w:160,h:96,fwd:[.4,1,-.06],vfov:39},
        ]});
        return output.views;
      });
      assert.equal(rig.length,2);
      assert.ok(rig[0].sem === result.sem && rig[0].dep === result.dep);
      assert.equal(Buffer.from(rig[1].rgb,'base64').length,3*160*96);
      assert.ok(Buffer.from(rig[1].sem,'base64').includes(1));
      console.log('PASS two-camera rig');
    }
    await checkErrors();
    console.log('PASS car camera, wet=' + wet + ', road pixels=' + n);
  }
  await page.goto(url.replace('neon','1000')+'&shot=1&w=480&h=270');
  await page.waitForFunction(() => window.__ready);
  assert.equal(await page.evaluate(() => document.body.classList.contains('neon')), false);
  await checkErrors();
  console.log('PASS original town');
} finally {
  if (browser) await browser.close();
  server.close();
}
