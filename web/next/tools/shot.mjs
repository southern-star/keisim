// Pictures of KeiSim Next from headless Chrome.   usage: node tools/shot.mjs out-prefix 'js1' ['js2' ...] [--q "t=8"] [--size 1280x720] [--limit 60] [--live 1] [--vulkan 1]
// Each js runs in the page (async, KS = window.KS) and then a screenshot of the canvas is saved as out-prefix-<n>.png.
// --live 1: the page runs by itself in real time, as for a visitor.
// --vulkan 1: Chrome's Vulkan back end. Headless Chrome on Linux has no hardware WebGPU without it and the model then runs on
// the CPU (WASM); with it the model runs on the GPU, and drawing is slower (docs/other_city.md).
// The whole run stops by itself after --limit seconds.
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';
import { createServer } from './serve.mjs';
const A = process.argv.slice(2), opt = {}; const jobs = []; for (let i = 0; i < A.length; i++) if (A[i].startsWith('--')) opt[A[i].slice(2)] = A[++i]; else jobs.push(A[i]);
const out = jobs.shift(), [w, h] = (opt.size || '1280x720').split('x').map(Number), limit = Number(opt.limit || 60);
const exe = process.env.CHROME || ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/usr/bin/google-chrome', '/usr/bin/chromium'].find((p) => fs.existsSync(p));
const server = createServer(); await new Promise((r) => server.listen(0, '127.0.0.1', r));
const browser = await puppeteer.launch({ executablePath: exe, headless: true, protocolTimeout: limit * 1000, args: ['--enable-gpu', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--no-first-run', '--disable-extensions', `--window-size=${w},${h}`, ...(opt.vulkan ? ['--use-angle=vulkan', '--enable-features=Vulkan', '--disable-vulkan-surface'] : [])] });
let code = 0, broken = false; const dead = setTimeout(async () => { console.log(`stopped after ${limit} s`); browser.process()?.kill(); process.exit(2); }, limit * 1000);
try {
  const page = await browser.newPage(); await page.setViewport({ width: w, height: h }); const seen = new Set();
  page.on('console', (m) => { const t = m.text(); if (['error', 'warn', 'warning'].includes(m.type()) || opt.log) { const k = t.slice(0, 160); if (!seen.has(k) && seen.size < 14) { seen.add(k); console.log(`[${m.type()}] ${t.slice(0, 1800)}`); } } }); page.on('pageerror', (e) => { console.log('[pageerror]', String(e.stack || e).slice(0, 900)); broken = true; });
  const t0 = Date.now(); await page.goto(`http://127.0.0.1:${server.address().port}/next/index.html?${opt.live ? 'live=1' : 'test=1'}&w=${w}&h=${h}${opt.q ? '&' + opt.q : ''}`, { waitUntil: 'domcontentloaded' });
  while (!(await page.evaluate('!!(window.KS && window.KS.ready)'))) { if (broken || await page.evaluate("!!document.querySelector('#boot.err')")) throw new Error('the page did not start'); await new Promise((r) => setTimeout(r, 150)); } console.log(`ready in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  let n = 0; for (const js of jobs) { const r = await page.evaluate(`(async () => { ${js} })()`); if (r !== undefined && r !== null) console.log(JSON.stringify(r)); const f = `${out}-${n++}.png`; await page.screenshot({ path: f, clip: { x: 0, y: 0, width: w, height: h } }); }
} catch (e) { console.log('FAILED', String(e).slice(0, 600)); code = 1; } finally { clearTimeout(dead); await browser.close(); server.close(); }
process.exit(code);
