// The app in a Chrome of its own, for lost_check.mjs and whatever else looks at it from outside.
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';
import { createServer } from './serve.mjs';
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

/** Switches of Chrome for its Vulkan back end, for a Chrome without a window on Linux. Without the first three it has no WebGPU on the graphics card, and KeiPilot runs on
 *  the CPU. But with them it cannot put its pages together on the card. It comes to that at a page's first picture, changes over to doing it on the CPU, and throws away every
 *  WebGL context made by then, with all that the app has drawn into its textures. The forest and いろは坂 make theirs before the first picture: they stood without trees. The
 *  towns wait for their map and make it later (大森 did not when three of them started at once). The last switch says from the beginning what it comes to anyway.
 *  The app has learnt since to draw everything once more (stage.js). But until it has, its pictures are empty, so that nothing is measured with a page that has lost its context. */
export const VULKAN = ['--use-angle=vulkan', '--enable-features=Vulkan', '--disable-vulkan-surface', '--disable-gpu-compositing'];

/** Opens the page and waits until the world is there. query: what comes after test=1 and the size; limit: s after which
 *  everything is stopped, late() is called before; lost: what to do when the page loses its WebGL context later on (without it: everything is stopped); server: another one than the usual; tools: functions of this side that the
 *  page can call; size: of its picture; vulkan: false where the model does not run. -> {page, close(), s: s since the start}. */
export async function open(query, { limit, late = () => {}, lost = null, server = createServer(), tools = {}, size: [w, h] = [480, 270], vulkan = process.platform === 'linux' }) {
  const t0 = Date.now(), s = () => (Date.now() - t0) / 1000, exe = process.env.CHROME || ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/usr/bin/google-chrome', '/usr/bin/chromium'].find((p) => fs.existsSync(p)); if (!server.listening) await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const browser = await puppeteer.launch({ executablePath: exe, headless: true, protocolTimeout: limit * 1000, args: ['--enable-gpu', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--no-first-run', '--disable-extensions', `--window-size=${w},${h}`, ...(vulkan ? VULKAN : [])] });
  const dead = setTimeout(() => { late(); browser.process()?.kill(); process.exit(2); }, limit * 1000), close = async () => { up = false; clearTimeout(dead); await browser.close(); server.close(); }; let broken = null, n = 0, up = false;
  const gone = () => { broken = 'Chrome has taken the graphics card away from the page (the WebGL context is lost): its pictures are empty until the app has drawn everything once more'; if (!up) return; if (lost) return lost(); console.log(`FAILED ${broken}. Start the same command again`); browser.process()?.kill(); process.exit(1); };
  try {
    const page = await browser.newPage(); await page.setViewport({ width: w, height: h }); await page.evaluateOnNewDocument(() => { let s = 1; Math.random = () => { s = Math.imul(s, 48271) % 2147483647; s = s < 0 ? s + 2147483647 : s; return s / 2147483647; }; });      // the plants grow alike on every start
    page.on('console', (m) => { const t = m.text(); if (t.includes('Context Lost')) gone(); if (['error', 'warn', 'warning'].includes(m.type()) && !/ReadPixels|serialize Texture|GPU stall|powerPreference/.test(t) && n++ < 8) console.log(`[${m.type()}] ${t.slice(0, 400)}`); }); page.on('pageerror', (e) => { broken = String(e.stack || e).slice(0, 900); });
    for (const [k, f] of Object.entries(tools)) await page.exposeFunction(k, f); await page.goto(`http://127.0.0.1:${server.address().port}/next/index.html?test=1&w=${w}&h=${h}&intro=0&view=driver&${query}`, { waitUntil: 'domcontentloaded' });
    while (!(await page.evaluate('!!(window.KS && window.KS.ready)'))) { if (broken || await page.evaluate("!!document.querySelector('#boot.err')")) throw new Error(broken || await page.evaluate("document.querySelector('#boot .what').textContent")); await wait(150); } if (broken) throw new Error(broken); up = true; return { page, close, s };
  } catch (e) { await close(); throw e; }
}
