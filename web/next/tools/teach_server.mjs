// KeiSim Next as a camera for KeiSim's simulator: headless Chrome driven over stdin / stdout (keisim/render/next.py), to collect
// teaching material for KeiPilot (scripts/collect.py --renderer next).   usage: node tools/teach_server.mjs
// One JSON request per line on stdin, one JSON reply per line on stdout; everything else that is said goes to stderr:
//   {"id":1,"op":"town","seed":12,"junctions":[{"id":0,"green":15.1,"yellow":3,"allred":2,"offset":21.5,"phases":2},...]}
//       -> {"id":1,"ok":true,"ms":6100,"houses":[x,y,four corners,...],"people":204,"heads":[[junction,phase],...],"gl":"the graphics card"}
//   {"id":2,"op":"render","ego":[x,y,yaw,v,acceleration,sideways acceleration],"t":12.3,"offset":[m left,rad left,rad down],
//    "veh":[[id,x,y,yaw,L,W,H,r,g,b,kind,brake],...],"ped":[[id,x,y,yaw,height,phase,speed],...],"labels":true,
//    "reset":true,"light":{"sky":"night","road":"wet","hour":21.5,"folk":17}}      (reset: a new drive begins, under this light)
//       -> {"id":2,"ok":true,"views":[{"w":320,"h":160,"rgb":"<b64>","sem":"<b64>"},...],"lights":[2,0,...],"E":..,"mean":..,"tries":1,"ms":24}
//   {"id":3,"op":"quit"}
// Images: raw RGB and uint8 class ids (src/teach.js SEM), top row first: the wide camera, then the narrow one.
import readline from 'node:readline';
const say = (...a) => process.stderr.write(`[teach] ${a.join(' ')}\n`), reply = (o) => process.stdout.write(`${JSON.stringify(o)}\n`); console.log = say;
const { open } = await import('./page.mjs');

let app = null, town = null, light = null, lost = false;
async function load(q) {
  const t0 = Date.now(); if (app) await app.close(); app = null; lost = false;
  app = await open(`place=training&teach=1&seed=${q.seed}`, { limit: 2e6 /* s: no limit */, vulkan: false /* the model does not run in this one */, lost: () => { lost = true; }, size: [480, 270] }); town = q;
  const r = await app.page.evaluate((junctions) => window.KS.teach.town(junctions), q.junctions || []); const gl = await app.page.evaluate(() => { const c = window.KS.stage.r.getContext(), e = c.getExtension('WEBGL_debug_renderer_info'); return e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : ''; }); return { ...r, gl, ms: Date.now() - t0 };
}
async function render(q) {
  if (!town) throw new Error('no town loaded'); if (q.reset) light = q.light; if (lost) { say('the graphics card was taken away: opening the town once more'); await load(town); q = { ...q, reset: true, light }; }
  try { return await app.page.evaluate((o) => window.KS.teach.frame(o), q); } catch (e) { if (!lost) throw e; return render(q); }
}
reply({ id: 0, ok: true });
for await (const line of readline.createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  if (!line.trim()) continue; let q; try { q = JSON.parse(line); } catch { reply({ id: -1, ok: false, error: 'bad json' }); continue; }
  try { if (q.op === 'quit') { reply({ id: q.id, ok: true }); break; } if (q.op !== 'town' && q.op !== 'render') throw new Error(`unknown op ${q.op}`); reply({ id: q.id, ok: true, ...(await (q.op === 'town' ? load(q) : render(q))) }); }
  catch (e) { reply({ id: q.id, ok: false, error: String((e && e.message) || e).slice(0, 900) }); }
}
if (app) await app.close(); process.exit(0);
