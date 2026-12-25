// What is printed in 丸の内: the blue signs over 永代通り (streets and gates as the map names them), the plates of a bus stop. Drawn on
// the canvas of omori/print.js; no shop has a name here.
import { printAtlas as canvas } from '../omori/print.js';

const WH = '#f4f6f8', BLUE = '#1b4fa0';
export const printAtlas = () => canvas(8, { more: ({ g, at, fill, text, disc }) => {
  const arrow = (x0, y0, x1, y1, w = 20) => { const a = Math.atan2(y1 - y0, x1 - x0), t = w * 1.25; g.strokeStyle = g.fillStyle = WH; g.lineWidth = w; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); g.beginPath(); g.moveTo(x1 + Math.cos(a) * t * 1.5, y1 + Math.sin(a) * t * 1.5); g.lineTo(x1 - Math.sin(a) * t, y1 + Math.cos(a) * t); g.lineTo(x1 + Math.sin(a) * t, y1 - Math.cos(a) * t); g.fill(); };
  at('guide', (w, h) => { fill(BLUE, 0, 0, w, h); g.strokeStyle = WH; g.lineWidth = 6; g.strokeRect(10, 10, w - 20, h - 20); arrow(w / 2, h - 34, w / 2, 118); arrow(w / 2, 222, 112, 222); arrow(w / 2, 222, w - 112, 222); text('大手門', w / 2, 62, 50, WH, { bold: 700 }); text('日比谷', 104, 288, 46, WH, { bold: 700 }); text('竹橋', w - 104, 288, 46, WH, { bold: 700 }); text('内堀通り', 104, 160, 32, WH); });
  at('s0', (w, h) => { fill(BLUE, 0, 0, w, h); g.strokeStyle = WH; g.lineWidth = 5; g.strokeRect(8, 8, w - 16, h - 16); text('内堀通り', w / 2, 74, 58, WH, { bold: 700 }); text('Uchibori-dori', w / 2, 124, 26, WH); text('祝田橋  国会', w / 2 + 30, 180, 40, WH, { bold: 700 }); arrow(92, 180, 54, 180, 13); });
  at('stopname', (w, h) => { fill('#f3f4f1', 0, 0, w, h); fill('#2a7f8c', 0, 0, w, 46); disc(w / 2, 100, 34, '#2a7f8c'); text('B', w / 2, 102, 46, WH, { bold: 800 }); text('行幸通り', w / 2, 184, 46, '#22343a', { bold: 800, max: w - 24 }); });
  at('p4', (w, h) => { const q = g.createLinearGradient(0, 0, 0, h); q.addColorStop(0, '#c9d9e4'); q.addColorStop(1, '#f3ead6'); g.fillStyle = q; g.fillRect(0, 0, w, h); disc(w / 2, 96, 44, '#e2b34a'); fill('#6d7f6a', 0, 150, w, 30); text('冬の庭園さんぽ', w / 2, 208, 22, '#33433d', { max: w - 14 }); });
} });
