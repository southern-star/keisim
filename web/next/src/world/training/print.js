// What is printed in the training town, on the canvas of 銀座 (ginza/atlas.js says where each thing lies): plates, tall signs, bands
// and boards. All names are made up. Unlike in 銀座 the colours are those of any Japanese street of bars: a good part of the
// signs is red, some are amber or green, as the lamps of a traffic light are. That is on purpose: KeiPilot is to learn to
// tell them apart. Which sign gets which colour comes from the number of the town.
import { printed } from '../../engine/bake.js';
import { rng } from '../../physics/noise.js';
import { BANDS, BOARDS, H, R, TALLS, TENANTS, W } from '../ginza/atlas.js';
import { NIGHT } from './stock.js';

const GO = '"Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans JP", sans-serif', MIN = '"Hiragino Mincho ProN", "Yu Mincho", "Noto Serif JP", serif', WH = '#f8f5ec', BK = '#151315';
const BARS = [['居酒屋', 'ほろ月'], ['焼鳥', '千羽灯'], ['炭火焼肉', '赤牛亭'], ['らーめん', '湯けむり軒'], ['カラオケ', 'うたの浜'], ['スナック', 'あじさい'], ['大衆酒場', 'よいどれ舟'], ['餃子', '三日月屋'], ['もつ鍋', 'ぐつぐつ'], ['ホルモン', '炎の輪'], ['串揚げ', 'からり庵'], ['海鮮', '沖の灯'], ['BAR', 'ねこの尾'], ['中華', '福来楼閣'], ['おでん', 'ゆげの道'], ['バル', 'トマト坂'], ['個室和食', '竹あかり'], ['手羽先', 'こけ太郎'], ['マッサージ', '足かる'], ['うどん', '月のうさぎ'], ['韓国料理', 'ハルの庭']];
const SHOPS = [['3F 歯科', 'しろくま歯科'], ['学習塾', '伸びる木'], ['英会話', 'ハロー橋'], ['司法書士', '杉の木事務所'], ['保険', 'あおぞら窓口'], ['眼科', 'ひばり眼科'], ['美容室', 'hair なぎ'], ['内科', '銀杏クリニック'], ['旅行', 'かもめ旅行社'], ['不動産', '町の鍵'], ['整骨院', 'せのび'], ['会計', '栗の実会計'], ['ダンス', 'STEP7']];
const TALL_N = [['居酒屋', 'ほろ月'], ['炭火焼肉', '赤牛亭'], ['らーめん', '湯けむり軒'], ['カラオケ', 'うたの浜'], ['焼鳥', '千羽灯'], ['大衆酒場', 'よいどれ舟'], ['ホルモン', '炎の輪'], ['海鮮', '沖の灯'], ['中華', '福来楼閣'], ['もつ鍋', 'ぐつぐつ'], ['串揚げ', 'からり庵'], ['餃子', '三日月屋'], ['スナック', 'あじさい'], ['韓国料理', 'ハルの庭']], TALL_D = [['銀行', '欅信用'], ['書店', '文の森'], ['薬', 'たんぽぽ薬局'], ['ホテル', '銀杏の宿'], ['めがね', 'ひとみや'], ['学習塾', '伸びる木'], ['和菓子', '花の輪'], ['靴', 'あゆみ堂'], ['文具', 'えんぴつ館'], ['喫茶', 'こもれび']];
const BAND_N = ['居酒屋 ほろ月', '炭火焼肉 赤牛亭', 'らーめん 湯けむり軒', '大衆酒場 よいどれ舟', 'カラオケ うたの浜', '焼鳥 千羽灯', '海鮮 沖の灯'], BAND_D = ['欅信用', 'たんぽぽ薬局', '文の森 書店', '喫茶 こもれび', '町のでんき あかり館'];
const RED = [['#c8151b', WH], ['#b80f16', '#ffdc4a'], [WH, '#c8151b'], ['#e3340f', WH], ['#ffd21e', '#b5121b'], ['#c8151b', '#fff3c0'], ['#8e0d18', '#ffd9a0']], AMBER = [['#f5a800', BK], ['#ffb91a', '#5a1208'], ['#ee7d00', WH]], GREEN = [['#0a8a48', WH], ['#05694a', '#e8f7d8']], CALM = [[WH, '#14427e'], [WH, BK], ['#14427e', WH], [BK, WH], ['#1b2a4a', '#e8d9a8'], ['#e9dcc0', '#3a1d10'], ['#3b2416', '#ffe6b8'], ['#0c5a74', WH]];
export const NAMES = [['銀杏大通り', 'Icho-odori'], ['中町通り', 'Nakamachi-dori'], ['学校通り', 'Gakko-dori'], ['西町通り', 'Nishimachi-dori'], ['環状通り', 'Kanjo-dori'], ['灯り横丁', '']];

/** seed: the number of the town. */
export const printAtlas = (seed, aniso = 8) => printed(W, H, (g) => draw(g, seed), aniso);
function draw(g, seed) {
  g.fillStyle = '#6a6a68'; g.fillRect(0, 0, W, H);
  const at = (k, f) => { const [x, y, w, h] = R[k]; g.save(); g.translate(x, y); g.beginPath(); g.rect(0, 0, w, h); g.clip(); f(w, h); g.restore(); }, fill = (col, x, y, w, h) => { g.fillStyle = col; g.fillRect(x, y, w, h); }, pick = (l, r) => l[Math.floor(r() * l.length)];
  const text = (s, x, y, px, col, { bold = 800, align = 'center', max, font = GO } = {}) => { g.font = `${bold} ${px}px ${font}`; g.textAlign = align; g.textBaseline = 'middle'; g.fillStyle = col; g.fillText(s, x, y, max); };
  const colours = (r, night) => { const q = r(); return pick(night ? (q < 0.48 ? RED : q < 0.62 ? AMBER : q < 0.70 ? GREEN : CALM) : q < 0.16 ? RED : q < 0.22 ? AMBER : q < 0.34 ? GREEN : CALM, r); }, inside = (i, [a, n]) => i >= a && i < a + n;
  for (let i = 0; i < TENANTS; i++) at(`t${i}`, (w, h) => { const r = rng(seed * 311 + i * 91 + 5), night = inside(i, NIGHT.t), L = night ? BARS : SHOPS, [kind, name] = L[(i + seed) % L.length], [bg, ink] = colours(r, night), f = r() < 0.4 ? MIN : GO; fill(bg, 0, 0, w, h); if (r() < 0.3) { g.strokeStyle = ink; g.lineWidth = 5; g.strokeRect(8, 8, w - 16, h - 16); } text(kind, w / 2, 44, 32, ink, { max: w - 50 }); text(name, w / 2, 108, name.length > 4 ? 46 : 62, ink, { max: w - 26, font: f }); });
  for (let i = 0; i < TALLS; i++) at(`v${i}`, (w, h) => { const r = rng(seed * 173 + i * 37 + 3), night = inside(i, NIGHT.v), L = night ? TALL_N : TALL_D, [kind, name] = L[(i - (night ? 0 : NIGHT.v[1])) % L.length], [bg, ink] = colours(r, night), f = r() < 0.4 ? MIN : GO; fill(bg, 0, 0, w, h); g.strokeStyle = ink; g.lineWidth = 6; if (r() < 0.4) g.strokeRect(9, 9, w - 18, h - 18); text(kind, w / 2, 62, kind.length > 3 ? 32 : 42, ink, { max: w - 22 }); const n = name.length, step = Math.min(168, (h - 150) / n); [...name].forEach((q, j) => text(q, w / 2, 150 + step * (j + 0.42), Math.min(136, step * 0.9), ink, { font: f })); });
  for (let i = 0; i < BANDS; i++) at(`b${i}`, (w, h) => { const r = rng(seed * 59 + i * 7 + 1), night = inside(i, NIGHT.b), s = night ? BAND_N[i] : BAND_D[i - NIGHT.b[1]], [bg, ink] = colours(r, night); fill(bg, 0, 0, w, h); g.letterSpacing = '12px'; text(s, w / 2, h / 2 + 4, 78, ink, { max: w - 120, font: r() < 0.4 ? MIN : GO }); g.letterSpacing = '0px'; });
  // the boards: made-up things
  const grad = (w, h, ...cs) => { const q = g.createLinearGradient(0, 0, w * 0.4, h); cs.forEach((col, i) => q.addColorStop(i / (cs.length - 1), col)); g.fillStyle = q; g.fillRect(0, 0, w, h); };
  const boards = [
    (w, h) => { grad(w, h, '#d8141c', '#8e0d18'); text('炭火焼肉', w / 2, h * 0.30, 92, '#ffdc4a'); text('赤牛亭', w / 2, h * 0.58, 150, WH, { font: MIN }); text('この先 灯り横丁', w / 2, h * 0.86, 52, WH); },
    (w, h) => { grad(w, h, '#0b4a8e', '#1f8ec2', '#a8e4ee'); text('かもめ旅行社', w / 2, h * 0.36, 84, WH); text('海の見える町へ', w / 2, h * 0.64, 58, WH, { font: MIN }); },
    (w, h) => { grad(w, h, '#ffe25a', '#f5a800'); text('うたの浜', w / 2, h * 0.38, 130, '#b5121b'); text('カラオケ 朝5時まで', w / 2, h * 0.72, 54, BK); },
    (w, h) => { grad(w, h, '#0a7a44', '#064a30'); text('たんぽぽ薬局', w / 2, h * 0.40, 88, WH); fill(WH, w / 2 - 20, h * 0.58, 40, 130); fill(WH, w / 2 - 65, h * 0.58 + 45, 130, 40); },
    (w, h) => { grad(w, h, '#f4e6c8', '#e8b86a'); text('欅信用', w / 2, h * 0.42, 130, '#14427e', { font: MIN }); text('町とともに、五十年。', w / 2, h * 0.74, 48, '#3a2410', { font: MIN }); }];
  for (let i = 0; i < BOARDS; i++) at(`a${i}`, boards[i]);
  at('taxi', (w, h) => { fill('#f4f1e4', 0, 0, w, h); text('TAXI', w / 2, h / 2 + 3, 54, '#1d2a6b'); }); for (const [k, a, b] of [['menu', '#201713', '#ffd9a0'], ['menu2', '#efe6d2', '#8e0d18']]) at(k, (w, h) => { fill(a, 0, 0, w, h); text('本日の一杯', w / 2, 24, 22, b, { font: MIN }); for (let i = 0; i < 4; i++) fill(b, 22, 46 + i * 17, 60 + (i * 37) % 44, 4); });
  NAMES.forEach(([a, b], i) => at(`street${i}`, (w, h) => { if (!b) { fill('#b80f16', 0, 0, w, h); g.letterSpacing = '26px'; text(a, w / 2 + 13, h / 2 + 4, 66, '#ffe9b0', { font: MIN }); g.letterSpacing = '0px'; return; } fill('#123a7c', 0, 0, w, h); text(a, w / 2, 34, 42, WH); text(b, w / 2, 72, 22, WH, { bold: 500 }); }));
}
