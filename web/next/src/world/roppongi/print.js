// What is printed in 六本木: the bands, plates and tall signs of its shops, the banners of けやき坂, a large screen. Every name is
// made up; what the houses in the videos are called is not used. Drawn on the canvas of omori/print.js. No large pure red:
// KeiPilot has taken such a sign for a red light before. The bands are ordered as akasaka/names.js has them (places to eat, shops).
import { printAtlas as canvas } from '../omori/print.js';

const WH = '#f6f4ec';
const BAND = [['#1d1714', '#e9c98c', '炭火と塩 ほむら坂', '個室 三階'], ['#202a33', '#f0d9a2', '葡萄酒食堂 くだり坂', '昼 夜'], ['#eef1f0', '#24606e', 'corner mart ソラマメ', ''], ['#efe7d5', '#33291f', '蕎麦 つづら', '昼 十一時'], ['#b9601f', WH, '麦酒と串 ろくの字', '朝まで営業'], ['#f0f4f5', '#2a6a9a', 'さかうえ薬局', '処方せん受付'],
  ['#17354a', '#f2eee0', '魚と酒 しおさい', '豊洲直送'], ['#e2b235', '#2e2210', 'なんでも堂', '深夜まで'], ['#27402f', '#efe4c6', 'タイ料理 バナナの木', ''], ['#24262a', '#e2ddd0', 'HAIR salon kudari', ''], ['#54301f', '#f4e3c0', '中華そば 月の坂', '自家製麺'], ['#f2efe7', '#6a5a8a', '花屋 あさがお', ''],
  ['#111214', '#d5b26c', '鮨 いちょう', ''], ['#2b5f94', WH, '洋書と文具 頁の間', ''], ['#eadfcb', '#83431f', '珈琲 坂の途中', '持ち帰り'], ['#dde7e6', '#235a58', '眼鏡 まるめがね', '']];
const PLATE = [['BAR', 'Slope 6'], ['個室和食', 'ほむら坂'], ['JAZZ', 'Night Owl'], ['鉄板焼', '桐の間'], ['CLUB', 'Lantern'], ['韓国料理', 'マダン'], ['ワイン', 'くだり坂'], ['カラオケ', 'うたの丘'], ['しゃぶしゃぶ', '白つゆ'], ['整体', 'ほぐし庵'], ['DINING', 'Harbor'], ['焼肉', '牛の刻'], ['クリニック', '坂上内科'], ['歯科', 'しろ歯科'], ['シーシャ', 'Mist'], ['麻雀', '六萬荘'], ['小料理', 'ゆう子の台所'], ['LIVE', 'Room 6'], ['占い', '星の部屋'], ['ネイル', 'mikan'], ['英会話', 'Hello Hill'], ['法律事務所', '三番町'], ['ジム', 'Lift Up'], ['珈琲', '坂の途中']];
const TALL = [['焼肉', '牛の刻', '#23262b', '#f0b04a'], ['中華', '月の坂', '#b9601f', WH], ['酒場', 'しおさい', '#f0ebdc', '#1d3c56'], ['カラオケ', 'うたの丘', '#3f2f72', '#f5dc7a'], ['BAR', 'Slope 6', '#141820', '#cfd8e2'], ['鍋', '白つゆ', '#4f2a1c', '#f6e3bf'], ['タイ料理', 'バナナの木', '#1f5a44', WH], ['麺', '月の坂', '#efe6cf', '#7a3a18'], ['くすり', 'さかうえ薬局', '#e8f2f0', '#1d6a5a'], ['JAZZ', 'Night Owl', '#1c2a44', '#e8d9a8']];

export const printAtlas = () => canvas(8, { band: BAND, plate: PLATE, tall: TALL, more: ({ g, at, fill, text, down, disc, MIN, GO }) => {
  for (let i = 0; i < 4; i++) at(`b${12 + i}`, (w, h) => { const [bg, ink, s, sub] = BAND[12 + i]; fill(bg, 0, 0, w, h); text(s, sub ? w * 0.42 : w / 2, h / 2 + 3, 80, ink, { bold: 800, max: w * (sub ? 0.72 : 0.9), font: i % 2 ? GO : MIN }); if (sub) text(sub, w * 0.87, h / 2 + 3, 32, ink, { bold: 600, max: w * 0.22 }); });
  at('b2', (w, h) => { fill('#eef1f0', 0, 0, w, h); fill('#2f7d8c', 0, 0, w, 18); fill('#d9a53c', 0, h - 24, w, 10); fill('#2f7d8c', 0, h - 14, w, 14); text('corner mart ソラマメ', w / 2, h / 2, 74, '#24606e', { bold: 800 }); });
  // three dark banners side by side where 大森 has its map: leaves, a slope, a winter star
  at('guide', (w, h) => { [['#191c22', '#d8c48c', '冬の並木'], ['#26201c', '#e4dccb', '坂の灯り'], ['#1c2620', '#cbd6b8', '街の庭']].forEach(([bg, ink, s], i) => { const x = i * 160; fill(bg, x, 0, 160, h); fill(ink, x + 24, 26, 112, 3); for (let k = 0; k < 7; k++) disc(x + 34 + (k * 47) % 100, 56 + (k * 29) % 66, 4 + (k % 3) * 3, ink); down(s, x + 80, 158, h - 34, 44, ink, { bold: 600, font: MIN }); }); });
  at('r0', (w, h) => { fill('#28555f', 0, 0, w, h); fill('#e9f0f0', 0, h - 26, w, 8); text('すまいと街の相談室', w / 2, h / 2 - 8, 74, WH, { bold: 800, max: w - 70 }); });
  at('r1', (w, h) => { const q = g.createLinearGradient(0, 0, w, h); q.addColorStop(0, '#1c2a52'); q.addColorStop(0.5, '#5a4a8c'); q.addColorStop(1, '#c08a4a'); g.fillStyle = q; g.fillRect(0, 0, w, h); text('カラオケ うたの丘', w / 2, h / 2 + 2, 106, '#fdf3cf', { bold: 800, max: w - 60 }); });
  at('r2', (w, h) => { fill('#e8e6e0', 0, 0, w, h); fill('#3b6ea5', 0, h - 40, w, 40); text('工事中 ご協力お願いします', w / 2, h / 2 - 20, 58, '#30465a', { bold: 700, max: w - 80 }); });
  at('station', (w, h) => { fill('#23282e', 0, 0, w, h); text('坂の街', w / 2, h / 2 + 3, 82, '#eef0ee', { bold: 700 }); });
  at('name', (w, h) => { fill('#0e3f7e', 0, 0, w, h); text('外苑東通り  Gaien-higashi-dori', w / 2, h / 2 + 2, 38, WH, { max: w - 30 }); });
  // the large screen: an evening sea, nothing written on it
  at('park_yellow', (w, h) => { const q = g.createLinearGradient(0, 0, 0, h); q.addColorStop(0, '#2c5f9e'); q.addColorStop(0.55, '#9cc4dc'); q.addColorStop(0.56, '#2f7fa0'); q.addColorStop(1, '#0f3350'); g.fillStyle = q; g.fillRect(0, 0, w, h); disc(w * 0.72, h * 0.34, 26, '#f7efcf'); for (let i = 0; i < 40; i++) fill('rgba(230,240,240,.35)', (i * 137) % w, h * 0.58 + (i * 31) % (h * 0.4), 20 + (i * 13) % 40, 2); });
  at('p4', (w, h) => { fill('#e9eff2', 0, 0, w, h); disc(w / 2, 92, 52, '#3f7f8f'); disc(w / 2 + 18, 82, 24, '#f2e8d0'); text('坂のある街', w / 2, 186, 24, '#1f3a4a', { max: w - 16 }); });
} });
