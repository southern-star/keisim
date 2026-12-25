// What is printed in 赤坂: the bands, plates and tall signs of its shops, banners of the streets. Every name is made up; what the
// shops in the video are called is not used. Drawn on the canvas of omori/print.js. No large pure red: KeiPilot has taken
// such a sign for a red light before.
import { printAtlas as canvas } from '../omori/print.js';

const WH = '#f6f4ec', BK = '#1a1a1c';
const BAND = [['#2a1c14', '#f0d8a4', '炭火焼 かがり亭', '個室 宴会'], ['#1b2430', '#e9c477', '肉と葡萄酒 灯', '二階席あり'], ['#f3f1ea', '#2b6a48', 'mini mart ミナモ', ''], ['#ece4d2', '#2a241c', '手打そば 野分', '昼 十一時半'], ['#c9651f', WH, '餃子と麦酒 まる福', '昼から営業'], ['#eef3f5', '#1c5c8e', 'ひなた薬局', '処方せん受付'],
  ['#16324a', '#f3efe2', '海鮮酒場 沖つ波', '産地直送'], ['#e7b62e', '#33240f', 'なんでも蔵', '毎日がお買得'], ['#23432f', '#f0e6c8', '韓国家庭料理 ソウルの庭', ''], ['#26282c', '#e6e1d4', 'HAIR & SPA hinode', ''], ['#5c2c1b', '#f6e5c2', '中華そば 山ぶき', '自家製麺'], ['#f1eee6', '#7a4a86', '花と贈りもの つゆくさ', ''],
  ['#121315', '#d9b36a', '鮨 はま千', ''], ['#2a66a4', WH, '本と文具 坂の途中', ''], ['#e9e0cf', '#8a3b22', 'スパイスカレー 十三番地', 'テイクアウト'], ['#dfe9e4', '#205a50', '眼鏡 レンズ舎', '']];
const PLATE = [['個室和食', 'つきのや'], ['BAR', 'Blue Hour'], ['焼鳥', '鳥ごよみ'], ['韓国料理', 'ソウルの庭'], ['しゃぶしゃぶ', '白だし'], ['カラオケ', 'こだま'], ['クラブ', '夜の音'], ['整体', 'ゆるり'], ['鉄板焼', '桐火'], ['スナック', 'すみれ'], ['もつ鍋', '博多路'], ['ワイン', 'Cave 7'], ['小料理', 'たまき'], ['麻雀', '東南荘'], ['歯科', 'かえで歯科'], ['酒場', '二軒目'], ['薬膳鍋', '火の香'], ['占い', '星読み'], ['牛たん', 'あずま'], ['ジャズ', 'Room 32'], ['串揚げ', '十二本'], ['ネイル', 'coral'], ['鍼灸', 'はり灸 泉'], ['珈琲', '坂上焙煎']];
const TALL = [['焼肉', '牛の刻', '#23262b', '#f0b04a'], ['中華', '山ぶき', '#c8641e', WH], ['酒場', '沖つ波', '#f0ebdc', '#1d3c56'], ['カラオケ', 'こだま', '#4a2a6a', '#f5dc7a'], ['牛丼', 'どんぶり屋', '#dd7f1c', '#2a1608'], ['鍋', '火の香', '#5a2418', '#f6e3bf'], ['韓国料理', 'ソウルの庭', '#1f5a44', WH], ['麺', '坂道らーめん', '#efe6cf', '#7a2f18'], ['くすり', 'ひなた薬局', '#e8f2f0', '#1d6a5a'], ['BAR', '十三夜', '#141820', '#cfd8e2']];

/** The banners of the three streets lie side by side where 大森 has its map. */
export const printAtlas = () => canvas(8, { band: BAND, plate: PLATE, tall: TALL, more: ({ g, at, fill, text, down, disc, MIN, GO }) => {
  for (let i = 0; i < 4; i++) at(`b${12 + i}`, (w, h) => { const [bg, ink, s, sub] = BAND[12 + i]; fill(bg, 0, 0, w, h); text(s, sub ? w * 0.42 : w / 2, h / 2 + 3, 80, ink, { bold: 800, max: w * (sub ? 0.72 : 0.9), font: i % 2 ? GO : MIN }); if (sub) text(sub, w * 0.87, h / 2 + 3, 32, ink, { bold: 600, max: w * 0.22 }); });
  at('b2', (w, h) => { fill('#f3f1ea', 0, 0, w, h); fill('#2f7d52', 0, 0, w, 20); fill('#d99a2c', 0, h - 26, w, 12); fill('#2f7d52', 0, h - 14, w, 14); text('mini mart ミナモ', w / 2, h / 2, 74, '#2b5a40', { bold: 800 }); });
  at('guide', (w, h) => { [['#8fc3dc', '#f7fbfc', 'みすじ通り', '#3f7f9e'], ['#e38a1f', WH, '一ツ木通り', '#b95f12'], ['#efc336', '#1c3f78', '赤坂通り', '#1c3f78']].forEach(([bg, ink, s, line], i) => { const x = i * 160; fill(bg, x, 0, 160, h); fill(line, x, 0, 160, 22); fill(line, x, h - 22, 160, 22); disc(x + 80, 66, 26, ink); disc(x + 80, 66, 15, bg); down(s, x + 80, 106, h - 34, 50, ink, { bold: 800 }); }); });
  at('r0', (w, h) => { fill('#1f5fa3', 0, 0, w, h); fill('#e9f0f6', 0, h - 26, w, 8); text('すまいの相談 みなとの窓', w / 2, h / 2 - 8, 74, WH, { bold: 800, max: w - 70 }); });
  at('r1', (w, h) => { const q = g.createLinearGradient(0, 0, w, h); q.addColorStop(0, '#2b1c5a'); q.addColorStop(0.5, '#a03a78'); q.addColorStop(1, '#e08a34'); g.fillStyle = q; g.fillRect(0, 0, w, h); text('カラオケ こだま', w / 2, h / 2 + 2, 106, '#fdf3cf', { bold: 800, max: w - 60 }); });
  at('r2', (w, h) => { fill('#e8e6e0', 0, 0, w, h); fill('#3b6ea5', 0, h - 40, w, 40); text('工事中 ご協力お願いします', w / 2, h / 2 - 20, 58, '#30465a', { bold: 700, max: w - 80 }); });
  at('station', (w, h) => { fill('#23282e', 0, 0, w, h); text('一ツ木通り', w / 2, h / 2 + 3, 82, '#eef0ee', { bold: 700 }); });
  at('name', (w, h) => { fill('#0e3f7e', 0, 0, w, h); text('赤坂通り  Akasaka-dori', w / 2, h / 2 + 2, 42, WH, { max: w - 30 }); });
  at('park_yellow', (w, h) => { fill('#efc42e', 0, 0, w, h); text('P 坂下パーキング', w / 2, 56, 60, '#23304a', { bold: 800, max: w - 40 }); fill('#23304a', 24, 100, w - 48, 5); text('20分', w * 0.24, 172, 60, '#8a4a1c', { bold: 800 }); text('400円', w * 0.66, 174, 108, '#8a4a1c', { bold: 800, max: w * 0.6 }); });
  at('p4', (w, h) => { fill('#e9eff2', 0, 0, w, h); disc(w / 2, 92, 52, '#3f8fb0'); disc(w / 2 + 18, 82, 24, '#f2e8d0'); text('通りの清掃日', w / 2, 186, 24, '#1f3a4a', { max: w - 16 }); });
} });
