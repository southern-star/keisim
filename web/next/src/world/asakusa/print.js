// What is printed in 浅草: the bands, plates and tall signs of its shops, the names over the streets, the lantern of 雷門. Every
// name of a shop is made up; what the shops in the video are called is not used, nor who gave the lantern. Drawn on the canvas of
// omori/print.js. No large pure red among the signs: KeiPilot has taken such a sign for a red light before. The bands are ordered as
// akasaka/names.js has them (places to eat, shops).
import { printAtlas as canvas } from '../omori/print.js';

const WH = '#f6f4ec';
const BAND = [['#1d1714', '#e9c98c', '天ぷら 川風', '昼 十一時より'], ['#efe7d5', '#33291f', '手打そば ひさご庵', ''], ['#27356a', '#f3ecd6', '染めと手ぬぐい あさぎ屋', ''], ['#f3ead2', '#7a3a18', '人形焼 福すずめ', '焼きたて'], ['#3a2418', '#f1ddb0', 'せんべい 米の音', '手焼き'], ['#e9f0ee', '#28607a', 'くすりの隅田堂', '処方せん受付'],
  ['#2c3b30', '#efe4c6', '釜めし 二天', ''], ['#f0e3da', '#7c3b4c', '着物レンタル 花しぐれ', '着付け 手ぶらで'], ['#e2b235', '#2e2210', '甘味処 小町', 'あんみつ 抹茶'], ['#24262a', '#e2ddd0', '傘と提灯 ともしや', ''], ['#54301f', '#f4e3c0', '洋食 銀のさじ', '昭和の味'], ['#dfe6df', '#2f5a3c', '茶舗 みどり香', ''],
  ['#1f2a3c', '#e6cf96', 'すき焼 牛の鈴', '二階 お座敷'], ['#efe9dc', '#4a3426', 'げた・ぞうり 三平', ''], ['#7b2f24', '#f3e4c4', '雷せんべい本舗 ごろごろ堂', ''], ['#f4f0e4', '#2a4d6e', 'おみやげ 川の町', 'TAX FREE']];
const PLATE = [['天ぷら', '川風'], ['着物', '花しぐれ'], ['鮨', '橋もと'], ['寄席', 'わらい亭'], ['喫茶', 'ロンド'], ['民宿', '隅の宿'], ['もんじゃ', 'へらや'], ['占い', '月見草'], ['居酒屋', 'ちょうちん'], ['整体', '下町堂'], ['HOTEL', 'Kawa'], ['焼鳥', 'とり吉'], ['内科', '川端医院'], ['歯科', 'ことり歯科'], ['カラオケ', 'うた舟'], ['麻雀', '四つ葉'], ['三味線', 'ばち音'], ['和菓子', '梅の舎'], ['写真館', 'はれの日'], ['ネイル', 'komachi'], ['書道', '墨の会'], ['税務', '橋場会計'], ['おでん', 'だるま'], ['珈琲', 'アンデス']];
const TALL = [['天ぷら', '川風', '#23262b', '#f0c98a'], ['着物', '花しぐれ', '#7c3b4c', WH], ['釜めし', '二天', '#f0ebdc', '#33422f'], ['すき焼', '牛の鈴', '#1f2a3c', '#e6cf96'], ['甘味', '小町', '#e2b235', '#3a2410'], ['HOTEL', 'カワ', '#22303c', '#dfe6ea'], ['商店街', 'オレンジ通り', '#1d4f86', WH], ['もんじゃ', 'へらや', '#54301f', '#f4e3c0'], ['寄席', 'わらい亭', '#efe6cf', '#5a2c18'], ['くすり', '隅田堂', '#e8f2f0', '#1d6a5a']];

export const printAtlas = () => canvas(8, { band: BAND, plate: PLATE, tall: TALL, more: ({ g, at, fill, text, down, disc, MIN, GO }) => {
  for (let i = 0; i < 4; i++) at(`b${12 + i}`, (w, h) => { const [bg, ink, s, sub] = BAND[12 + i]; fill(bg, 0, 0, w, h); text(s, sub ? w * 0.42 : w / 2, h / 2 + 3, 80, ink, { bold: 800, max: w * (sub ? 0.72 : 0.9), font: i % 2 ? GO : MIN }); if (sub) text(sub, w * 0.87, h / 2 + 3, 32, ink, { bold: 600, max: w * 0.22 }); });
  at('b2', (w, h) => { fill('#27356a', 0, 0, w, h); for (let i = 0; i < 30; i++) disc(i * 36 + 10, h - 6, 14, '#3d4f8c'); text('染めと手ぬぐい あさぎ屋', w / 2, h / 2 - 2, 78, '#f3ecd6', { bold: 800, font: MIN, max: w - 60 }); });
  at('r0', (w, h) => { fill('#1d4f86', 0, 0, w, h); fill('#e9f0f0', 0, h - 26, w, 8); text('洋品と帽子 マルカワ', w / 2, h / 2 - 8, 86, WH, { bold: 800, max: w - 70 }); });
  at('r1', (w, h) => { fill('#17130f', 0, 0, w, h); g.strokeStyle = '#c9a24a'; g.lineWidth = 10; g.strokeRect(14, 14, w - 28, h - 28); text('和菓子 梅の舎', w / 2, h / 2 + 2, 112, '#dfb95e', { bold: 800, font: MIN, max: w - 90 }); });
  at('r2', (w, h) => { fill('#f3f1e8', 0, 0, w, h); fill('#2f6f8c', 0, 0, w, 22); fill('#2f6f8c', 0, h - 22, w, 22); text('新仲見世', w / 2, h / 2 + 4, 138, '#23384a', { bold: 800, max: w - 80 }); });
  at('station', (w, h) => { fill('#16110d', 0, 0, w, h); text('伝 法 院 通 り', w / 2, h / 2 + 3, 88, '#ecd9a2', { bold: 800, font: MIN, max: w - 50 }); });
  at('name', (w, h) => { fill('#0e3f7e', 0, 0, w, h); text('雷門通り  Kaminarimon-dori', w / 2, h / 2 + 2, 40, WH, { max: w - 30 }); });
  [['b16', '#5d2436', '#f3e4c4', '甘納豆 ゆきの屋', '量り売り', MIN], ['b17', '#e8dfc8', '#22382c', '扇子と和紙 風待ち', '', MIN], ['b18', '#1f3b3a', '#efe2bf', 'どぜう鍋 柳ばし', '昼から', MIN], ['b19', '#efe3c4', '#6a2a1c', '江戸ガラス 灯り屋', '体験できます', GO]].forEach(([k, bg, ink, s, sub, font]) => at(k, (w, h) => { fill(bg, 0, 0, w, h); fill(ink, 0, h - 9, w, 3); text(s, sub ? w * 0.42 : w / 2, h / 2 + 2, h * 0.64, ink, { bold: 800, max: w * (sub ? 0.72 : 0.9), font }); if (sub) text(sub, w * 0.87, h / 2 + 2, h * 0.27, ink, { bold: 600, max: w * 0.22 }); }));
  at('v10', (w, h) => { fill('#efe6cf', 0, 0, w, h); g.strokeStyle = '#2a4d6e'; g.lineWidth = 6; g.strokeRect(8, 8, w - 16, h - 16); text('お茶', w / 2, 52, 38, '#2a4d6e'); down('みどり香', w / 2, 96, h - 24, 104, '#2a4d6e', { bold: 800, font: MIN, max: w - 24 }); });
  // curtains of shop doors: white on indigo, white on brown, black on cream
  [['n0', '#22305e', '#ece8dc', '御食事'], ['n1', '#5a3320', '#efe3c8', 'いらっしゃい'], ['n2', '#d9cfb6', '#2a2622', '味一筋']].forEach(([k, bg, ink, s]) => at(k, (w, h) => { fill(bg, 0, 0, w, h); disc(w * 0.13, h * 0.46, h * 0.26, ink); disc(w * 0.13, h * 0.46, h * 0.18, bg); text(s, w * 0.60, h * 0.50, h * 0.56, ink, { bold: 800, font: MIN, max: w * 0.62 }); for (let i = 1; i < 5; i++) { fill('rgba(0,0,0,.45)', w * i / 5 - 1, h * 0.24, 2, h); fill('rgba(0,0,0,.10)', w * i / 5 - w * 0.05, 0, w * 0.05, h); } }));
  // the board over the lantern: the name of the temple's hill, read from the right
  at('plaque', (w, h) => { fill('#12100e', 0, 0, w, h); ['山', '龍', '金'].forEach((s, i) => text(s, w * (0.19 + 0.31 * i), h / 2 + 2, h * 0.74, '#cda650', { bold: 900, font: MIN })); });
  // banners: yellow, purple, green
  at('guide', (w, h) => { [['#dba51d', '#3a2410', 'オレンジ通り'], ['#5b3f86', '#f3ecd6', '浅草 冬の市'], ['#2f5a3c', '#f3ecd6', 'ようこそ']].forEach(([bg, ink, s], i) => { const x = i * 160; fill(bg, x, 0, 160, h); disc(x + 80, 66, 40, ink); disc(x + 80, 66, 30, bg); fill(ink, x + 24, 124, 112, 3); down(s, x + 80, 138, h - 22, 46, ink, { bold: 800, font: GO }); }); });
  // the lantern: two black characters with a white edge on red
  at('notice', (w, h) => { fill('#b4301f', 0, 0, w, h); [['雷', h * 0.27], ['門', h * 0.74]].forEach(([s, y]) => { g.font = `900 176px ${MIN}`; g.textAlign = 'center'; g.textBaseline = 'middle'; g.lineJoin = 'round'; g.strokeStyle = '#f3ecdc'; g.lineWidth = 20; g.strokeText(s, w / 2, y); g.fillStyle = '#141210'; g.fillText(s, w / 2, y); }); });
  at('p5', (w, h) => { fill('#f1efe6', 0, 0, w, h); fill('#27506e', 0, 0, w, 40); text('お願い', w / 2, 22, 28, WH, { bold: 700 }); for (let i = 0; i < 6; i++) fill('#6a7076', 18, 62 + i * 26, w - 36 - (i * 37) % 50, 7); });
  at('p4', (w, h) => { fill('#f0e6cf', 0, 0, w, h); disc(w / 2, 92, 52, '#b45a34'); disc(w / 2 + 18, 82, 24, '#f2e8d0'); text('浅草 町あるき', w / 2, 186, 24, '#3a2418', { max: w - 16 }); });
} });
