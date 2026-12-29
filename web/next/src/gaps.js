// Where KeiPilot's cameras are shown another picture than the screen. Each of these is a debt: the model does not know the sight, so
// the simulator keeps it from the model's eyes. The aim is one picture for both. docs/camera_gaps.md says for each what the
// two pictures are, how the car drives without it, and what a model would have to learn for it to go.
// ?same=all in the address shows the cameras everything as it is, ?same=joints,leaves only these two (tools/gaps.mjs measures it).
// Whoever adds one: here, in that document, and nowhere else without gap().
export const GAPS = {
  sun: '日差しを弱める',               // the direct sun at 10 to 20 %
  shade: '舗装に落ちる影を薄くする',
  fog: '霧とかすみを消す',
  haze: '薄いもやを足す',
  wet: '路面の濡れを控えめにする',
  lamp: '車のライトを暗くする',
  air: '空中の雨粒・しぶき・落ち葉・ちりを消す',
  night: '夜の信号の手前を曇りの昼にする',
  heads: '信号機を2.2倍にする',
  green: '青信号の灯を暗くする',
  aside: '斜めから見える信号の灯を消す',
  leaves: '黄葉をくすませる',
  setts: '石畳と赤い舗装をアスファルトにする',
  joints: '橋の継ぎ目を消す',
};
// The training town (?place=training) has one picture for both from the start; there ?same=none brings the help back, for a comparison.
const Q = new URLSearchParams(globalThis.location?.search || ''), same = new Set((Q.get('same') ?? (Q.get('place') === 'training' ? 'all' : '')).split(',').filter((k) => k && k !== 'none'));
for (const k of same) if (k !== 'all' && !GAPS[k]) console.error(`[gaps] ?same=${k}: there is no such thing`);

/** Do the cameras get their own picture in this respect? */
export const gap = (id) => { if (!GAPS[id]) throw new Error(`gaps.js does not list ${id}`); return !same.has('all') && !same.has(id); };

const LIGHT = { sun: 'sun', fog: 'fog', paved: 'shade', wet: 'wet', lamp: 'lamp', haze: 'haze' }, closed = Object.keys(LIGHT).filter((k) => !gap(LIGHT[k]));
/** The light a town asks for its cameras (pilot.day, pilot.lowSun) without what is to be the same. */
export const seen = (light) => { if (!light || !closed.length) return light; const q = { ...light }; for (const k of closed) delete q[k]; return q; };
