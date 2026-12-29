// How the city houses of the training town look: what their storeys are, which signs and shops they carry (ginza/front.js builds them).
import { rng } from '../../physics/noise.js';
import { CAFE, CURTAIN, FINS, GALLERY, JEWEL, LOBBY, MODE, PUNCHED, RIBBON, SLOTS } from '../ginza/kinds.js';
import { style } from '../ginza/front.js';
import { DAY, NIGHT } from './stock.js';

const WALLS = { [CURTAIN]: [[0.10, 0.12, 0.14], [0.16, 0.16, 0.16]], [RIBBON]: [[0.62, 0.60, 0.56], [0.50, 0.44, 0.36], [0.70, 0.69, 0.66], [0.38, 0.31, 0.25]], [PUNCHED]: [[0.52, 0.42, 0.32], [0.64, 0.61, 0.55], [0.38, 0.20, 0.14], [0.50, 0.50, 0.49], [0.70, 0.66, 0.58]], [FINS]: [[0.30, 0.25, 0.18], [0.46, 0.42, 0.35]], [SLOTS]: [[0.55, 0.52, 0.47], [0.24, 0.24, 0.25]] };
const KINDS = { avenue: [[RIBBON, 0.34], [PUNCHED, 0.64], [CURTAIN, 0.88], [FINS, 1]], dining: [[PUNCHED, 0.42], [RIBBON, 0.76], [SLOTS, 0.90], [CURTAIN, 1]] }, SHOPS = { dining: [[CAFE, 0.84], [GALLERY, 0.90], [-1, 1]], bars: [[CAFE, 0.74], [-1, 1]], avenue: [[MODE, 0.30], [CAFE, 0.56], [GALLERY, 0.80], [JEWEL, 0.86], [LOBBY, 1]], other: [[CAFE, 0.36], [MODE, 0.52], [GALLERY, 0.72], [-1, 1]] };

/** b: a house of plan.js */
export function look(b) {
  const r = rng(b.id * 613 + 17), night = b.street === 'dining' || b.street === 'bars', q = style(b), t = r(), kind = (KINDS[night ? 'dining' : b.street] || KINDS.avenue).find((k) => t < k[1])[0]; Object.assign(q, { kind, tint: WALLS[kind][Math.floor(r() * WALLS[kind].length)].map((c) => c * (0.85 + 0.3 * r())), tenant: q.n >= 2 && r() < (night ? 0.72 : b.main ? 0.42 : 0.35), lit: night ? 0.35 + 0.4 * r() : 0.12 + 0.35 * r() });
  b.prints = night ? NIGHT : DAY; b.shops = SHOPS[b.street] || SHOPS.other; b.night = night; return b;
}
