// Told to both threads (print.js draws with the graphics card, which the builder's thread does not have).
import { BANDS, TALLS, TENANTS } from '../ginza/atlas.js';

/** Which of the prints belong to the bars and restaurants; the rest to the avenue and the other streets. [first, how many] */
export const NIGHT = { t: [0, 42], v: [0, 14], b: [0, 7] }, DAY = { t: [42, TENANTS - 42], v: [14, TALLS - 14], b: [7, BANDS - 7] };
