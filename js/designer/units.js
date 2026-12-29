/* Lengths: everything is stored in millimetres and shown in the chosen unit. */

import { UNIT_MM } from '../util.js';

export const IN = UNIT_MM.in;

/** Read a typed length into mm. Accepts decimals, fractions and mixed numbers
 *  ("3.5", "7/16", "3 1/2", "3-1/2") with an optional unit that overrides the
 *  current one ("40mm", `2"`). Returns NaN if it is not a length. */
export function parseLen(text, unit) {
  const m = String(text).trim().toLowerCase()
    .match(/^([+-]?)(?:(\d+)[\s-]+(\d+)\/(\d+)|(\d+)\/(\d+)|(\d+\.?\d*|\.\d+))\s*(mm|cm|in|["″”])?$/);
  if (!m) return NaN;
  const [, sign, whole, n1, d1, n2, d2, dec, suffix] = m;
  const value = whole !== undefined ? +whole + n1 / d1 : n2 !== undefined ? n2 / d2 : +dec;
  const mm = value * (UNIT_MM[suffix || unit] || IN);
  return isFinite(mm) ? (sign === '-' ? -mm : mm) : NaN;
}

/** Bare number in the given unit, trimmed of trailing zeros. */
export const lenValue = (mm, unit) =>
  String(+(mm / UNIT_MM[unit]).toFixed(unit === 'in' ? 3 : 1) || 0);

/** Number with its unit, for labels. */
export const fmtLen = (mm, unit) => lenValue(mm, unit) + (unit === 'in' ? '″' : ' ' + unit);
