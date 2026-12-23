/** Port of fetalguard/signal/preprocess.py and quality.py. Checked against Python in web/tests/parity. */
import { type Arr, isNum, median, rollMean, rollQuantile, runs } from './util'

export const FS = 4
export const OK = 0, INTERPOLATED = 1, MISSING = 2, OUT_OF_RANGE = 3, SPIKE = 4, MHR = 5
const MAX_GAP_S = 15

/** Resample to 4 Hz: block means for whole-number ratios, otherwise linear interpolation that keeps gaps. */
export function resample(x: Arr, fsIn: number, fsOut = FS): Arr {
  if (fsIn === fsOut || !x.length) return x.slice()
  const ratio = fsIn / fsOut
  if (ratio > 1 && Math.abs(ratio - Math.round(ratio)) < 1e-9) {
    const k = Math.round(ratio), out = new Float64Array(Math.floor(x.length / k))
    for (let i = 0; i < out.length; i++) {
      let s = 0, c = 0
      for (let j = i * k; j < (i + 1) * k; j++) if (isNum(x[j])) { s += x[j]; c++ }
      out[i] = c ? s / c : NaN
    }
    return out
  }
  const good: number[] = []
  x.forEach((v, i) => { if (isNum(v)) good.push(i) })
  const out = new Float64Array(Math.floor(((x.length - 1) / fsIn) * fsOut) + 1).fill(NaN)
  if (good.length < 2) return out
  let g = 0
  for (let i = 0; i < out.length; i++) {
    const pos = (i / fsOut) * fsIn
    const near = Math.min(x.length - 1, Math.max(0, Math.round(pos)))
    if (!isNum(x[near])) continue
    while (g < good.length - 2 && good[g + 1] < pos) g++
    const a = good[g], b = good[g + 1]
    out[i] = pos <= a ? x[a] : pos >= b ? x[b] : x[a] + ((x[b] - x[a]) * (pos - a)) / (b - a)
  }
  return out
}

function fillShortGaps(x: Arr, code: Int8Array) {
  const limit = Math.round(MAX_GAP_S * FS), n = x.length
  for (const [a, b] of runs(n, (i) => !isNum(x[i]))) {
    if (a === 0 || b === n || b - a > limit) continue
    const lo = x[a - 1], hi = x[b], m = b - a + 1
    for (let i = a; i < b; i++) { x[i] = lo + ((hi - lo) * (i - a + 1)) / m; code[i] = INTERPOLATED }
  }
}

function removeSpikes(x: Arr, code: Int8Array) {
  const n = x.length
  const stable = (i: number) => {
    if (i + 4 >= n || !isNum(x[i])) return false
    for (let j = i; j < i + 4; j++) if (!(Math.abs(x[j + 1] - x[j]) <= 10)) return false
    return true
  }
  const st = new Uint8Array(n)
  for (let i = 0; i < n; i++) st[i] = stable(i) ? 1 : 0
  let i = st.indexOf(1)
  if (i < 0) i = n
  for (let j = 0; j < i; j++) { if (isNum(x[j]) && code[j] === OK) code[j] = SPIKE; x[j] = NaN }
  let last = i < n ? x[i] : NaN
  while (i < n) {
    if (!isNum(x[i])) { i++; continue }
    if (Math.abs(x[i] - last) > 25) {
      let j = i
      while (j < n && !st[j]) j++
      for (let k = i; k < j; k++) { if (isNum(x[k])) code[k] = SPIKE; x[k] = NaN }
      if (j >= n) break
      i = j
    }
    last = x[i]
    i++
  }
}

/** Stretches that look like the mother's pulse: half / double rate, or a square step to 50-110 bpm. */
function flagMaternal(x: Arr, code: Int8Array) {
  const n = x.length
  let valid = 0
  for (const v of x) if (isNum(v)) valid++
  if (valid < FS * 60) return
  const base = rollQuantile(x, 600 * FS, 600, 0.5)
  const all = median(x)
  for (let i = 0; i < n; i++) if (!isNum(base[i])) base[i] = all
  const mask: [number, number][] = []
  for (const f of [0.5, 2]) for (const [a, b] of runs(n, (i) => Math.abs(x[i] / base[i] - f) <= 0.07 * f)) if (b - a >= 5 * FS) mask.push([a, b])
  for (const [a, b] of runs(n, (i) => x[i] >= 50 && x[i] <= 110 && base[i] - x[i] >= 25 && base[i] - x[i] <= 90)) {
    if (b - a < 20 * FS) continue
    const before = x[Math.max(a - FS, 0)], after = x[Math.min(b - 1 + FS, n - 1)]
    if ((!isNum(before) || before - x[a] >= 20) && (!isNum(after) || after - x[b - 1] >= 20)) mask.push([a, b])
  }
  for (const [a, b] of mask) { code.fill(MHR, a, b); x.fill(NaN, a, b) }
}

export interface Clean { fhr: Arr; uc: Arr | null; code: Int8Array; ucCode: Int8Array | null }

function clean(x: Arr, lo: number, hi: number, missing: (v: number) => boolean) {
  const code = new Int8Array(x.length)
  for (let i = 0; i < x.length; i++) {
    if (!isNum(x[i]) || missing(x[i])) { code[i] = MISSING; x[i] = NaN } else if (x[i] < lo || x[i] > hi) { code[i] = OUT_OF_RANGE; x[i] = NaN }
  }
  return code
}

export function preprocess(fhrRaw: Arr, ucRaw: Arr | null, fsIn = FS): Clean {
  let fhr = resample(fhrRaw, fsIn)
  let code = clean(fhr, 50, 210, (v) => v <= 0)
  removeSpikes(fhr, code)
  flagMaternal(fhr, code)
  fillShortGaps(fhr, code)
  if (!ucRaw) return { fhr, uc: null, code, ucCode: null }
  const u = resample(ucRaw, fsIn)
  let ucCode = clean(u, 0, 127, (v) => v === 0)
  fillShortGaps(u, ucCode)
  let uc = rollMean(u, 2 * FS)
  for (let i = 0; i < u.length; i++) if (!isNum(u[i])) uc[i] = NaN
  const n = Math.min(fhr.length, uc.length)
  if (fhr.length !== uc.length) { fhr = fhr.slice(0, n); code = code.slice(0, n); uc = uc.slice(0, n); ucCode = ucCode.slice(0, n) }
  return { fhr, uc, code, ucCode }
}

const weight = (c: number) => (c === OK ? 1 : c === INTERPOLATED ? 0.5 : 0)
/** Share of trusted samples; interpolated samples count half. */
export function quality(code: Int8Array, a = 0, b = code.length) {
  let s = 0
  for (let i = a; i < b; i++) s += weight(code[i])
  return b > a ? s / (b - a) : NaN
}
export const grade = (q: number) => (q >= 0.85 ? 'good' : q >= 0.6 ? 'acceptable' : 'poor')

/** End (exclusive) of the last minute that was really monitored; port of fetalguard/shortcut.py. */
export function monitoredEnd(code: Int8Array) {
  const w = 60 * FS, n = code.length
  if (n < w) return n
  const c = new Float64Array(n + 1)
  for (let i = 0; i < n; i++) c[i + 1] = c[i] + weight(code[i])
  for (let a = n - w; a >= 0; a--) {
    if ((c[a + w] - c[a]) / w >= 0.6) {
      let e = a + w
      while (e > 0 && weight(code[e - 1]) === 0) e--
      return e
    }
  }
  return n
}
