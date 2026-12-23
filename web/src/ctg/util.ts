/** NaN-aware array helpers that reproduce the NumPy / pandas calls used by the Python pipeline. */
export type Arr = Float64Array
export const isNum = (v: number) => !Number.isNaN(v)

/** Round half to even, like numpy.round. */
export function rint(v: number) {
  const f = Math.floor(v), d = v - f
  if (d < 0.5) return f
  if (d > 0.5) return f + 1
  return f % 2 === 0 ? f : f + 1
}

/** [start, end) pairs of consecutive true values. */
export function runs(n: number, test: (i: number) => boolean): [number, number][] {
  const out: [number, number][] = []
  let a = -1
  for (let i = 0; i < n; i++) {
    if (test(i)) { if (a < 0) a = i } else if (a >= 0) { out.push([a, i]); a = -1 }
  }
  if (a >= 0) out.push([a, n])
  return out
}

/** pandas rolling(win, center=True): the window for i covers [i + off - win + 1, i + off]. */
const offset = (win: number) => (win - 1) >> 1

export function rollMean(x: Arr, win: number, minPeriods = 1): Arr {
  const n = x.length, off = offset(win), out = new Float64Array(n)
  const sum = new Float64Array(n + 1), cnt = new Int32Array(n + 1)
  for (let i = 0; i < n; i++) { const ok = isNum(x[i]); sum[i + 1] = sum[i] + (ok ? x[i] : 0); cnt[i + 1] = cnt[i] + (ok ? 1 : 0) }
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, i + off - win + 1), b = Math.min(n, i + off + 1), c = cnt[b] - cnt[a]
    out[i] = c >= minPeriods && c > 0 ? (sum[b] - sum[a]) / c : NaN
  }
  return out
}

/** Rolling linear-interpolation quantile (0.5 = median) with a sorted window. */
export function rollQuantile(x: Arr, win: number, minPeriods: number, q: number): Arr {
  const n = x.length, off = offset(win), out = new Float64Array(n)
  const w = new Float64Array(win + 1)
  let m = 0
  const lower = (v: number) => { let lo = 0, hi = m; while (lo < hi) { const k = (lo + hi) >> 1; if (w[k] < v) lo = k + 1; else hi = k } return lo }
  const add = (v: number) => { if (!isNum(v)) return; const k = lower(v); w.copyWithin(k + 1, k, m); w[k] = v; m++ }
  const del = (v: number) => { if (!isNum(v)) return; const k = lower(v); w.copyWithin(k, k + 1, m); m-- }
  for (let j = 0; j < Math.min(n, off); j++) add(x[j])
  for (let i = 0; i < n; i++) {
    if (i + off < n) add(x[i + off])
    if (i + off - win >= 0) del(x[i + off - win])
    if (m < Math.max(1, minPeriods)) { out[i] = NaN; continue }
    out[i] = sortedQuantile(w, m, q)
  }
  return out
}
function sortedQuantile(w: Arr, m: number, q: number) {
  const pos = q * (m - 1), k = Math.floor(pos)
  return k + 1 < m ? w[k] + (w[k + 1] - w[k]) * (pos - k) : w[k]
}
export function quantile(x: ArrayLike<number>, q: number) {
  const v = Float64Array.from(Array.from(x).filter(isNum)).sort()
  return v.length ? sortedQuantile(v, v.length, q) : NaN
}
export const median = (x: ArrayLike<number>) => quantile(x, 0.5)
export function mean(x: ArrayLike<number>, a = 0, b = x.length) {
  let s = 0, c = 0
  for (let i = a; i < b; i++) if (isNum(x[i])) { s += x[i]; c++ }
  return c ? s / c : NaN
}
export function std(x: ArrayLike<number>) {
  const m = mean(x)
  let s = 0, c = 0
  for (let i = 0; i < x.length; i++) if (isNum(x[i])) { s += (x[i] - m) ** 2; c++ }
  return c ? Math.sqrt(s / c) : NaN
}
/** Range (max - min) in a centred rolling window. */
export function rollRange(x: Arr, win: number, minPeriods: number): Arr {
  const n = x.length, off = offset(win), out = new Float64Array(n)
  const hi: number[] = [], lo: number[] = []
  let h0 = 0, l0 = 0, cnt = 0, next = 0
  for (let i = 0; i < n; i++) {
    const a = i + off - win + 1, b = Math.min(n - 1, i + off)
    for (; next <= b; next++) {
      const v = x[next]
      if (!isNum(v)) continue
      cnt++
      while (hi.length > h0 && x[hi[hi.length - 1]] <= v) hi.pop()
      while (lo.length > l0 && x[lo[lo.length - 1]] >= v) lo.pop()
      hi.push(next); lo.push(next)
    }
    if (a - 1 >= 0 && isNum(x[a - 1])) cnt--
    while (h0 < hi.length && hi[h0] < a) h0++
    while (l0 < lo.length && lo[l0] < a) l0++
    out[i] = cnt >= minPeriods ? x[hi[h0]] - x[lo[l0]] : NaN
  }
  return out
}
