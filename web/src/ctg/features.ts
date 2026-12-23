/** Port of fetalguard/features/figo.py and the reproducible part of uci_compat.py (4 Hz input). */
import { FS } from './signal'
import { type Arr, isNum, mean, median, quantile, rint, rollMean, rollQuantile, rollRange, runs, std } from './util'

export type DecelType = 'early' | 'late' | 'variable' | 'prolonged' | 'unmatched'
export interface CtgEvent { kind: 'acceleration' | 'deceleration'; start: number; end: number; peak: number; amp: number; dur: number; type?: DecelType; lag: number }
export interface Contraction { start: number; end: number; peak: number; amp: number }
export interface Reading {
  features: Record<string, number>
  events: CtgEvent[]; contractions: Contraction[]; baseline: Arr | null
  figo: 0 | 1 | 2 | null; reasons: string[]
}

function baselineCurve(x: Arr): { curve: Arr; level: number } | null {
  const n = x.length, w = 600 * FS
  let ref = rollQuantile(x, w, w >> 2, 0.5)
  let vals: number[] = []
  for (let pass = 0; pass < 3; pass++) {
    const c: number[] = [], v: number[] = []
    for (let a = 0; a < n; a += w / 2) {
      const b = Math.min(a + w, n)
      if (b - a < w / 2) break
      let s = 0, k = 0
      for (let i = a; i < b; i++) if (Math.abs(x[i] - ref[i]) <= 10) { s += x[i]; k++ }
      if (k >= 120 * FS) { c.push((a + b) / 2); v.push(s / k) }
    }
    if (!v.length) return null
    ref = new Float64Array(n)
    let j = 0
    for (let i = 0; i < n; i++) {
      while (j < c.length - 2 && i > c[j + 1]) j++
      ref[i] = i <= c[0] ? v[0] : i >= c[c.length - 1] ? v[v.length - 1] : v[j] + ((v[j + 1] - v[j]) * (i - c[j])) / (c[j + 1] - c[j])
    }
    vals = v
  }
  return { curve: ref, level: median(vals) }
}

function findContractions(uc: Arr | null): Contraction[] {
  if (!uc || !uc.some(isNum)) return []
  const sm = rollMean(uc, 10 * FS)
  const tone = rollQuantile(sm, 600 * FS, 60 * FS, 0.1)
  const rise = sm.map((v, i) => v - tone[i])
  const out: Contraction[] = []
  for (const [a, b] of runs(rise.length, (i) => rise[i] >= 5)) {
    let p = a
    for (let i = a; i < b; i++) if (rise[i] > rise[p]) p = i
    const dur = (b - a) / FS
    if (rise[p] >= 10 && dur >= 30 && dur <= 240) out.push({ start: a, end: b, peak: p, amp: rise[p] })
  }
  return out
}

function findEvents(x: Arr, base: Arr, ctx: Contraction[]): CtgEvent[] {
  const dev = rollMean(x.map((v, i) => v - base[i]), 3 * FS)
  for (let i = 0; i < x.length; i++) if (!isNum(x[i])) dev[i] = NaN
  const out: CtgEvent[] = []
  for (const sign of [1, -1]) {
    for (const [a, b] of runs(x.length, (i) => sign * dev[i] >= 5)) {
      const dur = (b - a) / FS
      let p = a
      for (let i = a; i < b; i++) if (sign * dev[i] > sign * dev[p]) p = i
      const amp = sign * dev[p]
      if (amp < 15 || dur < 15 || (sign > 0 && dur >= 600)) continue
      const e: CtgEvent = { kind: sign > 0 ? 'acceleration' : 'deceleration', start: a, end: b, peak: p, amp, dur, lag: NaN }
      if (sign < 0) {
        if (ctx.length) {
          let best = ctx[0].peak
          for (const c of ctx) if (Math.abs(c.peak - p) < Math.abs(best - p)) best = c.peak
          const lag = (p - best) / FS
          if (Math.abs(lag) <= 60) e.lag = lag
        }
        e.type = dur >= 180 ? 'prolonged' : (p - a) / FS < 30 ? 'variable' : !isNum(e.lag) ? 'unmatched' : e.lag > 20 ? 'late' : 'early'
      }
      out.push(e)
    }
  }
  return out.sort((p, q) => p.start - q.start)
}

function mask(n: number, ev: CtgEvent[]) {
  const m = new Uint8Array(n)
  for (const e of ev) m.fill(1, e.start, e.end)
  return m
}

function variability(x: Arr, ev: Uint8Array): number[] {
  const w = 60 * FS, out: number[] = []
  for (let a = 0; a + w <= x.length; a += w) {
    let bad = 0, hit = false
    for (let i = a; i < a + w; i++) { if (!isNum(x[i])) bad++; if (ev[i]) hit = true }
    if (hit || bad / w > 0.5) { out.push(NaN); continue }
    let lo = Infinity, hi = -Infinity
    for (let s = 0; s < 60; s++) { const v = mean(x, a + s * FS, a + (s + 1) * FS); if (isNum(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v) } }
    out.push(hi - lo)
  }
  return out
}

/** Dawes-Redman short- and long-term variation in ms on 3.75 s epochs. */
function dawesRedman(x: Arr, dec: Uint8Array): [number, number] {
  const e = 15, n = Math.floor(x.length / e)
  if (n < 32) return [NaN, NaN]
  const pi = new Float64Array(n)
  for (let k = 0; k < n; k++) {
    let s = 0, c = 0, d = false
    for (let i = k * e; i < (k + 1) * e; i++) { if (isNum(x[i])) { s += 60000 / x[i]; c++ } if (dec[i]) d = true }
    pi[k] = d || (e - c) / e > 0.5 ? NaN : s / c
  }
  const st: number[] = [], lt: number[] = []
  for (let m = 0; m + 16 <= n; m += 16) {
    let s = 0, c = 0, k = 0, lo = Infinity, hi = -Infinity
    for (let i = m; i < m + 16; i++) {
      if (isNum(pi[i])) { k++; lo = Math.min(lo, pi[i]); hi = Math.max(hi, pi[i]) }
      if (i > m && isNum(pi[i]) && isNum(pi[i - 1])) { s += Math.abs(pi[i] - pi[i - 1]); c++ }
    }
    if (c >= 8) st.push(s / c)
    if (k >= 8) lt.push(hi - lo)
  }
  return [mean(st), mean(lt)]
}

function sinusoidalMinutes(x: Arr, base: Arr): number {
  const w = 600 * FS
  let total = 0
  for (let a = 0; a + w <= x.length; a += w) {
    const seg = new Float64Array(w)
    let bad = 0
    for (let i = 0; i < w; i++) { seg[i] = x[a + i] - base[a + i]; if (!isNum(seg[i])) bad++ }
    if (bad / w > 0.1) continue
    for (const [p, q] of runs(w, (i) => !isNum(seg[i]))) {
      for (let i = p; i < q; i++) seg[i] = p === 0 ? seg[q] : q === w ? seg[p - 1] : seg[p - 1] + ((seg[q] - seg[p - 1]) * (i - p + 1)) / (q - p + 1)
    }
    const m = mean(seg)
    let band = 0, ref = 0
    for (let k = 10; k <= 100; k++) { // bin k is k / 10 cycles per minute
      let re = 0, im = 0
      for (let i = 0; i < w; i++) { const t = (2 * Math.PI * ((k * i) % w)) / w; re += (seg[i] - m) * Math.cos(t); im += (seg[i] - m) * Math.sin(t) }
      const p = re * re + im * im
      ref += p
      if (k >= 20 && k <= 50) band += p
    }
    const amp = quantile(seg, 0.95) - quantile(seg, 0.05)
    if (ref > 0 && band / ref >= 0.6 && amp >= 5 && amp <= 15) total += 10
  }
  return total
}

/** SisPorto-style columns that can be recomputed from the raw signal. */
function uciColumns(x: Arr, level: number, ev: CtgEvent[], nCtx: number) {
  const sec = Math.max(x.reduce((s, v) => s + (isNum(v) ? 1 : 0), 0) / FS, 1)
  const m = mask(x.length, ev), xv = x.map((v, i) => (m[i] ? NaN : v))
  let small = 0, sum = 0, c = 0, prev = NaN
  for (let i = 0; i + FS <= xv.length; i += FS) {
    const v = mean(xv, i, i + FS), d = Math.abs(v - prev)
    if (isNum(d)) { c++; sum += d; if (d < 1) small++ }
    prev = v
  }
  const rng = rollRange(xv, 60 * FS, 30 * FS)
  let flat = 0, rc = 0
  for (let i = 0; i < xv.length; i++) if (isNum(rng[i]) && isNum(xv[i])) { rc++; if (rng[i] <= 5) flat++ }
  const r = Array.from(x).filter(isNum).map(rint)
  const lo = r.reduce((a, b) => Math.min(a, b), Infinity), hi = r.reduce((a, b) => Math.max(a, b), -Infinity)
  const counts = new Int32Array(hi - lo + 1)
  for (const v of r) counts[v - lo]++
  let k = 0
  counts.forEach((v, i) => { if (v > counts[k]) k = i })
  const mode = lo + k, avg = mean(r), gap = avg - mode
  const dec = ev.filter((e) => e.kind === 'deceleration')
  return {
    uci_LB: rint(level), uci_AC: ev.filter((e) => e.kind === 'acceleration').length / sec, uci_UC: nCtx / sec,
    uci_DL: dec.filter((e) => e.dur < 120).length / sec, uci_DP: dec.filter((e) => e.dur >= 120 && e.dur <= 300).length / sec,
    uci_DS: dec.filter((e) => e.dur > 300).length / sec,
    uci_ASTV: c ? (100 * small) / c : NaN, uci_MSTV: c ? sum / c : NaN, uci_ALTV: rc ? (100 * flat) / rc : NaN,
    uci_Width: hi - lo, uci_Min: lo, uci_Max: hi, uci_Mode: mode, uci_Mean: avg, uci_Median: median(r),
    uci_Tendency: Math.abs(gap) < 2 ? 0 : Math.sign(gap),
  }
}

/** FIGO 2015 three-tier rules, with the reasons in words. */
function figoClass(f: Record<string, number>): { cls: 0 | 1 | 2; reasons: string[] } {
  const bad: string[] = [], sus: string[] = [], lb = f.figo_baseline_figo_bpm
  if (lb < 100) bad.push(`baseline ${lb} bpm, below 100`)
  else if (lb < 110 || lb > 160) sus.push(`baseline ${lb} bpm, outside 110 to 160`)
  if (f.figo_var_reduced_min > 50) bad.push(`reduced variability for ${f.figo_var_reduced_min} min`)
  else if (f.figo_var_reduced_min >= 30) sus.push(`reduced variability for ${f.figo_var_reduced_min} min`)
  if (f.figo_var_increased_min > 30) bad.push(`increased variability for ${f.figo_var_increased_min} min`)
  else if (f.figo_var_increased_min >= 15) sus.push(`increased variability for ${f.figo_var_increased_min} min`)
  if (f.figo_sinusoidal_min >= 30) bad.push(`sinusoidal pattern for ${f.figo_sinusoidal_min} min`)
  if (f.figo_max_decel_duration_s > 300) bad.push('a deceleration longer than 5 min')
  const n = f.figo_n_contractions, long = f.figo_n_decel_late + f.figo_n_decel_prolonged
  if (n > 0 && long / n > 0.5 && f.figo_valid_min >= 20) bad.push('late or prolonged decelerations with more than half of the contractions')
  else if (n > 0 && f.figo_n_decel_variable / n > 0.5) sus.push('variable decelerations with more than half of the contractions')
  else if (long > 0) sus.push('at least one late or prolonged deceleration')
  if (bad.length) return { cls: 2, reasons: [...bad, ...sus] }
  if (sus.length) return { cls: 1, reasons: sus }
  return { cls: 0, reasons: ['baseline 110 to 160, normal variability, no repeated decelerations'] }
}

export function read(x: Arr, uc: Arr | null): Reading {
  const valid = x.reduce((s, v) => s + (isNum(v) ? 1 : 0), 0) / FS / 60
  const contractions = findContractions(uc)
  const b = baselineCurve(x)
  if (!b) return { features: { figo_valid_min: valid }, events: [], contractions, baseline: null, figo: null, reasons: ['the baseline cannot be determined from this signal'] }
  const ev = findEvents(x, b.curve, contractions)
  const acc = ev.filter((e) => e.kind === 'acceleration'), dec = ev.filter((e) => e.kind === 'deceleration')
  const n = (t: DecelType) => dec.filter((e) => e.type === t).length
  const amps = variability(x, mask(x.length, ev)).filter(isNum)
  const [stv, ltv] = dawesRedman(x, mask(x.length, dec))
  const per10 = 10 / Math.max(valid, 1e-9)
  const f: Record<string, number> = {
    figo_valid_min: valid, figo_baseline_bpm: b.level, figo_baseline_figo_bpm: 5 * rint(b.level / 5), figo_baseline_sd_bpm: std(b.curve),
    figo_accel_per_10min: acc.length * per10, figo_decel_per_10min: dec.length * per10,
    figo_n_decel_early: n('early'), figo_n_decel_late: n('late'), figo_n_decel_variable: n('variable'), figo_n_decel_prolonged: n('prolonged'), figo_n_decel_unmatched: n('unmatched'),
    figo_max_decel_depth_bpm: Math.max(0, ...dec.map((e) => e.amp)), figo_max_decel_duration_s: Math.max(0, ...dec.map((e) => e.dur)),
    figo_decel_area_bpm_min: dec.reduce((s, e) => s + (e.amp * e.dur) / 120, 0),
    figo_n_contractions: contractions.length, figo_contractions_per_10min: contractions.length * per10,
    figo_matched_decels_per_contraction: contractions.length ? dec.filter((e) => isNum(e.lag)).length / contractions.length : 0,
    figo_var_amp_median_bpm: median(amps), figo_var_reduced_min: amps.filter((v) => v < 5).length, figo_var_increased_min: amps.filter((v) => v > 25).length,
    figo_var_normal_frac: amps.length ? amps.filter((v) => v >= 5 && v <= 25).length / amps.length : NaN,
    figo_stv_ms: stv, figo_ltv_ms: ltv, figo_sinusoidal_min: sinusoidalMinutes(x, b.curve),
    ...uciColumns(x, b.level, ev, contractions.length),
  }
  const { cls, reasons } = figoClass(f)
  f.figo_rule_class = cls
  return { features: f, events: ev, contractions, baseline: b.curve, figo: cls, reasons }
}
