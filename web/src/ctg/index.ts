import { read, type Reading } from './features'
import { FS, grade, monitoredEnd, preprocess, quality, resample } from './signal'
import { isNum } from './util'

export * from './features'
export * from './signal'

const WINDOW = 30 * 60 * FS

export interface Analysis extends Reading {
  fhr: Float64Array; uc: Float64Array | null; code: Int8Array
  quality: number; grade: string; minuteQuality: number[]
  minutes: number           // length of the analysed window
  removedAtEndS: number     // signal-free seconds cut from the end of the recording
  recordingMin: number
}

/** Analyse the last 30 min before monitoring stopped (same steps as fetalguard/shortcut.py + pipeline.py). */
export function analyse(fhrRaw: Float64Array, ucRaw: Float64Array | null, fs = FS): Analysis {
  const fhr = resample(fhrRaw, fs), uc = ucRaw && resample(ucRaw, fs)
  const first = preprocess(fhr, uc)
  const end = monitoredEnd(first.code), start = Math.max(0, end - WINDOW)
  const p = preprocess(fhr.slice(start, end), uc && uc.slice(start, end))
  const minuteQuality: number[] = []
  for (let a = 0; a < p.code.length; a += 60 * FS) minuteQuality.push(quality(p.code, a, Math.min(a + 60 * FS, p.code.length)))
  const q = quality(p.code)
  return {
    ...read(p.fhr, p.uc), fhr: p.fhr, uc: p.uc, code: p.code, quality: q, grade: grade(q), minuteQuality,
    minutes: p.fhr.length / FS / 60, removedAtEndS: (first.code.length - end) / FS, recordingMin: first.code.length / FS / 60,
  }
}

export interface Parsed { fhr: Float64Array; uc: Float64Array | null; fs: number; note: string }

/** Read a CSV with a header row. Needs an FHR column; UC and a time column in seconds are optional. */
export function parseCsv(text: string, fsIfUnknown = 4): Parsed {
  const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/).filter((l) => l.trim())
  if (lines.length < 2) throw new Error('The file is empty.')
  const sep = [',', ';', '\t'].map((s) => [s, lines[0].split(s).length] as const).sort((a, b) => b[1] - a[1])[0][0]
  const cells = (l: string) => l.split(sep).map((c) => c.trim().replace(/^["']+|["']+$/g, '').toLowerCase())
  const head = cells(lines[0])
  const col = (...names: string[]) => head.findIndex((h) => names.some((n) => h === n || h.startsWith(`${n} `) || h.startsWith(`${n}(`) || h.startsWith(`${n}_`)))
  const iF = col('fhr', 'fetal heart rate', 'hr'), iU = col('uc', 'toco', 'uterine contractions'), iT = col('time', 'seconds', 'sec', 't', 'elapsed time')
  if (iF < 0) throw new Error('No heart-rate column found. The first row must name a column "FHR" (and, if you have it, "UC").')
  const num = (s: string | undefined) => (s === undefined || s === '' ? NaN : Number(s))
  const rows = lines.slice(1).map(cells)
  const fhr = Float64Array.from(rows, (r) => num(r[iF]))
  const uc = iU >= 0 ? Float64Array.from(rows, (r) => num(r[iU])) : null
  if (!fhr.some((v) => isNum(v) && v > 0)) throw new Error('The FHR column holds no heart-rate values.')
  let fs = fsIfUnknown, note = `No time column, so ${fsIfUnknown} readings per second were assumed.`
  if (iT >= 0) {
    const t = rows.map((r) => num(r[iT]))
    const steps = t.slice(1).map((v, i) => v - t[i]).filter((v) => isNum(v) && v > 0).sort((a, b) => a - b)
    const step = steps[steps.length >> 1]
    if (step && step >= 0.05 && step <= 2) { fs = Math.round((1 / step) * 1000) / 1000; note = `Time column read as seconds: ${fs} ${fs === 1 ? 'reading' : 'readings'} per second.` }
    else note = `The time column is not in seconds, so ${fsIfUnknown} readings per second were assumed.`
  }
  if (fhr.length / fs < 600) throw new Error('At least 10 minutes of recording are needed to find the baseline heart rate.')
  if (fhr.length / fs > 24 * 3600) throw new Error('The recording is longer than 24 hours. Please cut it to the part you want read.')
  return { fhr, uc, fs, note }
}

/** CTU-UHB signal file: 16-bit little-endian, FHR and UC interleaved, gain 100. */
export function parseCtuDat(buf: ArrayBuffer): { fhr: Float64Array; uc: Float64Array } {
  const v = new DataView(buf), n = Math.floor(buf.byteLength / 4)
  const fhr = new Float64Array(n), uc = new Float64Array(n)
  for (let i = 0; i < n; i++) { fhr[i] = v.getInt16(4 * i, true) / 100; uc[i] = v.getInt16(4 * i + 2, true) / 100 }
  return { fhr, uc }
}
