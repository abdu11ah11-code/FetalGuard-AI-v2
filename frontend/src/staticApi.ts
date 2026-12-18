import { parseCells, numeric } from './pages/assessmentCsv'
/**
 * Static stand-in for the FastAPI backend, used by `npm run build:demo` (the online preview).
 * Predictions come from demo/demo-data.json, precomputed by `python -m backend.export_static`
 * for the 423 held-out records. History lives in memory (and localStorage when allowed).
 */
import demo from '../demo/demo-data.json'
import { ApiError, type HistoryFilters } from './api'
import type {
  Assessment, AssessmentDetail, BatchResult, ClassName, DatasetAnalytics, Features, GlobalShap, Meta,
  ModelReport, Overview, Priority, Probabilities, Sample, SampleRow,
} from './types'

type Pred = Omit<AssessmentDetail, 'id' | 'created_at' | 'record_id' | 'source' | 'batch_id' | 'notes' | 'agrees_with_reference'> & { reference_label: ClassName }
const D = demo as unknown as {
  meta: Meta; dataset: DatasetAnalytics; models: ModelReport; globalShap: GlobalShap
  samples: SampleRow[]; predictions: Record<string, Pred>; sampleBatchCsv: string
}
export const SAMPLE_BATCH_CSV = D.sampleBatchCsv

const FEATURES = D.meta.features.map((f) => f.key)
const CLASSES: ClassName[] = ['Normal', 'Suspect', 'Pathological']
const KAGGLE: Record<string, string> = {
  'baseline value': 'LB', accelerations: 'AC', fetal_movement: 'FM', uterine_contractions: 'UC',
  light_decelerations: 'DL', severe_decelerations: 'DS', prolongued_decelerations: 'DP',
  abnormal_short_term_variability: 'ASTV', mean_value_of_short_term_variability: 'MSTV',
  percentage_of_time_with_abnormal_long_term_variability: 'ALTV', mean_value_of_long_term_variability: 'MLTV',
  histogram_width: 'Width', histogram_min: 'Min', histogram_max: 'Max', histogram_number_of_peaks: 'Nmax',
  histogram_number_of_zeroes: 'Nzeros', histogram_mode: 'Mode', histogram_mean: 'Mean',
  histogram_median: 'Median', histogram_variance: 'Variance', histogram_tendency: 'Tendency',
}
const keyOf = (f: Features) => FEATURES.map((k) => Number(f[k]).toFixed(5)).join('|')
const byKey = new Map<string, string>()
for (const [id, p] of Object.entries(D.predictions)) byKey.set(keyOf(p.features), id)

const NOT_HELD_OUT =
  'This online preview only has saved model results for the 423 held-out records, so it cannot score new values. Pick a held-out sample, or run the local app to score any values.'

// ---- history store ---------------------------------------------------------------
const STORE = 'fetalguard-demo-history-v1'
let rows: Assessment[] = []
let nextId = 1

function save() {
  try { localStorage.setItem(STORE, JSON.stringify(rows)) } catch { /* storage unavailable */ }
}

function make(id: string, extra: Partial<Assessment>, persist = true): Assessment {
  const p = D.predictions[id]
  return {
    id: persist ? nextId++ : null, record_id: id, created_at: new Date().toISOString(), source: 'sample', batch_id: null,
    features: p.features, predicted_class: p.predicted_class, probabilities: p.probabilities,
    review_priority: p.review_priority, priority_reason: p.priority_reason, reference_label: p.reference_label,
    agrees_with_reference: p.reference_label === p.predicted_class, model_name: p.model_name, notes: null, ...extra,
  }
}

function seed() {
  const pick = (c: ClassName, n: number) => D.samples.filter((s) => s.label === c).slice(0, n).map((s) => s.record_id)
  const t0 = Date.now() - 3 * 86400000
  ;[...pick('Normal', 18), ...pick('Suspect', 7), ...pick('Pathological', 5)].forEach((id, i) => {
    rows.push(make(id, { created_at: new Date(t0 + i * 5400000).toISOString() }))
  })
  runBatch(D.sampleBatchCsv, 'sample_batch.csv', new Date(Date.now() - 86400000).toISOString())
}


// ---- helpers ---------------------------------------------------------------------
function filterRows(f: HistoryFilters & { flagged?: boolean | string }) {
  return rows.filter((r) =>
    (!f.predicted_class || r.predicted_class === f.predicted_class) &&
    (!f.priority || r.review_priority === f.priority) &&
    (!f.source || r.source === f.source) &&
    (!f.batch_id || r.batch_id === f.batch_id) &&
    (!f.flagged || r.predicted_class !== 'Normal') &&
    (!f.q || r.record_id.toLowerCase().includes(f.q.toLowerCase()) || (r.notes ?? '').toLowerCase().includes(f.q.toLowerCase())) &&
    (!f.date_from || r.created_at >= f.date_from) &&
    (!f.date_to || r.created_at <= f.date_to + 'T23:59:59'))
}

function detail(r: Assessment): AssessmentDetail {
  const id = byKey.get(keyOf(r.features))
  const p = id ? D.predictions[id] : null
  return { ...r, explanation: p?.explanation ?? null, model_comparison: p?.model_comparison ?? null }
}

function parseCsv(text: string) {
  const { rows, quoted } = parseCells(text)
  if (quoted) throw new ApiError(400, 'Unclosed CSV quote.')
  const header = rows.shift() ?? []
  const lower = Object.fromEntries(FEATURES.map((k) => [k.toLowerCase(), k]))
  const cols = header.map((h) => KAGGLE[h] ?? lower[h.toLowerCase()] ?? h)
  return { cols, body: rows }
}

const LABEL: Record<string, ClassName> = { '1': 'Normal', '2': 'Suspect', '3': 'Pathological', '1.0': 'Normal', '2.0': 'Suspect', '3.0': 'Pathological', normal: 'Normal', suspect: 'Suspect', pathological: 'Pathological' }

function runBatch(text: string, filename: string, createdAt?: string): BatchResult {
  const { cols, body } = parseCsv(text)
  const missing = FEATURES.filter((f) => !cols.includes(f))
  if (missing.length) throw new ApiError(400, `Missing required columns: ${missing.join(', ')}`)
  if (!body.length) throw new ApiError(400, 'The CSV has no rows.')
  const ci = (name: string) => cols.findIndex((c) => c.toLowerCase() === name)
  const idCol = ci('record_id'), refCol = [ci('fetal_health'), ci('nsp'), ci('reference_label')].find((i) => i >= 0) ?? -1
  const matched: string[] = []
  body.forEach((cells, i) => {
    const f: Features = {}
    FEATURES.forEach((k) => {
      const cell = cells[cols.indexOf(k)] ?? ''
      f[k] = numeric(cell) ? Number(cell) : NaN
    })
    if (FEATURES.some((k) => Number.isNaN(f[k]))) throw new ApiError(400, `Non-numeric or empty values in CSV row ${i + 2}`)
    const id = byKey.get(keyOf(f))
    if (!id) throw new ApiError(400, `Row ${i + 2} is not one of the 423 held-out records. ${NOT_HELD_OUT}`)
    matched.push(id)
  })
  const batch_id = 'B-' + Math.random().toString(16).slice(2, 10).toUpperCase()
  const counts: Record<ClassName, number> = { Normal: 0, Suspect: 0, Pathological: 0 }
  let agree = 0, nRef = 0
  const out = matched.map((id, i) => {
    const cells = body[i]
    const ref = refCol >= 0 ? LABEL[String(cells[refCol]).toLowerCase()] ?? null : null
    const rid = idCol >= 0 ? cells[idCol] : `${batch_id}-${String(i + 1).padStart(4, '0')}`
    const a = make(id, { record_id: rid, source: 'csv', batch_id, reference_label: ref, created_at: createdAt ?? new Date().toISOString() })
    a.agrees_with_reference = ref ? ref === a.predicted_class : null
    rows.push(a)
    counts[a.predicted_class]++
    if (ref) { nRef++; if (ref === a.predicted_class) agree++ }
    return { row: i + 1, id: a.id, record_id: rid, predicted_class: a.predicted_class, probabilities: a.probabilities, review_priority: a.review_priority, reference_label: ref }
  })
  save()
  return { batch_id, filename, count: out.length, class_counts: counts, flagged: counts.Suspect + counts.Pathological, agreement: nRef ? agree / nRef : null, rows: out }
}

// Load saved history, or seed the demo (after every declaration above is initialised)
let restored = false
try {
  const saved = localStorage.getItem(STORE)
  if (saved) { rows = JSON.parse(saved); restored = true; nextId = Math.max(0, ...rows.map((r) => r.id ?? 0)) + 1 }
} catch { /* ignore */ }
if (!restored) { seed(); save() }

const ok = <T,>(v: T) => new Promise<T>((r) => setTimeout(() => r(v), 60))

export const staticApi = {
  meta: () => ok(D.meta),
  dataset: () => ok(D.dataset),
  models: () => ok(D.models),
  globalShap: () => ok(D.globalShap),
  samples: (cls?: ClassName, limit = 200) => {
    const items = D.samples.filter((s) => !cls || s.label === cls)
    return ok({ total: items.length, items: items.slice(0, limit) })
  },
  sample: (id: string): Promise<Sample> => {
    const p = D.predictions[id]
    if (!p) return Promise.reject(new ApiError(404, `Held-out record ${id} not found.`))
    return ok({ record_id: id, reference_label: p.reference_label, features: p.features })
  },
  randomSample: (cls?: ClassName) => {
    const items = D.samples.filter((s) => !cls || s.label === cls)
    return staticApi.sample(items[Math.floor(Math.random() * items.length)].record_id)
  },
  predict: (body: { features: Features; source: 'manual' | 'sample'; save?: boolean; record_id?: string; reference_label?: ClassName | null; notes?: string }) => {
    const id = byKey.get(keyOf(body.features))
    if (!id) return Promise.reject(new ApiError(400, NOT_HELD_OUT))
    const a = make(id, {
      record_id: body.record_id || `FG-${String(nextId).padStart(5, '0')}`, source: body.source,
      reference_label: body.reference_label ?? null, notes: body.notes ?? null,
    }, body.save !== false)
    a.agrees_with_reference = a.reference_label ? a.reference_label === a.predicted_class : null
    if (body.save !== false) { rows.push(a); save() }
    return ok(detail(a))
  },
  batch: async (file: File) => runBatch(await file.text(), file.name),
  assessments: (f: HistoryFilters & { limit?: number; offset?: number; flagged?: boolean }) => {
    const all = filterRows(f).slice().reverse()
    const off = f.offset ?? 0
    return ok({ total: all.length, items: all.slice(off, off + (f.limit ?? 50)) })
  },
  assessment: (id: number | string) => {
    const r = rows.find((x) => String(x.id) === String(id))
    return r ? ok(detail(r)) : Promise.reject(new ApiError(404, `Assessment ${id} not found.`))
  },
  deleteAssessment: (id: number) => { rows = rows.filter((r) => r.id !== id); save(); return ok(undefined as void) },
  overview: (): Promise<Overview> => {
    const by_class = Object.fromEntries(CLASSES.map((c) => [c, rows.filter((r) => r.predicted_class === c).length])) as Record<ClassName, number>
    const prios: Priority[] = ['Urgent review', 'Review', 'Routine']
    const by_priority = Object.fromEntries(prios.map((p) => [p, rows.filter((r) => r.review_priority === p).length])) as Record<Priority, number>
    const days = new Map<string, Record<ClassName, number>>()
    for (const r of rows) {
      const d = r.created_at.slice(0, 10)
      const e = days.get(d) ?? { Normal: 0, Suspect: 0, Pathological: 0 }
      e[r.predicted_class]++; days.set(d, e)
    }
    const ref = rows.filter((r) => r.reference_label)
    const recent = rows.slice().reverse()
    const ds = D.dataset.class_counts
    const m = D.models.holdout[D.models.best_model]
    return ok({
      assessments: {
        total: rows.length, by_class, by_priority, flagged: by_class.Suspect + by_class.Pathological,
        by_day: [...days.entries()].sort().slice(-14).map(([day, v]) => ({ day, ...v })),
        reference_checked: ref.length,
        reference_agreement: ref.length ? ref.filter((r) => r.reference_label === r.predicted_class).length / ref.length : null,
      },
      dataset: { total: CLASSES.reduce((s, c) => s + ds[c], 0), raw_total: 2126, by_class: ds },
      model: { name: D.models.best_model, accuracy: m.accuracy, macro_f1: m.macro_f1, pathological_recall: m.pathological_recall, pathological_precision: m.pathological_precision },
      recent: recent.slice(0, 8),
      flagged: recent.filter((r) => r.predicted_class !== 'Normal').sort((a, b) => Number(b.review_priority === 'Urgent review') - Number(a.review_priority === 'Urgent review')).slice(0, 6),
    })
  },
  exportCsv: (f: HistoryFilters & { flagged?: boolean }) => {
    const head = ['record_id', 'created_at', 'source', 'batch_id', 'predicted_class', 'p_normal', 'p_suspect', 'p_pathological', 'review_priority', 'reference_label', 'model_name', ...FEATURES]
    const lines = filterRows(f).map((r) => [r.record_id, r.created_at, r.source, r.batch_id ?? '', r.predicted_class,
      ...CLASSES.map((c) => (r.probabilities as Probabilities)[c].toFixed(4)), r.review_priority, r.reference_label ?? '', r.model_name,
      ...FEATURES.map((k) => r.features[k])].join(','))
    return ok([head.join(','), ...lines].join('\n'))
  },
}
