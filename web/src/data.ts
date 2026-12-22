import { useEffect, useState } from 'react'

export const CLASSES = ['Normal', 'Suspect', 'Pathological'] as const
export type ClassName = (typeof CLASSES)[number]
export const CLASS_COLOR: Record<ClassName, string> = { Normal: '#10662c', Suspect: '#845400', Pathological: '#b3261e' }
export const CLASS_BG: Record<ClassName, string> = { Normal: '#e7f7ea', Suspect: '#fff4d9', Pathological: '#fde9e8' }

// ---------------------------------------------------------------- loading
const cache = new Map<string, Promise<unknown>>()
export function load<T>(name: string): Promise<T> {
  if (!cache.has(name)) {
    cache.set(name, fetch(`${import.meta.env.BASE_URL}data/${name}.json`).then((r) => {
      if (!r.ok) throw new Error(`Could not load ${name} (${r.status})`)
      return r.json()
    }))
  }
  return cache.get(name) as Promise<T>
}
export function useData<T>(name: string) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => { load<T>(name).then(setData).catch((e: Error) => setError(e.message)) }, [name])
  return { data, error }
}

// ---------------------------------------------------------------- UCI
export interface UciRecord { id: string; y: number; x: number[]; p: number[]; shap: number[][] }
export interface Range { min: number; max: number; q1: number; q3: number; median: number }
export interface UciData { features: string[]; ranges: Record<string, Range>; records: UciRecord[] }

type Node = number | [number, number, number, Node, Node]
export interface UciModel { features: string[]; classes: string[]; num_class: number; trees: Node[] }

/** Value of the leaf a record falls into. */
function leaf(tree: Node, x: number[]): number {
  let n = tree
  while (typeof n !== 'number') {
    const v = x[n[0]]
    n = (Number.isNaN(v) ? n[2] === 1 : v <= n[1]) ? n[3] : n[4]
  }
  return n
}

/** Score one record with the exported LightGBM trees: raw score per class, then softmax. */
export function predict(model: UciModel, x: number[]): number[] {
  const k = model.num_class
  const raw = new Array(k).fill(0)
  model.trees.forEach((tree, i) => { raw[i % k] += leaf(tree, x) })
  const m = Math.max(...raw)
  const e = raw.map((r) => Math.exp(r - m))
  const s = e.reduce((a, b) => a + b, 0)
  return e.map((v) => v / s)
}

export interface FeatureMeta { label: string; unit?: string; scale?: number; group: string; step: number; help: string }
/** Display metadata. `scale` converts the stored per-second rate to a per-10-minute count. */
export const UCI_META: Record<string, FeatureMeta> = {
  LB: { label: 'Baseline heart rate', unit: 'bpm', group: 'Heart rate', step: 1, help: 'Average resting heart rate of the baby.' },
  AC: { label: 'Accelerations', unit: 'per 10 min', scale: 600, group: 'Movement & contractions', step: 0.1, help: 'Short rises in heart rate. Usually a reassuring sign.' },
  FM: { label: 'Fetal movements', unit: 'per 10 min', scale: 600, group: 'Movement & contractions', step: 0.1, help: 'Movements felt or recorded.' },
  UC: { label: 'Uterine contractions', unit: 'per 10 min', scale: 600, group: 'Movement & contractions', step: 0.1, help: 'How often the womb tightens.' },
  DL: { label: 'Light decelerations', unit: 'per 10 min', scale: 600, group: 'Decelerations', step: 0.1, help: 'Short, shallow dips in heart rate.' },
  DS: { label: 'Severe decelerations', unit: 'per 10 min', scale: 600, group: 'Decelerations', step: 0.1, help: 'Deep dips in heart rate.' },
  DP: { label: 'Prolonged decelerations', unit: 'per 10 min', scale: 600, group: 'Decelerations', step: 0.1, help: 'Dips that last 2 minutes or more. A warning sign.' },
  ASTV: { label: 'Abnormal short-term variability', unit: '% of time', group: 'Variability', step: 1, help: 'Share of time the beat-to-beat wiggle is abnormal.' },
  MSTV: { label: 'Mean short-term variability', unit: 'bpm', group: 'Variability', step: 0.1, help: 'Average beat-to-beat wiggle.' },
  ALTV: { label: 'Abnormal long-term variability', unit: '% of time', group: 'Variability', step: 1, help: 'Share of time the slower swings are abnormal.' },
  MLTV: { label: 'Mean long-term variability', unit: 'bpm', group: 'Variability', step: 0.1, help: 'Average size of the slower swings.' },
  Width: { label: 'Histogram width', unit: 'bpm', group: 'Heart-rate histogram', step: 1, help: 'Spread between lowest and highest heart rate.' },
  Min: { label: 'Histogram minimum', unit: 'bpm', group: 'Heart-rate histogram', step: 1, help: 'Lowest heart rate in the record.' },
  Max: { label: 'Histogram maximum', unit: 'bpm', group: 'Heart-rate histogram', step: 1, help: 'Highest heart rate in the record.' },
  Nmax: { label: 'Histogram peaks', group: 'Heart-rate histogram', step: 1, help: 'Number of peaks in the heart-rate histogram.' },
  Nzeros: { label: 'Histogram zeros', group: 'Heart-rate histogram', step: 1, help: 'Number of empty bins in the histogram.' },
  Mode: { label: 'Histogram mode', unit: 'bpm', group: 'Heart-rate histogram', step: 1, help: 'Most common heart rate.' },
  Mean: { label: 'Histogram mean', unit: 'bpm', group: 'Heart-rate histogram', step: 1, help: 'Average heart rate.' },
  Median: { label: 'Histogram median', unit: 'bpm', group: 'Heart-rate histogram', step: 1, help: 'Middle heart rate.' },
  Variance: { label: 'Histogram variance', group: 'Heart-rate histogram', step: 1, help: 'How spread out the heart rate is.' },
  Tendency: { label: 'Histogram tendency', group: 'Heart-rate histogram', step: 1, help: '-1 left-leaning, 0 symmetric, 1 right-leaning.' },
}
export const toDisplay = (f: string, v: number) => v * (UCI_META[f]?.scale ?? 1)
export const fromDisplay = (f: string, v: number) => v / (UCI_META[f]?.scale ?? 1)

// ---------------------------------------------------------------- CTU-UHB
export interface CtuRecord {
  id: string; split: 'dev' | 'test'; ph: number | null; y: number; apgar5: number | null; weeks: number | null
  type: string | null; quality: string | null; figo: string | null; reasons: string | null
  f: Record<string, number | null>; p: Record<string, number>; rank: number
}
export interface CtuData { features: Record<string, string>; models: string[]; records: CtuRecord[] }
export const CTU_MODEL_LABEL: Record<string, string> = {
  'ssl-linear-probe': 'Self-supervised CNN',
  Transformer: 'Transformer',
  XGBoost: 'XGBoost on FIGO features',
}

// ---------------------------------------------------------------- results
type CI = [number, number, number]
export interface Results {
  uci: { top3: string[]; best_single_by_cv: string; models: Record<string, { cv: number; test: Record<string, CI> }> }
  jnu: { top3: string[]; best_single_by_cv: string; models: Record<string, { cv: number; test: Record<string, CI> }> }
  ctu: { top3: string[]; models: Record<string, { cv: number; pooled_auc: CI; test_auc: number; delong_vs_xgboost?: { diff: number; p: number } }> }
}

export const pct = (v: number | null | undefined, d = 0) => (v == null || Number.isNaN(v) ? '–' : `${(v * 100).toFixed(d)}%`)
export function fmt(v: number | null | undefined, d = 1) {
  if (v == null || Number.isNaN(v)) return '–'
  if (Number.isInteger(v)) return String(v)
  return (Math.round(v * 10 ** d) / 10 ** d).toString()
}
export const shortName = (m: string) => m.startsWith('Ensemble: stacking') ? 'Stacked ensemble' : m.startsWith('Ensemble') ? 'Top-3 ensemble' : m

// ---------------------------------------------------------------- raw traces
export interface TraceExample { id: string; y: number; ph: number; apgar5: number; weeks: number; route: string; rank: number; focus: number[] }
export interface TraceModel {
  features: string[]; trees: Node[]; reference_scores: number[]; acidaemia_by_fifth: [number, number][]
  auc: [number, number, number]; same_route_auc: [number, number, number]
}
/** LightGBM score of one recording, as its rank (0 to 1) among the cross-validated scores of the 552 births. */
export function traceScore(m: TraceModel, f: Record<string, number>): number {
  const x = m.features.map((k) => f[k] ?? NaN)
  const raw = m.trees.reduce((s: number, t) => s + leaf(t, x), 0)
  const p = 1 / (1 + Math.exp(-raw)), q = m.reference_scores
  if (p <= q[0]) return 0
  const i = q.findIndex((v) => v >= p)
  return i < 0 ? 1 : (i - 1 + (p - q[i - 1]) / Math.max(q[i] - q[i - 1], 1e-12)) / (q.length - 1)
}
