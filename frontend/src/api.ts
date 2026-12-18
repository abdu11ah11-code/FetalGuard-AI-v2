import type {
  AssessmentDetail, Assessment, BatchResult, DatasetAnalytics, Features, GlobalShap, Meta,
  ModelReport, Overview, Sample, SampleRow, ClassName,
} from './types'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(path, init)
  } catch {
    throw new ApiError(0, 'The API is not reachable. Start it with: uvicorn backend.main:app')
  }
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (typeof body.detail === 'string') msg = body.detail
      else if (Array.isArray(body.detail)) msg = body.detail.map((d: { loc: string[]; msg: string }) => `${d.loc.at(-1)}: ${d.msg}`).join('; ')
    } catch { /* not JSON */ }
    throw new ApiError(res.status, msg)
  }
  if (res.status === 204) return undefined as T
  return res.json() as Promise<T>
}

const qs = (params: Record<string, string | number | boolean | undefined | null>) => {
  const p = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== '') p.set(k, String(v))
  const s = p.toString()
  return s ? `?${s}` : ''
}

export interface HistoryFilters {
  predicted_class?: string
  priority?: string
  source?: string
  q?: string
  date_from?: string
  date_to?: string
  batch_id?: string
}

const liveApi = {
  meta: () => request<Meta>('/api/meta'),
  overview: () => request<Overview>('/api/overview'),
  dataset: () => request<DatasetAnalytics>('/api/analytics/dataset'),
  models: () => request<ModelReport>('/api/models'),
  globalShap: () => request<GlobalShap>('/api/explain/global'),
  samples: (cls?: ClassName, limit = 200) => request<{ total: number; items: SampleRow[] }>(`/api/samples${qs({ cls, limit })}`),
  sample: (id: string) => request<Sample>(`/api/samples/${encodeURIComponent(id)}`),
  randomSample: (cls?: ClassName) => request<Sample>(`/api/samples/random${qs({ cls })}`),
  predict: (body: { features: Features; source: 'manual' | 'sample'; save?: boolean; record_id?: string; reference_label?: ClassName | null; notes?: string }) =>
    request<AssessmentDetail>('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  batch: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return request<BatchResult>('/api/predict/batch', { method: 'POST', body: fd })
  },
  assessments: (f: HistoryFilters & { limit?: number; offset?: number }) =>
    request<{ total: number; items: Assessment[] }>(`/api/assessments${qs({ ...f })}`),
  assessment: (id: number | string) => request<AssessmentDetail>(`/api/assessments/${id}`),
  deleteAssessment: (id: number) => request<void>(`/api/assessments/${id}`, { method: 'DELETE' }),
  exportUrl: (f: HistoryFilters) => `/api/assessments/export.csv${qs({ ...f })}`,
  exportCsv: (f: HistoryFilters & { flagged?: boolean }) => fetch(`/api/assessments/export.csv${qs({ ...f })}`).then((r) => r.text()),
  reportUrl: (id: number) => `/api/reports/${id}`,
}

/** True in the online preview build (`npm run build:demo`): no API, precomputed results. */
export const IS_STATIC = import.meta.env.VITE_STATIC === '1'

type Live = typeof liveApi
const loadStatic = import.meta.env.VITE_STATIC === '1' ? () => import('./staticApi').then((m) => m.staticApi) : null

function route<K extends keyof Live>(k: K): Live[K] {
  if (!loadStatic || k === 'exportUrl' || k === 'reportUrl') return liveApi[k]
  return ((...args: unknown[]) =>
    loadStatic().then((s) => (s[k as keyof typeof s] as (...a: unknown[]) => unknown)(...args))) as unknown as Live[K]
}

export const api = Object.fromEntries(
  (Object.keys(liveApi) as (keyof Live)[]).map((k) => [k, route(k)]),
) as Live
