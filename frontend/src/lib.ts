import { useCallback, useEffect, useRef, useState } from 'react'
import type { ClassName } from './types'

export const CLASSES: ClassName[] = ['Normal', 'Suspect', 'Pathological']

/** Fill colours for marks (status palette: reserved for the three classes). */
export const CLASS_FILL: Record<ClassName, string> = {
  Normal: '#0aac23',
  Suspect: '#f2a600',
  Pathological: '#dc3c3d',
}
/** Text-safe inks for the same classes (>= 4.5:1 on white). */
export const CLASS_INK: Record<ClassName, string> = {
  Normal: '#10662c',
  Suspect: '#845400',
  Pathological: '#b3261e',
}

/** Categorical series for the four models, fixed order (validated palette slots). */
export const MODEL_COLOR: Record<string, string> = {
  SVM: '#257de0',
  'Random Forest': '#f47230',
  XGBoost: '#00b894',
  MLP: '#6a4ce2',
}
export const MODELS = ['SVM', 'Random Forest', 'XGBoost', 'MLP']

export const pct = (v: number | null | undefined, digits = 0) =>
  v === null || v === undefined || Number.isNaN(v) ? '–' : `${(v * 100).toFixed(digits)}%`
export const num = (v: number, digits = 3) => v.toFixed(digits)

/** Format a CTG measurement at the precision it is recorded with. */
export function fmtValue(v: number) {
  if (Number.isInteger(v)) return String(v)
  if (Math.abs(v) < 0.1) return v.toFixed(3)
  return String(Math.round(v * 100) / 100)
}

export function fmtDate(iso: string) {
  const d = new Date(iso)
  return d.toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}

/** Tiny data hook: { data, error, loading, reload } */
export function useApi<T>(fn: () => Promise<T>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  // A slow response from an earlier filter or record must never replace the current view.
  const generation = useRef(0)
  const load = useCallback(() => {
    const current = ++generation.current
    setLoading(true)
    setError(null)
    Promise.resolve().then(fn).then(
      value => {
        if (current === generation.current) setData(value)
      },
      (e: unknown) => {
        if (current === generation.current) setError(e instanceof Error ? e.message : String(e))
      },
    ).finally(() => {
      if (current === generation.current) setLoading(false)
    })
    // Callers pass a dependency list for their request parameters.
    // oxlint-disable-next-line react/use-memo, react-hooks/exhaustive-deps
  }, deps)
  useEffect(() => {
    load()
    // Invalidate outstanding responses, including retries.
    // oxlint-disable-next-line react-hooks/exhaustive-deps
    return () => { generation.current++ }
  }, [load])
  return { data, error, loading, reload: load }
}
