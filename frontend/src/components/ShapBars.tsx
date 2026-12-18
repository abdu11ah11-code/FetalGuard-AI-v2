import { useState } from 'react'
import { useMeta } from '../meta'
import type { Contribution } from '../types'

export function ShapBars({ contributions, cls, top = 8, names }: {
  contributions: Contribution[]; cls: string; top?: number; names?: Record<string, string>
}) {
  const { features } = useMeta()
  const [expanded, setExpanded] = useState(false)
  const rows = [...contributions].sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact))
  const max = Math.abs(rows[0]?.impact ?? 0) || 1
  if (!rows.length) return <p>No contributions available.</p>
  return (
    <div className="min-w-0 text-sm tabular-nums">
      <div className="flex flex-wrap justify-between gap-2 border-b border-rule pb-2 font-bold">
        <span>Effect on {cls}</span><span>SHAP</span>
      </div>
      <ol className="divide-y divide-rule">
        {rows.slice(0, expanded ? rows.length : top).map(({ feature, value, impact }) => {
          const meta = features.find(f => f.key === feature)
          const positive = impact > 0
          const magnitude = Math.abs(impact)
          return (
            <li key={feature} className="py-2">
              <div className="flex flex-wrap items-baseline justify-between gap-x-3">
                <span><b>{names?.[feature] ?? meta?.name ?? feature}</b> <span className="text-muted">({feature}) · {value} {meta?.unit}</span></span>
                <span className={positive ? 'text-teal-700' : 'text-[#554585]'}>
                  {positive ? 'Raises' : impact < 0 ? 'Lowers' : 'No change'} <b>{positive ? '+' : ''}{magnitude && magnitude < 0.001 ? impact.toExponential(1) : impact.toFixed(3)}</b>
                </span>
              </div>
              <div aria-hidden className="relative mt-1 h-3 rounded bg-page">
                <div className={positive ? 'absolute inset-y-0 left-1/2 rounded-r bg-teal-600' : 'absolute inset-y-0 right-1/2 rounded-l bg-[#7056A4]'}
                  style={{ width: (50 * magnitude / max) + '%' }} />
                <div className="absolute -inset-y-0.5 left-1/2 w-px bg-ink" />
              </div>
            </li>
          )
        })}
      </ol>
      {rows.length > top && <button type="button" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}
        className="mt-2 rounded-[10px] border border-rule bg-paper px-4 py-2 font-bold text-teal-700 hover:bg-teal-50">
        {expanded ? 'Show strongest ' + top : 'Show all ' + rows.length}
      </button>}
    </div>
  )
}
