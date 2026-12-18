import { fmtValue } from '../lib'
import type { DatasetAnalytics, FeatureMeta, Features } from '../types'

/**
 * The record's 21 measurements laid on CTG chart paper. Each row spans the dataset's
 * 5th-95th percentile; the green band is the middle half of Normal records; the dot is this record.
 * A dot outside the Normal band is drawn hollow-ringed in the Suspect ink so it reads without colour.
 */
export function MeasurementStrip({ features, meta, analytics }: {
  features: Features; meta: FeatureMeta[]; analytics: DatasetAnalytics | null
}) {
  const groups = meta.reduce<Record<string, FeatureMeta[]>>((acc, f) => {
    ;(acc[f.group] ||= []).push(f)
    return acc
  }, {})
  return (
    <div className="rounded-[10px] border border-rule bg-paper p-3 sm:p-5">
      <div className="grid gap-x-10 gap-y-5 lg:grid-cols-2">
        {Object.entries(groups).map(([group, fs]) => (
          <div key={group}>
            <h3 className="mb-1.5 text-sm font-bold text-teal-800">{group}</h3>
            <ul className="divide-y divide-rule">
              {fs.map((f) => {
                const v = features[f.key]
                const lo = f.p05, hi = f.p95
                const pos = (x: number) => hi === lo ? (x === lo ? 50 : x < lo ? 0 : 100) : Math.min(100, Math.max(0, ((x - lo) / (hi - lo)) * 100))
                const n = analytics?.features[f.key]?.per_class.Normal
                const outside = n ? v < n.q1 || v > n.q3 : false
                const clipped = v < lo || v > hi
                return (
                  <li key={f.key} className="grid break-inside-avoid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 py-2 text-sm"
                    title={`${f.name}: ${fmtValue(v)} ${f.unit}${n ? `. Normal records: middle half ${fmtValue(n.q1)}–${fmtValue(n.q3)}` : ''}`}>
                    <span>{f.name} <span className="text-muted">({f.key})</span></span>
                    <div className="relative col-span-2 row-start-2 mx-2 h-5" aria-hidden>
                      <div className="absolute inset-x-0 top-1/2 h-px bg-teal-200" />
                      {n && (
                        <div className="absolute top-1 h-3 rounded-sm bg-normal/25"
                          style={{ left: `${pos(n.q1)}%`, width: `${Math.max(pos(n.q3) - pos(n.q1), 1)}%` }} />
                      )}
                      <div className={`absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full ${outside ? 'border-2 border-suspect-ink bg-paper' : 'bg-teal-800'}`}
                        style={{ left: `${pos(v)}%` }} />
                      {clipped && <span className={`absolute top-0 text-[10px] text-muted ${v < lo ? 'left-0' : 'right-0'}`}>{v < lo ? '◀' : '▶'}</span>}
                    </div>
                    <span className="text-right font-bold tabular-nums">{fmtValue(v)} {f.unit}</span>
                  </li>
                )
              })}
            </ul>
          </div>
        ))}
      </div>
      <div className="mt-4 flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted">
        {analytics && <span className="flex items-center gap-1.5"><span className="inline-block h-2.5 w-5 rounded-sm bg-normal/25" />Middle half of Normal records</span>}
        <span className="flex items-center gap-1.5"><span className="inline-block h-2.5 w-2.5 rounded-full bg-teal-800" />This record</span>
        {analytics && <span className="flex items-center gap-1.5"><span className="inline-block h-2.5 w-2.5 rounded-full border-2 border-suspect-ink" />Outside the shaded band</span>}
        <span>Dataset 5th–95th percentiles · Arrows indicate values beyond the scale</span>
      </div>
    </div>
  )
}
