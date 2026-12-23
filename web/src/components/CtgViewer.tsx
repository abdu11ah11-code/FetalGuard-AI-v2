import { useEffect, useMemo, useRef, useState } from 'react'
import type { Analysis, CtgEvent } from '../ctg'

const MIN_PX = 30, LEFT = 46, TOP = 26, FHR_H = 260, GAP = 26, UC_H = 96, STRIP = 14
const FS = 4
const EVENT: Record<string, { fill: string; label: string }> = {
  acceleration: { fill: '#10662c', label: 'Rise (acceleration)' },
  deceleration: { fill: '#b3261e', label: 'Dip (deceleration)' },
}
const TYPE_WORD: Record<string, string> = { early: 'early', late: 'late', variable: 'variable', prolonged: 'prolonged', unmatched: 'no matching contraction' }

export function describeEvent(e: CtgEvent) {
  return e.kind === 'acceleration'
    ? `Rise of ${Math.round(e.amp)} bpm for ${Math.round(e.dur)} s`
    : `Dip of ${Math.round(e.amp)} bpm for ${Math.round(e.dur)} s (${TYPE_WORD[e.type ?? 'unmatched']})`
}

/** One 30-minute window on chart paper: heart rate, detected events, contractions, signal quality and, when known, model attention. */
export function CtgViewer({ a, focus }: { a: Analysis; focus?: number[] | null }) {
  const box = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  const [sx, setSx] = useState(0) // axis labels follow the sideways scroll
  useEffect(() => {
    const el = box.current
    if (!el) return
    const ro = new ResizeObserver(() => setWidth(el.clientWidth))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  // The last minutes matter most, so a narrow screen starts scrolled to the end.
  useEffect(() => { if (box.current) box.current.scrollLeft = box.current.scrollWidth }, [a, width])

  // Fill the card; scroll sideways only when a minute would get narrower than MIN_PX.
  const PX_MIN = Math.max(MIN_PX, (width - LEFT - 12) / (a.fhr.length / FS / 60))
  const n = a.fhr.length, W = LEFT + (n / FS / 60) * PX_MIN + 12
  const ucTop = TOP + FHR_H + GAP, stripTop = ucTop + UC_H + 24
  const H = stripTop + STRIP + (focus ? 34 : 0) + 26
  const x = (i: number) => LEFT + (i / FS / 60) * PX_MIN
  const y = (v: number) => TOP + ((200 - Math.min(200, Math.max(60, v))) / 140) * FHR_H
  const yu = (v: number) => ucTop + ((100 - Math.min(100, Math.max(0, v))) / 100) * UC_H
  const [hover, setHover] = useState<number | null>(null)

  const paths = useMemo(() => {
    const line = (arr: Float64Array | null, f: (v: number) => number) => {
      if (!arr) return ''
      let d = '', pen = false
      for (let i = 0; i < arr.length; i += 2) {
        if (Number.isNaN(arr[i])) { pen = false; continue }
        d += `${pen ? 'L' : 'M'}${x(i).toFixed(1)} ${f(arr[i]).toFixed(1)}`
        pen = true
      }
      return d
    }
    return { fhr: line(a.fhr, y), uc: line(a.uc, yu), base: line(a.baseline, y) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [a, PX_MIN])

  const onMove = (e: React.PointerEvent) => {
    const r = e.currentTarget.getBoundingClientRect()
    const i = Math.round(((e.clientX - r.left - LEFT) / PX_MIN) * 60 * FS)
    setHover(i >= 0 && i < n ? i : null)
  }
  const hv = hover == null ? null : { fhr: a.fhr[hover], uc: a.uc?.[hover], ev: a.events.find((q) => hover >= q.start && hover < q.end) }
  const total = n / FS / 60
  const mins = Array.from({ length: Math.floor(total) + 1 }, (_, i) => i)
  const maxF = focus ? Math.max(...focus.map(Math.abs), 1e-6) : 1

  return (
    <div>
      <div className="min-h-[28px] text-sm tnum flex flex-wrap gap-x-5 gap-y-1 items-center" aria-live="off">
        {hv && hover != null ? (
          <>
            <b>{Math.max(0, total - hover / FS / 60).toFixed(1)} min before the end</b>
            <span>Heart rate {Number.isNaN(hv.fhr) ? 'no signal' : `${Math.round(hv.fhr)} bpm`}</span>
            {a.uc && <span>Contraction reading {hv.uc == null || Number.isNaN(hv.uc) ? 'no signal' : Math.round(hv.uc)}</span>}
            {hv.ev && <span className="font-bold" style={{ color: EVENT[hv.ev.kind].fill }}>{describeEvent(hv.ev)}</span>}
          </>
        ) : (
          <>
            {Object.values(EVENT).map((v) => (
              <span key={v.label} className="flex items-center gap-1.5"><span className="w-4 h-3 rounded-sm" style={{ background: v.fill, opacity: .25 }} />{v.label}</span>
            ))}
            <span className="flex items-center gap-1.5"><span className="w-4 border-t-2 border-dashed border-pen" />Baseline</span>
            <span className="text-muted">Point at the trace to read values</span>
          </>
        )}
      </div>
      <div ref={box} onScroll={(e) => setSx(e.currentTarget.scrollLeft)} className="mt-2 overflow-x-auto rounded-xl border border-rule bg-white" tabIndex={0} role="group" aria-label="Recording, scrolls sideways">
        <svg width={W} height={H} onPointerMove={onMove} onPointerLeave={() => setHover(null)} role="img"
          aria-label={`Heart-rate trace, ${Math.round(total)} minutes, with ${a.events.length} detected rises and dips`}>
          <rect x={LEFT} y={y(160)} width={W - LEFT - 12} height={y(110) - y(160)} fill="#10662c" opacity=".06" />
          {[60, 80, 100, 120, 140, 160, 180, 200].map((v) => (
            <line key={v} x1={LEFT} x2={W - 12} y1={y(v)} y2={y(v)} stroke="#d5def5" />
          ))}
          {[0, 50, 100].map((v) => (
            <line key={v} x1={LEFT} x2={W - 12} y1={yu(v)} y2={yu(v)} stroke="#d5def5" />
          ))}
          {mins.map((m) => (
            <g key={m}>
              <line x1={LEFT + m * PX_MIN} x2={LEFT + m * PX_MIN} y1={TOP} y2={TOP + FHR_H} stroke={m % 10 ? '#e9eefb' : '#bfcdf2'} />
              <line x1={LEFT + m * PX_MIN} x2={LEFT + m * PX_MIN} y1={ucTop} y2={ucTop + UC_H} stroke={m % 10 ? '#e9eefb' : '#bfcdf2'} />
              {m % 5 === 0 && <text x={LEFT + m * PX_MIN} y={H - 6} textAnchor={m ? 'middle' : 'start'} fontSize="12" fill="#496073">{Math.round(total) - m === 0 ? 'end' : `-${Math.round(total) - m} min`}</text>}
            </g>
          ))}
          {a.events.map((e) => <rect key={`${e.kind}${e.start}`} x={x(e.start)} y={TOP} width={x(e.end) - x(e.start)} height={FHR_H} fill={EVENT[e.kind].fill} opacity=".11" />)}
          {a.contractions.map((c) => <rect key={c.start} x={x(c.start)} y={ucTop} width={x(c.end) - x(c.start)} height={UC_H} fill="#234bcc" opacity=".07" />)}
          <path d={paths.base} fill="none" stroke="#234bcc" strokeWidth="1.5" strokeDasharray="6 5" />
          <path d={paths.fhr} fill="none" stroke="#102338" strokeWidth="1.6" strokeLinejoin="round" />
          <path d={paths.uc} fill="none" stroke="#234bcc" strokeWidth="1.5" strokeLinejoin="round" />
          {a.minuteQuality.map((q, m) => (
            <rect key={m} x={LEFT + m * PX_MIN + 1} y={stripTop} width={PX_MIN - 2} height={STRIP} rx="3" fill="#234bcc" opacity={0.08 + 0.72 * (q || 0)}>
              <title>{`${Math.round((q || 0) * 100)}% usable`}</title>
            </rect>
          ))}
          {focus && (
            <>
              {focus.map((v, k) => (
                <rect key={k} x={LEFT + (k + 0.5) * PX_MIN + 1} y={stripTop + STRIP + 23} width={PX_MIN - 2} height={9} rx="3" fill="#102338" opacity={0.05 + 0.85 * (Math.abs(v) / maxF)} />
              ))}
            </>
          )}
          <g transform={`translate(${sx} 0)`} pointerEvents="none">
            <rect x={0} y={0} width={LEFT - 1} height={H - 20} fill="#fff" />
            {[60, 80, 100, 120, 140, 160, 180, 200].map((v) => <text key={v} x={LEFT - 8} y={y(v) + 4} textAnchor="end" fontSize="12" fill="#496073">{v}</text>)}
            {[0, 50, 100].map((v) => <text key={v} x={LEFT - 8} y={yu(v) + 4} textAnchor="end" fontSize="12" fill="#496073">{v}</text>)}
            <text x={LEFT + 4} y={TOP - 9} fontSize="13" fontWeight="700" fill="#102338">Baby's heart rate (bpm)</text>
            <text x={LEFT + 4} y={ucTop - 8} fontSize="13" fontWeight="700" fill="#102338">{a.uc ? 'Contractions' : 'Contractions were not in this file'}</text>
            <text x={LEFT + 4} y={stripTop - 6} fontSize="13" fontWeight="700" fill="#102338">Signal quality, minute by minute</text>
            {focus && <text x={LEFT + 4} y={stripTop + STRIP + 18} fontSize="13" fontWeight="700" fill="#102338">Where the network looked (dark = more)</text>}
          </g>
          {hover != null && <line x1={x(hover)} x2={x(hover)} y1={TOP} y2={ucTop + UC_H} stroke="#102338" strokeDasharray="3 3" />}
        </svg>
      </div>
    </div>
  )
}
