import { useMemo } from 'react'

/** Illustrative (synthetic) CTG: fetal heart rate on top, contractions below. Not patient data. */
function rng(seed: number) {
  return () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646 }
}

function makeTrace(kind: 'normal' | 'concerning', n = 600) {
  const r = rng(kind === 'normal' ? 7 : 11)
  const base = kind === 'normal' ? 138 : 150
  const amp = kind === 'normal' ? 6 : 2.2
  const fhr: number[] = []
  const uc: number[] = []
  let wander = 0
  const contractions = kind === 'normal' ? [90, 260, 430] : [70, 210, 350, 490]
  const accels = kind === 'normal' ? [160, 330, 520] : []
  for (let i = 0; i < n; i++) {
    wander = wander * 0.93 + (r() - 0.5) * amp
    let v = base + wander + Math.sin(i / 9) * amp * 0.4
    for (const a of accels) v += 22 * Math.exp(-(((i - a) / 14) ** 2))
    let c = 8
    for (const t of contractions) {
      c += 62 * Math.exp(-(((i - t) / 22) ** 2))
      if (kind === 'concerning') v -= 30 * Math.exp(-(((i - t - 28) / 20) ** 2)) // late decelerations
    }
    fhr.push(v)
    uc.push(c + (r() - 0.5) * 2)
  }
  return { fhr, uc }
}

export function Trace({ kind = 'normal', height = 260, labels = true, animate = true }:
  { kind?: 'normal' | 'concerning'; height?: number; labels?: boolean; animate?: boolean }) {
  const { fhr, uc } = useMemo(() => makeTrace(kind), [kind])
  const W = 1200
  const top = height * 0.66
  const y = (v: number) => ((200 - v) / 120) * top // 80-200 bpm
  const yc = (v: number) => top + 14 + ((100 - v) / 100) * (height - top - 22)
  const path = (arr: number[], f: (v: number) => number) => arr.map((v, i) => `${i ? 'L' : 'M'}${((i / (arr.length - 1)) * W).toFixed(1)} ${f(v).toFixed(1)}`).join('')
  const pen = kind === 'normal' ? '#102338' : '#b3261e'
  return (
    <div className="ctg-paper rounded-2xl border border-rule overflow-hidden relative" style={{ height }}>
      <svg viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" className="absolute inset-0 w-full h-full">
        <rect x="0" y={y(160)} width={W} height={y(110) - y(160)} fill="#10662c" opacity="0.07" />
        <line x1="0" x2={W} y1={top + 7} y2={top + 7} stroke="#aabdcf" strokeWidth="2" />
        <path d={path(fhr, y)} fill="none" stroke={pen} strokeWidth="2" vectorEffect="non-scaling-stroke" strokeLinejoin="round"
          style={animate ? ({ strokeDasharray: 4000, ['--len' as string]: 4000, animation: 'draw 3.2s ease-out both' }) : undefined} pathLength={4000} />
        <path d={path(uc, yc)} fill="none" stroke="#234bcc" strokeWidth="1.6" vectorEffect="non-scaling-stroke"
          style={animate ? ({ strokeDasharray: 4000, ['--len' as string]: 4000, animation: 'draw 3.2s ease-out .3s both' }) : undefined} pathLength={4000} />
      </svg>
      {labels && (
        <>
          <span className="absolute left-3 top-2 text-[11px] font-bold tracking-wider uppercase text-muted bg-white/80 rounded px-1.5">Baby's heart rate</span>
          <span className="absolute left-3 text-[11px] font-bold tracking-wider uppercase text-muted bg-white/80 rounded px-1.5" style={{ top: top + 12 }}>Contractions</span>
          <span className="absolute right-3 top-2 text-[11px] text-muted bg-white/80 rounded px-1.5">Illustration, not patient data</span>
        </>
      )}
    </div>
  )
}
