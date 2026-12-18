import type { ReactNode } from 'react'
import { CLASS_BG, CLASS_COLOR, type ClassName, pct } from '../data'

export function HeartMark({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden>
      <rect width="32" height="32" rx="9" fill="#18202e" />
      <path d="M4 17h6l2-5 3 10 3-14 3 9h7" fill="none" stroke="#e8705f" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

export function Page({ children }: { children: ReactNode }) {
  return <div className="mx-auto max-w-6xl px-5">{children}</div>
}

export function PageHead({ eyebrow, title, children }: { eyebrow: string; title: ReactNode; children?: ReactNode }) {
  return (
    <div className="pt-12 pb-8 fade-up">
      <div className="eyebrow text-pen">{eyebrow}</div>
      <h1 className="display text-4xl md:text-5xl font-semibold mt-2 max-w-3xl">{title}</h1>
      {children && <div className="mt-4 text-lg text-ink-2 max-w-3xl">{children}</div>}
    </div>
  )
}

export function ClassChip({ c, label }: { c: ClassName; label?: string }) {
  return (
    <span className="chip" style={{ background: CLASS_BG[c], color: CLASS_COLOR[c] }}>
      <span className="w-2 h-2 rounded-full" style={{ background: CLASS_COLOR[c] }} />
      {label ?? c}
    </span>
  )
}

export function ProbBars({ p, highlight }: { p: number[]; highlight?: number }) {
  const names: ClassName[] = ['Normal', 'Suspect', 'Pathological']
  return (
    <div className="space-y-2.5">
      {names.map((n, i) => (
        <div key={n} className="grid grid-cols-[110px_1fr_52px] items-center gap-3 text-[15px]">
          <span className={i === highlight ? 'font-bold' : 'text-ink-2'}>{n}</span>
          <div className="h-3 rounded-full bg-hair overflow-hidden">
            <div className="h-full rounded-full transition-[width] duration-500" style={{ width: `${Math.max(p[i] * 100, 0.8)}%`, background: CLASS_COLOR[n] }} />
          </div>
          <span className="tnum text-right font-bold">{pct(p[i])}</span>
        </div>
      ))}
    </div>
  )
}

export function Stat({ value, label, sub }: { value: ReactNode; label: string; sub?: ReactNode }) {
  return (
    <div>
      <div className="display text-4xl font-semibold tnum">{value}</div>
      <div className="mt-1 font-bold">{label}</div>
      {sub && <div className="text-sm text-muted mt-0.5">{sub}</div>}
    </div>
  )
}

export function Note({ children, tone = 'info' }: { children: ReactNode; tone?: 'info' | 'warn' }) {
  const s = tone === 'warn' ? 'bg-suspect-bg text-[#7a5212]' : 'bg-info-bg text-info'
  return <div className={`rounded-xl px-4 py-3 text-[15px] ${s}`}>{children}</div>
}

export function Loading({ error }: { error?: string | null }) {
  return <div className="py-24 text-center text-muted">{error ? `Something went wrong: ${error}` : 'Loading…'}</div>
}
