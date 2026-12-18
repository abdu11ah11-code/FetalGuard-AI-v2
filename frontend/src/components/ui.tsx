import { AlertTriangle, CheckCircle2, CircleAlert, Loader2, OctagonAlert } from 'lucide-react'
import type { ReactNode } from 'react'
import { CLASS_FILL, CLASS_INK, CLASSES, pct } from '../lib'
import type { ClassName, Priority, Probabilities } from '../types'

const ICON = { Normal: CheckCircle2, Suspect: AlertTriangle, Pathological: OctagonAlert }
const BG: Record<ClassName, string> = { Normal: 'bg-normal-bg', Suspect: 'bg-suspect-bg', Pathological: 'bg-path-bg' }

export function StatusBadge({ cls, size = 'md' }: { cls: ClassName; size?: 'sm' | 'md' | 'lg' }) {
  const Icon = ICON[cls]
  const s = size === 'lg' ? 'text-lg px-3 py-1 gap-2' : size === 'sm' ? 'text-xs px-2 py-0.5 gap-1' : 'text-sm px-2.5 py-0.5 gap-1.5'
  return (
    <span className={`inline-flex items-center rounded-full font-bold ${BG[cls]} ${s}`} style={{ color: CLASS_INK[cls] }}>
      <Icon aria-hidden size={size === 'lg' ? 20 : size === 'sm' ? 13 : 15} strokeWidth={2.4} />
      {cls}
    </span>
  )
}

export function PriorityBadge({ priority }: { priority: Priority }) {
  const style =
    priority === 'Urgent review' ? 'border-path-ink text-path-ink' :
    priority === 'Review' ? 'border-suspect-ink text-suspect-ink' : 'border-rule text-muted'
  return (
    <span className={`inline-flex items-center gap-1 whitespace-nowrap rounded-md border px-2 py-0.5 text-xs font-bold ${style}`}>
      {priority !== 'Routine' && <CircleAlert aria-hidden size={13} />}
      {priority}
    </span>
  )
}

/** Three horizontal bars, one per class, value printed in text ink beside each. */
export function ProbabilityBars({ p, highlight }: { p: Probabilities; highlight?: ClassName }) {
  return (
    <div className="space-y-2.5" role="list" aria-label="Estimated class probabilities">
      {CLASSES.map((c) => (
        <div key={c} role="listitem" className="grid grid-cols-[6rem_minmax(0,1fr)_3.5rem] items-center gap-3">
          <span className={`text-sm ${highlight === c ? 'font-bold' : 'text-muted'}`}>{c}</span>
          <div className="h-3 rounded-r bg-hair" aria-hidden>
            <div className="h-3 rounded-r" style={{ width: `${Math.max(p[c] * 100, 0.6)}%`, background: CLASS_FILL[c] }} />
          </div>
          <span className={`text-right text-sm ${highlight === c ? 'font-bold' : ''}`}>{pct(p[c], p[c] < 0.01 && p[c] > 0 ? 1 : 0)}</span>
        </div>
      ))}
    </div>
  )
}

export function Panel({ title, action, children, className = '', subtitle }: {
  title?: ReactNode; subtitle?: ReactNode; action?: ReactNode; children: ReactNode; className?: string
}) {
  return (
    <section className={`min-w-0 rounded-xl border border-rule bg-paper ${className}`}>
      {(title || subtitle || action) && (
        <header className="flex flex-wrap items-start justify-between gap-3 px-4 pt-4 sm:px-5">
          <div>
            {title && <h2 className="text-xl font-bold">{title}</h2>}
            {subtitle && <p className="mt-0.5 max-w-[65ch] text-sm text-muted">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      <div className="p-4 sm:p-5">{children}</div>
    </section>
  )
}

export function PageHeader({ title, intro, children }: { title: string; intro?: ReactNode; children?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="font-bold">{title}</h1>
        {intro && <p className="mt-1 max-w-[65ch] text-muted">{intro}</p>}
      </div>
      {children}
    </div>
  )
}

export function Loading({ label = 'Loading' }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 py-10 text-muted" role="status">
      <Loader2 className="animate-spin text-teal-600" size={18} aria-hidden /> {label}…
    </div>
  )
}

export function ErrorNote({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div role="alert" className="rounded-lg border border-path/40 bg-path-bg px-4 py-3 text-sm text-path-ink">
      <b>Couldn't load this.</b> {message}
      {onRetry && <button type="button" onClick={onRetry} className="ml-3 min-h-11 font-bold underline">Try again</button>}
    </div>
  )
}

export function Button({ children, variant = 'primary', className = '', ...rest }:
  React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: 'primary' | 'secondary' | 'ghost' }) {
  const v =
    variant === 'primary' ? 'bg-teal-600 text-white enabled:hover:bg-teal-700' :
    variant === 'secondary' ? 'border border-teal-600 text-teal-700 bg-paper hover:bg-teal-50' :
    'text-teal-700 hover:bg-teal-50'
  return (
    <button {...rest} className={`inline-flex min-h-11 items-center justify-center gap-2 rounded-lg px-4 py-2 text-sm font-bold transition-colors disabled:cursor-not-allowed ${v} ${className}`}>
      {children}
    </button>
  )
}

export function Stat({ label, value, detail }: { label: string; value: ReactNode; detail?: ReactNode }) {
  return (
    <div>
      <div className="text-sm text-muted">{label}</div>
      <div className="mt-0.5 text-[2rem] font-bold leading-none tracking-[-0.02em]">{value}</div>
      {detail && <div className="mt-1.5 text-sm text-muted">{detail}</div>}
    </div>
  )
}

/** Segmented control used for tabs and filters. */
export function Segmented<T extends string>({ options, value, onChange, label }: {
  options: { value: T; label: ReactNode }[]; value: T; onChange: (v: T) => void; label: string
}) {
  return (
    <div role="group" aria-label={label} className="inline-flex max-w-full flex-wrap rounded-lg border border-rule bg-paper p-1">
      {options.map((o) => (
        <button key={o.value} type="button" aria-pressed={value === o.value} onClick={() => onChange(o.value)}
          className={`min-h-11 rounded-md px-3 py-1.5 text-sm font-bold transition-colors ${value === o.value ? 'bg-teal-600 text-white' : 'text-muted hover:text-ink'}`}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-sm text-muted">
      {items.map((i) => (
        <li key={i.label} className="flex items-center gap-1.5">
          <span aria-hidden className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: i.color }} />
          {i.label}
        </li>
      ))}
    </ul>
  )
}

export function ChartTooltip({ active, payload, label, fmt, title }: {
  active?: boolean; payload?: Array<{ name: string; value: number; color?: string; fill?: string; payload?: Record<string, unknown> }>
  label?: string | number; fmt?: (v: number, name: string) => string; title?: (label: string | number | undefined, payload: unknown) => ReactNode
}) {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-lg border border-rule bg-paper px-3 py-2 text-sm">
      <div className="mb-1 font-bold">{title ? title(label, payload[0]?.payload) : label}</div>
      {payload.map((p) => (
        <div key={p.name} className="flex items-center gap-2">
          <span aria-hidden className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: p.color || p.fill }} />
          <span className="text-muted">{p.name}</span>
          <span className="ml-auto pl-4 font-bold">{fmt ? fmt(p.value, p.name) : p.value}</span>
        </div>
      ))}
    </div>
  )
}
