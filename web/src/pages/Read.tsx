import { useEffect, useMemo, useRef, useState } from 'react'
import { CtgViewer, describeEvent } from '../components/CtgViewer'
import { Loading, Note, Page, PageHead } from '../components/ui'
import { analyse, parseCsv, parseCtuDat, type Analysis } from '../ctg'
import { type TraceExample, type TraceModel, fmt, traceScore, useData } from '../data'

const FIGO = [
  { name: 'Normal', cls: 'bg-normal-bg text-normal' },
  { name: 'Suspicious', cls: 'bg-suspect-bg text-suspect' },
  { name: 'Pathological', cls: 'bg-path-bg text-path' },
]
type Source = { kind: 'example'; id: string } | { kind: 'file'; name: string; note: string }

export default function Read() {
  const { data: examples, error } = useData<TraceExample[]>('traces')
  const { data: model, error: e2 } = useData<TraceModel>('trace_model')
  const [src, setSrc] = useState<Source | null>(null)
  const [a, setA] = useState<Analysis | null>(null)
  const [msg, setMsg] = useState<string | null>(null)
  const [reveal, setReveal] = useState(false)
  const file = useRef<HTMLInputElement>(null)
  const ticket = useRef(0)

  const openExample = async (id: string) => {
    const t = ++ticket.current
    setMsg(null); setReveal(false)
    try {
      const r = await fetch(`${import.meta.env.BASE_URL}traces/${id}.dat`)
      if (!r.ok) throw new Error(`The recording could not be loaded (${r.status}).`)
      const { fhr, uc } = parseCtuDat(await r.arrayBuffer())
      const res = analyse(fhr, uc)
      if (t === ticket.current) { setA(res); setSrc({ kind: 'example', id }) }
    } catch (e) { if (t === ticket.current) setMsg((e as Error).message) }
  }
  const openFile = async (f: File | undefined) => {
    if (!f) return
    const t = ++ticket.current
    setMsg(null)
    try {
      if (f.size > 30e6) throw new Error('The file is larger than 30 MB. Please cut it to the part you want read.')
      const p = parseCsv(await f.text())
      const res = analyse(p.fhr, p.uc, p.fs)
      if (t === ticket.current) { setA(res); setSrc({ kind: 'file', name: f.name, note: p.note }) }
    } catch (e) { if (t === ticket.current) setMsg((e as Error).message) }
  }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { if (examples && !src) void openExample(examples[0].id) }, [examples])

  if (!examples || !model) return <Loading error={error || e2} />
  const ex = src?.kind === 'example' ? examples.find((e) => e.id === src.id) : undefined

  return (
    <Page>
      <PageHead eyebrow="Study 03 · raw signal" title="Read a CTG recording">
        Open a real recording from labour, or your own CSV file. The page cleans the signal, marks every rise and dip, applies the FIGO guideline and compares the recording with 552 past births. Files stay in your browser.
      </PageHead>

      <div className="card p-4 md:p-5">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm font-bold text-muted mr-1">Birth</span>
          {examples.map((e) => (
            <button key={e.id} onClick={() => openExample(e.id)} aria-pressed={ex?.id === e.id}
              className={`px-3 py-1.5 rounded-full text-sm font-bold border tnum transition-colors ${ex?.id === e.id ? 'bg-ink text-white border-ink' : 'border-rule hover:border-ink'}`}>{e.id}</button>
          ))}
        </div>
        <div className="mt-4 pt-4 border-t border-rule flex flex-wrap items-center gap-x-4 gap-y-2"
          onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); void openFile(e.dataTransfer.files[0]) }}>
          <button className="btn btn-ghost" onClick={() => file.current?.click()}>Open a CSV file</button>
          <input ref={file} type="file" accept=".csv,.txt,text/csv" className="hidden" aria-label="CSV file"
            onChange={(e) => { void openFile(e.target.files?.[0]); e.target.value = '' }} />
          <span className="text-sm text-muted">One row per reading, with a column named FHR. Columns named UC and time (seconds) are used if present. At least 10 minutes.</span>
        </div>
        {msg && <p role="alert" className="mt-3 text-path font-bold">{msg}</p>}
      </div>

      {a && src && (
        <>
          <section className="card p-4 md:p-6 mt-6">
            <div className="flex flex-wrap items-baseline justify-between gap-3 mb-3">
              <h2 className="display text-2xl font-semibold">{src.kind === 'example' ? `Birth ${src.id}` : src.name}</h2>
              <span className="text-sm text-muted">Last {Math.round(a.minutes)} monitored minutes of {Math.round(a.recordingMin)}</span>
            </div>
            <CtgViewer a={a} focus={ex?.focus} />
            {src.kind === 'file' && <p className="text-sm text-muted mt-3">{src.note}</p>}
            {a.removedAtEndS >= 60 && (
              <p className="text-sm text-ink-2 mt-3">The heart-rate signal stopped {Math.round(a.removedAtEndS / 60)} min before the end of the file. That stretch is left out, because a model can use it to guess that a Caesarean was under way.</p>
            )}
          </section>

          <div className="mt-6 grid lg:grid-cols-[1.25fr_1fr] gap-6 items-start">
            <Guideline a={a} />
            <div className="space-y-6">
              <Score a={a} model={model} heldOutRank={ex?.rank} />
              {ex && <Outcome ex={ex} open={reveal} onOpen={() => setReveal(true)} />}
            </div>
          </div>
          <div className="mt-6"><Note tone="warn">Research demo. It misses sick babies and raises alarms for healthy ones, so it must never guide anyone's care.</Note></div>
        </>
      )}
      <p className="text-sm text-muted mt-6">Recordings: CTU-UHB Intrapartum Cardiotocography Database, PhysioNet (Chudáček et al., 2014), Open Data Commons Attribution License 1.0.</p>
    </Page>
  )
}

function Guideline({ a }: { a: Analysis }) {
  const f = a.features
  const dips = a.events.filter((e) => e.kind === 'deceleration'), rises = a.events.length - dips.length
  const rows: [string, string, string][] = a.figo == null ? [] : [
    ['Baseline heart rate', `${fmt(f.figo_baseline_bpm, 0)} bpm`, '110 to 160'],
    ['Variability', `${fmt(f.figo_var_amp_median_bpm, 0)} bpm`, '5 to 25'],
    ['Short-term variation', `${fmt(f.figo_stv_ms, 1)} ms`, '3 or more'],
    ['Rises (accelerations)', String(rises), ''],
    ['Dips (decelerations)', String(dips.length), ''],
    ['Contractions', a.uc ? `${fmt(f.figo_contractions_per_10min, 1)} per 10 min` : 'not recorded', '5 or fewer'],
  ]
  const worst = [...dips].sort((p, q) => q.amp * q.dur - p.amp * p.dur).slice(0, 3)
  return (
    <section className="card p-6">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="display text-xl font-semibold">What the guideline says</h2>
        {a.figo != null && <span className={`chip ${FIGO[a.figo].cls}`}>{FIGO[a.figo].name}</span>}
      </div>
      <ul className="mt-2 text-ink-2 list-disc pl-5">{a.reasons.map((r) => <li key={r} className="first-letter:uppercase">{r}</li>)}</ul>
      {rows.length > 0 && (
        <table className="mt-5 w-full text-[15px]">
          <thead><tr className="text-left text-sm text-muted"><th className="font-normal pb-1">Measured</th><th className="font-normal pb-1">This recording</th><th className="font-normal pb-1">Usual range</th></tr></thead>
          <tbody>{rows.map(([l, v, n]) => <tr key={l} className="border-t border-hair"><td className="py-2">{l}</td><td className="py-2 font-bold tnum">{v}</td><td className="py-2 text-muted tnum">{n}</td></tr>)}</tbody>
        </table>
      )}
      {worst.length > 0 && (
        <>
          <h3 className="font-bold mt-5">Largest dips</h3>
          <ul className="mt-1 text-[15px] text-ink-2 space-y-0.5">
            {worst.map((e) => <li key={e.start} className="tnum">{describeEvent(e)}, {fmt(a.minutes - e.start / 240, 0)} min before the end</li>)}
          </ul>
        </>
      )}
      <p className="text-sm text-muted mt-5">In these 552 births the FIGO class barely separated the babies who were short of oxygen from the others (ROC-AUC 0.52).</p>
    </section>
  )
}

const POOR = 0.6
function Score({ a, model, heldOutRank }: { a: Analysis; model: TraceModel; heldOutRank?: number }) {
  const rank = useMemo(() => heldOutRank ?? traceScore(model, a.features), [a, model, heldOutRank])
  if (a.quality < POOR || a.figo == null) {
    return (
      <section className="card p-6">
        <h2 className="display text-xl font-semibold">No model score</h2>
        <p className="mt-2 text-ink-2">{a.figo == null ? 'The baseline heart rate cannot be determined.' : `Only ${Math.round(a.quality * 100)}% of the heart-rate signal is usable.`} On recordings like this the models did little better than guessing, so no score is shown.</p>
      </section>
    )
  }
  const k = Math.min(4, Math.max(0, Math.ceil(rank * 5) - 1))
  const [c, n] = model.acidaemia_by_fifth[k]
  return (
    <section className="card p-6">
      <h2 className="display text-xl font-semibold">Compared with 552 past births</h2>
      <p className="mt-2"><span className="display text-4xl font-semibold tnum">{Math.round(rank * 100)}</span><span className="text-muted"> of 100 (100 = most like the babies short of oxygen)</span></p>
      <div className="mt-4 grid grid-cols-5 gap-1.5 text-center" role="img" aria-label={`Acidaemia rate in each fifth of the score: ${model.acidaemia_by_fifth.map(([p, q]) => `${p} of ${q}`).join(', ')}`}>
        {model.acidaemia_by_fifth.map(([p, q], i) => (
          <div key={i} className={`rounded-lg py-2 ${i === k ? 'bg-pen text-white' : 'bg-hair text-ink-2'}`}>
            <div className="font-bold tnum">{Math.round((100 * p) / q)}%</div>
          </div>
        ))}
      </div>
      <p className="mt-3 text-ink-2">In the fifth of births scored like this one, {c} of {n} babies had acidaemia (cord pH below 7.05).</p>
      <p className="mt-3 text-sm text-muted">
        LightGBM on 38 measurements, ROC-AUC {model.auc[0].toFixed(2)} ({model.auc[1].toFixed(2)} to {model.auc[2].toFixed(2)}) in cross-validation.
        {heldOutRank != null ? ' The score shown comes from a model that never saw this birth.' : ' It was trained on births at 37 weeks or later in one Czech hospital.'}
      </p>
    </section>
  )
}

function Outcome({ ex, open, onOpen }: { ex: TraceExample; open: boolean; onOpen: () => void }) {
  return (
    <section className="card p-6">
      <h2 className="display text-xl font-semibold">What happened to this baby?</h2>
      {!open ? (
        <>
          <p className="mt-2 text-ink-2">Read the trace and decide first.</p>
          <button className="btn btn-primary mt-4" onClick={onOpen}>Show the outcome</button>
        </>
      ) : (
        <>
          <p className={`display text-2xl font-semibold mt-2 ${ex.y ? 'text-path' : 'text-normal'}`}>{ex.y ? 'Acidaemia' : 'No acidaemia'}</p>
          <p className="text-ink-2 mt-1">Cord pH {ex.ph.toFixed(2)}, Apgar {ex.apgar5} at 5 minutes, {ex.weeks} weeks, {ex.route}.</p>
        </>
      )}
    </section>
  )
}
