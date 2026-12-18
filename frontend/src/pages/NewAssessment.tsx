import { Dices, FileUp, Play, RotateCcw } from 'lucide-react'
import { useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api, IS_STATIC } from '../api'
import { useMeta } from '../meta'
import { Button, ErrorNote, Loading, PageHeader, Panel, PriorityBadge, StatusBadge } from '../components/ui'
import { CLASS_FILL, CLASSES, fmtValue, pct, useApi } from '../lib'
import type { AssessmentDetail, BatchResult, ClassName, FeatureMeta, Sample } from '../types'

import { inspectCsv, numeric } from './assessmentCsv'

// API acceptance limits from CTGFeatures. Observed training ranges remain advisory.
const bounds: Record<string, [number,number]> = {
  LB:[50,250], AC:[0,1], FM:[0,1], UC:[0,1], DL:[0,1], DS:[0,1], DP:[0,1],
  ASTV:[0,100], MSTV:[0,20], ALTV:[0,100], MLTV:[0,100], Width:[0,300],
  Min:[0,300], Max:[0,300], Nmax:[0,50], Nzeros:[0,50], Mode:[0,300],
  Mean:[0,300], Median:[0,300], Variance:[0,1000], Tendency:[-1,1],
}

type Tab = 'manual' | 'sample' | 'csv'

export default function NewAssessment() {
  const [tab, setTab] = useState<Tab>('sample')
  return (
    <>
      <PageHeader title="New assessment" intro="Choose a held-out record, enter 21 measurements or upload a CSV." />
      <div className="mb-5">
        <div className="flex flex-wrap gap-2" role="radiogroup" aria-label="Input method">
          {(['sample','manual','csv'] as const).map((mode,i) => (
            <label key={mode} className={`cursor-pointer rounded-[10px] border px-3 py-3 text-sm font-bold focus-within:ring-2 focus-within:ring-offset-2 focus-within:ring-teal-600 ${tab === mode ? 'border-teal-600 bg-teal-600 text-white' : 'border-rule bg-paper'}`}>
              <input className="sr-only" type="radio" name="mode" checked={tab === mode} onChange={() => setTab(mode)} />
              {['Held-out sample','Manual entry','CSV batch'][i]}
            </label>
          ))}
        </div>
      </div>
      {tab === 'manual' && IS_STATIC && (
        <p className="mb-4 rounded-[10px] bg-teal-50 px-4 py-3 text-sm text-teal-800">This online preview can only show results for held-out records. To score your own values, run the local app (see the README).</p>
      )}
      <div hidden={tab !== 'manual'}><ManualEntry /></div>
      <div hidden={tab !== 'sample'}><SamplePicker /></div>
      <div hidden={tab !== 'csv'}><CsvUpload /></div>
    </>
  )
}

function groupBy(meta: FeatureMeta[]) {
  return meta.reduce<Record<string, FeatureMeta[]>>((acc, f) => { (acc[f.group] ||= []).push(f); return acc }, {})
}

function ManualEntry({ initial, reference, recordId }: { initial?: Record<string, number>; reference?: ClassName; recordId?: string }) {
  const meta = useMeta()
  const nav = useNavigate()
  const medians = useMemo(() => Object.fromEntries(meta.features.map((f) => [f.key, String(f.median)])), [meta])
  const [values, setValues] = useState<Record<string, string>>(
    initial ? Object.fromEntries(Object.entries(initial).map(([k, v]) => [k, String(v)])) : {})
  const [rid, setRid] = useState(recordId ?? '')
  const [notes, setNotes] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [submitted, setSubmitted] = useState(false)
  const [save, setSave] = useState(true)
  const [preview, setPreview] = useState<AssessmentDetail | null>(null)
  const prefix = initial ? 'sample-' : 'manual-'
  const unchanged = initial && meta.features.every(f => Number(values[f.key]) === initial[f.key])
  const issues = meta.features.flatMap((f) => {
    const raw = values[f.key]
    if (raw === undefined || raw.trim() === '') return [{ key: f.key, msg: 'Required' }]
    if (!numeric(raw)) return [{ key: f.key, msg: 'Enter a number' }]
    const [min, max] = bounds[f.key]
    if (Number(raw) < min || Number(raw) > max) return [{ key: f.key, msg: 'Enter a value from '+min+' to '+max }]
    return []
  })
  const warn = (f: FeatureMeta) => {
    const v = Number(values[f.key])
    return !Number.isNaN(v) && values[f.key] !== '' && (v < f.min || v > f.max)
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault()
    if (busy || (IS_STATIC && !initial)) return
    setSubmitted(true)
    if (issues.length) {
      document.getElementById(prefix + issues[0].key)?.focus()
      return
    }
    setBusy(true); setError(null)
    try {
      const features = Object.fromEntries(meta.features.map((f) => [f.key, Number(values[f.key])]))
      const payload = { features, save, source: unchanged ? 'sample' : 'manual', record_id: rid || undefined, reference_label: unchanged ? reference : null, notes: notes || undefined } as const
      const res = await api.predict(payload)
      if (res.id == null) {
        setPreview(res)
        requestAnimationFrame(() => document.getElementById(prefix+'preview-result')?.focus())
        return
      }
      nav(`/results/${res.id}`)
    } catch (err) { setError((err as Error).message) } finally { setBusy(false) }
  }

  return (
    <form onSubmit={submit} noValidate onChange={() => { setPreview(null); setError(null) }} className="tabular-nums">
      {submitted && issues.length > 0 && <div role="alert" className="mb-4 rounded-[10px] border border-rule bg-paper p-4 text-path-ink">
        <b>Check {issues.length} measurements</b>
        <ul className="flex flex-wrap gap-3">{issues.map(i => <li key={i.key}><a className="underline" href={'#'+prefix+i.key}>{i.key} · {i.msg}</a></li>)}</ul>
      </div>}
      {!initial && <Button type="button" variant="secondary" disabled={busy} onClick={() => { setValues(medians); setPreview(null); setError(null) }}><RotateCcw size={16} aria-hidden />Fill all with dataset medians</Button>}
      <fieldset disabled={busy} className="mt-4 min-w-0">
      <div className="grid gap-5 lg:grid-cols-2">
        {Object.entries(groupBy(meta.features)).map(([group, fs]) => (
          <Panel key={group} title={group}>
            <div className="grid gap-x-4 gap-y-3 sm:grid-cols-2">
              {fs.map((f) => {
                const issue = submitted || values[f.key] !== undefined ? issues.find((i) => i.key === f.key) : undefined
                const id = prefix + f.key
                return (
                  <div key={f.key}>
                    <label htmlFor={id} className="flex items-baseline justify-between gap-2 text-sm">
                      <span><b>{f.key}</b> <span className="text-muted">{f.name}</span></span>
                    </label>
                    <div className="mt-1 flex items-center rounded-[10px] border border-rule bg-paper focus-within:border-teal-600 focus-within:ring-2 focus-within:ring-teal-100">
                      <input id={id} inputMode="decimal" value={values[f.key] ?? ''} aria-invalid={!!issue}
                        aria-describedby={`${id}-hint`} required readOnly={!!initial && IS_STATIC}
                        onChange={(e) => setValues({ ...values, [f.key]: e.target.value })}
                        className="min-w-0 w-full min-h-11 rounded-[10px] border-0 bg-transparent px-3 py-2 outline-none" />
                      <span className="pr-3 text-sm text-muted">{f.unit}</span>
                    </div>
                    <p id={`${id}-hint`} className={`mt-1 text-sm ${issue ? 'font-bold text-path-ink' : warn(f) ? 'text-suspect-ink' : 'text-muted'}`}>
                      {issue ? issue.msg : warn(f) ? `Outside the training range ${fmtValue(f.min)} to ${fmtValue(f.max)}` : `Training range ${fmtValue(f.min)} to ${fmtValue(f.max)}`}
                    </p>
                  </div>
                )
              })}
            </div>
          </Panel>
        ))}
        <Panel title="Record details">
          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor={prefix+'rid'} className="text-sm font-bold">Record ID <span className="font-normal text-muted">(optional)</span></label>
              <input id={prefix+'rid'} value={rid} maxLength={40} onChange={(e) => setRid(e.target.value)} placeholder="Generated if left empty"
                className="mt-1 w-full rounded-[10px] border border-rule px-3 py-2 outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-100" />
            </div>
            <div>
              <label htmlFor={prefix+'notes'} className="text-sm font-bold">Notes <span className="font-normal text-muted">(optional)</span></label>
              <input id={prefix+'notes'} value={notes} maxLength={500} onChange={(e) => setNotes(e.target.value)}
                className="mt-1 w-full rounded-[10px] border border-rule px-3 py-2 outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-100" />
            </div>
          </div>
          {reference && unchanged && <p className="mt-3 text-sm text-muted">Expert reference label for this record: <StatusBadge cls={reference} size="sm" /></p>}
        </Panel>
      </div>
      </fieldset>
      <div className="sticky bottom-0 z-10 mt-5 flex flex-wrap items-center justify-between gap-2 border-t border-rule bg-page py-3 text-sm">
        {IS_STATIC ? initial && <p>Saved in this browser’s history.</p> :
          <label className="flex min-h-11 items-center gap-2"><input type="checkbox" disabled={busy} checked={save} onChange={e => setSave(e.target.checked)} />
          {save ? 'Save assessment to workspace history' : 'Save to history (off) · Show once only'}</label>}
        {(!IS_STATIC || initial) && <Button type="submit" disabled={busy}><Play size={16} aria-hidden />{busy ? 'Running model…' : 'Run model'}</Button>}
        {error && <span role="alert" className="text-sm font-bold text-path-ink">{error}</span>}
      </div>
      {preview && <div id={prefix+"preview-result"} tabIndex={-1} role="status" className="space-y-2 rounded-[10px] border border-rule bg-paper p-4">
        <h2 className="text-xl font-bold">Unsaved result</h2>
        <StatusBadge cls={preview.predicted_class} /> <PriorityBadge priority={preview.review_priority} />
        <p>{CLASSES.map(c => c+' '+pct(preview.probabilities[c],1)).join(' · ')}</p>
        <p>{preview.priority_reason}</p>
      </div>}
    </form>
  )
}

function SamplePicker() {
  const [cls, setCls] = useState<ClassName | 'all'>('all')
  const { data, error, loading, reload } = useApi(() => api.samples(undefined, 500))
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(0)
  const [picked, setPicked] = useState<Sample | null>(null)
  const [pending, setPending] = useState(false)
  const [failure, setFailure] = useState<{message:string; id:string} | null>(null)
  const sequence = useRef(0)
  const rows = (data?.items ?? []).filter(s => (cls === 'all' || s.label === cls) && s.record_id.toLowerCase().includes(query.trim().toLowerCase()))
  function reset() {
    sequence.current++
    setPage(0); setPending(false); setFailure(null); setPicked(null)
  }
  async function pick(id:string) {
    const ticket = ++sequence.current
    setPending(true); setFailure(null); setPicked(null)
    try {
      const sample = await api.sample(id)
      if (ticket === sequence.current) {
        setPicked(sample)
        requestAnimationFrame(() => {
          if (ticket === sequence.current) {
            const preview = document.getElementById('sample-preview')
            preview?.focus({ preventScroll: true })
            preview?.scrollIntoView({ block: 'start' })
          }
        })
      }
    } catch (e) {
      if (ticket === sequence.current) setFailure({message:(e as Error).message,id})
    } finally {
      if (ticket === sequence.current) setPending(false)
    }
  }
  return <div className="space-y-5 tabular-nums [overflow-wrap:anywhere]">
    <Panel title="Held-out records" subtitle="These examples were excluded from training. Select a record to inspect its measurements before running the model.">
      <div className="mb-4 flex flex-wrap items-end gap-3">
        <label className="grid gap-1 text-sm">Expert label
          <select className="min-h-11 rounded-[10px] border border-rule bg-paper px-3" value={cls} onChange={e => { reset(); setCls(e.target.value as typeof cls) }}>
            <option value="all">All labels</option>{CLASSES.map(c => <option key={c}>{c}</option>)}
          </select>
        </label>
        <label className="grid min-w-0 flex-1 basis-48 gap-1 text-sm">Record ID
          <input type="search" className="min-h-11 min-w-0 rounded-[10px] border border-rule px-3" value={query} onChange={e => { reset(); setQuery(e.target.value) }} />
        </label>
        <Button variant="secondary" disabled={!rows.length} onClick={() => {
          const index = Math.floor(Math.random()*rows.length)
          setPage(Math.floor(index/6)); void pick(rows[index].record_id)
        }}><Dices size={16} aria-hidden />Random example</Button>
      </div>
      {error ? <ErrorNote message={error} onRetry={reload} /> : loading ? <Loading /> : !rows.length ? <p role="status">No matching records.</p> : <>
        <div className="max-h-80 overflow-auto">
          <div className="sticky top-0 flex justify-between border-b border-rule bg-paper py-2 text-sm text-muted"><span>Record / expert label</span><span>Baseline</span></div>
          {rows.slice(page*6,page*6+6).map(s => {
            const selected = picked?.record_id === s.record_id
            return <button key={s.record_id} onClick={() => pick(s.record_id)} aria-pressed={selected}
              className="flex min-h-12 w-full flex-wrap items-center justify-between gap-2 border-b border-rule px-1 py-2 text-left hover:bg-teal-50 focus-visible:outline-offset-[-3px] aria-pressed:bg-teal-50">
              <span className="flex flex-wrap items-center gap-2 font-bold text-teal-700">{selected && '✓ '}{s.record_id}<StatusBadge cls={s.label} size="sm" /></span>
              <span>{s.LB} bpm</span>
            </button>
          })}
        </div>
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-sm">
          <button className="min-h-11 font-bold text-teal-700 disabled:text-muted" disabled={!page} onClick={() => setPage(page-1)}>Previous</button>
          <span role="status">{page*6+1}–{Math.min(rows.length,page*6+6)} of {rows.length}</span>
          <button className="min-h-11 font-bold text-teal-700 disabled:text-muted" disabled={page*6+6 >= rows.length} onClick={() => setPage(page+1)}>Next</button>
        </div>
      </>}
      {pending && <p role="status">Loading measurements…</p>}
      {failure && <ErrorNote message={failure.message} onRetry={() => pick(failure.id)} />}
      {picked && <p role="status" id="sample-preview" tabIndex={-1} className="border-t border-rule pt-4"><b>{picked.record_id}</b> · LB {picked.features.LB} bpm · ASTV {picked.features.ASTV}% · ALTV {picked.features.ALTV}% · AC {picked.features.AC}/s</p>}
    </Panel>
    {picked && <ManualEntry key={picked.record_id} initial={picked.features} reference={picked.reference_label} recordId={picked.record_id} />}
  </div>
}

function CsvUpload() {
  const input = useRef<HTMLInputElement>(null)
  const [drag, setDrag] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<BatchResult | null>(null)

  const meta = useMeta()
  const [file,setFile] = useState<File | null>(null)
  const [info,setInfo] = useState<ReturnType<typeof inspectCsv> | null>(null)
  const [reading,setReading] = useState(false)
  const generation = useRef(0)
  async function choose(next: File | null) {
    if (busy) return
    const ticket = ++generation.current
    setFile(next); setInfo(null); setError(null); setResult(null); setReading(!!next)
    if (!next) return
    try {
      const csv = await next.text()
      if (ticket === generation.current) setInfo(inspectCsv(csv,meta.features.map(f => f.key)))
    } catch (e) {
      if (ticket === generation.current) setError((e as Error).message)
    } finally {
      if (ticket === generation.current) setReading(false)
    }
  }
  async function run() {
    if (!file || !info || info.errors.length || busy || result) return
    setBusy(true); setError(null)
    try { setResult(await api.batch(file)) } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }

  return (
    <div className="space-y-5 [overflow-wrap:anywhere]">
      <Panel title="Upload a CSV of CTG records" subtitle="One row per record with the 21 feature columns (UCI names such as LB, AC, ASTV, or the Kaggle long names). Optional columns: record_id, and fetal_health (1, 2, 3) to compare with the expert label.">
        <div onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); choose(e.dataTransfer.files[0] ?? null) }}
          className={`flex flex-col items-center justify-center gap-3 rounded-[10px] border-2 border-dashed px-6 py-10 text-center transition-colors ${drag ? 'border-teal-600 bg-teal-50' : 'border-rule'}`}>
          <FileUp className="text-teal-600" size={30} aria-hidden />
          <p className="text-muted">Drop a .csv file here, or</p>
          <Button onClick={() => input.current?.click()} disabled={busy}>{busy ? 'Classifying…' : 'Choose file'}</Button>
          <input ref={input} type="file" accept=".csv,text/csv" hidden disabled={busy} onChange={(e) => { choose(e.target.files?.[0] ?? null); e.target.value = '' }} aria-label="CSV file" />
          {IS_STATIC ? (
            <button disabled={busy} onClick={async () => {
              if (import.meta.env.VITE_STATIC !== '1') return
              const { SAMPLE_BATCH_CSV } = await import('../staticApi')
              choose(new File([SAMPLE_BATCH_CSV], 'sample_batch.csv', { type: 'text/csv' }))
            }} className="text-sm font-bold text-teal-700 hover:underline">Use the sample file with 40 held-out records</button>
          ) : (
            <a href="/sample_batch.csv" download className="text-sm font-bold text-teal-700 hover:underline">Download a sample file with 40 held-out records</a>
          )}
        </div>
        <p className="mt-4 text-sm text-muted">{IS_STATIC ? 'Only unchanged held-out measurements are supported. Results are saved in this browser.' : 'Running a batch saves its records to workspace history.'}</p>
        {file && <div className="mt-4 space-y-3 border-t border-rule pt-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <b>{file.name}</b>
            <Button variant="ghost" disabled={busy} onClick={() => choose(null)}>Remove file</Button>
          </div>
          <div role="status">{reading ? 'Reading file…' : busy ? 'Classifying records…' : info && <>
            <p>{info.count} data rows · {info.headers.length} columns</p>
            <p className="text-sm text-muted">{info.headers.join(', ')}</p>
            <ul className="text-sm font-bold text-path-ink">{info.errors.map((msg,i) => <li key={i}>{msg}</li>)}</ul>
          </>}</div>
          {info && !info.errors.length && !result && <Button disabled={busy} onClick={run}>Run batch</Button>}
        </div>}
        {error && <div className="mt-4"><ErrorNote message={error} /></div>}
      </Panel>

      {result && (
        <Panel title={`Classified ${result.count} records from ${result.filename}`}
          subtitle={<>Batch {result.batch_id}. {result.flagged} flagged for review.{result.agreement !== null && <> Agreement with the expert labels in the file: <b className="text-ink">{pct(result.agreement, 1)}</b>.</>}</>}
          action={result.rows.some(r => r.id != null) && <Link to={`/history?batch_id=${encodeURIComponent(result.batch_id)}`} className="text-sm font-bold text-teal-700 hover:underline">Open in history</Link>}>
          <div className="mb-4 flex h-3 gap-[2px] overflow-hidden rounded" aria-hidden>
            {CLASSES.map((c) => result.class_counts[c] > 0 && <div key={c} style={{ width: `${(result.class_counts[c] / result.count) * 100}%`, background: CLASS_FILL[c] }} />)}
          </div>
          <p className="mb-3 text-sm">{CLASSES.map((c) => `${result.class_counts[c]} ${c}`).join(', ')}</p>
          <div className="max-h-[480px] overflow-auto">
            <table className="w-full min-w-[640px] text-sm">
              <thead className="sticky top-0 bg-paper text-left text-xs text-muted">
                <tr className="border-b border-rule">
                  <th className="px-5 py-2 font-normal">Row</th><th className="py-2 font-normal">Record</th>
                  <th className="py-2 font-normal">Prediction</th><th className="py-2 text-right font-normal">P(Pathological)</th>
                  <th className="py-2 font-normal pl-4">Priority</th><th className="px-5 py-2 font-normal">Expert label</th>
                </tr>
              </thead>
              <tbody>
                {result.rows.map((r) => (
                  <tr key={r.row} className="border-b border-hair">
                    <td className="px-5 py-2 text-muted">{r.row}</td>
                    <td className="py-2">{r.id ? <Link to={`/results/${r.id}`} className="font-bold text-teal-700 hover:underline">{r.record_id}</Link> : r.record_id}</td>
                    <td className="py-2"><StatusBadge cls={r.predicted_class} size="sm" /></td>
                    <td className="py-2 text-right">{pct(r.probabilities.Pathological, 1)}</td>
                    <td className="py-2 pl-4"><PriorityBadge priority={r.review_priority} /></td>
                    <td className="px-5 py-2">{r.reference_label ? <span className={r.reference_label === r.predicted_class ? 'text-muted' : 'font-bold text-path-ink'}>{r.reference_label}{r.reference_label !== r.predicted_class && ' (differs)'}</span> : '–'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
    </div>
  )
}
