import { Download, FileText, Trash2 } from 'lucide-react'
import type { Assessment } from '../types'
import { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api, IS_STATIC, type HistoryFilters } from '../api'
import { Button, ErrorNote, Loading, PageHeader, Panel, PriorityBadge, StatusBadge } from '../components/ui'
import { CLASSES, fmtDate, pct } from '../lib'

const PAGE = 25

export default function History() {
  const [params, setParams] = useSearchParams()
  const labels = { q: 'Search', predicted_class: 'Prediction', priority: 'Priority', source: 'Source', date_from: 'From', date_to: 'To', batch_id: 'Batch', flagged: 'Flagged only' }
  const filters: HistoryFilters & { flagged?: boolean } = {}
  for (const name of Object.keys(labels) as (keyof typeof labels)[]) {
    const value = params.get(name)
    if (name === 'flagged') {
      if (/^(true|1|yes|on)$/i.test(value ?? '')) filters.flagged = true
    } else if (value) filters[name] = value
  }
  const key = JSON.stringify(filters)
  const active = Object.entries(filters)
  const [position, move] = useState({ key, page: 0 })
  const page = position.key === key ? position.page : 0
  const setPage = (page: number) => move({ key, page })
  const [revision, refresh] = useState(0)
  const reload = () => refresh(n => n + 1)
  const requestKey = JSON.stringify([key, page, revision])
  const [response, receive] = useState<{ key: string; data?: { items: Assessment[]; total: number }; error?: string }>()
  const data = response?.key === requestKey ? response.data : undefined
  const error = response?.key === requestKey ? response.error : undefined
  const [notice, announce] = useState('')
  const [target, select] = useState<Assessment>()
  const [busy, lock] = useState(false)
  const [failure, warn] = useState('')
  const dialog = useRef<HTMLDialogElement>(null)
  const search = useRef<HTMLInputElement>(null)
  const trigger = useRef<HTMLButtonElement | null>(null)

  useEffect(() => {
    let current = true
    api.assessments({ ...JSON.parse(key), limit: PAGE, offset: page * PAGE }).then(result => {
      if (!current) return
      const last = Math.max(0, Math.ceil(result.total / PAGE) - 1)
      if (page > last) move({ key, page: last })
      else receive({ key: requestKey, data: result })
    }).catch(() => { if (current) receive({ key: requestKey, error: 'Could not load history. Please try again.' }) })
    return () => { current = false }
  }, [key, page, requestKey])

  useEffect(() => { if (target) dialog.current?.showModal() }, [target])

  const set = (k: string, v: string) => {
    const next = new URLSearchParams(params)
    if (v) next.set(k, v)
    else next.delete(k)
    setPage(0)
    announce('')
    setParams(next, { replace: k === 'q' })
  }

  const remove = async () => {
    if (busy || target?.id == null) return
    lock(true)
    warn('')
    try {
      await api.deleteAssessment(target.id)
      trigger.current = null
      dialog.current?.close()
      announce(`Deleted ${target.record_id}.`)
      reload()
    } catch {
      warn('Deletion could not be confirmed. Retry or cancel and refresh history.')
    } finally { lock(false) }
  }

  const exportMatches = async () => {
    if (!data?.total || busy) return
    lock(true)
    announce('')
    try {
      // List pagination supports every filter, including flagged and batch links.
      const rows: Assessment[] = []
      const seen = new Set<number>()
      while (rows.length < data.total) {
        const result = await api.assessments({ ...filters, limit: PAGE, offset: rows.length })
        if (!result.items.length || result.total !== data.total) throw new Error()
        for (const row of result.items) {
          if (row.id == null || seen.has(row.id)) throw new Error()
          seen.add(row.id)
          rows.push(row)
        }
      }
      const features = Object.keys(rows[0].features)
      const line = (values: unknown[]) => values.map(value => {
        const raw = String(value ?? '')
        const safe = typeof value === 'string' && /^\s*[=+@-]/.test(raw) ? "'" + raw : raw
        return '"' + safe.replace(/"/g, '""') + '"'
      }).join(',')
      const text = [
        line(['record_id','created_at','source','batch_id','predicted_class','p_normal','p_suspect','p_pathological','review_priority','reference_label','agrees_with_reference','model_name', ...features]),
        ...rows.map(a => line([a.record_id, a.created_at, a.source, a.batch_id, a.predicted_class,
          ...CLASSES.map(c => a.probabilities[c]), a.review_priority, a.reference_label, a.agrees_with_reference, a.model_name,
          ...features.map(k => a.features[k])]))
      ].join('\r\n')
      if (IS_STATIC) await navigator.clipboard.writeText(text)
      else {
        const link = document.createElement('a')
        link.href = URL.createObjectURL(new Blob([text], { type: 'text/csv;charset=utf-8' }))
        link.download = 'assessments.csv'
        link.click()
        setTimeout(() => URL.revokeObjectURL(link.href), 30000)
      }
      announce(`${IS_STATIC ? 'Copied' : 'Started CSV download for'} ${rows.length} records.`)
    } catch {
      announce(IS_STATIC ? 'Copy failed. Check clipboard access and refresh history.' : 'Export failed. Refresh history and try again.')
    } finally { lock(false) }
  }

  const sel = 'max-w-full rounded-[10px] border border-rule bg-paper px-3 py-2 text-sm focus:ring-2 focus:ring-teal-600'
  return (
    <>
      <PageHeader title="History and reports" intro={IS_STATIC ? 'Copy all matches across pages. Printable reports require the live app.' : 'Open a record or print its report. CSV includes all matches across pages.'}>
        <Button variant="secondary" disabled={!data?.total || busy} onClick={exportMatches}>
          <Download size={16} aria-hidden />{busy && !target ? 'Preparing CSV…' : IS_STATIC ? 'Copy CSV' : 'Export CSV'}
        </Button>
      </PageHeader>
      <p role="status" className="mb-3 text-sm">{notice}</p>
      <dialog ref={dialog} aria-labelledby="delete-heading" aria-describedby="delete-description"
        className="m-auto w-[min(92vw,26rem)] rounded-[10px] bg-paper p-6 text-ink backdrop:bg-black/50"
        onCancel={e => { if (busy) e.preventDefault() }}
        onClose={() => {
          select(undefined)
          if (trigger.current?.isConnected) trigger.current.focus()
          else search.current?.focus()
        }}>
        <h2 id="delete-heading" className="text-xl font-bold">Delete assessment?</h2>
        <p id="delete-description" className="my-4 break-words">Permanently delete {target?.record_id} recorded {target && fmtDate(target.created_at)}? This cannot be undone.</p>
        {failure && <p role="alert" className="mb-4 text-path-ink">{failure}</p>}
        <div className="flex justify-end gap-4">
          <button autoFocus disabled={busy} className="min-h-11 rounded-[10px] border border-rule px-4" onClick={() => dialog.current?.close()}>Cancel</button>
          <button disabled={busy} className="min-h-11 rounded-[10px] bg-path-bg px-4 font-bold text-path-ink" onClick={remove}>{busy ? 'Deleting…' : 'Delete record'}</button>
        </div>
      </dialog>

      <Panel>
        <div className="grid grid-cols-2 items-end gap-3 [&>label]:min-w-0 [&_select]:w-full [&_input:not([type=checkbox])]:w-full [&>label:first-child]:col-span-2 sm:grid-cols-4 xl:grid-cols-8">
          <label className="text-sm"><span className="mb-1 block text-muted">Search record ID or notes</span>
            <input ref={search} type="search" value={filters.q ?? ''} onChange={(e) => set('q', e.target.value)} placeholder="e.g. CTG-0592" className={`${sel} w-52`} /></label>
          <label className="text-sm"><span className="mb-1 block text-muted">Prediction</span>
            <select value={filters.predicted_class ?? ''} onChange={(e) => set('predicted_class', e.target.value)} className={sel}>
              <option value="">All classes</option>{CLASSES.map((c) => <option key={c}>{c}</option>)}
            </select></label>
          <label className="text-sm"><span className="mb-1 block text-muted">Priority</span>
            <select value={filters.priority ?? ''} onChange={(e) => set('priority', e.target.value)} className={sel}>
              <option value="">All</option><option>Urgent review</option><option>Review</option><option>Routine</option>
            </select></label>
          <label className="text-sm"><span className="mb-1 block text-muted">Source</span>
            <select value={filters.source ?? ''} onChange={(e) => set('source', e.target.value)} className={sel}>
              <option value="">All</option><option value="manual">Manual entry</option><option value="sample">Held-out sample</option><option value="csv">CSV upload</option>
            </select></label>
          <label className="text-sm"><span className="mb-1 block text-muted">From</span>
            <input type="date" value={filters.date_from ?? ''} onChange={(e) => set('date_from', e.target.value)} className={sel} /></label>
          <label className="text-sm"><span className="mb-1 block text-muted">To</span>
            <input type="date" value={filters.date_to ?? ''} onChange={(e) => set('date_to', e.target.value)} className={sel} /></label>
          <label className="flex items-center gap-2 pb-2 text-sm">
            <input type="checkbox" checked={!!filters.flagged} onChange={(e) => set('flagged', e.target.checked ? '1' : '')} className="h-4 w-4 accent-teal-600" />
            Flagged only
          </label>
          {!!active.length && <Button variant="ghost" onClick={() => { setPage(0); setParams(new URLSearchParams()) }}>Clear filters</Button>}
        </div>
        {!!active.length && <div className="mt-4 flex flex-wrap gap-2">
          {active.map(([k, v]) => (
            <button key={k} onClick={() => set(k, '')} className="max-w-full break-words rounded-[10px] bg-teal-50 px-3 py-2 text-sm text-teal-700">
              <span className="sr-only">Remove </span>{labels[k as keyof typeof labels]} {String(v === true ? '' : v)} <span aria-hidden>×</span>
            </button>
          ))}
        </div>}
      </Panel>

      <Panel className="mt-5" title={data ? `${data.total.toLocaleString()} assessment${data.total === 1 ? '' : 's'}` : 'Assessments'}>
        {error ? <ErrorNote message={error} onRetry={reload} /> : !data ? <Loading /> : !data?.items.length ? (
          <p className="py-4 text-sm text-muted">{active.length ? 'No assessments match these filters.' : <>Nothing saved yet. <Link to="/assess" className="font-bold text-teal-700 underline">Run an assessment</Link> to start the history.</>}</p>
        ) : (
          <>
            <div role="region" aria-label="Assessment history" tabIndex={0} className="history-list relative overflow-x-auto">
              <table className="w-full min-w-[880px] text-sm">
                <thead className="text-left text-xs text-muted">
                  <tr className="border-b border-rule">
                    <th className="px-5 py-2 font-normal">Record</th><th className="py-2 pr-4 font-normal">When</th><th className="py-2 font-normal">Source</th>
                    <th className="py-2 font-normal">Prediction</th><th className="py-2 text-right font-normal">Normal / Suspect / Path.</th>
                    <th className="py-2 pl-4 font-normal">Priority</th><th className="py-2 font-normal">Expert label</th><th className="px-5 py-2 text-right font-normal">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((a) => (
                    <tr key={a.id} className="border-b border-hair hover:bg-teal-50/50">
                      <td className="px-5 py-2.5"><Link to={`/results/${a.id}`} className="font-bold text-teal-700 hover:underline [overflow-wrap:anywhere]">{a.record_id}</Link></td>
                      <td className="py-2.5 pr-4 text-muted whitespace-nowrap">{fmtDate(a.created_at)}</td>
                      <td className="py-2.5 pr-4 text-muted whitespace-nowrap">{a.source === 'csv' ? `CSV ${a.batch_id}` : a.source === 'sample' ? 'Held-out' : 'Manual'}</td>
                      <td className="py-2.5"><StatusBadge cls={a.predicted_class} size="sm" /></td>
                      <td className="py-2.5 text-right"><span className="block text-xs text-muted xl:hidden">Normal / Suspect / Path.</span>{pct(a.probabilities.Normal)} / {pct(a.probabilities.Suspect)} / {pct(a.probabilities.Pathological)}</td>
                      <td className="py-2.5 pl-4"><PriorityBadge priority={a.review_priority} /></td>
                      <td className="py-2.5"><span className="text-muted xl:hidden">Expert label · </span>{a.reference_label ? <span className={a.agrees_with_reference ? 'text-muted' : 'font-bold text-path-ink'}>{a.reference_label}{!a.agrees_with_reference && ' (differs)'}</span> : <span className="text-faint">–</span>}</td>
                      <td className="px-5 py-2.5">
                        <div className="flex justify-end gap-4">
                          {!IS_STATIC && <a href={api.reportUrl(a.id!)} target="_blank" rel="noreferrer" className="grid size-11 place-items-center rounded-[10px] text-teal-700 hover:bg-teal-50" aria-label={`Open report for ${a.record_id}`} title="Printable report"><FileText size={16} /></a>}
                          <button disabled={busy || a.id == null} onClick={e => {
                            trigger.current = e.currentTarget
                            warn('')
                            select(a)
                          }} className="grid size-11 place-items-center rounded-[10px] text-muted hover:bg-path-bg hover:text-path-ink" aria-label={`Delete ${a.record_id}`} title="Delete"><Trash2 size={16} /></button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {data.total > PAGE && (
              <div className="mt-4 flex flex-wrap items-center gap-3 text-sm">
                <Button variant="secondary" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</Button>
                <span className="text-muted">Page {page + 1} of {Math.ceil(data.total / PAGE)}</span>
                <Button variant="secondary" disabled={(page + 1) * PAGE >= data.total} onClick={() => setPage(page + 1)}>Next</Button>
              </div>
            )}
          </>
        )}
      </Panel>
    </>
  )
}
