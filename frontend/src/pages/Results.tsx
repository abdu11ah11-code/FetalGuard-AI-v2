import { CheckCircle2, ClipboardPlus, FileText, XCircle } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { api, ApiError, IS_STATIC } from '../api'
import { useMeta } from '../meta'
import { MeasurementStrip } from '../components/MeasurementStrip'
import { ShapBars } from '../components/ShapBars'
import { ErrorNote, Loading, PageHeader, Panel, PriorityBadge, StatusBadge } from '../components/ui'
import { CLASS_FILL, CLASSES, MODEL_COLOR, fmtDate, fmtValue, useApi } from '../lib'
import type { AssessmentDetail } from '../types'

export default function Results() {
  const { id } = useParams()
  return <StoredResult key={id ?? 'latest-record'} id={id} />
}

function pct(value: number) {
  const rounded = (value * 100).toFixed(1)
  if (value > 0 && rounded === '0.0') return '<0.1%'
  if (value < 1 && rounded === '100.0') return '>99.9%'
  return rounded + '%'
}

function StoredResult({ id }: { id?: string }) {
  const latest = useApi(() => (id ? Promise.resolve(null) : api.assessments({ limit: 1 })), [id])
  const targetId = id ?? latest.data?.items[0]?.id ?? null
  const detail = useApi(async () => {
    if (targetId == null) return null
    if (!/^\d+$/.test(String(targetId))) return 'missing' as const
    try {
      return await api.assessment(targetId)
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) return 'missing' as const
      throw error
    }
  }, [targetId])
  const analytics = useApi(api.dataset)

  if (!id && latest.data && latest.data.total === 0) {
    return (
      <>
        <PageHeader title="Prediction results" />
        <Panel>
          <p className="text-muted">No assessments yet. Results appear here after you run the model on a record.</p>
          <Link to="/assess" className="mt-4 inline-flex items-center gap-2 rounded-[10px] bg-teal-600 px-4 py-2 text-sm font-bold text-white hover:bg-teal-700"><ClipboardPlus size={16} aria-hidden />Start an assessment</Link>
        </Panel>
      </>
    )
  }
  if (latest.error) return <ErrorNote message={latest.error} onRetry={latest.reload} />
  if (detail.data === 'missing') return (
    <Panel title="Assessment unavailable">
      <p>This record could not be found in the current history.</p>
      <Link className="font-bold text-teal-700 underline" to="/history">Browse history</Link>
    </Panel>
  )
  if (detail.error) return <ErrorNote message={detail.error} onRetry={detail.reload} />
  if (!detail.data) return <Loading label="Loading saved assessment" />
  return <ResultView a={detail.data} analytics={analytics.data} isLatest={!id} />
}

function ResultView({ a, analytics, isLatest }: { a: AssessmentDetail; analytics: ReturnType<typeof useApi<import('../types').DatasetAnalytics>>['data']; isLatest: boolean }) {
  const meta = useMeta()
  const names = Object.fromEntries(meta.features.map((f) => [f.key, f.name]))
  const exp = a.explanation
  const drivers = [...(exp?.contributions ?? [])].sort((x, y) => Math.abs(y.impact) - Math.abs(x.impact))

  return (
    <>
      <PageHeader title={`Record ${a.record_id}`}
        intro={<>{isLatest && 'Most recent assessment. '}{fmtDate(a.created_at)}, {a.source === 'sample' ? 'held-out sample' : a.source === 'csv' ? `CSV batch ${a.batch_id}` : 'manual entry'}, model {a.model_name}. {a.id == null ? "Unsaved" : IS_STATIC ? "Saved locally" : "Saved"}</>}>
        <div className="no-print flex flex-wrap gap-2">
          {a.id && !IS_STATIC && <a href={api.reportUrl(a.id)} target="_blank" rel="noreferrer" className="inline-flex items-center gap-2 rounded-[10px] border border-teal-600 bg-paper px-4 py-2 text-sm font-bold text-teal-700 hover:bg-teal-50"><FileText size={16} aria-hidden />Printable report</a>}
          <Link to="/assess" className="inline-flex items-center gap-2 rounded-[10px] bg-teal-600 px-4 py-2 text-sm font-bold text-white hover:bg-teal-700"><ClipboardPlus size={16} aria-hidden />New assessment</Link>
        </div>
      </PageHeader>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,4fr)_minmax(0,6fr)] print:block">
        <section aria-label="Prediction" className="min-w-0 rounded-[10px] border border-rule bg-paper p-6" style={{ borderTop: `6px solid ${CLASS_FILL[a.predicted_class]}` }}>
          <h2 className="text-sm font-bold text-muted">Predicted class</h2>
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
            <StatusBadge cls={a.predicted_class} size="lg" />
            <strong className="text-3xl tabular-nums">{pct(a.probabilities[a.predicted_class])}</strong>
          </div>
          <div className="my-5 border-y border-rule py-4 text-sm">
            <div className="flex flex-wrap items-center gap-3"><b>Review priority</b><PriorityBadge priority={a.review_priority} /></div>
            <p className="mt-2">{a.priority_reason}</p>
          </div>
          <h3 className="mb-3 font-bold">Class probabilities</h3>
          {CLASSES.map(cls => (
            <div key={cls} className="mb-3 text-sm">
              <div className="flex justify-between"><span>{cls}</span><b className="tabular-nums">{pct(a.probabilities[cls])}</b></div>
              <div aria-hidden className="mt-1 h-2 overflow-hidden rounded-sm bg-hair">
                <div className="h-full" style={{ width: a.probabilities[cls] * 100 + '%', background: CLASS_FILL[cls] }} />
              </div>
            </div>
          ))}
          <div className="flex justify-between text-xs text-muted"><span>0%</span><span>100%</span></div>
          {a.reference_label && (
            <div className={`mt-6 flex items-start gap-2.5 rounded-[10px] px-4 py-3 text-sm ${a.agrees_with_reference ? 'bg-teal-50' : 'bg-path-bg'}`}>
              {a.agrees_with_reference ? <CheckCircle2 className="mt-0.5 shrink-0 text-teal-700" size={18} aria-hidden /> : <XCircle className="mt-0.5 shrink-0 text-path-ink" size={18} aria-hidden />}
              <div>
                <b>{a.agrees_with_reference ? 'Agrees with the expert label' : 'Differs from the expert label'}</b>: specialists labelled this record <b>{a.reference_label}</b>.
                {!a.agrees_with_reference && ' Disagreements like this are listed in the ML laboratory error analysis.'}
              </div>
            </div>
          )}
        </section>

        <Panel title="Why this result" subtitle={exp ? `SHAP contributions toward ${exp.explained_class}, in ${exp.space}.` : undefined}
          action={a.id != null && <Link to={`/explain?id=${a.id}`} className="no-print text-sm font-bold text-teal-700 hover:underline">Full explanation</Link>}>
          {exp ? (
            <>
              <ul className="mb-5 divide-y divide-rule text-sm">
                {drivers.slice(0, 3).map(c => (
                  <li key={c.feature} className="flex flex-wrap justify-between gap-x-3 py-2">
                    <b>{names[c.feature] ?? c.feature} · {fmtValue(c.value)} {meta.features.find(f => f.key === c.feature)?.unit}</b>
                    <span>{c.impact > 0 ? 'Raises' : c.impact < 0 ? 'Lowers' : 'No effect on'} {exp.explained_class} score</span>
                  </li>
                ))}
              </ul>
              <ShapBars contributions={drivers} cls={exp.explained_class} top={8} names={names} />
            </>
          ) : <p className="text-sm text-muted">No explanation available.</p>}
        </Panel>
      </div>

      <Panel className="mt-5" title="The 21 CTG measurements" subtitle="This summary compares individual measurements with the dataset. No time-series trace is available.">
        <MeasurementStrip features={a.features} meta={meta.features} analytics={analytics} />
      </Panel>

      {a.notes && <Panel className="mt-5" title="Assessment notes"><p className="whitespace-pre-wrap break-words">{a.notes}</p></Panel>}
      {a.model_comparison && (
        <Panel className="mt-5" title="What the other models say" subtitle="All four trained classifiers on the same record. The selected model is chosen by cross-validated macro-F1.">
          <div role="region" aria-label="Model comparison" tabIndex={0} className="relative -mx-4 overflow-x-auto sm:-mx-5">
            <table className="w-full min-w-[620px] print:min-w-0 text-sm">
              <thead className="text-left text-xs text-muted">
                <tr className="border-b border-rule">
                  <th className="px-5 py-2 font-normal">Model</th>
                  {CLASSES.map((c) => <th key={c} className="py-2 font-normal">{c}</th>)}
                  <th className="px-5 py-2 font-normal">Prediction</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(a.model_comparison).map(([m, p]) => {
                  const pred = CLASSES.reduce((b, c) => (p[c] > p[b] ? c : b), CLASSES[0])
                  return (
                    <tr key={m} className="border-b border-hair">
                      <td className="px-5 py-2.5">
                        <span className="inline-flex items-center gap-2"><span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: MODEL_COLOR[m] }} aria-hidden />
                          <b>{m}</b>{m === a.model_name && <span className="text-xs text-muted">selected</span>}</span>
                      </td>
                      {CLASSES.map((c) => (
                        <td key={c} className="py-2.5 pr-4">
                          <div className="flex items-center gap-2">
                            <div className="h-2 w-20 print:hidden rounded-r bg-hair" aria-hidden><div className="h-2 rounded-r" style={{ width: `${p[c] * 100}%`, background: CLASS_FILL[c] }} /></div>
                            <span className="min-w-14 text-right tabular-nums">{pct(p[c])}</span>
                          </div>
                        </td>
                      ))}
                      <td className="px-5 py-2.5"><StatusBadge cls={pred} size="sm" /></td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
      <p className="mt-6 text-xs text-muted">{meta.disclaimer}</p>
    </>
  )
}
