import { ClipboardPlus } from 'lucide-react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { ChartTooltip, ErrorNote, Loading, PageHeader, Panel, PriorityBadge, StatusBadge } from '../components/ui'
import { CLASS_FILL, CLASSES, fmtDate, pct, useApi } from '../lib'
import type { Assessment, ClassName } from '../types'

function ClassShare({ counts, total }: { counts: Record<ClassName, number>; total: number }) {
  return (
    <div>
      <div className="flex h-4 gap-[2px] overflow-hidden rounded" aria-hidden>
        {CLASSES.map((c) => counts[c] > 0 && (
          <div key={c} style={{ width: `${(counts[c] / Math.max(total, 1)) * 100}%`, background: CLASS_FILL[c] }} />
        ))}
      </div>
      <dl className="mt-3 grid gap-3 sm:grid-cols-3">
        {CLASSES.map((c) => (
          <div key={c} className="flex items-center justify-between sm:block">
            <dt><StatusBadge cls={c} size="sm" /></dt>
            <dd className="mt-1 text-xl font-bold">{counts[c].toLocaleString()} <span className="block text-sm font-normal text-muted">{pct(counts[c] / Math.max(total, 1), 1)}</span></dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

export function AssessmentTable({ rows, empty }: { rows: Assessment[]; empty: React.ReactNode }) {
  if (!rows.length) return <div className="py-4 text-muted">{empty}</div>
  return (
    <div className="@container text-sm tabular-nums">
      <div className="hidden gap-3 py-2 text-muted @min-[600px]:grid @min-[600px]:grid-cols-[1fr_8rem_7rem_5rem_8rem]" aria-hidden>
        <span>Record</span><span>Date</span><span>Prediction</span><span>Confidence</span><span>Priority</span>
      </div>
      {rows.map(a => (
        <Link key={a.id} to={`/results/${a.id}`}
          className="grid items-center gap-2 border-t border-rule py-3 hover:bg-teal-50 focus-visible:outline-2 focus-visible:outline-teal-600 @min-[280px]:grid-cols-2 @min-[600px]:grid-cols-[1fr_8rem_7rem_5rem_8rem] @min-[600px]:gap-3">
          <strong className="text-teal-700 [overflow-wrap:anywhere]">{a.record_id}</strong>
          <span className="text-muted">{fmtDate(a.created_at)}</span>
          <span><span className="sr-only">Prediction </span><StatusBadge cls={a.predicted_class} size="sm" /></span>
          <span><span className="@min-[600px]:sr-only">Confidence </span>{pct(a.probabilities[a.predicted_class])}</span>
          <span><span className="sr-only">Priority </span><PriorityBadge priority={a.review_priority} /></span>
        </Link>
      ))}
    </div>
  )
}

const priorities = ['Urgent review', 'Review'] as const
const link = 'font-bold text-teal-700 underline underline-offset-4 focus-visible:outline-2'

function QueuePreview() {
  const { data, loading, error, reload } = useApi(async () => {
    const groups = await Promise.all(priorities.map(priority => api.assessments({ priority, limit: 3 })))
    return groups.flatMap(group => group.items)
  })
  if (loading) return <Loading />
  if (error || !data) return <ErrorNote message={error ?? 'Could not load records.'} onRetry={reload} />
  return <AssessmentTable rows={data} empty="No records in either priority group." />
}
export default function OverviewPage() {
  const { data, error, loading, reload } = useApi(api.overview)
  if (loading && !data) return <Loading />
  if (error || !data) return <ErrorNote message={error ?? ''} onRetry={reload} />
  const a = data.assessments
  const hasActivity = a.total > 0

  return (
    <>
      <PageHeader title="Overview" intro="Assessments run in this workspace, grouped by review priority and predicted class.">
        <Link to="/assess" className="inline-flex min-h-11 items-center gap-2 rounded-[10px] bg-teal-600 lg:hidden px-4 py-2 text-sm font-bold text-white hover:bg-teal-700">
          <ClipboardPlus size={17} aria-hidden /> New assessment
        </Link>
      </PageHeader>

      <div className="grid min-w-0 items-start gap-5 tabular-nums xl:grid-cols-[minmax(0,1fr)_340px]">
        <Panel className="xl:col-start-1" title="Review queue" subtitle="Priority uses model probability thresholds. Even a Normal prediction can qualify for review.">
          {hasActivity ? (
            <>
              <div className="mb-4 grid gap-3 sm:grid-cols-2">
                {priorities.map(priority => (
                  <Link key={priority} to={`/history?priority=${encodeURIComponent(priority)}`}
                    className="flex flex-wrap items-center gap-3 rounded-[10px] border border-rule p-4 hover:border-teal-600 focus-visible:outline-2 focus-visible:outline-teal-600">
                    <strong className="text-3xl">{a.by_priority[priority].toLocaleString()}</strong>
                    <PriorityBadge priority={priority} />
                    <span className="ml-auto text-sm font-bold text-teal-700">View in History →</span>
                  </Link>
                ))}
              </div>
              {priorities.some(p => a.by_priority[p] > 0)
                ? <><p className="mb-2 text-sm text-muted">Up to three recent records per priority</p><QueuePreview /></>
                : <p>No assessments require review.</p>}
            </>
          ) : <p>No assessments yet. <Link className={link} to="/assess">Try an example</Link></p>}
        </Panel>
        <Panel className="xl:col-start-1 xl:row-start-2" title="Recent assessments" action={<Link className={link} to="/history">History</Link>}>
          <AssessmentTable rows={data.recent} empty="Saved assessments will appear here." />
        </Panel>
        <div className="min-w-0 space-y-5 xl:col-start-2 xl:row-span-2 xl:row-start-1">
        {hasActivity && (
          <Panel title={`Predictions across ${a.total.toLocaleString()} assessments`}>
            <ClassShare counts={a.by_class} total={a.total} />
            <p className="mt-4"><Link className={link} to="/history?flagged=1">{a.flagged.toLocaleString()} flagged predictions</Link> (Suspect or Pathological)</p>
            <p className="mt-2">{a.reference_checked
              ? `Expert agreement was ${pct(a.reference_agreement, 1)} across ${a.reference_checked.toLocaleString()} labelled records.`
              : 'No expert labels available for comparison.'}</p>
            {a.by_day.length <= 2 ? a.by_day.map(d => (
              <p key={d.day} className="mt-3 text-sm text-muted">{d.day} · {CLASSES.map(c => `${d[c]} ${c}`).join(' · ')}</p>
            )) : (
              <div className="mt-5">
                <h3 className="font-bold">Daily predictions</h3>
                <details className="text-sm">
                  <summary className="cursor-pointer py-2">Daily counts by class</summary>
                  {a.by_day.map(d => <p key={d.day}>{d.day} · {CLASSES.map(c => `${d[c]} ${c}`).join(' · ')}</p>)}
                </details>
              <div className="mt-2 h-44">
                <ResponsiveContainer>
                  <BarChart data={a.by_day} barCategoryGap="30%">
                    <CartesianGrid vertical={false} stroke="#e8f0ef" />
                    <XAxis dataKey="day" tickLine={false} axisLine={{ stroke: '#c2d3d1' }} tickFormatter={(d: string) => d.slice(5)} />
                    <YAxis allowDecimals={false} tickLine={false} axisLine={false} width={32} />
                    <Tooltip content={<ChartTooltip />} cursor={{ fill: '#e6f4f2' }} />
                    {CLASSES.map((c, i) => (
                      <Bar key={c} dataKey={c} stackId="d" fill={CLASS_FILL[c]} stroke="#fff" strokeWidth={1}
                        radius={i === 2 ? [4, 4, 0, 0] : 0} />
                    ))}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
          </Panel>
        )}
        <Panel title="Research" subtitle={`${data.model.name} on the UCI Cardiotocography held-out test set`}>
          <p>Macro-F1 {data.model.macro_f1.toFixed(3)} · Pathological recall {pct(data.model.pathological_recall)} · Accuracy {pct(data.model.accuracy, 1)}</p>
          <details className="mt-2">
            <summary className="cursor-pointer py-3 font-bold text-teal-700">Dataset breakdown</summary>
            <p className="mb-3 text-sm text-muted">{data.dataset.raw_total.toLocaleString()} expert-labelled records. {data.dataset.raw_total - data.dataset.total} exact duplicates removed before splitting.</p>
            <ClassShare counts={data.dataset.by_class} total={data.dataset.total} />
          </details>
        </Panel>
        </div>
      </div>
    </>
  )
}
