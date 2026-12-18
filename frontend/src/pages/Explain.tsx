import { useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from 'recharts'
import { api } from '../api'
import { useMeta } from '../meta'
import { ShapBars } from '../components/ShapBars'
import { ErrorNote, Loading, PageHeader, Panel, StatusBadge } from '../components/ui'
import { CLASSES, pct, useApi } from '../lib'
import type { ClassName } from '../types'

const AXIS = { tickLine: false, axisLine: { stroke: '#c2d3d1' } } as const

/** Sequential blue ramp for "feature value" in the beeswarm: low = light, high = dark. */
function ramp(t: number) {
  const a = [218, 231, 255], b = [23, 54, 152]
  const c = a.map((v, i) => Math.round(v + (b[i] - v) * t))
  return `rgb(${c.join(',')})`
}


const field = 'block mt-1 w-full min-w-0 rounded-[10px] border border-rule bg-paper px-3 py-2 text-base text-ink'

export default function Explain() {
  const [params, setParams] = useSearchParams()
  const [query, setQuery] = useState('')
  const recent = useApi(() => api.assessments({ limit: 50, q: query.trim() }), [query])
  const id = params.get('id') || String(recent.data?.items[0]?.id ?? '')
  const items = recent.data?.items ?? []
  return (
    <>
      <PageHeader title="Explainability" intro="SHAP estimates how each measurement changes a model score. Correlated measurements can share credit, so a small contribution can hide useful information. These estimates cannot establish cause and effect." />
      <Panel title="One assessment" subtitle="Choose a record and the class score you want to explain.">
        <div className="mb-5 grid gap-3 text-sm font-bold sm:grid-cols-2">
          <label>Search by record ID
            <input type="search" className={field} value={query} onChange={e => {
              if (id && !params.has('id')) setParams({ id }, { replace: true })
              setQuery(e.target.value)
            }} />
          </label>
          <label>Saved assessment
            <select className={field} value={id} disabled={recent.loading || !!recent.error}
              onChange={e => setParams({ id: e.target.value })}>
              {!id && <option value="">Select a record</option>}
              {id && !items.some(i => String(i.id) === id) && <option value={id}>Current assessment #{id}</option>}
              {items.map(i => <option key={i.id} value={String(i.id)}>{i.record_id} · #{i.id} · {i.predicted_class}</option>)}
            </select>
          </label>
        </div>
        {recent.error ? <ErrorNote message={recent.error} onRetry={recent.reload} /> :
          <p role="status" className="mb-4 text-sm text-muted">{recent.loading ? 'Searching…' : !items.length ?
            query ? 'No matching records.' : <>No saved assessments. <Link className="underline" to="/assess">New assessment</Link></> :
            recent.data && recent.data.total > items.length ? 'Showing the latest 50 matches. Refine your search for older records.' : null}</p>}
        {id && <Local key={id} id={id} />}
      </Panel>
      <Global />
    </>
  )
}

function Local({ id }: { id: string }) {
  const one = useApi(() => api.assessment(id), [id])
  const [target, setTarget] = useState<ClassName>()
  if (one.error) return <ErrorNote message={one.error} onRetry={one.reload} />
  const a = one.data
  if (!a) return <Loading />
  const exp = a.explanation
  const cls = target ?? a.predicted_class
  const rows = exp?.contributions.map(c => ({ ...c, impact: c.shap[cls] })) ?? []
  const sum = rows.reduce((total, c) => total + c.impact, 0)
  const base = exp?.base_value[cls]
  return (
    <div className="grid gap-6 border-t border-rule pt-5 lg:grid-cols-[17rem_minmax(0,1fr)]">
      <div className="min-w-0 space-y-4">
        <Link className="break-words font-bold text-teal-700 underline" to={'/results/' + a.id}>{a.record_id} · View result</Link>
        <div>Predicted <StatusBadge cls={a.predicted_class} /></div>
        {a.reference_label && <div>Expert reference <b>{a.reference_label}</b></div>}
        {exp && base != null && rows.length > 0 && <>
          <label className="block font-bold">Target class
            <select className={field} value={cls} onChange={e => setTarget(e.target.value as ClassName)}>
              {CLASSES.map(c => <option key={c}>{c}</option>)}
            </select>
          </label>
          <div className="space-y-2 rounded-[10px] bg-page p-4 text-sm tabular-nums">
            <b>SHAP units · {exp.space}</b>
            <p>Base score {base.toFixed(3)}</p>
            <p>All contributions {sum.toFixed(3)}</p>
            <p className="border-t border-rule pt-2 font-bold">{cls} score {(base + sum).toFixed(3)}</p>
          </div>
          <p className="text-sm">Model probability for {cls} · {pct(a.probabilities[cls], 1)}</p>
        </>}
      </div>
      <ShapBars key={cls} contributions={rows} cls={cls} />
    </div>
  )
}

function Global() {
  const g = useApi(api.globalShap)
  const { features } = useMeta()
  const names = Object.fromEntries(features.map(f => [f.key, f.name]))
  const [metric, setMetric] = useState<ClassName | 'overall'>('overall')
  const swarm = useMemo(() => {
    if (!g.data) return []
    const feats = [...new Set(g.data.pathological_points.map((p) => p.feature))]
    let seed = 7
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 }
    return g.data.pathological_points.map((p) => ({ ...p, y: feats.length - feats.indexOf(p.feature) + (rnd() - 0.5) * 0.55 }))
  }, [g.data])
  const swarmFeats = useMemo(() => [...new Set(g.data?.pathological_points.map((p) => p.feature) ?? [])], [g.data])


  const extent = Math.max(0.001, ...swarm.map(p => Math.abs(p.shap)))
  if (g.error) return <ErrorNote message={g.error} onRetry={g.reload} />
  if (!g.data) return <Loading />
  const data = g.data
  const ranked = [...data.features].sort((a,b) => b[metric] - a[metric])
  const max = ranked[0]?.[metric] || 1
  return (
    <div className="mt-5 grid items-start gap-5 xl:grid-cols-2">
      <Panel title="Across held-out records" subtitle={data.model + ' · ' + data.n + ' records · Mean absolute SHAP in ' + data.space + '. Larger values mean stronger effects in either direction.'}>
        <label className="block text-sm font-bold">Global importance
          <select className={field} value={metric} onChange={e => setMetric(e.target.value as typeof metric)}>
            <option value="overall">All classes</option>
            {CLASSES.map(c => <option key={c}>{c}</option>)}
          </select>
        </label>
        <ol className="mt-4 space-y-3 text-sm tabular-nums">
          {ranked.map(r => <li key={r.feature}>
            <div className="flex justify-between gap-2"><span>{names[r.feature]} ({r.feature})</span><b>{Number(r[metric].toPrecision(3))}</b></div>
            <div aria-hidden className="mt-1 h-2 rounded bg-teal-600" style={{ width: (100 * r[metric] / max) + '%' }} />
          </li>)}
        </ol>
      </Panel>
      {swarm.length > 0 && <Panel title="Pathological score across records" subtitle={'Each dot represents a record. Left of zero lowers the score and right raises it. SHAP units · ' + data.space}>
          <div className="flex items-center gap-2 text-xs text-muted">
            <span>Low value</span>
            <span className="h-2.5 w-28 rounded" style={{ background: `linear-gradient(90deg, ${ramp(0)}, ${ramp(1)})` }} aria-hidden />
            <span>High value</span>
          </div>
          <div className="mt-2 h-[22rem]">
            <ResponsiveContainer>
              <ScatterChart margin={{ left: 4, right: 16, top: 8 }}>
                <CartesianGrid horizontal={false} stroke="#e8f0ef" />
                <XAxis type="number" dataKey="shap" domain={[-extent, extent]} {...AXIS} tickFormatter={(v: number) => v.toFixed(1)} />
                <YAxis type="number" dataKey="y" domain={[0.4, swarmFeats.length + 0.6]} ticks={swarmFeats.map((_, i) => swarmFeats.length - i)}
                  tickFormatter={(v: number) => swarmFeats[swarmFeats.length - Math.round(v)] ?? ''} width={64} tickLine={false} axisLine={false} interval={0} />
                <ZAxis range={[22, 22]} />
                <ReferenceLine x={0} stroke="#7d9391" />
                <Tooltip content={({ active, payload }) => {
                  if (!active || !payload?.length) return null
                  const p = payload[0].payload as { feature: string; shap: number; norm_value: number }
                  return <div className="rounded-lg border border-rule bg-paper px-3 py-2 text-sm"><b>{p.feature}</b><br />SHAP {p.shap.toFixed(2)}, normalized value {pct(p.norm_value)}</div>
                }} />
                <Scatter data={swarm} isAnimationActive={false}>
                  {swarm.map((p, i) => <Cell key={i} fill={ramp(p.norm_value)} stroke="#fff" strokeWidth={0.5} />)}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>

        <ul className="space-y-1 text-sm text-muted">
          {swarmFeats.map(f => <li key={f}><b>{f}</b> · {names[f]}</li>)}
        </ul>
      </Panel>}
    </div>
  )
}
