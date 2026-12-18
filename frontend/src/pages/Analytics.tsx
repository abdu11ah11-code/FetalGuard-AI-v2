import { useMemo, useState } from 'react'
import {
  Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from 'recharts'
import { api } from '../api'
import { useMeta } from '../meta'
import { ChartTooltip, ErrorNote, Legend, Loading, PageHeader, Panel, Segmented } from '../components/ui'
import { CLASS_FILL, CLASSES, fmtValue, useApi } from '../lib'
import type { DatasetAnalytics } from '../types'

const AXIS = { tickLine: false, axisLine: { stroke: '#c2d3d1' } } as const

export default function Analytics() {
  const { data, error, loading, reload } = useApi(api.dataset)
  if (error) return <ErrorNote message={error} onRetry={reload} />
  if (loading || !data) return <Loading />
  return <AnalyticsView d={data} />
}

function AnalyticsView({ d }: { d: DatasetAnalytics }) {
  const meta = useMeta()
  const groups = useMemo(() => meta.features.reduce<Record<string, string[]>>((a, f) => { (a[f.group] ||= []).push(f.key); return a }, {}), [meta])
  const [group, setGroup] = useState(Object.keys(groups)[0])
  const [feature, setFeature] = useState('LB')
  const [mode, setMode] = useState<'share' | 'count'>('share')
  const [yVar, setYVar] = useState<'ASTV' | 'ALTV' | 'MSTV'>('ASTV')
  const f = d.features[feature]

  const y = d.features[yVar]
  const scale = (n: number, total: number) => mode === 'share' && total ? n * 100 / total : n
  const hist = f.histogram.map((b) => {
    const mid = (b.x0 + b.x1) / 2
    const w = b.x1 - b.x0
    const row: Record<string, number | string> = { x: f.discrete ? fmtValue(b.x0) : w >= 1 ? mid.toFixed(0) : w >= 0.1 ? mid.toFixed(1) : mid.toFixed(4) }
    for (const c of CLASSES) row[c] = scale(b[c], d.class_counts[c])
    return row
  })
  const corr = Object.entries(d.features).map(([k, v]) => ({ k, r: v.corr_with_label })).sort((a, b) => b.r - a.r)

  return (
    <>
      <PageHeader title="How do measurements differ across expert labels?" intro={`Research dataset · ${Object.values(d.class_counts).reduce((a, b) => a + b, 0).toLocaleString()} de-duplicated CTG records grouped by expert label.`} />
      <div className="flex flex-wrap items-end gap-3">
        <label className="min-w-0 flex-1 basis-72 text-sm font-bold">Measurement
          <select className="mt-1 block w-full rounded-[10px] border border-rule bg-paper p-3" value={feature} onChange={e => {
            setFeature(e.target.value)
            setGroup(d.features[e.target.value].group)
          }}>
            {meta.features.map(m => <option key={m.key} value={m.key}>{m.name} ({m.key}) · {d.features[m.key].unit}</option>)}
          </select>
        </label>
        <button className="rounded-[10px] px-4 py-3 font-bold text-teal-600 hover:bg-hair" onClick={() => {
          setFeature('LB')
          setGroup(d.features.LB.group)
          setMode('share')
          setYVar('ASTV')
        }}>Reset filters</button>
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
        <Panel title={`${f.name} (${feature})`} subtitle={`Distribution by class, ${f.unit}. ${mode === 'share' ? 'Each class sums to 100% so small classes stay visible.' : 'Raw record counts.'}`}
          action={<Segmented label="Scale" value={mode} onChange={setMode} options={[{ value: 'share', label: 'Share of class' }, { value: 'count', label: 'Count' }]} />}>
          <Legend items={CLASSES.map((c) => ({ label: `${c} (n = ${d.class_counts[c].toLocaleString()})`, color: CLASS_FILL[c] }))} />
          <div className="mt-2 h-72">
            <ResponsiveContainer>
              <BarChart data={hist} barGap={0} barCategoryGap="5%" margin={{ left: 0, right: 8, top: 8 }}>
                <CartesianGrid vertical={false} stroke="#e8f0ef" />
                <XAxis dataKey="x" {...AXIS} interval="preserveStartEnd" minTickGap={18} />
                <YAxis tickLine={false} axisLine={false} width={40} tickFormatter={(v: number) => mode === 'share' ? `${v.toFixed(0)}%` : String(v)} />
                <Tooltip content={<ChartTooltip title={(l) => `${feature} ≈ ${l} ${f.unit}`} fmt={(v) => mode === 'share' ? `${v.toFixed(1)}%` : String(v)} />} />
                {CLASSES.map((c) => (
                  <Bar key={c} dataKey={c} fill={CLASS_FILL[c]} isAnimationActive={false} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="text-center text-sm">{feature} ({f.unit}) · {f.discrete ? 'Value' : 'Bin midpoint'}</p>
          <Values title={`${feature} distribution by ${mode === 'share' ? 'percentage within each label' : 'record count'}`}
            headers={[`${feature} (${f.unit})`, ...CLASSES]}
            rows={f.histogram.map((b,i) => [f.discrete ? b.x0 : `${b.x0} – ${b.x1}`, ...CLASSES.map(c => mode === 'share' ? `${Number(hist[i][c]).toFixed(2)}%` : b[c])])} />
        </Panel>
        <Panel title="Summary by class" subtitle={`${feature}, ${f.unit}. Correlation with class label r = ${f.corr_with_label.toFixed(2)}.`}>
          <div className="overflow-x-auto" tabIndex={0}><table aria-label={`${feature} statistics by label`} className="w-full whitespace-nowrap text-sm [&_th]:pl-2">
            <thead className="text-left text-xs text-muted">
              <tr className="border-b border-rule"><th className="py-2 font-normal">Class</th><th className="py-2 text-right font-normal">Median</th><th className="py-2 text-right font-normal">Middle half</th><th className="py-2 text-right font-normal">Mean ± SD</th></tr>
            </thead>
            <tbody>
              {CLASSES.map((c) => {
                const s = f.per_class[c]
                return (
                  <tr key={c} className="border-b border-hair">
                    <td className="py-2.5"><span className="inline-flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: CLASS_FILL[c] }} aria-hidden />{c}</span></td>
                    <td className="py-2.5 text-right font-bold">{fmtValue(s.median)}</td>
                    <td className="py-2.5 text-right">{fmtValue(s.q1)} to {fmtValue(s.q3)}</td>
                    <td className="py-2.5 text-right">{fmtValue(s.mean)} ± {fmtValue(s.std)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table></div>
        </Panel>
      </div>

      <Panel className="mt-5" title="How do class medians compare?" subtitle="Each track spans the full range of histogram bins for that measurement. Select a row to update the distribution above.">
        <label className="block text-sm font-bold">Measurement group
          <select className="mt-1 block w-full rounded-[10px] border border-rule bg-paper p-3 sm:w-auto" value={group} onChange={e => setGroup(e.target.value)}>
            {Object.keys(groups).map(g => <option key={g}>{g}</option>)}
          </select>
        </label>
        <ul className="space-y-1">
          {groups[group].map((k) => {
            const fm = meta.features.find((x) => x.key === k)!
            const bins = d.features[k].histogram
            const lo = bins[0].x0, hi = bins[bins.length - 1].x1
            const pos = (v: number) => Math.min(100, Math.max(0, ((v - lo) / (hi - lo || 1)) * 100))
            const pc = d.features[k].per_class
            return (
              <li key={k}>
                <button onClick={() => setFeature(k)} aria-pressed={feature === k}
                  className={`grid w-full lg:grid-cols-[minmax(10rem,15rem)_1fr_13rem] items-center gap-4 rounded-[10px] px-2 py-2.5 text-left text-sm ${feature === k ? 'bg-teal-50' : 'hover:bg-hair'}`}>
                  <span><b>{k}</b> <span className="text-muted">{fm.name} · {d.features[k].unit}</span></span>
                  <span className="relative mx-2 h-8" aria-hidden>
                    <span className="absolute inset-x-0 top-1/2 h-px bg-rule" />
                    {CLASSES.map((c, i) => (
                      <span key={c} className="absolute h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-white"
                        style={{ left: `${pos(pc[c].median)}%`, top: `calc(50% + ${(i - 1) * 10}px)`, background: CLASS_FILL[c] }} />
                    ))}
                  </span>
                  <span className="grid grid-cols-3 text-center text-sm text-muted">
                    {CLASSES.map((c) => <span key={c} ><span className="block text-xs">{c}</span>{fmtValue(pc[c].median)}</span>)}
                  </span>
                </button>
              </li>
            )
          })}
        </ul>
      </Panel>

      <div className="mt-5 grid gap-5 xl:grid-cols-2">
        <Panel title={`Baseline heart rate against ${yVar}`} subtitle={`${d.scatter.length.toLocaleString()} sampled records. Vertical axis · ${y.name} (${yVar}, ${y.unit})` }
          action={<Segmented label="Vertical axis" value={yVar} onChange={setYVar} options={[{ value: 'ASTV', label: 'ASTV' }, { value: 'ALTV', label: 'ALTV' }, { value: 'MSTV', label: 'MSTV' }]} />}>
          <Legend items={CLASSES.map((c) => ({ label: c, color: CLASS_FILL[c] }))} />
          <div className="mt-2 h-80">
            <ResponsiveContainer>
              <ScatterChart margin={{ left: 0, right: 8, top: 8, bottom: 8 }}>
                <CartesianGrid stroke="#e8f0ef" />
                <XAxis type="number" dataKey="LB" name="LB" unit=" bpm" tickFormatter={v => String(v)} domain={['dataMin - 2', 'dataMax + 2']} {...AXIS} />
                <YAxis type="number" dataKey={yVar} name={yVar} tickLine={false} axisLine={false} width={36} />
                <ZAxis range={[36, 36]} />
                <Tooltip cursor={{ strokeDasharray: '3 3' }} content={({ active, payload }) => {
                  if (!active || !payload?.length) return null
                  const p = payload[0].payload as { LB: number; label: string } & Record<string, number>
                  return <div className="rounded-lg border border-rule bg-paper px-3 py-2 text-sm"><b>{p.label}</b><br />LB {p.LB} bpm, {yVar} {p[yVar]} {y.unit}</div>
                }} />
                {CLASSES.map((c) => (
                  <Scatter key={c} name={c} data={d.scatter.filter((s) => s.label === c)} fill={CLASS_FILL[c]} fillOpacity={0.7} stroke="#fff" strokeWidth={1} isAnimationActive={false} />
                ))}
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <p className="text-center text-sm">Baseline heart rate (LB, bpm)</p>
          <Values title="Scatter plot records" headers={['Expert label', 'LB (bpm)', `${yVar} (${y.unit})`]} rows={d.scatter.map(p => [p.label, p.LB, p[yVar]])} />
        </Panel>
        <Panel title="Which measurements move with the class label?" subtitle="Pearson correlation of each feature with the label (1 Normal, 2 Suspect, 3 Pathological). Positive r indicates higher measurements tend to accompany higher label codes.">
          <div className="h-[22rem]">
            <ResponsiveContainer>
              <BarChart data={corr} layout="vertical" margin={{ left: 4, right: 16 }}>
                <CartesianGrid horizontal={false} stroke="#e8f0ef" />
                <XAxis type="number" domain={[-1, 1]} {...AXIS} tickFormatter={(v: number) => v.toFixed(1)} />
                <YAxis type="category" dataKey="k" width={64} tickLine={false} axisLine={false} interval={0} tick={{ fontSize: 12 }} />
                <Tooltip content={<ChartTooltip fmt={(v) => `r = ${v.toFixed(2)}`} />} cursor={{ fill: '#e6f4f2' }} />
                <Bar dataKey="r" name="Correlation" radius={4} isAnimationActive={false}>
                  {corr.map((c) => <Cell key={c.k} fill={c.r >= 0 ? '#b3261e' : '#354bc4'} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="text-center text-sm">Pearson correlation (r)</p>
          <Values title="Correlations by measurement" headers={['Measurement', 'Pearson r']} rows={corr.map(({ k, r }) => [`${d.features[k].name} (${k})`, r])} />
        </Panel>
      </div>
    </>
  )
}


function Values({ title, headers, rows }: {
  title: string
  headers: string[]
  rows: (string | number)[][]
}) {
  const [open, setOpen] = useState(false)
  return (
    <details className="mt-3 text-sm" onToggle={event => setOpen(event.currentTarget.open)}>
      <summary className="cursor-pointer py-3 font-bold text-teal-600">View table · {title}</summary>
      {open && <div tabIndex={0} className="max-h-80 overflow-auto rounded-[10px] border border-rule">
        <table aria-label={title} className="w-full text-right tabular-nums">
          <thead className="sticky top-0 bg-paper">
            <tr>{headers.map(h => <th key={h} scope="col" className="p-2 first:text-left">{h}</th>)}</tr>
          </thead>
          <tbody>{rows.map(([label, ...values], i) => (
            <tr key={i} className="border-t border-rule">
              <th scope="row" className="p-2 text-left font-normal">{label}</th>
              {values.map((v, j) => <td className="p-2" key={j}>{v}</td>)}
            </tr>
          ))}</tbody>
        </table>
      </div>}
    </details>
  )
}
