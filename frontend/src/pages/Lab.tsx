import { useState } from 'react'
import {
  Bar, BarChart, CartesianGrid, ErrorBar, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { api } from '../api'
import { ConfusionMatrix } from '../components/ConfusionMatrix'
import { ChartTooltip, ErrorNote, Legend, Loading, PageHeader, Panel, Segmented, StatusBadge } from '../components/ui'
import { CLASSES, MODEL_COLOR, MODELS, pct, useApi } from '../lib'
import type { ModelReport } from '../types'

const AXIS = { tickLine: false, axisLine: { stroke: '#c2d3d1' } } as const
const STRAT_COLOR: Record<string, string> = { none: '#9BAEDF', class_weight: '#4364CA', smote: '#102338' }
const STRAT_LABEL: Record<string, string> = { none: 'No balancing', class_weight: 'Class weighting', smote: 'SMOTE' }

export default function Lab() {
  const { data, error, loading, reload } = useApi(api.models)
  if (error) return <ErrorNote message={error} onRetry={reload} />
  if (loading || !data) return <Loading />
  return <LabView m={data} />
}

function LabView({ m }: { m: ModelReport }) {
  const [metric, setMetric] = useState<'macro_f1' | 'pathological_recall'>('macro_f1')
  const best = m.best_model
  const rows = [...MODELS.map((n) => ({ name: n, ...m.holdout[n] })), { name: 'Majority baseline', ...m.baseline }]
  const cols: Array<[keyof ModelReport['baseline'], string]> = [
    ['accuracy', 'Accuracy'], ['macro_f1', 'Macro-F1'], ['macro_precision', 'Macro precision'], ['macro_recall', 'Macro recall'],
    ['pathological_recall', 'Path. recall'], ['pathological_precision', 'Path. precision'], ['roc_auc_ovr', 'ROC-AUC'],
  ]
  const colBest = (k: keyof ModelReport['baseline']) => Math.max(...MODELS.map((n) => m.holdout[n][k] as number))

  const balData = MODELS.map((n) => {
    const r: Record<string, number | string | number[]> = { model: n }
    for (const s of ['none', 'class_weight', 'smote']) {
      const e = m.experiments.find((x) => x.model === n && x.strategy === s)!
      r[s] = e.cv[metric].mean
      r[`${s}_err`] = e.cv[metric].std
    }
    return r
  })

  const cal = m.calibration
  const calData = cal.uncalibrated.bins.map((b) => ({ conf: b.confidence, acc: b.accuracy, n: b.count }))
  const isoData = cal.isotonic.bins.map((b) => ({ conf: b.confidence, acc: b.accuracy, n: b.count }))

  const [pair, setPair] = useState('')
  const selected = m.tuning[best]
  const score = selected.cv.macro_f1
  const test = m.holdout[best]
  const path = CLASSES.indexOf('Pathological')
  const records = m.errors.records.filter(r => !pair || pair === `${r.true} → ${r.predicted}`)
  const sections = ['Selection', 'Holdout', 'Balancing', 'Tuning', 'Calibration', 'Errors']

  return (
    <div className="min-w-0 space-y-5 tabular-nums [&_section]:scroll-mt-28 [&_summary]:cursor-pointer [&_summary]:py-3 [&_summary]:font-bold [&_summary]:text-teal-700">
      <PageHeader title={`${best} · ${selected.strategy_label}`}
        intro="Selected by mean macro-F1 across five cross-validation folds. Macro-F1 gives each expert label equal weight." />
      <nav aria-label="Evaluation sections" className="flex flex-wrap gap-x-5 border-y border-rule">
        {sections.map(name => <a key={name} className="py-3 font-bold text-teal-700 hover:underline" href={`#${name.toLowerCase()}`}>{name}</a>)}
      </nav>
      <section id="selection">
        <Panel title="Selection" subtitle={`Five-fold cross-validation (CV) on ${m.split.train.toLocaleString()} training records. The holdout played no part in selection.`}>
          <p className="text-2xl font-bold text-teal-700">{score.mean.toFixed(3)} ± {score.std.toFixed(3)}</p>
          <p className="text-sm text-muted">Mean macro-F1 ± one standard deviation across folds</p>
          <details><summary>Compare tuned CV scores</summary>
            {MODELS.map(name => {
              const f = m.tuning[name].cv.macro_f1
              return <div key={name} className="flex flex-wrap justify-between border-t border-rule py-2"><span>{name}</span><b>{f.mean.toFixed(3)} ± {f.std.toFixed(3)}</b></div>
            })}
          </details>
        </Panel>
      </section>
      <section id="holdout" className="space-y-4">
        <Panel title={`Holdout · ${m.split.holdout} records`} subtitle={`${best} compared with expert labels. This sample cannot establish clinical safety.`}>
          <dl className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {[
              ['Accuracy', pct(test.accuracy, 1)], ['Macro-F1', test.macro_f1.toFixed(3)],
              ['Pathological recall', `${test.confusion_matrix[path][path]}/${test.per_class.Pathological.support}`],
              ['Pathological precision', pct(test.pathological_precision, 1)],
            ].map(([label, value]) => <div key={label}><dt className="text-sm text-muted">{label}</dt><dd className="text-2xl font-bold">{value}</dd></div>)}
          </dl>
        </Panel>
      <Panel title="Held-out test performance" subtitle="Best value in each column is bold. Pathological recall is the share of Pathological records the model caught.">
        <div tabIndex={0} className="overflow-x-auto">
          <table className="w-full min-w-[760px] text-sm">
            <thead className="text-left text-sm text-muted">
              <tr className="border-b border-rule">
                <th className="px-5 py-2 font-normal">Model</th>
                {cols.map(([, l]) => <th key={l} className="py-2 pr-4 text-right font-normal">{l}</th>)}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.name} className={`border-b border-hair ${r.name === 'Majority baseline' ? 'text-muted' : ''}`}>
                  <td className="px-5 py-2.5">
                    <span className="inline-flex items-center gap-2">
                      {MODEL_COLOR[r.name] && <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: MODEL_COLOR[r.name] }} aria-hidden />}
                      <b className={r.name === 'Majority baseline' ? 'font-normal' : ''}>{r.name}</b>
                      {r.name === best && <span className="rounded bg-teal-50 px-1.5 text-sm font-bold text-teal-800">selected</span>}
                    </span>
                  </td>
                  {cols.map(([k]) => {
                    const v = r[k] as number | undefined
                    const isBest = r.name !== 'Majority baseline' && v === colBest(k)
                    return <td key={k} className={`py-2.5 pr-4 text-right ${isBest ? 'font-bold' : ''}`}>{v == null ? '–' : k === 'roc_auc_ovr' || k === 'macro_f1' ? v.toFixed(3) : pct(v, 1)}</td>
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-sm text-muted">The majority baseline reaches {pct(m.baseline.accuracy, 1)} accuracy by answering Normal every time and catches none of the {m.split.holdout_class_counts.Pathological} Pathological records, which is why accuracy alone is misleading here.</p>
      </Panel>


        <details><summary>Inspect results by class and model</summary>
        <Panel title={`Per-class results: ${best}`}>
          <div tabIndex={0} className="overflow-x-auto"><table className="w-full min-w-[440px] text-sm">
            <thead className="text-left text-sm text-muted">
              <tr className="border-b border-rule"><th className="py-2 font-normal">Class</th><th className="py-2 text-right font-normal">Precision</th><th className="py-2 text-right font-normal">Recall</th><th className="py-2 text-right font-normal">F1</th><th className="py-2 text-right font-normal">Records</th></tr>
            </thead>
            <tbody>
              {CLASSES.map((c) => {
                const r = m.holdout[best].per_class[c]
                return (
                  <tr key={c} className="border-b border-hair">
                    <td className="py-2.5"><StatusBadge cls={c} size="sm" /></td>
                    <td className="py-2.5 text-right">{pct(r.precision, 1)}</td>
                    <td className="py-2.5 text-right">{pct(r.recall, 1)}</td>
                    <td className="py-2.5 text-right">{r.f1.toFixed(3)}</td>
                    <td className="py-2.5 text-right">{r.support}</td>
                  </tr>
                )
              })}
            </tbody>
          </table></div>
        </Panel>
          <div className="mt-4 grid gap-4 lg:grid-cols-2">
            {[best, ...MODELS.filter(n => n !== best)].map(n => (
              <div key={n} className="min-w-0 rounded-[10px] border border-rule bg-paper p-4">
                <h3 className="font-bold">{n}</h3>
                <ConfusionMatrix matrix={m.holdout[n].confusion_matrix} compact={n !== best} />
              </div>
            ))}
          </div>
        </details>
      </section>
      <section id="balancing" className="space-y-4">
        <Panel title="Balancing · Training folds" subtitle="5-fold cross-validation on the training set. Scaling and SMOTE are fitted inside each training fold only. Whiskers show ±1 SD across folds."
          action={<Segmented label="Metric" value={metric} onChange={setMetric} options={[{ value: 'macro_f1', label: 'Macro-F1' }, { value: 'pathological_recall', label: 'Path. recall' }]} />}>
          <Legend items={['none', 'class_weight', 'smote'].map((s) => ({ label: STRAT_LABEL[s], color: STRAT_COLOR[s] }))} />
          <div className="overflow-x-auto" tabIndex={0}><div className="mt-2 h-72 min-w-[540px]">
            <ResponsiveContainer>
              <BarChart data={balData} barCategoryGap="22%" barGap={2}>
                <CartesianGrid vertical={false} stroke="#e8f0ef" />
                <XAxis dataKey="model" {...AXIS} />
                <YAxis domain={[0, 1]} tickLine={false} axisLine={false} width={40} tickFormatter={(v: number) => v.toFixed(2)} />
                <Tooltip content={<ChartTooltip fmt={(v) => v.toFixed(3)} />} cursor={{ fill: '#e6f4f2' }} />
                {['none', 'class_weight', 'smote'].map((s) => (
                  <Bar key={s} dataKey={s} name={STRAT_LABEL[s]} fill={STRAT_COLOR[s]} radius={[4, 4, 0, 0]} isAnimationActive={false}>
                    <ErrorBar dataKey={`${s}_err`} width={4} stroke="#4e6664" strokeWidth={1} />
                  </Bar>
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div></div>
          <details><summary>Fold means and standard deviations</summary>{m.experiments.map(e => <p key={e.model + e.strategy}>{e.model} · {e.strategy_label} · {e.cv[metric].mean.toFixed(3)} ± {e.cv[metric].std.toFixed(3)}</p>)}</details>
        </Panel>
        <Panel title={`Balancing on the holdout: ${m.balancing_holdout.model}`} subtitle="Same tuned settings, three balancing strategies, evaluated once on the held-out set.">
          <div tabIndex={0} className="overflow-x-auto"><table className="w-full min-w-[440px] text-sm">
            <thead className="text-left text-sm text-muted">
              <tr className="border-b border-rule"><th className="py-2 font-normal">Strategy</th><th className="py-2 text-right font-normal">Macro-F1</th><th className="py-2 text-right font-normal">Path. recall</th><th className="py-2 text-right font-normal">Path. precision</th></tr>
            </thead>
            <tbody>
              {Object.entries(m.balancing_holdout.results).map(([s, r]) => (
                <tr key={s} className="border-b border-hair">
                  <td className="py-2.5">{STRAT_LABEL[s]}{s === m.tuning[m.balancing_holdout.model].strategy && <span className="ml-2 rounded bg-teal-50 px-1.5 text-sm font-bold text-teal-800">chosen by CV</span>}</td>
                  <td className="py-2.5 text-right">{r.macro_f1.toFixed(3)}</td>
                  <td className="py-2.5 text-right">{pct(r.pathological_recall, 1)}</td>
                  <td className="py-2.5 text-right">{pct(r.pathological_precision, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table></div>
        </Panel>
      </section>
      <section id="tuning">
        <details><summary>Tuning · Compare selected settings</summary>
        <Panel title="Hyperparameter tuning" subtitle={`Randomised search, ${m.tuning[best].search_iterations} candidates per model, 5-fold CV, scored on macro-F1.`}>
          <div tabIndex={0} className="overflow-x-auto">
            <table className="w-full min-w-[520px] text-sm">
              <thead className="text-left text-sm text-muted">
                <tr className="border-b border-rule"><th className="px-5 py-2 font-normal">Model</th><th className="py-2 font-normal">Balancing</th><th className="py-2 text-right font-normal">CV macro-F1</th><th className="px-5 py-2 font-normal">Chosen settings</th></tr>
              </thead>
              <tbody>
                {MODELS.map((n) => {
                  const t = m.tuning[n]
                  return (
                    <tr key={n} className="border-b border-hair align-top">
                      <td className="px-5 py-2.5 font-bold">{n}</td>
                      <td className="py-2.5">{t.strategy_label}</td>
                      <td className="py-2.5 text-right">{t.cv.macro_f1.mean.toFixed(3)} <span className="text-sm text-muted">± {t.cv.macro_f1.std.toFixed(3)}</span></td>
                      <td className="px-5 py-2.5 text-sm text-muted">
                        {Object.entries(t.best_params).filter(([, v]) => v !== null).map(([k, v]) => `${k}=${Array.isArray(v) ? `(${v.join(', ')})` : v}`).join(', ')}
                        {t.kept_default && <div className="mt-0.5 text-ink">Search did not beat the defaults, so the defaults were kept.</div>}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Panel>
        </details>
      </section>
      <section id="calibration">
        <Panel title="Calibration · Confidence and accuracy" subtitle={`Reliability of ${best}'s top-class probability on the holdout. The dashed line marks equal confidence (horizontal) and accuracy (vertical).`}>
          <Legend items={[{ label: 'As trained', color: '#234BCC' }, { label: 'Isotonic calibration', color: '#993D14' }]} />
          <div className="mt-2 h-64">
            <ResponsiveContainer>
              <LineChart margin={{ left: 0, right: 12, top: 8 }}>
                <CartesianGrid stroke="#e8f0ef" />
                <XAxis type="number" dataKey="conf" domain={[0, 1]} {...AXIS} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} label={{ value: 'Predicted confidence', position: 'insideBottom', offset: -2, fill: '#4e6664', fontSize: 12 }} height={40} />
                <YAxis type="number" domain={[0, 1]} tickLine={false} axisLine={false} width={40} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} />
                <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#7d9391" strokeDasharray="4 4" />
                <Tooltip content={<ChartTooltip title={(_, p) => { const q = p as { conf: number; n: number }; return `Confidence ≈ ${pct(q.conf)} (${q.n} records)` }} fmt={(v) => `${pct(v)} correct`} />} />
                <Line data={calData} dataKey="acc" name="As trained" stroke="#234BCC" strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} />
                <Line data={isoData} dataKey="acc" name="Isotonic" stroke="#993D14" strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <table className="mt-3 w-full text-sm">
            <thead className="text-left text-sm text-muted"><tr className="border-b border-rule"><th className="py-1.5 font-normal" /><th className="py-1.5 text-right font-normal">Brier</th><th className="py-1.5 text-right font-normal">ECE</th><th className="py-1.5 text-right font-normal">Log loss</th></tr></thead>
            <tbody>
              <tr className="border-b border-hair"><td className="py-1.5">As trained</td><td className="text-right">{cal.uncalibrated.brier.toFixed(3)}</td><td className="text-right">{cal.uncalibrated.ece.toFixed(3)}</td><td className="text-right">{cal.uncalibrated.log_loss.toFixed(3)}</td></tr>
              <tr><td className="py-1.5">Isotonic</td><td className="text-right">{cal.isotonic.brier.toFixed(3)}</td><td className="text-right">{cal.isotonic.ece.toFixed(3)}</td><td className="text-right">{cal.isotonic.log_loss.toFixed(3)}</td></tr>
            </tbody>
          </table>
          <p className="mt-3 text-sm text-muted">Lower scores are better. Expected calibration error (ECE) averages the gap between confidence and accuracy, weighted by bin size. The Brier score measures squared differences between predicted probabilities and observed outcomes.</p>
          <details><summary>Reliability bins and record counts</summary>
            {[calData, isoData].map((bins, i) => (
              <table key={i} className="mb-3 w-full text-right text-sm">
                <caption className="text-left font-bold">{i ? 'Isotonic' : 'As trained'}</caption>
                <thead><tr><th>Confidence</th><th>Accuracy</th><th>Records</th></tr></thead>
                <tbody>{bins.map((b, j) => <tr key={j} className="border-t border-rule"><td>{pct(b.conf, 1)}</td><td>{pct(b.acc, 1)}</td><td>{b.n}</td></tr>)}</tbody>
              </table>
            ))}
          </details>
        </Panel>
      </section>
      <section id="errors">
        <Panel title="Errors" subtitle={`${best} disagreed with expert labels on ${m.errors.count} of ${m.split.holdout} holdout records. Filter by expert label → prediction.`}>
          <div className="flex flex-wrap gap-2">
            {['', ...Object.keys(m.errors.by_pair)].map(key => (
              <button type="button" key={key} aria-pressed={pair === key} onClick={() => setPair(key)}
                className="min-h-11 rounded-[10px] border border-rule px-3 text-sm aria-pressed:bg-teal-600 aria-pressed:text-white">
                {pair === key && '✓ '}{key || 'All errors'} ({key ? m.errors.by_pair[key] : m.errors.count})
              </button>
            ))}
          </div>
          <p className="my-2 text-sm" role="status">{records.length} records shown</p>
          <div tabIndex={0} className="max-h-80 overflow-auto">
            <table className="w-full min-w-[520px] text-sm">
              <thead className="sticky top-0 bg-paper text-left text-sm text-muted">
                <tr className="border-b border-rule"><th className="px-5 py-2 font-normal">Record</th><th className="py-2 font-normal">Expert</th><th className="py-2 font-normal">Predicted</th><th className="py-2 text-right font-normal">Confidence</th><th className="px-5 py-2 text-right font-normal">ASTV / ALTV</th></tr>
              </thead>
              <tbody>
                {m.errors.records.map((r) => (
                  <tr key={r.id} className="border-b border-hair">
                    <td className="px-5 py-2 font-bold">{r.id}</td>
                    <td className="py-2"><StatusBadge cls={r.true} size="sm" /></td>
                    <td className="py-2"><StatusBadge cls={r.predicted} size="sm" /></td>
                    <td className="py-2 text-right">{pct(r.confidence)}</td>
                    <td className="px-5 py-2 text-right">{r.ASTV} / {r.ALTV}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </section>
    </div>
  )
}
