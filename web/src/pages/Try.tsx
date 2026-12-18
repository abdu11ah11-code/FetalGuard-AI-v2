import { useEffect, useMemo, useState } from 'react'
import { ClassChip, Loading, Note, Page, PageHead, ProbBars } from '../components/ui'
import { CLASSES, CLASS_COLOR, type ClassName, type UciData, type UciModel, UCI_META, fmt, fromDisplay, pct, predict, toDisplay, useData } from '../data'

const GROUPS = ['Heart rate', 'Variability', 'Decelerations', 'Movement & contractions', 'Heart-rate histogram']
const argmax = (p: number[]) => p.indexOf(Math.max(...p))

export default function Try() {
  const { data, error } = useData<UciData>('uci_records')
  const { data: model, error: e2 } = useData<UciModel>('uci_model')
  const [filter, setFilter] = useState<ClassName | 'All'>('Pathological')
  const [idx, setIdx] = useState(0)
  const [x, setX] = useState<number[] | null>(null)
  const [showHist, setShowHist] = useState(false)

  const list = useMemo(() => (data ? data.records.filter((r) => filter === 'All' || CLASSES[r.y] === filter) : []), [data, filter])
  const rec = list[Math.min(idx, list.length - 1)]
  useEffect(() => { if (rec) setX(rec.x.slice()) }, [rec])

  if (!data || !model || !rec || !x) return <Loading error={error || e2} />

  const p = predict(model, x)
  const pred = argmax(p)
  const edited = x.some((v, i) => Math.abs(v - rec.x[i]) > 1e-9)
  const reasons = rec.shap[pred].slice(0, -1).map((v, i) => ({ f: data.features[i], v }))
    .sort((a, b) => Math.abs(b.v) - Math.abs(a.v)).slice(0, 6)
  const maxAbs = Math.max(...reasons.map((r) => Math.abs(r.v)), 0.01)

  const pickRandom = () => setIdx(Math.floor(Math.random() * list.length))
  const set = (i: number, v: number) => setX((old) => old!.map((o, j) => (j === i ? v : o)))

  return (
    <Page>
      <PageHead eyebrow="Study 01 · UCI Cardiotocography" title="Try the model on a real recording">
        Pick one of 425 recordings the model never saw while learning. Change any measurement and watch the reading update instantly. The model runs inside your browser.
      </PageHead>

      <div className="card p-4 flex flex-wrap items-center gap-3 fade-up">
        <span className="text-sm font-bold text-muted mr-1">Expert said</span>
        {(['All', ...CLASSES] as const).map((c) => (
          <button key={c} onClick={() => { setFilter(c); setIdx(0) }}
            className={`px-3 py-1.5 rounded-full text-sm font-bold border transition-colors ${filter === c ? 'bg-ink text-white border-ink' : 'border-rule hover:border-ink'}`}>
            {c}{c !== 'All' && <span className="ml-1.5 opacity-60 tnum">{data.records.filter((r) => CLASSES[r.y] === c).length}</span>}
          </button>
        ))}
        <div className="ml-auto flex items-center gap-2">
          <button className="btn btn-ghost !py-1.5" onClick={() => setIdx((idx - 1 + list.length) % list.length)} aria-label="Previous record">←</button>
          <select value={Math.min(idx, list.length - 1)} onChange={(e) => setIdx(+e.target.value)} className="border border-rule rounded-full px-3 py-1.5 text-sm bg-white tnum">
            {list.map((r, i) => <option key={r.id} value={i}>Record {r.id.replace('uci_', '#')}</option>)}
          </select>
          <button className="btn btn-ghost !py-1.5" onClick={() => setIdx((idx + 1) % list.length)} aria-label="Next record">→</button>
          <button className="btn btn-primary !py-1.5" onClick={pickRandom}>Random</button>
        </div>
      </div>

      <div className="mt-6 grid lg:grid-cols-[1fr_380px] gap-6 items-start">
        <div className="space-y-5">
          {GROUPS.filter((g) => showHist || g !== 'Heart-rate histogram').map((g) => (
            <div key={g} className="card p-5">
              <div className="flex items-center justify-between">
                <h3 className="display text-lg font-semibold">{g}</h3>
                {g === 'Heart rate' && edited && <button onClick={() => setX(rec.x.slice())} className="text-sm font-bold text-pen">Reset all changes</button>}
              </div>
              <div className="mt-3 divide-y divide-hair">
                {data.features.map((f, i) => UCI_META[f].group !== g ? null : (
                  <FeatureRow key={f} f={f} value={x[i]} original={rec.x[i]} range={data.ranges[f]} onChange={(v) => set(i, v)} />
                ))}
              </div>
            </div>
          ))}
          <button onClick={() => setShowHist(!showHist)} className="btn btn-ghost w-full justify-center">
            {showHist ? 'Hide' : 'Show'} the 10 heart-rate histogram measurements
          </button>
        </div>

        <aside className="lg:sticky lg:top-24 space-y-4">
          <div className="card p-6 overflow-hidden relative">
            <div className="absolute inset-x-0 top-0 h-1.5" style={{ background: CLASS_COLOR[CLASSES[pred]] }} />
            <div className="eyebrow">Model reading {edited && <span className="ml-1 chip bg-pen-soft text-pen-dark normal-case tracking-normal">edited</span>}</div>
            <div className="display text-4xl font-semibold mt-2" style={{ color: CLASS_COLOR[CLASSES[pred]] }}>{CLASSES[pred]}</div>
            <div className="text-muted text-sm mt-1">{pct(p[pred])} confident</div>
            <div className="mt-5"><ProbBars p={p} highlight={pred} /></div>
            <div className="mt-5 pt-4 border-t border-rule flex items-center justify-between gap-3 text-[15px]">
              <span className="text-muted">Expert label</span>
              <span className="flex items-center gap-2">
                <ClassChip c={CLASSES[rec.y]} />
                {!edited && (rec.y === pred ? <span className="text-normal font-bold">✓ agrees</span> : <span className="text-path font-bold">✗ differs</span>)}
              </span>
            </div>
          </div>

          <div className="card p-6">
            <h3 className="display text-lg font-semibold">Why this reading?</h3>
            {edited ? (
              <p className="text-sm text-muted mt-2">You changed some values, so the explanation for the original record no longer applies. Reset to see it again.</p>
            ) : (
              <>
                <p className="text-sm text-muted mt-1">The measurements that pushed the model most toward or away from <b>{CLASSES[pred]}</b> (SHAP values).</p>
                <div className="mt-4 space-y-2">
                  {reasons.map((r) => (
                    <div key={r.f} className="grid grid-cols-[1fr_120px] items-center gap-3 text-sm">
                      <span className="truncate" title={UCI_META[r.f].label}>{UCI_META[r.f].label}</span>
                      <div className="relative h-4">
                        <div className="absolute left-1/2 top-0 bottom-0 w-px bg-rule" />
                        <div className="absolute top-0.5 bottom-0.5 rounded-sm" style={{
                          background: r.v > 0 ? '#234bcc' : '#8493a2',
                          left: r.v > 0 ? '50%' : `${50 - Math.sqrt(Math.abs(r.v) / maxAbs) * 50}%`,
                          width: `${Math.sqrt(Math.abs(r.v) / maxAbs) * 50}%`,
                        }} />
                      </div>
                    </div>
                  ))}
                </div>
                <div className="flex justify-between text-xs text-muted mt-3"><span><span className="inline-block w-2 h-2 bg-info rounded-sm mr-1" />away from it</span><span>toward it<span className="inline-block w-2 h-2 bg-pen rounded-sm ml-1" /></span></div>
              </>
            )}
          </div>
          <Note tone="warn">Research demo only. A real CTG must always be read by a trained clinician.</Note>
        </aside>
      </div>
    </Page>
  )
}

function FeatureRow({ f, value, original, range, onChange }: { f: string; value: number; original: number; range: { min: number; max: number; q1: number; q3: number }; onChange: (v: number) => void }) {
  const m = UCI_META[f]
  const lo = toDisplay(f, range.min), hi = toDisplay(f, range.max)
  const dv = toDisplay(f, value)
  const changed = Math.abs(value - original) > 1e-9
  const pos = (v: number) => `${((toDisplay(f, v) - lo) / (hi - lo || 1)) * 100}%`
  return (
    <div className="py-3 grid sm:grid-cols-[1fr_260px_92px] gap-x-4 gap-y-1 items-center">
      <div>
        <div className="font-bold text-[15px]">{m.label} {changed && <span className="w-1.5 h-1.5 rounded-full bg-pen inline-block align-middle ml-1" />}</div>
        <div className="text-xs text-muted">{m.help}</div>
      </div>
      <div className="relative">
        <div className="absolute top-1/2 -translate-y-1/2 h-2 rounded-full bg-normal/20" style={{ left: pos(range.q1), width: `calc(${pos(range.q3)} - ${pos(range.q1)})` }} title="Typical range for Normal records" />
        <input type="range" min={lo} max={hi} step={m.step} value={dv} onChange={(e) => onChange(fromDisplay(f, +e.target.value))} className="w-full relative" aria-label={m.label} />
      </div>
      <div className="flex items-center gap-1">
        <input type="number" value={fmt(dv, 2)} step={m.step} onChange={(e) => e.target.value !== '' && onChange(fromDisplay(f, +e.target.value))}
          className={`w-full border rounded-lg px-2 py-1 text-right tnum text-[15px] ${changed ? 'border-pen bg-pen-soft' : 'border-rule'}`} />
        {m.unit && <span className="text-[11px] text-muted w-10 leading-tight">{m.unit}</span>}
      </div>
    </div>
  )
}
