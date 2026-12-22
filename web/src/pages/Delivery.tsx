import { useMemo, useState } from 'react'
import { Loading, Note, Page, PageHead } from '../components/ui'
import { CTU_MODEL_LABEL, type CtuData, type CtuRecord, fmt, pct, useData } from '../data'

const FIGO_STYLE: Record<string, string> = { Normal: 'bg-normal-bg text-normal', Suspicious: 'bg-suspect-bg text-suspect', Pathological: 'bg-path-bg text-path' }

export default function Delivery() {
  const { data, error } = useData<CtuData>('ctu_records')
  const [cut, setCut] = useState(20) // flag the top X % by ensemble rank
  const [show, setShow] = useState<'all' | 'acid' | 'flag'>('acid')
  const [sel, setSel] = useState<string | null>(null)

  const recs = data?.records ?? []
  const thr = 1 - cut / 100
  const stats = useMemo(() => {
    const pos = recs.filter((r) => r.y === 1), neg = recs.filter((r) => r.y === 0)
    const tp = pos.filter((r) => r.rank > thr).length, fp = neg.filter((r) => r.rank > thr).length
    return { pos: pos.length, neg: neg.length, tp, fp }
  }, [recs, thr])
  const list = useMemo(() => recs.filter((r) => show === 'all' || (show === 'acid' ? r.y === 1 : r.rank > thr)).sort((a, b) => b.rank - a.rank), [recs, show, thr])

  if (!data) return <Loading error={error} />
  const cur = recs.find((r) => r.id === sel) ?? list.find((r) => r.f.last30_figo_baseline_bpm != null) ?? list[0]

  return (
    <Page>
      <PageHead eyebrow="Study 03 · CTU-UHB, 552 births" title="Could the trace in labour warn that a baby was short of oxygen?">
        After birth, a blood sample from the umbilical cord shows whether the baby lacked oxygen (acidaemia, pH below 7.05). That happened in 40 of these 552 births. Here the final model ranks every birth by risk, using only the last 30 minutes of the CTG before delivery.
      </PageHead>

      <div className="card p-6 fade-up">
        <div className="flex flex-wrap items-end justify-between gap-6">
          <div>
            <h2 className="display text-2xl font-semibold">Every birth, ranked by the model</h2>
            <p className="text-muted mt-1">Each dot is one baby. Red dots had acidaemia. Further right means the model saw more risk.</p>
          </div>
          <label className="min-w-[260px]">
            <span className="text-sm font-bold">Raise an alarm for the top <span className="tnum text-pen">{cut}%</span></span>
            <input type="range" min={5} max={60} step={1} value={cut} onChange={(e) => setCut(+e.target.value)} className="w-full mt-1" />
          </label>
        </div>
        <Strip recs={recs} thr={thr} sel={cur?.id} onSel={setSel} />
        <div className="mt-6 grid sm:grid-cols-3 gap-4">
          <Big n={`${stats.tp} of ${stats.pos}`} label="babies with acidaemia caught" tone="text-normal" />
          <Big n={`${stats.pos - stats.tp}`} label="babies with acidaemia missed" tone="text-path" />
          <Big n={`${stats.fp}`} label={`false alarms among ${stats.neg} healthy babies`} tone="text-suspect" />
        </div>
        <p className="mt-4 text-sm text-muted">This trade-off is the honest picture. Catching more sick babies always means more false alarms. Ranking quality: ROC-AUC 0.83 (95% range 0.76 to 0.90) as built, 0.80 with stricter model selection, and 0.76 when only births with the same route of delivery are compared, because the model partly recognises Caesareans.</p>
      </div>

      <div className="mt-8 grid lg:grid-cols-[320px_1fr] gap-6 items-start">
        <div className="card p-4">
          <div className="flex gap-1.5 flex-wrap">
            {([['acid', 'Acidaemia'], ['flag', 'Alarm raised'], ['all', 'All']] as const).map(([k, l]) => (
              <button key={k} onClick={() => setShow(k)} className={`px-3 py-1.5 rounded-full text-sm font-bold border ${show === k ? 'bg-ink text-white border-ink' : 'border-rule hover:border-ink'}`}>{l}</button>
            ))}
          </div>
          <div className="mt-3 max-h-[520px] overflow-y-auto -mx-1 px-1 space-y-1">
            {list.map((r) => (
              <button key={r.id} onClick={() => setSel(r.id)}
                className={`w-full text-left px-3 py-2 rounded-xl flex items-center gap-3 text-sm ${r.id === cur?.id ? 'bg-ink text-white' : 'hover:bg-hair'}`}>
                <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ background: r.y ? '#b3261e' : '#8493a2' }} />
                <span className="font-bold">Birth {r.id.replace('ctu_', '#')}</span>
                <span className="ml-auto tnum opacity-80">pH {fmt(r.ph, 2)}</span>
                <span className="tnum w-14 text-right font-bold">{Math.round(r.rank * 100)}</span>
              </button>
            ))}
          </div>
          <p className="text-xs text-muted mt-3">Right column: risk percentile (100 = highest of all 552).</p>
        </div>
        {cur && <Detail r={cur} data={data} flagged={cur.rank > thr} />}
      </div>
    </Page>
  )
}

function Big({ n, label, tone }: { n: string; label: string; tone: string }) {
  return (
    <div className="rounded-xl bg-paper p-4">
      <div className={`display text-3xl font-semibold tnum ${tone}`}>{n}</div>
      <div className="text-sm text-ink-2">{label}</div>
    </div>
  )
}

function Strip({ recs, thr, sel, onSel }: { recs: CtuRecord[]; thr: number; sel?: string; onSel: (id: string) => void }) {
  const W = 1000, H = 150
  return (
    <div className="mt-6 relative">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
        <rect x={thr * W} y={0} width={W - thr * W} height={H - 20} fill="#eff4ff" opacity=".7" rx="6" />
        <line x1={thr * W} x2={thr * W} y1={0} y2={H - 20} stroke="#234bcc" strokeWidth="2" strokeDasharray="4 3" />
        <text x={thr * W + 8} y={14} fontSize="12" fill="#183899" fontWeight="700">alarm</text>
        {recs.map((r, i) => {
          const yj = 10 + ((i * 7919) % 97) / 97 * (H - 45)
          const isSel = r.id === sel
          return (
            <circle key={r.id} cx={r.rank * W} cy={r.y ? (H - 20) / 2 + (yj - (H - 45) / 2) * 0.5 : yj} r={isSel ? 7 : r.y ? 5 : 3}
              fill={r.y ? '#b3261e' : '#8493a2'} opacity={r.y ? 0.95 : 0.45} stroke={isSel ? '#102338' : 'none'} strokeWidth="2.5"
              style={{ cursor: 'pointer' }} onClick={() => onSel(r.id)} />
          )
        })}
        <text x={0} y={H - 4} fontSize="12" fill="#496073">lower risk</text>
        <text x={W} y={H - 4} fontSize="12" fill="#496073" textAnchor="end">higher risk</text>
      </svg>
    </div>
  )
}

function Detail({ r, data, flagged }: { r: CtuRecord; data: CtuData; flagged: boolean }) {
  return (
    <div className="space-y-5">
      <div className="card p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="eyebrow">Birth {r.id.replace('ctu_', '#')} · {r.split === 'test' ? 'test set' : 'scored in cross-validation'}</div>
            <div className="display text-3xl font-semibold mt-1">{r.y ? 'Baby had acidaemia' : 'No acidaemia'}</div>
            <div className="text-muted mt-1">Cord pH {fmt(r.ph, 2)} · Apgar at 5 min {fmt(r.apgar5, 0)} · {fmt(r.weeks, 0)} weeks</div>
          </div>
          <div className="text-right">
            <div className="eyebrow">Model risk percentile</div>
            <div className={`display text-5xl font-semibold tnum ${flagged ? 'text-pen' : ''}`}>{Math.round(r.rank * 100)}</div>
            <div className={`chip mt-1 ${flagged ? 'bg-pen text-white' : 'bg-hair text-ink-2'}`}>{flagged ? 'Alarm raised' : 'No alarm'}</div>
          </div>
        </div>
        <div className="mt-5 grid sm:grid-cols-3 gap-3">
          {data.models.map((m) => (
            <div key={m} className="rounded-xl bg-paper p-4">
              <div className="text-sm text-muted">{CTU_MODEL_LABEL[m]}</div>
              <div className="display text-2xl font-semibold tnum mt-1">{pct(r.p[m], 1)}</div>
              <div className="text-xs text-muted">estimated chance (recalibrated)</div>
            </div>
          ))}
        </div>
        <p className="text-sm text-muted mt-3">The final model averages the rank of these three models. {r.type && <>Recorded by {r.type}. </>}{r.quality && <>Signal quality: {r.quality}.</>}</p>
      </div>

      <div className="card p-6">
        <div className="flex flex-wrap items-center gap-3">
          <h3 className="display text-lg font-semibold">What the guideline (FIGO) rules say</h3>
          {r.figo && <span className={`chip ${FIGO_STYLE[r.figo]}`}>{r.figo}</span>}
        </div>
        {r.reasons && <p className="text-ink-2 mt-1 first-letter:uppercase">{r.reasons}.</p>}
        <div className="mt-4 grid sm:grid-cols-3 gap-x-6 gap-y-3">
          {Object.entries(data.features).map(([k, label]) => (
            <div key={k} className="border-t border-hair pt-2">
              <div className="text-xs text-muted">{label}</div>
              <div className="font-bold tnum text-lg">{fmt(r.f[k], 1)}</div>
            </div>
          ))}
        </div>
        <p className="text-xs text-muted mt-4">Measured automatically from the last 30 minutes of the recording by the FetalGuard signal pipeline.</p>
      </div>
      <Note tone="warn">Research demo. Scores come from past, anonymised data and must never guide the care of a real mother or baby.</Note>
    </div>
  )
}
