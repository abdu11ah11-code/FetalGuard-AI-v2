import { useState } from 'react'
import { Loading, Note, Page, PageHead } from '../components/ui'
import { type Results as R, fmt, pct, shortName, useData } from '../data'

type Row = { name: string; v: number; lo?: number; hi?: number; final?: boolean; group: 'classic' | 'deep' | 'ensemble' }

const DEEP = ['CNN1D', 'CNN-LSTM', 'Transformer', 'MultimodalCNN', 'ssl-linear-probe', 'ssl-fine-tune']
const NICE: Record<string, string> = {
  LogReg: 'Logistic regression', SVM: 'Support vector machine', RandomForest: 'Random forest', XGBoost: 'XGBoost', LightGBM: 'LightGBM',
  CNN1D: '1-D CNN', 'CNN-LSTM': 'CNN + LSTM', Transformer: 'Transformer', MultimodalCNN: 'Multimodal CNN',
  'ssl-linear-probe': 'Self-supervised CNN (probe)', 'ssl-fine-tune': 'Self-supervised CNN (fine-tuned)',
  'Top-3 ensemble': 'Top-3 ensemble', 'Stacked ensemble': 'Stacked ensemble',
}
const group = (k: string): Row['group'] => (k.startsWith('Ensemble') ? 'ensemble' : DEEP.includes(k) ? 'deep' : 'classic')
const GROUP_COLOR = { classic: '#8493a2', deep: '#4068e4', ensemble: '#142e79' }

export default function Results() {
  const { data, error } = useData<R>('results_raw')
  const [tab, setTab] = useState<'uci' | 'jnu' | 'ctu'>('uci')
  if (!data) return <Loading error={error} />

  const rows: Row[] = tab === 'ctu'
    ? Object.entries(data.ctu.models).map(([k, m]) => ({ name: NICE[shortName(k)] ?? k, v: m.pooled_auc[0], lo: m.pooled_auc[1], hi: m.pooled_auc[2], group: group(k), final: k.startsWith('Ensemble: mean') }))
    : Object.entries(data[tab].models).map(([k, m]) => {
        const t = m.test[tab === 'uci' ? 'balanced_accuracy' : 'roc_auc']
        return { name: NICE[shortName(k)] ?? k, v: t[0], lo: t[1], hi: t[2], group: group(k), final: tab === 'uci' ? k === 'LightGBM' : k.startsWith('Ensemble: mean') }
      })
  rows.sort((a, b) => b.v - a.v)

  const TABS = [
    { k: 'uci', l: 'UCI · 3 classes', metric: 'Balanced accuracy', domain: [0.6, 1] as [number, number], scale: (v: number) => pct(v, 1) },
    { k: 'jnu', l: 'JNU-CTG · expert reading', metric: 'ROC-AUC', domain: [0.8, 0.95] as [number, number], scale: (v: number) => v.toFixed(3) },
    { k: 'ctu', l: 'CTU-UHB · birth outcome', metric: 'ROC-AUC (all 552 births)', domain: [0.5, 0.95] as [number, number], scale: (v: number) => v.toFixed(3) },
  ] as const
  const T = TABS.find((t) => t.k === tab)!
  const uci = data.uci.models.LightGBM.test

  return (
    <Page>
      <PageHead eyebrow="Results" title="How well did each model do?">
        Every score below comes from data the model did not learn from. The thin line around each dot is the 95% range: if two ranges overlap a lot, the models are not really different.
      </PageHead>

      <div className="flex flex-wrap gap-2">
        {TABS.map((t) => (
          <button key={t.k} onClick={() => setTab(t.k)} className={`px-4 py-2 rounded-full font-bold border ${tab === t.k ? 'bg-ink text-white border-ink' : 'border-rule bg-white hover:border-ink'}`}>{t.l}</button>
        ))}
      </div>

      <div className="mt-6 grid lg:grid-cols-[1.5fr_1fr] gap-6 items-start">
        <div className="card p-6">
          <div className="flex items-baseline justify-between">
            <h2 className="display text-2xl font-semibold">{T.metric}</h2>
            <div className="flex gap-4 text-xs text-muted">
              {(['classic', 'deep', 'ensemble'] as const).filter((g) => rows.some((r) => r.group === g)).map((g) => (
                <span key={g} className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full" style={{ background: GROUP_COLOR[g] }} />{g === 'classic' ? 'Classic ML' : g === 'deep' ? 'Deep learning' : 'Ensemble'}</span>
              ))}
            </div>
          </div>
          <Forest rows={rows} domain={T.domain} fmt={T.scale} />
        </div>
        <div className="space-y-4">
          {tab === 'uci' && <>
            <Card title="Final model: LightGBM">
              Balanced accuracy {pct(uci.balanced_accuracy[0], 1)} and accuracy {pct(uci.accuracy[0], 1)} on 425 test records. It found {pct(uci.recall_pathological[0], 0)} of pathological records (32 of 35) and {pct(uci.recall_suspect[0], 0)} of suspect ones.
            </Card>
            <Card title="Why lower than v1's 96.5%?">v1 split the data row by row, so short pieces of the same exam could be in both training and test. v2 keeps each exam on one side. The score dropped, but it is now a fair test.</Card>
            <Card title="Ensembles didn't help here">Combining the top 3 models scored slightly lower ({pct(0.932, 1)}), within noise. The simpler single model was kept.</Card>
          </>}
          {tab === 'jnu' && <>
            <Card title="Final model: ensemble of 3 CNNs">ROC-AUC {fmt(0.901, 3)} on 4,154 test recordings. Networks that read the raw heart-rate signal beat every model that used hand-made measurements (best 0.870).</Card>
            <Card title="What the label means">JNU-CTG labels are an expert's reading of the trace, not what happened to the baby. So this model learns to agree with experts.</Card>
          </>}
          {tab === 'ctu' && <>
            <Card title="Final model: top-3 ensemble">Averages a self-supervised CNN, a Transformer and XGBoost. ROC-AUC 0.829 (0.76 to 0.90). When its members are chosen without the births being scored it reaches 0.799 (0.72 to 0.88), and its lead over XGBoost is no longer significant (p = 0.18).</Card>
            <Card title="Part of the score is a shortcut">Before a Caesarean the monitor often comes off early, and Caesareans hold 15 of the 40 sick babies among 46 births. The models pick up the missing signal. Compared only within the same route of delivery, this ensemble scores 0.76. Retrained without the missing stretch, models score 0.68 to 0.72.</Card>
            <Card title="Self-supervised pre-training helped">A CNN first taught itself on 20,000 unlabelled JNU-CTG traces, then learned the outcome task. It was the best single model (0.81) and kept most of its score within the same route of delivery (0.79).</Card>
            <Note tone="warn">Only 40 babies had acidaemia, so the ranges are wide and most differences between models could be chance.</Note>
          </>}
        </div>
      </div>

      <h2 className="display text-3xl font-semibold mt-16">From the research report</h2>
      <p className="text-ink-2 mt-2">Charts generated by the analysis code in the repository.</p>
      <div className="mt-6 grid md:grid-cols-2 gap-6">
        {[
          ['shortcut', 'CTU-UHB: how much of each score survives when only births with the same route of delivery are compared'],
          ['conformal', 'How often each model can give one confident answer at a chosen reliability'],
          ['final_comparison', 'Final comparison of all models on the three datasets'],
          ['results_uci_confusion', 'UCI: where the final model is right and wrong'],
          ['step4_transfer', 'Transfer learning: pre-training on JNU-CTG, then CTU-UHB'],
          ['step5_fhrma_example', 'Our signal detector compared with expert annotations (FHRMA)'],
          ['recalibration', 'Recalibration: making risk percentages honest'],
          ['step2_imbalance', 'Handling rare classes: class weights, SMOTE and focal loss'],
        ].map(([f, cap]) => (
          <figure key={f} className="card p-3">
            <img src={`${import.meta.env.BASE_URL}figures/${f}.png`} alt={cap} loading="lazy" className="w-full rounded-lg" />
            <figcaption className="text-sm text-muted px-2 pt-2 pb-1">{cap}</figcaption>
          </figure>
        ))}
      </div>
    </Page>
  )
}

function Card({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="card p-5">
      <h3 className="display text-lg font-semibold">{title}</h3>
      <p className="text-ink-2 mt-1.5 text-[15px]">{children}</p>
    </div>
  )
}

function Forest({ rows, domain, fmt }: { rows: Row[]; domain: [number, number]; fmt: (v: number) => string }) {
  const x = (v: number) => `${((Math.min(Math.max(v, domain[0]), domain[1]) - domain[0]) / (domain[1] - domain[0])) * 100}%`
  const ticks = Array.from({ length: 6 }, (_, i) => domain[0] + ((domain[1] - domain[0]) * i) / 5)
  return (
    <div className="mt-5">
      {rows.map((r) => (
        <div key={r.name} className={`grid grid-cols-[minmax(120px,190px)_1fr_64px] items-center gap-3 py-1.5 rounded-lg ${r.final ? 'bg-pen-soft -mx-2 px-2' : ''}`}>
          <span className={`text-sm truncate ${r.final ? 'font-bold' : ''}`} title={r.name}>{r.name}{r.final && <span className="text-pen"> ★</span>}</span>
          <div className="relative h-5">
            {ticks.map((t) => <div key={t} className="absolute top-0 bottom-0 w-px bg-hair" style={{ left: x(t) }} />)}
            {r.lo != null && <div className="absolute top-1/2 h-[3px] -translate-y-1/2 rounded-full opacity-40" style={{ left: x(r.lo), width: `calc(${x(r.hi!)} - ${x(r.lo)})`, background: GROUP_COLOR[r.group] }} />}
            <div className="absolute top-1/2 w-3.5 h-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white" style={{ left: x(r.v), background: GROUP_COLOR[r.group] }} />
          </div>
          <span className="tnum text-sm text-right font-bold">{fmt(r.v)}</span>
        </div>
      ))}
      <div className="grid grid-cols-[minmax(120px,190px)_1fr_64px] gap-3 mt-1">
        <span />
        <div className="relative h-4 text-[11px] text-muted">
          {ticks.map((t) => <span key={t} className="absolute -translate-x-1/2 tnum" style={{ left: x(t) }}>{fmt(t)}</span>)}
        </div>
      </div>
      <p className="text-xs text-muted mt-3">★ final model chosen for this question</p>
    </div>
  )
}
