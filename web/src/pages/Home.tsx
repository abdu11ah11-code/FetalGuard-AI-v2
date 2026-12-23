import { Link } from 'react-router-dom'
import { Trace } from '../components/Trace'
import PaperScene from '../components/PaperScene'
import { Page } from '../components/ui'
import { type Results, useData, pct } from '../data'

export default function Home() {
  const { data: R } = useData<Results>('results_raw')
  const uci = R?.uci.models.LightGBM.test
  const jnuKey = R ? Object.keys(R.jnu.models).find((k) => k.startsWith('Ensemble: mean')) : undefined
  const jnu = R && jnuKey ? R.jnu.models[jnuKey].test : undefined
  const ctuKey = R ? Object.keys(R.ctu.models).find((k) => k.startsWith('Ensemble: mean')) : undefined
  const ctu = R && ctuKey ? R.ctu.models[ctuKey] : undefined

  const studies = [
    {
      n: '01', tag: 'UCI Cardiotocography', q: 'Does this CTG look Normal, Suspect or Pathological?',
      size: '2,126 records, 3 classes', model: 'LightGBM (gradient-boosted trees)',
      big: uci ? pct(uci.balanced_accuracy[0], 1) : '…', bigLabel: 'balanced accuracy on unseen records',
      extra: uci ? `Caught ${Math.round(uci.recall_pathological[0] * 35)} of 35 pathological records` : '', to: '/try', cta: 'Try it yourself',
    },
    {
      n: '02', tag: 'JNU-CTG', q: 'Would an expert call this raw heart-rate trace abnormal?',
      size: '20,769 recordings', model: 'Ensemble of 3 deep networks (CNNs)',
      big: jnu ? jnu.roc_auc[0].toFixed(2) : '…', bigLabel: 'ROC-AUC (1.0 = perfect, 0.5 = guessing)',
      extra: 'Reading the raw signal beats hand-made features (0.87)', to: '/results', cta: 'See results',
    },
    {
      n: '03', tag: 'CTU-UHB (PhysioNet)', q: 'Can the trace in labour warn of low oxygen at birth?',
      size: '552 births, 40 with acidaemia', model: 'Ensemble: self-supervised CNN + Transformer + XGBoost',
      big: ctu ? ctu.pooled_auc[0].toFixed(2) : '…', bigLabel: 'ROC-AUC on real birth outcomes',
      extra: 'Partly a shortcut: about 0.68 to 0.79 once Caesareans are compared only with Caesareans', to: '/read', cta: 'Read a real trace',
    },
  ]

  return (
    <>
      <section className="relative overflow-hidden">
        <Page>
          <div className="grid lg:grid-cols-[5fr_7fr] gap-10 items-center pt-12 pb-16">
            <div className="fade-up">
              <div className="eyebrow text-pen">Machine learning · Cardiotocography · Version 2</div>
              <h1 className="display text-5xl md:text-7xl font-medium leading-[1.02] tracking-[-0.04em] mt-4">
                Reading a baby's heartbeat, <em className="text-pen">carefully.</em>
              </h1>
              <p className="mt-6 text-lg text-ink-2 max-w-xl">
                During pregnancy and labour, doctors watch a strip of the baby's heart rate called a CTG.
                FetalGuard AI tests how well machine-learning models can read those strips, using three public research datasets.
              </p>
              <div className="mt-8 flex flex-wrap gap-3">
                <Link to="/try" className="btn btn-primary">Try the model →</Link>
                <Link to="/read" className="btn btn-ghost">Read a real trace</Link>
              </div>
              <p className="mt-6 text-sm text-muted max-w-md">A university research demo. It is not a medical device and must not be used to make decisions about anyone's care.</p>
            </div>
            <div className="fade-up min-w-0" style={{ animationDelay: '.15s' }}>
              <PaperScene />
            </div>
          </div>
        </Page>
      </section>

      <section className="bg-card border-y border-rule">
        <Page>
          <div className="py-16">
            <div className="eyebrow">Three questions</div>
            <h2 className="display text-3xl md:text-4xl font-semibold mt-2 max-w-2xl">From "how does it look?" to "how was the baby at birth?"</h2>
            <div className="mt-10 grid md:grid-cols-3 gap-5">
              {studies.map((s) => (
                <div key={s.n} className="card p-6 flex flex-col bg-paper/60 hover:border-ink transition-colors">
                  <div className="flex items-center justify-between">
                    <span className="display text-2xl text-pen font-semibold">{s.n}</span>
                    <span className="text-xs font-bold text-muted">{s.tag}</span>
                  </div>
                  <h3 className="display text-xl font-semibold mt-4 leading-snug">{s.q}</h3>
                  <div className="mt-5 pt-5 border-t border-rule">
                    <div className="display text-5xl font-semibold tnum">{s.big}</div>
                    <div className="text-sm text-muted mt-1">{s.bigLabel}</div>
                  </div>
                  <ul className="mt-5 text-sm space-y-1.5 text-ink-2 flex-1">
                    <li><b>Data:</b> {s.size}</li>
                    <li><b>Best model:</b> {s.model}</li>
                    <li>{s.extra}</li>
                  </ul>
                  <Link to={s.to} className="mt-6 font-bold text-pen hover:text-pen-dark">{s.cta} →</Link>
                </div>
              ))}
            </div>
          </div>
        </Page>
      </section>

      <Page>
        <section className="py-16 grid lg:grid-cols-[1fr_1.2fr] gap-12">
          <div>
            <div className="eyebrow">What's new in v2</div>
            <h2 className="display text-3xl font-semibold mt-2">Bigger data, fairer tests, honest numbers.</h2>
            <p className="mt-4 text-ink-2">Version 1 scored 96.5% on one small dataset. Version 2 found that some of that score came from pieces of the same recording landing in both training and test data. With that leak fixed, the score is lower and fairer. Version 2 then tested its own best result the same way, and found that part of it came from recognising Caesarean births.</p>
          </div>
          <div className="grid sm:grid-cols-2 gap-4">
            {[
              ['3 datasets', 'instead of 1, including real birth outcomes'],
              ['13 models', 'from simple regression to Transformers and self-supervised CNNs'],
              ['No leakage', 'every recording sits entirely in training or entirely in testing'],
              ['Confidence ranges', 'every score comes with a 95% range, not just one number'],
            ].map(([a, b]) => (
              <div key={a} className="card p-5">
                <div className="display text-2xl font-semibold">{a}</div>
                <div className="text-ink-2 mt-1">{b}</div>
              </div>
            ))}
          </div>
        </section>

        <section className="rounded-3xl bg-night text-white p-8 md:p-12 grid md:grid-cols-[1.4fr_1fr] gap-8 items-center">
          <div>
            <div className="eyebrow !text-white/60">Before you explore</div>
            <h2 className="display text-3xl font-semibold mt-2">This is research, not medicine.</h2>
            <p className="mt-4 text-white/80">The models learned from anonymised recordings collected years ago. They have not been checked in a hospital, and even the best one misses some babies who were unwell and raises false alarms for many who were fine.</p>
          </div>
          <Trace kind="concerning" height={170} labels={false} animate={false} />
        </section>
      </Page>
    </>
  )
}
