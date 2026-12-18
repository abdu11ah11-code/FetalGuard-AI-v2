import { Link } from 'react-router-dom'
import { api } from '../api'
import PaperScene from '../components/PaperScene'
import { CLASSES, MODELS, pct, useApi } from '../lib'
import './landing.css'

const source = 'https://github.com/abdu11ah11-code/FetalGuard-AI'
const picker = '/assess?mode=sample'

async function readExample() {
  // Only use a public holdout record. Never expose a workspace ID or notes on Home.
  const { items } = await api.samples(undefined, 1)
  if (!items.length) return null
  const sample = await api.sample(items[0].record_id)
  return api.predict({ ...sample, source: 'sample', save: false })
}

function Walkthrough() {
  const { data, loading } = useApi(readExample)
  const explanation = data?.explanation
  if (!data || !explanation) return <p aria-live="polite">{loading ? 'Loading a held-out example…' :
    <><Link to={picker}>Choose a sample</Link> to explore its measurements, class probabilities and explanation.</>}</p>
  const label = explanation.explained_class
  const drivers = [...explanation.contributions].sort((a, b) =>
    Math.abs(b.shap[label]) - Math.abs(a.shap[label])).slice(0, 3)
  return <>
    <p>Held-out example {data.record_id} · {data.model_name}. This record is separate from the simulated trace above.</p>
    <div className="mt-6 grid gap-6 md:grid-cols-3">
      <div>
        <h3>01 &nbsp; Measurements</h3>
        <details>
          <summary className="cursor-pointer text-teal-700">Show all {Object.keys(data.features).length} inputs</summary>
          {Object.entries(data.features).map(([key, value]) =>
            <div className="fg-row" key={key}><span>{key}</span>{value}</div>)}
        </details>
      </div>
      <div>
        <h3>02 &nbsp; Class probabilities</h3>
        {CLASSES.map(name => <div key={name} className={name === data.predicted_class ? 'fg-row font-bold' : 'fg-row'}>
          <span>{name}</span>{pct(data.probabilities[name], 1)}
        </div>)}
      </div>
      <div>
        <h3>03 &nbsp; What influenced {label}?</h3>
        {drivers.map(({ feature, shap }) => <div className="fg-row" key={feature}>
          <span>{feature}</span>{shap[label] > 0 ? '+' : ''}{shap[label].toFixed(3)}
        </div>)}
        <p className="mt-3 text-sm text-muted">SHAP values in {explanation.space}. Positive values raise the model score for {label}. Negative values lower it.</p>
      </div>
    </div>
  </>
}

function SampleLink() {
  return <Link className="fg-action bg-teal-600 text-white hover:bg-teal-700" to={picker}>Explore a sample →</Link>
}

export default function Landing() {
  const { data: report, loading } = useApi(api.models)
  return <div className="fg-home bg-page font-sans text-ink">
    <a className="sr-only focus:not-sr-only focus:bg-paper" href="#main">Skip to content</a>
    <header className="flex items-center justify-between gap-2 border-b border-rule py-4">
      <span className="flex items-center gap-2 text-lg font-bold tracking-tight sm:text-xl">
        <svg width="32" height="32" viewBox="0 0 32 32" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinejoin="round" className="text-teal-600" aria-hidden="true">
          <rect width="32" height="32" rx="10" fill="currentColor" stroke="none" />
          <path d="M4 12l4-1 3 2 4-5 3 4 4-2 3 2h3M4 23h5c6 0 5-6 10-6s4 6 9 6" stroke="white" strokeWidth="2" />
        </svg>FetalGuard AI
      </span>
      <nav className="ml-auto mr-6 hidden gap-8 md:flex" aria-label="Landing page">
        <a href="#how">How it works</a><a href="#evidence">Evidence</a><a href={source}>Source</a>
      </nav>
      <Link className="fg-action border border-rule bg-paper hover:border-teal-600" to="/overview">Open workspace</Link>
    </header>
    <main id="main">
      <section className="fg-hero">
        <div>
          <p className="mb-5 text-sm font-bold tracking-widest text-teal-700 uppercase">CTG classification research</p>
          <h1>How a CTG record becomes a <em className="text-teal-600">prediction</em></h1>
          <p className="mt-5 max-w-md text-lg text-muted">Explore how four models use 21 measurements to classify a record as Normal, Suspect or Pathological. See which measurements influenced the result.</p>
          <div className="my-6 flex flex-wrap items-center gap-x-5 gap-y-3">
            <SampleLink /><Link to="/lab">View model evidence</Link>
          </div>
          <p className="max-w-md border-l-2 border-rule pl-3 text-sm text-muted"><strong>Research prototype only.</strong> Predictions describe agreement with expert labels. Do not use for diagnosis.</p>
        </div>
        <div className="min-w-0"><PaperScene /></div>
      </section>
      <section id="how" className="border-t border-rule py-10">
        <h2>How it works</h2>
        <Walkthrough />
      </section>
      <section id="evidence" className="grid gap-8 border-y border-rule py-10 md:grid-cols-2">
        <div>
          <h2>Model evidence</h2>
          {report && <p className="mb-3">Cross-validation selected {report.best_model}. The final comparison uses {report.split.holdout.toLocaleString()} held-out records.</p>}
          <p className="mb-4 text-muted">Macro F1 gives each class equal weight. Agreement on this dataset cannot establish performance in clinical practice.</p>
          <Link to="/lab">View full evaluation</Link>
        </div>
        {report ? <div>
          <h3>Holdout macro F1 · 0 to 1</h3>
          {MODELS.map(model => {
            const score = report.holdout[model]?.macro_f1
            return <div key={model} className="fg-row">
              <span className="w-2/5">{model}</span>
              <div className="h-2 flex-1 bg-rule" aria-hidden="true">
                <div className="h-full bg-teal-600" style={{ width: ((score ?? 0) * 100) + '%' }} />
              </div>
              {score?.toFixed(3) ?? 'N/A'}
            </div>
          })}
        </div> : <p role="status">{loading ? 'Loading scores…' : 'Evaluation scores are unavailable.'}</p>}
      </section>
      <div className="flex flex-wrap items-center justify-between gap-4 py-10">
        <strong className="text-xl">Try a record from the dataset</strong><SampleLink />
      </div>
    </main>
    <footer className="flex flex-wrap gap-x-6 gap-y-3 border-t border-rule py-6 text-sm text-muted">
      <a href="https://archive.ics.uci.edu/dataset/193/cardiotocography">UCI Cardiotocography dataset</a>
      <a href={source}>Source code</a><Link to="/lab">Methodology</Link>
      <span className="md:ml-auto">For research only. Do not use for diagnosis.</span>
    </footer>
  </div>
}
