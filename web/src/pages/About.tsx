import { Page, PageHead } from '../components/ui'

const REPO = 'https://github.com/abdu11ah11-code/FetalGuard-AI-v2'

const STEPS = [
  ['Record', 'A CTG machine records the baby\'s heart rate and the mother\'s contractions, 4 times a second.'],
  ['Clean', 'Gaps, noise and moments where the machine picked up the mother\'s pulse are found and removed. Each recording gets a quality grade.'],
  ['Measure', 'The pipeline finds the baseline, accelerations, decelerations, contractions and variability, following the FIGO guideline.'],
  ['Learn', 'Classic models learn from the measurements. Deep networks read the raw signal directly. Some do both.'],
  ['Test fairly', 'Every recording (and every exam) stays entirely in training or entirely in testing. Scores come with 95% ranges.'],
]

const DATA = [
  ['UCI Cardiotocography', '2,126 records', 'Summary measurements of each CTG, labelled Normal, Suspect or Pathological by three obstetricians.'],
  ['JNU-CTG', '20,769 recordings', 'Raw heart-rate traces from China, labelled Normal or Abnormal by experts. Large enough for deep learning.'],
  ['CTU-UHB (PhysioNet)', '552 births', 'Raw traces from the last 90 minutes of labour, with the baby\'s umbilical cord pH at birth: a real outcome.'],
]

const LIMITS = [
  'The models learned from past, anonymised research data from a few hospitals. They may not work the same elsewhere.',
  'Only 40 babies in CTU-UHB had acidaemia, so the birth-outcome results have wide uncertainty.',
  'Part of the birth-outcome score comes from recognising recordings that ended in a Caesarean, not from the baby\'s heart rate.',
  'UCI and JNU-CTG labels are expert opinions about the trace, which experts themselves often disagree on.',
  'Nothing here has been tested in a clinical trial or approved by any regulator.',
]

export default function About() {
  return (
    <Page>
      <PageHead eyebrow="How it works" title="From a heartbeat strip to a model's reading">
        FetalGuard AI v2 is a university machine-learning project. Here is what happens behind the demo, in plain words.
      </PageHead>

      <ol className="grid md:grid-cols-5 gap-4">
        {STEPS.map(([t, d], i) => (
          <li key={t} className="card p-5 fade-up" style={{ animationDelay: `${i * 0.06}s` }}>
            <div className="display text-3xl text-pen font-semibold">{i + 1}</div>
            <div className="font-bold mt-2">{t}</div>
            <p className="text-sm text-ink-2 mt-1">{d}</p>
          </li>
        ))}
      </ol>

      <h2 className="display text-3xl font-semibold mt-16">Three public datasets</h2>
      <div className="mt-6 grid md:grid-cols-3 gap-5">
        {DATA.map(([n, s, d]) => (
          <div key={n} className="card p-6">
            <div className="eyebrow">{s}</div>
            <div className="display text-xl font-semibold mt-1">{n}</div>
            <p className="text-ink-2 mt-2 text-[15px]">{d}</p>
          </div>
        ))}
      </div>

      <div className="mt-16 grid lg:grid-cols-2 gap-6">
        <div className="card p-7">
          <h2 className="display text-2xl font-semibold">Limits, stated plainly</h2>
          <ul className="mt-4 space-y-3">
            {LIMITS.map((l) => <li key={l} className="flex gap-3 text-ink-2"><span className="text-pen font-bold">•</span>{l}</li>)}
          </ul>
        </div>
        <div className="card p-7 bg-night text-white border-night">
          <h2 className="display text-2xl font-semibold">About this demo</h2>
          <p className="mt-3 text-white/80">The "Try the model" page runs the real UCI LightGBM model inside your browser. It gives exactly the same answers as the Python version used in the report. "Read a trace" runs the whole signal pipeline in the browser too, checked against the Python version on all 552 recordings. The birth-outcome page shows the saved scores of the final CTU-UHB models. Nothing you type is sent anywhere.</p>
          <a href={REPO} target="_blank" rel="noreferrer" className="btn mt-6 bg-white text-ink hover:bg-pen-soft">Code and full report on GitHub →</a>
        </div>
      </div>
    </Page>
  )
}
