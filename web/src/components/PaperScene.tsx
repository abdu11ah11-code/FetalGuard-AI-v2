import { useEffect, useRef, useState } from 'react'
import { buildTrace } from './paperTrace'
import './PaperScene.css'

const trace = buildTrace()
const features = [
  ['Baseline', 'The underlying heart rate between temporary rises and falls.', 275, 116, 240, 22],
  ['Accelerations', 'Temporary rises above the baseline heart rate.', 145, 42, 92, 100],
  ['Variability', 'Small fluctuations around the underlying heart rate.', 720, 94, 190, 60],
  ['Contractions', 'The lower peaks show uterine activity rising and falling during contractions.', 730, 275, 220, 84],
] as const

export default function PaperScene() {
  const stage = useRef<HTMLDivElement>(null)
  const [active, select] = useState(0)
  const [name, detail, x, y, width, height] = features[active]
  useEffect(() => {
    const root = stage.current!
    const motion = matchMedia('(prefers-reduced-motion: reduce)')
    const connection = (navigator as Navigator & { connection?: EventTarget & { saveData?: boolean } }).connection
    let stop: (() => void) | undefined
    let frame = 0
    let version = 0
    function reset() {
      const id = ++version
      cancelAnimationFrame(frame)
      stop?.()
      stop = undefined
      if (motion.matches || connection?.saveData || !window.WebGL2RenderingContext) return
      frame = requestAnimationFrame(() => {
        frame = requestAnimationFrame(async () => {
          try {
            const { mountPaper } = await import('./paperRenderer')
            if (id === version) stop = mountPaper(root)
          } catch {
            root.classList.remove('paper-live')
          }
        })
      })
    }
    reset()
    motion.addEventListener('change', reset)
    connection?.addEventListener('change', reset)
    return () => {
      version++
      cancelAnimationFrame(frame)
      motion.removeEventListener('change', reset)
      connection?.removeEventListener('change', reset)
      stop?.()
    }
  }, [])
  return <figure className="fg-paper text-ink">
    <div className="paper-stage" ref={stage}>
      <svg xmlns="http://www.w3.org/2000/svg" width="2560" height="960" viewBox="0 0 1280 480" role="img"
        aria-label="Ten simulated minutes. Fetal heart rate fluctuates near 138 beats per minute with three rises. Uterine activity has two peaks.">
        <rect width="1280" height="480" fill="#fffefa"/>
        <g transform="translate(60 56)" fontFamily="Arial, sans-serif" fontSize="24" fill="#314b63">
          <text y="-16">FHR · bpm</text><text y="271">UA</text>
          {[0, 280].map((top, channel) => {
            const h = channel ? 90 : 240
            const rows = channel ? 10 : 20
            return <g key={top} transform={`translate(0 ${top})`}>
              {Array.from({length:51}, (_, i) => <path key={i} d={`M${24*i} 0v${h}`} stroke={i%5 ? '#dce5ec' : '#aabdcf'} strokeWidth={i%5 ? 1.4 : 2}/>)}
              {Array.from({length:rows+1}, (_, i) => <path key={i} d={`M0 ${i*h/rows}h1200`} stroke={i%5 ? '#dce5ec' : '#aabdcf'} strokeWidth={i%5 ? 1.4 : 2}/>)}
              <text x="-8" y="12" textAnchor="end">{channel ? 100 : 180}</text>
              <text x="-8" y={h} textAnchor="end">{channel ? 0 : 100}</text>
              <path d={channel ? trace.uc : trace.fhr} fill="none" stroke={channel ? '#234bcc' : '#102338'} strokeWidth="4" strokeLinejoin="round"/>
            </g>
          })}
          {Array.from({length:11}, (_, i) => <text key={i} x={120*i} y="404" textAnchor="middle">{i}</text>)}
          <text x="1200" y="-16" textAnchor="end">10 min</text>
          <rect x={x} y={y} width={width} height={height} fill="#234bcc" fillOpacity=".14" stroke="#234bcc" strokeWidth="3" rx="6"/>
        </g>
      </svg>
      <canvas aria-hidden="true"/>
    </div>
    <div className="paper-options" role="group" aria-label="Trace features">
      {features.map(([label], i) => <button key={label} type="button" aria-pressed={active===i}
        className={active===i ? 'bg-teal-600 text-white' : 'bg-white text-ink'}
        onClick={() => select(i)}>{label}</button>)}
    </div>
    <p aria-live="polite"><strong>{name}. </strong>{detail}</p>
    <figcaption>Simulated CTG trace for illustration. The classifier uses extracted measurements.</figcaption>
  </figure>
}
