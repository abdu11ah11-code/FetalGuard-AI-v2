import { HashRouter, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { useEffect } from 'react'
import Home from './pages/Home'
import Try from './pages/Try'
import Read from './pages/Read'
import Delivery from './pages/Delivery'
import Results from './pages/Results'
import About from './pages/About'
import { HeartMark } from './components/ui'

const NAV = [
  { to: '/', label: 'Home' },
  { to: '/try', label: 'Try the model' },
  { to: '/read', label: 'Read a trace' },
  { to: '/delivery', label: 'Birth outcomes' },
  { to: '/results', label: 'Results' },
  { to: '/about', label: 'How it works' },
]

function ScrollTop() {
  const { pathname } = useLocation()
  useEffect(() => { window.scrollTo(0, 0) }, [pathname])
  return null
}

export default function App() {
  return (
    <HashRouter>
      <ScrollTop />
      <div className="bg-night text-white/90 text-[13px]">
        <div className="mx-auto max-w-6xl px-5 py-2 flex items-center gap-2">
          <span className="chip bg-pen text-white text-[11px] tracking-wider uppercase">Research demo</span>
          <span>Not a medical device. Do not use for diagnosis or any clinical decision.</span>
        </div>
      </div>
      <header className="sticky top-0 z-20 border-b border-rule bg-paper/90 backdrop-blur">
        <div className="mx-auto max-w-6xl px-5 h-16 flex items-center gap-6">
          <NavLink to="/" className="flex items-center gap-2.5 shrink-0">
            <HeartMark />
            <span className="display text-xl font-semibold">FetalGuard<span className="text-pen"> AI</span></span>
            <span className="chip bg-ink text-white text-[11px]">v2</span>
          </NavLink>
          <nav className="ml-auto flex gap-1 overflow-x-auto">
            {NAV.map((n) => (
              <NavLink key={n.to} to={n.to} end
                className={({ isActive }) => `px-3 py-1.5 rounded-full text-[15px] whitespace-nowrap transition-colors ${isActive ? 'bg-pen text-white' : 'text-ink-2 hover:bg-hair'}`}>
                {n.label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main className="min-h-[70vh]">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/try" element={<Try />} />
          <Route path="/read" element={<Read />} />
          <Route path="/delivery" element={<Delivery />} />
          <Route path="/results" element={<Results />} />
          <Route path="/about" element={<About />} />
          <Route path="*" element={<Home />} />
        </Routes>
      </main>
      <footer className="mt-24 border-t border-rule">
        <div className="mx-auto max-w-6xl px-5 py-10 grid gap-6 md:grid-cols-3 text-sm text-muted">
          <div>
            <div className="flex items-center gap-2 text-ink"><HeartMark size={22} /><span className="display font-semibold text-lg">FetalGuard AI v2</span></div>
            <p className="mt-2">A student research project on reading fetal heart-rate recordings (CTG) with machine learning.</p>
          </div>
          <div>
            <div className="eyebrow mb-2">Data</div>
            <p>UCI Cardiotocography, JNU-CTG and CTU-UHB (PhysioNet). All public, anonymised research datasets.</p>
          </div>
          <div>
            <div className="eyebrow mb-2">Important</div>
            <p>Results describe how models behave on past research data. They are not medical advice and have not been tested in a hospital.</p>
          </div>
        </div>
      </footer>
    </HashRouter>
  )
}
