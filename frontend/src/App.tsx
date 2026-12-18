import {
  Activity, BarChart3, ClipboardPlus, FileClock, FlaskConical, LayoutDashboard, Menu, ListFilter, X,
} from 'lucide-react'
import { lazy, Suspense, useEffect, useRef } from 'react'
import { BrowserRouter, Link, matchPath, MemoryRouter, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { api, IS_STATIC } from './api'
import { ErrorNote, Loading } from './components/ui'
import { useApi } from './lib'
import { MetaContext } from './meta'
import type { Meta } from './types'

const Landing = lazy(() => import('./pages/Landing'))
const groups = [
  { name: 'Work', links: [
    { to: '/overview', label: 'Overview', icon: LayoutDashboard, Page: lazy(() => import('./pages/Overview')) },
    { to: '/assess', label: 'New assessment', icon: ClipboardPlus, Page: lazy(() => import('./pages/NewAssessment')) },
    { to: '/results', label: 'Results', icon: BarChart3, Page: lazy(() => import('./pages/Results')) },
    { to: '/history', label: 'History', icon: FileClock, Page: lazy(() => import('./pages/History')) },
  ] },
  { name: 'Research', links: [
    { to: '/analytics', label: 'CTG analytics', icon: Activity, Page: lazy(() => import('./pages/Analytics')) },
    { to: '/lab', label: 'ML laboratory', icon: FlaskConical, Page: lazy(() => import('./pages/Lab')) },
    { to: '/explain', label: 'Explainability', icon: ListFilter, Page: lazy(() => import('./pages/Explain')) },
  ] },
]
const pages = groups.flatMap(group => group.links).map(page => ({
  ...page, path: page.to === '/results' ? '/results/:id?' : page.to,
}))

function Logo() {
  return (
    <Link to="/" className="flex min-h-11 items-center gap-2 font-bold tracking-tight" aria-label="FetalGuard AI home">
      <svg width="32" height="32" viewBox="0 0 32 32" className="shrink-0 text-teal-600" aria-hidden>
        <rect width="32" height="32" rx="10" fill="currentColor" />
        <path d="M4 12l4-1 3 2 4-5 3 4 4-2 3 2h3M4 23h5c6 0 5-6 10-6s4 6 9 6" fill="none" stroke="white" strokeWidth="2" />
      </svg>
      FetalGuard AI
    </Link>
  )
}

function Sidebar({ meta, error }: { meta: Meta | null; error: string | null }) {
  return (
    <div className="flex min-h-full flex-col gap-7 p-5">
      <Logo />
      <nav aria-label="Main" className="space-y-7">
        {groups.map(({ name, links }) => (
          <section key={name} aria-label={name}>
            <h2 className="mb-2 px-3 text-xs font-bold uppercase tracking-widest text-muted">{name}</h2>
            <ul className="space-y-1">
              {links.map(({ to, label, icon: Icon }) => (
                <li key={to}>
                  <NavLink to={to} className={({ isActive }) =>
                    `flex min-h-11 items-center gap-3 rounded-[10px] px-3 py-2 ${to === '/assess'
                      ? 'bg-teal-600 font-bold text-white hover:bg-teal-700'
                      : isActive ? 'bg-teal-50 font-bold text-teal-800' : 'hover:bg-hair'}`}>
                    {({ isActive }) => <>
                      <Icon size={18} aria-hidden />
                      <span>{label}
                        {to === '/results' && <span className="block text-xs font-normal">Latest saved assessment</span>}
                      </span>
                      {isActive && <span aria-hidden className="ml-auto h-4 border-r-4 border-double border-current" />}
                    </>}
                  </NavLink>
                </li>
              ))}
            </ul>
          </section>
        ))}
      </nav>
      <div className="mt-auto space-y-2 border-t border-rule pt-4 text-sm text-muted">
        <strong className="text-ink">{IS_STATIC ? 'Static preview' : error ? 'API unavailable' : meta ? 'Live API connected' : 'Connecting to API…'}</strong>
        {IS_STATIC && <p>Predictions are precomputed for held-out samples.</p>}
        {meta && <>
          <p>{meta.model} · Trained {new Date(meta.trained_at).toLocaleDateString()}</p>
          <p>{meta.disclaimer}</p>
        </>}
      </div>
    </div>
  )
}

function Shell() {
  const { data: meta, error, reload } = useApi(api.meta)
  const { pathname, key } = useLocation()
  const drawer = useRef<HTMLDialogElement>(null)
  const main = useRef<HTMLElement>(null)
  const title = pages.find(page => matchPath(page.path, pathname))?.label

  useEffect(() => {
    document.title = (title ?? 'Page not found') + ' | FetalGuard AI'
    drawer.current?.close()
    main.current?.focus({ preventScroll: true })
    window.scrollTo(0, 0)
  }, [pathname, title])

  useEffect(() => {
    drawer.current?.close()
  }, [key])

  useEffect(() => {
    const desktop = window.matchMedia('(min-width: 64rem)')
    const close = () => { if (desktop.matches) drawer.current?.close() }
    desktop.addEventListener('change', close)
    return () => desktop.removeEventListener('change', close)
  }, [])

  return (
    <div className="min-h-screen bg-page text-ink lg:grid lg:grid-cols-[14.5rem_minmax(0,1fr)]">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:bg-paper focus:p-3">Skip to content</a>
      <aside className="no-print sticky top-0 hidden h-screen overflow-y-auto border-r border-rule bg-paper lg:block">
        <Sidebar meta={meta} error={error} />
      </aside>
      <header className="no-print sticky top-0 z-30 flex items-center justify-between gap-2 border-b border-rule bg-paper px-3 py-2 lg:hidden">
        <Logo />
        {IS_STATIC && <strong className="rounded-[10px] bg-teal-50 p-2 text-xs text-teal-800">Static preview</strong>}
        <button aria-label="Open menu" aria-haspopup="dialog" onClick={event => {
          event.currentTarget.focus()
          drawer.current?.showModal()
        }} className="rounded-[10px] p-2.5 hover:bg-hair"><Menu /></button>
      </header>
      <dialog ref={drawer} aria-label="Navigation" onClick={event => {
        if (event.target === event.currentTarget) event.currentTarget.close()
      }} className="no-print fixed inset-y-0 left-0 m-0 h-dvh max-h-none w-80 max-w-full overflow-y-auto overscroll-contain bg-paper p-0 text-ink backdrop:bg-ink/40">
        <button aria-label="Close menu" onClick={() => drawer.current?.close()} className="absolute right-2 top-5 rounded-[10px] p-2.5 hover:bg-hair"><X /></button>
        <Sidebar meta={meta} error={error} />
      </dialog>
      <main ref={main} id="main" tabIndex={-1} className="mx-auto w-full min-w-0 max-w-[1320px] px-4 py-7 sm:px-8">
        {!title ? (
          <section className="space-y-4">
            <h1 className="text-2xl font-bold">Page not found</h1>
            <p>Check the address or return to a familiar page.</p>
            <div className="flex gap-6 text-teal-700">
              <Link className="underline" to="/overview">Overview</Link>
              <Link className="underline" to="/">Home</Link>
            </div>
          </section>
        ) : error ? (
          <section className="space-y-4">
            <h1 className="text-2xl font-bold">Couldn’t load {title}</h1>
            <p>{IS_STATIC ? 'Preview data is unavailable.' : 'Check the API connection and try again.'}</p>
            <ErrorNote message={error} onRetry={reload} />
          </section>
        ) : !meta ? <Loading label={IS_STATIC ? 'Loading preview' : 'Connecting to the FetalGuard API'} /> : (
          <MetaContext.Provider value={meta}>
            <Suspense key={pathname} fallback={<Loading label={`Loading ${title}`} />}>
              <Routes>
                {pages.map(({ path, Page }) => <Route key={path} path={path} element={<Page />} />)}
              </Routes>
            </Suspense>
          </MetaContext.Provider>
        )}
      </main>
    </div>
  )
}

function Home() {
  useEffect(() => {
    document.title = 'FetalGuard AI | CTG classification lab'
    const main = document.querySelector('main')
    if (main) {
      main.tabIndex = -1
      main.focus({ preventScroll: true })
    }
    window.scrollTo(0, 0)
  }, [])
  return <Landing />
}

export default function App() {
  const Router = IS_STATIC ? MemoryRouter : BrowserRouter
  return (
    <Router>
      <Suspense fallback={<Loading label="Loading FetalGuard AI" />}>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="*" element={<Shell />} />
        </Routes>
      </Suspense>
    </Router>
  )
}
