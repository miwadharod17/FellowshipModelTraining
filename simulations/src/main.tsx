import { lazy, Suspense, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Csp } from './experiments/Csp'
import { Fuzzy } from './experiments/Fuzzy'
import { Genetic } from './experiments/Genetic'
import './styles.css'

const Pose = lazy(() => import('./experiments/Pose').then(module => ({ default: module.Pose })))

const experiments = {
  'ai-2': { label: 'Constraint Satisfaction', Component: Csp },
  'ai-3': { label: 'Fuzzy Logic', Component: Fuzzy },
  'ai-4': { label: 'Genetic Algorithm', Component: Genetic },
  'ai-7': { label: 'Pose Estimation', Component: Pose },
}

function currentExperiment(): keyof typeof experiments {
  const hash = window.location.hash.slice(1)
  return Object.hasOwn(experiments, hash) ? hash as keyof typeof experiments : 'ai-3'
}

function App() {
  const [active, setActive] = useState(currentExperiment)
  useEffect(() => {
    const navigate = () => setActive(currentExperiment())
    window.addEventListener('hashchange', navigate)
    return () => window.removeEventListener('hashchange', navigate)
  }, [])
  const { Component } = experiments[active]
  return <>
    <a href="#simulation" className="skip-link" onClick={event => {
      event.preventDefault()
      document.getElementById('simulation')?.focus()
    }}>Skip to simulation</a>
    <header className="site-header">
      <div className="site-inner">
        <div className="brand">
          <svg aria-hidden="true" viewBox="0 0 36 36" fill="none">
            <path d="M18 5v26M7 11l22 14M7 25l22-14" stroke="currentColor" strokeWidth="1.4" />
            <path d="m18 4 12 7v14l-12 7-12-7V11z" stroke="currentColor" strokeWidth="1.4" />
            <circle cx="18" cy="18" r="3" fill="currentColor" />
          </svg>
          <div><strong>SPIT Virtual Lab</strong><span>Artificial Intelligence</span></div>
        </div>
        <nav aria-label="Experiments">
          {Object.entries(experiments).map(([id, { label }]) => <a href={`#${id}`} key={id}
            aria-current={active === id ? 'page' : undefined}>
            <span>{id.toUpperCase()}</span>{label}
          </a>)}
        </nav>
      </div>
    </header>
    <main id="simulation" tabIndex={-1}>
      <Suspense fallback={<p role="status">Loading experiment…</p>}><Component key={active} /></Suspense>
    </main>
  </>
}

createRoot(document.getElementById('root')!).render(<App />)
