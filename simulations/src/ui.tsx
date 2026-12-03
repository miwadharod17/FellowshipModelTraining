import { useEffect, useEffectEvent } from 'react'
import type { ReactNode } from 'react'

export function Experiment({ code, title, objective, children }: {
  code: string; title: string; objective: string; children: ReactNode
}) {
  return <>
    <header className="experiment-intro">
      <span className="experiment-code">{code}</span>
      <h1>{title}</h1>
      <p>{objective}</p>
    </header>
    {children}
  </>
}

export function Panel({ title, children, className = '' }: {
  title: string; children: ReactNode; className?: string
}) {
  return <section className={`panel ${className}`}>
    <h2>{title}</h2>
    {children}
  </section>
}

export function Observations({ headers, children, empty, onClear }: {
  headers: string[]; children: ReactNode; empty: boolean; onClear: () => void
}) {
  return <Panel title="Observations" className="observations">
    {empty ? <p className="muted">No observations recorded yet.</p> :
      <div className="table-scroll" tabIndex={0} aria-label="Observation table">
        <table><thead><tr>{headers.map(label => <th key={label} scope="col">{label}</th>)}</tr></thead>
          <tbody>{children}</tbody></table>
      </div>}
    {!empty && <button type="button" onClick={onClear}>Clear observations</button>}
  </Panel>
}

export function useTicker(active: boolean, delay: number, tick: () => void) {
  const onTick = useEffectEvent(tick)
  useEffect(() => {
    if (!active) return
    const timer = window.setInterval(() => onTick(), delay)
    return () => window.clearInterval(timer)
  }, [active, delay])
}
