import { useRef, useState } from 'react'
import { createSearch, solvers } from '../core/csp'
import type { Options, Problem, Snapshot, Solver } from '../core/csp'
import { cellId, schedulePreset, scheduling, sudoku, sudokuPresets } from '../core/puzzles'
import { Experiment, Observations, Panel, useTicker } from '../ui'

type Engine = ReturnType<typeof createSearch>
type Mode = 'sudoku' | 'scheduling'
type Puzzle = { name: string; mode: Mode; problem: Problem }
type Row = { puzzle: string; solver: string; ordering: string; snapshot: Snapshot }
const initialOptions: Options = { solver: 'backtracking', mrv: true, degree: true }
const initialPuzzle: Puzzle = { name: 'Easy Sudoku', mode: 'sudoku', problem: sudoku(sudokuPresets.Easy) }
const statuses: Record<Snapshot['status'], string> = {
  running: 'Ready', solved: 'Solved', unsatisfiable: 'Unsatisfiable', invalid: 'Invalid',
  cancelled: 'Cancelled', consistent: 'Arc-consistent',
}
const speeds = [
  { label: 'Slow', delay: 340, batch: 1 },
  { label: 'Normal', delay: 100, batch: 2 },
  { label: 'Fast', delay: 45, batch: 30 },
  { label: 'Maximum', delay: 16, batch: 2500 },
]

function ordering(options: Options) {
  return options.mrv ? options.degree ? 'MRV + degree' : 'MRV' : 'Input order'
}

function SudokuBoard({ snapshot, problem }: { snapshot: Snapshot; problem: Problem }) {
  const clues = new Set(problem.variables.filter(v => v.given !== undefined).map(v => v.id))
  return <div className="sudoku" role="grid" aria-label="Sudoku board">
    {Array.from({ length: 9 }, (_, row) => <div key={row} role="row" className="sudoku-row">
      {Array.from({ length: 9 }, (_, col) => {
        const id = cellId(row, col)
        const value = snapshot.assignments.get(id)
        const domain = snapshot.domains.get(id) ?? []
        const event = snapshot.event
        const change = snapshot.recentChanges.get(id)
        const highlight = event?.variable === id || event?.neighbors?.includes(id)
        const className = ['sudoku-cell', row % 3 === 2 && row < 8 ? 'box-bottom' : '',
          col % 3 === 2 && col < 8 ? 'box-right' : '', clues.has(id) ? 'clue' : '',
          change ?? '', highlight ? event?.kind === 'conflict' ? 'conflict-cell' : 'active-cell' : '',
        ].join(' ')
        const label = value !== undefined ? `${clues.has(id) ? 'clue' : 'assigned'} ${value}`
          : `candidates ${domain.join(', ') || 'none'}`
        return <div role="gridcell" key={id} className={className} aria-label={`${id}, ${label}`} title={`${id} · ${label}`}>
          {value !== undefined ? <strong>{value}</strong> :
            <div className="candidates" aria-hidden="true">{Array.from({ length: 9 }, (_, i) => <span key={i}>
              {domain.includes(i + 1) ? i + 1 : ''}
            </span>)}</div>}
        </div>
      })}
    </div>)}
  </div>
}

function ScheduleBoard({ snapshot, problem }: { snapshot: Snapshot; problem: Problem }) {
  const slots = [...new Set(problem.variables.flatMap(variable => variable.domain))]
  const event = snapshot.event
  return <>
    <div className="table-scroll schedule-grid" tabIndex={0} aria-label="Exam slots">
      <table><thead><tr><th scope="col">Exam</th>{slots.map(slot => <th key={slot} scope="col">{slot}</th>)}</tr></thead>
        <tbody>{problem.variables.map(variable => {
          const selected = snapshot.assignments.get(variable.id)
          const domain = snapshot.domains.get(variable.id) ?? []
          const conflicts = event?.kind === 'conflict' && (event.variable === variable.id || event.neighbors?.includes(variable.id))
          return <tr key={variable.id} className={conflicts ? 'conflict-cell' : snapshot.recentChanges.get(variable.id)}>
            <th scope="row">{variable.id}</th>
            {slots.map(slot => <td key={slot} className={selected === slot ? 'slot-assigned' : ''}>
              {selected === slot ? 'Assigned' : domain.includes(slot) && selected === undefined ? 'Available' : '—'}
            </td>)}
          </tr>
        })}</tbody></table>
    </div>
    <details className="schedule-conflicts"><summary>Exam conflicts ({problem.binary.length})</summary>
      <ul>{problem.binary.map(({ left, right }, i) => <li key={i}>{left} and {right}</li>)}</ul>
    </details>
  </>
}

export function Csp() {
  const [puzzle, setPuzzle] = useState(initialPuzzle)
  const [options, setOptions] = useState(initialOptions)
  const [mode, setMode] = useState<Mode>('sudoku')
  const [sudokuDraft, setSudokuDraft] = useState(sudokuPresets.Easy)
  const [exams, setExams] = useState(schedulePreset.exams)
  const [conflicts, setConflicts] = useState(schedulePreset.conflicts)
  const [error, setError] = useState('')
  const [engine, setEngine] = useState(() => createSearch(initialPuzzle.problem, initialOptions))
  const [snapshot, setSnapshot] = useState(() => engine.snapshot())
  const [playing, setPlaying] = useState(false)
  const [standalone, setStandalone] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [rows, setRows] = useState<Row[]>([])
  const [comparison, setComparison] = useState<string>()
  const jobs = useRef<{ engine: Engine; name: string; order: string; label: string }[]>([])

  function stopComparison() {
    jobs.current.forEach(job => job.engine.cancel())
    jobs.current = []
    setComparison(undefined)
  }

  function begin(nextPuzzle: Puzzle, nextOptions: Options, propagate = false) {
    engine.cancel()
    const next = createSearch(nextPuzzle.problem, nextOptions, propagate)
    setEngine(next)
    setSnapshot(next.snapshot())
    setStandalone(propagate)
    return next
  }

  function changePuzzle(next: Puzzle) {
    setPlaying(false)
    stopComparison()
    setError('')
    setPuzzle(next)
    begin(next, options)
  }

  function preset(name: keyof typeof sudokuPresets) {
    const text = sudokuPresets[name]
    setMode('sudoku')
    setSudokuDraft(text)
    changePuzzle({ name: `${name} Sudoku`, mode: 'sudoku', problem: sudoku(text) })
  }

  function timetable() {
    setMode('scheduling')
    setExams(schedulePreset.exams)
    setConflicts(schedulePreset.conflicts)
    changePuzzle({ name: 'Exam timetable', mode: 'scheduling',
      problem: scheduling(schedulePreset.exams, schedulePreset.conflicts) })
  }

  function apply() {
    setPlaying(false)
    stopComparison()
    try {
      const problem = mode === 'sudoku' ? sudoku(sudokuDraft) : scheduling(exams, conflicts)
      changePuzzle({ name: mode === 'sudoku' ? 'Custom Sudoku' : 'Custom timetable', mode, problem })
    } catch (cause) {
      engine.cancel()
      setSnapshot(engine.snapshot())
      setError((cause as Error).message)
    }
  }

  function settings(patch: Partial<Options>) {
    const next = { ...options, ...patch }
    setPlaying(false)
    stopComparison()
    setOptions(next)
    begin(puzzle, next)
  }

  function advance(current: Engine, batch: number) {
    current.advance(batch, performance.now() + 8)
    const next = current.snapshot()
    setSnapshot(next)
    if (next.status !== 'running') setPlaying(false)
  }

  function run() {
    const start = standalone || snapshot.status !== 'running'
    const current = start ? begin(puzzle, options) : engine
    if (current.snapshot().status === 'running') setPlaying(true)
  }

  function compare() {
    setPlaying(false)
    jobs.current = (Object.keys(solvers) as Solver[]).map(solver => ({
      engine: createSearch(puzzle.problem, { ...options, solver }), label: solvers[solver],
      name: puzzle.name, order: ordering(options),
    }))
    setComparison(jobs.current[0].label)
  }

  useTicker(playing, speeds[speed].delay, () => advance(engine, speeds[speed].batch))
  useTicker(Boolean(comparison), 16, () => {
    const job = jobs.current[0]
    if (!job) return
    job.engine.advance(3000, performance.now() + 8)
    const result = job.engine.snapshot()
    if (result.status === 'running') return
    jobs.current.shift()
    setRows(current => [...current, { puzzle: job.name, solver: job.label, ordering: job.order, snapshot: result }])
    setComparison(jobs.current[0]?.label)
  })

  const busy = Boolean(comparison)
  const invalid = snapshot.status === 'invalid' || Boolean(error)
  const finished = snapshot.status !== 'running'
  const displayStatus = error ? 'Invalid' : finished ? statuses[snapshot.status] : playing ? 'Running' : snapshot.event ? 'Paused' : 'Ready'
  const editable = !busy && !playing

  return <Experiment code="AI-2" title="Constraint Satisfaction Problems"
    objective="Solve Sudoku and schedule exams by assigning values to variables. Compare how backtracking, forward checking and arc consistency change the search.">
    <div className="lab-grid">
      <div className="lab-stack">
        <Panel title="Puzzle setup">
          <label>Problem
            <select value={mode} onChange={event => event.target.value === 'sudoku' ? preset('Easy') : timetable()}>
              <option value="sudoku">Sudoku</option><option value="scheduling">Exam scheduling</option>
            </select>
          </label>
          {mode === 'sudoku' ? <div className="button-row">
            <button aria-pressed={puzzle.name === 'Easy Sudoku'} onClick={() => preset('Easy')}>Easy preset</button>
            <button aria-pressed={puzzle.name === 'Hard Sudoku'} onClick={() => preset('Hard')}>Hard preset</button>
          </div> : <button onClick={timetable}>Load timetable preset</button>}
          <details>
            <summary>Edit custom puzzle</summary>
            {mode === 'sudoku' ? <label>Sudoku cells <span className="muted">Use 0 or . for blanks.</span>
              <textarea rows={9} spellCheck={false} value={sudokuDraft} onChange={e => setSudokuDraft(e.target.value)} />
            </label> : <>
              <label>Exams and allowed slots<textarea rows={5} spellCheck={false} value={exams} onChange={e => setExams(e.target.value)} /></label>
              <label>Conflicting exam pairs<textarea rows={5} spellCheck={false} value={conflicts} onChange={e => setConflicts(e.target.value)} /></label>
            </>}
            <button onClick={apply}>Apply puzzle</button>
          </details>
          {error && <p className="notice error" role="alert">{error}</p>}
        </Panel>
        <Panel title="Solver controls">
          <label>Solver <select value={options.solver} onChange={e => settings({ solver: e.target.value as Solver })}>
            {(Object.keys(solvers) as Solver[]).map(id => <option key={id} value={id}>{solvers[id]}</option>)}
          </select></label>
          <label className="check"><input type="checkbox" checked={options.mrv}
            onChange={e => settings({ mrv: e.target.checked })} /> Minimum remaining values (MRV)</label>
          <label className="check"><input type="checkbox" checked={options.degree} disabled={!options.mrv}
            onChange={e => settings({ degree: e.target.checked })} /> Degree tie-breaker</label>
          <label>Playback speed <select value={speed} onChange={e => setSpeed(Number(e.target.value))}>
            {speeds.map(({ label }, i) => <option key={label} value={i}>{label}</option>)}
          </select></label>
          <div className="button-row">
            <button className="primary" disabled={invalid || busy} onClick={playing ? () => setPlaying(false) : run}>{playing ? 'Pause' : 'Run'}</button>
            <button disabled={!editable || finished || invalid} onClick={() => advance(engine, 1)}>Step</button>
            <button onClick={() => { setPlaying(false); stopComparison(); setError(''); begin(puzzle, options) }}>Reset</button>
            <button disabled={finished || invalid || busy} onClick={() => { setPlaying(false); engine.cancel(); setSnapshot(engine.snapshot()) }}>Cancel</button>
          </div>
          <button disabled={!editable || invalid} onClick={() => {
            const next = begin(puzzle, options, true)
            if (next.snapshot().status === 'running') setPlaying(true)
          }}>Propagate only (AC-3)</button>
          <p className="muted helper">MAC runs AC-3 during search. Propagation alone can rule out solutions without finding a complete assignment.</p>
        </Panel>
      </div>
      <Panel title={puzzle.name} className="workspace-panel">
        <div className="board-heading"><span className="status-pill" data-testid="csp-status" aria-live="polite">{displayStatus}</span>
          <span className="muted">{standalone ? 'Standalone AC-3' : solvers[options.solver]}</span></div>
        <div className="metrics">
          <div><span>Assignments</span><strong data-testid="csp-assignments">{snapshot.counters.assignments}</strong></div>
          <div><span>Backtracks</span><strong>{snapshot.counters.backtracks}</strong></div>
          <div><span>Values pruned</span><strong>{snapshot.counters.pruned}</strong></div>
        </div>
        {puzzle.mode === 'sudoku' ? <SudokuBoard snapshot={snapshot} problem={puzzle.problem} /> :
          <ScheduleBoard snapshot={snapshot} problem={puzzle.problem} />}
        <div className="legend">
          {puzzle.mode === 'sudoku' && <span><i className="legend-chip clue" /> Clues</span>}
          <span><i className="legend-chip prune" /> Pruned</span><span><i className="legend-chip restore" /> Restored</span>
          <span><i className="legend-chip conflict-cell" /> Conflict</span>
        </div>
        <p className={`notice ${snapshot.status === 'invalid' ? 'error' : ''}`}
          role={snapshot.status === 'invalid' ? 'alert' : undefined}
          aria-live={playing ? 'off' : 'polite'} data-testid="csp-operation">
          {snapshot.event?.message ?? 'Run or step through the search to see the next operation.'}
        </p>
        <div className="button-row">
          <button disabled={!finished || snapshot.status === 'invalid' || Boolean(error)} onClick={() => setRows(current => [...current,
            { puzzle: puzzle.name, solver: standalone ? 'Standalone AC-3' : solvers[options.solver],
              ordering: standalone ? '—' : ordering(options), snapshot }])}>Record observation</button>
          <button disabled={invalid || playing || busy} onClick={compare}>Compare all solvers</button>
          {busy && <button onClick={stopComparison}>Cancel comparison</button>}
        </div>
        {comparison && <p className="muted" role="status">Comparing on the same puzzle · {comparison}</p>}
      </Panel>
    </div>
    <Observations headers={['Puzzle', 'Solver', 'Ordering', 'Assignments', 'Backtracks', 'Pruned', 'Outcome']}
      empty={!rows.length} onClear={() => setRows([])}>
      {rows.map((row, i) => <tr key={i}><td>{row.puzzle}</td><td>{row.solver}</td><td>{row.ordering}</td>
        <td>{row.snapshot.counters.assignments}</td><td>{row.snapshot.counters.backtracks}</td>
        <td>{row.snapshot.counters.pruned}</td><td>{statuses[row.snapshot.status]}</td></tr>)}
    </Observations>
  </Experiment>
}
