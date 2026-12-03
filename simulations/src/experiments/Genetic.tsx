import { useRef, useState } from 'react'
import { createEvolution, defaults, generateCities, limits, validateConfig } from '../core/tsp'
import type { City, GAConfig, Generation } from '../core/tsp'
import { Experiment, Observations, Panel, useTicker } from '../ui'

type Evolution = ReturnType<typeof createEvolution>
type CitySet = { cities: readonly City[]; seed: number }
type Run = { engine: Evolution | null; history: Generation[] }
type Observation = { citySet: CitySet; config: GAConfig; first: Generation; last: Generation }
type Pair = { seed: number; baseline: number; contender: number }
type Comparison = { pairs: Pair[]; contender: GAConfig; citySet: CitySet }
type CompareJob = {
  baseline: GAConfig; contender: GAConfig; citySet: CitySet; seeds: number[]
  rows: Pair[]; side: 'baseline' | 'contender'; engine?: Evolution; baselineLength?: number
}
const initialSet = { cities: generateCities(20, 42), seed: 42 }

function NumberField({ label, value, min, max, step = 1, onChange }: {
  label: string; value: number; min: number; max: number; step?: number; onChange: (value: number) => void
}) {
  return <label>{label}<input type="number" value={Number.isFinite(value) ? value : ''}
    min={min} max={max} step={step} onChange={event => onChange(event.target.valueAsNumber)} /></label>
}

function Tour({ cities, tour }: { cities: readonly City[]; tour?: readonly number[] }) {
  const x = (value: number) => 36 + value * 2.6
  const y = (value: number) => 278 - value * 2.6
  const path = tour ? [...tour, tour[0]].map(i => `${x(cities[i].x)},${y(cities[i].y)}`).join(' ') : undefined
  return <svg className="chart route-chart" viewBox="0 0 330 305" role="img"
    aria-label={path ? 'Best closed tour through all cities' : 'City coordinates'}>
    {[0, 25, 50, 75, 100].map(tick => <g key={tick}>
      <line className="gridline" x1={x(tick)} x2={x(tick)} y1={y(100)} y2={y(0)} />
      <line className="gridline" x1={x(0)} x2={x(100)} y1={y(tick)} y2={y(tick)} />
      <text x={x(tick)} y={y(0) + 17} textAnchor="middle">{tick}</text>
      <text x={x(0) - 7} y={y(tick) + 4} textAnchor="end">{tick}</text>
    </g>)}
    {path && <polyline className="tour-line" points={path} fill="none" />}
    {cities.map((city, i) => <g key={city.id}>
      <circle cx={x(city.x)} cy={y(city.y)} r={i === tour?.[0] ? 6 : 4.4} className={i === tour?.[0] ? 'start-city' : 'city'}>
        <title>City {city.id} · {city.x.toFixed(2)}, {city.y.toFixed(2)}</title>
      </circle>
      {cities.length <= 30 && <text className="city-label" x={x(city.x) + 7} y={y(city.y) - 5}>{city.id}</text>}
    </g>)}
  </svg>
}

function FitnessChart({ history, total }: { history: Generation[]; total: number }) {
  const x = (index: number) => 65 + index * 523 / Math.max(1, total)
  const low = Math.min(...history.map(r => r.averageFitness)) * 0.9
  const high = Math.max(...history.map(r => r.best.fitness)) * 1.05
  const y = (value: number) => 151 - (value - low) / (high - low) * 126
  return <svg className="chart" viewBox="0 0 620 185" role="img" aria-label="Best and average fitness by generation">
    {Array.from({ length: 4 }, (_, i) => low + i * (high - low) / 3).map(tick => <g key={tick}>
      <line className="gridline" x1={65} x2={588} y1={y(tick)} y2={y(tick)} />
      <text x={56} y={y(tick) + 4} textAnchor="end">{tick.toPrecision(3)}</text>
    </g>)}
    {[...new Set([0, Math.round(total / 2), total])].map(tick => <g key={tick}>
      <line className="gridline" x1={x(tick)} x2={x(tick)} y1={25} y2={151} />
      <text x={x(tick)} y={170} textAnchor="middle">{tick}</text>
    </g>)}
    <text x={326} y={183} textAnchor="middle">Generation</text>
    {(['best', 'average'] as const).map(type => {
      const points = history.map(frame => [x(frame.index), y(type === 'best' ? frame.best.fitness : frame.averageFitness)])
      const className = type === 'best' ? 'best-line' : 'avg-line'
      return <g key={type} className={className}>
        <polyline strokeWidth={2.6} points={points.map(pt => pt.join(',')).join(' ')} fill="none" />
        <circle cx={points.at(-1)![0]} cy={points.at(-1)![1]} r="3" />
      </g>
    })}
  </svg>
}

function describe(config: GAConfig) {
  return `${config.selection === 'roulette' ? 'Roulette' : `Tournament (${config.tournament})`} · Pop. ${config.population} · ${config.generations} gen. · pC ${config.crossover} · pM ${config.mutation} · ${config.elites} elites`
}

export function Genetic() {
  const [citySet, setCitySet] = useState(initialSet)
  const [count, setCount] = useState(20)
  const [citySeed, setCitySeed] = useState(42)
  const [config, setConfig] = useState(defaults)
  const [run, setRun] = useState<Run>(() => {
    const engine = createEvolution(initialSet.cities, defaults)
    return { engine, history: [engine.initial] }
  })
  const [playing, setPlaying] = useState(false)
  const [error, setError] = useState('')
  const [cityError, setCityError] = useState('')
  const [rows, setRows] = useState<Observation[]>([])
  const [baseline, setBaseline] = useState<GAConfig>()
  const [seedList, setSeedList] = useState('42, 43, 44')
  const [comparisonError, setComparisonError] = useState('')
  const [comparisonProgress, setComparisonProgress] = useState('')
  const [comparison, setComparison] = useState<Comparison>()
  const job = useRef<CompareJob | undefined>(undefined)

  function cancelComparison() {
    job.current = undefined
    setComparisonProgress('')
  }

  function reset(nextSet = citySet, nextConfig = config) {
    setPlaying(false)
    cancelComparison()
    try {
      const engine = createEvolution(nextSet.cities, nextConfig)
      setRun({ engine, history: [engine.initial] })
      setError('')
    } catch (cause) {
      setRun({ engine: null, history: [] })
      setError((cause as Error).message)
    }
  }

  function edit(patch: Partial<GAConfig>) {
    const next = { ...config, ...patch }
    setConfig(next)
    setComparison(undefined)
    setComparisonError('')
    reset(citySet, next)
  }

  function generate() {
    try {
      const next = { cities: generateCities(count, citySeed), seed: citySeed }
      setCitySet(next)
      setCityError('')
      setBaseline(undefined)
      setComparison(undefined)
      setComparisonError('')
      reset(next)
    } catch (cause) {
      setCityError((cause as Error).message)
    }
  }

  function advance(batch: number) {
    const { engine } = run
    if (!engine || engine.done) return
    const deadline = performance.now() + 8
    const history = [...run.history]
    try {
      for (let i = 0; i < batch && !engine.done; i++) {
        history.push(engine.advance())
        if (performance.now() >= deadline) break
      }
      setRun({ engine, history })
      if (engine.done) setPlaying(false)
    } catch (cause) {
      setPlaying(false)
      setRun({ engine: null, history })
      setError((cause as Error).message)
    }
  }

  function startComparison() {
    if (!baseline) return
    try {
      validateConfig(config)
      const seeds = seedList.split(',').map(value => /^\s*\d+\s*$/.test(value) ? Number(value) : NaN)
      if (seeds.length > 12 || new Set(seeds).size !== seeds.length ||
          seeds.some(seed => !Number.isInteger(seed) || seed < limits.seed[0] || seed > limits.seed[1])) {
        throw new Error('Enter 1–12 distinct comma-separated seeds from 0 to 4294967295.')
      }
      setPlaying(false)
      setComparison(undefined)
      setComparisonError('')
      job.current = { baseline, contender: config, citySet, seeds, rows: [], side: 'baseline' }
      setComparisonProgress(`Seed ${seeds[0]} · baseline`)
    } catch (cause) {
      setComparisonError((cause as Error).message)
    }
  }

  useTicker(playing, 38, () => advance(5))
  useTicker(Boolean(comparisonProgress), 16, () => {
    const work = job.current
    if (!work) return
    const seed = work.seeds[work.rows.length]
    try {
      work.engine ??= createEvolution(work.citySet.cities, { ...work[work.side], evolutionSeed: seed })
      const deadline = performance.now() + 8
      while (!work.engine.done && performance.now() < deadline) work.engine.advance()
      if (!work.engine.done) return
      const length = work.engine.current.bestSoFar.length
      work.engine = undefined
      if (work.side === 'baseline') {
        work.baselineLength = length
        work.side = 'contender'
      } else {
        work.rows.push({ seed, baseline: work.baselineLength!, contender: length })
        work.side = 'baseline'
      }
      if (work.rows.length === work.seeds.length) {
        setComparison({ pairs: work.rows, contender: work.contender, citySet: work.citySet })
        cancelComparison()
      } else {
        setComparisonProgress(`Seed ${work.seeds[work.rows.length]} · ${work.side}`)
      }
    } catch (cause) {
      cancelComparison()
      setComparisonError((cause as Error).message)
    }
  })

  const current = run.history.at(-1)
  const first = run.history[0]
  const busy = Boolean(comparisonProgress)
  const canAdvance = Boolean(run.engine && !run.engine.done && !busy)
  const improvement = current && first ? 100 * (1 - current.bestSoFar.length / first.bestSoFar.length) : null

  return <Experiment code="AI-4" title="Genetic Algorithm and TSP"
    objective="Evolve short closed tours through a fixed set of cities. Compare selection, crossover and mutation across reproducible runs.">
    <div className="lab-grid">
      <div className="lab-stack">
        <Panel title="City generation">
          <div className="field-grid">
            <NumberField label="City count" value={count} min={limits.cities[0]} max={limits.cities[1]}
              onChange={value => { setCount(value); setCityError('') }} />
            <NumberField label="City seed" value={citySeed} min={limits.seed[0]} max={limits.seed[1]}
              onChange={value => { setCitySeed(value); setCityError('') }} />
          </div>
          <button onClick={generate}>Generate cities</button>
          {cityError && <p role="alert" className="notice error">{cityError}</p>}
          <p className="muted helper">{citySet.cities.length} active cities · seed {citySet.seed}</p>
        </Panel>
        <Panel title="Evolution settings">
          <div className="field-grid">
            <NumberField label="Population size" value={config.population} min={limits.population[0]} max={limits.population[1]}
              onChange={population => edit({ population })} />
            <NumberField label="Generations" value={config.generations} min={limits.generations[0]} max={limits.generations[1]}
              onChange={generations => edit({ generations })} />
            <NumberField label="Crossover probability" value={config.crossover} min={0} max={1} step={0.01}
              onChange={crossover => edit({ crossover })} />
            <NumberField label="Mutation probability" value={config.mutation} min={0} max={1} step={0.01}
              onChange={mutation => edit({ mutation })} />
            <label>Selection <select value={config.selection} onChange={e => edit({ selection: e.target.value as GAConfig['selection'] })}>
              <option value="tournament">Tournament</option><option value="roulette">Roulette wheel</option>
            </select></label>
            {config.selection === 'tournament' && <NumberField label="Tournament size" value={config.tournament}
              min={2} max={Number.isFinite(config.population) ? config.population : 240}
              onChange={tournament => edit({ tournament })} />}
            <NumberField label="Elite count" value={config.elites} min={0}
              max={Number.isFinite(config.population) ? Math.max(0, config.population - 1) : 239}
              onChange={elites => edit({ elites })} />
            <NumberField label="Evolution seed" value={config.evolutionSeed} min={limits.seed[0]} max={limits.seed[1]}
              onChange={evolutionSeed => edit({ evolutionSeed })} />
          </div>
          {error && <p role="alert" className="notice error">{error}</p>}
          <div className="button-row">
            <button className="primary" disabled={!canAdvance} onClick={() => setPlaying(!playing)}>{playing ? 'Pause' : 'Run'}</button>
            <button disabled={!canAdvance || playing} onClick={() => advance(1)}>Next generation</button>
            <button onClick={() => reset()}>Reset</button>
            <button disabled={!(playing || canAdvance) || busy} onClick={() => {
              setPlaying(false)
              setRun(currentRun => ({ ...currentRun, engine: null }))
            }}>Cancel</button>
          </div>
          <p className="muted helper">Crossover is sampled per parent pair. Swap mutation is sampled per offspring. Reset replays generation zero.</p>
        </Panel>
      </div>
      <div className="lab-stack">
        <Panel title="Best tour">
          <div className="board-heading"><span className="status-pill" aria-live="polite" data-testid="ga-status">
            {error ? 'Invalid' : !run.engine ? 'Cancelled' : run.engine.done ? 'Complete' : playing ? 'Running' : current?.index ? 'Paused' : 'Ready'}
          </span><span className="muted">Euclidean distance · closed route</span></div>
          <div className="metrics">
            <div><span>Generation</span><strong data-testid="ga-generation">{current?.index ?? '—'}</strong></div>
            <div><span>Best length</span><strong data-testid="ga-length">{current?.bestSoFar.length.toFixed(3) ?? '—'}</strong></div>
            <div><span>Improvement</span><strong>{improvement === null ? '—' : `${improvement.toFixed(2)}%`}</strong></div>
          </div>
          <Tour cities={citySet.cities} tour={current?.bestSoFar.tour} />
          <div className="button-row"><button disabled={!current || playing} onClick={() => {
            if (current && first) setRows([...rows, { citySet, config, first, last: current }])
          }}>Record observation</button></div>
        </Panel>
        <Panel title="Fitness history">
          {run.history.length > 0 ? <FitnessChart history={run.history} total={config.generations} />
            : <p className="muted">Enter valid settings to see generation-zero fitness.</p>}
          <div className="legend"><span><i className="line-key" /> Best</span>
            <span><i className="line-key dashed orange" /> Population average</span></div>
        </Panel>
      </div>
    </div>
    <Panel title="Compare settings" className="comparison-panel">
      <p className="muted">Save the current settings as a baseline, then change the controls above. Each setting runs on the active cities with the same listed evolution seeds.</p>
      <div className="comparison-controls">
        <button disabled={Boolean(error) || busy} onClick={() => {
          setBaseline({ ...config }); setComparison(undefined); setComparisonError('')
        }}>Save baseline</button>
        <label>Comparison seeds<input value={seedList} onChange={event => {
          cancelComparison(); setSeedList(event.target.value); setComparisonError('')
        }} /></label>
        <button className="primary" disabled={!baseline || busy || Boolean(error)} onClick={startComparison}>Compare settings</button>
        {busy && <button onClick={cancelComparison}>Cancel comparison</button>}
      </div>
      {baseline && <p className="helper">Baseline · {describe(baseline)}</p>}
      {comparisonProgress && <p role="status">{comparisonProgress}</p>}
      {comparisonError && <p role="alert" className="notice error">{comparisonError}</p>}
      {comparison && <>
        <p className="helper">{comparison.citySet.cities.length} cities · city seed {comparison.citySet.seed}<br />
          Contender · {describe(comparison.contender)}</p>
        <div className="table-scroll" tabIndex={0} aria-label="Paired seed comparison"><table>
          <thead><tr><th scope="col">Evolution seed</th><th scope="col">Baseline best length</th><th scope="col">Contender best length</th></tr></thead>
          <tbody>{comparison.pairs.map(row => <tr key={row.seed}><td>{row.seed}</td><td>{row.baseline.toFixed(3)}</td><td>{row.contender.toFixed(3)}</td></tr>)}</tbody>
          <tfoot><tr><th scope="row">Mean</th>
            <td>{(comparison.pairs.reduce((sum, p) => sum + p.baseline, 0) / comparison.pairs.length).toFixed(3)}</td>
            <td>{(comparison.pairs.reduce((sum, p) => sum + p.contender, 0) / comparison.pairs.length).toFixed(3)}</td>
          </tr></tfoot>
        </table></div>
      </>}
    </Panel>
    <Observations headers={['Cities / seed', 'Evolution seed', 'Generation', 'Best length', 'Improvement', 'Settings']}
      empty={!rows.length} onClear={() => setRows([])}>
      {rows.map((row, i) => <tr key={i}><td>{row.citySet.cities.length} / {row.citySet.seed}</td><td>{row.config.evolutionSeed}</td>
        <td>{row.last.index}</td><td>{row.last.bestSoFar.length.toFixed(3)}</td>
        <td>{(100 * (1 - row.last.bestSoFar.length / row.first.bestSoFar.length)).toFixed(2)}%</td><td>{describe(row.config)}</td>
      </tr>)}
    </Observations>
  </Experiment>
}
