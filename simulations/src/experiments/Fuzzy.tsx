import { useRef, useState } from 'react'
import type { PointerEvent } from 'react'
import {
  defaults, fanRange, infer, membershipLines, temperatureRange, validateShape,
} from '../core/fuzzy'
import type { Controller, Line, Membership, Rule, Shape, Universe } from '../core/fuzzy'
import { Experiment, Observations, Panel } from '../ui'

const colors = ['#1b60a3', '#9a471b', '#187561']
type PlotSeries = { color: string; lines: readonly Line[]; dashed?: boolean; fill?: boolean }
type Handle = { term: Membership; index: number; color: string; x: number; degree: number }

function shapeWithPoints(kind: Shape['kind'], points: readonly number[]): Shape {
  const [a, b, c, d] = points
  return kind === 'triangle' ? { kind, points: [a, b, c] } : { kind, points: [a, b, c, d] }
}

function validTerms(terms: readonly Membership[], universe: Universe) {
  return terms.filter(term => {
    try {
      validateShape(term, universe)
      return true
    } catch {
      return false
    }
  })
}

function Plot({ label, unit, max, series, marker, handles = [], move }: {
  label: string; unit: string; max: number; series: PlotSeries[]
  marker?: { x: number; label: string }; handles?: Handle[]
  move?: (handle: Handle, value: number) => void
}) {
  const [dragging, setDragging] = useState<string>()
  const dragOffset = useRef(0)
  const frame = { left: 44, right: 505, top: 24, bottom: 172 }
  const px = (v: number) => frame.left + v / max * (frame.right - frame.left)
  const py = (v: number) => frame.bottom - v * (frame.bottom - frame.top)
  const ticks = [0, 1, 2, 3, 4].map(i => max * i / 4)
  const groups = new Map<string, Handle[]>()
  for (const handle of handles) {
    const key = `${handle.x},${handle.degree}`
    const group = groups.get(key) ?? []
    group.push(handle)
    groups.set(key, group)
  }
  const positioned = handles.map(handle => {
    const group = groups.get(`${handle.x},${handle.degree}`)!
    const anchor = px(handle.x)
    const spread = (group.length - 1) * 14
    const start = Math.min(515 - spread, Math.max(14, anchor - spread / 2))
    return { handle, drawX: start + group.indexOf(handle) * 14, anchor }
  })

  function pointer(event: PointerEvent<SVGCircleElement>, handle: Handle) {
    if (!event.currentTarget.hasPointerCapture(event.pointerId)) return
    const viewport = event.currentTarget.ownerSVGElement?.getScreenCTM()
    if (!viewport) return
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(viewport.inverse())
    move?.(handle, Math.round((point.x - dragOffset.current - frame.left) * max / (frame.right - frame.left) * 10) / 10)
  }
  return <svg className="chart fuzzy-chart" viewBox="0 0 528 214" role="img" aria-label={label}>
    {[0, 0.25, 0.5, 0.75, 1].map(degree => <g key={degree}>
      <line className="gridline" x1={frame.left} y1={py(degree)} x2={frame.right} y2={py(degree)} />
      <text x={frame.left - 8} y={py(degree) + 4} textAnchor="end">{degree}</text>
    </g>)}
    {ticks.map(tick => <g key={tick}>
      <line className="gridline" x1={px(tick)} x2={px(tick)} y1={frame.top} y2={frame.bottom} />
      <text x={px(tick)} y={frame.bottom + 17} textAnchor="middle">{tick}</text>
    </g>)}
    <text x={(frame.right + frame.left) / 2} y="209" textAnchor="middle">{unit}</text>
    {series.map(({ color, lines, dashed, fill }, i) => (
      <g key={i}>
        {fill && lines.map(({ x0, x1, y0, y1 }, j) =>
          <polygon key={j} fill={color} opacity={0.16}
            points={`${px(x0)},${py(0)} ${px(x0)},${py(y0)} ${px(x1)},${py(y1)} ${px(x1)},${py(0)}`} />)}
        <path fill="none" stroke={color} strokeWidth={fill ? 3 : 2.2} strokeDasharray={dashed ? '5 4' : undefined}
          d={lines.map(({ x0, x1, y0, y1 }) => `M${px(x0)} ${py(y0)}L${px(x1)} ${py(y1)}`).join(' ')} />
      </g>
    ))}
    {marker && <g className="plot-marker">
      <line x1={px(marker.x)} x2={px(marker.x)} y1={frame.top} y2={frame.bottom} />
      <text x={Math.min(frame.right - 2, Math.max(frame.left + 2, px(marker.x)))} y="15"
        textAnchor={marker.x < max * 0.15 ? 'start' : marker.x > max * 0.85 ? 'end' : 'middle'}>{marker.label}</text>
    </g>}
    {positioned.map(({ handle, drawX, anchor }) => {
      const key = `${handle.term.id}-${handle.index}`
      return <g key={key}>
        {drawX !== anchor && <line x1={anchor} x2={drawX} y1={py(handle.degree)} y2={py(handle.degree)}
          stroke={handle.color} strokeWidth="1.5" />}
        <circle className={`plot-handle ${dragging === key ? 'dragging' : ''}`}
          cx={drawX} cy={py(handle.degree)} r="6" fill="white" stroke={handle.color} strokeWidth="2.5"
          onPointerDown={event => {
            event.currentTarget.setPointerCapture(event.pointerId)
            dragOffset.current = drawX - anchor
            setDragging(key)
          }}
          onPointerMove={event => pointer(event, handle)}
          onLostPointerCapture={() => setDragging(undefined)}>
          <title>{handle.term.label} breakpoint {handle.index + 1}</title>
        </circle>
      </g>
    })}
  </svg>
}

function handlesFor(terms: readonly Membership[], universe: Universe): Handle[] {
  return validTerms(terms, universe).flatMap(term => term.points.map((x, index) => ({
    term, index, x, color: colors[terms.indexOf(term)], degree: index > 0 && index < term.points.length - 1 ? 1 : 0,
  })))
}

function TermEditor({ terms, range, patch }: {
  terms: readonly Membership[]; range: Universe; patch: (id: string, shape: Shape) => void
}) {
  return <div className="terms">
    {terms.map((term, i) => <fieldset key={term.id} className="term">
      <legend><span className="swatch" style={{ background: colors[i] }} />{term.label}</legend>
      <label>Shape
        <select aria-label={`${term.label} shape`} value={term.kind} onChange={event => {
          const [a, b, c, d] = term.points
          patch(term.id, event.target.value === 'trapezoid'
            ? { kind: 'trapezoid', points: [a, b, b, c] }
            : { kind: 'triangle', points: [a, (b + c) / 2, d ?? c] })
        }}>
          <option value="triangle">Triangle</option><option value="trapezoid">Trapezoid</option>
        </select>
      </label>
      <div className="breakpoints">{term.points.map((value, index) => <label key={index}>
        {'abcd'[index]}
        <input type="number" aria-label={`${term.label} breakpoint ${'abcd'[index]}`}
          min={range[0]} max={range[1]} step="any" value={Number.isFinite(value) ? value : ''}
          onChange={event => patch(term.id, shapeWithPoints(term.kind, term.points.map((x, j) =>
            j === index ? event.target.valueAsNumber : x)))} />
      </label>)}</div>
    </fieldset>)}
  </div>
}

type Row = {
  temperature: number; degrees: number[]; fan: number | null; rules: string; terms: string
}

export function Fuzzy() {
  const [temperature, setTemperature] = useState(15)
  const [config, setConfig] = useState<Controller>(defaults)
  const [rows, setRows] = useState<Row[]>([])
  let result: ReturnType<typeof infer> | undefined
  let validation = ''
  try {
    result = infer(temperature, config)
  } catch (error) {
    validation = (error as Error).message
  }

  function patchTerm(group: 'input' | 'output', id: string, shape: Shape) {
    setConfig(current => ({ ...current, [group]: current[group].map(term => term.id === id ? { ...term, ...shape } : term) }))
  }

  function dragTerm(group: 'input' | 'output', max: number, { term, index }: Handle, value: number) {
    const clamped = Math.min(term.points[index + 1] ?? max, Math.max(term.points[index - 1] ?? 0, value))
    patchTerm(group, term.id, shapeWithPoints(term.kind, term.points.map((x, j) => j === index ? clamped : x)))
  }

  function patchRule(id: number, patch: Partial<Rule>) {
    setConfig(current => ({ ...current, rules: current.rules.map(rule => rule.id === id ? { ...rule, ...patch } : rule) }))
  }

  function preset() {
    setTemperature(15)
    setConfig(defaults)
    setRows([])
  }

  function record() {
    if (!result) return
    const rules = config.rules.map(rule => {
      const when = rule.when.map(p => `${p.negated ? 'NOT ' : ''}${p.term}`).join(` ${rule.join.toUpperCase()} `)
      return `${when} → ${rule.then}`
    }).join(' / ') || 'No rules'
    const terms = [...config.input, ...config.output].map(term => `${term.label} (${term.points.join(', ')})`).join(' / ')
    setRows([...rows, { temperature, degrees: config.input.map(term => result!.degrees.get(term.id)!),
      fan: result.centroid, rules, terms }])
  }

  const marker = Number.isFinite(temperature) && temperature >= 0 && temperature <= 40
    ? { x: temperature, label: `${temperature} °C` } : undefined
  const centroid = result?.centroid
  const clipped = result?.firing.map(rule => ({ color: colors[config.output.findIndex(term => term.id === rule.output)],
    lines: rule.clipped, dashed: true })) ?? []

  return <Experiment code="AI-3" title="Fuzzy Logic Simulator"
    objective="Build a Mamdani fan controller. Change the temperature, membership functions and rules to see how they shape the fan speed.">
    <div className="lab-grid">
      <div className="lab-stack">
        <Panel title="Controller">
          <div className="slider-heading"><label htmlFor="temp-range">Temperature</label>
            <label className="inline-number"><span className="sr-only">Temperature value</span>
              <input type="number" min="0" max="40" step="any" value={Number.isFinite(temperature) ? temperature : ''}
                onChange={event => setTemperature(event.target.valueAsNumber)} /> °C</label></div>
          <input id="temp-range" type="range" min="0" max="40" step="0.5" value={marker?.x ?? 15}
            onChange={event => setTemperature(event.target.valueAsNumber)} />
          <div className="range-labels"><span>0 °C</span><span>40 °C</span></div>
          <div className="result-box"><span>Fan speed</span><output aria-live="polite" data-testid="fan-speed">
            {centroid == null ? 'Undefined' : `${centroid.toFixed(2)}%`}</output></div>
          {validation && <p className="notice error" role="alert">{validation}</p>}
          {result?.status === 'no-output' && <p className="notice" role="status">No rule contributes output area. The centroid is undefined.</p>}
          <div className="button-row"><button className="primary" onClick={record} disabled={!result}>Record observation</button>
            <button onClick={preset}>Reset defaults</button></div>
        </Panel>
        <Panel title="Rule base">
          <div className="rule-list">{config.rules.map((rule, index) => <fieldset className="rule" key={rule.id}>
            <legend>Rule {index + 1} <span className="rule-strength">{result?.firing[index].strength.toFixed(3) ?? '—'}</span></legend>
            <div className="rule-line">
              <label>IF <select aria-label={`Rule ${index + 1} temperature term`} value={rule.when[0].term}
                onChange={event => patchRule(rule.id, { when: [{ ...rule.when[0], term: event.target.value }, ...rule.when.slice(1)] })}>
                {config.input.map(term => <option key={term.id} value={term.id}>{term.label}</option>)}
              </select></label>
              <label className="check"><input type="checkbox" aria-label={`Negate rule ${index + 1} first term`} checked={rule.when[0].negated ?? false}
                onChange={event => patchRule(rule.id, { when: [{ ...rule.when[0], negated: event.target.checked }, ...rule.when.slice(1)] })} /> NOT</label>
            </div>
            <div className="rule-line">
              <label>Join <select aria-label={`Rule ${index + 1} operator`} value={rule.when.length === 1 ? 'single' : rule.join}
                onChange={event => {
                  const join = event.target.value as 'single' | 'and' | 'or'
                  patchRule(rule.id, join === 'single' ? { when: [rule.when[0]] }
                    : { join, when: [rule.when[0], rule.when[1] ?? { term: 'warm' }] })
                }}>
                <option value="single">Single term</option><option value="and">AND</option><option value="or">OR</option>
              </select></label>
              {rule.when[1] && <>
                <label className="sr-only" htmlFor={`rule-second-${rule.id}`}>Second temperature term</label>
                <select id={`rule-second-${rule.id}`} value={rule.when[1].term}
                  onChange={event => patchRule(rule.id, { when: [rule.when[0], { ...rule.when[1], term: event.target.value }] })}>
                  {config.input.map(term => <option key={term.id} value={term.id}>{term.label}</option>)}
                </select>
                <label className="check"><input type="checkbox" aria-label={`Negate rule ${index + 1} second term`} checked={rule.when[1].negated ?? false}
                  onChange={event => patchRule(rule.id, { when: [rule.when[0], { ...rule.when[1], negated: event.target.checked }] })} /> NOT</label>
              </>}
            </div>
            <div className="rule-line">
              <label>THEN <select aria-label={`Rule ${index + 1} fan term`} value={rule.then}
                onChange={event => patchRule(rule.id, { then: event.target.value })}>
                {config.output.map(term => <option key={term.id} value={term.id}>{term.label}</option>)}
              </select></label>
              <button className="text-button" aria-label={`Remove rule ${index + 1}`}
                onClick={() => setConfig(current => ({ ...current, rules: current.rules.filter(item => item.id !== rule.id) }))}>Remove</button>
            </div>
          </fieldset>)}</div>
          <button onClick={() => setConfig(current => ({ ...current, rules: [...current.rules, {
            id: Math.max(0, ...current.rules.map(rule => rule.id)) + 1, when: [{ term: 'warm' }], join: 'and', then: 'medium',
          }] }))}>Add rule</button>
        </Panel>
      </div>
      <div className="lab-stack">
        <Panel title="Temperature membership">
          <Plot label="Temperature membership functions" unit="Temperature (°C)" max={40}
            series={validTerms(config.input, temperatureRange).map(term => ({ color: colors[config.input.indexOf(term)], lines: membershipLines(term) }))}
            marker={marker} handles={handlesFor(config.input, temperatureRange)} move={(handle, x) => dragTerm('input', 40, handle, x)} />
          <div className="legend">{config.input.map((term, i) => <span key={term.id}>
            <span className="swatch" style={{ background: colors[i] }} />{term.label} <strong>{result?.degrees.get(term.id)?.toFixed(3) ?? '—'}</strong>
          </span>)}</div>
          <details><summary>Edit temperature breakpoints</summary>
            <TermEditor terms={config.input} range={temperatureRange} patch={(id, shape) => patchTerm('input', id, shape)} /></details>
        </Panel>
        <Panel title="Fan-speed output">
          <Plot label="Clipped consequents, aggregate membership and centroid" unit="Fan speed (%)" max={100}
            series={[
              ...validTerms(config.output, fanRange).map(term => ({ color: '#a2aeb7', lines: membershipLines(term) })),
              ...(result ? [{ color: '#125654', lines: result.aggregate, fill: true }] : []),
              ...clipped,
            ]}
            marker={centroid == null ? undefined : { x: centroid, label: `${centroid.toFixed(2)}%` }}
            handles={handlesFor(config.output, fanRange)} move={(handle, x) => dragTerm('output', 100, handle, x)} />
          <div className="legend">{config.output.map((term, i) => <span key={term.id}>
            <span className="line-key dashed" style={{ color: colors[i] }} />Clipped {term.label}
          </span>)}<span><span className="line-key" />Aggregate</span></div>
          <details><summary>Edit fan-speed breakpoints</summary>
            <TermEditor terms={config.output} range={fanRange} patch={(id, shape) => patchTerm('output', id, shape)} /></details>
        </Panel>
      </div>
    </div>
    <Observations headers={['Temperature', 'Cold', 'Warm', 'Hot', 'Fan speed', 'Configuration']}
      empty={!rows.length} onClear={() => setRows([])}>
      {rows.map((row, i) => <tr key={i}>
        <td>{row.temperature} °C</td>{row.degrees.map((degree, j) => <td key={j}>{degree.toFixed(3)}</td>)}
        <td>{row.fan === null ? 'Undefined' : `${row.fan.toFixed(4)}%`}</td>
        <td><details><summary>View settings</summary><p>{row.rules}</p><p>{row.terms}</p></details></td>
      </tr>)}
    </Observations>
  </Experiment>
}
