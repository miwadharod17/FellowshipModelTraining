export type Universe = readonly [number, number]
export type Shape =
  | { kind: 'triangle'; points: readonly [number, number, number] }
  | { kind: 'trapezoid'; points: readonly [number, number, number, number] }
export type Membership = Shape & { id: string; label: string }
export type Predicate = { term: string; negated?: boolean }
export type Rule = { id: number; when: readonly Predicate[]; join: 'and' | 'or'; then: string }
export type Controller = { input: readonly Membership[]; output: readonly Membership[]; rules: readonly Rule[] }
export type Line = { x0: number; x1: number; y0: number; y1: number }

export const temperatureRange = [0, 40] as const
export const fanRange = [0, 100] as const

export const defaults: Controller = {
  input: [
    { id: 'cold', label: 'Cold', kind: 'triangle', points: [0, 0, 20] },
    { id: 'warm', label: 'Warm', kind: 'triangle', points: [10, 20, 30] },
    { id: 'hot', label: 'Hot', kind: 'triangle', points: [20, 40, 40] },
  ],
  output: [
    { id: 'low', label: 'Low', kind: 'triangle', points: [0, 0, 50] },
    { id: 'medium', label: 'Medium', kind: 'triangle', points: [25, 50, 75] },
    { id: 'high', label: 'High', kind: 'triangle', points: [50, 100, 100] },
  ],
  rules: [
    { id: 1, when: [{ term: 'cold' }], join: 'and', then: 'low' },
    { id: 2, when: [{ term: 'warm' }], join: 'and', then: 'medium' },
    { id: 3, when: [{ term: 'hot' }], join: 'and', then: 'high' },
  ],
}

export const fuzzyAnd = Math.min
export const fuzzyOr = Math.max
export const fuzzyNot = (degree: number) => 1 - degree

function corners(shape: Shape): readonly [number, number, number, number] {
  if (shape.kind === 'trapezoid') return shape.points
  const [a, b, c] = shape.points
  return [a, b, b, c]
}

export function validateShape(shape: Shape, [min, max]: Universe) {
  const points = shape.points
  if (points.length !== (shape.kind === 'triangle' ? 3 : 4) ||
      points.some((x, i) => !Number.isFinite(x) || x < min || x > max || (i > 0 && x < points[i - 1]))) {
    throw new Error('Use finite, ascending breakpoints within the axis range.')
  }
  if (points[0] === points.at(-1)) throw new Error('A membership set needs a positive width.')
}

export function membership(x: number, shape: Shape) {
  const [a, b, c, d] = corners(shape)
  if (x < a || x > d) return 0
  if (x >= b && x <= c) return 1
  return x < b ? (x - a) / (b - a) : (d - x) / (d - c)
}

export function membershipLines(shape: Shape): Line[] {
  const [a, b, c, d] = corners(shape)
  return [
    { x0: a, x1: b, y0: 0, y1: 1 },
    { x0: b, x1: c, y0: 1, y1: 1 },
    { x0: c, x1: d, y0: 1, y1: 0 },
  ].filter(line => line.x0 < line.x1)
}

function height(line: Line, x: number) {
  return line.y0 + (line.y1 - line.y0) * ((x - line.x0) / (line.x1 - line.x0))
}

function clip(shape: Shape, strength: number): Line[] {
  if (strength === 0) return []
  return membershipLines(shape).flatMap(line => {
    const { x0, x1, y0, y1 } = line
    if (strength >= Math.max(y0, y1)) return [line]
    if (strength <= Math.min(y0, y1)) return [{ x0, x1, y0: strength, y1: strength }]
    const cut = x0 + (x1 - x0) * (strength - y0) / (y1 - y0)
    return [
      { x0, x1: cut, y0: Math.min(y0, strength), y1: strength },
      { x0: cut, x1, y0: strength, y1: Math.min(y1, strength) },
    ]
  })
}

function upperEnvelope(lines: readonly Line[], universe: Universe) {
  const boundaries = [...new Set([...universe, ...lines.flatMap(line => [line.x0, line.x1])])].sort((a, b) => a - b)
  const envelope: Line[] = []
  for (let i = 1; i < boundaries.length; i++) {
    const start = boundaries[i - 1]
    const end = boundaries[i]
    const active = lines.filter(line => line.x0 <= start && end <= line.x1)
    const splits = new Set([start, end])
    for (let a = 0; a < active.length; a++) {
      for (let b = a + 1; b < active.length; b++) {
        const lo = height(active[a], start) - height(active[b], start)
        const hi = height(active[a], end) - height(active[b], end)
        if (lo * hi < 0) splits.add(start + (end - start) * lo / (lo - hi))
      }
    }
    const xs = [...splits].sort((a, b) => a - b)
    for (let j = 1; j < xs.length; j++) {
      const [x0, x1] = [xs[j - 1], xs[j]]
      const mid = (x0 + x1) / 2
      let best: Line = { x0, x1, y0: 0, y1: 0 }
      for (const line of active) {
        if (height(line, mid) > height(best, mid)) best = line
      }
      envelope.push({ x0, x1, y0: height(best, x0), y1: height(best, x1) })
    }
  }
  return envelope
}

export function integrate(lines: readonly Line[]) {
  let area = 0
  let moment = 0
  for (const { x0, x1, y0, y1 } of lines) {
    const width = x1 - x0
    const localArea = width * (y0 + y1) / 2
    area += localArea
    moment += x0 * localArea + width ** 2 * (y0 + 2 * y1) / 6
  }
  return { area, moment, centroid: area > 0 ? moment / area : null }
}

export function infer(temperature: number, config: Controller) {
  if (!Number.isFinite(temperature) || temperature < temperatureRange[0] || temperature > temperatureRange[1]) {
    throw new Error('Temperature must be between 0 and 40 °C.')
  }
  config.input.forEach(term => validateShape(term, temperatureRange))
  config.output.forEach(term => validateShape(term, fanRange))
  const degrees = new Map(config.input.map(term => [term.id, membership(temperature, term)]))
  const outputs = new Map(config.output.map(term => [term.id, term]))
  if (degrees.size !== config.input.length || outputs.size !== config.output.length ||
      new Set(config.rules.map(rule => rule.id)).size !== config.rules.length) {
    throw new Error('Membership terms and rules need distinct IDs.')
  }
  const firing = config.rules.map(rule => {
    const output = outputs.get(rule.then)
    if (!output || !rule.when.length || !['and', 'or'].includes(rule.join)) {
      throw new Error(`Rule ${rule.id} needs an antecedent, a valid operator and a fan-speed term.`)
    }
    const values = rule.when.map(({ term, negated }) => {
      const value = degrees.get(term)
      if (value === undefined) throw new Error(`Rule ${rule.id} refers to an unknown temperature term.`)
      return negated ? fuzzyNot(value) : value
    })
    const strength = (rule.join === 'and' ? fuzzyAnd : fuzzyOr)(...values)
    return { id: rule.id, strength, output: rule.then, clipped: clip(output, strength) }
  })
  const aggregate = upperEnvelope(firing.flatMap(rule => rule.clipped), fanRange)
  const integral = integrate(aggregate)
  return { degrees, firing, aggregate, ...integral, status: integral.centroid === null ? 'no-output' : 'ok' }
}
