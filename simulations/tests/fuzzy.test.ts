import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  defaults, fuzzyAnd, fuzzyNot, fuzzyOr, infer, integrate, membership, validateShape,
} from '../src/core/fuzzy.ts'
import type { Controller, Line, Shape } from '../src/core/fuzzy.ts'

function near(actual: number | null | undefined, expected: number, tolerance = 1e-9) {
  assert.ok(actual != null && Math.abs(actual - expected) <= tolerance, `Expected ${expected}, got ${actual}`)
}

test('handbook triangular membership and Zadeh operators', () => {
  near(membership(24, { kind: 'triangle', points: [10, 20, 30] }), 0.6)
  near(fuzzyAnd(0.4, 0.7), 0.4)
  near(fuzzyOr(0.4, 0.7), 0.7)
  near(fuzzyNot(0.7), 0.3)
})

for (const [temperature, expected, degrees] of [
  [5, 17.5, [0.75, 0, 0]], [15, 40.2146464646, [0.25, 0.5, 0]],
  [20, 50, [0, 1, 0]], [25, 59.7853535354, [0, 0.5, 0.25]], [35, 82.5, [0, 0, 0.75]],
] as const) {
  test(`handbook controller at ${temperature} °C`, () => {
    const result = infer(temperature, defaults)
    near(result.centroid, expected)
    assert.deepEqual([...result.degrees.values()], [...degrees])
    assert.deepEqual(result.firing.map(rule => rule.strength), [...degrees])
  })
}

test('triangular and trapezoidal shoulders and plateau include their endpoints', () => {
  const left = { kind: 'triangle', points: [0, 0, 20] } as const
  const right = { kind: 'triangle', points: [20, 40, 40] } as const
  const plateau = { kind: 'trapezoid', points: [5, 10, 15, 20] } as const
  const trapLeft = { kind: 'trapezoid', points: [0, 0, 5, 10] } as const
  const trapRight = { kind: 'trapezoid', points: [30, 35, 40, 40] } as const
  for (const [shape, x, expected] of [
    [left, -1, 0], [left, 0, 1], [left, 20, 0],
    [right, 20, 0], [right, 40, 1], [right, 41, 0],
    [trapLeft, 0, 1], [trapRight, 40, 1],
    [plateau, 5, 0], [plateau, 7.5, 0.5], [plateau, 10, 1],
    [plateau, 12.5, 1], [plateau, 15, 1], [plateau, 17.5, 0.5], [plateau, 20, 0],
  ] as const) near(membership(x, shape), expected)
})

test('overlapping clipped consequents use max, not sum', () => {
  const result = infer(15, defaults)
  near(result.area, 825 / 32)
  near(result.moment, 398125 / 384)
  const valueAt = (lines: Line[], x: number) => {
    const segment = lines.find(line => x >= line.x0 && x <= line.x1)
    return segment ? segment.y0 + (segment.y1 - segment.y0) * (x - segment.x0) / (segment.x1 - segment.x0) : 0
  }
  near(valueAt(result.firing[0].clipped, 33.75), 0.25)
  near(valueAt(result.firing[1].clipped, 33.75), 0.35)
  near(valueAt(result.aggregate, 33.75), 0.35)
  near(valueAt(result.aggregate, 31.25), 0.25)
})

test('editable rules combine predicates and clip each consequent independently', () => {
  const config: Controller = {
    ...defaults,
    rules: [
      { id: 1, when: [{ term: 'cold', negated: true }, { term: 'warm' }], join: 'and', then: 'medium' },
      { id: 2, when: [{ term: 'cold', negated: true }, { term: 'warm' }], join: 'or', then: 'high' },
    ],
  }
  const result = infer(15, config)
  assert.deepEqual(result.firing.map(rule => rule.strength), [0.5, 0.75])
  near(Math.max(...result.firing[1].clipped.flatMap(line => [line.y0, line.y1])), 0.75)
})

test('invalid inputs, breakpoints and rule references are rejected', () => {
  const bad: Shape[] = [
    { kind: 'triangle', points: [10, 5, 15] },
    { kind: 'triangle', points: [5, 5, 5] },
    { kind: 'trapezoid', points: [0, 5, 10, 41] },
    { kind: 'triangle', points: [0, NaN, 20] },
  ]
  for (const shape of bad) assert.throws(() => validateShape(shape, [0, 40]))
  assert.throws(() => infer(41, defaults), /Temperature/)
  assert.throws(() => infer(15, { ...defaults, rules: [{ ...defaults.rules[0], then: 'invalid' }] }), /fan-speed/)
  assert.throws(() => infer(15, { ...defaults, rules: [{ ...defaults.rules[0], when: [{ term: 'invalid' }] }] }), /unknown/)
})

test('empty rule base and a valid rule base with no firing return no output', () => {
  for (const rules of [[], [defaults.rules[0]]]) {
    const output = infer(40, { ...defaults, rules })
    assert.equal(output.status, 'no-output')
    assert.equal(output.centroid, null)
    assert.equal(output.area, 0)
    assert.ok(output.firing.every(rule => rule.strength === 0))
  }
})

test('centroid stays exact when chart segments are sampled or subdivided', () => {
  const result = infer(15, defaults)
  for (const resolution of [1, 4, 23]) {
    const segments = result.aggregate.flatMap(line => Array.from({ length: resolution }, (_, i) => ({
      x0: line.x0 + (line.x1 - line.x0) * i / resolution,
      x1: line.x0 + (line.x1 - line.x0) * (i + 1) / resolution,
      y0: line.y0 + (line.y1 - line.y0) * i / resolution,
      y1: line.y0 + (line.y1 - line.y0) * (i + 1) / resolution,
    })))
    near(integrate(segments).centroid, 15925 / 396)
  }
})
