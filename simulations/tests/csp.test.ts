import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createSearch, revise } from '../src/core/csp.ts'
import type { Event, Options, Problem, Snapshot, Solver, Value } from '../src/core/csp.ts'
import { cellId, scheduling, sudoku, sudokuPresets } from '../src/core/puzzles.ts'

const modes: Solver[] = ['backtracking', 'forward', 'mac']
const plain: Options = { solver: 'backtracking', mrv: false, degree: false }
const ne = (a: Value, b: Value) => a !== b
const link = (left: string, right: string) => ({ left, right, accepts: ne })
const chain = { variables: ['A', 'B', 'C'].map(id => ({ id, domain: ['R', 'G'] })),
  binary: [link('A', 'B'), link('B', 'C')] }
const triangle = { ...chain, binary: [...chain.binary, link('A', 'C')] }

function complete(engine: ReturnType<typeof createSearch>, batch = 1000) {
  let result = engine.snapshot()
  for (let pass = 0; result.status === 'running'; pass++) {
    assert.ok(pass < 500_000, 'CSP failed to terminate')
    engine.advance(batch)
    result = engine.snapshot()
  }
  return result
}

test('handbook two-color chain prunes only the forward neighbor and solves in three attempts', () => {
  const solver = createSearch(chain, { ...plain, solver: 'forward' })
  for (let step = 0; step < 8; step++) {
    if (solver.advance()?.variable === 'B') break
  }
  const during = solver.snapshot()
  assert.equal(during.event?.kind, 'prune')
  assert.deepEqual(during.domains.get('B'), ['G'])
  assert.deepEqual(during.domains.get('C'), ['R', 'G'])
  const result = complete(solver)
  assert.equal(result.status, 'solved')
  assert.deepEqual([...result.assignments.values()], ['R', 'G', 'R'])
  assert.equal(result.counters.assignments, 3)
  assert.equal(result.counters.backtracks, 0)
})

test('standalone AC-3 leaves the two-color triangle arc-consistent but search proves unsatisfiable', () => {
  const propagation = complete(createSearch(triangle, plain, true))
  assert.equal(propagation.status, 'consistent')
  assert.equal(propagation.assignments.size, 0)
  assert.equal(propagation.counters.assignments, 0)
  assert.deepEqual([...propagation.domains.values()], [['R', 'G'], ['R', 'G'], ['R', 'G']])
  for (const solver of modes) assert.equal(complete(createSearch(triangle, { ...plain, solver })).status, 'unsatisfiable')
})

test('handbook REVISE and standalone AC-3 apply both directions of A < B', () => {
  const domain = [1, 2, 3]
  const less = (a: Value, b: Value) => Number(a) < Number(b)
  assert.deepEqual(revise(domain, domain, less), [3])
  assert.deepEqual(revise(domain, domain, (a, b) => less(b, a)), [1])
  const problem: Problem = { variables: [{ id: 'A', domain }, { id: 'B', domain }],
    binary: [{ left: 'A', right: 'B', accepts: less }] }
  const snapshot = complete(createSearch(problem, plain, true))
  assert.deepEqual([...snapshot.domains.values()], [[1, 2], [2, 3]])
  assert.deepEqual(snapshot.counters, { assignments: 0, backtracks: 0, pruned: 2 })
})

test('unary restrictions and multiple constraints on one arc share the same support', () => {
  const problem: Problem = {
    variables: [{ id: 'A', domain: [1, 2, 3] }, { id: 'B', domain: [1, 2, 3] }],
    unary: [{ variable: 'B', accepts: b => b !== 3 }],
    binary: [
      { left: 'A', right: 'B', accepts: (a, b) => Number(a) <= Number(b) },
      { left: 'A', right: 'B', accepts: (a, b) => a !== b },
    ],
  }
  const result = complete(createSearch(problem, plain, true))
  assert.deepEqual([...result.domains.values()], [[1], [2]])
  assert.equal(result.counters.assignments, 0)
})

test('handbook Sudoku cell with used values 1 through 7 has candidates 8 and 9', () => {
  const problem = sudoku('003400000\n700000000\n000000000\n500000000\n600000000\n000000000\n000000000\n000000000\n000000000'
    .replace('003400000', '023410000'))
  const result = complete(createSearch(problem, plain, true))
  assert.equal(result.status, 'consistent')
  assert.deepEqual(result.domains.get('R1C1'), [8, 9])
})

function verifySudoku(problem: Problem, result: Snapshot) {
  assert.equal(result.status, 'solved')
  const value = (row: number, col: number) => Number(result.assignments.get(cellId(row, col)))
  const digits = [1, 2, 3, 4, 5, 6, 7, 8, 9]
  for (let i = 0; i < 9; i++) {
    assert.deepEqual(digits.map((_, j) => value(i, j)).sort(), digits)
    assert.deepEqual(digits.map((_, j) => value(j, i)).sort(), digits)
    assert.deepEqual(digits.map((_, j) => value(Math.floor(i / 3) * 3 + Math.floor(j / 3), (i % 3) * 3 + j % 3)).sort(), digits)
  }
  for (const { id, given } of problem.variables) {
    if (given !== undefined) assert.equal(result.assignments.get(id), given)
  }
}

for (const name of ['Easy', 'Hard'] as const) {
  for (const solver of modes) test(`${name} Sudoku satisfies all units and clues with ${solver}`, () => {
    const problem = sudoku(sudokuPresets[name])
    verifySudoku(problem, complete(createSearch(problem, { solver, mrv: true, degree: true })))
  })
}

test('duplicate givens are invalid and a well-formed impossible Sudoku is unsatisfiable', () => {
  const invalid = sudoku(sudokuPresets.Easy.replace('5300', '5500'))
  const impossible = sudoku(sudokuPresets.Easy.replace('5300', '5310'))
  assert.equal(createSearch(invalid, plain).snapshot().status, 'invalid')
  const result = complete(createSearch(impossible, { solver: 'mac', mrv: true, degree: true }))
  assert.equal(result.status, 'unsatisfiable')
})

test('a failed nested branch restores all removed candidates in original order', () => {
  const problem: Problem = {
    variables: ['A', 'B', 'C', 'D'].map(id => ({ id, domain: id === 'D' ? [0, 1, 2] : [0, 1] })),
    binary: [link('B', 'C'), link('B', 'D'), link('C', 'D'),
      { left: 'A', right: 'D', accepts: (a, d) => a === 1 || d !== 2 }],
  }
  for (const solver of ['forward', 'mac'] as const) {
    const engine = createSearch(problem, { ...plain, solver })
    const restored: Event[] = []
    let revertedParent = false
    while (engine.snapshot().status === 'running') {
      const event = engine.advance()!
      if (event.kind === 'restore') restored.push(event)
      if (event.kind === 'attempt' && event.variable === 'A' && event.value === 1) {
        revertedParent = true
        assert.deepEqual(engine.snapshot().domains.get('D'), [0, 1, 2])
      }
    }
    assert.ok(revertedParent)
    assert.ok(restored.some(e => e.variable === 'D' && e.value === 2))
    assert.ok(restored.some(e => e.variable === 'D' && e.value === 0))
    assert.ok(restored.some(e => e.variable === 'D' && e.value === 1))
    const result = engine.snapshot()
    assert.equal(result.status, 'solved')
    assert.equal(result.assignments.get('D'), 2)
    assert.ok(result.counters.backtracks >= 3)
  }
})

test('scheduling outcomes and selected slots agree with independent enumeration', () => {
  for (const harder of [false, true]) {
    const exams = 'AI: Monday, Tuesday\nSystems: Monday, Tuesday\nStats: Monday, Tuesday'
    const conflicts = 'AI, Systems\nSystems, Stats' + (harder ? '\nAI, Stats' : '')
    const problem = scheduling(exams, conflicts)
    const reference: string[][] = []
    const slots = ['Monday', 'Tuesday']
    for (const ai of slots) for (const sys of slots) for (const stats of slots) {
      if (ai !== sys && sys !== stats && (!harder || ai !== stats)) reference.push([ai, sys, stats])
    }
    for (const solver of modes) {
      const result = complete(createSearch(problem, { ...plain, solver }))
      assert.equal(result.status, reference.length ? 'solved' : 'unsatisfiable')
      if (reference.length) assert.ok(reference.some(row => row.join() === [...result.assignments.values()].join()))
    }
  }
  assert.throws(() => scheduling('Unlabelled', ''), /Exam name/)
  assert.equal(createSearch(scheduling('AI: Monday', 'AI, Missing'), plain).snapshot().status, 'invalid')
})

test('search attempts count immediate rejection, while backtracks count only failed applied decisions', () => {
  const result = complete(createSearch(chain, plain))
  assert.deepEqual(result.counters, { assignments: 4, backtracks: 0, pruned: 0 })
  const failed = complete(createSearch(triangle, plain))
  assert.deepEqual(failed.counters, { assignments: 10, backtracks: 4, pruned: 0 })
})

test('MRV selects a smaller domain and degree breaks only a matching MRV score', () => {
  const problem: Problem = {
    variables: [{ id: 'A', domain: [1, 2, 3] }, { id: 'B', domain: [1, 2] },
      { id: 'C', domain: [1, 2] }, { id: 'D', domain: [1, 2, 3] }],
    binary: [link('C', 'A'), link('C', 'D'), link('B', 'A')],
  }
  assert.equal(createSearch(problem, { ...plain, mrv: true }).advance()?.variable, 'B')
  assert.equal(createSearch(problem, { ...plain, mrv: true, degree: true }).advance()?.variable, 'C')
  assert.equal(createSearch(problem, plain).advance()?.variable, 'A')
})

test('bounded playback yields the same solution, domains and counters regardless of batch size', () => {
  const problem = sudoku(sudokuPresets.Easy)
  for (const solver of modes) {
    const options = { solver, mrv: true, degree: true }
    const slow = complete(createSearch(problem, options), 1)
    const fast = complete(createSearch(problem, options), 2500)
    assert.deepEqual(slow.assignments, fast.assignments)
    assert.deepEqual(slow.domains, fast.domains)
    assert.deepEqual(slow.counters, fast.counters)
  }
})

test('cancellation restores domains without new counts and a new run resets state', () => {
  const engine = createSearch(chain, { ...plain, solver: 'forward' })
  engine.advance(4)
  const progressed = engine.snapshot()
  assert.ok(progressed.counters.pruned > 0)
  engine.cancel()
  const cancelled = engine.snapshot()
  assert.equal(cancelled.status, 'cancelled')
  assert.deepEqual(cancelled.counters, progressed.counters)
  assert.deepEqual([...cancelled.domains.values()], [['R', 'G'], ['R', 'G'], ['R', 'G']])
  assert.equal(cancelled.assignments.size, 0)
  engine.advance(100)
  assert.deepEqual(engine.snapshot(), cancelled)
  const reset = createSearch(chain, { ...plain, solver: 'forward' })
  assert.deepEqual(reset.snapshot().counters, { assignments: 0, backtracks: 0, pruned: 0 })
  assert.equal(complete(reset).status, 'solved')
})
