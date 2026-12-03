export type Value = number | string
type Pair = (left: Value, right: Value) => boolean
export type Variable = { id: string; domain: readonly Value[]; given?: Value }
export type Problem = {
  variables: readonly Variable[]
  unary?: readonly { variable: string; accepts: (value: Value) => boolean }[]
  binary: readonly { left: string; right: string; accepts: Pair }[]
}
export type Solver = 'backtracking' | 'forward' | 'mac'
export type Options = { solver: Solver; mrv: boolean; degree: boolean }
export type Status = 'running' | 'solved' | 'unsatisfiable' | 'invalid' | 'cancelled' | 'consistent'
export type Counters = { assignments: number; backtracks: number; pruned: number }
export type Event = {
  kind: 'attempt' | 'assign' | 'conflict' | 'prune' | 'restore' | 'backtrack' | 'complete'
  variable?: string
  value?: Value
  neighbors?: readonly string[]
  message: string
}
export type Snapshot = {
  status: Status
  assignments: ReadonlyMap<string, Value>
  domains: ReadonlyMap<string, readonly Value[]>
  counters: Counters
  event?: Event
  recentChanges: ReadonlyMap<string, 'prune' | 'restore'>
}

export const solvers: Record<Solver, string> = {
  backtracking: 'Backtracking',
  forward: 'Forward checking',
  mac: 'AC-3 with MAC',
}

export function revise(left: readonly Value[], right: readonly Value[], accepts: Pair) {
  return left.filter(x => !right.some(y => accepts(x, y)))
}

export function createSearch(problem: Problem, options: Options, propagationOnly = false) {
  const { variables, binary, unary = [] } = problem
  const domains = new Map<string, Value[]>()
  const assignment = new Map<string, Value>()
  const neighbors = new Map<string, Map<string, Pair[]>>()
  const given = new Map<string, Value>()
  const counters: Counters = { assignments: 0, backtracks: 0, pruned: 0 }
  const trail: { id: string; value: Value; index: number }[] = []
  const changes = new Map<string, 'prune' | 'restore'>()
  let status: Status = 'running'
  let event: Event | undefined

  function finish(result: Status, message: string): Event {
    status = result
    return { kind: 'complete', message }
  }

  function validate() {
    if (!variables.length) throw new Error('Add at least one variable.')
    for (const { id, domain, given: clue } of variables) {
      if (!id.trim() || domains.has(id)) throw new Error('Variable IDs must be unique and nonempty.')
      if (!domain.length || new Set(domain).size !== domain.length ||
          domain.some(value => typeof value === 'number' && !Number.isFinite(value))) {
        throw new Error(`Domain for ${id} must contain distinct, valid values.`)
      }
      if (clue !== undefined && !domain.includes(clue)) throw new Error(`Clue for ${id} is outside its domain.`)
      domains.set(id, clue === undefined ? [...domain] : [clue])
      neighbors.set(id, new Map())
      if (clue !== undefined) {
        given.set(id, clue)
        assignment.set(id, clue)
      }
    }
    for (const { variable, accepts } of unary) {
      if (!domains.has(variable)) throw new Error(`Unknown variable ${variable} in unary constraint.`)
      const clue = given.get(variable)
      if (clue !== undefined && !accepts(clue)) throw new Error(`Clue for ${variable} violates a unary constraint.`)
    }
    for (const { left, right, accepts } of binary) {
      if (left === right || !neighbors.has(left) || !neighbors.has(right)) {
        throw new Error('Binary constraints must link two distinct existing variables.')
      }
      const l = given.get(left)
      const r = given.get(right)
      if (l !== undefined && r !== undefined && !accepts(l, r)) throw new Error(`Conflicting clues at ${left} and ${right}.`)
      addArc(left, right, accepts)
      addArc(right, left, (y, x) => accepts(x, y))
    }
  }

  function addArc(from: string, to: string, accepts: Pair) {
    const arcs = neighbors.get(from)!
    const tests = arcs.get(to) ?? []
    tests.push(accepts)
    arcs.set(to, tests)
  }

  function assignedConflicts(id: string, value: Value) {
    return [...neighbors.get(id)!].filter(([peer, tests]) => {
      const other = assignment.get(peer)
      return other !== undefined && !tests.every(check => check(value, other))
    }).map(([peer]) => peer)
  }

  function* prune(id: string, values: readonly Value[], cause: string): Generator<Event, void> {
    const domain = domains.get(id)!
    for (const value of values) {
      const index = domain.indexOf(value)
      trail.push({ id, value, index })
      domain.splice(index, 1)
      counters.pruned++
      changes.set(id, 'prune')
      yield { kind: 'prune', variable: id, value, message: `Removed ${value} from ${id}. ${cause}` }
    }
  }

  function restoreLast() {
    const { id, value, index } = trail.pop()!
    domains.get(id)!.splice(index, 0, value)
    return { id, value }
  }

  function* restore(marker: number): Generator<Event, void> {
    while (trail.length > marker) {
      const { id, value } = restoreLast()
      changes.set(id, 'restore')
      yield { kind: 'restore', variable: id, value, message: `Restored candidate ${value} in ${id}.` }
    }
  }

  function* forward(id: string): Generator<Event, boolean> {
    for (const [peer, tests] of neighbors.get(id)!) {
      if (assignment.has(peer)) continue
      const value = assignment.get(id)!
      const removed = domains.get(peer)!.filter(other => !tests.every(check => check(value, other)))
      yield* prune(peer, removed, `Forward check from ${id}.`)
      if (!domains.get(peer)!.length) {
        yield { kind: 'conflict', variable: peer, neighbors: [id], message: `No candidates remain in ${peer}.` }
        return false
      }
    }
    return true
  }

  function* ac3(seeds: readonly (readonly [string, string])[]): Generator<Event, boolean> {
    // A pending arc appears once. Deleting it before revision allows later requeueing.
    const pending = new Map(seeds.map(([a, b]) => [JSON.stringify([a, b]), [a, b] as const]))
    while (pending.size) {
      const [key, [from, to]] = pending.entries().next().value!
      pending.delete(key)
      const tests = neighbors.get(from)!.get(to)!
      const removed = revise(domains.get(from)!, domains.get(to)!, (x, y) => tests.every(check => check(x, y)))
      if (!removed.length) continue
      yield* prune(from, removed, `AC-3 found no support in ${to}.`)
      if (!domains.get(from)!.length) {
        yield { kind: 'conflict', variable: from, neighbors: [to], message: `Arc consistency emptied ${from}.` }
        return false
      }
      for (const peer of neighbors.get(from)!.keys()) {
        if (peer !== to) pending.set(JSON.stringify([peer, from]), [peer, from])
      }
    }
    return true
  }

  function chooseVariable() {
    let best: string | undefined
    let bestRemaining = Infinity
    let bestDegree = -1
    for (const { id } of variables) {
      if (assignment.has(id)) continue
      if (!options.mrv) return id
      const remaining = domains.get(id)!.filter(value => !assignedConflicts(id, value).length).length
      const degree = options.degree ? [...neighbors.get(id)!.keys()].filter(peer => !assignment.has(peer)).length : 0
      if (remaining < bestRemaining || (remaining === bestRemaining && degree > bestDegree)) {
        best = id
        bestRemaining = remaining
        bestDegree = degree
      }
    }
    return best
  }

  function* search(): Generator<Event, boolean> {
    const id = chooseVariable()
    if (id === undefined) return true
    for (const value of [...domains.get(id)!]) {
      counters.assignments++
      yield { kind: 'attempt', variable: id, value, message: `Trying ${id} = ${value}.` }
      const conflicts = assignedConflicts(id, value)
      if (conflicts.length) {
        yield { kind: 'conflict', variable: id, value, neighbors: conflicts, message: `${id} conflicts with ${conflicts.join(', ')}.` }
        continue
      }
      const marker = trail.length
      assignment.set(id, value)
      yield { kind: 'assign', variable: id, value, message: `Assigned ${value} to ${id}.` }
      let valid = true
      if (options.solver !== 'backtracking') {
        yield* prune(id, domains.get(id)!.filter(candidate => candidate !== value), 'Restricted to the chosen value.')
        valid = options.solver === 'forward'
          ? yield* forward(id)
          : yield* ac3([...neighbors.get(id)!.keys()].map(peer => [peer, id]))
      }
      if (valid && (yield* search())) return true
      assignment.delete(id)
      counters.backtracks++
      yield { kind: 'backtrack', variable: id, value, message: `Backtracked from ${id} = ${value}.` }
      yield* restore(marker)
    }
    return false
  }

  function* run(): Generator<Event, void> {
    for (const { variable, accepts } of unary) {
      yield* prune(variable, domains.get(variable)!.filter(value => !accepts(value)), 'Unary restriction.')
      if (!domains.get(variable)!.length) {
        yield finish('unsatisfiable', `Unary restrictions emptied ${variable}.`)
        return
      }
    }
    if (propagationOnly || options.solver === 'mac') {
      const arcs = [...neighbors].flatMap(([id, peers]) => [...peers.keys()].map(peer => [id, peer] as const))
      if (!(yield* ac3(arcs))) {
        yield finish('unsatisfiable', 'Propagation found a contradiction.')
        return
      }
    } else if (options.solver === 'forward') {
      for (const id of given.keys()) {
        if (!(yield* forward(id))) {
          yield finish('unsatisfiable', 'Forward checking from the clues found a contradiction.')
          return
        }
      }
    }
    if (propagationOnly) {
      yield finish('consistent', 'Arc consistency reached. Search is still needed to establish a solution.')
    } else if (yield* search()) {
      yield finish('solved', 'Found a complete assignment that satisfies every constraint.')
    } else {
      yield finish('unsatisfiable', 'All search branches failed.')
    }
  }

  try {
    validate()
  } catch (error) {
    event = finish('invalid', (error as Error).message)
  }
  const trace = run()

  return {
    advance(maxEvents = 1, deadline = Infinity) {
      changes.clear()
      for (let i = 0; i < maxEvents && status === 'running'; i++) {
        const next = trace.next()
        if (next.done) break
        event = next.value
        if (performance.now() >= deadline) break
      }
      return event
    },
    cancel() {
      if (status !== 'running') return
      trace.return()
      while (trail.length) restoreLast()
      assignment.clear()
      for (const [id, value] of given) assignment.set(id, value)
      changes.clear()
      event = finish('cancelled', 'Cancelled. Restored the initial domains and clues.')
    },
    snapshot(): Snapshot {
      return {
        status,
        assignments: new Map(assignment),
        domains: new Map([...domains].map(([id, values]) => [id, [...values]])),
        counters: { ...counters },
        event,
        recentChanges: new Map(changes),
      }
    },
  }
}
