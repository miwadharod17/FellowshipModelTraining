import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  createEvolution, defaults, distanceMatrix, generateCities, orderCrossover,
  rouletteProbabilities, swapMutation, tourLength, validateConfig,
} from '../src/core/tsp.ts'
import type { City } from '../src/core/tsp.ts'

const rectangle = [[0, 0], [0, 3], [4, 3], [4, 0]].map(([x, y], id) => ({ id, x, y }))

function exhaustive(cities: readonly City[], path = [0], remaining = cities.slice(1).map((_, i) => i + 1)): number {
  if (remaining.length) return Math.min(...remaining.map(i => exhaustive(cities, [...path, i], remaining.filter(j => j !== i))))
  return path.reduce((sum, index, i) => {
    const next = cities[path[(i + 1) % path.length]]
    return sum + Math.sqrt((cities[index].x - next.x) ** 2 + (cities[index].y - next.y) ** 2)
  }, 0)
}

test('handbook rectangle closed tour and crossing tour have lengths 14 and 18', () => {
  const matrix = distanceMatrix(rectangle)
  assert.equal(exhaustive(rectangle), 14)
  assert.equal(tourLength([0, 1, 2, 3], matrix), 14)
  assert.equal(tourLength([0, 2, 1, 3], matrix), 18)
  const run = createEvolution(rectangle, defaults)
  assert.equal(run.current.index, 0)
  assert.equal(run.current.best.length, 14)
  assert.equal(run.current.best.fitness, 1 / 14)
  assert.equal(run.population.find(individual => individual.length === 18)?.fitness, 1 / 18)
})

test('handbook roulette probabilities reflect relative fitness', () => {
  assert.deepEqual(rouletteProbabilities([1, 2, 3, 4]), [0.1, 0.2, 0.3, 0.4])
  assert.throws(() => rouletteProbabilities([1, 0]))
})

test('handbook order crossover and swap examples', () => {
  const first = [1, 2, 3, 4, 5, 6, 7, 8]
  const second = [3, 7, 5, 1, 6, 8, 2, 4]
  assert.deepEqual(orderCrossover(first, second, 2, 4), [1, 6, 3, 4, 5, 8, 2, 7])
  assert.deepEqual(swapMutation([1, 2, 3, 4, 5], 1, 4), [1, 5, 3, 4, 2])
})

test('population 50 and two elites produce exactly 48 offspring and preserve the elite records', () => {
  const engine = createEvolution(generateCities(20, 42), { ...defaults, population: 50 })
  const elites = engine.population.slice(0, 2)
  const original = structuredClone(elites)
  const next = engine.advance()
  assert.equal(next.offspring, 48)
  assert.equal(engine.population.length, 50)
  assert.ok(elites.every(elite => engine.population.includes(elite)))
  assert.deepEqual(elites, original)
})

test('population size, permutations and best fitness hold for many seeded evolutions', () => {
  const cities = generateCities(12, 42)
  const expected = cities.map((_, i) => i)
  for (const selection of ['roulette', 'tournament'] as const) {
    for (let seed = 0; seed < 16; seed++) {
      const population = 19 + seed % 2
      const engine = createEvolution(cities,
        { ...defaults, population, generations: 20, selection, evolutionSeed: seed })
      let previous = engine.initial.best.fitness
      while (!engine.done) {
        const generation = engine.advance()
        assert.equal(generation.offspring, population - 2)
        assert.equal(engine.population.length, population)
        assert.ok(generation.best.fitness >= previous)
        assert.equal(generation.bestSoFar.fitness, generation.best.fitness)
        previous = generation.best.fitness
        for (const { tour } of engine.population) assert.deepEqual([...tour].sort((a, b) => a - b), expected)
      }
      assert.equal(engine.current.index, 20)
      assert.equal(engine.advance(), engine.current)
    }
  }
})

test('crossover and mutation endpoints act per pair and per offspring on an odd remainder', () => {
  const cities = generateCities(8, 42)
  for (const rate of [0, 1]) {
    const engine = createEvolution(cities, { ...defaults, population: 5, crossover: rate, mutation: rate })
    const next = engine.advance()
    assert.equal(next.offspring, 3)
    assert.equal(next.crossoverPairs, rate * 2)
    assert.equal(next.mutations, rate * 3)
  }
})

test('separate city and evolution seeds replay a full generation history', () => {
  const cities = generateCities(20, 42)
  assert.deepEqual(generateCities(20, 42), cities)
  assert.notDeepEqual(generateCities(20, 43), cities)
  const fingerprint = JSON.stringify(cities)
  function history(seed: number) {
    const engine = createEvolution(cities, { ...defaults, evolutionSeed: seed })
    const out = [engine.initial]
    while (!engine.done) out.push(engine.advance())
    return out
  }
  const first = history(42)
  assert.equal(first.length, 201)
  assert.deepEqual(history(42), first)
  assert.notDeepEqual(history(43), first)
  assert.equal(JSON.stringify(cities), fingerprint)
})

test('invalid settings, seeds and degenerate city instances are rejected', () => {
  for (const settings of [
    { population: 1 }, { generations: 0 }, { crossover: NaN }, { mutation: 1.001 },
    { elites: 100 }, { tournament: 101 }, { evolutionSeed: -1 }, { evolutionSeed: 2.5 },
  ]) assert.throws(() => validateConfig({ ...defaults, ...settings }))
  assert.throws(() => generateCities(2, 42), /City count/)
  assert.throws(() => distanceMatrix(rectangle.map(city => ({ ...city, x: 0, y: 0 }))), /coincide/)
  assert.throws(() => distanceMatrix(rectangle.map(city => ({ ...city, id: 0 }))), /distinct/)
})

test('tiny seeded TSP results respect an independent exhaustive optimum and converge on the fixture', () => {
  const cities = generateCities(6, 25)
  const optimum = exhaustive(cities)
  const engine = createEvolution(cities, { ...defaults, generations: 30, evolutionSeed: 17 })
  while (!engine.done) engine.advance()
  const best = engine.current.bestSoFar.length
  assert.ok(best >= optimum - 1e-9)
  assert.ok(Math.abs(best - optimum) < 1e-9)
})
