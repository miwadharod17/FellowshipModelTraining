export type City = { id: number; x: number; y: number }
export type GAConfig = {
  population: number
  generations: number
  crossover: number
  mutation: number
  selection: 'roulette' | 'tournament'
  tournament: number
  elites: number
  evolutionSeed: number
}
type Random = () => number
export type Individual = { tour: readonly number[]; length: number; fitness: number }
export type Generation = {
  index: number
  best: Individual
  bestSoFar: Individual
  averageFitness: number
  offspring: number
  crossoverPairs: number
  mutations: number
}

export const defaults: GAConfig = {
  population: 100, generations: 200, crossover: 0.8, mutation: 0.05,
  selection: 'tournament', tournament: 3, elites: 2, evolutionSeed: 42,
}
export const limits = {
  cities: [3, 100], population: [2, 240], generations: [1, 1000], seed: [0, 4294967295],
} as const

function integer(value: number, [min, max]: readonly [number, number], name: string) {
  if (!Number.isInteger(value) || value < min || value > max) {
    throw new Error(`${name} must be an integer from ${min} to ${max}.`)
  }
}

export function validateConfig(config: GAConfig) {
  const { population, generations, crossover, mutation, elites, tournament, selection, evolutionSeed } = config
  integer(population, limits.population, 'Population')
  integer(generations, limits.generations, 'Generations')
  integer(evolutionSeed, limits.seed, 'Evolution seed')
  integer(elites, [0, population - 1], 'Elites')
  if (![crossover, mutation].every(p => Number.isFinite(p) && p >= 0 && p <= 1)) {
    throw new Error('Crossover and mutation probabilities must be from 0 to 1.')
  }
  if (selection === 'tournament') integer(tournament, [2, population], 'Tournament size')
  else if (selection !== 'roulette') throw new Error('Choose roulette or tournament selection.')
}

// Mulberry32 keeps all random choices reproducible with an unsigned 32-bit seed.
export function seededRandom(seed: number): Random {
  integer(seed, limits.seed, 'Seed')
  let state = seed
  return () => {
    state = (state + 0x6D2B79F5) >>> 0
    let mixed = Math.imul(state ^ (state >>> 15), state | 1)
    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61)
    return ((mixed ^ (mixed >>> 14)) >>> 0) / 4294967296
  }
}

export function generateCities(count: number, seed: number): City[] {
  integer(count, limits.cities, 'City count')
  const random = seededRandom(seed)
  return Array.from({ length: count }, (_, id) => ({ id: id + 1, x: 100 * random(), y: 100 * random() }))
}

export function distanceMatrix(cities: readonly City[]) {
  integer(cities.length, limits.cities, 'City count')
  if (new Set(cities.map(city => city.id)).size !== cities.length ||
      cities.some(city => !Number.isFinite(city.x) || !Number.isFinite(city.y))) {
    throw new Error('Cities need distinct IDs and finite coordinates.')
  }
  const size = cities.length
  const distances = new Float64Array(size * size)
  let hasPositive = false
  for (let i = 0; i < size; i++) {
    for (let j = i + 1; j < size; j++) {
      const distance = Math.hypot(cities[i].x - cities[j].x, cities[i].y - cities[j].y)
      if (!Number.isFinite(distance * size) || (distance > 0 && !Number.isFinite(1 / distance))) {
        throw new Error('City distances exceed the supported numerical range.')
      }
      distances[i * size + j] = distances[j * size + i] = distance
      hasPositive ||= distance > 0
    }
  }
  if (!hasPositive) throw new Error('All cities coincide. Tour length and reciprocal fitness must be positive and finite.')
  return { size, distances }
}

export function tourLength(tour: readonly number[], matrix: ReturnType<typeof distanceMatrix>) {
  let length = 0
  for (let i = 0; i < tour.length; i++) {
    length += matrix.distances[tour[i] * matrix.size + tour[(i + 1) % tour.length]]
  }
  return length
}

export function rouletteProbabilities(fitness: readonly number[]) {
  const max = Math.max(...fitness)
  if (!fitness.length || fitness.some(value => !Number.isFinite(value) || value <= 0)) {
    throw new Error('Roulette selection requires positive, finite fitness.')
  }
  const weights = fitness.map(value => value / max)
  const total = weights.reduce((sum, value) => sum + value, 0)
  return weights.map(value => value / total)
}

export function orderCrossover(first: readonly number[], second: readonly number[], low: number, high: number) {
  const size = first.length
  const child = Array<number>(size)
  const segment = first.slice(low, high + 1)
  const used = new Set(segment)
  segment.forEach((city, i) => { child[low + i] = city })
  let next = (high + 1) % size
  for (let i = 0; i < size; i++) {
    const city = second[(high + 1 + i) % size]
    if (used.has(city)) continue
    child[next] = city
    next = (next + 1) % size
  }
  return child
}

export function swapMutation(tour: readonly number[], a: number, b: number) {
  const result = [...tour]
  ;[result[a], result[b]] = [result[b], result[a]]
  return result
}

function compare(a: Individual, b: Individual) {
  if (a.length !== b.length) return a.length - b.length
  for (let i = 0; i < a.tour.length; i++) {
    if (a.tour[i] !== b.tour[i]) return a.tour[i] - b.tour[i]
  }
  return 0
}

function indexPair(random: Random, size: number): [number, number] {
  const first = Math.floor(random() * size)
  let second = Math.floor(random() * (size - 1))
  if (second >= first) second++
  return first < second ? [first, second] : [second, first]
}

export function createEvolution(cities: readonly City[], settings: GAConfig) {
  const config = { ...settings }
  validateConfig(config)
  const matrix = distanceMatrix(cities)
  const random = seededRandom(config.evolutionSeed)
  const index = (count: number) => Math.floor(random() * count)
  const score = (tour: readonly number[]): Individual => {
    const length = tourLength(tour, matrix)
    const fitness = 1 / length
    if (!Number.isFinite(fitness) || fitness <= 0) throw new Error('The tour fitness is outside the supported range.')
    return { tour, length, fitness }
  }
  let population = Array.from({ length: config.population }, () => {
    const tour = cities.map((_, i) => i)
    for (let i = tour.length - 1; i > 0; i--) {
      const j = index(i + 1)
      ;[tour[i], tour[j]] = [tour[j], tour[i]]
    }
    return score(tour)
  }).sort(compare)
  let bestSoFar = population[0]

  function summarize(generation: number, offspring = 0, crossoverPairs = 0, mutations = 0): Generation {
    const best = population[0]
    if (compare(best, bestSoFar) < 0) bestSoFar = best
    const averageFitness = population.reduce((sum, individual) => sum + individual.fitness / population.length, 0)
    return { index: generation, best, bestSoFar, averageFitness, offspring, crossoverPairs, mutations }
  }

  let generation = summarize(0)
  const initial = generation

  function advance() {
    if (generation.index >= config.generations) return generation
    const next = population.slice(0, config.elites)
    const probabilities = config.selection === 'roulette' ? rouletteProbabilities(population.map(x => x.fitness)) : null
    const select = () => {
      if (probabilities) {
        let draw = random()
        for (let i = 0; i < probabilities.length - 1; i++) {
          draw -= probabilities[i]
          if (draw < 0) return population[i]
        }
        return population.at(-1)!
      }
      // Population is sorted by length then lexicographic tour, so lower rank wins.
      let bestIndex = index(population.length)
      for (let i = 1; i < config.tournament; i++) bestIndex = Math.min(bestIndex, index(population.length))
      return population[bestIndex]
    }
    let crossoverPairs = 0
    let mutations = 0
    while (next.length < config.population) {
      const first = select().tour
      const second = select().tour
      let children = [first, second]
      if (random() < config.crossover) {
        const [low, high] = indexPair(random, matrix.size)
        children = [orderCrossover(first, second, low, high), orderCrossover(second, first, low, high)]
        crossoverPairs++
      }
      for (const tour of children) {
        if (next.length === config.population) break
        let child = tour
        if (random() < config.mutation) {
          child = swapMutation(tour, ...indexPair(random, matrix.size))
          mutations++
        }
        next.push(score(child))
      }
    }
    population = next.sort(compare)
    generation = summarize(generation.index + 1, config.population - config.elites, crossoverPairs, mutations)
    return generation
  }

  return {
    initial,
    advance,
    get current() { return generation },
    get population(): readonly Individual[] { return population },
    get done() { return generation.index === config.generations },
  }
}
