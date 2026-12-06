export type Action = "↑" | "→" | "↓" | "←";
export type Point = { row: number; col: number };
export type RLConfig = {
  rows: number; cols: number; start: Point; goal: Point;
  walls: Set<string>; alpha: number; gamma: number; epsilon: number; slip: number;
  episodes: number; seed?: number;
};
export type EpisodeStat = { episode: number; return: number; steps: number; reachedGoal: boolean };
export type TrainingResult = {
  q: Record<string, number[]>;
  stats: EpisodeStat[];
  reached: number;
};
export const ACTIONS: Action[] = ["↑", "→", "↓", "←"];
export const pointKey = (p: Point) => `${p.row},${p.col}`;
const DELTAS: Point[] = [{row:-1,col:0},{row:0,col:1},{row:1,col:0},{row:0,col:-1}];

function makeRandom(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}
function argMax(values: number[], random: () => number) {
  const max = Math.max(...values);
  const ties = values.map((v,i) => v === max ? i : -1).filter(i => i >= 0);
  return ties[Math.floor(random() * ties.length)];
}
function move(state: Point, action: number, config: RLConfig, random: () => number): Point {
  let actual = action;
  if (random() < config.slip) {
    const sideways = action % 2 === 0 ? [1,3] : [0,2];
    actual = sideways[Math.floor(random() * 2)];
  }
  const d = DELTAS[actual];
  const next = { row: state.row + d.row, col: state.col + d.col };
  if (next.row < 0 || next.row >= config.rows || next.col < 0 || next.col >= config.cols) return state;
  if (config.walls.has(pointKey(next))) return state;
  return next;
}
export function trainQ(config: RLConfig, initialQ?: Record<string, number[]>, initialEpisode = 0): TrainingResult {
  const random = makeRandom(config.seed ?? 42);
  const q: Record<string, number[]> = {};
  if (initialQ) for (const [k,v] of Object.entries(initialQ)) q[k] = [...v];
  const getQ = (p: Point) => q[pointKey(p)] ?? (q[pointKey(p)] = [0,0,0,0]);
  const stats: EpisodeStat[] = [];
  let reached = 0;
  for (let ep = 0; ep < config.episodes; ep++) {
    let state = { ...config.start };
    let totalReturn = 0;
    let steps = 0;
    let reachedGoal = false;
    while (steps < 180) {
      const values = getQ(state);
      const action = random() < config.epsilon ? Math.floor(random() * 4) : argMax(values, random);
      const next = move(state, action, config, random);
      const terminal = pointKey(next) === pointKey(config.goal);
      const reward = terminal ? 10 : 0;
      const nextMax = terminal ? 0 : Math.max(...getQ(next));
      const target = terminal ? reward : reward + config.gamma * nextMax;
      values[action] += config.alpha * (target - values[action]);
      totalReturn += reward;
      steps++;
      state = next;
      if (terminal) { reachedGoal = true; reached++; break; }
    }
    stats.push({ episode: initialEpisode + ep + 1, return: totalReturn, steps, reachedGoal });
  }
  return { q, stats, reached };
}
export function greedyAction(values: number[]): number {
  return values.indexOf(Math.max(...values));
}
export function greedyPath(q: Record<string, number[]>, config: Pick<RLConfig,"start"|"goal"|"rows"|"cols"|"walls">, limit = 100): Point[] {
  const path: Point[] = [{...config.start}];
  const seen = new Set([pointKey(config.start)]);
  let current = {...config.start};
  for (let i = 0; i < limit && pointKey(current) !== pointKey(config.goal); i++) {
    const values = q[pointKey(current)] ?? [0,0,0,0];
    const order = values.map((v,index)=>({v,index})).sort((a,b)=>b.v-a.v);
    let next: Point | null = null;
    for (const candidate of order) {
      const d = DELTAS[candidate.index];
      const p = {row:current.row+d.row,col:current.col+d.col};
      if(p.row<0||p.row>=config.rows||p.col<0||p.col>=config.cols||config.walls.has(pointKey(p))||seen.has(pointKey(p))) continue;
      next=p; break;
    }
    if(!next) break;
    current=next; seen.add(pointKey(current)); path.push(current);
  }
  return path;
}
export function valueAt(q: Record<string, number[]>, p: Point) {
  return Math.max(...(q[pointKey(p)] ?? [0,0,0,0]));
}
