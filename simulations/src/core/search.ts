export type Cell = { row: number; col: number };
export type Algorithm = "BFS" | "DFS" | "A*";
export type Heuristic = "Manhattan" | "Euclidean";
export type SearchConfig = {
  rows: number; cols: number; start: Cell; goal: Cell;
  walls: Set<string>; algorithm: Algorithm; heuristic: Heuristic;
};
export type SearchFrame = {
  current: Cell | null;
  frontier: Cell[];
  explored: Cell[];
  path: Cell[];
  g: number | null;
  h: number | null;
  f: number | null;
};
export type SearchResult = {
  frames: SearchFrame[];
  found: boolean;
  exploredCount: number;
  path: Cell[];
  pathLength: number;
  pathCost: number;
};

export const keyOf = ({ row, col }: Cell) => `${row},${col}`;
export const sameCell = (a: Cell, b: Cell) => a.row === b.row && a.col === b.col;
export const manhattan = (a: Cell, b: Cell) =>
  Math.abs(a.row - b.row) + Math.abs(a.col - b.col);
export const euclidean = (a: Cell, b: Cell) =>
  Math.hypot(a.row - b.row, a.col - b.col);

const neighbours = (cell: Cell, rows: number, cols: number): Cell[] => {
  const candidates = [
    { row: cell.row - 1, col: cell.col },
    { row: cell.row, col: cell.col + 1 },
    { row: cell.row + 1, col: cell.col },
    { row: cell.row, col: cell.col - 1 },
  ];
  return candidates.filter(p => p.row >= 0 && p.row < rows && p.col >= 0 && p.col < cols);
};

export function runSearch(config: SearchConfig): SearchResult {
  const { rows, cols, start, goal, walls, algorithm, heuristic } = config;
  const hFn = heuristic === "Manhattan" ? manhattan : euclidean;
  const frames: SearchFrame[] = [];
  const startKey = keyOf(start);
  const goalKey = keyOf(goal);
  const explored = new Set<string>();
  const discovered = new Set<string>([startKey]);
  const parent = new Map<string, string>();
  const gScore = new Map<string, number>([[startKey, 0]]);
  const cells = new Map<string, Cell>([[startKey, start]]);
  let frontier: Cell[] = [start];
  let found = false;

  const reconstruct = (key: string): Cell[] => {
    const path: Cell[] = [];
    let cursor: string | undefined = key;
    while (cursor) {
      const cell = cells.get(cursor);
      if (cell) path.push(cell);
      cursor = parent.get(cursor);
    }
    return path.reverse();
  };

  const priority = (cell: Cell) => {
    const g = gScore.get(keyOf(cell)) ?? Infinity;
    const h = hFn(cell, goal);
    return algorithm === "A*" ? g + h : g;
  };

  while (frontier.length) {
    if (algorithm === "BFS" || algorithm === "DFS") {
      // BFS removes from the front; DFS removes from the back.
    } else {
      frontier.sort((a, b) => {
        const fa = priority(a), fb = priority(b);
        if (fa !== fb) return fa - fb;
        const ha = hFn(a, goal), hb = hFn(b, goal);
        if (ha !== hb) return ha - hb;
        return keyOf(a).localeCompare(keyOf(b), undefined, { numeric: true });
      });
    }

    const current = algorithm === "DFS" ? frontier.pop()! : frontier.shift()!;
    const currentKey = keyOf(current);
    if (explored.has(currentKey)) continue;
    explored.add(currentKey);

    const currentPath = currentKey === goalKey ? reconstruct(currentKey) : [];
    const g = gScore.get(currentKey) ?? 0;
    const h = hFn(current, goal);
    frames.push({
      current, frontier: [...frontier], explored: [...explored].map(k => cells.get(k)!).filter(Boolean),
      path: currentPath, g, h, f: g + h,
    });

    if (currentKey === goalKey) {
      found = true;
      break;
    }

    for (const next of neighbours(current, rows, cols)) {
      const nextKey = keyOf(next);
      if (walls.has(nextKey) || explored.has(nextKey)) continue;
      const tentative = g + 1;
      if (!discovered.has(nextKey)) {
        discovered.add(nextKey);
        cells.set(nextKey, next);
        parent.set(nextKey, currentKey);
        gScore.set(nextKey, tentative);
        frontier.push(next);
      } else if (algorithm === "A*" && tentative < (gScore.get(nextKey) ?? Infinity)) {
        parent.set(nextKey, currentKey);
        gScore.set(nextKey, tentative);
      }
    }
  }

  const path = found ? reconstruct(goalKey) : [];
  const last = frames[frames.length - 1];
  if (last && found) last.path = path;
  return {
    frames, found, exploredCount: explored.size, path,
    pathLength: path.length ? path.length - 1 : 0,
    pathCost: path.length ? path.length - 1 : 0,
  };
}
