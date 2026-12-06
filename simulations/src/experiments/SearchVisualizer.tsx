import { useEffect, useMemo, useState } from "react";
import { runSearch, keyOf, type Algorithm, type Cell, type Heuristic, type SearchFrame, type SearchResult } from "../core/search";

const ROWS = 15;
const COLS = 23;
const initialStart = { row: 1, col: 1 };
const initialGoal = { row: 13, col: 21 };

function starterWalls() {
  const walls = new Set<string>();
  for (let r = 2; r < 12; r++) if (r !== 7) walls.add(keyOf({ row: r, col: 6 }));
  for (let c = 7; c < 20; c++) if (c !== 14) walls.add(keyOf({ row: 8, col: c }));
  for (let r = 3; r < 13; r++) if (r !== 10) walls.add(keyOf({ row: r, col: 17 }));
  return walls;
}

type EditMode = "wall" | "erase" | "start" | "goal";

export default function SearchVisualizer() {
  const [walls, setWalls] = useState<Set<string>>(starterWalls);
  const [start, setStart] = useState<Cell>(initialStart);
  const [goal, setGoal] = useState<Cell>(initialGoal);
  const [algorithm, setAlgorithm] = useState<Algorithm>("A*");
  const [heuristic, setHeuristic] = useState<Heuristic>("Manhattan");
  const [mode, setMode] = useState<EditMode>("wall");
  const [speed, setSpeed] = useState(55);
  const [result, setResult] = useState<SearchResult | null>(null);
  const [frameIndex, setFrameIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [comparison, setComparison] = useState<{ name: Algorithm; result: SearchResult }[] | null>(null);

  const frame: SearchFrame | null = result?.frames[Math.min(frameIndex, Math.max(0, result.frames.length - 1))] ?? null;
  const frontier = useMemo(() => new Set(frame?.frontier.map(keyOf) ?? []), [frame]);
  const explored = useMemo(() => new Set(frame?.explored.map(keyOf) ?? []), [frame]);
  const path = useMemo(() => new Set(frame?.path.map(keyOf) ?? []), [frame]);
  const currentKey = frame?.current ? keyOf(frame.current) : "";
  const done = !!result && (!playing && frameIndex >= result.frames.length - 1);

  useEffect(() => {
    if (!playing || !result) return;
    const timer = window.setInterval(() => {
      setFrameIndex(i => {
        if (i >= result.frames.length - 1) {
          setPlaying(false);
          return i;
        }
        return i + 1;
      });
    }, Math.max(12, 220 - speed * 2));
    return () => window.clearInterval(timer);
  }, [playing, result, speed]);

  const clearRun = () => {
    setPlaying(false);
    setResult(null);
    setFrameIndex(0);
    setComparison(null);
  };

  const startSearch = (selected = algorithm, selectedHeuristic = heuristic) => {
    const next = runSearch({ rows: ROWS, cols: COLS, start, goal, walls, algorithm: selected, heuristic: selectedHeuristic });
    setResult(next);
    setFrameIndex(0);
    setPlaying(true);
    setComparison(null);
  };

  const editCell = (cell: Cell) => {
    const k = keyOf(cell);
    if (mode === "start" && !walls.has(k) && k !== keyOf(goal)) setStart(cell);
    else if (mode === "goal" && !walls.has(k) && k !== keyOf(start)) setGoal(cell);
    else if (mode === "wall" && k !== keyOf(start) && k !== keyOf(goal)) setWalls(prev => new Set(prev).add(k));
    else if (mode === "erase") setWalls(prev => { const next = new Set(prev); next.delete(k); return next; });
    clearRun();
  };

  const compare = () => {
    const runs = (["BFS", "DFS", "A*"] as Algorithm[]).map(name => ({
      name,
      result: runSearch({ rows: ROWS, cols: COLS, start, goal, walls, algorithm: name, heuristic }),
    }));
    setComparison(runs);
    setPlaying(false);
    setResult(null);
  };

  const resetMaze = () => {
    setWalls(starterWalls());
    setStart(initialStart);
    setGoal(initialGoal);
    clearRun();
  };

  const cellClass = (cell: Cell) => {
    const k = keyOf(cell);
    if (k === keyOf(start)) return "cell start";
    if (k === keyOf(goal)) return "cell goal";
    if (walls.has(k)) return "cell wall";
    if (path.has(k)) return "cell path";
    if (k === currentKey) return "cell current";
    if (frontier.has(k)) return "cell frontier";
    if (explored.has(k)) return "cell explored";
    return "cell";
  };

  return (
    <main className="lab-shell">
      <header className="hero">
        <div>
          <p className="eyebrow">STAGE 5 · ARTIFICIAL INTELLIGENCE</p>
          <h1>Search Algorithms Visualizer</h1>
          <p className="subtitle">Explore how BFS, DFS and A* navigate a maze, one node at a time.</p>
        </div>
        <span className="experiment-tag">AI-1 · BEGINNER</span>
      </header>

      <section className="control-panel">
        <div className="control-group">
          <label>Algorithm</label>
          <select value={algorithm} onChange={e => { setAlgorithm(e.target.value as Algorithm); clearRun(); }}>
            <option>BFS</option><option>DFS</option><option>A*</option>
          </select>
        </div>
        <div className="control-group">
          <label>Heuristic (A* only)</label>
          <select value={heuristic} onChange={e => { setHeuristic(e.target.value as Heuristic); clearRun(); }}>
            <option>Manhattan</option><option>Euclidean</option>
          </select>
        </div>
        <div className="control-group mode-control">
          <label>Edit maze</label>
          <div className="segmented">
            {(["wall", "erase", "start", "goal"] as EditMode[]).map(m =>
              <button key={m} className={mode === m ? "selected" : ""} onClick={() => setMode(m)}>{m[0].toUpperCase() + m.slice(1)}</button>
            )}
          </div>
        </div>
        <div className="control-group speed-control">
          <label>Playback speed <strong>{speed}%</strong></label>
          <input type="range" min="1" max="100" value={speed} onChange={e => setSpeed(Number(e.target.value))} />
        </div>
      </section>

      <div className="workspace">
        <section className="board-panel">
          <div className="panel-heading">
            <div><h2>Maze environment</h2><p>Choose an edit mode, then click cells to modify the grid.</p></div>
            <button className="button secondary" onClick={resetMaze}>Reset maze</button>
          </div>
          <div className="grid-wrap">
            <div className="maze-grid" style={{ gridTemplateColumns: `repeat(${COLS}, minmax(0, 1fr))` }}>
              {Array.from({ length: ROWS }, (_, row) =>
                Array.from({ length: COLS }, (_, col) => {
                  const cell = { row, col };
                  return <button key={keyOf(cell)} aria-label={`Row ${row + 1}, column ${col + 1}`} className={cellClass(cell)} onClick={() => editCell(cell)} />;
                })
              )}
            </div>
          </div>
          <div className="legend">
            <span><i className="legend-start" />Start</span><span><i className="legend-goal" />Goal</span>
            <span><i className="legend-wall" />Wall</span><span><i className="legend-frontier" />Frontier</span>
            <span><i className="legend-explored" />Explored</span><span><i className="legend-path" />Path</span>
          </div>
          <div className="playback">
            <button className="button primary" onClick={() => result ? setPlaying(true) : startSearch()} disabled={!!result && frameIndex >= result.frames.length - 1}>
              {result ? "Resume" : "Run search"}
            </button>
            <button className="button secondary" onClick={() => {
              const activeResult = result ?? runSearch({ rows: ROWS, cols: COLS, start, goal, walls, algorithm, heuristic });
              if (!result) setResult(activeResult);
              setPlaying(false);
              setFrameIndex(i => Math.min(i + 1, activeResult.frames.length - 1));
            }}>
              Step
            </button>
            <button className="button secondary" onClick={() => setPlaying(false)} disabled={!playing}>Pause</button>
            <button className="button secondary" onClick={clearRun}>Clear run</button>
            <button className="button outline" onClick={compare}>Compare algorithms</button>
          </div>
        </section>

        <aside className="side-column">
          <section className="stats-panel">
            <h2>Live metrics</h2>
            <div className="metric-grid">
              <div className="metric"><span>Nodes explored</span><strong>{frame?.explored.length ?? result?.exploredCount ?? 0}</strong></div>
              <div className="metric"><span>Path length</span><strong>{result?.found ? result.pathLength : "—"}</strong></div>
              <div className="metric"><span>Path cost</span><strong>{result?.found ? result.pathCost : "—"}</strong></div>
              <div className="metric"><span>Current step</span><strong>{result ? `${frameIndex + 1}/${result.frames.length}` : "0"}</strong></div>
            </div>
            <div className={`status ${result ? result.found ? "success" : "warning" : ""}`}>
              {result ? done ? result.found ? "Goal reached" : "No path found" : "Search in progress" : "Ready to search"}
            </div>
          </section>
          <section className="details-panel">
            <h2>Current node details</h2>
            {frame?.current ? <>
              <div className="detail-row"><span>Position</span><strong>({frame.current.row}, {frame.current.col})</strong></div>
              <div className="detail-row"><span>g(n) · Cost so far</span><strong>{frame.g}</strong></div>
              <div className="detail-row"><span>h(n) · Heuristic</span><strong>{frame.h?.toFixed(2)}</strong></div>
              <div className="detail-row"><span>f(n) = g(n) + h(n)</span><strong>{frame.f?.toFixed(2)}</strong></div>
            </> : <p className="muted">Run or step through a search to inspect the current node.</p>}
          </section>
        </aside>
      </div>

      {comparison && <section className="comparison-panel">
        <h2>Algorithm comparison</h2>
        <p>All algorithms were run on the same maze and start/goal positions.</p>
        <div className="table-scroll"><table><thead><tr><th>Algorithm</th><th>Nodes explored</th><th>Path length</th><th>Path cost</th><th>Result</th></tr></thead>
          <tbody>{comparison.map(({ name, result: r }) => <tr key={name}><td>{name}</td><td>{r.exploredCount}</td><td>{r.found ? r.pathLength : "—"}</td><td>{r.found ? r.pathCost : "—"}</td><td>{r.found ? "Found" : "No path"}</td></tr>)}</tbody>
        </table></div>
      </section>}

      <section className="learning-panel">
        <h2>What to observe</h2>
        <div className="learning-grid">
          <article><h3>Breadth-first search</h3><p>Uses a FIFO queue and expands nodes level by level. With equal step costs, it finds a shortest path.</p></article>
          <article><h3>Depth-first search</h3><p>Uses a LIFO stack and follows one branch deeply before backtracking. Its returned path is not guaranteed to be shortest.</p></article>
          <article><h3>A* search</h3><p>Ranks frontier nodes using <code>f(n) = g(n) + h(n)</code>, combining the cost so far with an estimate to the goal.</p></article>
        </div>
        <p className="footnote">This lab uses four-direction movement and a cost of 1 per move. Diagonal moves and variable step costs are outside this simulation.</p>
      </section>
    </main>
  );
}
