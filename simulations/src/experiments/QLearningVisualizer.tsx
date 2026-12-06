import { useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ACTIONS, greedyPath, pointKey, trainQ, valueAt, type Point, type RLConfig, type TrainingResult } from "../core/qlearning";

const ROWS = 7, COLS = 9;
const start: Point = {row:6,col:0};
const goal: Point = {row:0,col:8};
const walls = new Set(["1,2","2,2","3,2","4,2","4,3","4,4","2,5","3,5","4,5","1,7","2,7","3,7"]);
const defaults = {alpha:.1,gamma:.9,epsilon:.1,slip:0};
type Params = typeof defaults;

export default function QLearningVisualizer() {
  const [params,setParams] = useState<Params>(defaults);
  const [training,setTraining] = useState<TrainingResult>({q:{},stats:[],reached:0});
  const [episodeCount,setEpisodeCount] = useState(0);
  const [busy,setBusy] = useState(false);
  const [selected,setSelected] = useState<Point>(start);
  const config: RLConfig = {rows:ROWS,cols:COLS,start,goal,walls,...params,episodes:100};
  const path = useMemo(()=>greedyPath(training.q,config),[training.q]);
  const pathSet = useMemo(()=>new Set(path.map(pointKey)),[path]);
  const values = Object.values(training.q).flat();
  const maxValue = Math.max(10,...values);
  const avgReturn = training.stats.length ? training.stats.reduce((s,x)=>s+x.return,0)/training.stats.length : 0;
  const successRate = training.stats.length ? training.stats.filter(x=>x.reachedGoal).length/training.stats.length*100 : 0;
  const update = (key:keyof Params,value:number)=>setParams(p=>({...p,[key]:value}));
  const selectedKey = pointKey(selected);
  const selectedValues = training.q[selectedKey] ?? [0,0,0,0];
  const selectedBest = Math.max(...selectedValues);
  const selectedAction = selectedBest > 0 ? ACTIONS[selectedValues.indexOf(selectedBest)] : null;
  const runTraining = (count:number) => {
    setBusy(true);
    window.setTimeout(()=>{
      const next = trainQ({...config,episodes:count,seed:42+episodeCount},training.q,episodeCount);
      setTraining(prev=>({...next,stats:[...prev.stats,...next.stats]}));
      setEpisodeCount(n=>n+count);
      setBusy(false);
    },20);
  };
  const reset = ()=>{setTraining({q:{},stats:[],reached:0});setEpisodeCount(0);setBusy(false);setSelected(start);};
  const chartData = training.stats.map((s,i)=>({
    episode:s.episode,
    average: training.stats.slice(Math.max(0,i-19),i+1).reduce((a,x)=>a+x.return,0)/Math.min(i+1,20)
  }));
  return <main className="lab-shell">
    <header className="hero"><div><p className="eyebrow">STAGE 5 · ARTIFICIAL INTELLIGENCE</p><h1>Q-Learning Gridworld</h1><p className="subtitle">Train an agent by trial and error, then inspect the values and greedy policy it learns.</p></div><span className="experiment-tag">AI-5 · ADVANCED</span></header>
    <section className="control-panel rl-controls">
      <div className="control-group"><label>Learning rate α <strong>{params.alpha.toFixed(2)}</strong></label><input type="range" min="0.01" max="1" step="0.01" value={params.alpha} onChange={e=>update("alpha",Number(e.target.value))}/></div>
      <div className="control-group"><label>Discount γ <strong>{params.gamma.toFixed(2)}</strong></label><input type="range" min="0" max="0.99" step="0.01" value={params.gamma} onChange={e=>update("gamma",Number(e.target.value))}/></div>
      <div className="control-group"><label>Exploration ε <strong>{params.epsilon.toFixed(2)}</strong></label><input type="range" min="0" max="1" step="0.01" value={params.epsilon} onChange={e=>update("epsilon",Number(e.target.value))}/></div>
      <div className="control-group"><label>Slip probability <strong>{params.slip.toFixed(2)}</strong></label><input type="range" min="0" max="0.5" step="0.01" value={params.slip} onChange={e=>update("slip",Number(e.target.value))}/></div>
    </section>
    <div className="workspace">
      <section className="board-panel">
        <div className="panel-heading"><div><h2>Gridworld policy</h2><p>Color indicates the highest learned Q-value in each cell; arrows show the greedy action.</p></div><span className="experiment-tag">{episodeCount} episodes</span></div>
        <div className="grid-scroll">
          <div className="grid-coordinates"><span></span>{Array.from({length:COLS},(_,i)=><small key={i}>{i}</small>)}</div>
          <div className="rl-grid" style={{gridTemplateColumns:`repeat(${COLS},minmax(0,1fr))`}}>
            {Array.from({length:ROWS},(_,row)=>Array.from({length:COLS},(_,col)=>{
              const p={row,col}; const k=pointKey(p); const blocked=walls.has(k); const isStart=k===pointKey(start); const isGoal=k===pointKey(goal);
              const v=valueAt(training.q,p); const intensity=Math.max(0,Math.min(1,v/maxValue));
              const action=v>0 && training.q[k] ? ACTIONS[training.q[k].indexOf(v)] : "·";
              return <button type="button" key={k} aria-label={`Row ${row}, column ${col}${blocked?", wall":""}`} disabled={blocked}
                onClick={()=>setSelected(p)}
                className={`rl-cell ${blocked?"blocked":""} ${isStart?"rl-start":""} ${isGoal?"rl-goal":""} ${pathSet.has(k)&&!isStart&&!isGoal?"policy-path":""} ${selectedKey===k?"selected-cell":""}`}
                style={!blocked&&!isStart&&!isGoal?{background:`rgba(50,194,166,${.08+intensity*.62})`}:undefined}>
                {blocked?"":isStart?<><b>S</b><small>Start</small></>:isGoal?<><b>G</b><small>+10</small></>:<><span className="rl-arrow">{action}</span><small>{v.toFixed(1)}</small></>}
              </button>;
            }))}
          </div>
          <div className="grid-coordinates bottom-coordinates"><span></span>{Array.from({length:COLS},(_,i)=><small key={i}>{i}</small>)}</div>
        </div>
        <div className="legend"><span><i className="legend-start"/>Start</span><span><i className="legend-goal"/>Goal (+10)</span><span><i className="legend-wall"/>Wall</span><span><i className="legend-path"/>Greedy path</span><span>Arrow = best action · number = max Q-value</span><span>Click a cell to inspect it</span></div>
        <div className="playback"><button className="button primary" disabled={busy} onClick={()=>runTraining(100)}>Train 100 episodes</button><button className="button secondary" disabled={busy} onClick={()=>runTraining(500)}>Train 500 more</button><button className="button secondary" disabled={busy} onClick={reset}>Reset agent</button></div>
        <p className="footnote">The agent receives +10 on entering the goal and 0 otherwise. Episodes stop at the goal or after 180 steps. Slip causes the action to move sideways with the selected probability.</p>
      </section>
      <aside className="side-column">
        <section className="stats-panel"><h2>Training metrics</h2><div className="metric-grid">
          <div className="metric"><span>Episodes trained</span><strong>{episodeCount}</strong></div><div className="metric"><span>Average return</span><strong>{avgReturn.toFixed(2)}</strong></div>
          <div className="metric"><span>Goal success rate</span><strong>{successRate.toFixed(1)}%</strong></div><div className="metric"><span>Greedy path length</span><strong>{path.at(-1) && pointKey(path.at(-1)!)===pointKey(goal)?path.length-1:"—"}</strong></div>
        </div></section>
        <section className="details-panel state-inspector">
          <div className="inspector-heading"><h2>Selected state</h2><span className="state-coordinate">({selected.row}, {selected.col})</span></div>
          <p className="muted">Each bar is the learned value of taking that action from this cell. The longest bar is the current greedy choice.</p>
          <div className="action-values">
            {ACTIONS.map((action,i)=><div className={`action-value ${selectedBest>0 && i===selectedValues.indexOf(selectedBest)?"best-action":""}`} key={action}>
              <span className="action-name">{action} <small>{["Up","Right","Down","Left"][i]}</small></span>
              <div className="value-track"><i style={{width:`${Math.max(0,Math.min(100,selectedValues[i]/Math.max(10,...selectedValues)*100))}%`}}/></div>
              <strong>{selectedValues[i].toFixed(2)}</strong>
            </div>)}
          </div>
          <div className="decision-note">{selectedBest===0?"No preference learned in this state yet: all four action-values are 0.00.":`Greedy choice: ${selectedAction} (${["up","right","down","left"][selectedValues.indexOf(selectedBest)]}), with Q = ${selectedBest.toFixed(2)}.`}</div>
        </section>
        <section className="details-panel"><h2>Q-learning update</h2><div className="formula">Q(s,a) ← Q(s,a) + α[r + γ max Q(s′,a′) − Q(s,a)]</div><p className="muted">At a terminal state, the target is just the immediate reward r. The agent uses ε-greedy action selection to balance exploration and exploitation.</p></section>
      </aside>
    </div>
    <section className="comparison-panel"><h2>Average return per episode</h2><p>Rolling average over the latest 20 episodes. Successful episodes receive a return of +10.</p>
      <div className="chart-box">{chartData.length?<ResponsiveContainer width="100%" height="100%"><LineChart data={chartData}><CartesianGrid stroke="#293750" strokeDasharray="3 3"/><XAxis dataKey="episode" stroke="#8e9eb8" tick={{fontSize:11}}/><YAxis stroke="#8e9eb8" tick={{fontSize:11}}/><Tooltip contentStyle={{background:"#111a2d",border:"1px solid #34435e",borderRadius:8,color:"#e8edf7"}}/><Line type="monotone" dataKey="average" stroke="#4bd1c0" strokeWidth={2} dot={false}/></LineChart></ResponsiveContainer>:<div className="empty-chart">Train the agent to generate the average-return plot.</div>}</div>
    </section>
    <section className="learning-panel"><h2>What to observe</h2><div className="learning-grid">
      <article><h3>Learning rate α</h3><p>Controls how far each Q-value moves toward its update target. Larger values adapt faster but can be more sensitive to noisy outcomes.</p></article>
      <article><h3>Discount γ</h3><p>Controls the value of future rewards. Values near 0 are short-sighted; values near 1 value rewards farther in the future.</p></article>
      <article><h3>Exploration ε</h3><p>With probability ε the agent chooses a random action; otherwise it chooses a best-known action. Too little exploration can prevent discovery.</p></article>
    </div></section>
  </main>;
}
