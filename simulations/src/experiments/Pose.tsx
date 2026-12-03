import { useMemo, useState } from 'react'
import contract from '../core/pose/contract.json' with { type: 'json' }
import { filterPose, heatMap, labels } from '../core/pose/decode'
import type { Keypoint, Pose as DecodedPose } from '../core/pose/decode'
import { toDisplay } from '../core/pose/geometry'
import { Experiment, Observations, Panel } from '../ui'
import { usePoseCapture } from './usePoseCapture'
import './pose.css'

const defaultJoint = 8
const modelLabels = {
  idle: 'Waiting for input', loading: 'Loading model', warming: 'Warming up', ready: 'Model ready', error: 'Model error',
}

function Skeleton({ pose, visible, connections, selected, showLabels, mirrored }: {
  pose: DecodedPose; visible: boolean[]; connections: ReturnType<typeof filterPose>['connections']
  selected: number; showLabels: boolean; mirrored: boolean
}) {
  const { width, height } = pose.frame
  const radius = Math.min(width, height) * 0.012
  const points = pose.keypoints.map(point => toDisplay(point.source, width, height, width, height, mirrored))
  return <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="xMidYMid meet" className="pose-overlay"
    role="img" aria-label="Confidence-filtered pose skeleton" data-testid="pose-overlay">
    <g className="pose-bones">
      {connections.map(([a, b]) => <line key={`${a}-${b}`} x1={points[a][0]} y1={points[a][1]}
        x2={points[b][0]} y2={points[b][1]} vectorEffect="non-scaling-stroke" />)}
    </g>
    {points.map(([x, y], i) => visible[i] && <g key={i}>
      <circle className={`pose-dot ${i === selected ? 'pose-selected' : ''}`} cx={x} cy={y}
        r={i === selected ? radius * 1.35 : radius} vectorEffect="non-scaling-stroke">
        <title>{labels[i]} · {pose.keypoints[i].score.toFixed(3)}</title>
      </circle>
      {showLabels && <text x={x + radius * (x > width * 0.7 ? -1.7 : 1.7)} y={y - radius * 1.2}
        textAnchor={x > width * 0.7 ? 'end' : 'start'} fontSize={radius * 2.25}>{labels[i]}</text>}
    </g>)}
  </svg>
}

const ramp = [[23, 35, 74], [37, 86, 116], [42, 149, 139], [153, 209, 130], [252, 233, 111]]
function heatColor(value: number) {
  const level = value * (ramp.length - 1)
  const first = Math.floor(level)
  const next = ramp[Math.min(first + 1, ramp.length - 1)]
  return `rgb(${ramp[first].map((channel, i) => Math.round(channel + (level - first) * (next[i] - channel))).join(' ')})`
}
const scaleColors = ramp.map((_, i) => heatColor(i / (ramp.length - 1)))

function JointHeatMap({ map }: { map: ReturnType<typeof heatMap> }) {
  const { rows, columns, probabilities, peak } = map
  return <div className="joint-heatmap">
    <svg className="heatmap-grid" viewBox={`0 0 ${columns} ${rows}`}
      role="img" aria-label={`${labels[peak.index]} ${rows} by ${columns} network heat map`} data-testid="pose-heatmap">
      {probabilities.map((value, i) =>
        <rect key={i} className="heatmap-cell" x={i % columns} y={Math.floor(i / columns)} width="1" height="1"
          fill={heatColor(value)} />)}
      <rect x={peak.column} y={peak.row} width="1" height="1" className="heatmap-peak" />
    </svg>
    <div className="heatmap-scale" aria-label="Color scale from confidence 0 to 1">
      <span>0</span><i style={{ background: `linear-gradient(90deg, ${scaleColors.join(',')})` }} /><span>1</span>
    </div>
  </div>
}

function Coordinates({ point }: { point: Keypoint }) {
  return <dl className="pose-coordinates">
    <div><dt>Peak confidence</dt><dd>{point.score.toFixed(4)}</dd></div>
    <div><dt>Peak row, column</dt><dd>{point.row}, {point.column}</dd></div>
    <div><dt>Offsets dx, dy</dt><dd>{point.dx.toFixed(2)}, {point.dy.toFixed(2)}</dd></div>
    <div><dt>Model x, y</dt><dd>{point.model.map(value => value.toFixed(2)).join(', ')}</dd></div>
    <div><dt>Source x, y</dt><dd>{point.source.map(value => value.toFixed(2)).join(', ')}</dd></div>
  </dl>
}

type Observation = {
  frame: string; threshold: number; count: number; mean: number; joint: string;
  score: number; angles: string; ms: number; cold: boolean
}

export function Pose() {
  const capture = usePoseCapture()
  const { result, preview, model, pending, inputState, error, frameId } = capture
  const [threshold, setThreshold] = useState(contract.defaultThreshold)
  const [selected, setSelected] = useState(defaultJoint)
  const [showLabels, setShowLabels] = useState(false)
  const [mirror, setMirror] = useState(true)
  const [rows, setRows] = useState<Observation[]>([])
  const webcam = inputState === 'camera' || inputState === 'requesting-camera'
  const mirrored = webcam && mirror
  const filtered = useMemo(() => result && filterPose(result, threshold), [result, threshold])
  const heat = useMemo(() => result && heatMap(result, selected), [result, selected])

  function reset() {
    capture.clearInput()
    capture.changeBackend('auto')
    setThreshold(contract.defaultThreshold)
    setSelected(defaultJoint)
    setShowLabels(false)
    setMirror(true)
    setRows([])
  }

  return <Experiment code="AI-7" title="Pose Estimation with PoseNet"
    objective="Estimate a single person’s pose from a photo or camera frame. Inspect the network’s heat maps and see how confidence changes the visible skeleton.">
    <div className="lab-grid pose-lab">
      <Panel title="Image and camera">
        <label>Upload photo<input type="file" accept="image/jpeg,image/png,image/webp,image/bmp,image/avif,image/gif"
          onChange={event => {
            const file = event.currentTarget.files?.[0]
            if (file) void capture.openPhoto(file)
            event.currentTarget.value = ''
          }} /></label>
        <div className="button-row">
          <button title={contract.sample.credit} onClick={() => void capture.openPhoto('sample')}>Load NASA sample</button>
          {webcam ? <button onClick={capture.clearInput}>Stop webcam</button> :
            <button onClick={() => void capture.startCamera()}>Start webcam</button>}
        </div>
        <label>Backend preference
          <select value={capture.preference} disabled={webcam || inputState === 'loading-photo'}
            onChange={event => capture.changeBackend(event.target.value === 'cpu' ? 'cpu' : 'auto')}>
            <option value="auto">Prefer WebGL, fall back to CPU</option><option value="cpu">CPU only</option>
          </select>
        </label>
        <div className="pose-model-state">
          <span className="status-pill" role="status" data-testid="pose-model-state">{modelLabels[model.phase]}</span>
          <span data-testid="pose-backend">Backend · {model.backend === 'webgl' ? 'WebGL' : model.backend === 'cpu' ? 'CPU' : '—'}</span>
        </div>
        {model.fallback && <p className="notice">{model.fallback}</p>}
        {inputState === 'requesting-camera' && <p className="muted" role="status">Waiting for camera permission…</p>}
        {inputState === 'loading-photo' && <p className="muted" role="status">Preparing photo…</p>}
        {model.phase === 'warming' && <p className="muted helper">The first frame warms up the model and may take a few seconds.</p>}
        {error && <div className="notice error" role="alert" data-testid="pose-error"><strong>{error.category} error</strong><br />{error.text}</div>}
        <div className="slider-heading pose-threshold">
          <label htmlFor="pose-threshold">Minimum confidence</label><output htmlFor="pose-threshold">{threshold.toFixed(2)}</output>
        </div>
        <input id="pose-threshold" type="range" min="0" max="1" step="0.01" value={threshold}
          onChange={event => setThreshold(event.target.valueAsNumber)} />
        <div className="range-labels"><span>0.00</span><span>1.00</span></div>
        <label className="check"><input type="checkbox" checked={showLabels}
          onChange={event => setShowLabels(event.target.checked)} /> Show keypoint labels</label>
        {webcam && <label className="check"><input type="checkbox" checked={mirror}
          onChange={event => setMirror(event.target.checked)} /> Mirror camera preview</label>}
        <div className="button-row">
          <button onClick={reset}>Reset</button>
          {inputState === 'photo' && <button disabled={pending} onClick={capture.rerunPhoto}>
            {error?.category === 'Model' ? 'Retry inference' : 'Run photo again'}</button>}
        </div>
        <p className="helper muted">Photos and camera frames stay in this browser.</p>
      </Panel>
      <Panel title="Pose preview">
        <div className="pose-stage">
          <video ref={capture.video} muted playsInline hidden />
          <canvas ref={capture.stage} className={mirrored ? 'pose-mirrored' : ''} hidden={!preview}
            role="img" aria-label={preview ? `${preview.name} input frame` : 'Input frame'} />
          {result && filtered && <Skeleton pose={result} visible={filtered.visible} connections={filtered.connections}
            selected={selected} showLabels={showLabels} mirrored={mirrored} />}
          {!preview && <p>Upload a photo, load the sample or start the webcam.</p>}
        </div>
        <div className="pose-frame-meta muted" data-testid="pose-frame">
          {preview ? `${preview.name} · ${preview.width} × ${preview.height}${result ? ` · frame ${frameId}` : ''}` : 'No input frame'}
        </div>
        <div className="metrics pose-metrics">
          <div><span>Visible joints</span><strong data-testid="pose-visible">{filtered ? `${filtered.count} / 17` : '—'}</strong></div>
          <div><span>Mean confidence</span><strong data-testid="pose-mean">{result?.mean.toFixed(3) ?? '—'}</strong></div>
          <div><span>{result?.cold ? 'First frame (warm-up)' : 'Inference latency'}</span>
            <strong data-testid="pose-latency">{result ? `${result.elapsedMs.toFixed(1)} ms` : '—'}</strong></div>
        </div>
        {result && <p className="helper muted">Model load {result.loadingMs.toFixed(0)} ms · first inference {result.warmupMs.toFixed(0)} ms.
          {webcam && ' The preview and overlay show the same processed frame.'}</p>}
        {filtered && filtered.count === 0 && <p className="notice">No joints meet this confidence threshold.</p>}
        <button className="primary" disabled={!result || !filtered || !heat || !preview} onClick={() => {
          if (!result || !filtered || !heat || !preview) return
          setRows(current => [...current, {
            frame: `${preview.name} · ${frameId}`, threshold, count: filtered.count, mean: result.mean,
            joint: labels[selected], score: heat.peak.score,
            angles: filtered.angles.map(angle => `${angle.name} ${angle.degrees === null ? '—' : `${angle.degrees.toFixed(1)}°`}`).join(' · '),
            ms: result.elapsedMs, cold: result.cold,
          }])
        }}>Record observation</button>
      </Panel>
    </div>
    <div className="pose-inspection">
      <Panel title="Inspect a keypoint">
        <label>Keypoint
          <select value={selected} onChange={event => setSelected(Number(event.target.value))}>
            {labels.map((name, index) => <option key={name} value={index}>{name}</option>)}
          </select>
        </label>
        {heat ? <>
          <div className="pose-heat-layout"><JointHeatMap map={heat} /><Coordinates point={heat.peak} /></div>
          <p className="helper muted">Rows and columns are zero-based. The outlined cell has the highest score. PoseNet multiplies its
            column and row by stride 16, then adds dx and dy. The displayed grid uses one sigmoid per network logit.</p>
        </> : <p className="muted">Run inference to see the selected joint’s network heat map and offsets.</p>}
      </Panel>
      <Panel title="Joint angles">
        <p className="helper muted">Estimated 2D image-plane angles. They depend on camera viewpoint and are unsuitable for clinical measurement.</p>
        <div className="table-scroll pose-angle-table" tabIndex={0} aria-label="Joint angles">
          <table><thead><tr><th scope="col">Joint</th><th scope="col">Keypoint order</th><th scope="col">Angle</th></tr></thead>
            <tbody>{filtered?.angles.map(angle => <tr key={angle.name}>
              <th scope="row">{angle.name}</th><td>{angle.joints.map(i => labels[i]).join(' · ')}</td>
              <td>{angle.degrees === null ? `Unavailable · ${angle.reason}` : `${angle.degrees.toFixed(1)}°`}</td>
            </tr>) ?? <tr><td colSpan={3}>Run inference to estimate angles.</td></tr>}</tbody>
          </table>
        </div>
      </Panel>
    </div>
    <Panel title="Keypoint confidence" className="pose-keypoints">
      {result && filtered ? <div className="table-scroll" tabIndex={0} aria-label="All 17 COCO keypoints">
        <table><thead><tr><th scope="col">Index</th><th scope="col">Keypoint</th><th scope="col">Confidence</th>
          <th scope="col">Source x, y</th><th scope="col">Overlay</th></tr></thead>
          <tbody>{result.keypoints.map(point => <tr key={point.index} className={selected === point.index ? 'pose-active-row' : ''}>
            <td>{point.index}</td><th scope="row">{labels[point.index]}</th><td>{point.score.toFixed(4)}</td>
            <td>{point.source.map(value => value.toFixed(2)).join(', ')}</td><td>{filtered.visible[point.index] ? 'Visible' : 'Hidden'}</td>
          </tr>)}</tbody></table>
      </div> : <p className="muted">Run inference to see confidence scores for all 17 COCO keypoints.</p>}
    </Panel>
    <Observations headers={['Source / frame', 'Threshold', 'Visible', 'Mean', 'Selected joint', 'Angles', 'Latency']}
      empty={!rows.length} onClear={() => setRows([])}>
      {rows.map((row, index) => <tr key={index}>
        <td>{row.frame}</td><td>{row.threshold.toFixed(2)}</td><td>{row.count} / 17</td><td>{row.mean.toFixed(3)}</td>
        <td>{row.joint} · {row.score.toFixed(3)}</td><td>{row.angles}</td><td>{row.ms.toFixed(1)} ms{row.cold ? ' (warm-up)' : ''}</td>
      </tr>)}
    </Observations>
  </Experiment>
}
