import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import contract from '../src/core/pose/contract.json' with { type: 'json' }
import reference from './fixtures/pose/reference.json' with { type: 'json' }
import { decodePose, edges, filterPose, heatMap, isVisible, names, sigmoid } from '../src/core/pose/decode.ts'
import type { OutputRole, OutputTensor, PoseTensors } from '../src/core/pose/decode.ts'
import { angleDegrees, frameTransform, modelPoint, toDisplay, toSource } from '../src/core/pose/geometry.ts'

function fixture(role: OutputRole, fill: number): OutputTensor {
  const { name, shape, dtype } = contract.outputs[role]
  return { name, shape, dtype, values: new Float32Array(shape.reduce((a, b) => a * b)).fill(fill) }
}

function synthetic() {
  return { heatmap: fixture('heatmap', -8), offsets: fixture('offsets', 0) }
}

function near(value: number | null, expected: number, tolerance = 1e-10) {
  assert.ok(value !== null && Math.abs(value - expected) <= tolerance, `expected ${expected}, received ${value}`)
}

function setPeak(tensors: PoseTensors, joint: number, row: number, column: number, logit: number, dx = 0, dy = 0) {
  const cell = row * 17 + column
  tensors.heatmap.values[cell * 17 + joint] = logit
  tensors.offsets.values[cell * 34 + joint] = dy
  tensors.offsets.values[cell * 34 + joint + 17] = dx
}

test('handbook offset refinement and dy/dx channels decode (134, 76)', () => {
  const raw = synthetic()
  setPeak(raw, 8, 5, 8, 2, 6, -4)
  setPeak(raw, 0, 0, 1, 3, -2, 9)
  const pose = decodePose(raw, frameTransform(257, 257, 257))
  assert.deepEqual(modelPoint(8, 5, 16, 6, -4), [134, 76])
  assert.deepEqual(pose.keypoints[8].model, [134, 76])
  assert.deepEqual(pose.keypoints[0].model, [14, 9])
  assert.equal(pose.keypoints.length, 17)
  assert.deepEqual(pose.keypoints.map(point => point.name), [...names])
})

test('argmax is per channel, first row-major on a tie, and network logits receive one sigmoid', () => {
  const raw = synthetic()
  setPeak(raw, 8, 5, 8, 0)
  setPeak(raw, 8, 1, 16, 0)
  setPeak(raw, 6, 12, 2, Math.log(3))
  const pose = decodePose(raw, frameTransform(257, 257, 257))
  assert.deepEqual([pose.keypoints[8].row, pose.keypoints[8].column], [1, 16])
  assert.deepEqual([pose.keypoints[6].row, pose.keypoints[6].column], [12, 2])
  assert.equal(pose.keypoints[8].score, 0.5)
  near(pose.keypoints[6].score, 0.75, 1e-7)
  const inspection = heatMap(pose, 6)
  assert.equal(inspection.probabilities.length, 289)
  assert.equal(inspection.probabilities[12 * 17 + 2], pose.keypoints[6].score)
  near(inspection.probabilities[0], sigmoid(-8))
  near(pose.mean, (0.5 + pose.keypoints[6].score + 15 * sigmoid(-8)) / 17)
  assert.throws(() => heatMap(pose, 17), /Unknown/)
})

test('threshold includes equality and skeleton edges require both endpoints', () => {
  const raw = synthetic()
  setPeak(raw, 5, 4, 4, 0)
  setPeak(raw, 7, 6, 6, 1)
  const pose = decodePose(raw, frameTransform(257, 257, 257))
  const result = filterPose(pose, 0.5)
  assert.equal(isVisible(0.5, 0.5), true)
  assert.equal(isVisible(0.4999, 0.5), false)
  assert.equal(result.count, 2)
  assert.deepEqual(result.connections, [[7, 5]])
  assert.ok(edges.some(edge => edge.join() === '7,9'))
  assert.deepEqual(result.angles[0], {
    name: 'Left elbow', joints: [5, 7, 9], degrees: null, reason: 'Below threshold',
  })
})

test('asymmetric padded dimensions round-trip portrait and landscape source coordinates', () => {
  const portrait = frameTransform(512, 769, 257)
  const landscape = frameTransform(769, 512, 257)
  assert.deepEqual([portrait.padX, portrait.padY, portrait.scaleX, portrait.scaleY], [129, 0, 770 / 257, 769 / 257])
  assert.deepEqual([landscape.padX, landscape.padY, landscape.scaleX, landscape.scaleY], [0, 129, 769 / 257, 770 / 257])
  const a = toSource([(110 + 129) * 257 / 770, 431 * 257 / 769], portrait)
  const b = toSource([431 * 257 / 769, (110 + 129) * 257 / 770], landscape)
  near(a[0], 110); near(a[1], 431)
  near(b[0], 431); near(b[1], 110)
  assert.throws(() => frameTransform(0, 512, 257), /positive/)
})

test('display mapping independently letterboxes and mirrors pixel centers', () => {
  assert.deepEqual(toDisplay([0, 0], 100, 200, 300, 300), [75.75, 0.75])
  assert.deepEqual(toDisplay([0, 0], 100, 200, 300, 300, true), [224.25, 0.75])
  assert.deepEqual(toDisplay([99, 199], 100, 200, 300, 300, true), [75.75, 299.25])
  assert.deepEqual(toDisplay([0, 0], 200, 100, 300, 300), [0.75, 75.75])
})

test('angles reproduce perpendicular, straight and handbook elbow examples', () => {
  near(angleDegrees([0, -4], [0, 0], [3, 0]), 90)
  near(angleDegrees([-1, 0], [0, 0], [1, 0]), 180)
  near(angleDegrees([1, 0], [0, 0], [1, 1]), 45)
  assert.equal(angleDegrees([0, 0], [0, 0], [1, 0]), null)
  const raw = synthetic()
  for (const joint of [5, 7, 9]) setPeak(raw, joint, 5, 5, 1)
  const pose = decodePose(raw, frameTransform(257, 257, 257))
  assert.deepEqual(filterPose(pose, 0.5).angles[0], {
    name: 'Left elbow', joints: [5, 7, 9], degrees: null, reason: 'Zero-length vector',
  })
})

test('PoseNet rejects wrong tensor names, shapes, dtypes, lengths, and nonfinite data', () => {
  const frame = frameTransform(512, 512, 257)
  for (const patch of [
    { name: 'not-pose' }, { dtype: 'int32' }, { shape: [1, 9, 9, 34] }, { values: new Float32Array(1) },
  ]) {
    const raw = synthetic()
    Object.assign(raw.offsets, patch)
    assert.throws(() => decodePose(raw, frame), /tensor signature/)
  }
  for (const [role, value] of [['heatmap', NaN], ['offsets', Infinity]] as const) {
    const raw = synthetic()
    raw[role].values[100] = value
    assert.throws(() => decodePose(raw, frame), /nonfinite/)
  }
  const raw = { ...synthetic(), forward: fixture('forward', 0) }
  raw.forward.values[100] = NaN
  assert.throws(() => decodePose(raw, frame), /nonfinite values in forward/)
})

test('all retained Phase 1 keypoints decode from genuine reference tensors', () => {
  assert.equal(reference.imageSha256, contract.sample.sha256)
  function readTensor(role: OutputRole): OutputTensor {
    const spec = reference.outputs[role]
    const bytes = readFileSync(new URL('./fixtures/pose/' + spec.file, import.meta.url))
    assert.equal(createHash('sha256').update(bytes).digest('hex'), spec.sha256)
    return { ...spec, values: Float32Array.from({ length: bytes.length / 4 }, (_, i) => bytes.readFloatLE(i * 4)) }
  }
  const tensors = { heatmap: readTensor('heatmap'), offsets: readTensor('offsets'),
    forward: readTensor('forward'), backward: readTensor('backward') }
  const pose = decodePose(tensors, frameTransform(512, 512, 257))
  near(pose.mean, reference.mean, contract.parity.confidence)
  for (const point of pose.keypoints) {
    const expected = reference.keypoints[point.index]
    assert.equal(point.name, expected.name)
    assert.deepEqual([point.row, point.column], [expected.row, expected.column])
    near(point.dx, expected.dx, contract.parity.offsets)
    near(point.dy, expected.dy, contract.parity.offsets)
    near(point.score, expected.score, contract.parity.confidence)
    near(point.source[0], expected.source[0], contract.parity.sourcePixels)
    near(point.source[1], expected.source[1], contract.parity.sourcePixels)
  }
})
