import contract from './contract.json' with { type: 'json' }
import { angleDegrees, modelPoint, toSource } from './geometry.ts'
import type { FrameTransform, Point } from './geometry.ts'

export const names = [
  'nose', 'leftEye', 'rightEye', 'leftEar', 'rightEar', 'leftShoulder', 'rightShoulder', 'leftElbow',
  'rightElbow', 'leftWrist', 'rightWrist', 'leftHip', 'rightHip', 'leftKnee', 'rightKnee', 'leftAnkle', 'rightAnkle',
] as const
export const labels = [
  'Nose', 'Left eye', 'Right eye', 'Left ear', 'Right ear', 'Left shoulder', 'Right shoulder', 'Left elbow',
  'Right elbow', 'Left wrist', 'Right wrist', 'Left hip', 'Right hip', 'Left knee', 'Right knee', 'Left ankle', 'Right ankle',
] as const
export const edges = [
  [11, 5], [7, 5], [7, 9], [11, 13], [13, 15], [12, 6], [8, 6], [8, 10], [12, 14], [14, 16], [5, 6], [11, 12],
] as const

const angleTriples = [
  { name: 'Left elbow', joints: [5, 7, 9] },
  { name: 'Right elbow', joints: [6, 8, 10] },
  { name: 'Left knee', joints: [11, 13, 15] },
  { name: 'Right knee', joints: [12, 14, 16] },
] as const

export type OutputRole = keyof typeof contract.outputs
export type OutputTensor = {
  name: string
  shape: readonly number[]
  dtype: string
  values: Float32Array
}
export type PoseTensors = Record<'heatmap' | 'offsets', OutputTensor> & Partial<Record<'forward' | 'backward', OutputTensor>>
export type Keypoint = {
  index: number
  name: typeof names[number]
  row: number
  column: number
  dx: number
  dy: number
  score: number
  model: Point
  source: Point
}

export const sigmoid = (logit: number) => 1 / (1 + Math.exp(-logit))
export const isVisible = (score: number, threshold: number) => Number.isFinite(score) && score >= threshold
export const sameShape = (a: readonly number[], b: readonly number[]) => a.length === b.length && a.every((d, i) => d === b[i])

function validateOutput(role: OutputRole, actual: OutputTensor) {
  const expected = contract.outputs[role]
  if (actual.name !== expected.name || actual.dtype !== expected.dtype || !sameShape(actual.shape, expected.shape) ||
      !(actual.values instanceof Float32Array) || actual.values.length !== expected.shape.reduce((a, b) => a * b, 1)) {
    throw new Error(`Unexpected PoseNet tensor signature for ${role}.`)
  }
  if (!actual.values.every(Number.isFinite)) throw new Error(`PoseNet returned nonfinite values in ${role}.`)
}

export function decodePose(tensors: PoseTensors, frame: FrameTransform) {
  validateOutput('heatmap', tensors.heatmap)
  validateOutput('offsets', tensors.offsets)
  if (tensors.forward) validateOutput('forward', tensors.forward)
  if (tensors.backward) validateOutput('backward', tensors.backward)
  const [, rows, columns, channels] = tensors.heatmap.shape
  const heat = tensors.heatmap.values
  const offsets = tensors.offsets.values
  const keypoints: Keypoint[] = names.map((name, index) => {
    let peak = 0
    for (let cell = 1; cell < rows * columns; cell++) {
      if (heat[cell * channels + index] > heat[peak * channels + index]) peak = cell
    }
    const row = Math.floor(peak / columns)
    const column = peak % columns
    const offsetIndex = peak * 2 * channels + index
    const dy = offsets[offsetIndex]
    const dx = offsets[offsetIndex + channels]
    const model = modelPoint(column, row, contract.stride, dx, dy)
    return { index, name, row, column, dx, dy, model, source: toSource(model, frame), score: sigmoid(heat[peak * channels + index]) }
  })
  const mean = keypoints.reduce((sum, point) => sum + point.score, 0) / names.length
  return { tensors, frame, keypoints, mean }
}

export type Pose = ReturnType<typeof decodePose>

export function heatMap(pose: Pose, joint: number) {
  if (!Number.isInteger(joint) || joint < 0 || joint >= names.length) throw new Error('Unknown PoseNet keypoint.')
  const { shape: [, rows, columns, channels], values } = pose.tensors.heatmap
  const probabilities = Array.from({ length: rows * columns }, (_, cell) => sigmoid(values[cell * channels + joint]))
  return { rows, columns, probabilities, peak: pose.keypoints[joint] }
}

export function filterPose(pose: Pose, threshold: number) {
  const visible = pose.keypoints.map(point => isVisible(point.score, threshold))
  const connections = edges.filter(([a, b]) => visible[a] && visible[b])
  const angles = angleTriples.map(({ name, joints }) => {
    const [a, b, c] = joints
    const belowThreshold = joints.some(i => !visible[i])
    const degrees = belowThreshold ? null : angleDegrees(pose.keypoints[a].source, pose.keypoints[b].source, pose.keypoints[c].source)
    return { name, joints, degrees, reason: belowThreshold ? 'Below threshold' : degrees === null ? 'Zero-length vector' : '' }
  })
  return { visible, connections, angles, count: visible.filter(Boolean).length }
}
