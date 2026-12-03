export type Point = readonly [x: number, y: number]
export type FrameTransform = {
  width: number
  height: number
  padX: number
  padY: number
  scaleX: number
  scaleY: number
}

export function frameTransform(width: number, height: number, size: number): FrameTransform {
  if (![width, height, size].every(value => Number.isInteger(value) && value > 0)) {
    throw new Error('Frame and model dimensions must be positive integers.')
  }
  const padX = Math.max(0, Math.round((height - width) / 2))
  const padY = Math.max(0, Math.round((width - height) / 2))
  return { width, height, padX, padY, scaleX: (width + 2 * padX) / size, scaleY: (height + 2 * padY) / size }
}

export function modelPoint(column: number, row: number, stride: number, dx: number, dy: number): Point {
  return [column * stride + dx, row * stride + dy]
}

export function toSource([x, y]: Point, frame: FrameTransform): Point {
  return [x * frame.scaleX - frame.padX, y * frame.scaleY - frame.padY]
}

/** Match a contained image or canvas. Integer source coordinates denote pixel centers. */
export function toDisplay(
  [x, y]: Point, width: number, height: number, viewWidth: number, viewHeight: number, mirror = false,
): Point {
  const scale = Math.min(viewWidth / width, viewHeight / height)
  const left = (viewWidth - width * scale) / 2
  const top = (viewHeight - height * scale) / 2
  return [left + ((mirror ? width - 1 - x : x) + 0.5) * scale, top + (y + 0.5) * scale]
}

export function angleDegrees(a: Point, b: Point, c: Point): number | null {
  const [ux, uy] = [a[0] - b[0], a[1] - b[1]]
  const [vx, vy] = [c[0] - b[0], c[1] - b[1]]
  const length = Math.hypot(ux, uy) * Math.hypot(vx, vy)
  if (!Number.isFinite(length) || length === 0) return null
  const cosine = (ux * vx + uy * vy) / length
  return Math.acos(Math.max(-1, Math.min(1, cosine))) * 180 / Math.PI
}
