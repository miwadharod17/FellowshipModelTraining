import * as tf from '@tensorflow/tfjs-core'
import contract from './contract.json' with { type: 'json' }
import { frameTransform } from './geometry.ts'

const inputSize = contract.input.shape[1]
const maxImageSide = 4096
const maxImageBytes = 32 * 1024 * 1024

export function preprocess(source: HTMLCanvasElement | ImageData) {
  const frame = frameTransform(source.width, source.height, inputSize)
  const input = tf.tidy(() => {
    const rgb = tf.browser.fromPixels(source, 3)
    const padded = tf.pad3d(rgb, [[frame.padY, frame.padY], [frame.padX, frame.padX], [0, 0]])
    const resized = tf.image.resizeBilinear(padded, [inputSize, inputSize],
      contract.input.resize.alignCorners, contract.input.resize.halfPixelCenters)
    return tf.expandDims(tf.sub(tf.div(tf.cast(resized, 'float32'), contract.input.normalization.divisor),
      contract.input.normalization.subtract), 0)
  })
  return { input, frame }
}

/** Decode in the browser, applying EXIF once before measurement and display. */
export async function loadOrientedImage(blob: Blob, signal: AbortSignal) {
  if (blob.type && !['image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/avif', 'image/gif'].includes(blob.type)) {
    throw new Error('Choose a JPEG, PNG, WebP, BMP, AVIF or GIF image.')
  }
  if (!blob.size || blob.size > maxImageBytes) throw new Error('Choose a nonempty image up to 32 MiB.')
  signal.throwIfAborted()
  let bitmap: ImageBitmap
  try {
    bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image', colorSpaceConversion: 'none' })
  } catch {
    throw new Error('The browser could not decode this image. Choose a supported, undamaged image file.')
  }
  try {
    signal.throwIfAborted()
    if (Math.max(bitmap.width, bitmap.height) > maxImageSide) {
      throw new Error('Resize the image to 4096 pixels or fewer on each side.')
    }
    const canvas = document.createElement('canvas')
    canvas.width = bitmap.width
    canvas.height = bitmap.height
    const context = canvas.getContext('2d', { alpha: false })
    if (!context) throw new Error('The browser could not prepare an image canvas.')
    context.drawImage(bitmap, 0, 0)
    return canvas
  } finally {
    bitmap.close()
  }
}
