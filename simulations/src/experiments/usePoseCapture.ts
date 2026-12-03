import { useEffect, useRef, useState } from 'react'
import contract from '../core/pose/contract.json' with { type: 'json' }
import { assetUrl, createPoseRuntime } from '../core/pose/model'
import type { Inference, ModelState, Preference } from '../core/pose/model'
import { loadOrientedImage } from '../core/pose/preprocess'

type Photo = { kind: 'photo'; canvas: HTMLCanvasElement; name: string }
type Camera = { kind: 'camera'; canvas: HTMLCanvasElement; name: string; stream: MediaStream }
type Media = Photo | Camera
type InputState = 'empty' | 'loading-photo' | 'photo' | 'requesting-camera' | 'camera'
type LabError = { category: 'Model' | 'Image' | 'Camera'; text: string }

let requestingCamera = false
const stopTracks = (stream: MediaStream) => stream.getTracks().forEach(track => track.stop())

async function requestCamera(signal: AbortSignal) {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    throw new Error('Camera access requires HTTPS or localhost and a browser with camera support.')
  }
  if (requestingCamera) throw new Error('A camera prompt is already open. Finish or dismiss it and try again.')
  requestingCamera = true
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: { ideal: 'user' } },
    })
    if (signal.aborted) {
      stopTracks(stream)
      signal.throwIfAborted()
    }
    return stream
  } finally {
    requestingCamera = false
  }
}

function pause(ms: number, signal: AbortSignal) {
  if (signal.aborted) return Promise.resolve()
  return new Promise<void>(resolve => {
    const timer = window.setTimeout(finish, ms)
    function finish() {
      window.clearTimeout(timer)
      signal.removeEventListener('abort', finish)
      resolve()
    }
    signal.addEventListener('abort', finish, { once: true })
  })
}

function cameraMessage(error: unknown) {
  if (error instanceof DOMException) {
    if (['NotAllowedError', 'SecurityError'].includes(error.name)) {
      return 'Camera permission was denied. Allow camera access for this site in Chrome or your browser settings, then try again.'
    }
    if (['NotFoundError', 'OverconstrainedError'].includes(error.name)) return 'No usable camera was found. Connect a camera or upload a photo.'
    if (['NotReadableError', 'AbortError'].includes(error.name)) return 'The camera could not start. Close other apps using it and try again.'
  }
  return error instanceof Error ? error.message : 'The camera could not be started.'
}

export function usePoseCapture() {
  const stage = useRef<HTMLCanvasElement>(null)
  const video = useRef<HTMLVideoElement>(null)
  const runtime = useRef<ReturnType<typeof createPoseRuntime>>(null)
  const activity = useRef<AbortController>(null)
  const media = useRef<Media>(null)
  const wanted = useRef<Preference>('auto')
  const frameNumber = useRef(0)
  const [inputState, setInputState] = useState<InputState>('empty')
  const [model, setModel] = useState<ModelState>({ phase: 'idle' })
  const [preference, setPreference] = useState<Preference>('auto')
  const [preview, setPreview] = useState<{ width: number; height: number; name: string }>()
  const [result, setResult] = useState<Inference>()
  const [frameId, setFrameId] = useState(0)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<LabError>()

  function releaseMedia() {
    const previous = media.current
    media.current = null
    if (previous?.kind === 'camera') stopTracks(previous.stream)
    if (previous) {
      previous.canvas.width = 0
      previous.canvas.height = 0
    }
    if (video.current) video.current.srcObject = null
  }

  useEffect(() => {
    const session = createPoseRuntime()
    runtime.current = session
    return () => {
      activity.current?.abort()
      releaseMedia()
      session.close()
      runtime.current = null
    }
  }, [])

  function clearInput() {
    activity.current?.abort()
    releaseMedia()
    if (stage.current) {
      stage.current.width = 0
      stage.current.height = 0
    }
    setPreview(undefined)
    setResult(undefined)
    setInputState('empty')
    setPending(false)
    setError(undefined)
    setModel(current => current.phase === 'ready' ? current : { phase: 'idle' })
  }

  function nextActivity() {
    activity.current?.abort()
    const controller = new AbortController()
    activity.current = controller
    return controller.signal
  }

  function paint(source: Media) {
    const output = stage.current
    if (!output) return
    const { width, height } = source.canvas
    if (output.width !== width) output.width = width
    if (output.height !== height) output.height = height
    const context = output.getContext('2d', { alpha: false })
    if (!context) throw new Error('The preview canvas could not be initialized.')
    context.drawImage(source.canvas, 0, 0)
    setPreview(previous => previous?.width === width && previous.height === height && previous.name === source.name
      ? previous : { width, height, name: source.name })
  }

  async function inferFrame(source: Media, signal: AbortSignal) {
    while (!signal.aborted) {
      const session = runtime.current
      if (!session) return
      const task = session.tryInfer(source.canvas, {
        preference: wanted.current, signal, onState: setModel,
      })
      if (task) {
        try {
          const pose = await task
          signal.throwIfAborted()
          paint(source)
          setResult(pose)
          setFrameId(++frameNumber.current)
          setPending(false)
          return pose
        } catch (cause) {
          if (!signal.aborted) {
            if (source.kind === 'camera') {
              releaseMedia()
              setInputState('empty')
            }
            setModel(current => ({ ...current, phase: 'error' }))
            setPending(false)
            setError({ category: 'Model', text: cause instanceof Error ? cause.message : 'PoseNet could not process this frame.' })
          }
          return
        }
      }
      await pause(40, signal)
    }
  }

  async function openPhoto(input: File | 'sample') {
    clearInput()
    const signal = nextActivity()
    setInputState('loading-photo')
    setPending(true)
    try {
      let blob: Blob
      if (input === 'sample') {
        const response = await fetch(assetUrl(contract.sample.name), { signal, credentials: 'same-origin', redirect: 'error' })
        if (!response.ok || !response.headers.get('content-type')?.startsWith('image/')) {
          throw new Error('The sample is missing. Run npm --prefix simulations run assets:pose, then try again.')
        }
        blob = await response.blob()
      } else {
        blob = input
      }
      const canvas = await loadOrientedImage(blob, signal)
      if (signal.aborted) {
        canvas.width = 0
        canvas.height = 0
        return
      }
      const source: Photo = { kind: 'photo', canvas, name: input === 'sample' ? 'NASA sample' : input.name }
      media.current = source
      paint(source)
      setInputState('photo')
      await inferFrame(source, signal)
    } catch (cause) {
      if (!signal.aborted) {
        releaseMedia()
        setInputState('empty')
        setPending(false)
        setError({ category: 'Image', text: cause instanceof Error ? cause.message : 'Unable to open the image.' })
      }
    }
  }

  async function startCamera() {
    clearInput()
    const signal = nextActivity()
    setInputState('requesting-camera')
    setPending(true)
    try {
      const stream = await requestCamera(signal)
      if (signal.aborted) {
        stopTracks(stream)
        return
      }
      const element = video.current
      if (!element) {
        stopTracks(stream)
        throw new Error('The camera preview was closed.')
      }
      const canvas = document.createElement('canvas')
      const source: Camera = { kind: 'camera', canvas, name: 'Webcam', stream }
      media.current = source
      for (const track of stream.getVideoTracks()) {
        track.addEventListener('ended', () => {
          clearInput()
          setError({ category: 'Camera', text: 'The camera disconnected or stopped. Start it again or upload an image.' })
        }, { once: true, signal })
      }
      element.srcObject = stream
      await element.play()
      signal.throwIfAborted()
      setInputState('camera')
      const context = canvas.getContext('2d', { alpha: false })
      if (!context) throw new Error('The browser could not prepare a camera frame.')
      let lastTime = -1
      let firstFrame = true
      while (!signal.aborted) {
        if (element.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || element.currentTime === lastTime) {
          await pause(50, signal)
          continue
        }
        lastTime = element.currentTime
        if (canvas.width !== element.videoWidth) canvas.width = element.videoWidth
        if (canvas.height !== element.videoHeight) canvas.height = element.videoHeight
        context.drawImage(element, 0, 0)
        if (firstFrame) {
          paint(source)
          firstFrame = false
        }
        const pose = await inferFrame(source, signal)
        if (!pose) return
        await pause(pose.backend === 'cpu' ? 250 : 55, signal)
      }
    } catch (cause) {
      if (!signal.aborted) {
        clearInput()
        setError({ category: 'Camera', text: cameraMessage(cause) })
      }
    }
  }

  function rerunPhoto() {
    const source = media.current
    if (source?.kind !== 'photo') return
    const signal = nextActivity()
    setPending(true)
    setError(undefined)
    void inferFrame(source, signal)
  }

  function changeBackend(next: Preference) {
    wanted.current = next
    setPreference(next)
    rerunPhoto()
  }

  return {
    stage, video, inputState, model, preference, preview, result, pending, error, frameId,
    clearInput, openPhoto, startCamera, rerunPhoto, changeBackend,
  }
}
