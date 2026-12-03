import * as tf from '@tensorflow/tfjs-core'
import '@tensorflow/tfjs-backend-cpu'
import '@tensorflow/tfjs-backend-webgl'
import { loadGraphModel } from '@tensorflow/tfjs-converter'
import type { GraphModel } from '@tensorflow/tfjs-converter'
import contract from './contract.json' with { type: 'json' }
import { decodePose, sameShape } from './decode'
import type { OutputRole, OutputTensor, PoseTensors } from './decode'
import { preprocess } from './preprocess'

export type Backend = 'webgl' | 'cpu'
export type Preference = Backend | 'auto'
export type ModelState = {
  phase: 'idle' | 'loading' | 'warming' | 'ready' | 'error'
  backend?: Backend
  fallback?: string
}
type InferOptions = {
  preference: Preference
  signal: AbortSignal
  onState?: (state: ModelState) => void
  includeDisplacements?: boolean
}

let occupied = false

export function poseRuntimeDiagnostics() {
  return { inFlight: occupied, tensors: tf.memory().numTensors }
}

export function assetUrl(file: string) {
  const base = new URL(import.meta.env.BASE_URL, document.baseURI)
  return new URL(`${contract.checkpoint.assetDirectory}/${file}`, base)
}

async function selectBackend(preference: Preference): Promise<Backend> {
  if (preference !== 'cpu') {
    try {
      if (await tf.setBackend('webgl')) {
        await tf.ready()
        return 'webgl'
      }
    } catch {
      // A separate CPU registration is available even when WebGL initialization fails.
    }
  }
  if (!await tf.setBackend('cpu')) throw new Error('TensorFlow.js could not initialize the CPU backend.')
  await tf.ready()
  return 'cpu'
}

async function loadModel(signal: AbortSignal) {
  const path = assetUrl(contract.checkpoint.graph)
  let loaded: GraphModel
  try {
    loaded = await loadGraphModel(path.href, {
      requestInit: { signal, redirect: 'error', credentials: 'same-origin' },
    })
  } catch (cause) {
    signal.throwIfAborted()
    throw new Error('PoseNet assets could not be loaded. Run npm --prefix simulations run assets:pose, then retry. Rebuild if serving dist/.', { cause })
  }
  const input = loaded.inputs[0]
  if (signal.aborted || tf.version_core !== contract.runtime.version ||
      loaded.inputs.length !== 1 || input.name !== contract.input.name ||
      input.dtype !== contract.input.dtype || !input.shape || !sameShape(input.shape, contract.input.graphShape) ||
      !Object.values(contract.outputs).every(output => loaded.outputNodes.includes(output.name))) {
    loaded.dispose()
    signal.throwIfAborted()
    throw new Error('PoseNet graph or runtime does not match ai7-posenet-v1. Reacquire the pinned assets and install the locked dependencies.')
  }
  return loaded
}

async function execute(graph: GraphModel, source: HTMLCanvasElement | ImageData, includeDisplacements?: boolean) {
  const { input, frame } = preprocess(source)
  let outputs: tf.Tensor[] = []
  const roles: OutputRole[] = includeDisplacements
    ? ['heatmap', 'offsets', 'forward', 'backward'] : ['heatmap', 'offsets']
  try {
    if (input.dtype !== contract.input.dtype || !sameShape(input.shape, contract.input.shape)) {
      throw new Error('Unexpected PoseNet input tensor signature.')
    }
    const predicted = graph.execute({ [contract.input.name]: input }, roles.map(role => contract.outputs[role].name))
    outputs = Array.isArray(predicted) ? predicted : [predicted]
    if (outputs.length !== roles.length) throw new Error('Unexpected number of PoseNet output tensors.')
    const records = await Promise.allSettled(outputs.map(async (tensor, i): Promise<OutputTensor> => {
      const spec = contract.outputs[roles[i]]
      if (tensor.dtype !== spec.dtype || !sameShape(tensor.shape, spec.shape)) {
        throw new Error(`Unexpected native tensor signature for ${spec.name}.`)
      }
      const values = await tensor.data()
      if (!(values instanceof Float32Array)) throw new Error(`Unexpected data type for ${spec.name}.`)
      return { name: spec.name, shape: tensor.shape, dtype: tensor.dtype, values }
    }))
    const result = {} as PoseTensors
    records.forEach((record, i) => {
      if (record.status === 'rejected') throw record.reason
      result[roles[i]] = record.value
    })
    return { ...decodePose(result, frame), inputShape: [...input.shape] }
  } finally {
    tf.dispose(outputs)
    input.dispose()
  }
}

export function createPoseRuntime() {
  let graph: GraphModel | undefined
  let backend: Backend | undefined
  let preference: Preference | undefined
  let fallback: string | undefined
  let loadingMs: number | undefined
  let warmupMs: number | undefined
  let running = false
  const lifetime = new AbortController()

  function disposeGraph() {
    graph?.dispose()
    graph = undefined
    warmupMs = undefined
    loadingMs = undefined
  }

  async function run(source: HTMLCanvasElement | ImageData, options: InferOptions) {
    const { signal } = options
    const check = () => {
      lifetime.signal.throwIfAborted()
      signal.throwIfAborted()
    }
    const report = (phase: ModelState['phase']) => {
      if (!signal.aborted && !lifetime.signal.aborted) options.onState?.({ phase, backend, fallback })
    }
    async function prepareGraph(mode: Preference) {
      report('loading')
      const start = performance.now()
      backend = await selectBackend(mode)
      if (mode !== 'cpu' && backend === 'cpu') fallback = 'WebGL is unavailable. Using the CPU backend.'
      report('loading')
      check()
      graph = await loadModel(lifetime.signal)
      loadingMs = performance.now() - start
      check()
    }
    async function predict() {
      const cold = warmupMs === undefined
      report(cold ? 'warming' : 'ready')
      const start = performance.now()
      const pose = await execute(graph!, source, options.includeDisplacements)
      const elapsedMs = performance.now() - start
      if (cold) warmupMs = elapsedMs
      check()
      report('ready')
      return { ...pose, backend: backend!, cold, elapsedMs, warmupMs: warmupMs!, loadingMs: loadingMs! }
    }

    check()
    if (preference !== options.preference) {
      disposeGraph()
      preference = options.preference
      backend = undefined
      fallback = undefined
    }
    if (!graph) await prepareGraph(backend ?? preference)
    try {
      return await predict()
    } catch (cause) {
      check()
      if (backend !== 'webgl' || preference !== 'auto') throw cause
      disposeGraph()
      fallback = 'WebGL inference failed. Retrying locally on the CPU.'
      await prepareGraph('cpu')
      return predict()
    }
  }

  return {
    /** The caller may retry the current frame later when the browser runtime is occupied. */
    tryInfer(source: HTMLCanvasElement | ImageData, options: InferOptions) {
      if (occupied || options.signal.aborted || lifetime.signal.aborted) return null
      occupied = true
      running = true
      return run(source, options).finally(() => {
        running = false
        try {
          if (lifetime.signal.aborted) disposeGraph()
        } finally {
          occupied = false
        }
      })
    },
    close() {
      lifetime.abort()
      if (!running) disposeGraph()
    },
  }
}

export type Inference = Awaited<NonNullable<ReturnType<ReturnType<typeof createPoseRuntime>['tryInfer']>>>
