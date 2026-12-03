// Real app and model in installed Chrome. Camera frames come from Chrome's fake device.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdtemp, readFile, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, parse } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'
import { createServer, preview } from 'vite'
import { runProductionSmoke } from './production-smoke.mjs'

const includeProduction = process.argv[2] === '--release'
const root = fileURLToPath(new URL('../', import.meta.url))
const evidence = await mkdtemp(join(tmpdir(), 'spit-pose-browser-'))
const contract = JSON.parse(await readFile(join(root, 'src/core/pose/contract.json')))
const fixtureDir = join(root, 'tests/fixtures/pose')
const reference = JSON.parse(await readFile(join(fixtureDir, 'reference.json')))
const allowedTensors = Object.values(reference.outputs).map(output => output.file)
const server = await createServer({
  root, server: { host: '127.0.0.1', port: 0 }, logLevel: 'error',
  plugins: [{
    name: 'pose-test-fixtures',
    configureServer(server) {
      server.middlewares.use('/pose-test-fixtures.json', (_request, response) => {
        response.setHeader('Content-Type', 'application/json')
        response.end(JSON.stringify({ contract, reference }))
      })
      server.middlewares.use('/pose-test-tensor', async (request, response) => {
        const file = request.url?.slice(1)
        if (!allowedTensors.includes(file)) return response.writeHead(404).end()
        response.setHeader('Content-Type', 'application/octet-stream')
        response.end(await readFile(join(fixtureDir, file)))
      })
    },
  }],
})
await server.listen()
const origin = 'http://127.0.0.1:' + server.httpServer.address().port
const binary = process.env.CHROME_BIN ?? (process.platform === 'darwin'
  ? join(parse(root).root, 'Applications', 'Google Chrome.app', 'Contents', 'MacOS', 'Google Chrome') : 'google-chrome')
const chrome = spawn(binary, [
  '--headless', '--no-first-run', '--disable-background-networking', '--disable-sync',
  '--disable-component-update', '--use-fake-device-for-media-stream',
  '--remote-debugging-port=0', '--user-data-dir=' + join(evidence, 'chrome'), 'about:blank',
], { stdio: 'ignore' })
let launchError
chrome.on('error', error => { launchError = error })

async function waitFor(label, read, timeout = 30000) {
  const deadline = Date.now() + timeout
  do {
    if (launchError) throw launchError
    const result = await read()
    if (result) return result
    await delay(40)
  } while (Date.now() < deadline)
  throw new Error('Timed out waiting for ' + label)
}

let socket
let production
const passed = []
const errors = []
const requests = []
const report = { passed, errors }
try {
  const port = await waitFor('Chrome DevTools', async () => {
    try { return (await readFile(join(evidence, 'chrome/DevToolsActivePort'), 'utf8')).split('\n')[0] }
    catch (error) { if (error.code !== 'ENOENT') throw error }
  })
  const tabs = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()
  socket = new WebSocket(tabs.find(item => item.type === 'page').webSocketDebuggerUrl)
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true })
    socket.addEventListener('error', reject, { once: true })
  })
  let seq = 0
  const pending = new Map()
  let interceptGraph
  const cdp = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++seq
    pending.set(id, { resolve, reject })
    socket.send(JSON.stringify({ id, method, params }))
  })
  socket.addEventListener('message', event => {
    const reply = JSON.parse(event.data)
    const task = pending.get(reply.id)
    if (task) {
      pending.delete(reply.id)
      if (reply.error) task.reject(new Error(JSON.stringify(reply.error)))
      else task.resolve(reply.result)
    } else if (reply.method === 'Network.requestWillBeSent') {
      const { method, url } = reply.params.request
      requests.push({ method, url })
    } else if (reply.method === 'Fetch.requestPaused' && interceptGraph) {
      void interceptGraph(reply.params.requestId).catch(error => errors.push(String(error)))
    } else if (reply.method === 'Runtime.exceptionThrown' ||
      reply.method === 'Runtime.consoleAPICalled' && reply.params.type === 'error' ||
      reply.method === 'Log.entryAdded' && reply.params.entry.level === 'error') {
      errors.push(reply)
    }
  })

  async function js(fn, ...args) {
    const { result, exceptionDetails } = await cdp('Runtime.evaluate', {
      expression: `(${fn})(...${JSON.stringify(args)})`, awaitPromise: true, returnByValue: true,
    })
    if (exceptionDetails) throw new Error(result.description ?? exceptionDetails.text)
    return result.value
  }
  const testId = id => `[data-testid="${id}"]`
  const text = selector => js(selector => document.querySelector(selector)?.textContent.trim(), selector)
  const expectText = (selector, value) => waitFor(`${selector} = ${value}`, async () => await text(selector) === value)
  const click = label => js(label => {
    const control = [...document.querySelectorAll('button')].find(el => el.textContent.trim() === label && !el.disabled)
    if (!control) throw new Error('Unavailable button ' + label)
    control.click()
  }, label)
  const select = (label, value) => js((label, value) => {
    const element = [...document.querySelectorAll('select')].find(select => {
      const clone = select.labels[0].cloneNode(true)
      clone.querySelector('select').remove()
      return clone.textContent.trim() === label
    })
    if (!element) throw new Error('Could not find ' + label)
    element.value = value
    element.dispatchEvent(new Event('change', { bubbles: true }))
  }, label, value)
  const navigate = async (id, title) => {
    await js(id => document.querySelector(`nav a[href="#${id}"]`).click(), id)
    await expectText('h1', title)
  }
  const diagnostics = () => js(async () => (await import('/src/core/pose/model.ts')).poseRuntimeDiagnostics())
  const emptyRuntime = () => waitFor('released tensors', async () => {
    const status = await diagnostics()
    return status.tensors === 0 && !status.inFlight
  })
  const frame = () => text(testId('pose-frame'))
  const ready = value => expectText(testId('pose-model-state'), value ?? 'Model ready')
  const count = selector => js(selector => document.querySelectorAll(selector).length, selector)
  const viewport = (width, height, mobile) => cdp('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile })
  const check = label => { passed.push(label); console.log('PASS', label) }
  const upload = async file => {
    const { root: doc } = await cdp('DOM.getDocument')
    const { nodeId } = await cdp('DOM.querySelector', { nodeId: doc.nodeId, selector: 'input[type=file]' })
    await cdp('DOM.setFileInputFiles', { nodeId, files: [file] })
  }
  const screenshot = async file => {
    const { data } = await cdp('Page.captureScreenshot', { format: 'png' })
    await writeFile(join(evidence, file), Buffer.from(data, 'base64'))
  }

  await cdp('Runtime.enable')
  await cdp('Log.enable')
  await cdp('Network.enable')
  await viewport(1280, 960, false)
  await cdp('Page.navigate', { url: origin })
  await expectText('h1', 'Fuzzy Logic Simulator')
  await js(() => {
    window.testStreams = []
    const original = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices)
    navigator.mediaDevices.getUserMedia = async (...args) => {
      const stream = await original(...args)
      window.testStreams.push(stream)
      return stream
    }
  })
  await navigate('ai-7', 'Pose Estimation with PoseNet')
  await expectText(testId('pose-model-state'), 'Waiting for input')
  assert.equal(await js(() => window.testStreams.length), 0)

  // Serve the same response class as a missing graph served through a static SPA fallback.
  interceptGraph = requestId => cdp('Fetch.fulfillRequest', { requestId, responseCode: 200,
    responseHeaders: [{ name: 'Content-Type', value: 'text/html' }], body: Buffer.from('<html>missing graph</html>').toString('base64') })
  await cdp('Fetch.enable', { patterns: [{ urlPattern: '*/pose/model-stride16.json' }] })
  await click('Load NASA sample')
  await ready('Model error')
  assert.match(await text(testId('pose-error')), /assets:pose/)
  await emptyRuntime()
  await cdp('Fetch.disable')
  interceptGraph = undefined
  await click('Retry inference')
  await ready()
  await expectText(testId('pose-visible'), '9 / 17')
  assert.match(await text(testId('pose-backend')), /WebGL/)
  assert.equal(await count('.pose-keypoints tbody tr'), 17)
  assert.equal(await count('.heatmap-cell'), 289)
  assert.equal(await count('.pose-bones line'), 3)
  await screenshot('photo-desktop.png')

  const initialFrame = await frame()
  const initialLatency = await text(testId('pose-latency'))
  await select('Keypoint', '6')
  await waitFor('right shoulder heat map', () => js(() => document.querySelector('.heatmap-grid').getAttribute('aria-label').startsWith('Right shoulder')))
  assert.match(await text('.pose-coordinates'), /8, 4/)
  await js(() => {
    const input = document.getElementById('pose-threshold')
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(input, '1')
    input.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await expectText(testId('pose-visible'), '0 / 17')
  assert.equal(await count('.pose-bones line'), 0)
  assert.equal(await frame(), initialFrame)
  assert.equal(await text(testId('pose-latency')), initialLatency)
  assert.match(await text('.pose-angle-table'), /Below threshold/)
  await click('Record observation')
  assert.equal(await count('.observations tbody tr'), 1)
  await click('Reset')
  await expectText(testId('pose-frame'), 'No input frame')

  await upload(join(root, 'public/pose/astronaut.png'))
  await waitFor('uploaded photo inferred', async () => /astronaut\.png · 512 × 512 · frame/.test(await frame()))
  await expectText(testId('pose-visible'), '9 / 17')
  assert.match(await text('.pose-angle-table'), /110\.7°/)
  const warmed = await diagnostics()
  assert.ok(warmed.tensors > 0 && !warmed.inFlight)
  report.photo = { visible: await text(testId('pose-visible')), mean: await text(testId('pose-mean')),
    warmup: initialLatency, subsequent: await text(testId('pose-latency')), tensorsAfterFrame: warmed.tensors }
  await click('Run photo again')
  await waitFor('repeated photo inference', async () => (await frame()).endsWith('frame 3'))
  assert.deepEqual(await diagnostics(), warmed)
  check('AI-7 photo upload, model recovery, heat-map inspection, threshold reuse, angles, observations and warm rerun')

  await cdp('Browser.setPermission', { permission: { name: 'camera' }, setting: 'denied', origin })
  await click('Start webcam')
  await waitFor('camera permission error', async () => /permission was denied/.test(await text(testId('pose-error'))))
  assert.equal(await js(() => window.testStreams.length), 0)
  await cdp('Browser.setPermission', { permission: { name: 'camera' }, setting: 'granted', origin })
  await click('Start webcam')
  const firstCamera = await waitFor('first fake camera result', async () => {
    const current = await frame()
    return /Webcam.*frame/.test(current) && current
  })
  await waitFor('continuous camera inference', async () => (await frame()) !== firstCamera)
  assert.equal(await js(() => window.testStreams.flatMap(s => s.getTracks()).filter(t => t.readyState === 'live').length), 1)
  assert.ok(await js(() => document.querySelector('.pose-stage canvas').classList.contains('pose-mirrored')))
  await js(() => [...document.querySelectorAll('label.check')].find(label => label.textContent.includes('Mirror')).querySelector('input').click())
  assert.equal(await js(() => document.querySelector('.pose-stage canvas').classList.contains('pose-mirrored')), false)
  await click('Stop webcam')
  await expectText(testId('pose-frame'), 'No input frame')
  assert.equal(await js(() => window.testStreams.flatMap(s => s.getTracks()).every(t => t.readyState === 'ended')), true)
  await waitFor('camera inference to drain', async () => !(await diagnostics()).inFlight)
  assert.equal((await diagnostics()).tensors, warmed.tensors)
  await click('Start webcam')
  await waitFor('second camera stream', async () => await js(() => window.testStreams.length === 2))
  await navigate('ai-3', 'Fuzzy Logic Simulator')
  await emptyRuntime()
  assert.equal(await js(() => window.testStreams.flatMap(s => s.getTracks()).every(t => t.readyState === 'ended')), true)
  report.camera = { input: 'Chrome fake video', streams: 2, activeTracksAfterStopAndNavigation: 0, tensorsAfterUnmount: 0 }
  check('Chrome fake webcam permission denial, continuous frames, mirroring, stopping and navigation teardown')

  await navigate('ai-7', 'Pose Estimation with PoseNet')
  // Hold the model response so that navigation reliably occurs inside an active inference request.
  let intercepted = false
  interceptGraph = async requestId => {
    intercepted = true
    await delay(300)
    await cdp('Fetch.continueRequest', { requestId }).catch(() => {})
  }
  await cdp('Fetch.enable', { patterns: [{ urlPattern: '*/pose/model-stride16.json' }] })
  await click('Load NASA sample')
  await waitFor('active inference with pending graph', async () => intercepted && (await diagnostics()).inFlight)
  await navigate('ai-2', 'Constraint Satisfaction Problems')
  await cdp('Fetch.disable')
  interceptGraph = undefined
  await emptyRuntime()
  await navigate('ai-7', 'Pose Estimation with PoseNet')
  await expectText(testId('pose-frame'), 'No input frame')
  await select('Backend preference', 'cpu')
  await click('Load NASA sample')
  await ready()
  await expectText(testId('pose-backend'), 'Backend · CPU')
  await expectText(testId('pose-visible'), '9 / 17')
  await viewport(390, 844, true)
  assert.ok(await js(() => document.documentElement.scrollWidth <= innerWidth))
  await screenshot('photo-mobile.png')

  // Create two local raster inputs. The second sets EXIF orientation 6 (rotate 90° clockwise).
  const upright = await js(async () => {
    const canvas = document.createElement('canvas')
    canvas.width = 240
    canvas.height = 160
    const ctx = canvas.getContext('2d')
    ctx.fillStyle = '#ff0000'
    ctx.fillRect(0, 0, 120, 160)
    ctx.fillStyle = '#0000ff'
    ctx.fillRect(120, 0, 120, 160)
    return canvas.toDataURL('image/jpeg').split(',')[1]
  })
  const jpeg = Buffer.from(upright, 'base64')
  const exif = Buffer.from([
    0xff, 0xe1, 0, 34, 69, 120, 105, 102, 0, 0, 73, 73, 42, 0, 8, 0, 0, 0,
    1, 0, 18, 1, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
  ])
  const imagePaths = ['landscape.jpg', 'rotated-portrait.jpg', 'corrupt.png'].map(name => join(evidence, name))
  await writeFile(imagePaths[0], jpeg)
  await writeFile(imagePaths[1], Buffer.concat([jpeg.subarray(0, 2), exif, jpeg.subarray(2)]))
  await writeFile(imagePaths[2], 'invalid PNG')
  await upload(imagePaths[0])
  await waitFor('landscape upload', async () => /landscape\.jpg · 240 × 160 · frame/.test(await frame()))
  await upload(imagePaths[1])
  await waitFor('EXIF portrait upload', async () => /rotated-portrait\.jpg · 160 × 240 · frame/.test(await frame()))
  assert.equal(await js(() => {
    const ctx = document.querySelector('.pose-stage canvas').getContext('2d')
    const top = ctx.getImageData(80, 20, 1, 1).data
    const bottom = ctx.getImageData(80, 220, 1, 1).data
    return top[0] > 240 && top[2] < 10 && bottom[0] < 10 && bottom[2] > 240
  }), true)
  await upload(imagePaths[2])
  await waitFor('corrupt input error', async () => /could not decode/.test(await text(testId('pose-error'))))
  check('Landscape photo, EXIF-oriented portrait and corrupt upload handling')
  await navigate('ai-4', 'Genetic Algorithm and TSP')
  await emptyRuntime()
  check('Navigation while an inference request is in flight, fresh remount, CPU fallback path and mobile layout')

  report.parity = await js(async () => {
    const { createPoseRuntime, assetUrl, poseRuntimeDiagnostics } = await import('/src/core/pose/model.ts')
    const { loadOrientedImage } = await import('/src/core/pose/preprocess.ts')
    const { contract, reference } = await (await fetch('/pose-test-fixtures.json')).json()
    const controller = new AbortController()
    const { signal } = controller
    const image = await loadOrientedImage(await (await fetch(assetUrl('astronaut.png'))).blob(), signal)
    const expected = {}
    for (const [role, info] of Object.entries(reference.outputs)) {
      expected[role] = new Float32Array(await (await fetch('/pose-test-tensor/' + info.file)).arrayBuffer())
    }
    const samples = {}
    const runtime = createPoseRuntime()
    try {
      for (const preference of ['auto', 'cpu']) {
        const options = { preference, signal, includeDisplacements: true }
        const pending = runtime.tryInfer(image, options)
        if (!pending || runtime.tryInfer(image, options) !== null) throw new Error('Inference did not enforce one active request.')
        const result = await pending
        const warm = await runtime.tryInfer(image, options)
        const diff = {}
        for (const [role, tensor] of Object.entries(result.tensors)) {
          const want = reference.outputs[role]
          if (tensor.name !== want.name || tensor.dtype !== 'float32' || tensor.shape.join() !== want.shape.join() ||
              tensor.values.length !== expected[role].length) throw new Error('Unexpected signature for ' + role)
          const limit = role === 'heatmap' || role === 'offsets' ? contract.parity[role] : contract.parity.displacements
          diff[role] = tensor.values.reduce((max, value, i) => Math.max(max, Math.abs(value - expected[role][i])), 0)
          if (diff[role] > limit) throw new Error(role + ' exceeded tolerance: ' + diff[role])
        }
        if (result.keypoints.length !== 17 || result.inputShape.join() !== reference.inputShape.join()) throw new Error('Invalid input or keypoint count')
        let sourcePixels = 0
        let confidence = 0
        for (const point of result.keypoints) {
          const want = reference.keypoints[point.index]
          if (point.name !== want.name || point.row !== want.row || point.column !== want.column) throw new Error('Peak mismatch: ' + point.name)
          sourcePixels = Math.max(sourcePixels, ...point.source.map((value, i) => Math.abs(value - want.source[i])))
          confidence = Math.max(confidence, Math.abs(point.score - want.score))
        }
        if (sourcePixels > contract.parity.sourcePixels || confidence > contract.parity.confidence) throw new Error('Decoded pose parity failed.')
        samples[result.backend] = { ...diff, sourcePixels, confidence, firstMs: result.elapsedMs, warmMs: warm.elapsedMs,
          signatures: Object.fromEntries(Object.entries(result.tensors).map(([role, { name, shape, dtype }]) => [role, { name, shape, dtype }])) }
      }
    } finally {
      runtime.close()
    }
    if (poseRuntimeDiagnostics().tensors !== 0) throw new Error('Runtime retained tensors after disposal.')
    return samples
  })
  assert.ok(report.parity.webgl && report.parity.cpu)
  check('All 17 keypoints and four native tensors match the Phase 1 sample reference on Chrome WebGL and CPU')

  await cdp('Page.navigate', { url: origin })
  await expectText('h1', 'Fuzzy Logic Simulator')
  await js(() => {
    for (const Canvas of [HTMLCanvasElement, OffscreenCanvas]) {
      const getContext = Canvas.prototype.getContext
      Canvas.prototype.getContext = function (kind, ...options) {
        return kind.includes('webgl') ? null : getContext.call(this, kind, ...options)
      }
    }
  })
  await navigate('ai-7', 'Pose Estimation with PoseNet')
  await click('Load NASA sample')
  await ready()
  await expectText(testId('pose-backend'), 'Backend · CPU')
  await expectText(testId('pose-visible'), '9 / 17')
  assert.match(await text('.pose-lab .notice'), /WebGL is unavailable/)
  await navigate('ai-3', 'Fuzzy Logic Simulator')
  await emptyRuntime()
  check('Automatic CPU fallback when WebGL is unavailable')

  assert.ok(requests.every(request => request.url.startsWith(origin + '/') && request.method === 'GET'))
  assert.deepEqual(errors, [])
  check('No unexpected Chrome console errors or outbound requests')

  if (includeProduction) {
    production = await preview({ root, preview: { host: '127.0.0.1', port: 0 }, logLevel: 'error' })
    const productionOrigin = 'http://127.0.0.1:' + production.httpServer.address().port
    const firstRequest = requests.length
    report.production = await runProductionSmoke({
      origin: productionOrigin, js, cdp, click, expectText, testId, text,
      navigate, viewport, screenshot, waitFor, check,
    })
    assert.ok(requests.slice(firstRequest).every(request => request.url.startsWith(productionOrigin + '/') && request.method === 'GET'))
    assert.deepEqual(errors, [])
  }

  await writeFile(join(evidence, 'results.json'), JSON.stringify(report, null, 2))
  console.log(JSON.stringify(report, null, 2))
} catch (error) {
  await writeFile(join(evidence, 'results.json'), JSON.stringify({ ...report, failure: error.stack }, null, 2))
  throw error
} finally {
  console.log('Browser evidence:', evidence)
  socket?.close()
  chrome.kill('SIGTERM')
  await Promise.all([server.close(), production?.close()])
}
