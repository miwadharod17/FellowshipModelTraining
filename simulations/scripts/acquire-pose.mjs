import { createHash } from 'node:crypto'
import { mkdir, readFile, rename, unlink, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import contract from '../src/core/pose/contract.json' with { type: 'json' }

const args = process.argv.slice(2)
if (args.length && (args.length !== 2 || args[0] !== '--cache-dir' || !args[1])) {
  console.error('Usage: npm run assets:pose [-- --cache-dir /path/to/optional/assets]')
  process.exit(2)
}
const cache = args[1]
const root = fileURLToPath(new URL('../public/' + contract.checkpoint.assetDirectory + '/', import.meta.url))
const assets = [
  ...contract.checkpoint.files.map(file => ({
    ...file, source: new URL(file.name, contract.checkpoint.source).href, cachePath: 'tfjs/' + file.name,
  })),
  { ...contract.sample, cachePath: 'sample/' + contract.sample.name },
]
const hash = bytes => createHash('sha256').update(bytes).digest('hex')
const readIfPresent = path => readFile(path).catch(error => {
  if (error.code !== 'ENOENT') throw error
  return undefined
})

async function acquire(asset) {
  const path = resolve(root, asset.name)
  const existing = await readIfPresent(path)
  if (existing && hash(existing) === asset.sha256) return `Verified ${asset.name}`
  const cached = cache && await readIfPresent(resolve(cache, asset.cachePath))
  let bytes = cached && hash(cached) === asset.sha256 ? cached : undefined
  const source = bytes ? 'cache' : 'publisher'
  if (!bytes) {
    const response = await fetch(asset.source, { signal: AbortSignal.timeout(45000) })
    if (!response.ok) throw new Error(`${asset.name}: HTTP ${response.status} from ${asset.source}`)
    bytes = Buffer.from(await response.arrayBuffer())
  }
  const digest = hash(bytes)
  if (digest !== asset.sha256) throw new Error(`${asset.name}: SHA-256 mismatch (got ${digest})`)
  const temporary = path + `.${process.pid}.partial`
  try {
    await writeFile(temporary, bytes)
    await rename(temporary, path)
  } finally {
    await unlink(temporary).catch(error => { if (error.code !== 'ENOENT') throw error })
  }
  return `Acquired and verified ${asset.name} from ${source}`
}

try {
  await mkdir(root, { recursive: true })
  for (const asset of assets) console.log(await acquire(asset))
  console.log('PoseNet assets are ready in simulations/public/pose/.')
} catch (error) {
  console.error('PoseNet acquisition failed:', error.cause?.message ?? error.message)
  process.exitCode = 1
}
