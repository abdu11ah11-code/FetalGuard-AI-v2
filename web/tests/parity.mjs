// Compares the browser signal pipeline with the Python feature table, recording by recording.
//   node tests/parity.mjs            the recordings shipped in public/traces
//   node tests/parity.mjs --all      all 552 (needs python scripts/v2/download_data.py ctu)
import { readdirSync, readFileSync, existsSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import path from 'node:path'
import { createServer } from 'vite'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const all = process.argv.includes('--all')
const find = (d) => readdirSync(d, { recursive: true }).filter((f) => String(f).endsWith('.dat')).map((f) => path.join(d, String(f)))
const files = find(all ? path.join(root, '../data/external/ctu_uhb') : path.join(root, 'public/traces'))
if (!files.length) throw new Error('no recordings found')

const [head, ...rows] = readFileSync(path.join(root, '../data/processed/v2/phase3/ctu_monitored_end_table.csv'), 'utf8').trim().split(/\r?\n/).map((l) => l.split(','))
const ref = new Map(rows.map((r) => [r[0], Object.fromEntries(head.map((h, i) => [h, r[i] === '' || r[i] === undefined ? NaN : Number(r[i])]))]))

const vite = await createServer({ root, server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' })
// ctu_1243 has one deceleration with two exactly equal low points; rounding noise picks a different one in each language
const TIES = new Set(['ctu_1243 figo_n_decel_variable', 'ctu_1243 figo_n_decel_unmatched'])
let bad = 0, checked = 0
try {
  const { analyse, parseCsv, parseCtuDat } = await vite.ssrLoadModule('/src/ctg/index.ts')
  for (const f of files) {
    const b = readFileSync(f), id = `ctu_${path.basename(f, '.dat')}`, want = ref.get(id)
    const { fhr, uc } = parseCtuDat(b.buffer.slice(b.byteOffset, b.byteOffset + b.length))
    const got = analyse(fhr, uc)
    const have = { ...got.features, q_quality: got.quality, trailing_gap_s: got.removedAtEndS }
    for (const [k, w] of Object.entries(want)) {
      if (k === 'record_id' || (k.startsWith('q_') && k !== 'q_quality')) continue
      const g = have[k] ?? NaN
      checked++
      if (TIES.has(`${id} ${k}`)) continue
      if (Number.isNaN(w) && Number.isNaN(g)) continue
      if (!(Math.abs(g - w) <= 1e-6 * Math.max(1, Math.abs(w)))) { bad++; if (bad <= 30) console.log(`${id} ${k}: python ${w}, browser ${g}`) }
    }
  }
  // CSV reader
  const csv = ['seconds,FHR,UC', ...Array.from({ length: 1200 }, (_, i) => `${i},140,10`)].join('\n')
  const p = parseCsv(csv)
  if (p.fs !== 1 || p.fhr.length !== 1200 || !p.uc) { bad++; console.log('CSV reader failed') }
  for (const t of ['a,b\n1,2', 'FHR\n140\n141']) { let threw = false; try { parseCsv(t) } catch { threw = true } if (!threw) { bad++; console.log('CSV reader accepted a bad file') } }
} finally { await vite.close() }
console.log(`${files.length} recordings, ${checked} values compared, ${bad} mismatches`)
process.exit(bad ? 1 : 0)
