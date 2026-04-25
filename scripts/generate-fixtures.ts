/**
 * Generate expected-feature fixtures by running `buildFeatures` on each
 * FIXTURE case. Writes `ml/fixtures/expected_features.json` for
 * consumption by `ml/verify_parity.py`.
 *
 * Run with:
 *   node --experimental-strip-types --no-warnings \
 *        scripts/generate-fixtures.ts
 */

import { writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { buildFeatures } from '../src/game/features'
import { FIXTURES } from './fixtures'

// CommonJS-compiled output: __dirname resolves to scripts/dist/scripts/
const outPath = join(__dirname, '..', '..', '..', 'ml', 'fixtures', 'expected_features.json')

const records = FIXTURES.map(fx => {
  const v = buildFeatures(
    fx.hands.map(h => ({
      handedness: h.handedness,
      score: h.score,
      landmarks: h.landmarks,
    })) as Parameters<typeof buildFeatures>[0],
  )
  return {
    name: fx.name,
    input: fx,
    expected: Array.from(v),
  }
})

writeFileSync(outPath, JSON.stringify(records, null, 2))
console.log(`wrote ${records.length} fixtures → ${outPath}`)
