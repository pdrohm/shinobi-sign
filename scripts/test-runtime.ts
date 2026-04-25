/**
 * Runtime smoke tests for the pure-JS pieces of the classifier pipeline.
 * Executes the same code paths that run inside the VisionCamera worklet,
 * minus anything that requires React Native / AsyncStorage.
 *
 * Compiled & run via:
 *   npx tsc -p scripts/tsconfig.json && node scripts/dist/scripts/test-runtime.js
 * (see `npm run test:runtime`)
 */

import { SealClassifier, createStubWeights, DEFAULT_LABELS } from '../src/game/classifier'
import { SoftmaxSmoother } from '../src/game/smoother'
import { buildFeatures, FEATURE_DIM, FEATURE_INDEX } from '../src/game/features'
import { FIXTURES } from './fixtures'

type Tester = (name: string, fn: () => void) => void

let failures = 0
const test: Tester = (name, fn) => {
  try {
    fn()
    console.log(`[ ok ] ${name}`)
  } catch (e) {
    failures++
    console.log(`[FAIL] ${name}: ${e instanceof Error ? e.message : String(e)}`)
  }
}

const assert = (cond: unknown, msg: string) => {
  if (!cond) throw new Error(msg)
}
const near = (a: number, b: number, eps: number, msg: string) => {
  if (Math.abs(a - b) > eps) throw new Error(`${msg}: ${a} vs ${b} (eps ${eps})`)
}

// ---------------------------------------------------------------------------
// classifier.ts
// ---------------------------------------------------------------------------

test('stub weights: always predicts "none" with ~1.0 confidence', () => {
  const clf = new SealClassifier(createStubWeights())
  for (const fx of FIXTURES) {
    const res = clf.predict(fx.hands as Parameters<typeof clf.predict>[0])
    assert(res.label === 'none', `${fx.name}: label=${res.label}`)
    near(res.confidence, 1.0, 0.01, `${fx.name}: conf`)
  }
})

test('predict: softmax sums to 1', () => {
  const clf = new SealClassifier(createStubWeights())
  const res = clf.predict(FIXTURES[1].hands as Parameters<typeof clf.predict>[0])
  let s = 0
  for (const v of res.softmax) s += v
  near(s, 1, 1e-5, 'softmax sum')
})

test('predict: top3 length ≤ 3 and descending', () => {
  const clf = new SealClassifier(createStubWeights())
  const res = clf.predict(FIXTURES[1].hands as Parameters<typeof clf.predict>[0])
  assert(res.top3.length <= 3, 'top3 length')
  for (let i = 1; i < res.top3.length; i++) {
    assert(res.top3[i - 1].p >= res.top3[i].p, 'top3 ordering')
  }
})

test('predict: deterministic across repeat calls', () => {
  const clf = new SealClassifier(createStubWeights())
  const hands = FIXTURES[3].hands as Parameters<typeof clf.predict>[0]
  const a = clf.predict(hands)
  const b = clf.predict(hands)
  for (let i = 0; i < a.softmax.length; i++) {
    near(a.softmax[i], b.softmax[i], 1e-9, `softmax[${i}]`)
  }
})

test('weights version mismatch throws', () => {
  const w = createStubWeights()
  w.version = 99
  let threw = false
  try { new SealClassifier(w) } catch { threw = true }
  assert(threw, 'expected version throw')
})

test('weights feature-dim mismatch throws', () => {
  const w = createStubWeights(105)
  let threw = false
  try { new SealClassifier(w) } catch { threw = true }
  assert(threw, 'expected feature-dim throw')
})

// ---------------------------------------------------------------------------
// smoother.ts
// ---------------------------------------------------------------------------

function oneHot(n: number, idx: number, peak = 0.99): Float32Array {
  const v = new Float32Array(n)
  const residual = (1 - peak) / (n - 1)
  for (let i = 0; i < n; i++) v[i] = i === idx ? peak : residual
  return v
}

test('smoother: requires N-of-M agreement before emitting', () => {
  const sm = new SoftmaxSmoother(DEFAULT_LABELS, DEFAULT_LABELS.indexOf('none'), {
    alpha: 1.0, window: 5, minVotes: 4, minProb: 0.5,
  })
  const tigerIdx = DEFAULT_LABELS.indexOf('tiger')
  const noneIdx = DEFAULT_LABELS.indexOf('none')
  // 3 tiger votes in 5-window — not enough
  sm.push(oneHot(14, tigerIdx))
  sm.push(oneHot(14, tigerIdx))
  sm.push(oneHot(14, noneIdx))
  sm.push(oneHot(14, noneIdx))
  const r = sm.push(oneHot(14, tigerIdx))
  // bestIdx is whichever class wins argmax on the last EMA — with alpha=1
  // that's the most recent push (tiger). But tally is 3/5 < minVotes=4.
  assert(r.label === null, `expected null, got ${r.label}`)
})

test('smoother: emits after sufficient agreement', () => {
  const sm = new SoftmaxSmoother(DEFAULT_LABELS, DEFAULT_LABELS.indexOf('none'), {
    alpha: 1.0, window: 5, minVotes: 4, minProb: 0.5,
  })
  const tigerIdx = DEFAULT_LABELS.indexOf('tiger')
  let last = null as any
  for (let i = 0; i < 5; i++) last = sm.push(oneHot(14, tigerIdx))
  assert(last.label === 'tiger', `expected tiger, got ${last?.label}`)
})

test('smoother: None argmax never emits a label', () => {
  const sm = new SoftmaxSmoother(DEFAULT_LABELS, DEFAULT_LABELS.indexOf('none'), {
    alpha: 1.0, window: 3, minVotes: 2, minProb: 0.5,
  })
  const noneIdx = DEFAULT_LABELS.indexOf('none')
  sm.push(oneHot(14, noneIdx))
  sm.push(oneHot(14, noneIdx))
  const r = sm.push(oneHot(14, noneIdx))
  assert(r.label === null, `expected null for None argmax, got ${r.label}`)
})

test('smoother: below minProb never emits', () => {
  const sm = new SoftmaxSmoother(DEFAULT_LABELS, DEFAULT_LABELS.indexOf('none'), {
    alpha: 1.0, window: 3, minVotes: 2, minProb: 0.95,
  })
  const tigerIdx = DEFAULT_LABELS.indexOf('tiger')
  const weak = oneHot(14, tigerIdx, 0.4)  // peak 0.4 < minProb 0.95
  sm.push(weak); sm.push(weak)
  const r = sm.push(weak)
  assert(r.label === null, `expected null below threshold, got ${r.label}`)
})

test('smoother: reset clears state', () => {
  const sm = new SoftmaxSmoother(DEFAULT_LABELS, DEFAULT_LABELS.indexOf('none'), {
    alpha: 1.0, window: 2, minVotes: 2, minProb: 0.5,
  })
  const tigerIdx = DEFAULT_LABELS.indexOf('tiger')
  sm.push(oneHot(14, tigerIdx))
  sm.push(oneHot(14, tigerIdx))  // would emit next push
  sm.reset()
  const r = sm.push(oneHot(14, tigerIdx))
  assert(r.label === null, 'post-reset must re-accumulate votes')
})

// ---------------------------------------------------------------------------
// features.ts invariants
// ---------------------------------------------------------------------------

test('features: empty hands → all zeros', () => {
  const v = buildFeatures([])
  assert(v.length === FEATURE_DIM, 'length')
  for (let i = 0; i < v.length; i++) {
    if (v[i] !== 0) throw new Error(`idx ${i} nonzero: ${v[i]}`)
  }
})

test('features: wrist index pairs are zero by construction', () => {
  const v = buildFeatures(FIXTURES[1].hands as Parameters<typeof buildFeatures>[0])
  // slot 0 WRIST is indices [0,1] in slot-local coords; wrist-origin means 0
  near(v[FEATURE_INDEX.SLOT_RIGHT_START + 0], 0, 1e-6, 'right wrist x')
  near(v[FEATURE_INDEX.SLOT_RIGHT_START + 1], 0, 1e-6, 'right wrist y')
})

test('features: presence flags match input', () => {
  const single = buildFeatures(FIXTURES[1].hands as Parameters<typeof buildFeatures>[0])
  assert(single[FEATURE_INDEX.RIGHT_PRESENT] === 1, 'right present')
  assert(single[FEATURE_INDEX.LEFT_PRESENT] === 0, 'left absent')
  const both = buildFeatures(FIXTURES[3].hands as Parameters<typeof buildFeatures>[0])
  assert(both[FEATURE_INDEX.RIGHT_PRESENT] === 1, 'both: right')
  assert(both[FEATURE_INDEX.LEFT_PRESENT] === 1, 'both: left')
})

test('features: max |x|,|y| over a hand slot = 1 (Kazuhito scale)', () => {
  const v = buildFeatures(FIXTURES[1].hands as Parameters<typeof buildFeatures>[0])
  let max = 0
  for (let i = 0; i < 42; i++) {
    const a = Math.abs(v[FEATURE_INDEX.SLOT_RIGHT_START + i])
    if (a > max) max = a
  }
  near(max, 1, 1e-6, 'scale=1 for single right hand')
})

test('features: low-score hand is gated out', () => {
  const v = buildFeatures(FIXTURES[5].hands as Parameters<typeof buildFeatures>[0])
  assert(v[FEATURE_INDEX.RIGHT_PRESENT] === 1, 'right present')
  assert(v[FEATURE_INDEX.LEFT_PRESENT] === 0, 'low-score left should be gated')
})

// ---------------------------------------------------------------------------

if (failures > 0) {
  console.log(`\n${failures} failure${failures > 1 ? 's' : ''}`)
  process.exit(1)
}
console.log(`\nall passed`)
