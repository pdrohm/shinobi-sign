/**
 * Runtime MLP classifier. Pure-TS forward pass over weights exported from
 * `ml/train.py`. Target: <1 ms per call at 30 fps on the VisionCamera
 * worklet thread.
 *
 * The weights blob format is defined in `ml/train.py::export_weights`.
 * See `features.ts` for the 106-dim input contract — inputs here MUST be
 * produced by `buildFeatures(hands)`.
 */

import type { DetectedHand } from 'react-native-hand-signs'
import { buildFeatures, FEATURE_DIM } from './features'
import type { SealId } from './jutsus'

export type NoneLabel = 'none'
export type ClassLabel = SealId | NoneLabel

export interface ModelWeights {
  version: number
  input_dim: number
  hidden_dims: number[]
  output_dim: number
  labels: ClassLabel[]
  /** Softmax temperature (Guo et al. 2017 calibration). */
  temperature: number
  layers: Array<{
    /** Row-major [out, in] matrix. */
    W: number[][]
    /** [out] bias vector. */
    b: number[]
  }>
}

export interface MlpResult {
  label: ClassLabel
  confidence: number
  /** Full softmax distribution aligned to `labels`. */
  softmax: Float32Array
  /** Indices into `labels`, sorted by probability descending. Length ≤ 3. */
  top3: Array<{ label: ClassLabel; p: number }>
}

/**
 * A compiled classifier — flattens row-major weights into Float32Arrays for
 * cache-friendly forward passes. Instantiate once, reuse every frame.
 */
export class SealClassifier {
  readonly labels: readonly ClassLabel[]
  readonly noneIndex: number
  readonly temperature: number

  private readonly W: Float32Array[]
  private readonly b: Float32Array[]
  /** Reusable per-layer activation buffers. */
  private readonly act: Float32Array[]

  constructor(w: ModelWeights) {
    if (w.version !== 1) {
      throw new Error(`unsupported weights version ${w.version}`)
    }
    if (w.input_dim !== FEATURE_DIM) {
      throw new Error(
        `feature dim mismatch: weights expect ${w.input_dim}, runtime has ${FEATURE_DIM}`,
      )
    }
    this.labels = w.labels
    this.temperature = w.temperature > 0 ? w.temperature : 1
    const noneIdx = w.labels.indexOf('none')
    this.noneIndex = noneIdx >= 0 ? noneIdx : w.labels.length - 1

    this.W = w.layers.map(l => {
      const out = l.W.length
      const inn = l.W[0]?.length ?? 0
      const flat = new Float32Array(out * inn)
      for (let i = 0; i < out; i++) {
        for (let j = 0; j < inn; j++) flat[i * inn + j] = l.W[i][j]
      }
      return flat
    })
    this.b = w.layers.map(l => Float32Array.from(l.b))
    this.act = w.layers.map(l => new Float32Array(l.b.length))
  }

  /** argmax + softmax. Hot path. */
  predict(hands: DetectedHand[]): MlpResult {
    const x = buildFeatures(hands)
    return this.predictFeatures(x)
  }

  predictFeatures(x: Float32Array): MlpResult {
    let prev = x
    for (let li = 0; li < this.W.length; li++) {
      const isLast = li === this.W.length - 1
      const W = this.W[li]
      const b = this.b[li]
      const out = this.act[li]
      const outDim = b.length
      const inDim = prev.length
      for (let i = 0; i < outDim; i++) {
        let sum = b[i]
        const row = i * inDim
        for (let j = 0; j < inDim; j++) sum += W[row + j] * prev[j]
        out[i] = isLast ? sum : sum > 0 ? sum : 0
      }
      prev = out
    }
    const logits = prev
    const T = this.temperature
    // Softmax with max subtraction for numerical stability.
    let max = -Infinity
    for (let i = 0; i < logits.length; i++) {
      const v = logits[i] / T
      if (v > max) max = v
    }
    let sum = 0
    const probs = new Float32Array(logits.length)
    for (let i = 0; i < logits.length; i++) {
      const v = Math.exp(logits[i] / T - max)
      probs[i] = v
      sum += v
    }
    const inv = 1 / sum
    for (let i = 0; i < probs.length; i++) probs[i] *= inv

    let bestIdx = 0, bestP = probs[0]
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > bestP) { bestP = probs[i]; bestIdx = i }
    }
    const top3 = topK(probs, this.labels as readonly ClassLabel[], 3)
    return {
      label: this.labels[bestIdx],
      confidence: bestP,
      softmax: probs,
      top3,
    }
  }
}

function topK(
  probs: Float32Array,
  labels: readonly ClassLabel[],
  k: number,
): Array<{ label: ClassLabel; p: number }> {
  const idx = Array.from({ length: probs.length }, (_, i) => i)
  idx.sort((a, b) => probs[b] - probs[a])
  return idx.slice(0, Math.min(k, idx.length)).map(i => ({
    label: labels[i],
    p: probs[i],
  }))
}

/** Default label set — MUST match `ml/train.py::LABELS`. */
export const DEFAULT_LABELS: ClassLabel[] = [
  'rat', 'ox', 'tiger', 'hare', 'dragon', 'snake',
  'horse', 'ram', 'monkey', 'bird', 'dog', 'boar', 'clap', 'none',
]

/**
 * Zero-weight classifier that always predicts "none". Lets the app ship
 * with the MLP path wired up before real weights exist — flipping
 * `useMLP` on with stub weights is a no-op relative to the rule path.
 */
export function createStubWeights(
  inputDim: number = FEATURE_DIM,
  hiddenDims: number[] = [128, 64],
  labels: readonly ClassLabel[] = DEFAULT_LABELS,
): ModelWeights {
  const dims = [inputDim, ...hiddenDims, labels.length]
  const layers: ModelWeights['layers'] = []
  for (let i = 1; i < dims.length; i++) {
    const out = dims[i], inn = dims[i - 1]
    const W: number[][] = Array.from({ length: out }, () => new Array(inn).fill(0))
    const b: number[] = new Array(out).fill(0)
    layers.push({ W, b })
  }
  // Bias the final layer toward `none` so argmax is stable.
  const noneIdx = labels.indexOf('none')
  if (noneIdx >= 0) {
    layers[layers.length - 1].b[noneIdx] = 10
  }
  return {
    version: 1,
    input_dim: inputDim,
    hidden_dims: hiddenDims.slice(),
    output_dim: labels.length,
    labels: labels.slice(),
    temperature: 1,
    layers,
  }
}
