/**
 * Two-stage temporal smoothing for per-frame classifier output.
 *
 * Stage 1: EMA over the softmax vector — removes high-frequency jitter
 *          without adding latency beyond α's effective tail.
 * Stage 2: N-of-M majority vote on the argmax of the smoothed distribution
 *          — prevents label flips when two classes are neck-and-neck.
 *
 * Output is "nothing / unknown" until the smoothed top-1 has held majority
 * for ≥ `minVotes` of the last `window` frames AND its probability exceeds
 * `minProb`. This is the rejection layer — it's the practical equivalent
 * of the temperature-scaled threshold in Guo et al. 2017, plus temporal
 * consistency.
 */

import type { ClassLabel } from './classifier'

export interface SmoothedPrediction {
  label: ClassLabel | null
  /** EMA-smoothed probability of the winning class. */
  confidence: number
  /** Raw smoothed softmax for callers that want the full distribution. */
  softmax: Float32Array | null
}

export interface SoftmaxSmootherOptions {
  /** EMA coefficient for the new sample. 0.4 → prior 0.6/new 0.4. */
  alpha?: number
  /** Majority-vote window length in frames. */
  window?: number
  /** How many of `window` must agree before we emit the label. */
  minVotes?: number
  /** Gate: smoothed confidence must exceed this or we emit null. */
  minProb?: number
}

export class SoftmaxSmoother {
  private readonly alpha: number
  private readonly window: number
  private readonly minVotes: number
  private readonly minProb: number
  private readonly labels: readonly ClassLabel[]
  private readonly noneIndex: number

  private ema: Float32Array | null = null
  private readonly votes: number[] = []

  constructor(
    labels: readonly ClassLabel[],
    noneIndex: number,
    opts: SoftmaxSmootherOptions = {},
  ) {
    this.labels = labels
    this.noneIndex = noneIndex
    this.alpha = opts.alpha ?? 0.4
    this.window = opts.window ?? 7
    this.minVotes = opts.minVotes ?? 5
    this.minProb = opts.minProb ?? 0.75
  }

  reset(): void {
    this.ema = null
    this.votes.length = 0
  }

  push(softmax: Float32Array): SmoothedPrediction {
    if (!this.ema || this.ema.length !== softmax.length) {
      this.ema = new Float32Array(softmax.length)
      for (let i = 0; i < softmax.length; i++) this.ema[i] = softmax[i]
    } else {
      const a = this.alpha
      const ia = 1 - a
      for (let i = 0; i < softmax.length; i++) {
        this.ema[i] = ia * this.ema[i] + a * softmax[i]
      }
    }

    let bestIdx = 0, bestP = this.ema[0]
    for (let i = 1; i < this.ema.length; i++) {
      if (this.ema[i] > bestP) { bestP = this.ema[i]; bestIdx = i }
    }

    this.votes.push(bestIdx)
    if (this.votes.length > this.window) this.votes.shift()

    let bestLabel: ClassLabel | null = null
    if (bestIdx !== this.noneIndex && bestP >= this.minProb) {
      let tally = 0
      for (const v of this.votes) if (v === bestIdx) tally++
      if (tally >= this.minVotes) bestLabel = this.labels[bestIdx]
    }

    return { label: bestLabel, confidence: bestP, softmax: this.ema }
  }
}
