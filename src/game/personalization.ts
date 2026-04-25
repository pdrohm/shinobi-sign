/**
 * Per-user kNN correction layered on top of the trained MLP.
 *
 * Flow: MLP top-1 is used as the answer UNLESS (a) the user has stored
 * per-class samples, (b) the nearest stored sample to the live feature
 * vector is within `maxDist`, and (c) that sample's label disagrees with
 * the MLP top-1. Then the user-sample label wins.
 *
 * This is strictly additive — it improves per-user precision without
 * retraining. The distance gate keeps it from overriding when the current
 * pose is nothing like any calibrated sample.
 *
 * Differs from the legacy `classifyWithKNN` in jutsus.ts in three ways:
 *  1. Uses the 106-dim feature vector (not the old 126-dim raw-landmark one).
 *  2. Runs AFTER the MLP, not AS a fallback when rules are weak.
 *  3. Only overrides on disagreement + proximity — otherwise trusts MLP.
 */

import AsyncStorage from '@react-native-async-storage/async-storage'
import { buildFeatures, FEATURE_DIM } from './features'
import type { DetectedHand } from 'react-native-hand-signs'
import type { ClassLabel, MlpResult } from './classifier'

const STORAGE_KEY = 'naruto:userkNN:v1'
const MAX_SAMPLES_PER_LABEL = 40

export interface UserKnnSample {
  label: Exclude<ClassLabel, 'none'>
  /** Serialized as number[] for JSON persistence. */
  vec: number[]
  /** ms since epoch. */
  ts: number
}

export interface UserKnnPersisted {
  v: 1
  samples: UserKnnSample[]
}

export interface PersonalizeOptions {
  /**
   * Distance cap above which the nearest user sample is considered unrelated
   * and the MLP result passes through unchanged. Tuned empirically; the
   * default trades off false overrides against missed corrections.
   */
  maxDist?: number
  /** k in the k-nearest vote. */
  k?: number
  /**
   * Margin required before overriding: only flip if the user-kNN vote ratio
   * exceeds this AND the MLP was not already confident.
   */
  minVoteRatio?: number
  /** MLP probabilities above this are never overridden. */
  mlpTrustThreshold?: number
}

export class UserKnn {
  private readonly samples: UserKnnSample[] = []

  get size(): number { return this.samples.length }

  countByLabel(): Record<string, number> {
    const out: Record<string, number> = {}
    for (const s of this.samples) out[s.label] = (out[s.label] ?? 0) + 1
    return out
  }

  /**
   * Append a sample for `label`. When the per-label cap is reached the
   * oldest sample for that label is evicted so calibration stays fresh.
   */
  addSample(hands: DetectedHand[], label: UserKnnSample['label']): void {
    this.addSampleFromVec(Array.from(buildFeatures(hands)), label)
  }

  /**
   * Lower-level entry used when the feature vector has already been built
   * (e.g. inside a camera frame-processor worklet). Dimension must match
   * FEATURE_DIM or the sample is silently rejected.
   */
  addSampleFromVec(vec: number[], label: UserKnnSample['label']): void {
    if (vec.length !== FEATURE_DIM) return
    this.samples.push({ label, vec, ts: Date.now() })
    const count = this.samples.filter(s => s.label === label).length
    if (count > MAX_SAMPLES_PER_LABEL) {
      const idx = this.samples.findIndex(s => s.label === label)
      if (idx >= 0) this.samples.splice(idx, 1)
    }
  }

  clear(label?: UserKnnSample['label']): void {
    if (!label) { this.samples.length = 0; return }
    for (let i = this.samples.length - 1; i >= 0; i--) {
      if (this.samples[i].label === label) this.samples.splice(i, 1)
    }
  }

  /**
   * MLP-first personalization. Returns the MLP result unchanged in the
   * common case; overrides only when a high-confidence nearest neighbor
   * disagrees with a mediocre MLP prediction.
   */
  personalize(
    mlp: MlpResult,
    hands: DetectedHand[],
    opts: PersonalizeOptions = {},
  ): MlpResult {
    if (this.samples.length === 0) return mlp
    const mlpTrust = opts.mlpTrustThreshold ?? 0.85
    if (mlp.confidence >= mlpTrust) return mlp
    if (mlp.label === 'none') return mlp  // never override a confident None

    const maxDist = opts.maxDist ?? 0.8
    const k = opts.k ?? 5
    const minVoteRatio = opts.minVoteRatio ?? 0.6

    const query = buildFeatures(hands)
    if (query.length !== FEATURE_DIM) return mlp

    type Scored = { label: UserKnnSample['label']; d: number }
    const scored: Scored[] = new Array(this.samples.length)
    for (let i = 0; i < this.samples.length; i++) {
      const v = this.samples[i].vec
      let sum = 0
      for (let j = 0; j < FEATURE_DIM; j++) {
        const d = query[j] - v[j]
        sum += d * d
      }
      scored[i] = { label: this.samples[i].label, d: Math.sqrt(sum) }
    }
    scored.sort((a, b) => a.d - b.d)
    const top = scored.slice(0, Math.min(k, scored.length))
    if (top[0].d > maxDist) return mlp

    const tally = new Map<UserKnnSample['label'], number>()
    for (const s of top) tally.set(s.label, (tally.get(s.label) ?? 0) + 1)
    let bestLabel: UserKnnSample['label'] | null = null
    let bestVotes = 0
    for (const [l, v] of tally) {
      if (v > bestVotes) { bestLabel = l; bestVotes = v }
    }
    if (!bestLabel) return mlp
    if (bestVotes / top.length < minVoteRatio) return mlp
    if (bestLabel === mlp.label) return mlp  // already agreed

    // Override — synthesize an MlpResult preserving the softmax for UI bars
    // but swapping the reported label + deriving confidence from kNN quality.
    const voteRatio = bestVotes / top.length
    const distScore = Math.exp(-top[0].d * 2)
    const confidence = Math.min(0.95, voteRatio * distScore + 0.2)
    return {
      ...mlp,
      label: bestLabel,
      confidence,
      top3: [
        { label: bestLabel, p: confidence },
        ...mlp.top3.filter(t => t.label !== bestLabel).slice(0, 2),
      ],
    }
  }

  async load(): Promise<void> {
    const raw = await AsyncStorage.getItem(STORAGE_KEY)
    if (!raw) return
    try {
      const parsed = JSON.parse(raw) as UserKnnPersisted
      if (parsed.v !== 1 || !Array.isArray(parsed.samples)) return
      this.samples.length = 0
      for (const s of parsed.samples) {
        if (s.vec.length === FEATURE_DIM) this.samples.push(s)
      }
    } catch {
      /* ignore, start empty */
    }
  }

  async save(): Promise<void> {
    const payload: UserKnnPersisted = { v: 1, samples: this.samples }
    await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(payload))
  }
}
