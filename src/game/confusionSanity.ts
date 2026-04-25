/**
 * Per-pair sanity vetoes for known confusion hot spots.
 *
 * Phase 6 hardening (plan.md). Empty by default — `apply(...)` is a no-op
 * until the Phase 4 training report names confusion pairs with >5% off-
 * diagonal cells. Each entry here gates a specific ambiguous MLP
 * prediction behind a cheap geometric check.
 *
 * Design: the MLP owns the default answer. Vetoes only fire when the MLP
 * is confused between two specific labels (top-1/top-2 from the candidate
 * pair) AND the distinguishing geometry falls clearly on one side. This
 * intentionally does NOT try to re-do classification — it just breaks ties
 * for pairs the data says the model struggles with.
 *
 * Adding a new veto: see the domain confusion pairs in plan.md §1 (Tiger/
 * Ram, Monkey/Dog, Snake/Bird/Dragon, Ox/Horse, Rat/Hare). Each has a
 * concrete distinguisher; encode it as a `ConfusionVeto`.
 */

import type { DetectedHand } from 'react-native-hand-signs'
import type { ClassLabel, MlpResult } from './classifier'
import { LM } from './jutsus'

/** A single pairwise veto rule. */
export interface ConfusionVeto {
  /** Label MLP predicted (top-1). */
  from: ClassLabel
  /** Label we may override to if `decide` says so. */
  to: ClassLabel
  /**
   * Return `true` to keep MLP's `from` label, `false` to switch to `to`,
   * or `null` to abstain (unclear → trust MLP).
   */
  decide: (hands: DetectedHand[]) => boolean | null
  /** Required MLP probability for `to` before the veto can fire. */
  minRunnerUpProb?: number
}

// ---------------------------------------------------------------------------
// Geometric helpers shared by vetoes. Cheap, ≪1 ms each.
// ---------------------------------------------------------------------------

function pickHand(hands: DetectedHand[], which: 'Left' | 'Right'): DetectedHand | null {
  for (const h of hands) if (h.handedness === which) return h
  return null
}

/** Fingertip-to-wrist distance as a fraction of the wrist→middle-MCP length. */
function fingerExtensionRatio(h: DetectedHand, tipIdx: number): number {
  const lm = h.landmarks
  const w = lm[LM.WRIST]
  const mcp = lm[LM.MIDDLE_MCP]
  const baseline = Math.hypot(mcp.x - w.x, mcp.y - w.y) || 1e-4
  const tip = lm[tipIdx]
  return Math.hypot(tip.x - w.x, tip.y - w.y) / baseline
}

/** Average curl across the four non-thumb fingers. 0 = flat, higher = curled. */
export function fistCurl(h: DetectedHand): number {
  const ratios = [
    fingerExtensionRatio(h, LM.INDEX_TIP),
    fingerExtensionRatio(h, LM.MIDDLE_TIP),
    fingerExtensionRatio(h, LM.RING_TIP),
    fingerExtensionRatio(h, LM.PINKY_TIP),
  ]
  // Extended fingers have tip further from wrist than MCP (ratio > ~1.8);
  // curled fingers hover around ~1.0. Lower mean = more curled.
  return 1 / (ratios.reduce((s, r) => s + r, 0) / ratios.length)
}

// ---------------------------------------------------------------------------
// Registry. Start empty. Each entry needs evidence from the Phase 4 report.
// ---------------------------------------------------------------------------

export const CONFUSION_VETOES: ConfusionVeto[] = [
  // Example template — kept commented until the confusion matrix
  // confirms this pair is a hot spot, and the threshold is tuned on the
  // validation split. Do NOT enable blindly; a wrong veto burns accuracy
  // on a class that was fine without it.
  //
  // {
  //   from: 'monkey', to: 'dog', minRunnerUpProb: 0.2,
  //   decide: (hands) => {
  //     // Dog has a fist on the bottom; Monkey has two flat palms.
  //     // Pick whichever hand sits lower in the frame.
  //     const r = pickHand(hands, 'Right'), l = pickHand(hands, 'Left')
  //     if (!r || !l) return null
  //     const lowerHand = r.landmarks[LM.WRIST].y > l.landmarks[LM.WRIST].y ? r : l
  //     return fistCurl(lowerHand) < 0.6  // true = stay monkey, false = flip to dog
  //   },
  // },
]

/**
 * Apply whichever vetoes match the current MLP prediction. No-op when the
 * registry is empty. Call AFTER personalization and BEFORE the softmax
 * smoother — vetoes must act on a single frame's argmax, not a smoothed
 * distribution.
 */
export function applyConfusionVetoes(
  pred: MlpResult,
  hands: DetectedHand[],
): MlpResult {
  if (CONFUSION_VETOES.length === 0) return pred
  for (const veto of CONFUSION_VETOES) {
    if (pred.label !== veto.from) continue
    const runnerUp = pred.top3.find(t => t.label === veto.to)
    if (!runnerUp || runnerUp.p < (veto.minRunnerUpProb ?? 0.15)) continue
    const keep = veto.decide(hands)
    if (keep === null || keep === true) continue
    // Flip. Reuse the softmax but swap label + confidence from top3.
    return {
      ...pred,
      label: veto.to,
      confidence: runnerUp.p,
      top3: [
        runnerUp,
        { label: veto.from, p: pred.confidence },
        ...pred.top3.filter(t => t.label !== veto.from && t.label !== veto.to).slice(0, 1),
      ],
    }
  }
  return pred
}

// Re-export helpers so veto authors don't need to re-import LM etc.
export { pickHand }
