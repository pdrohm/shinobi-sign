/**
 * Dataset-capture primitives for the Phase 2 landmark-recording tool.
 *
 * Each tap on the capture screen writes one `Sample` describing the raw
 * MediaPipe output for a labelled seal. Samples are kept in memory and
 * exported as NDJSON via the built-in Share API — no native deps needed.
 *
 * The Python training notebook reads this NDJSON directly; the `Sample`
 * schema below is the contract between the two.
 */

import type { DetectionResult, DetectedHand } from 'react-native-hand-signs'
import type { SealId } from './jutsus'

/** Additional class used only for training — represents "no seal". */
export type NoneLabel = 'none'
export type CaptureLabel = SealId | NoneLabel

export const ALL_CAPTURE_LABELS: CaptureLabel[] = [
  'rat', 'ox', 'tiger', 'hare', 'dragon', 'snake',
  'horse', 'ram', 'monkey', 'bird', 'dog', 'boar', 'clap',
  'none',
]

/**
 * One labelled frame. Kept intentionally minimal — only what the trainer
 * needs. Image data is not stored; just the 21×3 landmarks per hand.
 */
export interface Sample {
  /** Schema version — bump if the layout changes. */
  v: 1
  /** ms since epoch. */
  ts: number
  /** Free-form subject identifier — used for leave-one-subject-out splits. */
  subject: string
  /** Camera position at capture time. */
  camera: 'front' | 'back'
  /** Ground-truth label. */
  label: CaptureLabel
  /** Frame width/height the landmarks were normalized to. */
  frameW: number
  frameH: number
  /** Up to 2 hands, length 21 per `landmarks`. */
  hands: Array<{
    handedness: 'Left' | 'Right'
    score: number
    landmarks: Array<{ x: number; y: number; z: number }>
  }>
}

export function buildSample(
  result: DetectionResult,
  label: CaptureLabel,
  subject: string,
  camera: 'front' | 'back',
): Sample {
  return {
    v: 1,
    ts: Date.now(),
    subject,
    camera,
    label,
    frameW: result.frameWidth,
    frameH: result.frameHeight,
    hands: result.hands.map(h => ({
      handedness: h.handedness,
      score: h.score,
      landmarks: h.landmarks.map(p => ({ x: p.x, y: p.y, z: p.z })),
    })),
  }
}

/** Serialize a list of samples as newline-delimited JSON. */
export function toNDJSON(samples: Sample[]): string {
  return samples.map(s => JSON.stringify(s)).join('\n')
}

export interface CaptureCounts {
  total: number
  perLabel: Partial<Record<CaptureLabel, number>>
}

export function countByLabel(samples: Sample[]): CaptureCounts {
  const perLabel: Partial<Record<CaptureLabel, number>> = {}
  for (const s of samples) {
    perLabel[s.label] = (perLabel[s.label] ?? 0) + 1
  }
  return { total: samples.length, perLabel }
}

/**
 * Drop captures that are obviously unusable before they enter the dataset.
 * Kept conservative — the trainer can filter further.
 */
export function isValidSample(s: Sample): boolean {
  if (s.label !== 'none' && s.hands.length === 0) return false
  if (s.hands.some(h => h.landmarks.length !== 21)) return false
  if (s.hands.some(h => h.score < 0.3)) return false
  return true
}

/** Hand-level filter mirroring the runtime MIN_HAND_SCORE gate. */
export function gateSampleHands(s: Sample, minScore: number): DetectedHand[] {
  return s.hands
    .filter(h => h.score >= minScore)
    .map(h => ({
      handedness: h.handedness,
      score: h.score,
      landmarks: h.landmarks,
    }))
}
