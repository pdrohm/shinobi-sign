/**
 * Canonical feature extraction for the seal classifier.
 *
 * Contract: this file and `ml/extract_features.py` MUST produce identical
 * 106-dim vectors for the same input landmarks. Any change here needs to be
 * mirrored in the Python file, or the trained model will be silently wrong
 * at inference time.
 *
 * Layout (total 106 floats):
 *   [0..41]    slot 0 ("right-canonical") — 21 × (x,y) wrist-origin, max-abs-scaled
 *   [42..83]   slot 1 ("left-canonical")  — same normalization, left hand
 *   [84..88]   slot 0 finger extension angles (thumb,index,middle,ring,pinky)
 *   [89..93]   slot 1 finger extension angles
 *   [94..97]   inter-hand geometry (wristDist, dx, dy, palmAxisDelta)
 *   [98..103]  pairwise fingertip distances between hands (thumb,index,middle,
 *              ring,pinky same-finger + thumb-index cross)
 *   [104]      right_present (0/1)
 *   [105]      left_present (0/1)
 *
 * Z is intentionally dropped — MediaPipe's monocular depth is noisy on mobile
 * and hurts more than it helps for discrete pose classification.
 */

import type { DetectedHand, HandLandmark } from 'react-native-hand-signs'
import { gateHands, LM } from './jutsus'

export const FEATURE_DIM = 106
export const SLOT_DIM = 42
export const PER_HAND_ANGLES = 5

/** Single index into the flat 106-dim vector, for debugging. */
export const FEATURE_INDEX = {
  SLOT_RIGHT_START: 0,
  SLOT_LEFT_START: 42,
  ANGLES_RIGHT_START: 84,
  ANGLES_LEFT_START: 89,
  INTER_HAND_START: 94,
  PAIRWISE_START: 98,
  RIGHT_PRESENT: 104,
  LEFT_PRESENT: 105,
} as const

// --- math helpers ----------------------------------------------------------

function dist2D(a: HandLandmark, b: HandLandmark): number {
  const dx = a.x - b.x, dy = a.y - b.y
  return Math.hypot(dx, dy)
}

/** Characteristic length of a hand for inter-hand scale normalization. */
function handBaselineScale(lm: HandLandmark[]): number {
  return Math.max(1e-4, dist2D(lm[LM.WRIST], lm[LM.MIDDLE_MCP]))
}

/** Clamp to [-1, 1] — softmax inputs explode if features blow up. */
function clamp11(v: number): number {
  return v < -1 ? -1 : v > 1 ? 1 : v
}

/**
 * Per-hand normalization: translate so wrist = origin, then scale so the
 * largest |x| or |y| across 21 points = 1. Produces 42 floats.
 *
 * This is Kazuhito's recipe — stable for frontal views, unlike scaling by
 * the wrist↔middle-MCP distance which collapses when the finger points at
 * the camera. Reference: github.com/kinivi/hand-gesture-recognition-mediapipe
 */
function normalizeHand(lm: HandLandmark[], out: Float32Array, offset: number) {
  const w = lm[LM.WRIST]
  let maxAbs = 1e-4
  for (let i = 0; i < 21; i++) {
    const dx = lm[i].x - w.x
    const dy = lm[i].y - w.y
    const a = Math.abs(dx)
    const b = Math.abs(dy)
    if (a > maxAbs) maxAbs = a
    if (b > maxAbs) maxAbs = b
  }
  const inv = 1 / maxAbs
  for (let i = 0; i < 21; i++) {
    out[offset + i * 2 + 0] = clamp11((lm[i].x - w.x) * inv)
    out[offset + i * 2 + 1] = clamp11((lm[i].y - w.y) * inv)
  }
}

/**
 * Finger curl angle sum (MCP→PIP, PIP→DIP) — larger angles = more bent.
 * Returned in [0, π]. Thumb uses the CMC/MCP/IP/TIP chain.
 */
function fingerCurlAngle(
  lm: HandLandmark[],
  mcp: number,
  pip: number,
  dip: number,
  tip: number,
): number {
  const angleBetween = (a: number, b: number, c: number): number => {
    const v1x = lm[a].x - lm[b].x, v1y = lm[a].y - lm[b].y
    const v2x = lm[c].x - lm[b].x, v2y = lm[c].y - lm[b].y
    const dot = v1x * v2x + v1y * v2y
    const m1 = Math.hypot(v1x, v1y), m2 = Math.hypot(v2x, v2y)
    if (m1 < 1e-6 || m2 < 1e-6) return 0
    const cos = Math.max(-1, Math.min(1, dot / (m1 * m2)))
    return Math.PI - Math.acos(cos)  // 0 = straight, π ≈ fully curled
  }
  return (angleBetween(mcp, pip, dip) + angleBetween(pip, dip, tip)) / (2 * Math.PI)
}

function writeAngles(lm: HandLandmark[], out: Float32Array, offset: number) {
  out[offset + 0] = fingerCurlAngle(lm, LM.THUMB_CMC, LM.THUMB_MCP, LM.THUMB_IP, LM.THUMB_TIP)
  out[offset + 1] = fingerCurlAngle(lm, LM.INDEX_MCP, LM.INDEX_PIP, LM.INDEX_DIP, LM.INDEX_TIP)
  out[offset + 2] = fingerCurlAngle(lm, LM.MIDDLE_MCP, LM.MIDDLE_PIP, LM.MIDDLE_DIP, LM.MIDDLE_TIP)
  out[offset + 3] = fingerCurlAngle(lm, LM.RING_MCP, LM.RING_PIP, LM.RING_DIP, LM.RING_TIP)
  out[offset + 4] = fingerCurlAngle(lm, LM.PINKY_MCP, LM.PINKY_PIP, LM.PINKY_DIP, LM.PINKY_TIP)
}

// --- public API ------------------------------------------------------------

/**
 * Build a 106-dim feature vector from a gated hand list. See layout above.
 * Missing hands contribute zeros for their slot, angles, and pairwise
 * distances, with a 0 presence flag.
 *
 * Handedness assignment:
 *   slot 0 := hand whose MediaPipe handedness is "Right"
 *   slot 1 := hand whose MediaPipe handedness is "Left"
 * If the same handedness appears twice (rare tracker glitch), the higher-
 * score hand wins slot 0.
 */
export function buildFeatures(rawHands: DetectedHand[]): Float32Array {
  const hands = gateHands(rawHands)
  const out = new Float32Array(FEATURE_DIM)

  let right: DetectedHand | null = null
  let left: DetectedHand | null = null
  for (const h of hands) {
    if (h.handedness === 'Right') {
      if (!right || h.score > right.score) {
        if (right) left = left ?? right
        right = h
      } else if (!left) left = h
    } else {
      if (!left || h.score > left.score) {
        if (left) right = right ?? left
        left = h
      } else if (!right) right = h
    }
  }

  if (right) {
    normalizeHand(right.landmarks, out, FEATURE_INDEX.SLOT_RIGHT_START)
    writeAngles(right.landmarks, out, FEATURE_INDEX.ANGLES_RIGHT_START)
    out[FEATURE_INDEX.RIGHT_PRESENT] = 1
  }
  if (left) {
    normalizeHand(left.landmarks, out, FEATURE_INDEX.SLOT_LEFT_START)
    writeAngles(left.landmarks, out, FEATURE_INDEX.ANGLES_LEFT_START)
    out[FEATURE_INDEX.LEFT_PRESENT] = 1
  }

  if (right && left) {
    const R = right.landmarks, L = left.landmarks
    const scale = (handBaselineScale(R) + handBaselineScale(L)) / 2
    const invScale = 1 / scale

    const wristDist = dist2D(R[LM.WRIST], L[LM.WRIST]) * invScale
    const dx = (R[LM.WRIST].x - L[LM.WRIST].x) * invScale
    const dy = (R[LM.WRIST].y - L[LM.WRIST].y) * invScale
    // Angle between the two hand "palm axes" (wrist→middle-MCP), in [0, π/π] normalized.
    const rVec = { x: R[LM.MIDDLE_MCP].x - R[LM.WRIST].x, y: R[LM.MIDDLE_MCP].y - R[LM.WRIST].y }
    const lVec = { x: L[LM.MIDDLE_MCP].x - L[LM.WRIST].x, y: L[LM.MIDDLE_MCP].y - L[LM.WRIST].y }
    const dot = rVec.x * lVec.x + rVec.y * lVec.y
    const m = Math.hypot(rVec.x, rVec.y) * Math.hypot(lVec.x, lVec.y)
    const palmAxisDelta = m > 1e-6 ? Math.acos(Math.max(-1, Math.min(1, dot / m))) / Math.PI : 0

    out[FEATURE_INDEX.INTER_HAND_START + 0] = clamp11(wristDist / 5) * 5  // keep raw, clamp extreme
    out[FEATURE_INDEX.INTER_HAND_START + 1] = dx
    out[FEATURE_INDEX.INTER_HAND_START + 2] = dy
    out[FEATURE_INDEX.INTER_HAND_START + 3] = palmAxisDelta

    const pw = FEATURE_INDEX.PAIRWISE_START
    out[pw + 0] = dist2D(R[LM.THUMB_TIP],  L[LM.THUMB_TIP])  * invScale
    out[pw + 1] = dist2D(R[LM.INDEX_TIP],  L[LM.INDEX_TIP])  * invScale
    out[pw + 2] = dist2D(R[LM.MIDDLE_TIP], L[LM.MIDDLE_TIP]) * invScale
    out[pw + 3] = dist2D(R[LM.RING_TIP],   L[LM.RING_TIP])   * invScale
    out[pw + 4] = dist2D(R[LM.PINKY_TIP],  L[LM.PINKY_TIP])  * invScale
    out[pw + 5] = dist2D(R[LM.THUMB_TIP],  L[LM.INDEX_TIP])  * invScale
  }

  return out
}
