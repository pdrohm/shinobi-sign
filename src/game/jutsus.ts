/**
 * Naruto hand-sign domain: the 12 zodiac seals and canonical jutsus.
 *
 * Classification strategy:
 *  Rules first (cheap, deterministic), kNN second for weak seals, mode
 *  over a sliding window third for temporal smoothing.
 */

import type { DetectedHand, HandLandmark } from 'react-native-hand-signs'

// --- MediaPipe hand landmark index map (21 points) --------------------------
export const LM = {
  WRIST: 0,
  THUMB_CMC: 1, THUMB_MCP: 2, THUMB_IP: 3, THUMB_TIP: 4,
  INDEX_MCP: 5, INDEX_PIP: 6, INDEX_DIP: 7, INDEX_TIP: 8,
  MIDDLE_MCP: 9, MIDDLE_PIP: 10, MIDDLE_DIP: 11, MIDDLE_TIP: 12,
  RING_MCP: 13, RING_PIP: 14, RING_DIP: 15, RING_TIP: 16,
  PINKY_MCP: 17, PINKY_PIP: 18, PINKY_DIP: 19, PINKY_TIP: 20,
} as const

export type SealId =
  | 'rat' | 'ox' | 'tiger' | 'hare' | 'dragon' | 'snake'
  | 'horse' | 'ram' | 'monkey' | 'bird' | 'dog' | 'boar'
  | 'clap'

export const ALL_SEAL_IDS: SealId[] = [
  'rat', 'ox', 'tiger', 'hare', 'dragon', 'snake',
  'horse', 'ram', 'monkey', 'bird', 'dog', 'boar', 'clap',
]

export interface Seal {
  id: SealId
  japanese: string
  english: string
  element?: 'Fire' | 'Water' | 'Earth' | 'Wind' | 'Lightning'
}

export const SEALS: Record<SealId, Seal> = {
  rat:    { id: 'rat',    japanese: 'Ne',      english: 'Rat' },
  ox:     { id: 'ox',     japanese: 'Ushi',    english: 'Ox' },
  tiger:  { id: 'tiger',  japanese: 'Tora',    english: 'Tiger',  element: 'Fire' },
  hare:   { id: 'hare',   japanese: 'U',       english: 'Hare' },
  dragon: { id: 'dragon', japanese: 'Tatsu',   english: 'Dragon' },
  snake:  { id: 'snake',  japanese: 'Mi',      english: 'Snake',  element: 'Earth' },
  horse:  { id: 'horse',  japanese: 'Uma',     english: 'Horse' },
  ram:    { id: 'ram',    japanese: 'Hitsuji', english: 'Ram' },
  monkey: { id: 'monkey', japanese: 'Saru',    english: 'Monkey' },
  bird:   { id: 'bird',   japanese: 'Tori',    english: 'Bird',   element: 'Wind' },
  dog:    { id: 'dog',    japanese: 'Inu',     english: 'Dog',    element: 'Water' },
  boar:   { id: 'boar',   japanese: 'I',       english: 'Boar' },
  clap:   { id: 'clap',   japanese: 'Gasshō',  english: 'Clap' },
}

// --- Jutsu catalog ---------------------------------------------------------
export interface Jutsu {
  id: string
  name: string
  japanese: string
  element?: Seal['element']
  sequence: SealId[]
  description: string
  color: string
  /** Cooldown in ms after the jutsu fires. */
  cooldownMs: number
  /** Chakra cost, 0..100. */
  chakraCost: number
}

export const JUTSUS: Jutsu[] = [
  {
    id: 'fireball',
    name: 'Great Fireball Technique',
    japanese: 'Katon: Gōkakyū no Jutsu',
    element: 'Fire',
    sequence: ['snake', 'ram', 'monkey', 'boar', 'horse', 'tiger'],
    description: 'Exhales a massive sphere of flame',
    color: '#ff5722',
    cooldownMs: 30_000,
    chakraCost: 40,
  },
  {
    id: 'chidori',
    name: 'Chidori',
    japanese: 'Chidori',
    element: 'Lightning',
    sequence: ['ox', 'hare', 'monkey'],
    description: 'A thousand birds chirping — piercing lightning strike',
    color: '#03a9f4',
    cooldownMs: 60_000,
    chakraCost: 55,
  },
  {
    id: 'shadow_clone',
    name: 'Shadow Clone Technique',
    japanese: 'Kage Bunshin no Jutsu',
    sequence: ['ram', 'clap'],
    description: 'Splits chakra to create a solid clone',
    color: '#ffeb3b',
    cooldownMs: 10_000,
    chakraCost: 20,
  },
  {
    id: 'earth_wall',
    name: 'Earth Wall',
    japanese: 'Doton: Doryūheki',
    element: 'Earth',
    sequence: ['tiger', 'hare', 'boar', 'dog', 'snake'],
    description: 'Raises a wall of packed earth',
    color: '#8d6e63',
    cooldownMs: 20_000,
    chakraCost: 30,
  },
  {
    id: 'rasengan',
    name: 'Rasengan',
    japanese: 'Rasengan',
    sequence: ['ram', 'clap'],
    description: 'Pure chakra spiral — no ninjutsu needed',
    color: '#2196f3',
    cooldownMs: 45_000,
    chakraCost: 50,
  },
]

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------
type P3 = { x: number; y: number; z: number }

const dist = (a: P3, b: P3) =>
  Math.hypot(a.x - b.x, a.y - b.y, (a.z ?? 0) - (b.z ?? 0))
const dist2D = (a: P3, b: P3) =>
  Math.hypot(a.x - b.x, a.y - b.y)

const handScale = (lm: HandLandmark[]) =>
  Math.max(0.01, dist2D(lm[LM.WRIST], lm[LM.MIDDLE_MCP]))

const fingerExtensions = (lm: HandLandmark[]) => {
  const w = lm[LM.WRIST]
  const scale = handScale(lm)

  const ratio = (tipIdx: number, pipIdx: number) => {
    const tip = dist2D(lm[tipIdx], w) / scale
    const pip = dist2D(lm[pipIdx], w) / scale
    return tip - pip
  }

  const thumbAngle = () => {
    const v1 = { x: lm[LM.THUMB_MCP].x - lm[LM.THUMB_CMC].x, y: lm[LM.THUMB_MCP].y - lm[LM.THUMB_CMC].y }
    const v2 = { x: lm[LM.THUMB_TIP].x - lm[LM.THUMB_MCP].x, y: lm[LM.THUMB_TIP].y - lm[LM.THUMB_MCP].y }
    const dot = v1.x * v2.x + v1.y * v2.y
    const m1 = Math.hypot(v1.x, v1.y), m2 = Math.hypot(v2.x, v2.y)
    return Math.acos(Math.max(-1, Math.min(1, dot / (m1 * m2 + 1e-6))))
  }

  return {
    thumb:  thumbAngle() < 0.7,
    index:  ratio(LM.INDEX_TIP, LM.INDEX_PIP) > 0.15,
    middle: ratio(LM.MIDDLE_TIP, LM.MIDDLE_PIP) > 0.15,
    ring:   ratio(LM.RING_TIP, LM.RING_PIP) > 0.15,
    pinky:  ratio(LM.PINKY_TIP, LM.PINKY_PIP) > 0.15,
  }
}

// ---------------------------------------------------------------------------
// Two-hand seal classification (rule-based)
// ---------------------------------------------------------------------------
export interface ClassificationResult {
  seal: SealId | null
  confidence: number
  debug?: string
}

/**
 * Minimum per-hand MediaPipe score required to enter classification.
 * MediaPipe's per-landmark visibility/presence is not reliably populated for
 * hands, so the hand-level `score` is the only trustworthy confidence signal.
 * Mirrors the `min_hand_presence_confidence` value passed to native configure.
 */
export const MIN_HAND_SCORE = 0.5

/**
 * Drop hands below `minScore`. Applied at the entry of every classifier so
 * phantom low-confidence detections never reach the rules/model.
 */
export function gateHands(
  hands: DetectedHand[],
  minScore: number = MIN_HAND_SCORE,
): DetectedHand[] {
  return hands.filter(h => h.score >= minScore)
}

export function classifySeal(hands: DetectedHand[]): ClassificationResult {
  hands = gateHands(hands)
  if (hands.length === 0) return { seal: null, confidence: 0 }

  // Single-hand: some seals are visually distinct enough with one hand.
  // Lower confidence than two-hand since we're losing half the signal.
  if (hands.length === 1) {
    return classifySingleHand(hands[0])
  }

  const [h1, h2] = hands
  const left  = h1.handedness === 'Left' ? h1 : h2
  const right = h1.handedness === 'Right' ? h1 : h2
  const L = left.landmarks
  const R = right.landmarks
  const fsL = fingerExtensions(L)
  const fsR = fingerExtensions(R)

  const scale = (handScale(L) + handScale(R)) / 2
  const wristDist    = dist2D(L[LM.WRIST], R[LM.WRIST]) / scale
  const palmTouching = wristDist < 2.2
  const palmsClose   = wristDist < 3.5

  const indexTips  = dist2D(L[LM.INDEX_TIP],  R[LM.INDEX_TIP])  / scale
  const middleTips = dist2D(L[LM.MIDDLE_TIP], R[LM.MIDDLE_TIP]) / scale
  const pinkyTips  = dist2D(L[LM.PINKY_TIP],  R[LM.PINKY_TIP])  / scale
  const thumbTips  = dist2D(L[LM.THUMB_TIP],  R[LM.THUMB_TIP])  / scale

  const dbg = `wrist=${wristDist.toFixed(2)} idx=${indexTips.toFixed(2)} ` +
    `L(t${+fsL.thumb}i${+fsL.index}m${+fsL.middle}r${+fsL.ring}p${+fsL.pinky}) ` +
    `R(t${+fsR.thumb}i${+fsR.index}m${+fsR.middle}r${+fsR.ring}p${+fsR.pinky})`

  if (palmTouching && fsL.index && fsL.middle && fsL.ring && fsL.pinky &&
      fsR.index && fsR.middle && fsR.ring && fsR.pinky) {
    return { seal: 'clap', confidence: 0.85, debug: dbg }
  }

  if (fsL.index && fsL.middle && !fsL.ring && !fsL.pinky &&
      fsR.index && fsR.middle && !fsR.ring && !fsR.pinky &&
      palmsClose && indexTips < 1.5 && middleTips < 1.5) {
    return { seal: 'ram', confidence: 0.8, debug: dbg }
  }

  if (fsL.index && fsL.middle && !fsL.ring && !fsL.pinky &&
      fsR.index && fsR.middle && !fsR.ring && !fsR.pinky &&
      palmsClose && indexTips < 0.8 && thumbTips < 0.8) {
    return { seal: 'tiger', confidence: 0.75, debug: dbg }
  }

  if (palmTouching && fsL.thumb && fsR.thumb && thumbTips < 0.6 &&
      !fsL.index && !fsR.index) {
    return { seal: 'bird', confidence: 0.7, debug: dbg }
  }

  if (palmTouching && !fsL.index && !fsL.middle && !fsL.ring && !fsL.pinky &&
      !fsR.index && !fsR.middle && !fsR.ring && !fsR.pinky) {
    return { seal: 'snake', confidence: 0.7, debug: dbg }
  }

  if (palmsClose && fsR.thumb && !fsR.index && !fsR.middle &&
      !fsL.index && !fsL.middle && thumbTips > 1.5) {
    return { seal: 'boar', confidence: 0.55, debug: dbg }
  }

  if (palmsClose && pinkyTips < 0.8 && indexTips > 2.0) {
    return { seal: 'monkey', confidence: 0.5, debug: dbg }
  }

  if (palmsClose && fsL.index && fsR.index && fsL.middle && fsR.middle &&
      fsL.ring && fsR.ring && !fsL.thumb && !fsR.thumb) {
    return { seal: 'rat', confidence: 0.45, debug: dbg }
  }

  return { seal: null, confidence: 0, debug: dbg }
}

/**
 * Single-hand classification. These seals have one-hand forms that experienced
 * ninjutsu users perform (Haku / Itachi style). Lower ceiling confidence than
 * two-hand because we're inferring from half the signal.
 */
function classifySingleHand(hand: DetectedHand): ClassificationResult {
  const fs = fingerExtensions(hand.landmarks)
  const dbg =
    `one-hand t${+fs.thumb}i${+fs.index}m${+fs.middle}r${+fs.ring}p${+fs.pinky}`

  // Tiger: index + middle up, ring + pinky curled
  if (fs.index && fs.middle && !fs.ring && !fs.pinky) {
    return { seal: 'tiger', confidence: 0.5, debug: dbg }
  }
  // Ram: all four fingers extended (roughly), thumb tucked
  if (fs.index && fs.middle && fs.ring && fs.pinky && !fs.thumb) {
    return { seal: 'ram', confidence: 0.45, debug: dbg }
  }
  // Bird: thumb + pinky out, middle fingers tucked
  if (fs.thumb && !fs.index && !fs.middle && !fs.ring && fs.pinky) {
    return { seal: 'bird', confidence: 0.4, debug: dbg }
  }
  // Snake / closed fist: all curled, thumb curled
  if (!fs.index && !fs.middle && !fs.ring && !fs.pinky && !fs.thumb) {
    return { seal: 'snake', confidence: 0.35, debug: dbg }
  }
  // Clap-like single-hand: fully spread open palm
  if (fs.thumb && fs.index && fs.middle && fs.ring && fs.pinky) {
    return { seal: 'clap', confidence: 0.4, debug: dbg }
  }
  return { seal: null, confidence: 0, debug: dbg }
}

// ---------------------------------------------------------------------------
// Feature vector for kNN calibration
// ---------------------------------------------------------------------------
/**
 * Project a set of hands into a 126-dim scale/translation-invariant vector.
 * We subtract the wrist from every landmark (translation-invariant), then
 * divide by `handScale` (scale-invariant). Layout: hand0 (21*3) | hand1 (21*3).
 * Missing hand → zeros.
 */
export function featureVector(hands: DetectedHand[]): Float32Array {
  const out = new Float32Array(21 * 3 * 2)
  for (let hi = 0; hi < Math.min(2, hands.length); hi++) {
    const lm = hands[hi].landmarks
    const w = lm[LM.WRIST]
    const s = handScale(lm)
    const base = hi * 63
    for (let i = 0; i < 21; i++) {
      out[base + i * 3 + 0] = (lm[i].x - w.x) / s
      out[base + i * 3 + 1] = (lm[i].y - w.y) / s
      out[base + i * 3 + 2] = (lm[i].z - w.z) / s
    }
  }
  return out
}

export function vecDistance(a: Float32Array, b: Float32Array): number {
  let sum = 0
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i]
    sum += d * d
  }
  return Math.sqrt(sum)
}

export type CalibrationSet = Partial<Record<SealId, number[][]>>

/**
 * kNN over calibration snapshots. Returns the closest seal with a confidence
 * derived from the distance gap between the nearest match and the runner-up.
 * Blending with rule-based:
 *  - rule confidence > 0.7 → trust rules
 *  - otherwise max(rule, kNN)
 */
export function classifyWithKNN(
  hands: DetectedHand[],
  calibration: CalibrationSet,
  k: number = 5,
): ClassificationResult {
  const query = featureVector(hands)
  const scored: { seal: SealId; d: number }[] = []
  for (const sealId of Object.keys(calibration) as SealId[]) {
    const samples = calibration[sealId]
    if (!samples) continue
    for (const s of samples) {
      scored.push({ seal: sealId, d: vecDistance(query, Float32Array.from(s)) })
    }
  }
  if (scored.length === 0) return { seal: null, confidence: 0 }
  scored.sort((a, b) => a.d - b.d)

  // Vote among k nearest
  const tally = new Map<SealId, number>()
  const topK = scored.slice(0, Math.min(k, scored.length))
  for (const s of topK) tally.set(s.seal, (tally.get(s.seal) ?? 0) + 1)
  let bestSeal: SealId | null = null
  let bestVotes = 0
  for (const [seal, votes] of tally) {
    if (votes > bestVotes) { bestSeal = seal; bestVotes = votes }
  }
  if (!bestSeal) return { seal: null, confidence: 0 }

  // Confidence: ratio of best-match votes to k, scaled by distance quality.
  // A tight nearest neighbor with unanimous k agreement should hit ~0.85.
  const voteRatio = bestVotes / topK.length
  const nearest = topK[0].d
  const distScore = Math.exp(-nearest * 2) // 0..1, shrinks quickly with distance
  return { seal: bestSeal, confidence: Math.min(0.9, voteRatio * distScore + 0.15) }
}

export function classifyBlended(
  hands: DetectedHand[],
  calibration: CalibrationSet | null,
): ClassificationResult {
  hands = gateHands(hands)
  const rule = classifySeal(hands)
  if (!calibration || Object.keys(calibration).length === 0) return rule
  if (rule.confidence >= 0.7) return rule
  const knn = classifyWithKNN(hands, calibration)
  return knn.confidence > rule.confidence ? knn : rule
}

// ---------------------------------------------------------------------------
// Temporal smoothing (P1.2)
// ---------------------------------------------------------------------------
/**
 * Mode-over-sliding-window classifier wrapper. Kills per-frame flicker by
 * only emitting a seal that's been the majority across the last N frames.
 */
export class ClassificationSmoother {
  private readonly windowSize: number
  private readonly window: ClassificationResult[] = []

  constructor(windowSize: number = 5) {
    this.windowSize = windowSize
  }

  push(c: ClassificationResult): ClassificationResult {
    this.window.push(c)
    if (this.window.length > this.windowSize) this.window.shift()

    // Count weighted by confidence; ignore nulls
    const tally = new Map<SealId, number>()
    for (const w of this.window) {
      if (w.seal === null) continue
      tally.set(w.seal, (tally.get(w.seal) ?? 0) + w.confidence)
    }
    if (tally.size === 0) return { seal: null, confidence: 0 }

    let bestSeal: SealId | null = null
    let bestScore = 0
    for (const [seal, score] of tally) {
      if (score > bestScore) { bestSeal = seal; bestScore = score }
    }

    // Average confidence for the winning seal across frames where it won
    const winningFrames = this.window.filter(w => w.seal === bestSeal)
    const avgConf = winningFrames.length > 0
      ? winningFrames.reduce((s, w) => s + w.confidence, 0) / winningFrames.length
      : 0

    // Require at least half of the window to agree; otherwise say unknown
    if (winningFrames.length < Math.ceil(this.window.length / 2)) {
      return { seal: null, confidence: 0 }
    }

    return { seal: bestSeal, confidence: avgConf }
  }

  reset() { this.window.length = 0 }
}

// ---------------------------------------------------------------------------
// Jutsu sequence matcher
// ---------------------------------------------------------------------------
export class JutsuMatcher {
  private readonly sequence: SealId[] = []
  private lastSeal: SealId | null = null
  private sameSealSince = 0
  private readonly holdMs = 350

  push(classification: ClassificationResult, nowMs: number) {
    const seal = classification.confidence >= 0.55 ? classification.seal : null
    if (seal === null) {
      this.lastSeal = null
      this.sameSealSince = 0
      return
    }
    if (seal !== this.lastSeal) {
      this.lastSeal = seal
      this.sameSealSince = nowMs
      return
    }
    if (nowMs - this.sameSealSince >= this.holdMs) {
      const lastInSeq = this.sequence[this.sequence.length - 1]
      if (lastInSeq !== seal) {
        this.sequence.push(seal)
        if (this.sequence.length > 8) this.sequence.shift()
      }
      this.sameSealSince = nowMs + 10_000
    }
  }

  reset() {
    this.sequence.length = 0
    this.lastSeal = null
    this.sameSealSince = 0
  }

  get current(): readonly SealId[] { return this.sequence }

  matchedJutsu(): Jutsu | null {
    for (const j of JUTSUS) {
      const n = j.sequence.length
      if (this.sequence.length < n) continue
      const tail = this.sequence.slice(-n)
      if (tail.every((s, i) => s === j.sequence[i])) return j
    }
    return null
  }
}
