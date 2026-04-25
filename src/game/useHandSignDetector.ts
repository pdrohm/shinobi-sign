import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useFrameOutput } from 'react-native-vision-camera'
import { runOnJS } from 'react-native-worklets'
import { HandSigns, type DetectionResult } from 'react-native-hand-signs'
import {
  classifyBlended,
  ClassificationSmoother,
  JutsuMatcher,
  JUTSUS,
  type CalibrationSet,
  type ClassificationResult,
  type Jutsu,
  type SealId,
} from './jutsus'
import { SealClassifier, type ModelWeights, type MlpResult } from './classifier'
import { SoftmaxSmoother } from './smoother'
import { UserKnn } from './personalization'
import { applyConfusionVetoes } from './confusionSanity'
// Weights are bundled as JSON. The checked-in file is a stub that always
// predicts "none" — replace it by running `ml/train.py` after capturing data.
// eslint-disable-next-line @typescript-eslint/no-require-imports
const MODEL_WEIGHTS: ModelWeights = require('./weights/model.json')
import {
  addUnlocked,
  CHAKRA_REGEN_PER_MS,
  loadCalibration,
  loadChakra,
  loadCooldowns,
  loadUnlocked,
  saveChakra,
  saveCooldowns,
  type ChakraState,
} from './storage'

export interface HandSignDetectorState {
  latest: DetectionResult | null
  classification: ClassificationResult
  /** Populated when the MLP path is enabled — top-3 for debug overlays. */
  top3: MlpResult['top3']
  sequence: readonly SealId[]
  activeJutsu: Jutsu | null
  progress: { jutsu: Jutsu; matched: number } | null
  resetSequence: () => void
  isReady: boolean
  readyError: string | null
  chakra: number
  cooldowns: Record<string, number>
  unlocked: Set<string>
  /** Monotonic counter bumped each time a jutsu fires — for overlay effects. */
  fireSignal: number
}

const ABANDON_RESET_MS = 2000
const MAX_CHAKRA = 100

export interface UseHandSignDetectorOptions {
  /**
   * Route classification through the trained MLP instead of the rule-based
   * path. Defaults to false so shipping builds keep the proven rule path
   * until `ml/train.py` has produced real weights (the bundled stub always
   * returns "none").
   */
  useMLP?: boolean
}

export function useHandSignDetector(opts: UseHandSignDetectorOptions = {}) {
  const useMLP = opts.useMLP ?? false
  const [latest, setLatest] = useState<DetectionResult | null>(null)
  const [classification, setClassification] = useState<ClassificationResult>({
    seal: null,
    confidence: 0,
  })
  const [sequence, setSequence] = useState<readonly SealId[]>([])
  const [activeJutsu, setActiveJutsu] = useState<Jutsu | null>(null)
  const [isReady, setIsReady] = useState<boolean>(HandSigns.isReady)
  const [readyError, setReadyError] = useState<string | null>(
    HandSigns.lastError && HandSigns.lastError.length > 0 ? HandSigns.lastError : null,
  )
  const [calibration, setCalibration] = useState<CalibrationSet | null>(null)
  const [chakra, setChakra] = useState<number>(MAX_CHAKRA)
  const [cooldowns, setCooldowns] = useState<Record<string, number>>({})
  const [unlocked, setUnlocked] = useState<Set<string>>(new Set())
  const [fireSignal, setFireSignal] = useState(0)

  const matcherRef = useRef<JutsuMatcher>(new JutsuMatcher())
  const smootherRef = useRef<ClassificationSmoother>(new ClassificationSmoother(5))
  const lastHandSeenAtRef = useRef<number | null>(null)
  const chakraRef = useRef<ChakraState>({ pool: MAX_CHAKRA, lastUpdatedMs: Date.now() })
  const cooldownsRef = useRef<Record<string, number>>({})
  const [top3, setTop3] = useState<MlpResult['top3']>([])

  // Build the MLP + softmax smoother once, only if the flag is on.
  // Kept in refs so feature-flag flips during development are cheap.
  const mlpRef = useRef<SealClassifier | null>(null)
  const mlpSmootherRef = useRef<SoftmaxSmoother | null>(null)
  // Per-user kNN correction layered on top of the MLP (Phase 7). Populated
  // from AsyncStorage on mount; empty until the user captures samples.
  const userKnnRef = useRef<UserKnn>(new UserKnn())
  useEffect(() => {
    if (!useMLP) {
      mlpRef.current = null
      mlpSmootherRef.current = null
      return
    }
    try {
      const clf = new SealClassifier(MODEL_WEIGHTS)
      mlpRef.current = clf
      mlpSmootherRef.current = new SoftmaxSmoother(clf.labels, clf.noneIndex)
    } catch (e) {
      console.warn('[mlp] disabled — weights failed to load:', e)
      mlpRef.current = null
      mlpSmootherRef.current = null
    }
    userKnnRef.current.load().catch(() => {})
  }, [useMLP])

  const [diag, setDiag] = useState<{ frames: number; hands: number; w: number; h: number; error: string | null; orientation: string; mirrored: boolean; samples: string; handsInfo: string }>({
    frames: 0, hands: 0, w: 0, h: 0, error: null, orientation: '?', mirrored: false, samples: '', handsInfo: '',
  })
  const frameCounterRef = useRef(0)
  const lastDiagLogRef = useRef(0)
  const __diagFrame = useCallback(
    (hands: number, w: number, h: number, orientation: string, mirrored: boolean, samples: string, handsInfo: string) => {
      frameCounterRef.current++
      const now = Date.now()
      if (now - lastDiagLogRef.current > 500) {
        lastDiagLogRef.current = now
        setDiag(d => ({ ...d, frames: frameCounterRef.current, hands, w, h, error: null, orientation, mirrored, samples, handsInfo }))
        console.log(
          `[detect] f=${frameCounterRef.current} hands=${hands} ${w}x${h} ori=${orientation} mir=${mirrored} ${handsInfo} pts=${samples}`,
        )
      }
    },
    [],
  )
  const __diagError = useCallback((msg: string) => {
    const now = Date.now()
    if (now - lastDiagLogRef.current > 500) {
      lastDiagLogRef.current = now
      setDiag(d => ({ ...d, error: msg }))
      console.warn('[detect] error:', msg)
    }
  }, [])

  // Configure native detector + load persisted state
  useEffect(() => {
    try {
      HandSigns.configure(2, 0.5)
      setIsReady(HandSigns.isReady)
      setReadyError(
        HandSigns.lastError && HandSigns.lastError.length > 0 ? HandSigns.lastError : null,
      )
    } catch (e) {
      setIsReady(false)
      setReadyError(e instanceof Error ? e.message : String(e))
    }

    let cancelled = false
    ;(async () => {
      const [cal, ch, cds, un] = await Promise.all([
        loadCalibration(),
        loadChakra(),
        loadCooldowns(),
        loadUnlocked(),
      ])
      if (cancelled) return
      setCalibration(cal)
      chakraRef.current = ch
      setChakra(ch.pool)
      cooldownsRef.current = cds
      setCooldowns({ ...cds })
      setUnlocked(un)
    })()
    return () => { cancelled = true }
  }, [])

  // Chakra regen + cooldown tick. 250ms cadence is smooth enough for the UI
  // and cheap — we're only setting state when values actually change.
  useEffect(() => {
    const id = setInterval(() => {
      const now = Date.now()
      const elapsed = now - chakraRef.current.lastUpdatedMs
      const regen = elapsed * CHAKRA_REGEN_PER_MS
      const nextPool = Math.min(MAX_CHAKRA, chakraRef.current.pool + regen)
      if (Math.abs(nextPool - chakraRef.current.pool) >= 0.5) {
        chakraRef.current = { pool: nextPool, lastUpdatedMs: now }
        setChakra(nextPool)
      } else {
        chakraRef.current.lastUpdatedMs = now
      }

      // Cooldowns: drop any entries that have expired
      let changed = false
      const next: Record<string, number> = {}
      for (const [id, expiresAt] of Object.entries(cooldownsRef.current)) {
        if (expiresAt > now) next[id] = expiresAt
        else changed = true
      }
      if (changed) {
        cooldownsRef.current = next
        setCooldowns({ ...next })
        saveCooldowns(next).catch(() => {})
      }
    }, 250)
    return () => clearInterval(id)
  }, [])

  const spendChakra = useCallback((cost: number) => {
    const next = Math.max(0, chakraRef.current.pool - cost)
    chakraRef.current = { pool: next, lastUpdatedMs: Date.now() }
    setChakra(next)
    saveChakra(chakraRef.current).catch(() => {})
  }, [])

  const startCooldown = useCallback((jutsuId: string, ms: number) => {
    const expiresAt = Date.now() + ms
    cooldownsRef.current = { ...cooldownsRef.current, [jutsuId]: expiresAt }
    setCooldowns({ ...cooldownsRef.current })
    saveCooldowns(cooldownsRef.current).catch(() => {})
  }, [])

  const canFire = useCallback((jutsu: Jutsu, now: number): boolean => {
    if (chakraRef.current.pool < jutsu.chakraCost) return false
    const cd = cooldownsRef.current[jutsu.id]
    if (cd && cd > now) return false
    return true
  }, [])

  const onDetection = useCallback(
    (result: DetectionResult, raw: ClassificationResult, nowMs: number) => {
      setLatest(result)

      let smooth: ClassificationResult
      const mlp = mlpRef.current
      const mlpSmoother = mlpSmootherRef.current
      if (mlp && mlpSmoother) {
        // MLP path: 106-dim features → tiny network → temperature-scaled
        // softmax → per-user kNN correction → confusion-pair veto →
        // EMA + N-of-M vote. Rules are untouched (dev toggle).
        const rawPred = mlp.predict(result.hands)
        const personalized = userKnnRef.current.personalize(rawPred, result.hands)
        const pred = applyConfusionVetoes(personalized, result.hands)
        setTop3(pred.top3)
        const smoothed = mlpSmoother.push(pred.softmax)
        smooth = {
          seal: smoothed.label === 'none' ? null : (smoothed.label as SealId | null),
          confidence: smoothed.confidence,
          debug: `mlp p=${pred.confidence.toFixed(2)}`,
        }
      } else {
        // Legacy path: rules + calibration kNN + mode-over-window. Kept
        // intact until MLP weights are validated against the acceptance
        // gate in plan.md §5.5.
        const blended = calibration
          ? classifyBlended(result.hands, calibration)
          : raw
        smooth = smootherRef.current.push(blended)
      }
      setClassification(smooth)

      if (result.hands.length > 0) {
        lastHandSeenAtRef.current = nowMs
      } else if (lastHandSeenAtRef.current !== null) {
        const idleMs = nowMs - lastHandSeenAtRef.current
        if (idleMs >= ABANDON_RESET_MS && matcherRef.current.current.length > 0) {
          matcherRef.current.reset()
          smootherRef.current.reset()
          setSequence([])
          lastHandSeenAtRef.current = null
        }
      }

      matcherRef.current.push(smooth, nowMs)
      const seq = [...matcherRef.current.current]
      setSequence(seq)

      const matched = matcherRef.current.matchedJutsu()
      if (matched && canFire(matched, Date.now())) {
        setActiveJutsu(matched)
        setFireSignal(s => s + 1)
        spendChakra(matched.chakraCost)
        startCooldown(matched.id, matched.cooldownMs)
        addUnlocked(matched.id).then(next => setUnlocked(next)).catch(() => {})
        setTimeout(() => {
          matcherRef.current.reset()
          smootherRef.current.reset()
          setSequence([])
          setActiveJutsu(null)
        }, 2500)
      }
    },
    [calibration, canFire, spendChakra, startCooldown],
  )

  const frameOutput = useFrameOutput({
    // `rgb` is zero-copy BGRA on iOS and RGBA_8888 on Android — both accepted
    // by MediaPipe directly without additional conversion.
    pixelFormat: 'rgb',
    dropFramesWhileBusy: true,
    // Let VisionCamera physically rotate the buffer to upright before it hits
    // the native detector. This removes a coordinate-space ambiguity: MediaPipe
    // iOS does not reliably return landmarks in post-rotation space when given
    // only an `MPImage.orientation` flag, so we instead force the input to be
    // upright and feed it with `.up`. Trade-off: a small per-frame GPU rotation
    // cost in exchange for deterministic landmark coords.
    enablePhysicalBufferRotation: true,
    onFrame(frame) {
      'worklet'
      try {
        const result = HandSigns.detect(frame)
        const ts = result.timestampMs
        runOnJS(onDetection)(result, { seal: null, confidence: 0 }, ts)
        const samples = formatDebugSamples(result)
        const handsInfo = formatHandsInfo(result)
        runOnJS(__diagFrame)(
          result.hands.length,
          result.frameWidth,
          result.frameHeight,
          String(frame.orientation),
          frame.isMirrored,
          samples,
          handsInfo,
        )
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e)
        runOnJS(__diagError)(msg)
      } finally {
        // Required — VisionCamera v5 ref-counts frame buffers. Skipping this
        // stalls the pipeline after ~N frames.
        frame.dispose()
      }
    },
  })

  const progress = useMemo(() => {
    if (activeJutsu) return null
    if (sequence.length === 0) return null
    let best: { jutsu: Jutsu; matched: number } | null = null
    for (const j of JUTSUS) {
      for (let startLen = Math.min(sequence.length, j.sequence.length); startLen > 0; startLen--) {
        const tail = sequence.slice(-startLen)
        const head = j.sequence.slice(0, startLen)
        if (tail.every((s, i) => s === head[i])) {
          if (!best || startLen > best.matched) {
            best = { jutsu: j, matched: startLen }
          }
          break
        }
      }
    }
    return best
  }, [sequence, activeJutsu])

  const refreshCalibration = useCallback(async () => {
    const cal = await loadCalibration()
    setCalibration(cal)
  }, [])

  return {
    frameOutput,
    refreshCalibration,
    diag,
    state: {
      latest,
      classification,
      top3,
      sequence,
      activeJutsu,
      progress,
      isReady,
      readyError,
      chakra,
      cooldowns,
      unlocked,
      fireSignal,
      resetSequence: () => {
        matcherRef.current.reset()
        smootherRef.current.reset()
        mlpSmootherRef.current?.reset()
        setSequence([])
        setActiveJutsu(null)
      },
    } as HandSignDetectorState,
  }
}

function formatDebugSamples(result: DetectionResult): string {
  'worklet'
  const hand = result.hands[0]
  if (!hand) return '-'
  return [0, 4, 8, 12, 20]
    .map(index => {
      const point = hand.landmarks[index]
      return point ? `${index}:${point.x.toFixed(2)},${point.y.toFixed(2)}` : `${index}:-`
    })
    .join(' ')
}

/**
 * Per-hand handedness + score, rendered as e.g. `R:0.93 L:0.88`.
 * Used to verify mirror/handedness wiring before trusting the classifier.
 */
function formatHandsInfo(result: DetectionResult): string {
  'worklet'
  if (result.hands.length === 0) return 'no-hands'
  return result.hands
    .map(h => `${h.handedness[0]}:${h.score.toFixed(2)}`)
    .join(' ')
}
