import { useCallback, useEffect, useRef, useState } from 'react'
import { useFrameOutput } from 'react-native-vision-camera'
import { runOnJS } from 'react-native-worklets'
import { HandSigns, type DetectionResult } from 'react-native-hand-signs'

/**
 * Lightweight metrics surfaced to the UI for debug / performance tuning.
 * Updated at most once every `METRICS_THROTTLE_MS` to avoid re-rendering the
 * HUD at 30 fps.
 */
export interface DetectionMetrics {
  /** Number of frames the FP worklet has processed since mount. */
  framesProcessed: number
  /** Exponential moving average of effective inference FPS. */
  fps: number
  /** Most recent detect() end-to-end wall time in ms. */
  inferenceMs: number
  /** Frames the camera pipeline dropped (usually because FP ran long). */
  droppedFrames: number
  /** Most recent error message, or null. */
  error: string | null
}

export interface UseHandDetectorOptions {
  /** Max hands to track. Default 2 (jutsu seals are two-handed). */
  numHands?: 1 | 2
  /** Min detection/tracking confidence. 0–1. Default 0.5. */
  minConfidence?: number
  /** Called on JS thread for every frame that finished inference. */
  onDetection?: (result: DetectionResult) => void
}

const METRICS_THROTTLE_MS = 300

/**
 * Owns the VisionCamera v5 frame-output pipeline for hand detection.
 * Returns a `frameOutput` to attach to `<Camera outputs={[frameOutput]} />`,
 * the latest detection result, and performance metrics.
 *
 * Separation of concerns:
 *   - This hook does detection only. No game/classification logic.
 *   - Game logic composes on top via `onDetection` or by reading `latest`.
 */
export function useHandDetector(options: UseHandDetectorOptions = {}) {
  const { numHands = 2, minConfidence = 0.5, onDetection } = options

  const [latest, setLatest] = useState<DetectionResult | null>(null)
  const [isReady, setIsReady] = useState<boolean>(HandSigns.isReady)
  const [readyError, setReadyError] = useState<string | null>(
    HandSigns.lastError && HandSigns.lastError.length > 0 ? HandSigns.lastError : null,
  )
  const [metrics, setMetrics] = useState<DetectionMetrics>({
    framesProcessed: 0,
    fps: 0,
    inferenceMs: 0,
    droppedFrames: 0,
    error: null,
  })

  const framesRef = useRef(0)
  const droppedRef = useRef(0)
  const fpsEmaRef = useRef(0)
  const lastFrameMsRef = useRef(0)
  const lastInferenceMsRef = useRef(0)
  const lastMetricsFlushRef = useRef(0)
  const onDetectionRef = useRef(onDetection)
  onDetectionRef.current = onDetection

  // Apply configuration. Safe to call on every options change — the native
  // side no-ops if parameters are unchanged.
  useEffect(() => {
    try {
      HandSigns.configure(numHands, minConfidence)
      setIsReady(HandSigns.isReady)
      setReadyError(
        HandSigns.lastError && HandSigns.lastError.length > 0 ? HandSigns.lastError : null,
      )
    } catch (e) {
      setIsReady(false)
      setReadyError(e instanceof Error ? e.message : String(e))
    }
  }, [numHands, minConfidence])

  const onFrameResult = useCallback(
    (result: DetectionResult, inferenceMs: number, nowMs: number) => {
      setLatest(result)
      onDetectionRef.current?.(result)

      // Track metrics; flush at most every METRICS_THROTTLE_MS.
      framesRef.current += 1
      lastInferenceMsRef.current = inferenceMs
      if (lastFrameMsRef.current > 0) {
        const delta = nowMs - lastFrameMsRef.current
        if (delta > 0 && delta < 500) {
          const instFps = 1000 / delta
          fpsEmaRef.current =
            fpsEmaRef.current === 0
              ? instFps
              : fpsEmaRef.current * 0.85 + instFps * 0.15
        }
      }
      lastFrameMsRef.current = nowMs

      if (nowMs - lastMetricsFlushRef.current > METRICS_THROTTLE_MS) {
        lastMetricsFlushRef.current = nowMs
        setMetrics(prev => ({
          ...prev,
          framesProcessed: framesRef.current,
          fps: fpsEmaRef.current,
          inferenceMs: lastInferenceMsRef.current,
          droppedFrames: droppedRef.current,
          error: null,
        }))
      }
    },
    [],
  )

  const onFrameError = useCallback((msg: string) => {
    const now = Date.now()
    if (now - lastMetricsFlushRef.current > METRICS_THROTTLE_MS) {
      lastMetricsFlushRef.current = now
      setMetrics(prev => ({ ...prev, error: msg }))
    }
  }, [])

  const onDroppedJS = useCallback((_reason: string) => {
    droppedRef.current += 1
  }, [])

  const frameOutput = useFrameOutput({
    // `rgb` resolves to a zero-copy BGRA CMSampleBuffer on iOS (which MPImage
    // accepts directly) and an RGBA_8888 single-plane buffer on Android
    // (which we feed straight to ByteBufferImageBuilder). YUV would force
    // MediaPipe to convert internally on both platforms.
    pixelFormat: 'rgb',
    // Drop instead of stall if the FP worklet runs long. Landmark tracking
    // on stale frames is worse than no tracking — the skeleton would lag
    // visibly behind the preview.
    dropFramesWhileBusy: true,
    // Physically rotate to upright at the VisionCamera level. MediaPipe iOS
    // does not reliably honor `MPImage.orientation` for landmark coord spaces,
    // so we remove the ambiguity by feeding an already-upright buffer. The
    // extra GPU rotation is cheap enough and buys us a deterministic pipeline
    // (frame.orientation === 'up' and frame.isMirrored === false).
    enablePhysicalBufferRotation: true,
    onFrame(frame) {
      'worklet'
      const t0 = performance.now()
      try {
        const result = HandSigns.detect(frame)
        const t1 = performance.now()
        runOnJS(onFrameResult)(result, t1 - t0, t1)
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e)
        runOnJS(onFrameError)(msg)
      } finally {
        // MUST run — otherwise the camera pipeline stalls after a handful
        // of frames. VisionCamera v5 uses ref-counted frame buffers.
        frame.dispose()
      }
    },
    onFrameDropped(reason) {
      runOnJS(onDroppedJS)(String(reason))
    },
  })

  return {
    frameOutput,
    latest,
    isReady,
    readyError,
    metrics,
  }
}
