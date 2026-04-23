import type { HybridObject } from 'react-native-nitro-modules'
import type { Frame } from 'react-native-vision-camera'

/**
 * A single hand landmark in normalized image coordinates.
 * x, y ∈ [0, 1] relative to the frame width/height.
 * z is depth relative to the wrist (negative = closer to camera).
 */
export interface HandLandmark {
  x: number
  y: number
  z: number
}

/**
 * Which hand MediaPipe thinks it saw. Extracted to a named type alias
 * because Nitrogen doesn't codegen inline unions.
 */
export type Handedness = 'Left' | 'Right'

/**
 * One detected hand with 21 landmarks (MediaPipe topology) + handedness.
 */
export interface DetectedHand {
  handedness: Handedness
  score: number
  landmarks: HandLandmark[] // always length 21
}

/**
 * Output of a single detect() call on one frame.
 * frameWidth/Height are returned so the JS side can correctly map
 * normalized landmarks to the preview coordinate space.
 */
export interface DetectionResult {
  hands: DetectedHand[]
  frameWidth: number
  frameHeight: number
  // Monotonic ms timestamp from the native side — useful for debugging FPS.
  timestampMs: number
}

export interface HandSignsPlugin
  extends HybridObject<{ ios: 'swift'; android: 'kotlin' }> {
  /**
   * True once the MediaPipe landmarker has been built successfully.
   * Goes back to false if `configure()` rebuilds and fails.
   */
  readonly isReady: boolean

  /**
   * Last fatal error from landmarker construction, or empty string if none.
   * Useful to surface "model file missing" to the UI instead of crashing the
   * Nitro module at instantiation time.
   */
  readonly lastError: string

  /**
   * Configure the detector. Must be called once before the first `detect()`.
   * Safe to call again to change parameters — the detector is rebuilt.
   *
   * @param numHands 1 or 2. Jutsu seals are two-handed, so default to 2.
   * @param minConfidence 0..1. Higher = fewer false positives, more misses.
   */
  configure(numHands: number, minConfidence: number): void

  /**
   * Run hand landmark detection on the given Frame.
   * Synchronous from JS's perspective (via JSI/Nitro), runs on the
   * frame processor thread in livestream mode.
   */
  detect(frame: Frame): DetectionResult
}
