import { NitroModules } from 'react-native-nitro-modules'
import type {
  HandSignsPlugin,
  DetectionResult,
  DetectedHand,
  HandLandmark,
  Handedness,
} from './HandSignsPlugin.nitro'

export type {
  HandSignsPlugin,
  DetectionResult,
  DetectedHand,
  HandLandmark,
  Handedness,
}

/**
 * Singleton native plugin instance. Instantiation is cheap (creates the
 * Swift/Kotlin object) but the underlying MediaPipe landmarker is built
 * lazily on first configure()/detect() — don't pay that cost at import.
 */
export const HandSigns =
  NitroModules.createHybridObject<HandSignsPlugin>('HandSignsPlugin')

/**
 * MediaPipe hand-landmark topology (21 points).
 * Index → anatomical joint.
 */
export const HAND_LANDMARKS = {
  WRIST: 0,
  THUMB_CMC: 1, THUMB_MCP: 2, THUMB_IP: 3, THUMB_TIP: 4,
  INDEX_MCP: 5, INDEX_PIP: 6, INDEX_DIP: 7, INDEX_TIP: 8,
  MIDDLE_MCP: 9, MIDDLE_PIP: 10, MIDDLE_DIP: 11, MIDDLE_TIP: 12,
  RING_MCP: 13, RING_PIP: 14, RING_DIP: 15, RING_TIP: 16,
  PINKY_MCP: 17, PINKY_PIP: 18, PINKY_DIP: 19, PINKY_TIP: 20,
} as const

/**
 * Edges connecting the 21 landmarks into the MediaPipe hand skeleton.
 * Used by the Skia overlay.
 */
export const HAND_CONNECTIONS: readonly (readonly [number, number])[] = [
  // Thumb
  [0, 1], [1, 2], [2, 3], [3, 4],
  // Index
  [0, 5], [5, 6], [6, 7], [7, 8],
  // Middle
  [5, 9], [9, 10], [10, 11], [11, 12],
  // Ring
  [9, 13], [13, 14], [14, 15], [15, 16],
  // Pinky
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
] as const
