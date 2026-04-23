import { useEffect, useMemo, useRef } from 'react'
import { StyleSheet, useWindowDimensions } from 'react-native'
import {
  Canvas,
  Circle,
  Group,
  Line,
  Rect,
  Text as SkText,
  matchFont,
  vec,
} from '@shopify/react-native-skia'
import {
  HAND_CONNECTIONS,
  HAND_LANDMARKS,
  type DetectionResult,
  type HandLandmark,
} from 'react-native-hand-signs'

/**
 * Debug-only override for how landmarks from the native plugin are interpreted
 * before projection.
 *
 * The production pipeline assumes the native plugin already returned upright
 * normalized landmarks and upright frame dimensions. These legacy source-space
 * overrides exist only to debug a broken native orientation mapping.
 */
export type LandmarkSpace =
  | 'upright'
  | 'sensor-landscape-right'
  | 'sensor-landscape-left'
  | 'sensor-upside-down'

export interface ProjectionDebugInfo {
  transformOrder: string
  raw: Array<{ index: number; x: number; y: number }>
  rotated: Array<{ index: number; x: number; y: number }>
  mirrored: Array<{ index: number; x: number; y: number }>
  canvas: Array<{ index: number; x: number; y: number }>
}

export interface HandLandmarkOverlayProps {
  detection: DetectionResult | null
  /** Camera position driving the preview. VisionCamera mirrors front preview by default. */
  cameraPosition: 'front' | 'back'
  /**
   * Debug-only source-space override. Leave at `'upright'` in production.
   * If you need a non-upright value to make the overlay look correct, the
   * native orientation mapping is wrong.
   */
  landmarkSpace?: LandmarkSpace
  /**
   * Force-override horizontal mirroring before projection.
   * Default behaviour mirrors exactly once for front-camera preview because
   * the preview the user sees is mirrored while the native detector contract
   * returns upright ML-space landmarks.
   */
  mirror?: boolean
  /** Extra fitting flexibility, matches VisionCamera's `resizeMode`. */
  resizeMode?: 'cover' | 'contain'
  /** Colors. */
  pointColor?: string
  connectionColor?: string
  pointRadius?: number
  pointRadiusTip?: number
  strokeWidth?: number
  /**
   * When true, draws the fit rect, numbered landmarks, and a wrist→middle
   * orientation arrow. Use this to diagnose coordinate-space mismatches.
   */
  debug?: boolean
  /** Optional callback used by the tracker screen to surface transform diagnostics. */
  onDebugReport?: (info: ProjectionDebugInfo | null) => void
}

/**
 * Renders MediaPipe hand landmarks over the camera preview using Skia.
 *
 * Transform pipeline (top-down, single source of truth):
 *   1. Native landmark: (lm.x, lm.y) ∈ [0,1]² in upright ML image space.
 *   2. Optional debug-only legacy rotation: `landmarkSpace`.
 *   3. Preview mirror: flip X exactly once when rendering a mirrored preview.
 *   4. Cover/contain fit: scale the upright (frameW × frameH) rect into the
 *      canvas (screenW × screenH), preserving aspect ratio.
 *   5. Draw: Skia Circle/Line on the fitted canvas.
 *
 * Assumes the Canvas occupies the full window — use `StyleSheet.absoluteFill`
 * on the Camera and this overlay, with a `flex:1` parent.
 */
export function HandLandmarkOverlay({
  detection,
  cameraPosition,
  landmarkSpace = 'upright',
  mirror,
  resizeMode = 'cover',
  pointColor = '#ef4444',
  connectionColor = '#22c55e',
  pointRadius = 4,
  pointRadiusTip = 6,
  strokeWidth = 3,
  debug = false,
  onDebugReport,
}: HandLandmarkOverlayProps) {
  const { width: screenW, height: screenH } = useWindowDimensions()

  const mirrorX = mirror ?? cameraPosition === 'front'

  const projection = useMemo(() => {
    if (!detection || detection.hands.length === 0) return null
    return projectHands({
      detection,
      screenW,
      screenH,
      mirrorX,
      resizeMode,
      landmarkSpace,
    })
  }, [detection, screenW, screenH, mirrorX, resizeMode, landmarkSpace])
  const lastDebugLogRef = useRef(0)

  useEffect(() => {
    onDebugReport?.(projection?.debug ?? null)
  }, [onDebugReport, projection])

  useEffect(() => {
    if (!debug || !projection?.debug) return
    const now = Date.now()
    if (now - lastDebugLogRef.current < 400) return
    lastDebugLogRef.current = now
    console.log(`[overlay] order=${projection.debug.transformOrder}`)
    console.log(`[overlay] raw=${formatDebugPoints(projection.debug.raw)}`)
    console.log(`[overlay] rotated=${formatDebugPoints(projection.debug.rotated)}`)
    console.log(`[overlay] mirrored=${formatDebugPoints(projection.debug.mirrored)}`)
    console.log(`[overlay] canvas=${formatDebugPoints(projection.debug.canvas)}`)
    console.log(
      `[overlay] fit=${projection.fit.scaledW.toFixed(1)}x${projection.fit.scaledH.toFixed(1)}@(${projection.fit.offsetX.toFixed(1)},${projection.fit.offsetY.toFixed(1)})`,
    )
  }, [debug, projection])

  if (!projection && !debug) return null

  return (
    <Canvas style={StyleSheet.absoluteFill} pointerEvents="none">
      {debug && projection && (
        <DebugFitRect
          x={projection.fit.offsetX}
          y={projection.fit.offsetY}
          w={projection.fit.scaledW}
          h={projection.fit.scaledH}
        />
      )}

      {projection?.hands.map((hand, hi) => (
        <Group key={hi}>
          {HAND_CONNECTIONS.map(([a, b], i) => {
            const pa = hand[a]
            const pb = hand[b]
            return (
              <Line
                key={i}
                p1={vec(pa.x, pa.y)}
                p2={vec(pb.x, pb.y)}
                color={connectionColor}
                strokeWidth={strokeWidth}
              />
            )
          })}
          {hand.map((p, i) => (
            <Circle
              key={i}
              c={vec(p.x, p.y)}
              r={isFingerTip(i) ? pointRadiusTip : pointRadius}
              color={pointColor}
            />
          ))}
          {debug && <DebugLandmarkNumbers hand={hand} />}
          {debug && <DebugOrientationArrow hand={hand} />}
        </Group>
      ))}
    </Canvas>
  )
}

// ----- constants & helpers ---------------------------------------------------

const FINGER_TIPS: ReadonlySet<number> = new Set([
  HAND_LANDMARKS.THUMB_TIP,
  HAND_LANDMARKS.INDEX_TIP,
  HAND_LANDMARKS.MIDDLE_TIP,
  HAND_LANDMARKS.RING_TIP,
  HAND_LANDMARKS.PINKY_TIP,
])

function isFingerTip(i: number): boolean {
  return FINGER_TIPS.has(i)
}

// Cheap font for debug labels. matchFont falls back silently if unavailable.
const DEBUG_FONT = matchFont({
  fontFamily: 'System',
  fontSize: 10,
  fontStyle: 'normal',
  fontWeight: '600',
})

// ----- debug overlay components ---------------------------------------------

function DebugFitRect({ x, y, w, h }: { x: number; y: number; w: number; h: number }) {
  return (
    <Rect
      x={x}
      y={y}
      width={w}
      height={h}
      color="#facc15"
      style="stroke"
      strokeWidth={1}
    />
  )
}

function DebugLandmarkNumbers({ hand }: { hand: { x: number; y: number }[] }) {
  return (
    <Group>
      {hand.map((p, i) => (
        <SkText
          key={i}
          x={p.x + 6}
          y={p.y - 6}
          text={String(i)}
          font={DEBUG_FONT}
          color="#fef3c7"
        />
      ))}
    </Group>
  )
}

/**
 * Draws a yellow line from WRIST (0) to MIDDLE_MCP (9). This is the "palm
 * up-vector" of a hand. If you hold your hand vertically palm-toward-camera
 * and this arrow does NOT point upward on screen, the landmarks are in the
 * wrong coordinate space — fix `landmarkSpace` on the overlay.
 */
function DebugOrientationArrow({ hand }: { hand: { x: number; y: number }[] }) {
  const wrist = hand[HAND_LANDMARKS.WRIST]
  const mcp = hand[HAND_LANDMARKS.MIDDLE_MCP]
  if (!wrist || !mcp) return null
  return (
    <Group>
      <Line
        p1={vec(wrist.x, wrist.y)}
        p2={vec(mcp.x, mcp.y)}
        color="#fde047"
        strokeWidth={2}
      />
      <Circle c={vec(mcp.x, mcp.y)} r={5} color="#fde047" />
    </Group>
  )
}

// ----- projection math ------------------------------------------------------

export interface ProjectionResult {
  hands: { x: number; y: number }[][]
  fit: {
    scale: number
    scaledW: number
    scaledH: number
    offsetX: number
    offsetY: number
  }
  debug: ProjectionDebugInfo | null
}

/**
 * Pure projection helper. Exposed for testing and for re-use in UI code that
 * needs to hit-test the same rect we draw into.
 */
export function projectHands({
  detection,
  screenW,
  screenH,
  mirrorX,
  resizeMode,
  landmarkSpace = 'upright',
}: {
  detection: DetectionResult
  screenW: number
  screenH: number
  mirrorX: boolean
  resizeMode: 'cover' | 'contain'
  landmarkSpace?: LandmarkSpace
}): ProjectionResult {
  const { hands } = detection

  // Native plugin contract: frameWidth/frameHeight are already upright.
  // Only the debug override path needs to swap them again.
  const rawW = detection.frameWidth
  const rawH = detection.frameHeight
  const { uprightW, uprightH } = uprightDimensionsFor(landmarkSpace, rawW, rawH)

  const fit = computeFit(uprightW, uprightH, screenW, screenH, resizeMode)

  const projectedHands = hands.map(hand =>
    hand.landmarks.map(lm => {
      const upright = toUprightNormalized(lm, landmarkSpace)
      const nx = mirrorX ? 1 - upright.x : upright.x
      return {
        x: fit.offsetX + nx * fit.scaledW,
        y: fit.offsetY + upright.y * fit.scaledH,
      }
    }),
  )

  const debug = buildProjectionDebug({
    detection,
    fit,
    mirrorX,
    landmarkSpace,
    resizeMode,
  })

  return { hands: projectedHands, fit, debug }
}

function computeFit(
  frameW: number,
  frameH: number,
  screenW: number,
  screenH: number,
  resizeMode: 'cover' | 'contain',
): ProjectionResult['fit'] {
  if (frameW === 0 || frameH === 0) {
    return { scale: 1, scaledW: screenW, scaledH: screenH, offsetX: 0, offsetY: 0 }
  }
  const screenAR = screenW / screenH
  const frameAR = frameW / frameH
  // cover: fit the SMALLER axis; let the larger overflow. contain: opposite.
  const scale =
    resizeMode === 'cover'
      ? frameAR > screenAR
        ? screenH / frameH
        : screenW / frameW
      : frameAR > screenAR
        ? screenW / frameW
        : screenH / frameH
  const scaledW = frameW * scale
  const scaledH = frameH * scale
  return {
    scale,
    scaledW,
    scaledH,
    offsetX: (screenW - scaledW) / 2,
    offsetY: (screenH - scaledH) / 2,
  }
}

/**
 * Rotate/flip a single landmark from its source space into the upright
 * unmirrored [0,1]² space that the projection stage expects.
 */
function toUprightNormalized(
  lm: HandLandmark,
  space: LandmarkSpace,
): { x: number; y: number } {
  switch (space) {
    case 'upright':
      return { x: lm.x, y: lm.y }
    case 'sensor-landscape-right':
      // Sensor with top-of-phone on its right edge; upright = rotate CW 90°.
      // (x, y) → (1 - y, x)
      return { x: 1 - lm.y, y: lm.x }
    case 'sensor-landscape-left':
      // Sensor with top-of-phone on its left edge; upright = rotate CCW 90°.
      // (x, y) → (y, 1 - x)
      return { x: lm.y, y: 1 - lm.x }
    case 'sensor-upside-down':
      return { x: 1 - lm.x, y: 1 - lm.y }
  }
}

/**
 * Upright dimensions corresponding to the raw dims for a given source space.
 * Matters because a "landscape sensor" report of (1920, 1080) has to be fit
 * into the canvas as (1080, 1920) when we're rotating landmarks to upright.
 */
function uprightDimensionsFor(
  space: LandmarkSpace,
  rawW: number,
  rawH: number,
): { uprightW: number; uprightH: number } {
  switch (space) {
    case 'sensor-landscape-right':
    case 'sensor-landscape-left':
      return { uprightW: rawH, uprightH: rawW }
    case 'upright':
    case 'sensor-upside-down':
    default:
      return { uprightW: rawW, uprightH: rawH }
  }
}

const DEBUG_SAMPLE_INDICES = [
  HAND_LANDMARKS.WRIST,
  HAND_LANDMARKS.THUMB_TIP,
  HAND_LANDMARKS.INDEX_TIP,
  HAND_LANDMARKS.MIDDLE_TIP,
  HAND_LANDMARKS.PINKY_TIP,
] as const

function buildProjectionDebug({
  detection,
  fit,
  mirrorX,
  landmarkSpace,
  resizeMode,
}: {
  detection: DetectionResult
  fit: ProjectionResult['fit']
  mirrorX: boolean
  landmarkSpace: LandmarkSpace
  resizeMode: 'cover' | 'contain'
}): ProjectionDebugInfo | null {
  const hand = detection.hands[0]
  if (!hand) return null

  const raw = DEBUG_SAMPLE_INDICES.flatMap(index => {
    const point = hand.landmarks[index]
    return point ? [{ index, x: point.x, y: point.y }] : []
  })
  const rotated = raw.map(point => {
    const upright = toUprightNormalized(
      { x: point.x, y: point.y, z: 0 },
      landmarkSpace,
    )
    return { index: point.index, x: upright.x, y: upright.y }
  })
  const mirrored = rotated.map(point => ({
    index: point.index,
    x: mirrorX ? 1 - point.x : point.x,
    y: point.y,
  }))
  const canvas = mirrored.map(point => ({
    index: point.index,
    x: fit.offsetX + point.x * fit.scaledW,
    y: fit.offsetY + point.y * fit.scaledH,
  }))

  const rotationStep =
    landmarkSpace === 'upright' ? 'rotate(native-upright)' : `rotate(${landmarkSpace})`
  const mirrorStep = mirrorX ? 'mirror(front-preview)' : 'mirror(none)'

  return {
    transformOrder: `native-normalized -> ${rotationStep} -> ${mirrorStep} -> ${resizeModeLabel(resizeMode, fit)} -> skia-canvas`,
    raw,
    rotated,
    mirrored,
    canvas,
  }
}

function resizeModeLabel(
  resizeMode: 'cover' | 'contain',
  fit: ProjectionResult['fit'],
): string {
  return `${resizeMode}-fit(${fit.scaledW.toFixed(0)}x${fit.scaledH.toFixed(0)} @ ${fit.offsetX.toFixed(0)},${fit.offsetY.toFixed(0)})`
}

function formatDebugPoints(points: ProjectionDebugInfo['raw']): string {
  return points
    .map(point => `${point.index}=(${point.x.toFixed(3)},${point.y.toFixed(3)})`)
    .join(' ')
}
