import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Linking,
  Pressable,
  StyleSheet,
  Text,
  View,
  useWindowDimensions,
} from 'react-native'
import { SafeAreaView } from 'react-native-safe-area-context'
import {
  Camera,
  useCameraDevice,
  useCameraPermission,
} from 'react-native-vision-camera'

import {
  HandLandmarkOverlay,
  type LandmarkSpace,
  type ProjectionDebugInfo,
} from '@/game/HandLandmarkOverlay'
import { useHandDetector } from '@/game/useHandDetector'

/**
 * Standalone realtime hand-tracking demo + coordinate-pipeline diagnostics.
 *
 * Wires:
 *   - VisionCamera v5 `<Camera>` + `useFrameOutput`
 *   - `useHandDetector` → native MediaPipe HandLandmarker plugin
 *   - `HandLandmarkOverlay` → Skia joint/connection rendering
 *   - Permission flow + ready/error state
 *   - Front/back camera toggle
 *   - Debug overlay toggle + transform-stage toggles
 *   - Lightweight FPS + inference HUD
 */
export default function TrackerScreen() {
  const { hasPermission, requestPermission } = useCameraPermission()
  const [cameraPosition, setCameraPosition] = useState<'front' | 'back'>('front')
  const device = useCameraDevice(cameraPosition)

  const [debug, setDebug] = useState(true)
  const [rotationDebug, setRotationDebug] = useState(false)
  const [mirrorOverride, setMirrorOverride] = useState<boolean | undefined>(undefined)
  const [debugReport, setDebugReport] = useState<ProjectionDebugInfo | null>(null)

  const { width: screenW, height: screenH } = useWindowDimensions()
  const landmarkSpace: LandmarkSpace = rotationDebug ? 'sensor-landscape-right' : 'upright'

  useEffect(() => {
    if (!hasPermission) {
      requestPermission().catch(() => {})
    }
  }, [hasPermission, requestPermission])

  const { frameOutput, latest, isReady, readyError, metrics } = useHandDetector({
    numHands: 2,
    minConfidence: 0.5,
  })
  const cameraOutputs = useMemo(() => [frameOutput], [frameOutput])

  const cycleMirrorOverride = useCallback(() => {
    setMirrorOverride(m => (m === undefined ? true : m ? false : undefined))
  }, [])

  const debugLines = useMemo(() => {
    if (!latest) return []
    // Raise a known right hand to verify: front + back cameras should both
    // report `R:0.9x` for the user's right hand. If either reports `L`, the
    // mirror wiring is wrong and handedness-dependent rules (left vs right
    // hand in seals) will misfire.
    const handsInfo = latest.hands.length === 0
      ? 'no-hands'
      : latest.hands
          .map(h => `${h.handedness[0]}:${h.score.toFixed(2)}`)
          .join(' ')
    return [
      `frame ${Math.round(latest.frameWidth)}×${Math.round(latest.frameHeight)} (AR ${(latest.frameWidth / Math.max(1, latest.frameHeight)).toFixed(2)})`,
      `canvas ${Math.round(screenW)}×${Math.round(screenH)} (AR ${(screenW / Math.max(1, screenH)).toFixed(2)})`,
      `cam ${cameraPosition}  ·  mirror ${cameraPosition === 'front' ? 'yes' : 'no'}`,
      `hands ${handsInfo}`,
      `extra rot ${rotationDebug ? 'on' : 'off'}  ·  overlay mir ${mirrorOverride === undefined ? 'auto' : mirrorOverride ? 'on' : 'off'}`,
      `order ${debugReport?.transformOrder ?? '-'}`,
    ]
  }, [latest, screenW, screenH, cameraPosition, rotationDebug, mirrorOverride, debugReport])

  if (!hasPermission) {
    return <PermissionGate onRetry={requestPermission} />
  }
  if (!device) {
    return (
      <Centered title="No camera available" body="This device has no matching camera." />
    )
  }
  if (!isReady) {
    return (
      <Centered
        title="Loading detector…"
        body={readyError ?? 'Warming up MediaPipe hand landmarker.'}
      />
    )
  }

  return (
    <View style={styles.root}>
      <Camera
        style={StyleSheet.absoluteFill}
        device={device}
        isActive
        outputs={cameraOutputs}
        resizeMode="cover"
      />

      <HandLandmarkOverlay
        detection={latest}
        cameraPosition={cameraPosition}
        landmarkSpace={landmarkSpace}
        mirror={mirrorOverride}
        debug={debug}
        onDebugReport={setDebugReport}
      />

      <SafeAreaView style={styles.hud} pointerEvents="box-none">
        <View style={styles.topRow} pointerEvents="box-none">
          <View style={styles.metricsBadge}>
            <Text style={styles.metricLine}>
              hands {latest?.hands.length ?? 0}  ·  fps {metrics.fps.toFixed(0)}
            </Text>
            <Text style={styles.metricLineMuted}>
              inf {metrics.inferenceMs.toFixed(1)}ms  ·  drop {metrics.droppedFrames}
            </Text>
            {debug &&
              debugLines.map((l, i) => (
                <Text key={i} style={styles.metricLineMuted}>
                  {l}
                </Text>
              ))}
            {metrics.error && (
              <Text style={styles.metricErr}>err: {metrics.error}</Text>
            )}
          </View>

          <View style={styles.btnCol}>
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Flip camera"
              onPress={() => setCameraPosition(p => (p === 'front' ? 'back' : 'front'))}
              style={styles.flipBtn}
            >
              <Text style={styles.flipBtnText}>flip</Text>
            </Pressable>
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Toggle debug overlay"
              onPress={() => setDebug(d => !d)}
              style={[styles.flipBtn, debug && styles.flipBtnActive]}
            >
              <Text style={styles.flipBtnText}>dbg</Text>
            </Pressable>
            {debug && (
              <Pressable
                accessibilityRole="button"
                accessibilityLabel="Toggle extra rotation correction"
                onPress={() => setRotationDebug(v => !v)}
                style={styles.flipBtn}
              >
                <Text style={styles.flipBtnText}>rot {rotationDebug ? 'on' : 'off'}</Text>
              </Pressable>
            )}
            {debug && (
              <Pressable
                accessibilityRole="button"
                accessibilityLabel="Toggle horizontal mirror override"
                onPress={cycleMirrorOverride}
                style={[
                  styles.flipBtn,
                  mirrorOverride !== undefined && styles.flipBtnActive,
                ]}
              >
                <Text style={styles.flipBtnText}>
                  mir {mirrorOverride === undefined ? 'auto' : mirrorOverride ? 'on' : 'off'}
                </Text>
              </Pressable>
            )}
          </View>
        </View>
      </SafeAreaView>
    </View>
  )
}

function PermissionGate({ onRetry }: { onRetry: () => Promise<unknown> | void }) {
  return (
    <Centered
      title="Camera access required"
      body="Hand tracking needs the camera. If you previously denied access, enable it in settings."
    >
      <Pressable
        style={styles.settingsBtn}
        onPress={() => Linking.openSettings()}
        accessibilityRole="button"
      >
        <Text style={styles.settingsBtnText}>Open Settings</Text>
      </Pressable>
      <Pressable
        style={styles.retryBtn}
        onPress={() => onRetry()}
        accessibilityRole="button"
      >
        <Text style={styles.retryBtnText}>Try again</Text>
      </Pressable>
    </Centered>
  )
}

function Centered({
  title,
  body,
  children,
}: {
  title: string
  body: string
  children?: React.ReactNode
}) {
  return (
    <View style={styles.permission}>
      <Text style={styles.permissionTitle}>{title}</Text>
      <Text style={styles.permissionBody}>{body}</Text>
      {children}
    </View>
  )
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: 'black' },
  hud: {
    ...StyleSheet.absoluteFillObject,
    padding: 16,
  },
  topRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
  },
  metricsBadge: {
    backgroundColor: 'rgba(0,0,0,0.55)',
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: 10,
    maxWidth: '70%',
  },
  metricLine: { color: 'white', fontSize: 13, fontWeight: '600' },
  metricLineMuted: { color: '#9ca3af', fontSize: 11, marginTop: 2 },
  metricErr: { color: '#fb7185', fontSize: 11, marginTop: 4 },
  btnCol: { gap: 8, alignItems: 'flex-end' },
  flipBtn: {
    backgroundColor: 'rgba(0,0,0,0.55)',
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 10,
    minWidth: 56,
    alignItems: 'center',
  },
  flipBtnActive: {
    backgroundColor: 'rgba(250,204,21,0.35)',
  },
  flipBtnText: { color: 'white', fontSize: 13, letterSpacing: 1 },
  permission: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'black',
    paddingHorizontal: 32,
    gap: 12,
  },
  permissionTitle: { color: 'white', fontSize: 20, fontWeight: '700' },
  permissionBody: {
    color: '#bbb',
    fontSize: 14,
    textAlign: 'center',
    lineHeight: 20,
  },
  settingsBtn: {
    marginTop: 16,
    backgroundColor: 'white',
    paddingHorizontal: 20,
    paddingVertical: 12,
    borderRadius: 10,
  },
  settingsBtnText: { color: 'black', fontSize: 16, fontWeight: '600' },
  retryBtn: {
    paddingHorizontal: 20,
    paddingVertical: 12,
    borderRadius: 10,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.3)',
  },
  retryBtnText: { color: 'white', fontSize: 14 },
})
