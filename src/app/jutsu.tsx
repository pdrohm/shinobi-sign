import { router, useFocusEffect } from 'expo-router'
import { useCallback, useEffect, useState } from 'react'
import {
  AccessibilityInfo,
  Linking,
  Pressable,
  StyleSheet,
  Text,
  View,
} from 'react-native'
import { Camera, useCameraDevice, useCameraPermission } from 'react-native-vision-camera'

import { JutsuOverlay } from '@/game/JutsuOverlay'
import { useHandSignDetector } from '@/game/useHandSignDetector'
import { hasOnboarded } from '@/game/storage'

export default function JutsuScreen() {
  const { hasPermission, requestPermission } = useCameraPermission()
  // Resolve the actual CameraDevice for the front lens — VC v5's `device`
  // prop requires a `CameraDevice`, not a string. Passing a string silently
  // falls back to default selection and can bypass per-device preview
  // defaults (including the default front-camera mirror on the preview).
  const device = useCameraDevice('front')
  useEffect(() => {
    if (!hasPermission) requestPermission()
  }, [hasPermission, requestPermission])

  const [reduceMotion, setReduceMotion] = useState(false)
  useEffect(() => {
    AccessibilityInfo.isReduceMotionEnabled().then(setReduceMotion).catch(() => {})
    const sub = AccessibilityInfo.addEventListener('reduceMotionChanged', setReduceMotion)
    return () => sub.remove()
  }, [])

  // First-run onboarding gate — push to the onboarding route on first open
  useFocusEffect(
    useCallback(() => {
      hasOnboarded().then(done => {
        if (!done) router.replace('/onboarding')
      }).catch(() => {})
    }, []),
  )

  const { frameOutput, refreshCalibration, state, diag } = useHandSignDetector()

  // When the jutsu screen regains focus (e.g. after returning from calibration),
  // refresh calibration data so the new snapshots are used immediately.
  useFocusEffect(
    useCallback(() => {
      refreshCalibration()
    }, [refreshCalibration]),
  )

  if (!hasPermission) {
    return (
      <View style={styles.permission}>
        <Text style={styles.permissionTitle}>Camera access required</Text>
        <Text style={styles.permissionBody}>
          Hand-sign detection needs the camera. If you denied permission,
          re-enable it from the iOS/Android settings.
        </Text>
        <Pressable
          style={styles.settingsBtn}
          onPress={() => Linking.openSettings()}
          accessibilityRole="button"
        >
          <Text style={styles.settingsBtnText}>Open Settings</Text>
        </Pressable>
        <Pressable
          style={styles.retryBtn}
          onPress={requestPermission}
          accessibilityRole="button"
        >
          <Text style={styles.retryBtnText}>Try again</Text>
        </Pressable>
      </View>
    )
  }

  if (!state.isReady) {
    return (
      <View style={styles.permission}>
        <Text style={styles.permissionTitle}>Loading detector…</Text>
        <Text style={styles.permissionBody}>
          {state.readyError ?? 'Warming up the MediaPipe hand landmarker.'}
        </Text>
      </View>
    )
  }

  if (!device) {
    return (
      <View style={styles.permission}>
        <Text style={styles.permissionTitle}>No front camera</Text>
        <Text style={styles.permissionBody}>
          This device doesn't expose a front camera to VisionCamera.
        </Text>
      </View>
    )
  }

  return (
    <View style={styles.root}>
      <Camera
        style={StyleSheet.absoluteFill}
        device={device}
        isActive={true}
        // Pin the frame-output mirror mode to `off` so the detector always
        // sees a non-mirrored buffer regardless of VC's per-version default.
        // The overlay then applies a single mirror to match the preview,
        // which VC mirrors for the front camera by default.
        outputs={[{ output: frameOutput, mirrorMode: 'off' }]}
        resizeMode="cover"
      />
      <JutsuOverlay
        detection={state.latest}
        activeSeal={state.classification.seal}
        confidence={state.classification.confidence}
        sequence={state.sequence}
        activeJutsu={state.activeJutsu}
        progress={state.progress}
        onReset={state.resetSequence}
        chakra={state.chakra}
        cooldowns={state.cooldowns}
        fireSignal={state.fireSignal}
        reduceMotion={reduceMotion}
        cameraPosition="front"
      />
      <View style={styles.diag} pointerEvents="none">
        <Text style={styles.diagText}>
          f={diag.frames} hands={diag.hands} {diag.w}×{diag.h} ori={diag.orientation} mir={String(diag.mirrored)}
        </Text>
        <Text style={styles.diagText}>
          pts={diag.samples}
        </Text>
        {diag.error && <Text style={styles.diagErr}>err: {diag.error}</Text>}
      </View>
    </View>
  )
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: 'black' },
  diag: {
    position: 'absolute',
    bottom: 40,
    left: 12,
    right: 12,
    backgroundColor: 'rgba(0,0,0,0.7)',
    padding: 8,
    borderRadius: 8,
  },
  diagText: { color: '#0f0', fontSize: 11, fontFamily: 'Courier' },
  diagErr: { color: '#f55', fontSize: 11, fontFamily: 'Courier', marginTop: 4 },
  permission: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'black',
    paddingHorizontal: 32,
    gap: 12,
  },
  permissionTitle: { color: 'white', fontSize: 20, fontWeight: '700' },
  permissionBody: { color: '#bbb', fontSize: 14, textAlign: 'center', lineHeight: 20 },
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
