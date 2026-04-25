import { router, useFocusEffect } from 'expo-router'
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  AccessibilityInfo,
  Linking,
  Pressable,
  StyleSheet,
  Text,
  View,
} from 'react-native'
import { Camera, useCameraDevice, useCameraPermission } from 'react-native-vision-camera'
import AsyncStorage from '@react-native-async-storage/async-storage'

import { JutsuOverlay } from '@/game/JutsuOverlay'
import { useHandSignDetector } from '@/game/useHandSignDetector'
import { hasOnboarded } from '@/game/storage'

// Dev toggle for the MLP classifier path. Keep false until `ml/train.py` has
// produced real weights — the bundled stub always emits "none".
const USE_MLP_DEFAULT = false
const USE_MLP_KEY = 'naruto:useMLP:v1'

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

  const [useMLP, setUseMLPState] = useState<boolean>(USE_MLP_DEFAULT)
  useEffect(() => {
    AsyncStorage.getItem(USE_MLP_KEY).then(v => {
      if (v === '1') setUseMLPState(true)
      else if (v === '0') setUseMLPState(false)
    }).catch(() => {})
  }, [])
  const toggleUseMLP = useCallback(() => {
    setUseMLPState(v => {
      const next = !v
      AsyncStorage.setItem(USE_MLP_KEY, next ? '1' : '0').catch(() => {})
      return next
    })
  }, [])
  const { frameOutput, refreshCalibration, state, diag } = useHandSignDetector({ useMLP })
  const cameraOutputs = useMemo(() => [frameOutput], [frameOutput])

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
        outputs={cameraOutputs}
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
      <View style={styles.diag} pointerEvents="box-none">
        <Text style={styles.diagText}>
          f={diag.frames} hands={diag.hands} {diag.w}×{diag.h} ori={diag.orientation} mir={String(diag.mirrored)}
        </Text>
        <Text style={styles.diagText}>
          {diag.handsInfo || '-'}
        </Text>
        {useMLP && state.top3.length > 0 && (
          <Text style={styles.diagText}>
            top3 {state.top3.map(t => `${t.label}:${t.p.toFixed(2)}`).join(' ')}
          </Text>
        )}
        <Text style={styles.diagText}>
          pts={diag.samples}
        </Text>
        {diag.error && <Text style={styles.diagErr}>err: {diag.error}</Text>}
        <Pressable
          accessibilityRole="button"
          accessibilityLabel="Toggle MLP classifier"
          onPress={toggleUseMLP}
          style={[styles.mlBtn, useMLP && styles.mlBtnActive]}
        >
          <Text style={styles.mlBtnText}>
            {useMLP ? 'MLP on (stub)' : 'rules on'}
          </Text>
        </Pressable>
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
  mlBtn: {
    alignSelf: 'flex-start',
    marginTop: 6,
    paddingHorizontal: 10,
    paddingVertical: 4,
    backgroundColor: 'rgba(255,255,255,0.12)',
    borderRadius: 6,
  },
  mlBtnActive: { backgroundColor: 'rgba(250,204,21,0.35)' },
  mlBtnText: { color: 'white', fontSize: 11, letterSpacing: 1 },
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
