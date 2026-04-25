import { Stack, router } from 'expo-router'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Pressable, StyleSheet, Text, View } from 'react-native'
import { SafeAreaView } from 'react-native-safe-area-context'
import { Camera, useCameraPermission } from 'react-native-vision-camera'

import { HandSigns, type DetectionResult } from 'react-native-hand-signs'
import {
  ALL_SEAL_IDS,
  featureVector,
  SEALS,
  type CalibrationSet,
  type SealId,
} from '@/game/jutsus'
import { buildFeatures } from '@/game/features'
import { UserKnn } from '@/game/personalization'
import {
  clearCalibration,
  loadCalibration,
  saveCalibration,
} from '@/game/storage'
import { useFrameOutput } from 'react-native-vision-camera'
import { runOnJS } from 'react-native-worklets'

/**
 * Calibration flow:
 *   1. Pick a seal to train
 *   2. Hold the seal for 3 seconds — we record ~30 snapshots
 *   3. Save to AsyncStorage, move on
 *
 * Snapshots are feature vectors (126 floats) — scale/translation-invariant
 * so they generalize across distance-to-camera and left/right handedness.
 */

const SNAPSHOTS_PER_SEAL = 30
const SECONDS_PER_SEAL = 3

export default function CalibrateScreen() {
  const { hasPermission, requestPermission } = useCameraPermission()
  useEffect(() => {
    if (!hasPermission) requestPermission()
  }, [hasPermission, requestPermission])

  const [calibration, setCalibration] = useState<CalibrationSet>({})
  const [recordingSeal, setRecordingSeal] = useState<SealId | null>(null)
  const [countdown, setCountdown] = useState(0)
  const snapshotsRef = useRef<number[][]>([])
  // Dual-write store: legacy 126-dim calibration feeds rule fallback kNN,
  // and the new 106-dim UserKnn feeds the MLP personalization layer. Same
  // capture session populates both so toggling useMLP later preserves
  // whatever the user tuned here.
  const userKnnRef = useRef<UserKnn>(new UserKnn())
  useEffect(() => {
    userKnnRef.current.load().catch(() => {})
  }, [])

  const captured = useMemo(
    () => Object.fromEntries(
      Object.entries(calibration).map(([k, v]) => [k, v?.length ?? 0]),
    ) as Partial<Record<SealId, number>>,
    [calibration],
  )

  const onSnapshot = useCallback(
    (legacyVec: number[], mlpVec: number[]) => {
      if (!recordingSeal) return
      snapshotsRef.current.push(legacyVec)
      userKnnRef.current.addSampleFromVec(mlpVec, recordingSeal)
      if (snapshotsRef.current.length >= SNAPSHOTS_PER_SEAL) {
        const next: CalibrationSet = {
          ...calibration,
          [recordingSeal]: snapshotsRef.current.slice(),
        }
        setCalibration(next)
        saveCalibration(next).catch(() => {})
        userKnnRef.current.save().catch(() => {})
        snapshotsRef.current = []
        setRecordingSeal(null)
        setCountdown(0)
      }
    },
    [recordingSeal, calibration],
  )

  // Countdown while recording
  useEffect(() => {
    if (!recordingSeal) return
    setCountdown(SECONDS_PER_SEAL)
    const started = Date.now()
    const id = setInterval(() => {
      const remaining = Math.max(0, SECONDS_PER_SEAL - (Date.now() - started) / 1000)
      setCountdown(remaining)
      if (remaining <= 0) {
        clearInterval(id)
        // Give the frame processor a moment to flush any last snapshots
        setTimeout(() => {
          if (snapshotsRef.current.length > 0) {
            const next: CalibrationSet = {
              ...calibration,
              [recordingSeal]: snapshotsRef.current.slice(),
            }
            setCalibration(next)
            saveCalibration(next).catch(() => {})
          }
          userKnnRef.current.save().catch(() => {})
          snapshotsRef.current = []
          setRecordingSeal(null)
        }, 200)
      }
    }, 100)
    return () => clearInterval(id)
  }, [recordingSeal, calibration])

  const frameOutput = useFrameOutput({
    pixelFormat: 'rgb',
    onFrame(frame) {
      'worklet'
      try {
        const result: DetectionResult = HandSigns.detect(frame)
        if (result.hands.length === 0) return
        const legacy = Array.from(featureVector(result.hands))
        const mlp = Array.from(buildFeatures(result.hands))
        runOnJS(onSnapshot)(legacy, mlp)
      } catch {} finally { frame.dispose() }
    },
  })
  const cameraOutputs = useMemo(() => (recordingSeal ? [frameOutput] : []), [recordingSeal, frameOutput])

  const handleReset = useCallback(async () => {
    await clearCalibration()
    userKnnRef.current.clear()
    await userKnnRef.current.save()
    setCalibration({})
  }, [])

  if (!hasPermission) {
    return (
      <SafeAreaView style={styles.permContainer}>
        <Text style={styles.permText}>Camera permission required for calibration.</Text>
        <Pressable style={styles.btn} onPress={requestPermission}>
          <Text style={styles.btnText}>Grant camera access</Text>
        </Pressable>
      </SafeAreaView>
    )
  }

  return (
    <View style={styles.root}>
      <Stack.Screen options={{ title: 'Calibrate' }} />
      <Camera
        style={StyleSheet.absoluteFill}
        device="front"
        isActive={!!recordingSeal}
        outputs={cameraOutputs}
        resizeMode="cover"
      />
      <SafeAreaView style={styles.overlay} pointerEvents="box-none">
        <View style={styles.banner}>
          <Text style={styles.bannerTitle}>
            {recordingSeal
              ? `Hold the ${SEALS[recordingSeal].english} seal`
              : 'Pick a seal to calibrate'}
          </Text>
          {recordingSeal && (
            <Text style={styles.bannerSub}>
              {countdown.toFixed(1)}s · {snapshotsRef.current.length}/{SNAPSHOTS_PER_SEAL} snapshots
            </Text>
          )}
        </View>

        {!recordingSeal && (
          <View style={styles.grid}>
            {ALL_SEAL_IDS.map(id => {
              const count = captured[id] ?? 0
              return (
                <Pressable
                  key={id}
                  onPress={() => setRecordingSeal(id)}
                  style={[
                    styles.cell,
                    count > 0 && styles.cellCaptured,
                  ]}
                  accessibilityRole="button"
                  accessibilityLabel={
                    count > 0
                      ? `${SEALS[id].english}, calibrated with ${count} snapshots. Tap to re-record.`
                      : `${SEALS[id].english}, not yet calibrated. Tap to record.`
                  }
                >
                  <Text style={styles.cellJp}>{SEALS[id].japanese}</Text>
                  <Text style={styles.cellEn}>{SEALS[id].english}</Text>
                  {count > 0 && <Text style={styles.cellCount}>{count}</Text>}
                </Pressable>
              )
            })}
          </View>
        )}

        {!recordingSeal && (
          <View style={styles.footer}>
            <Pressable style={styles.btnSecondary} onPress={handleReset}>
              <Text style={styles.btnSecondaryText}>Clear all</Text>
            </Pressable>
            <Pressable style={styles.btn} onPress={() => router.back()}>
              <Text style={styles.btnText}>Done</Text>
            </Pressable>
          </View>
        )}
      </SafeAreaView>
    </View>
  )
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: 'black' },
  overlay: { flex: 1, padding: 16, justifyContent: 'space-between' },
  banner: {
    backgroundColor: 'rgba(0,0,0,0.6)',
    padding: 14,
    borderRadius: 12,
    alignItems: 'center',
  },
  bannerTitle: { color: 'white', fontSize: 18, fontWeight: '700' },
  bannerSub: { color: '#bbb', fontSize: 13, marginTop: 6 },
  grid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
    justifyContent: 'center',
    padding: 8,
    backgroundColor: 'rgba(0,0,0,0.45)',
    borderRadius: 12,
  },
  cell: {
    width: 84,
    height: 72,
    borderRadius: 10,
    backgroundColor: 'rgba(255,255,255,0.08)',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.08)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  cellCaptured: {
    backgroundColor: 'rgba(0, 230, 118, 0.15)',
    borderColor: '#00e676',
  },
  cellJp: { color: 'white', fontSize: 18, fontWeight: '700' },
  cellEn: { color: '#bbb', fontSize: 11 },
  cellCount: {
    position: 'absolute',
    top: 4,
    right: 6,
    color: '#00e676',
    fontSize: 10,
    fontWeight: '700',
  },
  footer: { flexDirection: 'row', gap: 10, justifyContent: 'center' },
  btn: {
    backgroundColor: 'white',
    paddingHorizontal: 20,
    paddingVertical: 12,
    borderRadius: 10,
  },
  btnText: { color: 'black', fontSize: 16, fontWeight: '600' },
  btnSecondary: {
    paddingHorizontal: 20,
    paddingVertical: 12,
    borderRadius: 10,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.25)',
  },
  btnSecondaryText: { color: 'white', fontSize: 16 },
  permContainer: {
    flex: 1,
    backgroundColor: 'black',
    alignItems: 'center',
    justifyContent: 'center',
    padding: 24,
    gap: 16,
  },
  permText: { color: 'white', textAlign: 'center' },
})
