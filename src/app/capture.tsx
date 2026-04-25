import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
// useMemo is used for the camera outputs array below — kept stable so
// VisionCamera v5 doesn't tear the frame-output pipeline down on every render.
import {
  Alert,
  Pressable,
  ScrollView,
  Share,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native'
import { SafeAreaView } from 'react-native-safe-area-context'
import {
  Camera,
  useCameraDevice,
  useCameraPermission,
} from 'react-native-vision-camera'
import AsyncStorage from '@react-native-async-storage/async-storage'
import type { DetectionResult } from 'react-native-hand-signs'

import { HandLandmarkOverlay } from '@/game/HandLandmarkOverlay'
import { useHandDetector } from '@/game/useHandDetector'
import { SEALS, type SealId } from '@/game/jutsus'
import {
  ALL_CAPTURE_LABELS,
  buildSample,
  countByLabel,
  isValidSample,
  toNDJSON,
  type CaptureLabel,
  type Sample,
} from '@/game/capture'

const SUBJECT_KEY = 'naruto:capture:subject:v1'
const STREAM_HZ = 5
const STREAM_INTERVAL_MS = 1000 / STREAM_HZ

/**
 * Dev-only dataset-capture screen. Produces NDJSON samples exportable via
 * the platform Share sheet. See `plan.md` §Phase 2 for the target dataset
 * shape (300/class × 14 classes for v0).
 *
 * Not linked from the main UI — reach it via `/capture` during development.
 */
export default function CaptureScreen() {
  const { hasPermission, requestPermission } = useCameraPermission()
  const [cameraPosition, setCameraPosition] = useState<'front' | 'back'>('front')
  const device = useCameraDevice(cameraPosition)

  const [subject, setSubject] = useState<string>('')
  const [label, setLabel] = useState<CaptureLabel>('tiger')
  const [streaming, setStreaming] = useState(false)
  const [samples, setSamples] = useState<Sample[]>([])

  const latestDetectionRef = useRef<DetectionResult | null>(null)
  const lastStreamTsRef = useRef(0)

  const { frameOutput, latest, isReady, readyError, metrics } = useHandDetector({
    numHands: 2,
    minConfidence: 0.5,
    onDetection: result => {
      latestDetectionRef.current = result
    },
  })
  const cameraOutputs = useMemo(() => [frameOutput], [frameOutput])

  useEffect(() => {
    if (!hasPermission) requestPermission().catch(() => {})
  }, [hasPermission, requestPermission])

  useEffect(() => {
    AsyncStorage.getItem(SUBJECT_KEY).then(v => {
      if (v) setSubject(v)
    })
  }, [])
  useEffect(() => {
    if (subject) AsyncStorage.setItem(SUBJECT_KEY, subject).catch(() => {})
  }, [subject])

  const snapshot = useCallback(() => {
    const det = latestDetectionRef.current
    if (!det) return
    if (!subject) {
      Alert.alert('Set a subject first', 'Subject ID is needed for LOSO splits.')
      return
    }
    const s = buildSample(det, label, subject, cameraPosition)
    if (!isValidSample(s)) return
    setSamples(prev => [...prev, s])
  }, [subject, label, cameraPosition])

  // Streaming loop: when on, grab one sample every STREAM_INTERVAL_MS.
  useEffect(() => {
    if (!streaming) return
    const id = setInterval(() => {
      const now = Date.now()
      if (now - lastStreamTsRef.current < STREAM_INTERVAL_MS) return
      lastStreamTsRef.current = now
      snapshot()
    }, Math.max(50, STREAM_INTERVAL_MS / 2))
    return () => clearInterval(id)
  }, [streaming, snapshot])

  const counts = useMemo(() => countByLabel(samples), [samples])

  const undoLast = useCallback(() => {
    setSamples(prev => prev.slice(0, -1))
  }, [])

  const clearAll = useCallback(() => {
    Alert.alert('Clear all samples?', `Discard ${samples.length} captured samples.`, [
      { text: 'Cancel', style: 'cancel' },
      { text: 'Clear', style: 'destructive', onPress: () => setSamples([]) },
    ])
  }, [samples.length])

  const exportAll = useCallback(async () => {
    if (samples.length === 0) return
    const ndjson = toNDJSON(samples)
    // Chunked log so `adb logcat` / Xcode can reassemble if Share fails.
    const chunkSize = 1000
    for (let i = 0; i < ndjson.length; i += chunkSize) {
      console.log(`[capture] ${i}/${ndjson.length} ${ndjson.slice(i, i + chunkSize)}`)
    }
    try {
      await Share.share({
        message: ndjson,
        title: `naruto-samples-${subject}-${samples.length}.ndjson`,
      })
    } catch (e) {
      Alert.alert('Share failed', e instanceof Error ? e.message : String(e))
    }
  }, [samples, subject])

  if (!hasPermission) {
    return (
      <Centered title="Camera required" body="Enable access to capture samples." />
    )
  }
  if (!device) return <Centered title="No camera" body="" />
  if (!isReady) {
    return <Centered title="Loading detector…" body={readyError ?? ''} />
  }

  const handsInfo = latest?.hands.length
    ? latest.hands.map(h => `${h.handedness[0]}:${h.score.toFixed(2)}`).join(' ')
    : 'no-hands'

  return (
    <View style={styles.root}>
      <Camera
        style={StyleSheet.absoluteFill}
        device={device}
        isActive
        outputs={cameraOutputs}
        resizeMode="cover"
      />
      <HandLandmarkOverlay detection={latest} cameraPosition={cameraPosition} />

      <SafeAreaView style={styles.hud} pointerEvents="box-none">
        <View style={styles.topBar}>
          <Text style={styles.title}>CAPTURE</Text>
          <Text style={styles.stat}>
            {counts.total} · {handsInfo} · {metrics.fps.toFixed(0)}fps
          </Text>
        </View>

        <View style={styles.subjectRow}>
          <Text style={styles.subjectLabel}>subject</Text>
          <TextInput
            style={styles.subjectInput}
            value={subject}
            onChangeText={setSubject}
            placeholder="alex/pedro/…"
            placeholderTextColor="#555"
            autoCapitalize="none"
            autoCorrect={false}
          />
          <Pressable
            onPress={() => setCameraPosition(p => (p === 'front' ? 'back' : 'front'))}
            style={styles.smallBtn}
          >
            <Text style={styles.smallBtnText}>{cameraPosition}</Text>
          </Pressable>
        </View>

        <ScrollView
          horizontal
          showsHorizontalScrollIndicator={false}
          style={styles.labelRowScroll}
          contentContainerStyle={styles.labelRow}
        >
          {ALL_CAPTURE_LABELS.map(l => {
            const active = l === label
            const count = counts.perLabel[l] ?? 0
            const name = l === 'none' ? 'none' : SEALS[l as SealId].english
            return (
              <Pressable
                key={l}
                onPress={() => setLabel(l)}
                style={[styles.labelPill, active && styles.labelPillActive]}
              >
                <Text style={[styles.labelText, active && styles.labelTextActive]}>
                  {name}
                </Text>
                <Text style={[styles.labelCount, active && styles.labelCountActive]}>
                  {count}
                </Text>
              </Pressable>
            )
          })}
        </ScrollView>

        <View style={styles.actionRow}>
          <Pressable onPress={snapshot} style={[styles.captureBtn, styles.bigBtn]}>
            <Text style={styles.bigBtnText}>TAP · +1</Text>
          </Pressable>
          <Pressable
            onPress={() => setStreaming(s => !s)}
            style={[styles.streamBtn, streaming && styles.streamBtnActive]}
          >
            <Text style={styles.bigBtnText}>{streaming ? `STOP @${STREAM_HZ}Hz` : `STREAM @${STREAM_HZ}Hz`}</Text>
          </Pressable>
        </View>

        <View style={styles.secondaryRow}>
          <Pressable onPress={undoLast} style={styles.secondaryBtn}>
            <Text style={styles.secondaryBtnText}>undo</Text>
          </Pressable>
          <Pressable onPress={exportAll} style={styles.secondaryBtn}>
            <Text style={styles.secondaryBtnText}>export</Text>
          </Pressable>
          <Pressable onPress={clearAll} style={styles.secondaryBtn}>
            <Text style={[styles.secondaryBtnText, { color: '#f87171' }]}>clear</Text>
          </Pressable>
        </View>
      </SafeAreaView>
    </View>
  )
}

function Centered({ title, body }: { title: string; body: string }) {
  return (
    <View style={styles.centered}>
      <Text style={styles.title}>{title}</Text>
      {!!body && <Text style={styles.bodyText}>{body}</Text>}
    </View>
  )
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: 'black' },
  hud: { ...StyleSheet.absoluteFillObject, justifyContent: 'space-between', padding: 12 },
  centered: { flex: 1, alignItems: 'center', justifyContent: 'center', backgroundColor: 'black', padding: 24 },
  title: { color: 'white', fontSize: 18, fontWeight: '700', letterSpacing: 2 },
  bodyText: { color: '#aaa', fontSize: 13, marginTop: 8, textAlign: 'center' },
  topBar: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    backgroundColor: 'rgba(0,0,0,0.6)',
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: 8,
  },
  stat: { color: '#9ca3af', fontSize: 12, fontFamily: 'Courier' },
  subjectRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    backgroundColor: 'rgba(0,0,0,0.6)',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 8,
    marginTop: 8,
  },
  subjectLabel: { color: '#9ca3af', fontSize: 12 },
  subjectInput: {
    flex: 1,
    color: 'white',
    fontSize: 14,
    paddingVertical: 4,
    paddingHorizontal: 8,
    backgroundColor: 'rgba(255,255,255,0.08)',
    borderRadius: 6,
  },
  smallBtn: {
    backgroundColor: 'rgba(255,255,255,0.15)',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 6,
  },
  smallBtnText: { color: 'white', fontSize: 12, letterSpacing: 1 },
  labelRowScroll: { flexGrow: 0 },
  labelRow: { paddingVertical: 12, gap: 8 },
  labelPill: {
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 16,
    backgroundColor: 'rgba(0,0,0,0.6)',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.1)',
    alignItems: 'center',
  },
  labelPillActive: { backgroundColor: 'rgba(250,204,21,0.35)', borderColor: '#facc15' },
  labelText: { color: '#ddd', fontSize: 13, fontWeight: '600' },
  labelTextActive: { color: 'white' },
  labelCount: { color: '#888', fontSize: 10, fontFamily: 'Courier' },
  labelCountActive: { color: '#facc15' },
  actionRow: { flexDirection: 'row', gap: 8, marginBottom: 8 },
  bigBtn: { flex: 1, alignItems: 'center', justifyContent: 'center', paddingVertical: 18, borderRadius: 10 },
  captureBtn: { backgroundColor: '#facc15' },
  streamBtn: { backgroundColor: 'rgba(255,255,255,0.15)', flex: 1, alignItems: 'center', justifyContent: 'center', paddingVertical: 18, borderRadius: 10 },
  streamBtnActive: { backgroundColor: '#ef4444' },
  bigBtnText: { color: 'black', fontSize: 15, fontWeight: '800', letterSpacing: 2 },
  secondaryRow: { flexDirection: 'row', gap: 8 },
  secondaryBtn: {
    flex: 1,
    backgroundColor: 'rgba(0,0,0,0.6)',
    paddingVertical: 12,
    borderRadius: 8,
    alignItems: 'center',
  },
  secondaryBtnText: { color: '#9ca3af', fontSize: 12, letterSpacing: 2 },
})
