import { useEffect, useRef } from 'react'
import {
  AccessibilityInfo,
  Animated,
  Easing,
  StyleSheet,
  View,
  Text,
  Pressable,
} from 'react-native'
import type { DetectionResult } from 'react-native-hand-signs'
import { HandLandmarkOverlay } from './HandLandmarkOverlay'
import { SEALS, SealId, Jutsu } from './jutsus'

// Lazy-load haptics so a missing dep doesn't crash on mount.
// Install with `yarn add expo-haptics` (listed in roadmap P-1 setup).
let Haptics: {
  impactAsync?: (style: string) => Promise<void>
  notificationAsync?: (style: string) => Promise<void>
} | null = null
try {
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  Haptics = require('expo-haptics')
} catch {
  Haptics = null
}

interface Props {
  detection: DetectionResult | null
  activeSeal: SealId | null
  confidence: number
  sequence: readonly SealId[]
  activeJutsu: Jutsu | null
  progress: { jutsu: Jutsu; matched: number } | null
  onReset: () => void
  chakra: number
  cooldowns: Record<string, number>
  fireSignal: number
  reduceMotion?: boolean
  /** The camera driving the preview. Defaults to 'front' to match the jutsu screen. */
  cameraPosition?: 'front' | 'back'
}

export function JutsuOverlay({
  detection,
  activeSeal,
  confidence,
  sequence,
  activeJutsu,
  progress,
  onReset,
  chakra,
  cooldowns,
  fireSignal,
  reduceMotion = false,
  cameraPosition = 'front',
}: Props) {
  const skeletonColor = (() => {
    if (activeJutsu) return activeJutsu.color
    if (confidence > 0.7) return '#00e676'
    if (confidence > 0.5) return '#ffeb3b'
    return '#ffffff'
  })()

  // --- Screen shake + flash on jutsu fire (P2.4) --------------------------
  const shakeX = useRef(new Animated.Value(0)).current
  const flash = useRef(new Animated.Value(0)).current
  const lastSealRef = useRef<SealId | null>(null)

  useEffect(() => {
    const last = sequence[sequence.length - 1] ?? null
    if (last && last !== lastSealRef.current && Haptics?.impactAsync) {
      Haptics.impactAsync('heavy').catch(() => {})
    }
    lastSealRef.current = last
  }, [sequence])

  useEffect(() => {
    if (fireSignal === 0 || !activeJutsu) return

    if (Haptics?.notificationAsync) {
      Haptics.notificationAsync('success').catch(() => {})
    }

    AccessibilityInfo.announceForAccessibility(`${activeJutsu.name} activated`)

    if (reduceMotion) return
    shakeX.setValue(0)
    Animated.sequence([
      Animated.timing(shakeX, { toValue:  8, duration: 30, useNativeDriver: true, easing: Easing.linear }),
      Animated.timing(shakeX, { toValue: -8, duration: 30, useNativeDriver: true, easing: Easing.linear }),
      Animated.timing(shakeX, { toValue:  6, duration: 30, useNativeDriver: true, easing: Easing.linear }),
      Animated.timing(shakeX, { toValue: -6, duration: 30, useNativeDriver: true, easing: Easing.linear }),
      Animated.timing(shakeX, { toValue:  0, duration: 30, useNativeDriver: true, easing: Easing.linear }),
    ]).start()

    flash.setValue(0.9)
    Animated.timing(flash, {
      toValue: 0,
      duration: 280,
      useNativeDriver: true,
      easing: Easing.out(Easing.quad),
    }).start()
  }, [fireSignal, activeJutsu, reduceMotion, shakeX, flash])

  const targetJutsu = activeJutsu ?? progress?.jutsu ?? null
  const matchedCount = activeJutsu
    ? activeJutsu.sequence.length
    : progress?.matched ?? 0

  const flashColor = activeJutsu?.color ?? 'white'

  return (
    <Animated.View
      style={[StyleSheet.absoluteFill, { transform: [{ translateX: shakeX }] }]}
      pointerEvents="box-none"
    >
      <HandLandmarkOverlay
        detection={detection}
        cameraPosition={cameraPosition}
        pointColor={skeletonColor}
        connectionColor={skeletonColor}
      />

      <Animated.View
        pointerEvents="none"
        style={[
          StyleSheet.absoluteFill,
          { backgroundColor: flashColor, opacity: flash },
        ]}
      />

      <View style={styles.hud} pointerEvents="box-none">
        <View style={styles.topRow}>
          <View
            style={styles.sealBadge}
            accessibilityRole="text"
            accessibilityLabel={
              activeSeal
                ? `Current seal ${SEALS[activeSeal].english}, confidence ${Math.round(confidence * 100)} percent`
                : 'No seal detected'
            }
          >
            <Text style={styles.sealLabel}>
              {activeSeal ? SEALS[activeSeal].japanese : '—'}
            </Text>
            <Text style={styles.sealEnglish}>
              {activeSeal ? SEALS[activeSeal].english : 'no seal'}
            </Text>
            <View style={styles.confidenceBar}>
              <View
                style={[
                  styles.confidenceFill,
                  {
                    width: `${Math.round(confidence * 100)}%`,
                    backgroundColor: skeletonColor,
                  },
                ]}
              />
            </View>
          </View>

          <View
            style={styles.chakraBadge}
            accessibilityRole="text"
            accessibilityLabel={`Chakra ${Math.round(chakra)} of 100`}
          >
            <Text style={styles.chakraLabel}>Chakra</Text>
            <View style={styles.chakraBar}>
              <View
                style={[
                  styles.chakraFill,
                  { width: `${Math.max(0, Math.min(100, chakra))}%` },
                ]}
              />
            </View>
            <Text style={styles.chakraValue}>{Math.round(chakra)}</Text>
          </View>
        </View>

        {targetJutsu && (
          <View style={styles.targetBox} accessibilityLiveRegion="polite">
            <Text style={styles.targetName}>{targetJutsu.name}</Text>
            <View style={styles.targetSeals}>
              {targetJutsu.sequence.map((s, i) => {
                const done = i < matchedCount
                return (
                  <View
                    key={`${s}-${i}`}
                    style={[
                      styles.targetChip,
                      done && { backgroundColor: targetJutsu.color },
                    ]}
                  >
                    <Text
                      style={[
                        styles.targetChipText,
                        done && { color: 'black', fontWeight: '700' },
                      ]}
                    >
                      {SEALS[s].japanese}
                    </Text>
                  </View>
                )
              })}
            </View>
          </View>
        )}

        <View style={styles.sequenceRow}>
          {sequence.map((s, i) => (
            <View key={`${s}-${i}`} style={styles.sequenceChip}>
              <Text style={styles.sequenceChipText}>{SEALS[s].japanese}</Text>
            </View>
          ))}
          {sequence.length > 0 && (
            <Pressable
              onPress={onReset}
              style={styles.resetBtn}
              accessibilityRole="button"
              accessibilityLabel="Reset seal sequence"
            >
              <Text style={styles.resetBtnText}>reset</Text>
            </Pressable>
          )}
        </View>

        {activeJutsu && (
          <View
            style={[styles.jutsuBanner, { borderColor: activeJutsu.color }]}
            accessibilityRole="alert"
          >
            <Text style={[styles.jutsuTitle, { color: activeJutsu.color }]}>
              {activeJutsu.japanese}
            </Text>
            <Text style={styles.jutsuSubtitle}>{activeJutsu.name}</Text>
            {activeJutsu.element && (
              <Text style={styles.jutsuElement}>
                {activeJutsu.element} Release
              </Text>
            )}
          </View>
        )}

        <CooldownBar cooldowns={cooldowns} />
      </View>
    </Animated.View>
  )
}

function CooldownBar({ cooldowns }: { cooldowns: Record<string, number> }) {
  const now = Date.now()
  const active = Object.entries(cooldowns).filter(([, exp]) => exp > now)
  if (active.length === 0) return null
  return (
    <View style={styles.cooldownRow} accessibilityLabel="Active cooldowns">
      {active.map(([id, exp]) => {
        const seconds = Math.max(0, Math.ceil((exp - now) / 1000))
        return (
          <View key={id} style={styles.cooldownPill}>
            <Text style={styles.cooldownText}>{id} · {seconds}s</Text>
          </View>
        )
      })}
    </View>
  )
}

const styles = StyleSheet.create({
  hud: {
    ...StyleSheet.absoluteFillObject,
    padding: 16,
    paddingTop: 60,
    justifyContent: 'space-between',
  },
  topRow: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'flex-start' },
  sealBadge: {
    backgroundColor: 'rgba(0,0,0,0.55)',
    padding: 12,
    borderRadius: 12,
    minWidth: 140,
  },
  sealLabel: { color: 'white', fontSize: 28, fontWeight: '700', letterSpacing: 2 },
  sealEnglish: { color: '#bbb', fontSize: 14, marginTop: 2 },
  confidenceBar: {
    marginTop: 8,
    height: 4,
    borderRadius: 2,
    backgroundColor: 'rgba(255,255,255,0.15)',
    overflow: 'hidden',
  },
  confidenceFill: { height: 4, borderRadius: 2 },
  chakraBadge: {
    backgroundColor: 'rgba(0,0,0,0.55)',
    padding: 10,
    borderRadius: 12,
    minWidth: 120,
    alignItems: 'flex-end',
  },
  chakraLabel: { color: '#bbb', fontSize: 11, letterSpacing: 1 },
  chakraBar: {
    marginTop: 6,
    height: 6,
    width: 100,
    borderRadius: 3,
    backgroundColor: 'rgba(255,255,255,0.12)',
    overflow: 'hidden',
  },
  chakraFill: { height: 6, borderRadius: 3, backgroundColor: '#4fc3f7' },
  chakraValue: { color: 'white', fontSize: 12, marginTop: 4, fontWeight: '600' },
  targetBox: {
    alignSelf: 'center',
    backgroundColor: 'rgba(0,0,0,0.55)',
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 12,
    alignItems: 'center',
  },
  targetName: { color: '#eee', fontSize: 14, fontWeight: '600', marginBottom: 8 },
  targetSeals: { flexDirection: 'row', gap: 6 },
  targetChip: {
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 6,
    backgroundColor: 'rgba(255,255,255,0.15)',
  },
  targetChipText: { color: 'white', fontSize: 14 },
  sequenceRow: {
    alignSelf: 'center',
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
    justifyContent: 'center',
  },
  sequenceChip: {
    backgroundColor: 'rgba(255,255,255,0.12)',
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 8,
  },
  sequenceChipText: { color: 'white', fontSize: 16, fontWeight: '600' },
  resetBtn: {
    backgroundColor: 'rgba(255,100,100,0.25)',
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 8,
    marginLeft: 6,
  },
  resetBtnText: { color: '#ff8a80', fontSize: 13 },
  jutsuBanner: {
    backgroundColor: 'rgba(0,0,0,0.75)',
    borderWidth: 2,
    borderRadius: 16,
    padding: 20,
    alignItems: 'center',
    marginBottom: 12,
  },
  jutsuTitle: { fontSize: 32, fontWeight: '800', letterSpacing: 1 },
  jutsuSubtitle: { color: 'white', fontSize: 16, marginTop: 4 },
  jutsuElement: { color: '#aaa', fontSize: 12, marginTop: 6, letterSpacing: 1 },
  cooldownRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
    alignSelf: 'center',
    marginBottom: 12,
  },
  cooldownPill: {
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 10,
    backgroundColor: 'rgba(120,120,120,0.3)',
  },
  cooldownText: { color: '#ddd', fontSize: 11, letterSpacing: 0.5 },
})
