import { Stack, router } from 'expo-router'
import { useCallback, useState } from 'react'
import { Pressable, StyleSheet, Text, View } from 'react-native'
import { SafeAreaView } from 'react-native-safe-area-context'

import { markOnboarded } from '@/game/storage'

type Step = {
  title: string
  body: string
  accent: string
}

const STEPS: Step[] = [
  {
    title: 'Welcome',
    body:
      'Shinobi Signs detects hand seals with the front camera, matches them against the twelve zodiac patterns, and fires the corresponding jutsu. No cloud — everything runs on-device.',
    accent: '#ff5722',
  },
  {
    title: 'Forming a seal',
    body:
      'Hold both hands in front of the camera, around 30–50cm away. The skeleton turns green when a seal is confidently recognized, yellow when close, white when unknown.',
    accent: '#ffeb3b',
  },
  {
    title: 'Your first jutsu — Shadow Clone',
    body:
      'Form the Ram seal (both hands, index + middle fingers up, pressed together), hold for half a second, then clap. The Shadow Clone technique will fire.',
    accent: '#4fc3f7',
  },
  {
    title: 'Tips',
    body:
      'Calibrate weak seals from the menu — a 3-second hold per seal teaches the detector your hand shape. Chakra regenerates over time; each jutsu has a cooldown. Discovered jutsus appear in the catalog.',
    accent: '#00e676',
  },
]

export default function OnboardingScreen() {
  const [step, setStep] = useState(0)
  const current = STEPS[step]
  const isLast = step === STEPS.length - 1

  const advance = useCallback(async () => {
    if (isLast) {
      await markOnboarded().catch(() => {})
      router.replace('/jutsu')
      return
    }
    setStep(s => s + 1)
  }, [isLast])

  const skip = useCallback(async () => {
    await markOnboarded().catch(() => {})
    router.replace('/jutsu')
  }, [])

  return (
    <SafeAreaView style={styles.root}>
      <Stack.Screen options={{ title: 'How to play', headerShown: false }} />

      <View style={styles.progressRow}>
        {STEPS.map((_, i) => (
          <View
            key={i}
            style={[
              styles.progressDot,
              i === step && styles.progressDotActive,
              i < step && styles.progressDotDone,
            ]}
          />
        ))}
      </View>

      <View style={styles.body}>
        <Text style={[styles.stepIndicator, { color: current.accent }]}>
          {step + 1} / {STEPS.length}
        </Text>
        <Text style={styles.title}>{current.title}</Text>
        <Text style={styles.paragraph}>{current.body}</Text>
      </View>

      <View style={styles.footer}>
        <Pressable onPress={skip} accessibilityRole="button" accessibilityLabel="Skip tutorial">
          <Text style={styles.skip}>Skip</Text>
        </Pressable>
        <Pressable
          style={[styles.next, { backgroundColor: current.accent }]}
          onPress={advance}
          accessibilityRole="button"
        >
          <Text style={styles.nextText}>{isLast ? 'Start' : 'Next'}</Text>
        </Pressable>
      </View>
    </SafeAreaView>
  )
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#0b0d12', padding: 24 },
  progressRow: { flexDirection: 'row', gap: 6, justifyContent: 'center', marginTop: 16 },
  progressDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: 'rgba(255,255,255,0.15)',
  },
  progressDotActive: { backgroundColor: 'white' },
  progressDotDone: { backgroundColor: 'rgba(255,255,255,0.4)' },
  body: { flex: 1, justifyContent: 'center', gap: 16 },
  stepIndicator: { fontSize: 13, letterSpacing: 2, fontWeight: '700' },
  title: { color: 'white', fontSize: 30, fontWeight: '800' },
  paragraph: { color: '#bbb', fontSize: 16, lineHeight: 24 },
  footer: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  skip: { color: '#888', fontSize: 16 },
  next: {
    paddingHorizontal: 28,
    paddingVertical: 14,
    borderRadius: 12,
  },
  nextText: { color: 'black', fontSize: 16, fontWeight: '700' },
})
