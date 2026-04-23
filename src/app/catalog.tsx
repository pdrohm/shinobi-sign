import { Stack } from 'expo-router'
import { useCallback, useEffect, useState } from 'react'
import { ScrollView, StyleSheet, Text, View } from 'react-native'
import { SafeAreaView } from 'react-native-safe-area-context'

import { JUTSUS, SEALS, type Jutsu } from '@/game/jutsus'
import { loadCooldowns, loadUnlocked } from '@/game/storage'

export default function CatalogScreen() {
  const [unlocked, setUnlocked] = useState<Set<string>>(new Set())
  const [cooldowns, setCooldowns] = useState<Record<string, number>>({})
  const [now, setNow] = useState(Date.now())

  const refresh = useCallback(async () => {
    const [u, c] = await Promise.all([loadUnlocked(), loadCooldowns()])
    setUnlocked(u)
    setCooldowns(c)
  }, [])

  useEffect(() => {
    refresh()
    const id = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(id)
  }, [refresh])

  return (
    <SafeAreaView style={styles.container}>
      <Stack.Screen options={{ title: 'Jutsu Catalog' }} />
      <ScrollView contentContainerStyle={styles.content}>
        <Text style={styles.heading}>Jutsu Catalog</Text>
        <Text style={styles.sub}>
          {unlocked.size} / {JUTSUS.length} discovered
        </Text>

        <View style={styles.grid}>
          {JUTSUS.map(j => (
            <JutsuCard
              key={j.id}
              jutsu={j}
              unlocked={unlocked.has(j.id)}
              cooldownMs={Math.max(0, (cooldowns[j.id] ?? 0) - now)}
            />
          ))}
        </View>
      </ScrollView>
    </SafeAreaView>
  )
}

function JutsuCard({
  jutsu,
  unlocked,
  cooldownMs,
}: {
  jutsu: Jutsu
  unlocked: boolean
  cooldownMs: number
}) {
  const cooldownPct = cooldownMs > 0 ? cooldownMs / jutsu.cooldownMs : 0
  return (
    <View
      style={[
        styles.card,
        { borderColor: unlocked ? jutsu.color : 'rgba(255,255,255,0.08)' },
      ]}
      accessibilityRole="summary"
      accessibilityLabel={
        unlocked
          ? `${jutsu.name}. ${jutsu.description}. Sequence: ${jutsu.sequence.map(s => SEALS[s].english).join(', ')}.`
          : `${jutsu.name} is locked. Perform it to unlock.`
      }
    >
      <Text style={[styles.cardName, !unlocked && styles.locked]}>
        {unlocked ? jutsu.name : '??? locked'}
      </Text>
      {unlocked && (
        <>
          <Text style={styles.cardJapanese}>{jutsu.japanese}</Text>
          {jutsu.element && (
            <Text style={[styles.cardElement, { color: jutsu.color }]}>
              {jutsu.element}
            </Text>
          )}
          <Text style={styles.cardDesc}>{jutsu.description}</Text>

          <View style={styles.cardSeals}>
            {jutsu.sequence.map((s, i) => (
              <View key={`${s}-${i}`} style={styles.cardSealChip}>
                <Text style={styles.cardSealText}>{SEALS[s].japanese}</Text>
              </View>
            ))}
          </View>

          <View style={styles.cardMeta}>
            <Text style={styles.metaText}>chakra · {jutsu.chakraCost}</Text>
            <Text style={styles.metaText}>
              cd · {Math.round(jutsu.cooldownMs / 1000)}s
            </Text>
          </View>

          {cooldownMs > 0 && (
            <View style={styles.cooldownTrack}>
              <View
                style={[
                  styles.cooldownFill,
                  {
                    width: `${Math.round(cooldownPct * 100)}%`,
                    backgroundColor: jutsu.color,
                  },
                ]}
              />
            </View>
          )}
        </>
      )}
    </View>
  )
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#0b0d12' },
  content: { padding: 16, paddingBottom: 48 },
  heading: { color: 'white', fontSize: 28, fontWeight: '800' },
  sub: { color: '#888', marginTop: 4, marginBottom: 16 },
  grid: { gap: 12 },
  card: {
    padding: 14,
    borderRadius: 12,
    borderWidth: 1,
    backgroundColor: 'rgba(255,255,255,0.04)',
    gap: 6,
  },
  cardName: { color: 'white', fontSize: 18, fontWeight: '700' },
  locked: { color: '#555', fontStyle: 'italic' },
  cardJapanese: { color: '#ddd', fontSize: 14 },
  cardElement: { fontSize: 12, fontWeight: '600', letterSpacing: 1 },
  cardDesc: { color: '#aaa', fontSize: 13, marginTop: 4 },
  cardSeals: { flexDirection: 'row', flexWrap: 'wrap', gap: 4, marginTop: 6 },
  cardSealChip: {
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 6,
    backgroundColor: 'rgba(255,255,255,0.1)',
  },
  cardSealText: { color: 'white', fontSize: 12 },
  cardMeta: {
    marginTop: 8,
    flexDirection: 'row',
    gap: 12,
  },
  metaText: { color: '#888', fontSize: 11, letterSpacing: 0.5 },
  cooldownTrack: {
    marginTop: 6,
    height: 3,
    borderRadius: 2,
    backgroundColor: 'rgba(255,255,255,0.1)',
    overflow: 'hidden',
  },
  cooldownFill: { height: 3, borderRadius: 2 },
})
