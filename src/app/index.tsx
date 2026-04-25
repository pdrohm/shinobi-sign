import { Link, type Href } from 'expo-router'
import { StyleSheet, Text, View } from 'react-native'
import { SafeAreaView } from 'react-native-safe-area-context'

export default function HomeScreen() {
  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.heroSection}>
        <Text style={styles.title}>Shinobi Signs</Text>
        <Text style={styles.subtitle}>Perform the seals. Release the jutsu.</Text>
      </View>

      <View style={styles.menu}>
        <MenuLink href="/jutsu" label="Start" hint="Live seal detection" primary />
        <MenuLink href="/tracker" label="Hand Tracker" hint="Realtime MediaPipe landmarks" />
        <MenuLink href="/catalog" label="Jutsu Catalog" hint="Discovered & locked jutsus" />
        <MenuLink href="/calibrate" label="Calibrate" hint="Improve accuracy on weak seals" />
        <MenuLink href="/onboarding" label="Tutorial" hint="How to form a seal" />
        {__DEV__ && (
          <MenuLink href="/capture" label="Capture (dev)" hint="Record labelled landmarks → NDJSON" />
        )}
      </View>
    </SafeAreaView>
  )
}

function MenuLink({
  href,
  label,
  hint,
  primary,
}: {
  // Not using expo-router's typed-routes union here because the generator
  // lags behind file additions until the dev server rebuilds types.
  href: string
  label: string
  hint: string
  primary?: boolean
}) {
  return (
    <Link
      href={href as Href}
      style={[styles.menuItem, primary && styles.menuItemPrimary]}
      accessibilityRole="link"
      accessibilityLabel={`${label}. ${hint}`}
    >
      <Text style={[styles.menuLabel, primary && styles.menuLabelPrimary]}>{label}</Text>
      <Text style={styles.menuHint}>{hint}</Text>
    </Link>
  )
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#0b0d12', paddingHorizontal: 24 },
  heroSection: { paddingTop: 48, paddingBottom: 32, alignItems: 'center' },
  title: { color: 'white', fontSize: 36, fontWeight: '800', letterSpacing: 2 },
  subtitle: { color: '#888', fontSize: 14, marginTop: 8 },
  menu: { flex: 1, gap: 12 },
  menuItem: {
    padding: 18,
    borderRadius: 14,
    backgroundColor: 'rgba(255,255,255,0.04)',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.08)',
  },
  menuItemPrimary: {
    backgroundColor: '#ff5722',
    borderColor: '#ff5722',
  },
  menuLabel: { color: 'white', fontSize: 20, fontWeight: '700' },
  menuLabelPrimary: { color: 'black' },
  menuHint: { color: '#aaa', fontSize: 13, marginTop: 4 },
})
