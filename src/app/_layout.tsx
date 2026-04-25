import { DarkTheme, ThemeProvider } from '@react-navigation/native'
import { Stack } from 'expo-router'
import { StatusBar } from 'expo-status-bar'

export default function RootLayout() {
  return (
    <ThemeProvider value={DarkTheme}>
      <StatusBar style="light" />
      <Stack
        screenOptions={{
          headerStyle: { backgroundColor: '#0b0d12' },
          headerTintColor: 'white',
          contentStyle: { backgroundColor: '#0b0d12' },
        }}
      >
        <Stack.Screen name="index" options={{ headerShown: false }} />
        <Stack.Screen name="jutsu" options={{ headerShown: false }} />
        <Stack.Screen name="onboarding" options={{ headerShown: false }} />
        <Stack.Screen name="catalog" options={{ title: 'Jutsu Catalog' }} />
        <Stack.Screen name="calibrate" options={{ title: 'Calibrate' }} />
        <Stack.Screen name="tracker" options={{ headerShown: false }} />
        <Stack.Screen name="capture" options={{ title: 'Capture (dev)' }} />
      </Stack>
    </ThemeProvider>
  )
}
