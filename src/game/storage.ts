/**
 * AsyncStorage-backed persistence for calibration snapshots, unlocked jutsu,
 * chakra pool, cooldown timers, and onboarding state.
 *
 * Requires `@react-native-async-storage/async-storage` to be installed:
 *   yarn add @react-native-async-storage/async-storage
 * Listed as a runtime dep in the roadmap's "Priority -1" setup section.
 */
import AsyncStorage from '@react-native-async-storage/async-storage'
import type { CalibrationSet } from './jutsus'

const KEYS = {
  calibration: 'naruto:calibration:v1',
  unlocked: 'naruto:unlocked-jutsus:v1',
  onboarded: 'naruto:onboarded:v1',
  chakra: 'naruto:chakra-pool:v1',
  cooldowns: 'naruto:cooldowns:v1',
} as const

export async function loadCalibration(): Promise<CalibrationSet> {
  const raw = await AsyncStorage.getItem(KEYS.calibration)
  if (!raw) return {}
  try { return JSON.parse(raw) as CalibrationSet } catch { return {} }
}

export async function saveCalibration(cal: CalibrationSet): Promise<void> {
  await AsyncStorage.setItem(KEYS.calibration, JSON.stringify(cal))
}

export async function clearCalibration(): Promise<void> {
  await AsyncStorage.removeItem(KEYS.calibration)
}

export async function loadUnlocked(): Promise<Set<string>> {
  const raw = await AsyncStorage.getItem(KEYS.unlocked)
  if (!raw) return new Set()
  try { return new Set(JSON.parse(raw) as string[]) } catch { return new Set() }
}

export async function addUnlocked(jutsuId: string): Promise<Set<string>> {
  const current = await loadUnlocked()
  current.add(jutsuId)
  await AsyncStorage.setItem(KEYS.unlocked, JSON.stringify([...current]))
  return current
}

export async function hasOnboarded(): Promise<boolean> {
  const raw = await AsyncStorage.getItem(KEYS.onboarded)
  return raw === '1'
}

export async function markOnboarded(): Promise<void> {
  await AsyncStorage.setItem(KEYS.onboarded, '1')
}

export interface ChakraState {
  /** 0..100 */
  pool: number
  lastUpdatedMs: number
}

/** Regen rate: 100 chakra over 60 seconds. */
export const CHAKRA_REGEN_PER_MS = 100 / 60_000

export async function loadChakra(): Promise<ChakraState> {
  const raw = await AsyncStorage.getItem(KEYS.chakra)
  if (!raw) return { pool: 100, lastUpdatedMs: Date.now() }
  try { return JSON.parse(raw) } catch { return { pool: 100, lastUpdatedMs: Date.now() } }
}

export async function saveChakra(state: ChakraState): Promise<void> {
  await AsyncStorage.setItem(KEYS.chakra, JSON.stringify(state))
}

export async function loadCooldowns(): Promise<Record<string, number>> {
  const raw = await AsyncStorage.getItem(KEYS.cooldowns)
  if (!raw) return {}
  try { return JSON.parse(raw) } catch { return {} }
}

export async function saveCooldowns(cds: Record<string, number>): Promise<void> {
  await AsyncStorage.setItem(KEYS.cooldowns, JSON.stringify(cds))
}
