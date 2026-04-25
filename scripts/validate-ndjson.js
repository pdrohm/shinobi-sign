#!/usr/bin/env node
/**
 * Lint captured NDJSON samples before feeding them to the Python trainer.
 * Catches truncated exports, schema drift, and label imbalance up-front.
 *
 * Usage:
 *   node scripts/validate-ndjson.js <path-to-samples.ndjson>
 */

const fs = require('node:fs')
const path = require('node:path')

const LABELS = new Set([
  'rat','ox','tiger','hare','dragon','snake',
  'horse','ram','monkey','bird','dog','boar','clap','none',
])
const MIN_PER_LABEL = 200

function die(msg, code = 1) {
  console.error(msg)
  process.exit(code)
}

const arg = process.argv[2]
if (!arg) die('usage: node scripts/validate-ndjson.js <path-to-ndjson>')
const input = path.resolve(arg)
if (!fs.existsSync(input)) die(`not found: ${input}`)

const raw = fs.readFileSync(input, 'utf-8')
const lines = raw.split(/\r?\n/).filter(l => l.trim().length > 0)

let bad = 0
const perLabel = {}
const perSubject = {}
const perCamera = {}

lines.forEach((line, idx) => {
  const lineNo = idx + 1
  let rec
  try {
    rec = JSON.parse(line)
  } catch (e) {
    console.error(`line ${lineNo}: invalid JSON (${e.message})`)
    bad++
    return
  }
  if (rec.v !== 1) {
    console.error(`line ${lineNo}: unsupported schema v=${rec.v}`)
    bad++
    return
  }
  if (!LABELS.has(rec.label)) {
    console.error(`line ${lineNo}: unknown label "${rec.label}"`)
    bad++
    return
  }
  if (!rec.subject) {
    console.error(`line ${lineNo}: missing subject`)
    bad++
    return
  }
  if (!Array.isArray(rec.hands)) {
    console.error(`line ${lineNo}: hands not an array`)
    bad++
    return
  }
  if (rec.label !== 'none' && rec.hands.length === 0) {
    console.error(`line ${lineNo}: label "${rec.label}" needs ≥1 hand`)
    bad++
    return
  }
  for (const h of rec.hands) {
    if (!Array.isArray(h.landmarks) || h.landmarks.length !== 21) {
      console.error(`line ${lineNo}: hand must have 21 landmarks`)
      bad++
      return
    }
    if (typeof h.score !== 'number') {
      console.error(`line ${lineNo}: hand score missing`)
      bad++
      return
    }
    if (h.handedness !== 'Left' && h.handedness !== 'Right') {
      console.error(`line ${lineNo}: bad handedness "${h.handedness}"`)
      bad++
      return
    }
  }
  perLabel[rec.label] = (perLabel[rec.label] ?? 0) + 1
  perSubject[rec.subject] = (perSubject[rec.subject] ?? 0) + 1
  perCamera[rec.camera] = (perCamera[rec.camera] ?? 0) + 1
})

const subjects = Object.keys(perSubject)
console.log(`\n${lines.length - bad}/${lines.length} valid samples`)
console.log(`subjects: ${subjects.length} (${subjects.join(', ')})`)
console.log(`cameras: ${JSON.stringify(perCamera)}`)
console.log('per-label:')
const labelsSorted = Array.from(LABELS).sort((a, b) => (perLabel[b] ?? 0) - (perLabel[a] ?? 0))
let underfilled = 0
for (const label of labelsSorted) {
  const n = perLabel[label] ?? 0
  const bar = '█'.repeat(Math.min(40, Math.round(n / 10)))
  const flag = n < MIN_PER_LABEL ? ' ← under target' : ''
  if (n < MIN_PER_LABEL) underfilled++
  console.log(`  ${label.padEnd(8)} ${String(n).padStart(4)} ${bar}${flag}`)
}

if (bad > 0) {
  console.log(`\n${bad} invalid line${bad > 1 ? 's' : ''}`)
  process.exit(1)
}
if (subjects.length < 2) {
  console.log('\nwarning: <2 subjects — LOSO splits meaningless, generalization unverifiable')
}
if (underfilled > 0) {
  console.log(`\nwarning: ${underfilled} label(s) below ${MIN_PER_LABEL} samples`)
}
