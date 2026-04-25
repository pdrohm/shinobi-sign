/**
 * Synthetic hand-landmark fixtures shared between TS and Python parity
 * tests. Each case names a canonical hand pose; the actual joint positions
 * are approximate and DO NOT need to be anatomically perfect — parity
 * testing only asks that TS and Python produce identical feature vectors
 * for the same input, not that the input is realistic.
 *
 * When you add a case, regenerate `ml/fixtures/expected_features.json`
 * by running `node --experimental-strip-types scripts/generate-fixtures.ts`.
 */

export interface FixtureHand {
  handedness: 'Left' | 'Right'
  score: number
  landmarks: Array<{ x: number; y: number; z: number }>
}

export interface FixtureCase {
  name: string
  hands: FixtureHand[]
}

function flatHand(
  handedness: 'Left' | 'Right',
  ox: number,
  oy: number,
  scale = 0.15,
): FixtureHand {
  // Deliberately asymmetric so reflection bugs would show up in the feature
  // vector diff. Positions roughly match a right-hand flat palm laid out
  // in image-normalized [0,1] space, then offset by (ox, oy).
  const pts = [
    [0.00, 0.00], // 0 WRIST
    [0.15, -0.05], [0.25, -0.15], [0.30, -0.25], [0.32, -0.33], // thumb chain
    [0.15, -0.15], [0.18, -0.30], [0.20, -0.40], [0.21, -0.48], // index
    [0.05, -0.17], [0.05, -0.33], [0.05, -0.45], [0.05, -0.55], // middle
    [-0.05, -0.15], [-0.08, -0.30], [-0.10, -0.40], [-0.12, -0.48], // ring
    [-0.15, -0.10], [-0.20, -0.22], [-0.22, -0.32], [-0.23, -0.40], // pinky
  ]
  return {
    handedness,
    score: 0.95,
    landmarks: pts.map(([dx, dy]) => ({
      x: ox + dx * scale,
      y: oy + dy * scale,
      z: 0,
    })),
  }
}

function fistHand(handedness: 'Left' | 'Right', ox: number, oy: number): FixtureHand {
  // All fingertips close to MCP → curled. Thumb sticks slightly out.
  const lm = flatHand(handedness, ox, oy, 0.15)
  // Pull index/middle/ring/pinky tips back toward the palm
  for (const tipIdx of [8, 12, 16, 20]) {
    lm.landmarks[tipIdx] = { ...lm.landmarks[tipIdx - 3] }  // tip → MCP-ish
  }
  return lm
}

export const FIXTURES: FixtureCase[] = [
  { name: 'empty', hands: [] },
  { name: 'single-right-flat', hands: [flatHand('Right', 0.5, 0.6)] },
  { name: 'single-left-flat',  hands: [flatHand('Left', 0.4, 0.5, 0.12)] },
  {
    name: 'two-hands-flat',
    hands: [flatHand('Right', 0.6, 0.5), flatHand('Left', 0.4, 0.5)],
  },
  {
    name: 'two-hands-fist-and-flat',
    hands: [fistHand('Right', 0.55, 0.6), flatHand('Left', 0.4, 0.5, 0.14)],
  },
  {
    name: 'low-score-hand-dropped',
    hands: [
      flatHand('Right', 0.5, 0.5),
      { ...flatHand('Left', 0.3, 0.3), score: 0.3 },  // below gate
    ],
  },
]
