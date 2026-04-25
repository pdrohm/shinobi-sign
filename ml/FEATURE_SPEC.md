# Feature-vector spec (v1)

Canonical 106-dim input to the seal classifier. **Both** `src/game/features.ts`
(runtime) and `ml/extract_features.py` (training) MUST produce byte-identical
vectors for the same input — drift silently breaks the trained model.

When you change anything here, change both files and bump `version` in the
exported weights JSON.

## Layout

| Range | Size | Content |
|---|---|---|
| `[0..41]` | 42 | Right-hand slot — 21 × (x,y), wrist-origin, max-abs-normalized |
| `[42..83]` | 42 | Left-hand slot — same transform |
| `[84..88]` | 5 | Right-hand finger-curl angles (thumb, index, middle, ring, pinky) |
| `[89..93]` | 5 | Left-hand finger-curl angles |
| `[94..97]` | 4 | Inter-hand geometry (wristDist, dx, dy, palmAxisDelta) |
| `[98..103]` | 6 | Pairwise fingertip distances between hands (5 same-finger + thumb→index cross) |
| `[104]` | 1 | `right_present` (0 or 1) |
| `[105]` | 1 | `left_present` (0 or 1) |
| total | **106** | |

## Per-hand normalization (Kazuhito recipe)

```
for i in 0..20:
    x_i ← (lm[i].x - lm[WRIST].x) / max_abs
    y_i ← (lm[i].y - lm[WRIST].y) / max_abs
where max_abs = max over all 21 points of max(|x - wrist.x|, |y - wrist.y|)
```

Z is dropped — monocular depth from MediaPipe is noisy on mobile and hurts
classification accuracy more than it helps.

All values are clamped to `[-1, 1]` before being written to the output vector.

## Finger curl angles

Per finger, sum of two joint angles (MCP→PIP and PIP→DIP) divided by `2π`.
Range: `[0, 1]`, where `0` = fully straight and `~0.5` = fully curled.

Thumb uses CMC / MCP / IP / TIP instead of MCP / PIP / DIP / TIP — MediaPipe
doesn't expose the equivalent of PIP for the thumb.

## Inter-hand features

Only populated when both hands are present; zero otherwise.

- `wristDist` = `‖R.wrist − L.wrist‖₂ / scale`, clamped to `[-5, 5]`. Here
  `scale = (wrist→middle-MCP of R + wrist→middle-MCP of L) / 2`.
- `dx`, `dy` = signed delta `R.wrist − L.wrist`, normalized by the same `scale`.
- `palmAxisDelta` = angle between the `wrist→middle-MCP` vectors of the two
  hands, divided by `π`, so the feature is in `[0, 1]`.

## Pairwise fingertip distances

Distances between the same-named fingertip on each hand, divided by the shared
`scale` used above:
`R.THUMB_TIP↔L.THUMB_TIP`, `…INDEX_TIP`, `…MIDDLE_TIP`, `…RING_TIP`,
`…PINKY_TIP`, plus one cross-finger: `R.THUMB_TIP↔L.INDEX_TIP`.

## Handedness assignment

MediaPipe's `handedness` ('Left' / 'Right') drives slot assignment:
- Slot 0 = 'Right' hand
- Slot 1 = 'Left' hand

If two hands come back with the same handedness (rare tracker glitch), the
higher-score hand wins the "correct" slot and the other takes the remaining
slot. If the same handedness appears three+ times, extra hands are dropped.

## Handedness + mirroring correctness check

Before trusting this pipeline, verify on device:
1. Raise your right hand, front camera. Debug HUD should read `R:0.9x`.
2. Raise your right hand, back camera. Debug HUD should read `R:0.9x`.
3. If either reads `L:…` the mirror wiring is wrong and seal rules that
   distinguish Left/Right hand will misfire. Fix at capture, not in post.
