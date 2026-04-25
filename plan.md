# Naruto Hand-Sign Recognition — Implementation Plan

Ground truth for the recognition-pipeline rebuild. Every change lands
behind a dev flag so the current rule-based classifier keeps working
until the replacement is validated.

## Goal

Replace the rule-based seal classifier with a tiny MLP trained on a
hybrid feature vector (normalized landmarks + engineered geometry), run
on the VisionCamera worklet as a pure-JSI forward pass, with a dedicated
`None` class, temperature-scaled softmax rejection, and EMA + N-of-M
temporal smoothing. Validate with leave-one-subject-out.

## Why this approach

- 4 of 13 seals (Ox/Hare/Dragon/Horse) are currently rule-stubs — they
  are the hardest to hand-code and the exact cases a model solves for
  the same cost as the easy ones.
- The confusable pairs (Tiger/Ram, Snake/Bird/Dragon, Monkey/Dog,
  Ox/Horse, Rat/Hare) each have a clear distinguishing feature; a model
  with engineered features captures them better than brittle thresholds.
- Static held poses → single-frame classification + smoothing beats
  temporal models (literature-standard for gesture recognition).
- `None` class + temperature-scaled softmax threshold (Guo et al. 2017)
  is the canonical production rejection pattern, vs. the current
  arbitrary 0.55 floor.
- 5.7K-param MLP fits trivially into the frame-processor worklet as a
  hand-coded JS forward pass — no runtime dep, no bundle bloat.

## Scope of change

**Kept**: MediaPipe native plugin, VisionCamera v5 frame processor,
`JutsuMatcher` dwell/sequence logic, AsyncStorage persistence, HUD/
overlay UI.

**Changed**:
- Normalization: wrist-origin + max-abs-coord (Kazuhito scheme) instead
  of divide-by-wrist-to-middle-MCP distance.
- Classifier: MLP replaces rules as primary; rules become sanity vetoes
  for the top-3 confusion pairs only.
- Smoothing: EMA-on-softmax + N-of-M vote replaces 50%-of-5 mode.
- Rejection: `None` class + temperature-scaled threshold replaces 0.55.
- Calibration: personalized post-correction on top of the base model,
  not a weak-rule fallback.
- Handedness/mirror handling: verified and fixed if broken.

## Phases

### Phase 1 — Preflight (½ day)
**Deliverable**: mirror + handedness verified, hand-presence gate live.

- Add per-hand handedness + score display to the debug HUD.
- Add a `handConfidenceGate(minScore = 0.5)` applied to
  `result.hands` before classification, so low-confidence phantom hands
  never enter the pipeline.
- Verify: raise a known right hand on the front camera; the HUD must
  show `R:0.9x`. Repeat on back camera. If wrong, flip the frame at
  capture (for front camera) — do not hack handedness in post.
- Zero behavior change to the classifier, kept for bisection safety.

### Phase 2 — Data capture tool (1 day)
**Deliverable**: dev-only screen that writes NDJSON samples for any
class, with metadata to support LOSO splits later.

- Route: `/capture` (behind `__DEV__`), picks class from a grid.
- Each sample = 1 line of NDJSON with:
  `{ts, subject, camera, class, hands: [{handedness, score, landmarks: [{x,y,z}×21]}] }`
- Streaming mode (5 Hz while held) + snapshot mode (tap once = one
  sample).
- Export via share-sheet to export the `.ndjson` off-device.
- Include a "None" capture mode that records in-between hand motions.

### Phase 3 — Collect initial dataset (2 calendar days)
**Deliverable**: `v0.ndjson` with ~5k samples.

- 300 samples/class × 14 classes (13 seals + `None`) yourself first.
- ≥500 `None` samples from adversarial in-between motions.
- Mix: front/back camera, 3 lighting conditions, 3 distances.
- If 2–3 friends are available for 30 min each, include them now —
  LOSO is only meaningful with ≥2 subjects.

### Phase 4 — Train and validate (1 day)
**Deliverable**: `model.json` with weights + temperature constant +
metrics report (confusion matrix, per-class P/R/F1, LOSO macro-F1,
ECE).

- Python notebook under `ml/` (not tracked if heavy deps).
- Feature extraction identical to runtime: wrist-origin + max-abs
  scale, drop z, then 10 finger-extension angles + 4 inter-hand +
  6 pairwise fingertip distances + 2 presence flags.
- Architecture: 106 → 128 → 64 → 14 (ReLU, dropout 0.3).
- Train: Adam, lr 1e-3, 50 epochs, early-stop on val loss.
- Temperature scaling on held-out val.
- Export weights as JSON: `{W1,b1,W2,b2,W3,b3,T}` as Float32Array-safe.
- Gate: LOSO macro-F1 ≥ 0.85 on v0 before integrating. If below, the
  confusion matrix names the problem — iterate features.

### Phase 5 — Integrate into app (1–2 days)
**Deliverable**: new classifier live behind a dev toggle, old rules
available as A/B control.

- `src/game/classifier.ts`: pure-TS forward pass over the exported
  weights. Target latency: <1 ms at 30fps on the worklet.
- `src/game/features.ts`: shared feature extraction code used by both
  the app and the training Python exporter (via a JSON spec file if
  needed).
- Hook up `classifyWithMLP(result.hands)` → replaces `classifyBlended`
  as primary when the `useMLP` flag is on.
- Add EMA-on-softmax + N-of-M vote smoother alongside the existing
  `ClassificationSmoother` (swapped in behind the flag).
- Debug overlay: top-3 classes with probability bars + current EMA state.
- A/B toggle in tracker HUD.

### Phase 6 — Hardening (2 days)
**Deliverable**: production-quality classifier.

- Inspect confusion matrix from Phase 4; add ≤3 sanity-rule vetoes for
  the worst pairs (e.g. Monkey/Dog fist-vs-flat check).
- Expand dataset to 1000 samples/class across ≥5 subjects; retrain.
- Latency profiling + p95 logging.
- Acceptance gate:
  - LOSO macro-F1 ≥ 0.90.
  - Per-class recall ≥ 0.85 for all 13 seals.
  - No off-diagonal cell > 5%.
  - `None` class: precision ≥ 0.90 at recall ≥ 0.80.
  - Label flicker ≤ 1/sec on held-pose videos.
  - Classifier p95 latency < 5 ms on Pixel-6-class hardware.

### Phase 7 — Personalized calibration (1 day)
**Deliverable**: per-user adaptation on top of base model.

- Rework kNN calibration to run AFTER the MLP, not as a fallback:
  - If nearest user-sample distance < δ AND the neighbor disagrees
    with the MLP's top-1, neighbor wins.
  - Otherwise MLP wins.
- Existing calibration UX is kept; semantics improve.

## Validation strategy (cross-cutting)

Every release candidate must pass:

1. **Confusion matrix** (14×14 including None).
2. **LOSO** macro-F1 reported separately from random-split F1.
3. **Per-class precision/recall/F1**.
4. **ROC curve for the `None` class** — threshold tuned, not guessed.
5. **ECE before/after temperature scaling** — target < 2%.
6. **Per-subject recall** — flag outliers, often hand-size issues.
7. **Mobile**: p50/p95 classifier latency, end-to-end frame budget, FPS.
8. **Held-pose flicker test**: record a 30-second held pose, count
   label changes — target ≤ 1/sec.

## Failure-mode mitigations

| Mode | Mitigation |
|---|---|
| Confusion-pair hot spot | Per-pair sanity veto post-classifier |
| Mirror/handedness broken | Flip at capture for front camera |
| Held-pose flicker | Lower EMA α, raise vote ratio, raise threshold |
| Occluded/out-of-frame | Hand-score gate at step 3, no imputation |
| One-hand variants | Zero-pad missing, presence flag; train augmentations |
| Overfitting to self | LOSO measures this; add subjects |
| Landmark jitter | Trust MediaPipe's internal One-Euro; add EMA on coords only if profiling confirms |

## Commit discipline

- One commit per phase step, green checkpoint at each phase boundary.
- The old rule classifier stays in the repo until Phase 6 acceptance
  gate passes — bisection safety.
- Weights exports live under `src/game/weights/` as versioned JSON
  blobs (`model.v1.json`, etc.) and are shipped with the app bundle.

## Out of scope

- Dynamic gesture recognition (LSTM/TCN over time windows) — for
  motion-based jutsus, future work.
- Image-based classification (YOLOX / CNN on cropped hand) — heavier,
  no benefit over landmarks for this task.
- Server-side inference or cloud ML — keep everything on-device.
