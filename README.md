# Shinobi Signs

Shinobi Signs is a mobile game/prototype that turns Naruto-style hand seals into a realtime camera interaction loop. The app watches the player’s hands through the front camera, detects MediaPipe hand landmarks on-device, classifies seal poses, tracks jutsu sequences, and presents the result as a game system with chakra, cooldowns, unlocks, calibration, and visual feedback.

The project is intentionally built as a product, not just a computer-vision demo. The core question is not "can we detect hands?" but "can we make seal recognition fast, readable, personalizable, and fun enough to sustain a game loop on a phone?"

## Product Summary

The player opens `/jutsu`, forms hand seals in front of the camera, and the app tries to recognize them in sequence. If the sequence matches a known jutsu and the player has enough chakra and no active cooldown, the jutsu fires.

The app also includes:

- `/tracker`: raw hand-tracking and transform debugging screen
- `/catalog`: jutsu collection and unlock progression
- `/calibrate`: user-specific seal correction flow
- `/capture`: developer-only dataset recorder that exports NDJSON
- `/onboarding`: first-run tutorial

## Business Intent

The business idea behind the app is a lightweight camera-native game with strong fan fantasy, low input friction, and clear retention hooks.

- The fantasy is strong: "perform the seals, release the jutsu."
- The input is accessible: no controller, no wearables, no server dependency.
- The loop is readable: detect seal, build sequence, fire effect, spend chakra, wait on cooldown, unlock catalog entries.
- The progression is persistent: jutsus, calibration data, cooldown state, chakra pool, and onboarding are stored locally.
- The offline-first design reduces operational cost and shortens iteration time.

This makes the project useful both as:

- a shippable niche mobile game concept
- a technical showcase for on-device CV + realtime React Native rendering
- a foundation for later monetization or expansion through cosmetics, training modes, challenges, or multiplayer

## Product Decisions

- The app is themed around shinobi hand signs because that interaction maps naturally onto hand-pose recognition.
- The core UX is front-camera portrait mode because it is the most intuitive "self-view" interaction for players.
- The game is built around short recognition sequences instead of free-form gesture control because discrete seals are easier to explain, validate, and tune.
- The app uses chakra, cooldowns, and unlocks because recognition alone is not enough to create replay value.
- Calibration exists because a purely generic classifier is not robust enough across different hand shapes, finger mobility, and camera habits.
- The catalog and onboarding are first-class routes because the project is meant to feel like a product, not a single demo screen.

## Technical Summary

At runtime, the system is:

1. VisionCamera streams frames.
2. A native Nitro plugin sends frames into MediaPipe Hand Landmarker.
3. Native code returns upright normalized landmarks plus handedness and frame dimensions.
4. The React Native layer classifies the hand pose into a seal.
5. A temporal smoother stabilizes noisy per-frame predictions.
6. A jutsu matcher consumes the seal stream and checks sequence progress.
7. A Skia overlay renders the skeleton and HUD on top of the preview.
8. Game state decides whether a jutsu can fire based on chakra and cooldown rules.

## Architecture

### App Layer

`src/app/` contains Expo Router screens and product flows.

- `index.tsx`: home/menu
- `jutsu.tsx`: main gameplay screen
- `tracker.tsx`: landmark and transform diagnostics
- `catalog.tsx`: unlock browser
- `calibrate.tsx`: user calibration
- `capture.tsx`: developer dataset capture
- `onboarding.tsx`: first-run education

### Domain Layer

`src/game/` contains the game and ML logic.

- `useHandDetector.ts`: generic camera + hand detection hook
- `useHandSignDetector.ts`: gameplay-aware detection hook with sequence, cooldown, chakra, and unlock state
- `HandLandmarkOverlay.tsx`: Skia projection and landmark rendering
- `JutsuOverlay.tsx`: HUD, feedback, shake, flash, and accessibility-aware effects
- `jutsus.ts`: seals, jutsu catalog, rule classifier, calibration fallback, matcher, smoother
- `features.ts`: canonical 106-dim feature extraction contract
- `classifier.ts`: runtime MLP inference in pure TypeScript
- `personalization.ts`: per-user kNN override layer
- `capture.ts`: NDJSON capture schema and export helpers
- `storage.ts`: AsyncStorage persistence

### Native CV Layer

`packages/react-native-hand-signs/` is a local React Native package that bridges VisionCamera to MediaPipe.

- Swift on iOS
- Kotlin on Android
- Nitro module interface exposed to JS
- synchronous `detect(frame)` API for frame-processor use

Native output contract:

- up to 2 hands
- 21 landmarks per hand
- normalized upright coordinates
- handedness label and score
- upright frame width and height
- monotonic timestamp

## Recognition Stack

The recognition stack is intentionally layered instead of relying on one model.

### 1. Hand Detection

MediaPipe Hand Landmarker runs in video mode on-device. This gives the app stable 21-point landmarks per hand without requiring a network connection.

### 2. Rule-Based Seal Classification

`src/game/jutsus.ts` contains deterministic geometry rules for obvious seals. This is the cheapest and most explainable layer.

Why it exists:

- zero model dependency
- easy to debug
- fast on every frame
- useful as fallback even if learned models regress

### 3. Calibration-Aware kNN

The legacy gameplay classifier supports user calibration through `/calibrate`. It stores examples and uses nearest-neighbor matching when rules are weak.

Why it exists:

- different hands produce different landmark geometry
- some seals are easy for one person and weak for another
- user correction improves accuracy without retraining a global model

### 4. Feature-Based MLP Runtime

The codebase also contains a more structured 106-dimensional feature pipeline and a pure-TS MLP runtime classifier in `src/game/classifier.ts`.

This is designed for:

- deterministic feature parity between training and runtime
- cheap inference on the frame thread
- future migration from rule-first logic to learned classification

### 5. User Personalization Layer

`src/game/personalization.ts` adds a per-user kNN override on top of the MLP result. It only overrides when the user sample is close enough and the model is not already highly confident.

This is a deliberate product decision: personalization should improve edge cases, not destabilize the base classifier.

### 6. Temporal Smoothing

Frame-by-frame classification flickers. `ClassificationSmoother` reduces unstable transitions by using a short weighted window before emitting a seal.

This exists because a game input system must be stable, not merely accurate on isolated frames.

## Feature Engineering Decisions

The current feature system is opinionated.

- It uses a 106-dimensional vector, not raw pixel data.
- It normalizes each hand around the wrist to remove translation.
- It scales by per-hand geometry to reduce size variance.
- It drops `z` from the canonical MLP feature vector because monocular depth is noisy on phones.
- It keeps handedness-aware slot assignment so left and right hands stay semantically consistent.
- It includes inter-hand geometry because many seals are defined by two-hand relationships, not single-hand shapes alone.

The old calibration path still uses a 126-dimensional raw landmark vector for compatibility with the earlier kNN flow. The newer `features.ts` path is the cleaner long-term representation.

## Camera and Rendering Decisions

### VisionCamera

VisionCamera v5 is used because the project needs:

- realtime frame access
- native output control
- worklet-compatible frame processing
- good React Native integration

### Native Plugin Instead of JS-Only CV

The hand detector is native because JS-only CV at this latency budget would be too slow and too unstable on real devices.

### Skia Overlay

Skia is used for the skeleton and HUD overlays because:

- it renders efficiently on top of the preview
- it gives precise control over landmark drawing
- it is a better fit than generic React views for high-frequency graphics

### Canonical Coordinate Pipeline

The overlay pipeline is:

1. native landmarks in upright normalized image space
2. optional debug-only transform overrides
3. mirror exactly once for front preview when needed
4. map into the actual cover-fit preview rect
5. render in Skia canvas space

This matters because front-camera mirroring, orientation, and cover-crop are easy to get wrong, and a wrong transform makes a correct detector look broken.

## Game System Decisions

The game loop is intentionally simple and readable.

- Jutsus are explicit sequences of seal IDs.
- Each jutsu has a chakra cost.
- Each jutsu has a cooldown.
- First successful execution unlocks the jutsu in the catalog.
- The HUD always shows the current seal, confidence, target sequence progress, and active jutsu state.

This is a good first product loop because it converts CV output into a familiar resource system instead of leaving the player with raw recognition data.

## Data and Training Workflow

The repo contains an offline training pipeline under `ml/`.

High-level flow:

1. Use `/capture` in development to collect labeled samples.
2. Export NDJSON from the device.
3. Run Python training scripts in `ml/`.
4. Export model weights and evaluation reports.
5. Load the weights into the runtime TS classifier.

Important training principles:

- leave-one-subject-out evaluation matters more than random split accuracy
- runtime and training feature extractors must stay in sync
- dataset schema is landmark-first, not image-first
- the project is optimized for on-device inference, not for large-server training

See [ml/README.md](/Users/pedrohm/Documents/Pedro/codes/rn/naruto-sign/ml/README.md) for the ML workflow details.

## Persistence

The app stores gameplay and personalization data locally with AsyncStorage.

Persisted state includes:

- onboarding completion
- calibration samples
- user kNN samples
- unlocked jutsus
- chakra pool
- active cooldown timestamps

This is a deliberate offline-first decision. The app should remain usable without auth, backend infra, or network availability.

## Accessibility and UX Decisions

The project treats accessibility as part of the product, not cleanup work.

- reduced-motion support disables shake and flash intensity
- screen-reader labels exist on major interactive HUD elements
- accessibility announcements are used on jutsu fire
- onboarding explains the interaction model instead of assuming prior fandom knowledge

## Why This Stack

- `Expo` and `Expo Router`: fast iteration, route-based product structure
- `React Native`: shared mobile UI with native extension points
- `VisionCamera`: realtime camera pipeline
- `Nitro Modules`: low-overhead native bridge for per-frame inference
- `MediaPipe`: strong commodity hand landmark detection
- `Skia`: fast custom overlays
- `AsyncStorage`: simple local persistence

This stack is a tradeoff toward speed of iteration and on-device performance, not toward maximal platform abstraction.

## Setup

### Requirements

- Node / npm or yarn
- Xcode for iOS builds
- Android Studio for Android builds
- CocoaPods for iOS native dependencies
- physical device strongly recommended for camera testing

### Install

```bash
npm install
cd ios && pod install && cd ..
```

The project depends on the bundled MediaPipe model:

- `assets/models/hand_landmarker.task`

If native build steps are regenerated, ensure the model is still wired into the host app and native package as documented in `packages/react-native-hand-signs/README.md`.

### Run

```bash
npm run ios
npm run android
npm run start
```

## Scripts

- `npm run start`: start Expo dev server
- `npm run ios`: run iOS build
- `npm run android`: run Android build
- `npm run build:scripts`: compile auxiliary Node scripts
- `npm run fixtures:gen`: generate runtime fixtures
- `npm run verify:parity`: verify Python and TS feature parity
- `npm run test:runtime`: run runtime-side script tests
- `npm run test:all`: runtime tests + parity verification
- `npm run validate:ndjson`: validate exported capture data

## Current State

What is already implemented:

- native hand landmark detection
- realtime skeleton overlay
- gameplay screen with jutsu matching
- chakra and cooldown systems
- unlockable jutsu catalog
- onboarding
- calibration flow
- developer capture/export flow
- offline ML training scaffolding
- runtime MLP and personalization building blocks

What is intentionally not finished yet:

- full production-trained learned classifier as the only default path
- richer VFX and audio content
- multiplayer or backend-driven features
- store packaging polish

## Repo Map

```text
.
├── assets/
├── docs/
├── ml/
├── packages/
│   └── react-native-hand-signs/
├── src/
│   ├── app/
│   └── game/
├── plugins/
└── scripts/
```

## Read This Next

- [docs/roadmap.md](/Users/pedrohm/Documents/Pedro/codes/rn/naruto-sign/docs/roadmap.md): project status and priorities
- [ml/README.md](/Users/pedrohm/Documents/Pedro/codes/rn/naruto-sign/ml/README.md): offline training flow
- [packages/react-native-hand-signs/README.md](/Users/pedrohm/Documents/Pedro/codes/rn/naruto-sign/packages/react-native-hand-signs/README.md): native hand detector package

## One-Sentence Summary

Shinobi Signs is an offline-first React Native game that uses VisionCamera, a native MediaPipe bridge, feature-based seal classification, and a Skia overlay to turn Naruto-style hand seals into a realtime mobile gameplay loop.
