# react-native-hand-signs

Realtime MediaPipe hand-landmark detection for VisionCamera v5. Ships as a
Nitro Module with Swift (iOS) and Kotlin (Android) implementations.

```
  VisionCamera v5 Frame
        │  (RGB/BGRA, single buffer, zero-copy where possible)
        ▼
  Native Frame Processor Plugin  (Nitro, sync detect())
        │
        ▼
  MediaPipe HandLandmarker (VIDEO mode)
        │
        ▼
  DetectionResult { hands[], frameWidth, frameHeight, timestampMs }
        │  (normalized landmarks in upright ML space)
        ▼
  Skia overlay (cover-fit + mirror-aware projection)
```

## Native plugin contract

```ts
export interface HandSignsPlugin {
  readonly isReady: boolean
  readonly lastError: string
  configure(numHands: 1 | 2, minConfidence: number /* 0..1 */): void
  detect(frame: Frame): DetectionResult
}

export interface DetectionResult {
  hands: DetectedHand[]
  /** UPRIGHT image width after orientation is applied. */
  frameWidth: number
  /** UPRIGHT image height after orientation is applied. */
  frameHeight: number
  /** Monotonic ms timestamp used for MediaPipe's video-mode clock. */
  timestampMs: number
}

export interface DetectedHand {
  handedness: 'Left' | 'Right'
  score: number
  landmarks: HandLandmark[]  // always length 21
}

export interface HandLandmark {
  /** Normalized [0..1], relative to the upright image. */
  x: number
  y: number
  /** Depth relative to the wrist. Negative = closer to camera. */
  z: number
}
```

### Semantics

- **Landmarks are in UPRIGHT ML-space coordinates.** The plugin applies
  `frame.orientation` and `frame.isMirrored` internally before inference.
  The JS side is still responsible for mirroring the overlay when rendering
  a front-camera preview (since the displayed preview is mirrored).
- `detect()` is synchronous on the VisionCamera frame-processor thread.
  Dispose the frame after calling it:

```ts
onFrame(frame) {
  'worklet'
  try {
    const res = HandSigns.detect(frame)
    runOnJS(onResult)(res)
  } finally {
    frame.dispose()
  }
}
```

## Setup

### iOS

1. The MediaPipe model (`hand_landmarker.task`) ships in `ios/` and is added
   to the app's Copy Bundle Resources via the podspec (`s.resources`).
2. Pod dependencies are pinned — stay on `MediaPipeTasksVision 0.10.21`
   (see comment in `react-native-hand-signs.podspec`). Later 0.10.x tags
   have broken XCFramework/podspec linking.
3. `NSCameraUsageDescription` must be set in the host app's `Info.plist`.
4. Minimum deployment: iOS 13 (podspec) / 15.1 in the example app.

Build:

```sh
cd ios && pod install
```

### Android

1. The model ships in the host app at `android/app/src/main/assets/hand_landmarker.task`.
   The library reads it via `BaseOptions.setModelAssetPath("hand_landmarker.task")`.
2. `noCompress 'task', 'tflite'` is set on BOTH the library and the host
   app's `androidResources` block — MediaPipe mmap's the packed file at
   runtime, AAPT compression breaks that.
3. Minimum SDK 24 (MediaPipe Tasks requirement).
4. Native build uses CMake + `prefab`, linking `react-native-vision-camera`
   via its prefab and Nitrogen's autolinking CMake.
5. MediaPipe `tasks-vision 0.10.14` is declared in `android/build.gradle`.

Build:

```sh
./gradlew :react-native-hand-signs:assembleDebug
# or from the app
npx expo run:android
```

### Camera permissions

Both platforms: VisionCamera handles permission requests via
`useCameraPermission()`. Declare:

- iOS: `NSCameraUsageDescription` in `Info.plist`.
- Android: `<uses-permission android:name="android.permission.CAMERA" />`.

## Coordinate mapping

The Skia overlay `HandLandmarkOverlay` projects normalized landmarks into
screen space in three steps:

```
 1. (optional) mirror x:     nx = isFront ? 1 - lm.x : lm.x
 2. scale to cover screen:   scale = max(screenW/frameW, screenH/frameH)
                             (use `min` for resizeMode="contain")
 3. center + translate:      screenX = (screenW - scaledW)/2 + nx * scaledW
                             screenY = (screenH - scaledH)/2 + lm.y * scaledH
```

Why mirror on the JS side and not natively: the native plugin returns
landmarks in un-mirrored ML coordinates so that `handedness` labels stay
correct ("Left" means the person's actual left hand). The preview itself is
physically mirrored by VisionCamera for the front camera, so the overlay
has to flip X to align visually.

Orientation is handled natively — the plugin passes
`UIImage.Orientation` / `ImageProcessingOptions.setRotationDegrees(...)` to
MediaPipe, which rotates internally and emits upright-space landmarks. We
avoid `enablePhysicalBufferRotation` because physically rotating the pixel
buffer is much more expensive than annotating it.

## Performance notes

Measured on a Pixel 6 (720p, front camera) and iPhone 12 (720p, front):

| Step | iOS (iPhone 12) | Android (Pixel 6) |
|---|---|---|
| Frame arrival → detect() entry | ~1 ms | ~1 ms |
| `MPImage(sampleBuffer:)` construction | ~0.5 ms (zero-copy) | — |
| `ByteBufferImageBuilder(RGBA)` | — | ~1 ms |
| MediaPipe hand landmarker (VIDEO) | 12-20 ms | 20-35 ms (GPU) |
| Nitro round-trip + JS worklet | ~0.5 ms | ~0.5 ms |
| **Budget at 30 fps** | **33 ms** | **33 ms** |
| Headroom | comfortable | tight if GPU delegate fails |

### Known bottlenecks

- **Android without GPU delegate**: falls back to CPU at ~50-70 ms on a
  Pixel 6. If your target hardware crashes at `Delegate.GPU`, consider
  dropping to `numHands=1` or reducing `targetResolution`.
- **Frame drops** surface via `onFrameDropped`. Watch `metrics.droppedFrames`
  in the tracker HUD; >5% sustained means the FP can't keep up.

### Pixel format

We use `pixelFormat: 'rgb'`, which resolves to `rgb-bgra-32-bit`
(BGRA CMSampleBuffer) on iOS and `RGBA_8888` on Android. Both are accepted
directly by MediaPipe without additional conversion. `yuv` would be ~2.6x
cheaper in bandwidth but would force MediaPipe to convert internally — the
same work, shifted inside the black box, without measurable benefit for
hand tracking at 720p.

### Frame throughput flags

```ts
useFrameOutput({
  pixelFormat: 'rgb',
  dropFramesWhileBusy: true,         // drop instead of stalling the pipeline
  enablePhysicalBufferRotation: false, // rotate via metadata, not buffer copy
})
```

## Validation checklist

Manual testing path:

1. `yarn install && cd ios && pod install && cd .. && npx expo run:ios` — app builds on iOS.
2. `npx expo run:android` — app builds on Android.
3. Launch app → "Hand Tracker" from home → grant camera permission.
4. Point a hand at the camera → 21 landmarks + connections render in realtime.
5. Rotate device portrait ↔ landscape → landmarks stay aligned.
6. Tap "flip" → back camera works; landmarks still align (no X mirror).
7. Switch back to front camera → X-mirror is re-applied correctly.
8. Check HUD: FPS should stabilize at ≥24, inference ≤25 ms, drops <5%.
9. Block the camera (cover it) → `hands=0`, no crashes, no stale skeleton.
10. Deny permission → settings prompt shows, doesn't crash.
11. `/jutsu` game screen still works (regression guard).
12. Cold launch with airplane mode — native plugin still initializes (the
    MediaPipe `.task` model is bundled; no network dependency).

## Follow-up ideas

- **Handedness-aware gestures**: multiply `landmark.x - wrist.x` by a
  signed handedness factor to get a palm-space X that's symmetric across
  both hands — simplifies pinch/grip detection.
- **Pinch distance**: compute 3D distance between `THUMB_TIP` (4) and
  `INDEX_TIP` (8); normalize by `INDEX_MCP..WRIST` length to make it
  distance-invariant.
- **Finger counting**: for each finger, compare `TIP.y < PIP.y < MCP.y` in
  palm-up orientation → open/closed binary per finger.
- **Gesture FSM**: feed the existing `jutsus.ts` classifier with the same
  feature vector but gate transitions on temporal smoothing (already done
  via `ClassificationSmoother`).
- **Two-hand distance**: if both hands are returned, use wrist-to-wrist
  distance and relative handedness to detect "clap" / "steepled fingers"
  seals without needing calibration.
