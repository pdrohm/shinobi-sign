/**
 * Expo config plugin for `react-native-hand-signs`.
 *
 * Runs at `npx expo prebuild` time and makes sure the native android project
 * has the two things the MediaPipe plugin needs to work:
 *
 *   1. `noCompress 'task', 'tflite'` inside the app-level
 *      `android/app/build.gradle` `androidResources { }` block.
 *      MediaPipe mmap's the packed `.task` model at runtime, and AAPT
 *      compression breaks that mapping (crash on first `detectForVideo`).
 *
 *   2. The model file copied from `assets/models/hand_landmarker.task`
 *      into `android/app/src/main/assets/hand_landmarker.task` so that
 *      `BaseOptions.setModelAssetPath("hand_landmarker.task")` resolves
 *      at runtime.
 *
 * iOS needs no plugin changes: the library podspec already ships the
 * model via `s.resources` and the camera permission is declared in
 * `app.json`'s `ios.infoPlist.NSCameraUsageDescription`.
 */

const fs = require('node:fs')
const path = require('node:path')
const {
  withAppBuildGradle,
  withDangerousMod,
} = require('@expo/config-plugins')

const SOURCE_MODEL = path.join('assets', 'models', 'hand_landmarker.task')
const ANDROID_ASSET_REL = path.join('app', 'src', 'main', 'assets', 'hand_landmarker.task')
const NO_COMPRESS_LINE = `        noCompress 'task', 'tflite'`

/**
 * Inject `noCompress 'task', 'tflite'` into the app-level build.gradle's
 * `androidResources { }` block. Idempotent — re-running the plugin won't
 * add a duplicate line.
 */
function injectNoCompress(contents) {
  if (contents.includes("noCompress 'task'") ||
      contents.includes('noCompress "task"')) {
    return contents
  }
  // Match `androidResources {` on its own line (with any leading whitespace)
  // and inject immediately after it.
  const rx = /(androidResources\s*\{\s*\n)/
  if (!rx.test(contents)) {
    throw new Error(
      'with-hand-signs: could not find `androidResources { ... }` block ' +
      'in android/app/build.gradle — Expo template changed?'
    )
  }
  return contents.replace(rx, `$1${NO_COMPRESS_LINE}\n`)
}

module.exports = function withHandSigns(config) {
  // 1. Patch app build.gradle with noCompress for the packed MP models.
  config = withAppBuildGradle(config, (c) => {
    if (c.modResults.language !== 'groovy') {
      throw new Error(
        `with-hand-signs: expected Groovy build.gradle, got ${c.modResults.language}`
      )
    }
    c.modResults.contents = injectNoCompress(c.modResults.contents)
    return c
  })

  // 2. Copy the MediaPipe model into the generated android assets dir.
  config = withDangerousMod(config, [
    'android',
    (c) => {
      const projectRoot = c.modRequest.projectRoot
      const platformProjectRoot = c.modRequest.platformProjectRoot
      const src = path.resolve(projectRoot, SOURCE_MODEL)
      const dest = path.resolve(platformProjectRoot, ANDROID_ASSET_REL)

      if (!fs.existsSync(src)) {
        throw new Error(
          `with-hand-signs: missing model at ${src}. ` +
          `Download from MediaPipe's hand_landmarker URL and commit it.`
        )
      }
      fs.mkdirSync(path.dirname(dest), { recursive: true })

      // Skip the copy if an identical file is already there — avoids
      // unnecessary gradle invalidation on repeated prebuilds.
      const srcSize = fs.statSync(src).size
      const destExists = fs.existsSync(dest)
      const destSize = destExists ? fs.statSync(dest).size : -1
      if (!destExists || destSize !== srcSize) {
        fs.copyFileSync(src, dest)
      }
      return c
    },
  ])

  return config
}
