require 'json'
package = JSON.parse(File.read(File.join(__dir__, 'package.json')))

Pod::Spec.new do |s|
  s.name         = 'react-native-hand-signs'
  s.module_name  = 'HandSigns'
  s.version      = package['version']
  s.summary      = package['description']
  s.homepage     = 'https://github.com/ph/react-native-hand-signs'
  s.license      = 'MIT'
  s.authors      = { 'PH' => 'ph@example.com' }
  s.platforms    = { :ios => '13.0' }
  s.source       = { :git => 'https://github.com/ph/react-native-hand-signs.git', :tag => s.version.to_s }

  s.source_files = 'ios/**/*.{swift,h,m,mm}'
  # Ship the MediaPipe hand landmark model inside the app bundle so the
  # Swift plugin can find it via Bundle.main.path(forResource:ofType:).
  s.resources   = 'ios/*.task'

  # Nitrogen-generated autolinking — must run BEFORE add_nitrogen_files
  load 'nitrogen/generated/ios/HandSigns+autolinking.rb'
  add_nitrogen_files(s)

  # Pinning to 0.10.21 — later versions have broken XCFramework/Podspec
  # linking (see google-ai-edge/mediapipe#6258). Bump only after verifying.
  s.dependency 'MediaPipeTasksVision', '0.10.21'
  s.dependency 'VisionCamera'
  s.dependency 'NitroModules'
  s.dependency 'React-Core'
end
