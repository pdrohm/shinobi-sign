cmake_minimum_required(VERSION 3.22.1)
project(HandSigns)

set(CMAKE_CXX_STANDARD 20)
set(PACKAGE_NAME HandSigns)

add_library(${PACKAGE_NAME} SHARED src/main/cpp/cpp-adapter.cpp)

# VisionCamera ships a prefab so we can depend on native VC types
find_package(react-native-vision-camera REQUIRED CONFIG)
find_package(ReactAndroid REQUIRED CONFIG)
find_package(fbjni REQUIRED CONFIG)

# Nitrogen autolinking for C++/JNI
include(${CMAKE_SOURCE_DIR}/../nitrogen/generated/android/HandSigns+autolinking.cmake)

target_link_libraries(
  ${PACKAGE_NAME}
  android
  log
  ReactAndroid::reactnative
  fbjni::fbjni
  react-native-vision-camera::VisionCamera
)
