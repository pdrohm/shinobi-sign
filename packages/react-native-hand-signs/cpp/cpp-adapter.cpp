#include <fbjni/fbjni.h>
#include "HandSignsOnLoad.hpp"

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  return facebook::jni::initialize(vm, []() {
    margelo::nitro::handsigns::initialize(vm);
  });
}
