#!/usr/bin/env bash
# Build libsafetensors_jni.so from this repo's Rust shim + JNI bridges.
# Requires: cargo (rustup), g++, JDK headers (jni.h).
set -euo pipefail
cd "$(dirname "$0")/.."   # bindings/java
export PATH="$HOME/.cargo/bin:$PATH"
JAVA_HOME="${JAVA_HOME:-$(dirname $(dirname $(readlink -f $(which javac))))}"

echo "== [1/3] cargo build --release (native/shim -> ../../../../safetensors, crate 0.9.0-dev.0) =="
cargo build --release --manifest-path native/shim/Cargo.toml
STATIC_LIB=native/shim/target/release/libnb_safetensors.a
test -f "$STATIC_LIB" || { echo "missing $STATIC_LIB"; exit 1; }

# NOTE: safetensors_bindings_jni.cpp (Java_io_nativebridge_*, old shim API
# nb_st_serialize/nb_st_free_str/...) is NOT linked: the live shim exports
# nb_st_free_serialize/nb_st_read_metadata/... and SafetensorsNative delegates
# to NativeSafetensorsJNI (safetensors_jni.cpp). Linking it fails by design.
echo "== [2/3] link JNI bridge =="
OUT=safetensors-native/src/main/resources/libsafetensors_jni.so
mkdir -p "$(dirname "$OUT")"
g++ -O2 -fPIC -shared -std=c++17 \
  -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -Inative/include \
  native/jni/safetensors_jni.cpp \
  "$STATIC_LIB" -lpthread -ldl -o "$OUT"
echo "== [3/3] verify =="
ls -lh "$OUT"
nm -D "$OUT" | grep -E " T Java_(ai_huggingface|io_nativebridge)" | head -5
echo "native build OK -> $OUT"
