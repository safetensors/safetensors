#!/usr/bin/env bash
# Compile/run the examples in examples/ against the installed jars.
# Usage: scripts/run-examples.sh [CompressParityExample|CompressExactExample|BenchLoadExample <mode> <threads> [file]]
set -euo pipefail
cd "$(dirname "$0")/.."
CP="safetensors/target/classes:safetensors-native/target/classes:$(cat /tmp/parity_cp.txt 2>/dev/null || true)"
export LD_LIBRARY_PATH="/home/muller/.javacpp/cache/cuda-redist-13.3-9.25-1.5.14-GA-1.0-linux-x86_64.jar/org/bytedeco/cuda/linux-x86_64:/home/muller/.javacpp/cache/pytorch-2.16.0-1.5.14-linux-x86_64-gpu.jar/org/bytedeco/pytorch/linux-x86_64-gpu:${LD_LIBRARY_PATH:-}"
mkdir -p /tmp/st_examples
javac -cp "$CP" -d /tmp/st_examples examples/CompressParityExample.java examples/CompressExactExample.java examples/BenchLoadExample.java
case "${1:-CompressParityExample}" in
  CompressParityExample)  java -cp "/tmp/st_examples:$CP" CompressParityExample ;;
  CompressExactExample)   java -cp "/tmp/st_examples:$CP" CompressExactExample ;;
  BenchLoadExample)       shift; java -cp "/tmp/st_examples:$CP" BenchLoadExample "$@" ;;
esac
