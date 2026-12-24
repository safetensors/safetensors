#!/usr/bin/env bash
# Build + install org.bytedeco:safetensors{-native}:0.9.0-1.5.14 to ~/.m2
set -euo pipefail
cd "$(dirname "$0")/.."
mvn -q clean install -DskipTests
echo "== artifacts =="
ls -lh safetensors/target/*.jar safetensors-native/target/*.jar
