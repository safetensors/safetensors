# safetensors Java bindings

Java/JNI bindings for the Rust `safetensors` crate (this fork, `main` = upstream
`0.9.0-dev.0` @ `8265111`), fused with JavaCPP PyTorch (`2.16.0-1.5.14`):
full transpiled-crate API in `ai.huggingface.safetensors.SafeTensors`
(`loadFile(enableFast=true)` default fast loader, `loadFileFast(threads=8)`),
`acceleration.FastSafeLoader` (parallel pread), 1:1 `compressed-tensors`
replication in `compress.CompressedTensors`, the custom
`org.bytedeco.pytorch.data.safetensors` replica package, and
`SafetensorsRouter` (transpiled / replica / fast backends).

See [doc/USAGE.md](doc/USAGE.md). Build: `scripts/build-native.sh` then
`scripts/package.sh` → `org.bytedeco:safetensors{,-native}:0.9.0-1.5.14`.
