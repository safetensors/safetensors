// Hand-written JNI bridge for the Python-binding-compatible CPU API.
// Call JNI_OnLoad to register native methods on SafetensorsNative.
#include <jni.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "safetensors.h"

extern "C" {

static jstring jstr(JNIEnv *env, const char *s) {
    if (!s) return nullptr;
    jstring r = env->NewStringUTF(s);
    nb_st_free_str(const_cast<char *>(s));
    return r;
}
static void throw_err(JNIEnv *env, char *err) {
    if (!err) return;
    jclass ex = env->FindClass("java/lang/IllegalArgumentException");
    env->ThrowNew(ex, err);
    nb_st_free_str(err);
}
static jbyteArray bytes_to_jbytearray(JNIEnv *env, char *ptr, jsize len) {
    if (!ptr) return nullptr;
    jbyteArray arr = env->NewByteArray(len);
    if (arr) env->SetByteArrayRegion(arr, 0, len, reinterpret_cast<const jbyte *>(ptr));
    nb_st_free_bytes(ptr, len);
    return arr;
}
static jstring cstr_to_jstr(JNIEnv *env, const char *s) {
    if (!s) return nullptr;
    jstring r = env->NewStringUTF(s);
    nb_st_free_str(const_cast<char *>(s));
    return r;
}
static std::string to_std_string(JNIEnv *env, jstring s) {
    if (!s) return "";
    const char *p = env->GetStringUTFChars(s, nullptr);
    std::string out(p ? p : "");
    if (p) env->ReleaseStringUTFChars(s, p);
    return out;
}

JNIEXPORT jbyteArray JNICALL
Java_io_nativebridge_safetensors_SafetensorsNative_nbStSerialize(
    JNIEnv *env, jclass, jint count, jstring namesJson, jbyteArray dtypes,
    jstring shapesJson, jlongArray dataPtrs, jlongArray dataLens, jstring metadataJson) {
    std::string names = to_std_string(env, namesJson);
    std::string shapes = to_std_string(env, shapesJson);
    std::string meta = to_std_string(env, metadataJson);
    std::vector<uint8_t> dt(count > 0 ? count : 0);
    if (count > 0 && dtypes) env->GetByteArrayRegion(dtypes, 0, count, reinterpret_cast<jbyte *>(dt.data()));
    std::vector<const void *> ptrs(count > 0 ? count : 0, nullptr);
    std::vector<int64_t> lens(count > 0 ? count : 0, 0);
    if (count > 0 && dataPtrs) env->GetLongArrayRegion(dataPtrs, 0, count, reinterpret_cast<jlong *>(ptrs.data()));
    if (count > 0 && dataLens) env->GetLongArrayRegion(dataLens, 0, count, reinterpret_cast<jlong *>(lens.data()));
    char *err = nullptr;
    char *out = nb_st_serialize(count, names.c_str(), dt.data(), shapes.c_str(),
                                ptrs.data(), lens.data(), metadataJson ? meta.c_str() : nullptr, &err);
    if (err) { throw_err(env, err); if (out) nb_st_free_bytes(out, 0); return nullptr; }
    if (!out) return nullptr;
    // Result is a NUL-terminated byte buffer; determine its length via strlen
    // (safetensors files never contain an interior NUL before the final padding byte).
    jsize n = static_cast<jsize>(std::strlen(out));
    return bytes_to_jbytearray(env, out, n);
}

JNIEXPORT jstring JNICALL
Java_io_nativebridge_safetensors_SafetensorsNative_nbStReadMetadata(
    JNIEnv *env, jclass, jbyteArray buffer) {
    if (!buffer) return nullptr;
    jsize n = env->GetArrayLength(buffer);
    std::vector<uint8_t> data(static_cast<size_t>(n));
    env->GetByteArrayRegion(buffer, 0, n, reinterpret_cast<jbyte *>(data.data()));
    char *err = nullptr;
    char *out = nb_st_read_metadata(data.data(), static_cast<int32_t>(n), &err);
    if (err) { throw_err(env, err); if (out) nb_st_free_str(out); return nullptr; }
    return cstr_to_jstr(env, out);
}

JNIEXPORT jint JNICALL
Java_io_nativebridge_safetensors_SafetensorsNative_nbStTensorViewInfo(
    JNIEnv *env, jclass, jlong handle, jobjectArray shapeOut) {
    char *shape = nullptr;
    char *err = nullptr;
    int32_t code = nb_st_tensor_view_info(reinterpret_cast<const NbTensorView *>(handle), &shape, &err);
    if (err) { throw_err(env, err); return 255; }
    if (shape && shapeOut) {
        jstring js = jstr(env, shape);
        env->SetObjectArrayElement(shapeOut, 0, js);
        if (js) env->DeleteLocalRef(js);
    }
    return code;
}

JNIEXPORT jlong JNICALL
Java_io_nativebridge_safetensors_SafetensorsNative_nbStTensorViewPtr(
    JNIEnv *, jclass, jlong handle) {
    return reinterpret_cast<jlong>(nb_st_tensor_view_ptr(reinterpret_cast<const NbTensorView *>(handle)));
}

JNIEXPORT jstring JNICALL
Java_io_nativebridge_safetensors_SafetensorsNative_nbStSerializeFile(
    JNIEnv *env, jclass, jint count, jstring namesJson, jbyteArray dtypes,
    jstring shapesJson, jlongArray dataPtrs, jlongArray dataLens,
    jstring metadataJson, jstring filename) {
    std::string names = to_std_string(env, namesJson);
    std::string shapes = to_std_string(env, shapesJson);
    std::string meta = to_std_string(env, metadataJson);
    std::string path = to_std_string(env, filename);
    std::vector<uint8_t> dt(count > 0 ? count : 0);
    if (count > 0 && dtypes) env->GetByteArrayRegion(dtypes, 0, count, reinterpret_cast<jbyte *>(dt.data()));
    std::vector<const void *> ptrs(count > 0 ? count : 0, nullptr);
    std::vector<int64_t> lens(count > 0 ? count : 0, 0);
    if (count > 0 && dataPtrs) env->GetLongArrayRegion(dataPtrs, 0, count, reinterpret_cast<jlong *>(ptrs.data()));
    if (count > 0 && dataLens) env->GetLongArrayRegion(dataLens, 0, count, reinterpret_cast<jlong *>(lens.data()));
    char *err = nullptr;
    char *out = nb_st_serialize_file(count, names.c_str(), dt.data(), shapes.c_str(),
                                     ptrs.data(), lens.data(),
                                     metadataJson ? meta.c_str() : nullptr, path.c_str(), &err);
    if (err) { throw_err(env, err); if (out) nb_st_free_str(out); return nullptr; }
    return cstr_to_jstr(env, out);
}

} // extern "C"
