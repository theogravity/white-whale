// Link this host-only test to the engine's native libds4.a and CUDA libraries.
// A CUDA stub records actual calls from the same two ABI entry points Rust uses.
#include <cuda_runtime_api.h>
#include <cassert>
#include <cstdlib>

extern "C" int ds_alloc_f32(int, float **, size_t);
extern "C" int ds_alloc_plain_f32_once(int, float **, size_t);
static int malloc_calls;
static float storage;
extern "C" cudaError_t cudaMalloc(void **out, size_t) {
    if (++malloc_calls == 1) return cudaErrorMemoryAllocation;
    *out = &storage;
    return cudaSuccess;
}
extern "C" cudaError_t cudaGetDevice(int *device) { *device = 0; return cudaSuccess; }
extern "C" cudaError_t cudaSetDevice(int device) { assert(device == 0); return cudaSuccess; }
extern "C" cudaError_t cudaMemGetInfo(size_t *free, size_t *total) {
    *free = *total = 1024; return cudaSuccess;
}
extern "C" cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
extern "C" cudaError_t cudaGetLastError() { return cudaSuccess; }
extern "C" const char *cudaGetErrorString(cudaError_t) { return "host test"; }

int main() {
    unsetenv("DS4_ASYNC_TRANSIENTS");
    float *out = nullptr;
    assert(ds_alloc_plain_f32_once(0, &out, 1) == cudaErrorMemoryAllocation);
    assert(malloc_calls == 1 && out == nullptr);
    assert(ds_alloc_plain_f32_once(0, &out, 1) == 0);
    assert(malloc_calls == 2 && out == &storage);
    malloc_calls = 0;
    out = nullptr;
    assert(ds_alloc_f32(0, &out, 1) == 0);
    assert(malloc_calls == 2 && out == &storage);
}
