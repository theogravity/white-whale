// Decode-step CUDA graphs (`DS4_DECODE_GRAPH=1`, see docs/decode-step-graphs-2026-12-05.md).
//
// A segment of the decode layer is recorded by pointing this thread's
// `ds_capture_streams[device]` (native/stream.cuh) at a private non-blocking
// stream and running the ordinary launch code: every launch, async copy and
// event record already goes through `ds_stream()`. Capture uses
// cudaStreamCaptureModeThreadLocal, so any synchronous or allocating CUDA call
// made by this thread while recording (cudaMalloc, cudaMemcpy, an event
// synchronize) fails and invalidates the capture instead of being baked into
// the graph; the caller then runs the segment eagerly. Replays launch into the
// legacy stream, so they are ordered with the surrounding eager work exactly
// like the kernels they replace.
#include "stream.cuh"
#include <cstdio>
#include <mutex>

extern "C" unsigned long long ds_dense_scratch_epoch();

namespace {
struct CaptureState {
    cudaStream_t stream[16] = {};
    // Allocator retirement must not record into an in-progress capture (the
    // same rule as the MoE group graphs, native/moe.cu graph_run).
    std::unique_lock<std::mutex> lifetime;
    int device = -1;
};
thread_local CaptureState capture_state;
}

// Begin recording on `device` for this thread. On success every
// `ds_stream()` call on this thread for `device` returns the capture stream
// until ds_dg_capture_end.
extern "C" int ds_dg_capture_begin(int device) {
    if (device < 0 || device >= 16 || capture_state.device >= 0) return int(cudaErrorInvalidValue);
    int current = -1;
    auto rc = cudaGetDevice(&current);
    if (rc != cudaSuccess) return int(rc);
    if (current != device) return int(cudaErrorInvalidDevice);
    cudaStream_t &stream = capture_state.stream[device];
    if (!stream) {
        rc = ds_create_stream(&stream, cudaStreamNonBlocking);
        if (rc != cudaSuccess) {
            stream = nullptr;
            return int(rc);
        }
    }
    if (ds_track_streams())
        capture_state.lifetime = std::unique_lock<std::mutex>(ds_lifetime_mutex());
    rc = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (rc != cudaSuccess) {
        if (capture_state.lifetime.owns_lock()) capture_state.lifetime.unlock();
        return int(rc);
    }
    ds_capture_streams[device] = stream;
    capture_state.device = device;
    return 0;
}

// End the recording started by ds_dg_capture_begin. Always restores the
// legacy stream. With `instantiate` set and a valid capture, *exec receives
// an executable graph; otherwise the recording is discarded and the first
// capture error (or the end-capture status) is returned.
extern "C" int ds_dg_capture_end(int instantiate, void **exec, size_t *nodes) {
    if (exec) *exec = nullptr;
    if (nodes) *nodes = 0;
    const int device = capture_state.device;
    if (device < 0) return int(cudaErrorInvalidValue);
    cudaStream_t stream = capture_state.stream[device];
    ds_capture_streams[device] = nullptr;
    capture_state.device = -1;
    cudaGraph_t graph = nullptr;
    auto rc = cudaStreamEndCapture(stream, &graph);
    if (capture_state.lifetime.owns_lock()) capture_state.lifetime.unlock();
    // A capture-time failure (prohibited call, invalidated sequence) is not
    // sticky; clear it so the eager fallback starts from a clean error state.
    cudaGetLastError();
    if (rc == cudaSuccess && graph && nodes) cudaGraphGetNodes(graph, nullptr, nodes);
    if (rc == cudaSuccess && instantiate && graph) {
        cudaGraphExec_t instance = nullptr;
        rc = cudaGraphInstantiate(&instance, graph, 0);
        if (rc == cudaSuccess) *exec = instance;
        else cudaGetLastError();
    }
    if (graph) cudaGraphDestroy(graph);
    return int(rc);
}

// Whether this thread is recording (diagnostics and guards).
extern "C" int ds_dg_capturing() { return capture_state.device >= 0 ? 1 : 0; }

// Replay into the current device's legacy stream (`ds_stream()` outside a
// capture), behind every eager launch already queued there.
extern "C" int ds_dg_launch(void *exec) {
    if (!exec) return int(cudaErrorInvalidValue);
    return int(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), ds_stream()));
}

extern "C" void ds_dg_destroy(int device, void *exec) {
    if (!exec) return;
    int old = -1;
    if (cudaGetDevice(&old) != cudaSuccess) return;
    if (device >= 0) cudaSetDevice(device);
    // A replay may still be queued; the executable must outlive it.
    cudaStreamSynchronize(nullptr);
    cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec));
    if (old >= 0) cudaSetDevice(old);
}

// Stream-ordered device copy / fill for the fixed graph inputs.
extern "C" int ds_dg_copy(void *dst, const void *src, size_t bytes) {
    if (!bytes) return 0;
    return int(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, ds_stream()));
}
extern "C" int ds_dg_zero(void *dst, size_t bytes) {
    if (!bytes) return 0;
    return int(cudaMemsetAsync(dst, 0, bytes, ds_stream()));
}

// Bumped whenever a dense projection context reallocates scratch: graphs that
// captured the old addresses must be recaptured.
extern "C" unsigned long long ds_dg_scratch_epoch() { return ds_dense_scratch_epoch(); }
