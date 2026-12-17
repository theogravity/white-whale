// `WW_PROMPT_MIRROR_H=1` (docs/notes/prompt-mirror-h-2026-12-17.md): the peer keeps a replica of the residual
// streams for layers 0-19 of a prompt chunk. This unit holds the peer's side stream for the replica's
// attention-boundary work and the pulls from the owner, the owner-side settle, and the verify comparison.
//
// Protocol (one issuing thread, the engine thread; src/prompt_mirror.rs):
//   ds_mirror_begin(peer)        side stream waits everything on the peer's legacy stream so far; the peer's
//                                launches (`ds_stream()`) go to the side stream until ds_mirror_end
//   ds_mirror_wait_owner(peer, owner)  side stream waits the owner's legacy stream as of now
//   ds_mirror_pull(...)          sliced peer copies owner -> peer on the side stream; `pulled` recorded after them
//   ds_mirror_end(peer)          `done` recorded, legacy stream restored; the tail is pending
//   ds_mirror_join(peer)         the peer's legacy stream waits `done`
//   ds_mirror_settle(peer)       the owner's legacy stream waits `pulled` (the owner may then overwrite or reuse
//                                what was pulled)
//   ds_mirror_drain(peer)        host wait for the side stream (error paths, teardown)
// Same kernels, same inputs as on the owner: the replica is bit-identical (verified by ds_mirror_compare).
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>
#include "stream.cuh"

namespace {
struct MirrorSide {
  cudaStream_t stream = nullptr;
  cudaEvent_t src = nullptr, done = nullptr, pulled = nullptr;
  cudaEvent_t owner_src[16] = {};
  bool open = false, pending = false;
  int settle_owner = -1;
  unsigned long long *first = nullptr;  // ds_mirror_compare scratch (device)
};
MirrorSide side[16];
struct DeviceRestore {
  int old = -1;
  DeviceRestore() { cudaGetDevice(&old); }
  ~DeviceRestore() { if (old >= 0) cudaSetDevice(old); }
};
bool valid(int d) { return d >= 0 && d < 16; }

__global__ void compare_words(const uint32_t *a, const uint32_t *b, size_t n, unsigned long long *first) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (; i < n; i += stride)
    if (a[i] != b[i]) { atomicMin(first, (unsigned long long)i); return; }
}
} // namespace

// Boot: create the stream and events (registered stream: the all-device free fences include it).
extern "C" int ds_mirror_prepare(int peer) {
  if (!valid(peer)) return cudaErrorInvalidDevice;
  auto &s = side[peer];
  DeviceRestore restore;
  auto rc = cudaSetDevice(peer);
  if (rc == cudaSuccess && !s.stream) rc = ds_create_stream(&s.stream, cudaStreamNonBlocking);
  if (rc == cudaSuccess && !s.src) rc = cudaEventCreateWithFlags(&s.src, cudaEventDisableTiming);
  if (rc == cudaSuccess && !s.done) rc = cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming);
  if (rc == cudaSuccess && !s.pulled) rc = cudaEventCreateWithFlags(&s.pulled, cudaEventDisableTiming);
  return rc;
}

extern "C" int ds_mirror_begin(int peer) {
  if (!valid(peer)) return cudaErrorInvalidDevice;
  auto &s = side[peer];
  if (s.open || s.pending || ds_capture_streams[peer]) return cudaErrorInvalidValue;
  if (int rc = ds_mirror_prepare(peer)) return rc;
  DeviceRestore restore;
  auto rc = cudaSetDevice(peer);
  if (rc == cudaSuccess) rc = cudaEventRecord(s.src, nullptr);
  if (rc == cudaSuccess) rc = cudaStreamWaitEvent(s.stream, s.src, 0);
  if (rc != cudaSuccess) return rc;
  ds_capture_streams[peer] = s.stream;
  s.open = true;
  return 0;
}

extern "C" int ds_mirror_wait_owner(int peer, int owner) {
  if (!valid(peer) || !valid(owner) || owner == peer) return cudaErrorInvalidDevice;
  auto &s = side[peer];
  if (!s.open) return cudaErrorInvalidValue;
  DeviceRestore restore;
  auto rc = cudaSetDevice(owner);
  if (rc == cudaSuccess && !s.owner_src[owner])
    rc = cudaEventCreateWithFlags(&s.owner_src[owner], cudaEventDisableTiming);
  if (rc == cudaSuccess) rc = cudaEventRecord(s.owner_src[owner], nullptr);
  if (rc == cudaSuccess) rc = cudaSetDevice(peer);
  if (rc == cudaSuccess) rc = cudaStreamWaitEvent(s.stream, s.owner_src[owner], 0);
  return rc;
}

// `bytes` from the owner's `src` to the peer's `dst`, in `slices` pieces (each a multiple of 256 bytes but the
// last), so a copy that becomes ready on the same engine meanwhile waits for at most one piece.
extern "C" int ds_mirror_pull(int peer, void *dst, int owner, const void *src, size_t bytes, int slices) {
  if (!valid(peer) || !valid(owner) || owner == peer || !dst || !src || slices < 1 || slices > 64)
    return cudaErrorInvalidValue;
  auto &s = side[peer];
  if (!s.open) return cudaErrorInvalidValue;
  if (s.settle_owner >= 0 && s.settle_owner != owner) return cudaErrorInvalidValue;
  DeviceRestore restore;
  auto rc = cudaSetDevice(peer);
  size_t per = (bytes / size_t(slices) + 255) / 256 * 256;
  if (per == 0) per = 256;
  for (size_t off = 0; rc == cudaSuccess && off < bytes; off += per) {
    const size_t n = bytes - off < per ? bytes - off : per;
    rc = cudaMemcpyPeerAsync(static_cast<char *>(dst) + off, peer, static_cast<const char *>(src) + off, owner, n,
                             s.stream);
  }
  if (rc == cudaSuccess) rc = cudaEventRecord(s.pulled, s.stream);
  if (rc == cudaSuccess) s.settle_owner = owner;
  return rc;
}

// Restores the legacy stream whatever happens; on a record failure the side stream is drained instead.
extern "C" int ds_mirror_end(int peer) {
  if (!valid(peer)) return cudaErrorInvalidDevice;
  auto &s = side[peer];
  if (!s.open) return cudaErrorInvalidValue;
  ds_capture_streams[peer] = nullptr;
  s.open = false;
  DeviceRestore restore;
  auto rc = cudaSetDevice(peer);
  if (rc == cudaSuccess) rc = cudaEventRecord(s.done, s.stream);
  if (rc == cudaSuccess) {
    s.pending = true;
    return 0;
  }
  cudaSetDevice(peer);
  cudaStreamSynchronize(s.stream);
  return rc;
}

extern "C" int ds_mirror_join(int peer) {
  if (!valid(peer)) return cudaErrorInvalidDevice;
  auto &s = side[peer];
  if (s.open) return cudaErrorInvalidValue;
  if (!s.pending) return 0;
  DeviceRestore restore;
  auto rc = cudaSetDevice(peer);
  if (rc == cudaSuccess) rc = cudaStreamWaitEvent(nullptr, s.done, 0);
  if (rc != cudaSuccess && cudaSetDevice(peer) == cudaSuccess) rc = cudaStreamSynchronize(s.stream);
  if (rc == cudaSuccess) s.pending = false;
  return rc;
}

extern "C" int ds_mirror_settle(int peer) {
  if (!valid(peer)) return cudaErrorInvalidDevice;
  auto &s = side[peer];
  if (s.settle_owner < 0) return 0;
  DeviceRestore restore;
  auto rc = cudaSetDevice(s.settle_owner);
  if (rc == cudaSuccess) rc = cudaStreamWaitEvent(nullptr, s.pulled, 0);
  if (rc != cudaSuccess && cudaSetDevice(peer) == cudaSuccess) rc = cudaStreamSynchronize(s.stream);
  if (rc == cudaSuccess) s.settle_owner = -1;
  return rc;
}

// Host wait for everything on the side stream; closes an open region. 0 when nothing can still run there.
extern "C" int ds_mirror_drain(int peer) {
  if (!valid(peer)) return cudaErrorInvalidDevice;
  auto &s = side[peer];
  if (s.open) {
    ds_capture_streams[peer] = nullptr;
    s.open = false;
  }
  if (!s.stream) return 0;
  DeviceRestore restore;
  auto rc = cudaSetDevice(peer);
  if (rc == cudaSuccess) rc = cudaStreamSynchronize(s.stream);
  if (rc == cudaSuccess) {
    s.pending = false;
    s.settle_owner = -1;
  }
  return rc;
}

// 1 while a region is open, 2 while a tail is pending, 4 while an owner settle is owed (tests).
extern "C" int ds_mirror_state(int peer) {
  if (!valid(peer)) return 0;
  auto &s = side[peer];
  return (s.open ? 1 : 0) | (s.pending ? 2 : 0) | (s.settle_owner >= 0 ? 4 : 0);
}

// Verify mode: compare `words` 32-bit words of `a` and `b` (on `dev` and `other`; read on `dev` through peer
// access). Synchronous: both devices are drained first. *first = the first differing word index, or -1 when equal.
extern "C" int ds_mirror_compare(int dev, int other, const void *a, const void *b, size_t words, long long *first) {
  if (!valid(dev) || !valid(other) || !a || !b || !first) return cudaErrorInvalidValue;
  auto &s = side[dev];
  DeviceRestore restore;
  auto rc = cudaSetDevice(other);
  if (rc == cudaSuccess) rc = cudaDeviceSynchronize();
  if (rc == cudaSuccess) rc = cudaSetDevice(dev);
  if (rc == cudaSuccess) rc = cudaDeviceSynchronize();
  if (rc == cudaSuccess && !s.first) rc = cudaMalloc(&s.first, sizeof(unsigned long long));
  const unsigned long long none = ULLONG_MAX;
  if (rc == cudaSuccess) rc = cudaMemcpy(s.first, &none, sizeof none, cudaMemcpyHostToDevice);
  if (rc == cudaSuccess && words) {
    compare_words<<<1024, 256>>>(static_cast<const uint32_t *>(a), static_cast<const uint32_t *>(b), words, s.first);
    rc = cudaGetLastError();
  }
  unsigned long long got = none;
  if (rc == cudaSuccess) rc = cudaDeviceSynchronize();
  if (rc == cudaSuccess) rc = cudaMemcpy(&got, s.first, sizeof got, cudaMemcpyDeviceToHost);
  if (rc == cudaSuccess) *first = got == none ? -1 : (long long)got;
  return rc;
}
