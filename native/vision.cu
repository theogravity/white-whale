// Vision encoder (ViT + aligner) and the image-row merge: docs/notes/vision-design-2026-12-16.md §2-§4.
//
// The reference is the pack's `inference/vision.py`, run in BF16 with its norms and rotary in F32. Every kernel here
// keeps that arithmetic: F32 math inside an operation, one BF16 rounding at its output, exactly where the reference
// stores a BF16 tensor (no fused residual adds, no skipped roundings). The host side is `src/vision/encoder.rs`.
//
// Weights live in one pinned, portable, mapped host region (ds_vision_pin). An encode streams them to device staging
// buffers (from the runtime's pool) on a per-device non-blocking copy stream:
//   ds_vision_stage    the copy stream waits for everything queued on the compute stream so far (earlier readers of
//                      the destination: the previous block in that slot, or the pool's earlier users of a fresh
//                      buffer), copies, and records ready[slot]
//   ds_vision_acquire  the compute stream waits ready[slot] (before the first kernel that reads the slot)
//   ds_vision_end      the compute stream waits for every copy issued so far, so the staging buffers may be dropped
//                      (returned to the pool) in compute-stream order, also after an error
// Slots 0 and 1 double-buffer the 32 blocks: block i + 2 is staged right after block i's kernels are queued, so its
// copy runs while block i + 1 computes. Slot 2 holds the patch embedding and the final norm, slot 3 the aligner
// (staged with block 31, so it overlaps the last blocks).
//
// Every kernel and copy is issued on ds_stream() of the given device (the legacy stream, or the prompt lane's
// stream while a lane is entered). Entry points return 0 or an error; ds_vision_error() names the failure.
#include "stream.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>

// The dense context's cuBLAS handle on ds_stream() (native/dense.cu); its error text is ds_dense_error().
extern "C" int ds_dense_blas_on_stream(void *ctx, cublasHandle_t *out);
extern "C" const char *ds_dense_error();

namespace {
using bf16 = __nv_bfloat16;

thread_local char error_message[512];

int fail_cuda(cudaError_t e, const char *what) {
  snprintf(error_message, sizeof(error_message), "%s: %s", what, cudaGetErrorString(e));
  return int(e) ? int(e) : -1;
}
#define VCUDA(call, what)                                                                                    \
  do {                                                                                                       \
    cudaError_t e_ = (call);                                                                                 \
    if (e_ != cudaSuccess) return fail_cuda(e_, what);                                                       \
  } while (0)
#define VLAUNCH(what)                                                                                        \
  do {                                                                                                       \
    cudaError_t e_ = cudaGetLastError();                                                                     \
    if (e_ != cudaSuccess) return fail_cuda(e_, what);                                                       \
  } while (0)

constexpr int VIT_DIM = 1024;
constexpr int HEADS = 16;
constexpr int HEAD_DIM = 64;
constexpr int ROPE_HALF = 32;  // rotary dimension per head: x1 = first 32, x2 = last 32
constexpr int QKV = 3 * VIT_DIM;
constexpr int LLM_DIM = 5120;
constexpr int CHANNELS = 4;  // hyper-connection copies of h
constexpr int STAGE_SLOTS = 4;
constexpr int MAX_DEVICES = 16;

__device__ __forceinline__ float ld(const bf16 *p) { return __bfloat162float(*p); }
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// ---- staging: per-device copy stream and slot events ----
struct Staging {
  bool ready = false;
  cudaStream_t copy = nullptr;
  cudaEvent_t queued = nullptr, done = nullptr;
  cudaEvent_t ready_ev[STAGE_SLOTS] = {};
};
Staging staging[MAX_DEVICES];
std::mutex staging_mutex;

int staging_for(int device, Staging **out) {
  if (device < 0 || device >= MAX_DEVICES) {
    snprintf(error_message, sizeof(error_message), "vision: invalid device %d", device);
    return -1;
  }
  VCUDA(cudaSetDevice(device), "vision: set device");
  std::lock_guard<std::mutex> guard(staging_mutex);
  auto &s = staging[device];
  if (!s.ready) {
    VCUDA(ds_create_stream(&s.copy, cudaStreamNonBlocking), "vision: copy stream");
    VCUDA(cudaEventCreateWithFlags(&s.queued, cudaEventDisableTiming), "vision: event");
    VCUDA(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming), "vision: event");
    for (int i = 0; i < STAGE_SLOTS; ++i) {
      VCUDA(cudaEventCreateWithFlags(&s.ready_ev[i], cudaEventDisableTiming), "vision: event");
    }
    s.ready = true;
  }
  *out = &s;
  return 0;
}

// ---- elementwise kernels ----

// y[r * ld + j] = bias[j]: the GEMM then runs with beta = 1, so matmul + bias is rounded to BF16 once, as
// torch's addmm does.
__global__ void fill_rows(bf16 *y, const bf16 *bias, int cols, int ld) {
  const size_t r = blockIdx.y;
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < cols; j += gridDim.x * blockDim.x)
    y[r * ld + j] = bias[j];
}

// `RMSNorm` (vision.py) over 1024 features: F32 `x * rsqrt(mean(x^2) + eps)`, then `weight * x` in F32 (the
// reference keeps the weight in F32; the pack's BF16 values convert exactly), one BF16 rounding. One block of 256
// threads per row, 4 features per thread.
__global__ void __launch_bounds__(256) rms_norm(const bf16 *x, const bf16 *weight, bf16 *out, float eps) {
  const size_t row = blockIdx.x;
  const bf16 *in = x + row * VIT_DIM;
  float v[4], sum = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = ld(&in[threadIdx.x + i * 256]);
    sum += v[i] * v[i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
  __shared__ float warp_sums[8];
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sum;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) total += warp_sums[w];
  const float inv = 1.f / sqrtf(total / VIT_DIM + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = threadIdx.x + i * 256;
    out[row * VIT_DIM + d] = __float2bfloat16_rn(__fmul_rn(ld(&weight[d]), __fmul_rn(v[i], inv)));
  }
}

// 2-D rotary on q and k inside the fused [n, 3072] qkv rows (`apply_rotary`): per head of 64, x1 = the first 32,
// x2 = the last 32, `[x1 cos - x2 sin, x2 cos + x1 sin]` in F32, rounded to BF16. `table` is [2][n][32] F32
// (cos, then sin) from the host generator (`rope_table` in encoder.rs, the reference `get_vision_cos_sin`).
// One block per row; thread t handles pair (head t / 32, index t % 32) of q and of k.
__global__ void __launch_bounds__(512) rope_qk(bf16 *qkv, const float *table, int n) {
  const size_t row = blockIdx.x;
  const int head = threadIdx.x / ROPE_HALF, j = threadIdx.x % ROPE_HALF;
  const float c = table[row * ROPE_HALF + j];
  const float s = table[(size_t(n) + row) * ROPE_HALF + j];
#pragma unroll
  for (int which = 0; which < 2; ++which) {
    bf16 *p = qkv + row * QKV + which * VIT_DIM + head * HEAD_DIM;
    const float x1 = ld(&p[j]), x2 = ld(&p[ROPE_HALF + j]);
    p[j] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s)));
    p[ROPE_HALF + j] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s)));
  }
}

// `F.silu(gate) * up` on [rows, 2 * inter] (gate = the first half of each row): silu rounded to BF16, then the
// product rounded to BF16, as the reference's two BF16 ops.
__global__ void swiglu(const bf16 *hidden, bf16 *out, int inter, size_t total) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x) {
    const size_t r = i / inter, j = i % inter;
    const float g = ld(&hidden[r * 2 * inter + j]);
    const float u = ld(&hidden[r * 2 * inter + inter + j]);
    const float s = bf(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))));
    out[i] = __float2bfloat16_rn(__fmul_rn(s, u));
  }
}

// Exact (erf) GELU in place: `x * 0.5 * (1 + erf(x / sqrt(2)))` in F32, rounded to BF16.
__global__ void gelu(bf16 *x, size_t total) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x) {
    const float v = ld(&x[i]);
    x[i] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(v, 0.5f), __fadd_rn(1.f, erff(__fmul_rn(v, 0.70710678118654752f)))));
  }
}

// Residual add `x = x + t` (two BF16 tensors, one rounding).
__global__ void add_rows(bf16 *x, const bf16 *t, size_t total) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x)
    x[i] = __float2bfloat16_rn(__fadd_rn(ld(&x[i]), ld(&t[i])));
}

// The aligner's input (`Aligner.forward`): the [n_h, n_w, 1024] map, zero-padded to multiples of 3, cut into 3x3
// blocks in reading order; each block becomes one row of 9216 features in `F.unfold`'s order, channel-major then
// kernel position: feature f = c * 9 + ky * 3 + kx. One block of threads per output row.
__global__ void unfold3(const bf16 *vit, bf16 *out, int n_h, int n_w, int llm_w) {
  const int r = blockIdx.x;
  const int by = r / llm_w, bx = r % llm_w;
  for (int f = threadIdx.x; f < 9 * VIT_DIM; f += blockDim.x) {
    const int c = f / 9, k = f % 9;
    const int y = by * 3 + k / 3, x = bx * 3 + k % 3;
    out[size_t(r) * 9 * VIT_DIM + f] =
        (y < n_h && x < n_w) ? vit[(size_t(y) * n_w + x) * VIT_DIM + c] : __float2bfloat16_rn(0.f);
  }
}

// ---- bidirectional attention (online softmax, tensor cores) ----
// One block = 4 warps = 64 query rows of one head; each warp owns 16 rows. Keys and values stream through shared
// memory in tiles of 64. Per tile and warp: S = Q K^T (WMMA BF16, F32 accumulate) to shared memory; two lanes per
// row take the scaled row maximum, rescale the running output and sum, and write P = exp(S - m) rounded to BF16
// (the reference's CPU flash kernel also multiplies BF16 probabilities with V); O += P V with WMMA, O kept in F32 in
// shared memory. No n x n matrix exists anywhere. Output rows O / l rounded to BF16 into [n, 1024] at the head's
// columns. Keys past n are masked; query rows past n are computed on zeros and not stored.
namespace attn {
constexpr int BQ = 64, BK = 64, WARPS = 4;
constexpr int LDH = HEAD_DIM + 8;  // BF16 tiles: 144-byte rows
constexpr int LDF = HEAD_DIM + 4;  // F32 tiles: 272-byte rows
constexpr size_t Q_BYTES = size_t(BQ) * LDH * 2, K_BYTES = size_t(BK) * LDH * 2, V_BYTES = K_BYTES;
constexpr size_t S_BYTES = size_t(WARPS) * 16 * LDF * 4, P_BYTES = size_t(WARPS) * 16 * LDH * 2,
                 O_BYTES = S_BYTES;
constexpr size_t SMEM = Q_BYTES + K_BYTES + V_BYTES + S_BYTES + P_BYTES + O_BYTES;

// Rows [row0, row0 + 64) of one 64-wide slice of the qkv rows into a padded tile; rows past n are zero.
__device__ void load_tile(bf16 *tile, const bf16 *qkv, int row0, int n, int column) {
  for (int i = threadIdx.x; i < 64 * 8; i += blockDim.x) {
    const int r = i / 8, v = i % 8;
    uint4 value = make_uint4(0, 0, 0, 0);
    if (row0 + r < n) value = *reinterpret_cast<const uint4 *>(qkv + size_t(row0 + r) * QKV + column + v * 8);
    *reinterpret_cast<uint4 *>(tile + r * LDH + v * 8) = value;
  }
}

__global__ void __launch_bounds__(128) attention(const bf16 *qkv, bf16 *out, int n, float scale) {
  using namespace nvcuda;
  extern __shared__ __align__(128) unsigned char smem[];
  bf16 *qs = reinterpret_cast<bf16 *>(smem);
  bf16 *ks = reinterpret_cast<bf16 *>(smem + Q_BYTES);
  bf16 *vs = reinterpret_cast<bf16 *>(smem + Q_BYTES + K_BYTES);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  float *ss = reinterpret_cast<float *>(smem + Q_BYTES + K_BYTES + V_BYTES) + warp * 16 * LDF;
  bf16 *ps = reinterpret_cast<bf16 *>(smem + Q_BYTES + K_BYTES + V_BYTES + S_BYTES) + warp * 16 * LDH;
  float *os = reinterpret_cast<float *>(smem + Q_BYTES + K_BYTES + V_BYTES + S_BYTES + P_BYTES) + warp * 16 * LDF;
  const int head = blockIdx.y, q0 = blockIdx.x * BQ;

  load_tile(qs, qkv, q0, n, head * HEAD_DIM);
  // Two lanes per row: lane / 2 is the row within the warp's 16, lane % 2 the half of the 64 columns.
  const int row = lane / 2, half = lane % 2;
  for (int c = 0; c < 32; ++c) os[row * LDF + half * 32 + c] = 0.f;
  float m = -CUDART_INF_F, l = 0.f;
  __syncthreads();
  wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> qf[4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) wmma::load_matrix_sync(qf[kk], qs + warp * 16 * LDH + kk * 16, LDH);

  for (int k0 = 0; k0 < n; k0 += BK) {
    __syncthreads();  // every warp is done with the previous K and V tiles
    load_tile(ks, qkv, k0, n, VIT_DIM + head * HEAD_DIM);
    load_tile(vs, qkv, k0, n, 2 * VIT_DIM + head * HEAD_DIM);
    __syncthreads();
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
      wmma::fill_fragment(sf, 0.f);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> kf;
        wmma::load_matrix_sync(kf, ks + nb * 16 * LDH + kk * 16, LDH);
        wmma::mma_sync(sf, qf[kk], kf, sf);
      }
      wmma::store_matrix_sync(ss + nb * 16, sf, LDF, wmma::mem_row_major);
    }
    __syncwarp();
    float *srow = ss + row * LDF + half * 32;
    float tile_max = -CUDART_INF_F;
    for (int c = 0; c < 32; ++c) {
      const float s = k0 + half * 32 + c < n ? __fmul_rn(srow[c], scale) : -CUDART_INF_F;
      srow[c] = s;
      tile_max = fmaxf(tile_max, s);
    }
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 1));
    const float m_new = fmaxf(m, tile_max);
    const float alpha = expf(m - m_new);  // 0 on the first tile (m = -inf)
    float sum = 0.f;
    bf16 *prow = ps + row * LDH + half * 32;
    for (int c = 0; c < 32; ++c) {
      const float p = expf(srow[c] - m_new);  // exp(-inf) = 0 for masked keys
      sum += p;
      prow[c] = __float2bfloat16_rn(p);
    }
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    l = l * alpha + sum;
    m = m_new;
    float *orow = os + row * LDF + half * 32;
    for (int c = 0; c < 32; ++c) orow[c] *= alpha;
    __syncwarp();
#pragma unroll
    for (int db = 0; db < 4; ++db) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> of;
      wmma::load_matrix_sync(of, os + db * 16, LDF, wmma::mem_row_major);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> pf;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> vf;
        wmma::load_matrix_sync(pf, ps + kk * 16, LDH);
        wmma::load_matrix_sync(vf, vs + kk * 16 * LDH + db * 16, LDH);
        wmma::mma_sync(of, pf, vf, of);
      }
      wmma::store_matrix_sync(os + db * 16, of, LDF, wmma::mem_row_major);
    }
    __syncwarp();
  }
  const int q = q0 + warp * 16 + row;
  if (q < n) {
    const float inv = 1.f / l;
    for (int c = 0; c < 32; ++c)
      out[size_t(q) * VIT_DIM + head * HEAD_DIM + half * 32 + c] =
          __float2bfloat16_rn(__fmul_rn(os[row * LDF + half * 32 + c], inv));
  }
}
}  // namespace attn

// ---- merge ----
// Rows [chunk_row, chunk_row + count) of a prompt chunk hold span positions [span_pos, span_pos + count) of one
// image span ([START] + ([IMAGE] x llm_w + [NEW_LINE]) x llm_h + [END], image_processor.py). Each row gets its value
// (an aligner row for IMAGE, a learned vector for the delimiters) in all four hyper-connection copies of h, in the
// chunk's layout ([t][4][5120], F32 or BF16), like ds_hc_broadcast(_b). Block (x, t) handles 256 features of row t.
template <typename H>
__global__ void merge(H *h, int chunk_row, int span_pos, int llm_h, int llm_w, const bf16 *aligner,
                      const bf16 *start, const bf16 *end, const bf16 *newline) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= LLM_DIM) return;
  const int i = span_pos + t, tokens = llm_h * (llm_w + 1) + 2;
  const bf16 *src;
  if (i == 0) {
    src = start;
  } else if (i == tokens - 1) {
    src = end;
  } else {
    const int k = i - 1, r = k / (llm_w + 1), c = k % (llm_w + 1);
    src = c == llm_w ? newline : aligner + (size_t(r) * llm_w + c) * LLM_DIM;
  }
  const float x = ld(&src[d]);
  H *row = h + (size_t(chunk_row) + t) * CHANNELS * LLM_DIM + d;
#pragma unroll
  for (int c = 0; c < CHANNELS; ++c) {
    if constexpr (sizeof(H) == 4) row[c * LLM_DIM] = x;
    else row[c * LLM_DIM] = __float2bfloat16_rn(x);
  }
}

int grid_for(size_t total) { return int(std::min<size_t>((total + 255) / 256, 65535 * 4)); }
}  // namespace

extern "C" const char *ds_vision_error() { return error_message; }

// One pinned (portable, mapped) host region for every encoder tensor. Under UVA the device pointer equals the host
// pointer; kernels on either GPU may read it (the merge reads the three delimiter vectors from it).
extern "C" int ds_vision_pin(size_t bytes, void **out) {
  void *host = nullptr;
  VCUDA(cudaHostAlloc(&host, bytes, cudaHostAllocPortable | cudaHostAllocMapped), "vision: pin encoder weights");
  void *dev = nullptr;
  if (auto e = cudaHostGetDevicePointer(&dev, host, 0); e != cudaSuccess || dev != host) {
    cudaFreeHost(host);
    if (e != cudaSuccess) return fail_cuda(e, "vision: mapped pointer");
    snprintf(error_message, sizeof(error_message), "vision: pinned region not unified (host %p, device %p)", host, dev);
    return -1;
  }
  *out = host;
  return 0;
}

extern "C" int ds_vision_unpin(void *host) {
  if (host) VCUDA(cudaFreeHost(host), "vision: unpin encoder weights");
  return 0;
}

extern "C" int ds_vision_stage(int device, int slot, void *dst, const void *src, size_t bytes) {
  Staging *s;
  if (int rc = staging_for(device, &s)) return rc;
  if (slot < 0 || slot >= STAGE_SLOTS) return fail_cuda(cudaErrorInvalidValue, "vision: stage slot");
  VCUDA(cudaEventRecord(s->queued, ds_stream()), "vision: stage record");
  VCUDA(cudaStreamWaitEvent(s->copy, s->queued, 0), "vision: stage wait");
  VCUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s->copy), "vision: stage copy");
  VCUDA(cudaEventRecord(s->ready_ev[slot], s->copy), "vision: stage ready");
  return 0;
}

extern "C" int ds_vision_acquire(int device, int slot) {
  Staging *s;
  if (int rc = staging_for(device, &s)) return rc;
  if (slot < 0 || slot >= STAGE_SLOTS) return fail_cuda(cudaErrorInvalidValue, "vision: acquire slot");
  VCUDA(cudaStreamWaitEvent(ds_stream(), s->ready_ev[slot], 0), "vision: acquire");
  return 0;
}

extern "C" int ds_vision_end(int device) {
  Staging *s;
  if (int rc = staging_for(device, &s)) return rc;
  VCUDA(cudaEventRecord(s->done, s->copy), "vision: end record");
  VCUDA(cudaStreamWaitEvent(ds_stream(), s->done, 0), "vision: end wait");
  return 0;
}

// y[rows, out] (row stride ldy) = x[rows, in] (row stride ldx) . w[out, in]^T (+ bias[out]), BF16 in and out, F32
// accumulation (cublasGemmEx, CUBLAS_COMPUTE_32F) through the dense context's handle. With a bias the output is
// prefilled with it and the GEMM runs with beta = 1: one rounding of matmul + bias.
extern "C" int ds_vision_gemm(void *ctx, int device, const void *x, int ldx, const void *w, const void *bias,
                              void *y, int ldy, int rows, int in, int out) {
  VCUDA(cudaSetDevice(device), "vision: set device");
  if (bias) {
    fill_rows<<<dim3((out + 255) / 256, rows), 256, 0, ds_stream()>>>(static_cast<bf16 *>(y),
                                                                       static_cast<const bf16 *>(bias), out, ldy);
    VLAUNCH("vision: bias fill");
  }
  cublasHandle_t blas;
  if (ds_dense_blas_on_stream(ctx, &blas)) {
    snprintf(error_message, sizeof(error_message), "vision: %s", ds_dense_error());
    return -1;
  }
  const float alpha = 1.f, beta = bias ? 1.f : 0.f;
  auto st = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &alpha, w, CUDA_R_16BF, in, x, CUDA_R_16BF,
                         ldx, &beta, y, CUDA_R_16BF, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  if (st != CUBLAS_STATUS_SUCCESS) {
    snprintf(error_message, sizeof(error_message), "vision: cublasGemmEx %dx%dx%d: %s", rows, out, in,
             cublasGetStatusString(st));
    return -1;
  }
  return 0;
}

extern "C" int ds_vision_rms_norm(int device, const void *x, const void *weight, void *out, int rows) {
  VCUDA(cudaSetDevice(device), "vision: set device");
  rms_norm<<<rows, 256, 0, ds_stream()>>>(static_cast<const bf16 *>(x), static_cast<const bf16 *>(weight),
                                          static_cast<bf16 *>(out), 1e-6f);
  VLAUNCH("vision: rms norm");
  return 0;
}

extern "C" int ds_vision_rope(int device, void *qkv, const float *table, int n) {
  VCUDA(cudaSetDevice(device), "vision: set device");
  rope_qk<<<n, HEADS * ROPE_HALF, 0, ds_stream()>>>(static_cast<bf16 *>(qkv), table, n);
  VLAUNCH("vision: rotary");
  return 0;
}

extern "C" int ds_vision_attention(int device, const void *qkv, void *out, int n) {
  VCUDA(cudaSetDevice(device), "vision: set device");
  static thread_local bool configured[MAX_DEVICES] = {};
  if (device >= 0 && device < MAX_DEVICES && !configured[device]) {
    VCUDA(cudaFuncSetAttribute(attn::attention, cudaFuncAttributeMaxDynamicSharedMemorySize, int(attn::SMEM)),
          "vision: attention shared memory");
    configured[device] = true;
  }
  attn::attention<<<dim3((n + attn::BQ - 1) / attn::BQ, HEADS), 128, attn::SMEM, ds_stream()>>>(
      static_cast<const bf16 *>(qkv), static_cast<bf16 *>(out), n, 0.125f);
  VLAUNCH("vision: attention");
  return 0;
}

extern "C" int ds_vision_swiglu(int device, const void *hidden, void *out, int rows, int inter) {
  VCUDA(cudaSetDevice(device), "vision: set device");
  const size_t total = size_t(rows) * inter;
  swiglu<<<grid_for(total), 256, 0, ds_stream()>>>(static_cast<const bf16 *>(hidden), static_cast<bf16 *>(out),
                                                   inter, total);
  VLAUNCH("vision: swiglu");
  return 0;
}

extern "C" int ds_vision_gelu(int device, void *x, size_t total) {
  VCUDA(cudaSetDevice(device), "vision: set device");
  gelu<<<grid_for(total), 256, 0, ds_stream()>>>(static_cast<bf16 *>(x), total);
  VLAUNCH("vision: gelu");
  return 0;
}

extern "C" int ds_vision_add(int device, void *x, const void *t, size_t total) {
  VCUDA(cudaSetDevice(device), "vision: set device");
  add_rows<<<grid_for(total), 256, 0, ds_stream()>>>(static_cast<bf16 *>(x), static_cast<const bf16 *>(t), total);
  VLAUNCH("vision: residual add");
  return 0;
}

extern "C" int ds_vision_unfold(int device, const void *vit, void *out, int n_h, int n_w, int llm_h, int llm_w) {
  VCUDA(cudaSetDevice(device), "vision: set device");
  unfold3<<<llm_h * llm_w, 256, 0, ds_stream()>>>(static_cast<const bf16 *>(vit), static_cast<bf16 *>(out), n_h,
                                                  n_w, llm_w);
  VLAUNCH("vision: unfold");
  return 0;
}

// Scatter `count` consecutive span positions (from `span_pos`) into chunk rows from `chunk_row`; see `merge`.
extern "C" int ds_vision_merge(int device, void *h, int h_is_bf16, int chunk_row, int span_pos, int count,
                               int llm_h, int llm_w, const void *aligner, const void *start, const void *end,
                               const void *newline) {
  VCUDA(cudaSetDevice(device), "vision: set device");
  if (count <= 0) return 0;
  const dim3 grid((LLM_DIM + 255) / 256, count);
  auto a = static_cast<const bf16 *>(aligner), s = static_cast<const bf16 *>(start),
       e = static_cast<const bf16 *>(end), nl = static_cast<const bf16 *>(newline);
  if (h_is_bf16)
    merge<<<grid, 256, 0, ds_stream()>>>(static_cast<bf16 *>(h), chunk_row, span_pos, llm_h, llm_w, a, s, e, nl);
  else
    merge<<<grid, 256, 0, ds_stream()>>>(static_cast<float *>(h), chunk_row, span_pos, llm_h, llm_w, a, s, e, nl);
  VLAUNCH("vision: merge");
  return 0;
}
