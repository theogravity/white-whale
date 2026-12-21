// F5 identity probe (docs/notes/prompt-small-levers-2026-12-20.md, section 2): can the `wq_b` prompt GEMM write its
// BF16 output from the cuBLASLt epilogue instead of FP32 + `scatter_result_b16`, with the same bits?
//
// Model-free: allocates its own buffers, reads no checkpoint, touches no engine code. It rebuilds the prompt
// executor's MXFP8 plan (native/prefill_dense.cuh `Executor::multiply_groups`: compute 32F, scale 32F, A transposed,
// VEC32_UE8M0 block scales, heuristic with a 16 MiB workspace) for the `wq_b` half on one GPU
// (N = 16,384 output rows, K = 1,280, M = 12,288 tokens and smaller chunk sizes), then compares
//   ref  = FP32 D (the engine's plan and algorithm) -> __float2bfloat16_rn (the scatter's operation)
//   heur = BF16 D with the algorithm the heuristic picks for a BF16 D
//   same = BF16 D with the BF16 heuristic's entry whose configuration equals the FP32 plan's (what the engine
//          runs; the FP32 plan's algorithm struct itself is refused on a BF16 D, AlgoCheck is printed)
// bit by bit, and prints both algorithms' configurations. Special rows add values whose BF16 rounding is a tie,
// overflows (RN gives inf, a saturating epilogue gives the max), FP32 subnormals and a NaN input.
//
// Build (CPU only): nvcc -O2 -std=c++17 -arch=sm_120 -o /tmp/qb16-probe \
//     benchmarks/micro/qb16-epilogue-probe-20261220.cu -lcublasLt
// Run (one inference GPU, under the GPU job lock): CUDA_VISIBLE_DEVICES=<uuid> /tmp/qb16-probe
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)
#define BL(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "%s:%d %s: status %d\n", __FILE__, __LINE__, #x, int(s_)); std::exit(1); } } while (0)

static size_t scale_offset(int row, int slab, int cols) {   // prefill_dense::scale_offset
    size_t tile = size_t(row / 128) * ((cols + 127) / 128) + slab / 4;
    return tile * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + slab % 4;
}
static size_t scale_bytes(int rows, int cols) { return size_t((rows + 127) / 128) * ((cols + 127) / 128) * 512; }

__global__ void to_bf16(const float *in, __nv_bfloat16 *out, size_t n) {  // scatter_result_b16's operation
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}

// Row-major MXFP8 matrix (rows x cols) quantized as quantize_input does: per 32-column block the exponent
// ceil(log2(max(peak, 1e-4) / 448)), elements RN to E4M3 after the scale.
struct Mx { std::vector<uint8_t> q, s; };
static Mx quantize(const std::vector<float> &x, int rows, int cols, int padded_rows) {
    Mx m; m.q.assign(size_t(padded_rows) * cols, 0); m.s.assign(scale_bytes(padded_rows, cols), 127);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < cols / 32; ++b) {
            float peak = 0;
            for (int c = 0; c < 32; ++c) peak = std::fmax(peak, std::fabs(x[size_t(r) * cols + b * 32 + c]));
            int e = int(std::ceil(std::log2(std::fmax(peak, 0.0001f) / 448.f)));
            for (int c = 0; c < 32; ++c)
                m.q[size_t(r) * cols + b * 32 + c] = __nv_fp8_e4m3(std::ldexp(x[size_t(r) * cols + b * 32 + c], -e)).__x;
            m.s[scale_offset(r, b, cols)] = uint8_t(e + 127);
        }
    return m;
}

struct Cfg { int id, tile, stages, splitk, red, swizzle, custom, inner, cluster; };
static Cfg cfg(const cublasLtMatmulAlgo_t &a) {
    Cfg c{}; size_t w;
    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_ID, &c.id, sizeof(c.id), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &c.tile, sizeof(c.tile), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &c.stages, sizeof(c.stages), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &c.splitk, sizeof(c.splitk), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &c.red, sizeof(c.red), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &c.swizzle, sizeof(c.swizzle), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &c.custom, sizeof(c.custom), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &c.inner, sizeof(c.inner), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &c.cluster, sizeof(c.cluster), &w);
    return c;
}
static void print_cfg(const char *what, const Cfg &c) {
    std::printf("  %-26s id=%d tile=%d stages=%d splitK=%d reduction=%d swizzle=%d custom=%d inner=%d cluster=%d\n",
                what, c.id, c.tile, c.stages, c.splitk, c.red, c.swizzle, c.custom, c.inner, c.cluster);
}
static bool same_cfg(const Cfg &a, const Cfg &b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

struct Op {
    cublasLtMatmulDesc_t op{}; cublasLtMatrixLayout_t a{}, b{}, d{};
    Op(int N, int K, int M, cudaDataType_t dt, void *sa, void *sb) {
        BL(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t t = CUBLAS_OP_T;
        BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)));
        auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        for (auto at : {CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_DESC_B_SCALE_MODE})
            BL(cublasLtMatmulDescSetAttribute(op, at, &mode, sizeof(mode)));
        BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa)));
        BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb)));
        BL(cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, K, N, K));
        BL(cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, K, M, K));
        BL(cublasLtMatrixLayoutCreate(&d, dt, N, M, N));
    }
    ~Op() { cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(d);
            cublasLtMatmulDescDestroy(op); }
};

static const size_t WS = 16u << 20;   // Workspace::algorithm_bytes

static int heuristic(cublasLtHandle_t lt, Op &o, cublasLtMatmulHeuristicResult_t *out, int want) {
    cublasLtMatmulPreference_t p; BL(cublasLtMatmulPreferenceCreate(&p));
    size_t ws = WS;
    BL(cublasLtMatmulPreferenceSetAttribute(p, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    int n = 0;
    BL(cublasLtMatmulAlgoGetHeuristic(lt, o.op, o.a, o.b, o.d, o.d, p, want, out, &n));
    cublasLtMatmulPreferenceDestroy(p);
    return n;
}

struct Cmp { size_t diff = 0, first = SIZE_MAX; uint16_t ra = 0, rb = 0; };
static Cmp compare(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
    Cmp c;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) { if (!c.diff) { c.first = i; c.ra = a[i]; c.rb = b[i]; } ++c.diff; }
    return c;
}

int main(int argc, char **argv) {
    const int N = 16384, K = 1280;
    std::vector<int> Ms = {12288, 4096, 1024, 160};   // full chunk, smaller chunks (multiples of 16)
    if (argc > 1) Ms = {std::atoi(argv[1])};
    int ver = int(cublasLtGetVersion());
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("cuBLASLt %d, device %s, N=%d K=%d\n", ver, prop.name, N, K);
    std::mt19937 rng(20261220);
    std::normal_distribution<float> nd(0.f, 1.f);
    // Weights: per-row std ~0.02 with a few larger rows; input: unit-scale activations with outliers.
    std::vector<float> w(size_t(N) * K);
    for (int r = 0; r < N; ++r) { float s = 0.02f * (1 + 4 * (r % 97 == 0));
        for (int c = 0; c < K; ++c) w[size_t(r) * K + c] = s * nd(rng); }
    Mx wq = quantize(w, N, K, N);
    cublasLtHandle_t lt; BL(cublasLtCreate(&lt));
    uint8_t *dw, *dsw; CK(cudaMalloc(&dw, wq.q.size())); CK(cudaMalloc(&dsw, wq.s.size()));
    CK(cudaMemcpy(dw, wq.q.data(), wq.q.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsw, wq.s.data(), wq.s.size(), cudaMemcpyHostToDevice));
    void *ws; CK(cudaMalloc(&ws, WS));
    int total_fail = 0;
    for (int M : Ms) {
        std::vector<float> x(size_t(M) * K);
        for (int r = 0; r < M; ++r) { float s = 1.f + 30.f * (r % 211 == 0);
            for (int c = 0; c < K; ++c) x[size_t(r) * K + c] = s * nd(rng) * (c % 64 == 5 ? 20.f : 1.f); }
        Mx xq = quantize(x, M, K, M);
        // Special rows (token 0..3 against output row 0..): ties, overflow, subnormal, NaN.
        // Token 0: one product per output row whose FP32 value is an exact BF16 tie (mantissa ...1 1000 0000 0000 0000).
        //   x[0][0] = 1 (scale 2^0), every other x[0][c] = 0; then D[r][0] = w[r][0] * 2^sw: E4M3 values have
        //   4 significant bits, so no tie; instead use two products in different 32-blocks (exact in FP32):
        //   1.0 + 2^-8 * 1.0 (block 1 scale 2^-8) = 1.00390625 = tie between BF16 1.0 and 1.0078125.
        // Token 1: overflow: 1.875*2^127 + 0.875*2^124 + 0.875*2^121 = 1.998046875*2^127, above the largest BF16
        //   (1.9921875*2^127) by more than half an ulp: RN gives inf, a saturating epilogue the BF16 max.
        // Token 2: FP32 subnormal: 1.0 * 2^-130.
        // Token 3: a NaN input element (E4M3 0x7f).
        if (M >= 4) {
            for (int c = 0; c < K; ++c) for (int t = 0; t < 4; ++t) xq.q[size_t(t) * K + c] = 0;
            auto setx = [&](int t, int c, float v, int e) {
                xq.q[size_t(t) * K + c] = __nv_fp8_e4m3(v).__x; xq.s[scale_offset(t, c / 32, K)] = uint8_t(e + 127); };
            // weights: output rows 0..7 get w[r][0] = w[r][32] = w[r][64] = 1 (scales 2^0) for the special tokens;
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < K; ++c) wq.q[size_t(r) * K + c] = 0;
                wq.q[size_t(r) * K + 0] = __nv_fp8_e4m3(1.f).__x; wq.q[size_t(r) * K + 32] = __nv_fp8_e4m3(1.f).__x;
                wq.q[size_t(r) * K + 64] = __nv_fp8_e4m3(1.f).__x;
                wq.s[scale_offset(r, 0, K)] = 127; wq.s[scale_offset(r, 1, K)] = 127; wq.s[scale_offset(r, 2, K)] = 127;
            }
            setx(0, 0, 1.f, 0); setx(0, 32, 1.f, -8);                 // 1 + 2^-8: tie (round to even -> 1.0)
            setx(1, 0, 1.875f, 127); setx(1, 32, 0.875f, 124); setx(1, 64, 0.875f, 121);
            setx(2, 0, 1.f, -127); setx(2, 32, 0.f, 0);              // 2^-127 * w(1 * 2^0) = 2^-127 (normal in FP32)
            setx(2, 0, 0.125f, -127);                                 // 2^-130: FP32 subnormal
            xq.q[size_t(3) * K + 0] = 0x7f; xq.s[scale_offset(3, 0, K)] = 127;   // NaN
            CK(cudaMemcpy(dw, wq.q.data(), wq.q.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dsw, wq.s.data(), wq.s.size(), cudaMemcpyHostToDevice));
        }
        uint8_t *dx, *dsx; CK(cudaMalloc(&dx, xq.q.size())); CK(cudaMalloc(&dsx, xq.s.size()));
        CK(cudaMemcpy(dx, xq.q.data(), xq.q.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsx, xq.s.data(), xq.s.size(), cudaMemcpyHostToDevice));
        const size_t n = size_t(N) * M;
        float *d32; __nv_bfloat16 *ref, *heur, *same;
        CK(cudaMalloc(&d32, n * 4)); CK(cudaMalloc(&ref, n * 2)); CK(cudaMalloc(&heur, n * 2)); CK(cudaMalloc(&same, n * 2));
        // C is never read with beta = 0: fill the BF16 outputs with NaN first to show it.
        CK(cudaMemset(heur, 0xff, n * 2)); CK(cudaMemset(same, 0xff, n * 2));
        Op o32(N, K, M, CUDA_R_32F, dsw, dsx), o16(N, K, M, CUDA_R_16BF, dsw, dsx);
        cublasLtMatmulHeuristicResult_t h32[1]{}, h16[16]{};
        if (heuristic(lt, o32, h32, 1) < 1) { std::printf("M=%d: no FP32 algorithm\n", M); return 2; }
        int n16 = heuristic(lt, o16, h16, 16);
        float one = 1.f, zero = 0.f;
        BL(cublasLtMatmul(lt, o32.op, &one, dw, o32.a, dx, o32.b, &zero, d32, o32.d, d32, o32.d, &h32[0].algo, ws, WS, 0));
        to_bf16<<<(n + 255) / 256, 256>>>(d32, ref, n);
        std::printf("M=%d\n", M);
        Cfg c32 = cfg(h32[0].algo);
        print_cfg("FP32 D (engine plan):", c32);
        bool in_list = false;
        for (int i = 0; i < n16; ++i) { Cfg c = cfg(h16[i].algo); if (same_cfg(c, c32)) in_list = true;
            char lbl[48]; std::snprintf(lbl, sizeof lbl, "BF16 D heuristic #%d:", i); if (i < 4) print_cfg(lbl, c); }
        std::printf("  BF16 heuristic returned %d; FP32 config among them: %s\n", n16, in_list ? "yes" : "no");
        if (n16 < 1) { std::printf("  no BF16 algorithm\n"); return 2; }
        BL(cublasLtMatmul(lt, o16.op, &one, dw, o16.a, dx, o16.b, &zero, heur, o16.d, heur, o16.d, &h16[0].algo, ws, WS, 0));
        cublasLtMatmulHeuristicResult_t chk{};
        cublasStatus_t st = cublasLtMatmulAlgoCheck(lt, o16.op, o16.a, o16.b, o16.d, o16.d, &h32[0].algo, &chk);
        std::printf("  FP32 algorithm struct on a BF16 D: AlgoCheck status %d (workspace %zu)\n", int(st), chk.workspaceSize);
        int match = -1;
        for (int i = 0; i < n16 && match < 0; ++i)
            if (same_cfg(cfg(h16[i].algo), c32) && h16[i].workspaceSize <= WS) match = i;
        bool forced = match >= 0;
        std::printf("  BF16 entry with the FP32 configuration: %s\n", forced ? std::to_string(match).c_str() : "none");
        if (forced)
            BL(cublasLtMatmul(lt, o16.op, &one, dw, o16.a, dx, o16.b, &zero, same, o16.d, same, o16.d, &h16[match].algo, ws, WS, 0));
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> hr(n), hh(n), hs(n);
        std::vector<float> hf(n);
        CK(cudaMemcpy(hr.data(), ref, n * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hh.data(), heur, n * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs.data(), same, n * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hf.data(), d32, n * 4, cudaMemcpyDeviceToHost));
        // Special values: D[r][t] is at t * N + r (column-major N x M).
        if (M >= 4) for (int t = 0; t < 4; ++t) {
            size_t i = size_t(t) * N + 0; uint32_t fb; std::memcpy(&fb, &hf[i], 4);
            std::printf("  special token %d: fp32 0x%08x (%g) -> ref 0x%04x heur 0x%04x same 0x%04x\n",
                        t, fb, hf[i], hr[i], hh[i], forced ? hs[i] : 0);
        }
        // Rounding-class census on the ordinary elements (rows >= 8 or tokens >= 4).
        size_t ties = 0, inexact = 0;
        for (size_t i = 0; i < n; ++i) { uint32_t b; std::memcpy(&b, &hf[i], 4);
            uint32_t low = b & 0xffff; if (low) ++inexact; if (low == 0x8000) ++ties; }
        std::printf("  elements %zu: inexact in BF16 %zu, exact ties %zu\n", n, inexact, ties);
        Cmp ch = compare(hr, hh);
        std::printf("  heur vs ref: %zu differing BF16 values", ch.diff);
        if (ch.diff) std::printf(" (first at %zu: ref 0x%04x heur 0x%04x)", ch.first, ch.ra, ch.rb);
        std::printf("\n");
        if (ch.diff) ++total_fail;
        if (forced) {
            Cmp cs = compare(hr, hs);
            std::printf("  same vs ref: %zu differing BF16 values", cs.diff);
            if (cs.diff) std::printf(" (first at %zu: ref 0x%04x same 0x%04x)", cs.first, cs.ra, cs.rb);
            std::printf("\n");
            if (cs.diff) ++total_fail;
        }
        CK(cudaFree(dx)); CK(cudaFree(dsx)); CK(cudaFree(d32)); CK(cudaFree(ref)); CK(cudaFree(heur)); CK(cudaFree(same));
    }
    std::printf("verdict: %s\n", total_fail ? "NOT bit-identical" : "bit-identical on every case");
    return total_fail ? 1 : 0;
}
