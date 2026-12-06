// engine/src/inkling2/hip/ink_hip_blaslt.hpp
// Dynamic zero-link-dependency hipBLASLt wrapper for high-TFLOP Tensile BF16/FP16 GEMM on AMD RDNA3/3.5/4.
// Loads libhipblaslt.{dll,so.1,so} at runtime; cleanly falls back to native Wave32 WMMA/fdot2 kernels if unavailable.
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#pragma once

#include "strata/hip_uma_guard.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

#endif

namespace strata::inkling2::hip {

// ABI-exact minimal C definitions matching ROCm hipblaslt.h + hip/library_types.h + hipblas-common.h
struct DynBlasLtAlgo {
    uint8_t data[16]{};
    size_t max_workspace_bytes = 0;
};

struct DynBlasLtHeurResult {
    DynBlasLtAlgo algo{};
    size_t workspaceSize = 0;
    int32_t state = 0;
    float wavesCount = 1.0f;
    int reserved[4]{};
};


namespace rb_tune_detail {

static constexpr int      kOpNone         = 111;
static constexpr int      kOpTrans        = 112;
static constexpr int      kTypeF16R       = 150;
static constexpr int      kTypeF32R       = 151;
static constexpr int      kTypeBF16R      = 168;
static constexpr int      kAlgoStandard   = 0;
static constexpr int      kAlgoSolIndex   = 1;
static constexpr uint32_t kFlagsNone      = 0u;
static constexpr int      kPtrModeHost    = 0;
static constexpr int      kStSuccess      = 0;
static constexpr int      kStNotImpl      = 2;
static constexpr int      kStInternalErr  = 6;
static constexpr int      kStExcluded     = 14;
static constexpr int      kStArchMismatch = 15;

static constexpr uint32_t kMaxRefusals  = 3;
static constexpr size_t   kCanaryFloats = 1024;
static constexpr float    kCanaryVal    = -98765.125f;
static constexpr double   kMaxRelL2     = 1.0e-4;
static constexpr double   kElemAbsTol   = 5.0e-4;
static constexpr double   kElemRelTol   = 5.0e-4;

inline uint16_t f32_to_f16_bits(float value) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        if ((mant & 0x00001000u) && ((mant & 0x00002FFFu) != 0x00001000u)) mant += 0x00002000u;
        return static_cast<uint16_t>(sign | (mant >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t rb = mant & 0x00001000u, st = mant & 0x00000FFFu, lsb = mant & 0x00002000u;
    uint32_t rnd = mant + ((rb && (st || lsb)) ? 0x00002000u : 0u);
    if (rnd & 0x00800000u) {
        rnd = 0; exp += 1;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rnd >> 13));
}

inline int env_int(const char* name, int def_v) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_v;
    if (std::strcmp(v, "eager") == 0 || std::strcmp(v, "EAGER") == 0) return 2;
    char* end = nullptr;
    long r = std::strtol(v, &end, 10);
    return (end == v) ? def_v : static_cast<int>(r);
}

inline double env_double(const char* name, double def_v) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_v;
    char* end = nullptr;
    double r = std::strtod(v, &end);
    return (end == v || !std::isfinite(r)) ? def_v : r;
}

inline std::string env_str(const char* name) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string();
}

inline std::string strip_arch(const std::string& s) {
    auto p = s.find(':');
    return (p == std::string::npos) ? s : s.substr(0, p);
}

inline std::string extract_sramecc(const std::string& s) {
    auto p = s.find("sramecc");
    if (p == std::string::npos) return "";
    auto e = s.find(':', p);
    return (e == std::string::npos) ? s.substr(p) : s.substr(p, e - p);
}

inline std::string sanitize_ver(std::string v) {
    while (!v.empty() && (v.back() == '.' || v.back() == '\n' || v.back() == '\r' || v.back() == ' ')) v.pop_back();
    for (char& c : v) if (std::isspace(static_cast<unsigned char>(c))) c = '_';
    return v;
}

inline bool is_dir_path(const std::string& path) {
#if !defined(_WIN32)
    struct stat st {};
    if (::stat(path.c_str(), &st) == 0) return S_ISDIR(st.st_mode);
#endif
    return !path.empty() && path.back() == '/';
}

inline void ensure_parents(const std::string& fp) {
#if !defined(_WIN32)
    auto slash = fp.find_last_of('/');
    if (slash == std::string::npos || slash == 0) return;
    std::string dir = fp.substr(0, slash), cur;
    size_t st = 0;
    if (dir[0] == '/') { cur = "/"; st = 1; }
    while (st < dir.size()) {
        auto nx = dir.find('/', st);
        std::string part = (nx == std::string::npos) ? dir.substr(st) : dir.substr(st, nx - st);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur += '/';
            cur += part;
            ::mkdir(cur.c_str(), 0755);
        }
        if (nx == std::string::npos) break;
        st = nx + 1;
    }
#else
    (void)fp;
#endif
}

inline std::string default_cache_file(const std::string& base_arch, const std::string& ver) {
    const std::string fname = base_arch + "-rocblas-" + ver + ".txt";
    std::string xdg = env_str("XDG_CACHE_HOME");
    if (!xdg.empty()) return xdg + "/strata/rocblas/" + fname;
    std::string home = env_str("HOME");
    if (!home.empty()) return home + "/.cache/strata/rocblas/" + fname;
    return "/tmp/strata-rocblas-" + fname;
}

inline std::pair<int32_t, int32_t> moe_token_bucket(int32_t n) noexcept {
    if (n <= 4)   return {0, 0};
    if (n <= 8)   return {5, 8};
    if (n <= 16)  return {9, 16};
    if (n <= 24)  return {17, 24};
    if (n <= 32)  return {25, 32};
    if (n <= 48)  return {33, 48};
    if (n <= 64)  return {49, 64};
    if (n <= 96)  return {65, 96};
    if (n <= 128) return {97, 128};
    if (n <= 192) return {129, 192};
    if (n <= 256) return {193, 256};
    if (n <= 384) return {257, 384};
    if (n <= 512) return {385, 512};
    int32_t hi = 512, lo = 513;
    while (hi < n && hi < (1 << 20)) { lo = hi + 1; hi <<= 1; }
    return {lo, hi};
}

inline bool stream_capturing(hipStream_t st) noexcept {
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    return (hipStreamIsCapturing(st, &cs) == hipSuccess) && (cs != hipStreamCaptureStatusNone);
}

struct DevBuf {
    void* ptr = nullptr;
    ~DevBuf() { if (ptr) (void)hipFree(ptr); }
    bool alloc(size_t b) noexcept {
        if (ptr) { (void)hipFree(ptr); ptr = nullptr; }
        return b == 0 || hipMalloc(&ptr, b) == hipSuccess;
    }
};

struct DevEv {
    hipEvent_t ev = nullptr;
    ~DevEv() { if (ev) (void)hipEventDestroy(ev); }
    bool create() noexcept { return hipEventCreate(&ev) == hipSuccess; }
};

struct ShapeKey {
    int32_t transA = kOpTrans, transB = kOpNone;
    int32_t m = 0, n_bucket = 0, k = 0;
    uint8_t beta_nz = 0;
    bool operator==(const ShapeKey& o) const noexcept {
        return transA == o.transA && transB == o.transB &&
               m == o.m && n_bucket == o.n_bucket && k == o.k && beta_nz == o.beta_nz;
    }
};

struct ShapeKeyHash {
    size_t operator()(const ShapeKey& x) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(static_cast<uint64_t>(x.transA)); mix(static_cast<uint64_t>(x.transB));
        mix(static_cast<uint64_t>(x.m));      mix(static_cast<uint64_t>(x.n_bucket));
        mix(static_cast<uint64_t>(x.k));      mix(static_cast<uint64_t>(x.beta_nz));
        return static_cast<size_t>(h);
    }
};

struct TunedEntry {
    std::atomic<int32_t>  sol{0};
    std::atomic<uint32_t> refusals{0};
    std::atomic<uint8_t>  logged{0};
    double gain_x  = 1.0;
    double max_abs = 0.0;
    double rel_l2  = 0.0;
};

}  // namespace rb_tune_detail

class HipBlasLtRunner {
public:
    static constexpr int kTypeF32  = 0;   // HIP_R_32F
    static constexpr int kTypeF16  = 2;   // HIP_R_16F
    static constexpr int kTypeBF16 = 14;  // HIP_R_16BF
    static constexpr int kOpN      = 111; // HIPBLAS_OP_N
    static constexpr int kOpT      = 112; // HIPBLAS_OP_T
    static constexpr int kCompF32  = 2;   // HIPBLAS_COMPUTE_32F
    static constexpr int kAttrTransA = 0;
    static constexpr int kAttrTransB = 1;
    static constexpr int kPrefMaxWs  = 1;

    ~HipBlasLtRunner() { release(); }

    bool init(bool is_uma, strata::hip_uma::AmdGen gen, const char* arch_name = nullptr) noexcept {
        release();
        if (gen == strata::hip_uma::AmdGen::Rdna2 || gen == strata::hip_uma::AmdGen::Unknown) {
#if !defined(_WIN32)
            bool rb_en = arch_name ? strata::hip_uma::is_amd_gfx9_arch(arch_name)
                                   : (gen == strata::hip_uma::AmdGen::Unknown);
            if (const char* env = std::getenv("STRATA_HIPBLASLT")) rb_en = (std::atoi(env) != 0);
            if (rb_en && init_rocblas(arch_name)) return true;
#endif
            return false;
        }
        // Default ON for RDNA4 (gfx120x, tuned ROCm 7 Tensile BF16->FP32); default OFF for RDNA3/3.5
        // (native Wave32 k_bf16_wmma_bf16_64x128 + fdot2<8> beats Windows/ROCm gfx1151 Tensile by +26-42%).
        // Override explicitly via STRATA_HIPBLASLT=1 or STRATA_HIPBLASLT=0.
        bool enable = (gen == strata::hip_uma::AmdGen::Rdna4);
        if (const char* env = std::getenv("STRATA_HIPBLASLT")) {
            enable = (std::atoi(env) != 0);
        }
        if (!enable) return false;

#ifdef _WIN32
        lib_ = static_cast<void*>(LoadLibraryA("libhipblaslt.dll"));
        if (!lib_) lib_ = static_cast<void*>(LoadLibraryA("hipblaslt.dll"));
#else
        lib_ = dlopen("libhipblaslt.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib_) lib_ = dlopen("libhipblaslt.so", RTLD_LAZY | RTLD_LOCAL);
#endif
        if (!lib_) return false;

        auto sym = [&](const char* name) -> void* {
#ifdef _WIN32
            return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib_), name));
#else
            return dlsym(lib_, name);
#endif
        };

        fn_create_           = reinterpret_cast<FnCreate>(sym("hipblasLtCreate"));
        fn_destroy_          = reinterpret_cast<FnDestroy>(sym("hipblasLtDestroy"));
        fn_md_create_        = reinterpret_cast<FnMdCreate>(sym("hipblasLtMatmulDescCreate"));
        fn_md_destroy_       = reinterpret_cast<FnMdDestroy>(sym("hipblasLtMatmulDescDestroy"));
        fn_md_set_           = reinterpret_cast<FnMdSet>(sym("hipblasLtMatmulDescSetAttribute"));
        fn_ml_create_        = reinterpret_cast<FnMlCreate>(sym("hipblasLtMatrixLayoutCreate"));
        fn_ml_destroy_       = reinterpret_cast<FnMlDestroy>(sym("hipblasLtMatrixLayoutDestroy"));
        fn_pref_create_      = reinterpret_cast<FnPrefCreate>(sym("hipblasLtMatmulPreferenceCreate"));
        fn_pref_destroy_     = reinterpret_cast<FnPrefDestroy>(sym("hipblasLtMatmulPreferenceDestroy"));
        fn_pref_set_         = reinterpret_cast<FnPrefSet>(sym("hipblasLtMatmulPreferenceSetAttribute"));
        fn_get_heur_         = reinterpret_cast<FnGetHeur>(sym("hipblasLtMatmulAlgoGetHeuristic"));
        fn_matmul_           = reinterpret_cast<FnMatmul>(sym("hipblasLtMatmul"));

        if (!fn_create_ || !fn_destroy_ || !fn_md_create_ || !fn_md_destroy_ || !fn_md_set_ ||
            !fn_ml_create_ || !fn_ml_destroy_ || !fn_pref_create_ || !fn_pref_destroy_ ||
            !fn_pref_set_ || !fn_get_heur_ || !fn_matmul_) {
            release();
            return false;
        }
        if (fn_create_(&handle_) != 0 || !handle_) {
            release();
            return false;
        }
        if (fn_pref_create_(&pref_) != 0 || !pref_) {
            release();
            return false;
        }
        ws_bytes_ = 32ULL << 20;
        if (strata::hip_uma::alloc_gpu_buffer(ws_, ws_bytes_, is_uma) != hipSuccess) {
            ws_bytes_ = 8ULL << 20;
            if (strata::hip_uma::alloc_gpu_buffer(ws_, ws_bytes_, is_uma) != hipSuccess) {
                ws_bytes_ = 0;
            }
        }
        // ROCm 10.2.0 hipBLASLt 1.5.0: clamp workspace size to UINT32_MAX to avoid 32-bit internal offset overflow.
        if (ws_bytes_ > static_cast<size_t>(UINT32_MAX)) ws_bytes_ = static_cast<size_t>(UINT32_MAX);
        const uint64_t max_ws = static_cast<uint64_t>(ws_bytes_);
        (void)fn_pref_set_(pref_, kPrefMaxWs, &max_ws, sizeof(max_ws));
        ready_ = true;
        return true;
    }

    bool ready() const noexcept { return ready_; }

    // One-time warmup inside backend init(): pays the ~600ms lazy Tensile library load at startup
    // instead of the user's first prompt TTFT, and pre-caches common trunk (M, N, K) shapes!
    void warmup(bool is_uma, hipStream_t stream) noexcept {
        if (!ready_) return;
        strata::hip_uma::GpuBuffer da, db, dc;
        if (strata::hip_uma::alloc_gpu_buffer(da, 64u * 64u * 2u, is_uma) == hipSuccess &&
            strata::hip_uma::alloc_gpu_buffer(db, 64u * 64u * 2u, is_uma) == hipSuccess &&
            strata::hip_uma::alloc_gpu_buffer(dc, 64u * 64u * 4u, is_uma) == hipSuccess) {
            (void)hipMemsetAsync(da.dev_ptr, 0, da.bytes, stream);
            (void)hipMemsetAsync(db.dev_ptr, 0, db.bytes, stream);
            if (use_rocblas_) {
                if (rb_bf16_ok_) {
                    rb_bf16_ok_ = gemm_bf16_f32(reinterpret_cast<const uint16_t*>(da.dev_ptr),
                                                reinterpret_cast<const uint16_t*>(db.dev_ptr),
                                                reinterpret_cast<float*>(dc.dev_ptr),
                                                64, 64, 64, stream, 1.0f);
                }
                (void)gemm_f16_f32(da.dev_ptr, db.dev_ptr,
                                   reinterpret_cast<float*>(dc.dev_ptr),
                                   64, 64, 64, stream, 1.0f);
            } else {
                (void)gemm_bf16_f32(reinterpret_cast<const uint16_t*>(da.dev_ptr),
                                    reinterpret_cast<const uint16_t*>(db.dev_ptr),
                                    reinterpret_cast<float*>(dc.dev_ptr),
                                    64, 64, 64, stream, 1.0f);
            }
            (void)hipStreamSynchronize(stream);
        }
        strata::hip_uma::free_gpu_buffer(da);
        strata::hip_uma::free_gpu_buffer(db);
        strata::hip_uma::free_gpu_buffer(dc);
    }

    // Row-major Y[M, N] = alpha * (X[M, K] @ W[N, K]^T) via column-major Y^T[N, M] = alpha * ((W^T)^T[N, K] @ X^T[K, M])
    bool gemm_tn(int in_type, int out_type,
                 const void* W_nk, const void* X_mk, void* Y_mn,
                 int M, int N, int K, hipStream_t stream, float alpha = 1.0f) noexcept {
        if (!ready_ || M <= 0 || N <= 0 || K <= 0) return false;
        if (use_rocblas_) {
            if (in_type == kTypeBF16 && !rb_bf16_ok_) return false;
            if (in_type == kTypeF16 && out_type == kTypeF32 &&
                rb_tuner_active_ && !rb_tuner_disabled_.load(std::memory_order_relaxed) &&
                N >= 256 && K >= 256) {
                if (gemm_rocblas_hss_tuned(stream, N, M, K, alpha, W_nk, X_mk, Y_mn)) return true;
            }
            const int rb_in  = (in_type == kTypeF16) ? 150 : (in_type == kTypeBF16 ? 168 : 151);
            const int rb_out = (out_type == kTypeF32) ? 151 : (out_type == kTypeF16 ? 150 : 168);
            if (fn_rb_set_stream_(rb_handle_, stream) != 0) return false;
            const float beta = 0.0f;
            const int32_t st = fn_rb_gemm_ex_(
                rb_handle_, 112, 111, N, M, K, &alpha,
                W_nk, rb_in, K, X_mk, rb_in, K, &beta,
                Y_mn, rb_out, N, Y_mn, rb_out, N,
                151, 0, 0, 0);
            if (st == 0) rb_def_launches_.fetch_add(1, std::memory_order_relaxed);
            return st == 0;
        }
        const PlanKey key{in_type, out_type, M, N, K};
        auto it = cache_.find(key);
        if (it == cache_.end()) {
            CachedPlan cp{};
            if (build_plan(key, cp)) {
                it = cache_.emplace(key, cp).first;
            } else {
                cp.valid = false;
                it = cache_.emplace(key, cp).first;
            }
        }
        const CachedPlan& plan = it->second;
        if (!plan.valid) return false;

        const float beta = 0.0f;
        const int32_t st = fn_matmul_(
            handle_, plan.md,
            &alpha,
            W_nk, plan.ad,
            X_mk, plan.bd,
            &beta,
            Y_mn, plan.cd,
            Y_mn, plan.dd,
            &plan.algo,
            ws_.dev_ptr, ws_bytes_,
            stream);
        return st == 0;
    }

    bool gemm_bf16_f32(const uint16_t* W_nk, const uint16_t* X_mk, float* Y_mn,
                       int M, int N, int K, hipStream_t stream, float alpha = 1.0f) noexcept {
        return gemm_tn(kTypeBF16, kTypeF32, W_nk, X_mk, Y_mn, M, N, K, stream, alpha);
    }

    bool gemm_f16_f32(const void* W_nk, const void* X_mk, float* Y_mn,
                      int M, int N, int K, hipStream_t stream, float alpha = 1.0f) noexcept {
        return gemm_tn(kTypeF16, kTypeF32, W_nk, X_mk, Y_mn, M, N, K, stream, alpha);
    }

    void release() noexcept {
        for (auto& kv : cache_) {
            const auto& cp = kv.second;
            if (cp.ad && fn_ml_destroy_) fn_ml_destroy_(cp.ad);
            if (cp.bd && fn_ml_destroy_) fn_ml_destroy_(cp.bd);
            if (cp.cd && fn_ml_destroy_) fn_ml_destroy_(cp.cd);
            if (cp.dd && fn_ml_destroy_) fn_ml_destroy_(cp.dd);
            if (cp.md && fn_md_destroy_) fn_md_destroy_(cp.md);
        }
        cache_.clear();
        if (pref_ && fn_pref_destroy_) { fn_pref_destroy_(pref_); pref_ = nullptr; }
        if (handle_ && fn_destroy_) { fn_destroy_(handle_); handle_ = nullptr; }
        strata::hip_uma::free_gpu_buffer(ws_);
        ws_bytes_ = 0;
        if (lib_) {
#ifdef _WIN32
            FreeLibrary(static_cast<HMODULE>(lib_));
#else
            dlclose(lib_);
#endif
            lib_ = nullptr;
        }
        rb_print_exit_summary();
        {
            std::lock_guard<std::mutex> tl(rb_table_mu_);
            rb_table_.clear();
        }
        rb_tuner_active_ = false;
        rb_tuner_disabled_.store(false, std::memory_order_relaxed);
        rb_last_stream_ = nullptr;
        if (rb_handle_ && fn_rb_destroy_) { fn_rb_destroy_(rb_handle_); rb_handle_ = nullptr; }
        if (rb_lib_) {
            if (rb_lib_owned_) {
#ifdef _WIN32
                FreeLibrary(static_cast<HMODULE>(rb_lib_));
#else
                dlclose(rb_lib_);
#endif
            }
            rb_lib_ = nullptr;
            rb_lib_owned_ = false;
        }
        use_rocblas_ = false;
        rb_bf16_ok_ = false;
        ready_ = false;
    }

private:
    struct PlanKey {
        int in_type, out_type, M, N, K;
        bool operator==(const PlanKey& o) const noexcept {
            return in_type == o.in_type && out_type == o.out_type && M == o.M && N == o.N && K == o.K;
        }
    };
    struct PlanKeyHash {
        size_t operator()(const PlanKey& k) const noexcept {
            size_t h = static_cast<size_t>(k.in_type) * 1315423911u;
            h ^= static_cast<size_t>(k.out_type) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.M) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.N) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.K) + 0x9e3779b9u + (h << 6) + (h >> 2);
            return h;
        }
    };
    struct CachedPlan {
        bool valid = false;
        void* md = nullptr;
        void* ad = nullptr;
        void* bd = nullptr;
        void* cd = nullptr;
        void* dd = nullptr;
        DynBlasLtAlgo algo{};
    };

    bool build_plan(const PlanKey& k, CachedPlan& out) noexcept {
        if (fn_md_create_(&out.md, kCompF32, kTypeF32) != 0) return false;
        const int32_t ta = kOpT, tb = kOpN;
        if (fn_md_set_(out.md, kAttrTransA, &ta, sizeof(ta)) != 0 ||
            fn_md_set_(out.md, kAttrTransB, &tb, sizeof(tb)) != 0) {
            return false;
        }
        // Column-major A = W^T [K, N] (transA=T -> [N, K]), B = X^T [K, M], C=D = Y^T [N, M]
        if (fn_ml_create_(&out.ad, k.in_type,  static_cast<uint64_t>(k.K), static_cast<uint64_t>(k.N), static_cast<int64_t>(k.K)) != 0 ||
            fn_ml_create_(&out.bd, k.in_type,  static_cast<uint64_t>(k.K), static_cast<uint64_t>(k.M), static_cast<int64_t>(k.K)) != 0 ||
            fn_ml_create_(&out.cd, k.out_type, static_cast<uint64_t>(k.N), static_cast<uint64_t>(k.M), static_cast<int64_t>(k.N)) != 0 ||
            fn_ml_create_(&out.dd, k.out_type, static_cast<uint64_t>(k.N), static_cast<uint64_t>(k.M), static_cast<int64_t>(k.N)) != 0) {
            return false;
        }
        DynBlasLtHeurResult res[4]{};
        int returned = 0;
        if (fn_get_heur_(handle_, out.md, out.ad, out.bd, out.cd, out.dd, pref_, 4, res, &returned) != 0 || returned <= 0) {
            return false;
        }
        for (int i = 0; i < returned; ++i) {
            if (res[i].state == 0 && res[i].workspaceSize <= ws_bytes_) {
                out.algo = res[i].algo;
                out.valid = true;
                return true;
            }
        }
        return false;
    }

    using FnCreate      = int32_t (*)(void**);
    using FnDestroy     = int32_t (*)(void*);
    using FnMdCreate    = int32_t (*)(void**, int, int);
    using FnMdDestroy   = int32_t (*)(void*);
    using FnMdSet       = int32_t (*)(void*, int, const void*, size_t);
    using FnMlCreate    = int32_t (*)(void**, int, uint64_t, uint64_t, int64_t);
    using FnMlDestroy   = int32_t (*)(void*);
    using FnPrefCreate  = int32_t (*)(void**);
    using FnPrefDestroy = int32_t (*)(void*);
    using FnPrefSet     = int32_t (*)(void*, int, const void*, size_t);
    using FnGetHeur     = int32_t (*)(void*, void*, void*, void*, void*, void*, void*, int, DynBlasLtHeurResult*, int*);
    using FnMatmul      = int32_t (*)(void*, void*, const void*, const void*, void*, const void*, void*,
                                      const void*, const void*, void*, void*, void*, const DynBlasLtAlgo*,
                                      void*, size_t, hipStream_t);

    void* lib_ = nullptr;
    void* handle_ = nullptr;
    void* pref_ = nullptr;
    strata::hip_uma::GpuBuffer ws_{};
    size_t ws_bytes_ = 0;
    bool ready_ = false;
    std::unordered_map<PlanKey, CachedPlan, PlanKeyHash> cache_;

    FnCreate      fn_create_       = nullptr;
    FnDestroy     fn_destroy_      = nullptr;
    FnMdCreate    fn_md_create_    = nullptr;
    FnMdDestroy   fn_md_destroy_   = nullptr;
    FnMdSet       fn_md_set_       = nullptr;
    FnMlCreate    fn_ml_create_    = nullptr;
    FnMlDestroy   fn_ml_destroy_   = nullptr;
    FnPrefCreate  fn_pref_create_  = nullptr;
    FnPrefDestroy fn_pref_destroy_ = nullptr;
    FnPrefSet     fn_pref_set_     = nullptr;
    FnGetHeur     fn_get_heur_     = nullptr;
    FnMatmul      fn_matmul_       = nullptr;

    using FnRbCreate         = int32_t (*)(void**);
    using FnRbDestroy        = int32_t (*)(void*);
    using FnRbSetStream      = int32_t (*)(void*, hipStream_t);
    using FnRbSetPtrMode     = int32_t (*)(void*, int);
    using FnRbInit           = void (*)(void);
    using FnRbVerSize        = int32_t (*)(size_t*);
    using FnRbVerStr         = int32_t (*)(char*, size_t);
    using FnRbGemmEx         = int32_t (*)(void*, int, int, int32_t, int32_t, int32_t,
                                           const void*, const void*, int, int32_t,
                                           const void*, int, int32_t, const void*,
                                           const void*, int, int32_t, void*, int, int32_t,
                                           int, int, int32_t, uint32_t);
    using FnRbGetSolutions   = int32_t (*)(void*, int, int, int32_t, int32_t, int32_t,
                                           const void*, const void*, int, int32_t,
                                           const void*, int, int32_t, const void*,
                                           const void*, int, int32_t, void*, int, int32_t,
                                           int, int, uint32_t, int32_t*, int32_t*);
    using FnRbGetSolsByType  = int32_t (*)(void*, int, int, int, uint32_t, int32_t*, int32_t*);

    void* rb_lib_          = nullptr;
    bool  rb_lib_owned_    = false;
    void* rb_handle_       = nullptr;
    bool  use_rocblas_     = false;
    bool  rb_bf16_ok_      = false;
    bool  rb_beta_ok_      = false;
    bool  rb_tuner_active_ = false;
    hipStream_t rb_last_stream_ = nullptr;

    FnRbCreate        fn_rb_create_      = nullptr;
    FnRbDestroy       fn_rb_destroy_     = nullptr;
    FnRbSetStream     fn_rb_set_stream_  = nullptr;
    FnRbSetPtrMode    fn_rb_set_ptrmode_ = nullptr;
    FnRbInit          fn_rb_initialize_  = nullptr;
    FnRbVerSize       fn_rb_ver_size_    = nullptr;
    FnRbVerStr        fn_rb_ver_str_     = nullptr;
    FnRbGemmEx        fn_rb_gemm_ex_     = nullptr;
    FnRbGetSolutions  fn_rb_get_sols_    = nullptr;
    FnRbGetSolsByType fn_rb_sols_by_typ_ = nullptr;

    int         rb_dev_id_      = 0;
    int         rb_cu_count_    = 0;
    int         rb_verbose_     = 0;
    int         rb_autotune_    = 0;
    double      rb_min_gain_    = 1.05;
    int         rb_max_cands_   = 128;
    std::string rb_loaded_so_;
    std::string rb_full_arch_;
    std::string rb_base_arch_;
    std::string rb_sramecc_;
    std::string rb_ver_str_;
    std::string rb_tuning_env_;
    std::string rb_cache_path_;

    std::mutex  rb_handle_mu_;
    std::mutex  rb_table_mu_;
    std::unordered_map<rb_tune_detail::ShapeKey, std::shared_ptr<rb_tune_detail::TunedEntry>,
                       rb_tune_detail::ShapeKeyHash> rb_table_;
    std::atomic<bool>     rb_tuner_disabled_{false};
    std::atomic<uint64_t> rb_tuned_launches_{0};
    std::atomic<uint64_t> rb_def_launches_{0};
    std::atomic<uint64_t> rb_fallbacks_{0};
    std::atomic<uint64_t> rb_rollbacks_{0};

    void rb_print_exit_summary() const noexcept {
        const uint64_t t = rb_tuned_launches_.load(std::memory_order_relaxed);
        const uint64_t d = rb_def_launches_.load(std::memory_order_relaxed);
        const uint64_t f = rb_fallbacks_.load(std::memory_order_relaxed);
        const uint64_t r = rb_rollbacks_.load(std::memory_order_relaxed);
        if (use_rocblas_ && (rb_verbose_ >= 1 || f > 0 || r > 0)) {
            std::fprintf(stderr,
                "[strata][rocblas][dev%d] exit summary: tuned_launches=%llu default_launches=%llu fallbacks=%llu rollbacks=%llu\n",
                rb_dev_id_, static_cast<unsigned long long>(t), static_cast<unsigned long long>(d),
                static_cast<unsigned long long>(f), static_cast<unsigned long long>(r));
        }
    }

    void rb_redirect_cache_on_mismatch() {
        std::string safe = rb_tune_detail::default_cache_file(rb_base_arch_, rb_ver_str_);
        if (rb_autotune_ > 0 && safe != rb_cache_path_) {
            std::fprintf(stderr,
                "[strata][rocblas][dev%d] preserving mismatched file '%s'; autotune writes to '%s'\n",
                rb_dev_id_, rb_cache_path_.c_str(), safe.c_str());
            rb_cache_path_ = std::move(safe);
        }
    }

    void rb_load_tuning_file() {
        if (rb_cache_path_.empty()) return;
        std::ifstream ifs(rb_cache_path_);
        if (!ifs.is_open()) {
            if (!rb_tuning_env_.empty() && rb_autotune_ == 0) {
                std::fprintf(stderr, "[strata][rocblas][dev%d] tuning disabled: cannot open '%s'\n",
                             rb_dev_id_, rb_cache_path_.c_str());
            }
            return;
        }
        std::string line;
        if (!std::getline(ifs, line)) return;
        std::istringstream hdr(line);
        std::string magic, f_arch, f_ver;
        hdr >> magic >> f_arch >> f_ver;
        if (magic != "STRATA_ROCBLAS_TUNING_V1") {
            std::fprintf(stderr, "[strata][rocblas][dev%d] refusing '%s': bad header '%s'\n",
                         rb_dev_id_, rb_cache_path_.c_str(), magic.c_str());
            rb_redirect_cache_on_mismatch();
            return;
        }
        const std::string f_base = rb_tune_detail::strip_arch(f_arch);
        const std::string f_cver = rb_tune_detail::sanitize_ver(f_ver);
        if (f_base != rb_base_arch_ || f_cver != rb_ver_str_) {
            std::fprintf(stderr,
                "[strata][rocblas][dev%d] refusing '%s': mismatch (file=%s/%s vs runtime=%s/%s)\n",
                rb_dev_id_, rb_cache_path_.c_str(), f_arch.c_str(), f_cver.c_str(),
                rb_base_arch_.c_str(), rb_ver_str_.c_str());
            rb_redirect_cache_on_mismatch();
            return;
        }
        std::unordered_map<rb_tune_detail::ShapeKey, std::shared_ptr<rb_tune_detail::TunedEntry>,
                           rb_tune_detail::ShapeKeyHash> loaded;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            if (line[0] == '#') {
                auto pos = line.find("target_id=");
                if (pos != std::string::npos && !rb_sramecc_.empty()) {
                    std::istringstream ms(line.substr(pos + 10));
                    std::string ftid; ms >> ftid;
                    std::string fecc = rb_tune_detail::extract_sramecc(ftid);
                    if (!fecc.empty() && fecc != rb_sramecc_) {
                        std::fprintf(stderr,
                            "[strata][rocblas][dev%d] refusing '%s': sramecc mismatch (%s vs %s)\n",
                            rb_dev_id_, rb_cache_path_.c_str(), fecc.c_str(), rb_sramecc_.c_str());
                        rb_redirect_cache_on_mismatch();
                        return;
                    }
                }
                continue;
            }
            double parsed_gain = 1.0;
            auto hp = line.find('#');
            if (hp != std::string::npos) {
                auto gp = line.find("gain=", hp);
                if (gp != std::string::npos) {
                    double gv = std::strtod(line.c_str() + gp + 5, nullptr);
                    if (gv > 0.0 && std::isfinite(gv)) parsed_gain = gv;
                }
                line.resize(hp);
            }
            std::istringstream rs(line);
            std::string t0;
            if (!(rs >> t0)) continue;
            rb_tune_detail::ShapeKey key {};
            std::string sol_tok;
            if (t0 == "T" || t0 == "N") {
                std::string t1; int bi = 0;
                if (!(rs >> t1 >> key.m >> key.n_bucket >> key.k >> bi >> sol_tok)) continue;
                key.transA  = (t0 == "T") ? rb_tune_detail::kOpTrans : rb_tune_detail::kOpNone;
                key.transB  = (t1 == "T") ? rb_tune_detail::kOpTrans : rb_tune_detail::kOpNone;
                key.beta_nz = static_cast<uint8_t>(bi != 0 ? 1 : 0);
            } else {
                key.transA = rb_tune_detail::kOpTrans;
                key.transB = rb_tune_detail::kOpNone;
                key.beta_nz = 0;
                key.m = std::atoi(t0.c_str());
                if (!(rs >> key.n_bucket >> key.k >> sol_tok)) continue;
            }
            if (key.m <= 0 || key.n_bucket <= 0 || key.k <= 0) continue;
            auto e = std::make_shared<rb_tune_detail::TunedEntry>();
            e->gain_x = parsed_gain;
            if (sol_tok == "default" || sol_tok == "0") {
                e->sol.store(0, std::memory_order_relaxed);
            } else {
                int32_t sidx = static_cast<int32_t>(std::strtol(sol_tok.c_str(), nullptr, 10));
                if (sidx == 0) continue;
                e->sol.store(sidx, std::memory_order_relaxed);
            }
            loaded[key] = std::move(e);
        }
        std::lock_guard<std::mutex> tl(rb_table_mu_);
        rb_table_.swap(loaded);
    }

    void rb_save_tuning_file_atomic() {
        if (rb_cache_path_.empty()) return;
        rb_tune_detail::ensure_parents(rb_cache_path_);
        std::string tmp = rb_cache_path_ + ".tmp";
#if !defined(_WIN32)
        tmp += "." + std::to_string(static_cast<long>(::getpid()));
#endif
        std::ofstream ofs(tmp, std::ios::out | std::ios::trunc);
        if (!ofs.is_open()) return;
        ofs << "STRATA_ROCBLAS_TUNING_V1 " << rb_base_arch_ << " " << rb_ver_str_ << "\n";
        ofs << "# target_id=" << rb_full_arch_ << " cu=" << rb_cu_count_ << " min_gain=" << rb_min_gain_ << "\n";
        std::vector<std::pair<rb_tune_detail::ShapeKey, std::shared_ptr<rb_tune_detail::TunedEntry>>> rows;
        {
            std::lock_guard<std::mutex> tl(rb_table_mu_);
            rows.reserve(rb_table_.size());
            for (const auto& kv : rb_table_) rows.push_back(kv);
        }
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
            const auto& x = a.first; const auto& y = b.first;
            if (x.m != y.m) return x.m < y.m;
            if (x.k != y.k) return x.k < y.k;
            if (x.n_bucket != y.n_bucket) return x.n_bucket < y.n_bucket;
            return x.beta_nz < y.beta_nz;
        });
        char buf[256];
        for (const auto& it : rows) {
            const auto& k = it.first; const auto& e = it.second;
            int32_t sol = e->sol.load(std::memory_order_relaxed);
            char ta = (k.transA == rb_tune_detail::kOpTrans) ? 'T' : 'N';
            char tb = (k.transB == rb_tune_detail::kOpTrans) ? 'T' : 'N';
            if (sol != 0) {
                std::snprintf(buf, sizeof(buf), "%c %c %d %d %d %u %d # gain=%.3fx max_abs=%.2e rel_l2=%.2e\n",
                              ta, tb, k.m, k.n_bucket, k.k, static_cast<unsigned>(k.beta_nz),
                              sol, e->gain_x, e->max_abs, e->rel_l2);
            } else {
                std::snprintf(buf, sizeof(buf), "%c %c %d %d %d %u default # gain=%.3fx\n",
                              ta, tb, k.m, k.n_bucket, k.k, static_cast<unsigned>(k.beta_nz), e->gain_x);
            }
            ofs << buf;
        }
        ofs.flush();
        if (!ofs.good()) { ofs.close(); std::remove(tmp.c_str()); return; }
        ofs.close();
        if (std::rename(tmp.c_str(), rb_cache_path_.c_str()) != 0) std::remove(tmp.c_str());
    }

    bool rb_bench_sol_locked(hipStream_t st, const rb_tune_detail::ShapeKey& key,
                             int32_t n_b, int32_t lda, int32_t ldb, int32_t ldd,
                             const void* d_a, const void* d_b, void* d_out,
                             int algo, int32_t sidx, hipEvent_t ev0, hipEvent_t ev1,
                             int warm, int iters, double& med_ms) {
        const float alpha = 1.0f, beta = 0.0f;
        for (int w = 0; w < warm; ++w) {
            if (fn_rb_gemm_ex_(rb_handle_, key.transA, key.transB, key.m, n_b, key.k, &alpha,
                               d_a, rb_tune_detail::kTypeF16R, lda, d_b, rb_tune_detail::kTypeF16R, ldb, &beta,
                               d_out, rb_tune_detail::kTypeF32R, ldd, d_out, rb_tune_detail::kTypeF32R, ldd,
                               rb_tune_detail::kTypeF32R, algo, sidx, rb_tune_detail::kFlagsNone) != 0) return false;
        }
        if (hipStreamSynchronize(st) != hipSuccess) return false;
        std::vector<double> ts;
        ts.reserve(static_cast<size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            if (hipEventRecord(ev0, st) != hipSuccess) return false;
            if (fn_rb_gemm_ex_(rb_handle_, key.transA, key.transB, key.m, n_b, key.k, &alpha,
                               d_a, rb_tune_detail::kTypeF16R, lda, d_b, rb_tune_detail::kTypeF16R, ldb, &beta,
                               d_out, rb_tune_detail::kTypeF32R, ldd, d_out, rb_tune_detail::kTypeF32R, ldd,
                               rb_tune_detail::kTypeF32R, algo, sidx, rb_tune_detail::kFlagsNone) != 0) return false;
            if (hipEventRecord(ev1, st) != hipSuccess || hipEventSynchronize(ev1) != hipSuccess) return false;
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, ev0, ev1) != hipSuccess || ms <= 0.0f || !std::isfinite(ms)) return false;
            ts.push_back(static_cast<double>(ms));
        }
        std::sort(ts.begin(), ts.end());
        med_ms = ts[ts.size() / 2];
        return true;
    }

    bool rb_verify_sol_locked(hipStream_t st, const rb_tune_detail::ShapeKey& key,
                              int32_t n_t, int32_t lda, int32_t ldb, int32_t ldd,
                              const void* d_a, const void* d_b, const std::vector<float>& h_ref,
                              float* d_cand_base, int32_t sidx, double& max_abs_o, double& rel_l2_o) {
        const float alpha = 1.0f, beta = 0.0f;
        const size_t pay = static_cast<size_t>(ldd) * static_cast<size_t>(n_t);
        const size_t tot = rb_tune_detail::kCanaryFloats + pay + rb_tune_detail::kCanaryFloats;
        std::vector<float> h_buf(tot, rb_tune_detail::kCanaryVal);
        if (hipMemcpyAsync(d_cand_base, h_buf.data(), tot * sizeof(float), hipMemcpyHostToDevice, st) != hipSuccess)
            return false;
        float* d_c = d_cand_base + rb_tune_detail::kCanaryFloats;
        if (fn_rb_gemm_ex_(rb_handle_, key.transA, key.transB, key.m, n_t, key.k, &alpha,
                           d_a, rb_tune_detail::kTypeF16R, lda, d_b, rb_tune_detail::kTypeF16R, ldb, &beta,
                           d_c, rb_tune_detail::kTypeF32R, ldd, d_c, rb_tune_detail::kTypeF32R, ldd,
                           rb_tune_detail::kTypeF32R, rb_tune_detail::kAlgoSolIndex, sidx,
                           rb_tune_detail::kFlagsNone) != 0) return false;
        if (hipMemcpyAsync(h_buf.data(), d_cand_base, tot * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess ||
            hipStreamSynchronize(st) != hipSuccess) return false;

        for (size_t i = 0; i < rb_tune_detail::kCanaryFloats; ++i) {
            if (h_buf[i] != rb_tune_detail::kCanaryVal ||
                h_buf[rb_tune_detail::kCanaryFloats + pay + i] != rb_tune_detail::kCanaryVal) return false;
        }
        double s_err = 0.0, s_ref = 0.0, m_abs = 0.0;
        for (int32_t j = 0; j < n_t; ++j) {
            const size_t co = static_cast<size_t>(j) * static_cast<size_t>(ldd);
            for (int32_t i = key.m; i < ldd; ++i) {
                if (h_buf[rb_tune_detail::kCanaryFloats + co + static_cast<size_t>(i)] != rb_tune_detail::kCanaryVal)
                    return false;
            }
            for (int32_t i = 0; i < key.m; ++i) {
                const float cv = h_buf[rb_tune_detail::kCanaryFloats + co + static_cast<size_t>(i)];
                const float rv = h_ref[co + static_cast<size_t>(i)];
                if (!std::isfinite(cv) || !std::isfinite(rv)) return false;
                const double diff = std::fabs(static_cast<double>(cv) - static_cast<double>(rv));
                if (diff > rb_tune_detail::kElemAbsTol + rb_tune_detail::kElemRelTol * std::fabs(static_cast<double>(rv)))
                    return false;
                if (diff > m_abs) m_abs = diff;
                s_err += diff * diff;
                s_ref += static_cast<double>(rv) * static_cast<double>(rv);
            }
        }
        const double rl2 = std::sqrt(s_err) / std::max(1.0e-12, std::sqrt(s_ref));
        if (rl2 > rb_tune_detail::kMaxRelL2) return false;
        max_abs_o = m_abs; rel_l2_o = rl2;
        return true;
    }

    std::shared_ptr<rb_tune_detail::TunedEntry> rb_autotune_shape_locked(
        hipStream_t st, const rb_tune_detail::ShapeKey& key, int32_t b_lo, int32_t b_hi) {
        {
            std::lock_guard<std::mutex> tl(rb_table_mu_);
            auto it = rb_table_.find(key);
            if (it != rb_table_.end()) return it->second;
        }
        auto res = std::make_shared<rb_tune_detail::TunedEntry>();
        const int32_t m = key.m, n = b_hi, k = key.k;
        const int32_t lda = k, ldb = k, ldd = m;
        const float alpha = 1.0f, beta = 0.0f;
        const size_t a_el = static_cast<size_t>(k) * static_cast<size_t>(m);
        const size_t b_el = static_cast<size_t>(k) * static_cast<size_t>(n);
        const size_t d_el = static_cast<size_t>(m) * static_cast<size_t>(n);

        rb_tune_detail::DevBuf ba, bb, bref, bcand;
        rb_tune_detail::DevEv ev0, ev1;
        if (!ba.alloc(a_el * 2) || !bb.alloc(b_el * 2) || !bref.alloc(d_el * 4) ||
            !bcand.alloc((rb_tune_detail::kCanaryFloats * 2 + d_el) * 4) ||
            !ev0.create() || !ev1.create()) {
            std::lock_guard<std::mutex> tl(rb_table_mu_);
            rb_table_[key] = res;
            return res;
        }
        std::vector<uint16_t> ha(a_el), hb(b_el);
        auto gv = [](uint64_t idx, float sc) -> float {
            uint64_t z = idx + 0x9E3779B97F4A7C15ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            return (static_cast<float>(static_cast<int32_t>(z >> 40) - (1 << 23)) / static_cast<float>(1 << 23)) * sc;
        };
        for (size_t i = 0; i < a_el; ++i) ha[i] = rb_tune_detail::f32_to_f16_bits(gv(i * 3 + 1, 0.08f));
        for (size_t i = 0; i < b_el; ++i) hb[i] = rb_tune_detail::f32_to_f16_bits(gv(i * 5 + 7, 1.25f));
        if (hipMemcpyAsync(ba.ptr, ha.data(), a_el * 2, hipMemcpyHostToDevice, st) != hipSuccess ||
            hipMemcpyAsync(bb.ptr, hb.data(), b_el * 2, hipMemcpyHostToDevice, st) != hipSuccess ||
            hipStreamSynchronize(st) != hipSuccess) {
            std::lock_guard<std::mutex> tl(rb_table_mu_);
            rb_table_[key] = res;
            return res;
        }

        int32_t nsol = 0;
        int q1 = fn_rb_get_sols_(rb_handle_, key.transA, key.transB, m, n, k, &alpha,
                                 ba.ptr, rb_tune_detail::kTypeF16R, lda,
                                 bb.ptr, rb_tune_detail::kTypeF16R, ldb, &beta,
                                 bref.ptr, rb_tune_detail::kTypeF32R, ldd,
                                 bref.ptr, rb_tune_detail::kTypeF32R, ldd,
                                 rb_tune_detail::kTypeF32R, rb_tune_detail::kAlgoSolIndex,
                                 rb_tune_detail::kFlagsNone, nullptr, &nsol);
        if (q1 != 0 || nsol <= 0) {
            std::lock_guard<std::mutex> tl(rb_table_mu_);
            rb_table_[key] = res;
            rb_save_tuning_file_atomic();
            return res;
        }
        std::vector<int32_t> sols(static_cast<size_t>(nsol), 0);
        int q2 = fn_rb_get_sols_(rb_handle_, key.transA, key.transB, m, n, k, &alpha,
                                 ba.ptr, rb_tune_detail::kTypeF16R, lda,
                                 bb.ptr, rb_tune_detail::kTypeF16R, ldb, &beta,
                                 bref.ptr, rb_tune_detail::kTypeF32R, ldd,
                                 bref.ptr, rb_tune_detail::kTypeF32R, ldd,
                                 rb_tune_detail::kTypeF32R, rb_tune_detail::kAlgoSolIndex,
                                 rb_tune_detail::kFlagsNone, sols.data(), &nsol);
        if (q2 != 0 || nsol <= 0) {
            std::lock_guard<std::mutex> tl(rb_table_mu_);
            rb_table_[key] = res;
            return res;
        }
        sols.resize(static_cast<size_t>(nsol));

        std::vector<float> h_ref_hi(d_el, 0.0f);
        if (fn_rb_gemm_ex_(rb_handle_, key.transA, key.transB, m, n, k, &alpha,
                           ba.ptr, rb_tune_detail::kTypeF16R, lda, bb.ptr, rb_tune_detail::kTypeF16R, ldb, &beta,
                           bref.ptr, rb_tune_detail::kTypeF32R, ldd, bref.ptr, rb_tune_detail::kTypeF32R, ldd,
                           rb_tune_detail::kTypeF32R, rb_tune_detail::kAlgoStandard, 0, 0) != 0 ||
            hipMemcpyAsync(h_ref_hi.data(), bref.ptr, d_el * 4, hipMemcpyDeviceToHost, st) != hipSuccess ||
            hipStreamSynchronize(st) != hipSuccess) {
            std::lock_guard<std::mutex> tl(rb_table_mu_);
            rb_table_[key] = res;
            return res;
        }

        int32_t n_odd = (b_lo < b_hi) ? (b_lo | 1) : b_hi;
        if (n_odd > b_hi) n_odd = (b_hi > 1) ? (b_hi - 1) : b_hi;
        std::vector<float> h_ref_odd(static_cast<size_t>(ldd) * static_cast<size_t>(n_odd), 0.0f);
        if (n_odd != n) {
            if (fn_rb_gemm_ex_(rb_handle_, key.transA, key.transB, m, n_odd, k, &alpha,
                               ba.ptr, rb_tune_detail::kTypeF16R, lda, bb.ptr, rb_tune_detail::kTypeF16R, ldb, &beta,
                               bref.ptr, rb_tune_detail::kTypeF32R, ldd, bref.ptr, rb_tune_detail::kTypeF32R, ldd,
                               rb_tune_detail::kTypeF32R, rb_tune_detail::kAlgoStandard, 0, 0) != 0 ||
                hipMemcpyAsync(h_ref_odd.data(), bref.ptr, h_ref_odd.size() * 4, hipMemcpyDeviceToHost, st) != hipSuccess ||
                hipStreamSynchronize(st) != hipSuccess) {
                n_odd = n;
            }
        }

        double t_def0 = 0.0;
        if (!rb_bench_sol_locked(st, key, n, lda, ldb, ldd, ba.ptr, bb.ptr, bref.ptr,
                                 rb_tune_detail::kAlgoStandard, 0, ev0.ev, ev1.ev, 3, 7, t_def0)) {
            std::lock_guard<std::mutex> tl(rb_table_mu_);
            rb_table_[key] = res;
            return res;
        }

        struct Cand { int32_t s; double ms; };
        std::vector<Cand> ranked;
        std::unordered_set<int32_t> seen;
        const size_t lim = (rb_max_cands_ > 0) ? static_cast<size_t>(rb_max_cands_) : sols.size();
        float* d_cw = static_cast<float*>(bcand.ptr) + rb_tune_detail::kCanaryFloats;
        size_t ev_cnt = 0;
        for (int32_t sidx : sols) {
            if (ev_cnt >= lim) break;
            if (sidx == 0 || !seen.insert(sidx).second) continue;
            ++ev_cnt;
            double ms = 0.0;
            if (!rb_bench_sol_locked(st, key, n, lda, ldb, ldd, ba.ptr, bb.ptr, d_cw,
                                     rb_tune_detail::kAlgoSolIndex, sidx, ev0.ev, ev1.ev, 2, 5, ms)) continue;
            ranked.push_back({sidx, ms});
            if (rb_verbose_ >= 2) {
                std::fprintf(stderr, "[strata][rocblas][dev%d]   cand sol=%d -> %.4f ms (%.3fx)\n",
                             rb_dev_id_, sidx, ms, t_def0 / ms);
            }
        }

        double t_def1 = t_def0;
        (void)rb_bench_sol_locked(st, key, n, lda, ldb, ldd, ba.ptr, bb.ptr, bref.ptr,
                                  rb_tune_detail::kAlgoStandard, 0, ev0.ev, ev1.ev, 2, 7, t_def1);
        const double t_def = std::min(t_def0, t_def1);

        std::sort(ranked.begin(), ranked.end(), [](const Cand& a, const Cand& b) { return a.ms < b.ms; });
        int32_t best_sol = 0;
        double best_gain = 1.0, best_ma = 0.0, best_rl2 = 0.0, max_cg = 0.0;
        for (const auto& c : ranked) {
            if ((t_def / c.ms) < rb_min_gain_) break;
            double tc = c.ms;
            if (!rb_bench_sol_locked(st, key, n, lda, ldb, ldd, ba.ptr, bb.ptr, d_cw,
                                     rb_tune_detail::kAlgoSolIndex, c.s, ev0.ev, ev1.ev, 2, 9, tc)) continue;
            const double cg = t_def / tc;
            if (cg > max_cg) max_cg = cg;
            if (cg < rb_min_gain_) continue;
            double ma = 0.0, rl2 = 0.0;
            if (!rb_verify_sol_locked(st, key, n, lda, ldb, ldd, ba.ptr, bb.ptr, h_ref_hi,
                                      static_cast<float*>(bcand.ptr), c.s, ma, rl2)) {
                if (rb_verbose_ >= 1) {
                    std::fprintf(stderr, "[strata][rocblas][dev%d] REJECT sol=%d on (m=%d n=%d k=%d): accuracy/canary fail\n",
                                 rb_dev_id_, c.s, m, n, k);
                }
                continue;
            }
            if (n_odd != n) {
                double mao = 0.0, rl2o = 0.0;
                if (!rb_verify_sol_locked(st, key, n_odd, lda, ldb, ldd, ba.ptr, bb.ptr, h_ref_odd,
                                          static_cast<float*>(bcand.ptr), c.s, mao, rl2o)) {
                    if (rb_verbose_ >= 1) {
                        std::fprintf(stderr, "[strata][rocblas][dev%d] REJECT sol=%d on odd n=%d\n",
                                     rb_dev_id_, c.s, n_odd);
                    }
                    continue;
                }
                ma = std::max(ma, mao); rl2 = std::max(rl2, rl2o);
            }
            best_sol = c.s; best_gain = cg; best_ma = ma; best_rl2 = rl2;
            break;
        }
        if (best_sol == 0 && !ranked.empty()) best_gain = (max_cg > 0.0) ? max_cg : (t_def / ranked.front().ms);

        res->sol.store(best_sol, std::memory_order_release);
        res->gain_x = best_gain; res->max_abs = best_ma; res->rel_l2 = best_rl2;
        {
            std::lock_guard<std::mutex> tl(rb_table_mu_);
            rb_table_[key] = res;
        }
        rb_save_tuning_file_atomic();

        if (rb_verbose_ >= 1 || rb_autotune_ > 0) {
            if (best_sol != 0) {
                std::fprintf(stderr,
                    "[strata][rocblas][dev%d] AUTOTUNE (T,N m=%d n_b=%d k=%d) -> sol=%d (%.3fx vs %.4f ms, max_abs=%.2e, rel_l2=%.2e, tested=%zu/%zu)\n",
                    rb_dev_id_, m, n, k, best_sol, best_gain, t_def, best_ma, best_rl2, ranked.size(), sols.size());
            } else {
                std::fprintf(stderr,
                    "[strata][rocblas][dev%d] AUTOTUNE (T,N m=%d n_b=%d k=%d) -> default (best=%.3fx < %.2fx, def=%.4f ms, tested=%zu/%zu)\n",
                    rb_dev_id_, m, n, k, best_gain, rb_min_gain_, t_def, ranked.size(), sols.size());
            }
        }
        return res;
    }

    void rb_eager_tune_inkling2_moe() {
        hipStream_t tst = nullptr;
        if (hipStreamCreateWithFlags(&tst, hipStreamNonBlocking) != hipSuccess) return;
        std::lock_guard<std::mutex> hl(rb_handle_mu_);
        if (fn_rb_set_stream_(rb_handle_, tst) == 0) {
            rb_last_stream_ = tst;
            const int32_t ks[] = {2304, 1152};
            const int32_t ns[] = {8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512};
            for (int32_t k : ks) {
                for (int32_t nb : ns) {
                    auto b = rb_tune_detail::moe_token_bucket(nb);
                    rb_tune_detail::ShapeKey key{rb_tune_detail::kOpTrans, rb_tune_detail::kOpNone, 2304, b.second, k, 0};
                    (void)rb_autotune_shape_locked(tst, key, b.first, b.second);
                }
            }
        }
        rb_last_stream_ = nullptr;
        (void)hipStreamDestroy(tst);
    }

    bool gemm_rocblas_hss_tuned(hipStream_t stream, int32_t bl_m, int32_t bl_n, int32_t bl_k,
                                float alpha, const void* W_nk, const void* X_mk, void* Y_mn) {
        const auto bucket = rb_tune_detail::moe_token_bucket(bl_n);
        if (bucket.second == 0) return false;

        std::lock_guard<std::mutex> hl(rb_handle_mu_);
        if (rb_last_stream_ != stream) {
            if (fn_rb_set_stream_(rb_handle_, stream) != 0) {
                rb_tuner_disabled_.store(true, std::memory_order_release);
                rb_rollbacks_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            rb_last_stream_ = stream;
        }
        const rb_tune_detail::ShapeKey key{rb_tune_detail::kOpTrans, rb_tune_detail::kOpNone,
                                           bl_m, bucket.second, bl_k, 0};
        std::shared_ptr<rb_tune_detail::TunedEntry> entry;
        {
            std::lock_guard<std::mutex> tl(rb_table_mu_);
            auto it = rb_table_.find(key);
            if (it != rb_table_.end()) entry = it->second;
        }
        if (!entry && rb_autotune_ > 0 && rb_beta_ok_ && !rb_tune_detail::stream_capturing(stream)) {
            entry = rb_autotune_shape_locked(stream, key, bucket.first, bucket.second);
        }
        if (!entry) return false;
        const int32_t sol = entry->sol.load(std::memory_order_acquire);
        if (sol == 0) return false;

        if (rb_verbose_ >= 1 && entry->logged.exchange(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr,
                "[strata][rocblas][dev%d] pick sol=%d for (T,N m=%d n=%d[b=%d] k=%d) gain=%.3fx\n",
                rb_dev_id_, sol, bl_m, bl_n, bucket.second, bl_k, entry->gain_x);
        }
        const float beta = 0.0f;
        const int32_t st = fn_rb_gemm_ex_(
            rb_handle_, rb_tune_detail::kOpTrans, rb_tune_detail::kOpNone,
            bl_m, bl_n, bl_k, &alpha,
            W_nk, rb_tune_detail::kTypeF16R, bl_k,
            X_mk, rb_tune_detail::kTypeF16R, bl_k, &beta,
            Y_mn, rb_tune_detail::kTypeF32R, bl_m,
            Y_mn, rb_tune_detail::kTypeF32R, bl_m,
            rb_tune_detail::kTypeF32R, rb_tune_detail::kAlgoSolIndex, sol, rb_tune_detail::kFlagsNone);
        if (st == 0) {
            rb_tuned_launches_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        rb_fallbacks_.fetch_add(1, std::memory_order_relaxed);
        const uint32_t refs = entry->refusals.fetch_add(1, std::memory_order_acq_rel) + 1;
        const bool hard = (st == rb_tune_detail::kStInternalErr || st == rb_tune_detail::kStExcluded ||
                           st == rb_tune_detail::kStArchMismatch || st == rb_tune_detail::kStNotImpl);
        if (rb_verbose_ >= 1 || hard || refs >= rb_tune_detail::kMaxRefusals) {
            std::fprintf(stderr,
                "[strata][rocblas][dev%d] WARN: sol=%d refused (status=%d, count=%u/%u) on (m=%d n=%d k=%d); %s\n",
                rb_dev_id_, sol, st, refs, rb_tune_detail::kMaxRefusals, bl_m, bl_n, bl_k,
                (hard || refs >= rb_tune_detail::kMaxRefusals) ? "rolling back shape to default" : "fallback this call");
        }
        if (hard || refs >= rb_tune_detail::kMaxRefusals) {
            if (entry->sol.exchange(0, std::memory_order_acq_rel) != 0) {
                rb_rollbacks_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return false;
    }

    bool init_rocblas(const char* arch_name = nullptr) noexcept {
#ifdef _WIN32
        (void)arch_name;
        return false;
#else
        const char* names[] = {"librocblas.so.5", "librocblas.so.4", "librocblas.so"};
        rb_lib_ = nullptr;
        rb_lib_owned_ = false;
        rb_loaded_so_.clear();

        for (const char* nm : names) {
            void* h = dlopen(nm, RTLD_LAZY | RTLD_NOLOAD);
            if (h) { rb_lib_ = h; rb_lib_owned_ = false; rb_loaded_so_ = std::string(nm) + " (resident)"; break; }
        }
        if (!rb_lib_) {
            std::vector<std::string> cands;
            for (const char* nm : names) cands.emplace_back(nm);
            std::string rp = rb_tune_detail::env_str("ROCM_PATH");
            if (!rp.empty()) for (const char* nm : names) cands.push_back(rp + "/lib/" + nm);
            for (const char* nm : names) cands.push_back(std::string("/opt/rocm/lib/") + nm);
            for (const auto& c : cands) {
                void* h = dlopen(c.c_str(), RTLD_LAZY | RTLD_LOCAL);
                if (h) { rb_lib_ = h; rb_lib_owned_ = true; rb_loaded_so_ = c; break; }
            }
        }
        if (!rb_lib_) return false;

        fn_rb_create_      = reinterpret_cast<FnRbCreate>(dlsym(rb_lib_, "rocblas_create_handle"));
        fn_rb_destroy_     = reinterpret_cast<FnRbDestroy>(dlsym(rb_lib_, "rocblas_destroy_handle"));
        fn_rb_set_stream_  = reinterpret_cast<FnRbSetStream>(dlsym(rb_lib_, "rocblas_set_stream"));
        fn_rb_set_ptrmode_ = reinterpret_cast<FnRbSetPtrMode>(dlsym(rb_lib_, "rocblas_set_pointer_mode"));
        fn_rb_initialize_  = reinterpret_cast<FnRbInit>(dlsym(rb_lib_, "rocblas_initialize"));
        fn_rb_ver_size_    = reinterpret_cast<FnRbVerSize>(dlsym(rb_lib_, "rocblas_get_version_string_size"));
        fn_rb_ver_str_     = reinterpret_cast<FnRbVerStr>(dlsym(rb_lib_, "rocblas_get_version_string"));
        fn_rb_gemm_ex_     = reinterpret_cast<FnRbGemmEx>(dlsym(rb_lib_, "rocblas_gemm_ex"));
        fn_rb_get_sols_    = reinterpret_cast<FnRbGetSolutions>(dlsym(rb_lib_, "rocblas_gemm_ex_get_solutions"));
        fn_rb_sols_by_typ_ = reinterpret_cast<FnRbGetSolsByType>(dlsym(rb_lib_, "rocblas_gemm_ex_get_solutions_by_type"));

        if (!fn_rb_create_ || !fn_rb_destroy_ || !fn_rb_set_stream_ || !fn_rb_gemm_ex_) {
            if (rb_lib_owned_) dlclose(rb_lib_);
            rb_lib_ = nullptr; rb_lib_owned_ = false;
            return false;
        }
        if (fn_rb_initialize_) fn_rb_initialize_();
        if (fn_rb_create_(&rb_handle_) != 0 || !rb_handle_) {
            if (rb_lib_owned_) dlclose(rb_lib_);
            rb_lib_ = nullptr; rb_lib_owned_ = false;
            return false;
        }
        if (fn_rb_set_ptrmode_) (void)fn_rb_set_ptrmode_(rb_handle_, rb_tune_detail::kPtrModeHost);

        rb_bf16_ok_ = false;
        if (const char* ev = std::getenv("STRATA_ROCBLAS_BF16")) rb_bf16_ok_ = (std::atoi(ev) != 0);
        rb_beta_ok_ = (fn_rb_get_sols_ != nullptr);

        rb_verbose_    = rb_tune_detail::env_int("STRATA_ROCBLAS_VERBOSE", 0);
        rb_autotune_   = rb_tune_detail::env_int("STRATA_ROCBLAS_AUTOTUNE", 0);
        rb_min_gain_   = std::max(1.00, rb_tune_detail::env_double("STRATA_ROCBLAS_MIN_GAIN", 1.05));
        rb_max_cands_  = rb_tune_detail::env_int("STRATA_ROCBLAS_AUTOTUNE_MAX", 128);
        rb_tuning_env_ = rb_tune_detail::env_str("STRATA_ROCBLAS_TUNING");

        rb_ver_str_ = "unknown";
        if (fn_rb_ver_size_ && fn_rb_ver_str_) {
            size_t len = 0;
            if (fn_rb_ver_size_(&len) == 0 && len > 0 && len < 512) {
                std::string vb(len, '\0');
                if (fn_rb_ver_str_(&vb[0], len) == 0) {
                    vb.resize(std::strlen(vb.c_str()));
                    rb_ver_str_ = rb_tune_detail::sanitize_ver(vb);
                }
            }
        }

        (void)hipGetDevice(&rb_dev_id_);
        hipDeviceProp_t prop {};
        if (hipGetDeviceProperties(&prop, rb_dev_id_) == hipSuccess) {
            rb_full_arch_ = prop.gcnArchName;
            rb_cu_count_  = prop.multiProcessorCount;
        } else if (arch_name && *arch_name) {
            rb_full_arch_ = arch_name;
        }
        rb_base_arch_ = rb_tune_detail::strip_arch(rb_full_arch_);
        rb_sramecc_   = rb_tune_detail::extract_sramecc(rb_full_arch_);

        if (rb_autotune_ > 0 || !rb_tuning_env_.empty()) {
            if (fn_rb_sols_by_typ_) {
                int32_t cnt = 0;
                int pst = fn_rb_sols_by_typ_(rb_handle_, rb_tune_detail::kTypeF16R,
                                             rb_tune_detail::kTypeF32R, rb_tune_detail::kTypeF32R,
                                             rb_tune_detail::kFlagsNone, nullptr, &cnt);
                if (rb_verbose_ >= 1) {
                    std::fprintf(stderr, "[strata][rocblas][dev%d] preloaded HSS catalog (%d solutions, status=%d)\n",
                                 rb_dev_id_, cnt, pst);
                }
            }
            if (!rb_tuning_env_.empty()) {
                if (rb_tune_detail::is_dir_path(rb_tuning_env_)) {
                    std::string d = rb_tuning_env_;
                    if (!d.empty() && d.back() != '/') d += '/';
                    rb_cache_path_ = d + rb_base_arch_ + "-rocblas-" + rb_ver_str_ + ".txt";
                } else {
                    rb_cache_path_ = rb_tuning_env_;
                }
            } else {
                rb_cache_path_ = rb_tune_detail::default_cache_file(rb_base_arch_, rb_ver_str_);
            }
            rb_load_tuning_file();
            size_t rows = 0, tuned = 0;
            {
                std::lock_guard<std::mutex> tl(rb_table_mu_);
                rows = rb_table_.size();
                for (const auto& kv : rb_table_) if (kv.second->sol.load(std::memory_order_relaxed) != 0) ++tuned;
            }
            rb_tuner_active_ = (rows > 0) || (rb_autotune_ > 0 && rb_beta_ok_);
            if (rb_verbose_ >= 1 || rb_autotune_ > 0 || rb_tuner_active_) {
                std::fprintf(stderr,
                    "[strata][rocblas][dev%d] tuning %s (%s, arch=%s [%s], CUs=%d, rocBLAS=%s, beta=%d, autotune=%d, rows=%zu, tuned=%zu)\n",
                    rb_dev_id_, rb_tuner_active_ ? "enabled" : "disabled",
                    rb_loaded_so_.c_str(), rb_base_arch_.c_str(), rb_full_arch_.c_str(),
                    rb_cu_count_, rb_ver_str_.c_str(), rb_beta_ok_ ? 1 : 0, rb_autotune_, rows, tuned);
            }
            if (rb_tuner_active_ && rb_autotune_ >= 2 && rb_beta_ok_) {
                rb_eager_tune_inkling2_moe();
            }
        }

        use_rocblas_ = true;
        ready_ = true;
        return true;
#endif
    }
};

}  // namespace strata::inkling2::hip
