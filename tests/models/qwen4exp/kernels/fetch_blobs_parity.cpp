// tests/models/qwen4exp/kernels/fetch_blobs_parity.cpp - the kernels that stage missed experts over the bus, against a
// CPU copy.
//
//     build/fetch_blobs_parity
//
// fetch_blobs copies blobs of one size, fetch_blobs_v8 blobs of their own sizes, each found through the plan's group
// start, destination row, expert id and descriptor. The sources are page-locked host blobs in a shuffled order. For no
// blob, one, a few and the staging area's worth, the whole destination must equal the CPU's copy: every blob's bytes in
// its slot, and nothing written between a short blob's end and the next slot or past the last blob.
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr int kExperts = 96, kCap = 64;
constexpr uint8_t kPoison = 0xA5;

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "fetch_blobs_parity: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

template <class T>
T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    if (!ck(cudaMalloc(&p, v.size() * sizeof(T)), "alloc") ||
        !ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload")) return nullptr;
    return p;
}

// One count of blobs, `bytes[e]` the size of expert e's blob (all equal without `v8`).
bool run(int n, bool v8, const std::vector<int64_t>& bytes, int64_t vec_bytes, int64_t stride, const uint8_t* host,
         const uint8_t* alias, std::mt19937& rng) {
    std::vector<int32_t> order(kExperts);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    // group k starts at entry 2k, whose destination row holds its expert
    std::vector<unsigned long long> src(kCap, 0);
    std::vector<int32_t> count{n}, start(kCap), dst(2 * kCap), ids(2 * kCap, -1);
    std::iota(dst.begin(), dst.end(), 0);
    std::shuffle(dst.begin(), dst.end(), rng);
    std::vector<basalt::kernels::Exl3ExpertDesc> descs(kExperts);
    for (int e = 0; e < kExperts; ++e) descs[(size_t) e].vec_off = (uint32_t) (bytes[(size_t) e] - vec_bytes);
    const size_t total = (size_t) (stride * (kCap + 1));
    std::vector<uint8_t> want(total, kPoison), got(total);
    for (int k = 0; k < kCap; ++k) {
        const int32_t e = order[(size_t) k];
        start[(size_t) k] = 2 * k;
        ids[(size_t) dst[(size_t) (2 * k)]] = e;
        src[(size_t) k] = (unsigned long long) (alias + (size_t) e * (size_t) stride);
        if (k < n) std::memcpy(want.data() + (size_t) k * (size_t) stride, host + (size_t) e * (size_t) stride,
                               (size_t) (bytes[(size_t) e] + 15) & ~(size_t) 15);
    }
    unsigned long long* d_src = upload(src);
    int32_t *d_n = upload(count), *d_start = upload(start), *d_dst = upload(dst), *d_ids = upload(ids);
    basalt::kernels::Exl3ExpertDesc* d_descs = upload(descs);
    uint8_t* out = upload(want);
    if (!d_src || !d_n || !d_start || !d_dst || !d_ids || !d_descs || !out) return false;
    if (!ck(cudaMemset(out, kPoison, total), "poison")) return false;
    if (v8) basalt::kernels::fetch_blobs_v8(d_src, d_n, d_start, d_dst, d_ids, d_descs, vec_bytes, out, stride, nullptr);
    else basalt::kernels::fetch_blobs(d_src, d_n, out, stride, kCap, nullptr);
    if (!ck(cudaDeviceSynchronize(), "copy") || !ck(cudaMemcpy(got.data(), out, total, cudaMemcpyDeviceToHost), "read back"))
        return false;
    for (void* p : {(void*) d_src, (void*) d_n, (void*) d_start, (void*) d_dst, (void*) d_ids, (void*) d_descs, (void*) out})
        cudaFree(p);
    const size_t at = (size_t) (std::mismatch(got.begin(), got.end(), want.begin()).first - got.begin());
    if (at == total) return true;
    std::printf("  %s, %d blobs: byte %zu (blob %zu + %zu) is %02x, not %02x\n", v8 ? "fetch_blobs_v8" : "fetch_blobs", n, at,
                at / (size_t) stride, at % (size_t) stride, got[at], want[at]);
    return false;
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) {
        std::printf("fetch_blobs_parity: SKIP (no GPU)\n");
        return 77;
    }
    constexpr int64_t kStride = 400016, kVec = 5120;
    std::mt19937 rng(20);
    uint8_t *host = nullptr, *alias = nullptr;
    if (!ck(cudaHostAlloc((void**) &host, (size_t) kStride * kExperts, cudaHostAllocMapped), "host alloc") ||
        !ck(cudaHostGetDevicePointer((void**) &alias, host, 0), "alias")) return 1;
    for (size_t i = 0; i + 4 <= (size_t) kStride * kExperts; i += 4) {
        const uint32_t v = rng();
        std::memcpy(host + i, &v, 4);
    }
    const std::vector<int64_t> same(kExperts, kStride);
    std::vector<int64_t> own(kExperts);
    for (auto& b : own) b = kStride - (int64_t) (rng() % 150000);   // whole 16-byte steps and part ones
    own[0] = kStride;
    own[1] = kVec;
    int bad = 0;
    for (const int n : {0, 1, 3, 17, kCap}) {
        bad += !run(n, false, same, kVec, kStride, host, alias, rng);
        bad += !run(n, true, own, kVec, kStride, host, alias, rng);
    }
    cudaFreeHost(host);
    std::printf("fetch_blobs_parity: %s\n", bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}
