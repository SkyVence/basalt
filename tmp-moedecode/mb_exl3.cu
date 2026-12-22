// Microbenchmark: the decode PAIR1 rows kernel at this pack's shapes, HEAD's version (L2 prefetch always on) vs the
// sm_86-gated version, in one process, outputs compared bit for bit.
#include "/src/src/kernels/cuda/exl3_kernels.cu"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace mbmoedecode {

// HEAD's exl3_pair_rows_v8_dev_kernel: verbatim, with the prefetch preamble as it was (no arch gate).
template<int KIND, bool NARROW>
__device__ __forceinline__ void band_rows_pair_dyn_u2(const uint32_t* __restrict__ tiles, int n, uint32_t mult,
                                                   uint32_t mask0, uint32_t mask1, int b0, int b1, const ActRef& x,
                                                   size_t row0, int nc, int n_in, float (*part)[16], int lane) {
    using LW = PairLaneWin<KIND>;
    const LW lw(lane, n);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
    for (int b = b0; b < b1; ++b) {
        const uint32_t* __restrict__ tb = tiles + (size_t) (8 * b) * (size_t) n;
        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const uint32_t* __restrict__ th = tb + (size_t) (4 * half) * (size_t) n;
            uint32_t w[4][LW::NW];
            uint2 h[4], l[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(th + (size_t) i * (size_t) n + lw.idx[j]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a[4];
                lw.frag(w[i], mult, mask0, mask1, a);
                mma16816(dh, a, h[i].x, h[i].y);
                if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
            }
        }
        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
            if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
        }
    }
    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
    if (NARROW && tig >= 2) return;
    if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
    if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
}

template<int KIND, int NWARP>
__device__ __forceinline__ void band_entries_pair_dyn_u2(const uint32_t* __restrict__ tiles, int n, uint32_t mult,
                                                      uint32_t mask0, uint32_t mask1, const ActRef& x, size_t row0,
                                                      int nc, int n_in, float* __restrict__ out, int n_out, int band,
                                                      float (*part)[8][16], bool more) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
    if (nc <= 4)
        band_rows_pair_dyn_u2<KIND, true>(tiles, n, mult, mask0, mask1, warp * nb / NWARP, (warp + 1) * nb / NWARP, x,
                                       row0, nc, n_in, part[warp], lane);
    else
        band_rows_pair_dyn_u2<KIND, false>(tiles, n, mult, mask0, mask1, warp * nb / NWARP, (warp + 1) * nb / NWARP, x,
                                        row0, nc, n_in, part[warp], lane);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    if (more) __syncthreads();
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 8 : (NWARP == 5 ? 6 : 4)) u2_pair_rows_dev_kernel(
    PairV8DevArgs a) {
    __shared__ float part[NWARP][8][16];
    const int bands = a.n_out / 16, m = (int) blockIdx.x / bands, band = (int) blockIdx.x % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    pdl_launch_dependents();
    // Prefetch the first active group's band weights into L2 while waiting for exl3_in / exl3_mid to finish; the plan
    // arrays (n_groups, grp_start, ent_dst, ent_expert_ids, grp_ptr) and descriptors are immutable during the chain.
    // PAIR_V8_PREFETCH: only where PDL exists (sm_90+) and the L2 is large; below sm_90 the plain launch makes this a
    // second read of the lines the loop issues next, which the 4 MB L2 does not hold (see exl3_pair_rows_v8_kernel).
    if (false && (band & 1) == 0) {
        const int ng0 = *a.n_groups;
        if ((int) blockIdx.y < ng0) {
            const int e0 = a.grp_start[blockIdx.y];
            if (e0 < a.grp_start[blockIdx.y + 1]) {
                const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
                if (ex0 >= 0) {
                    const Exl3ExpertDesc& d0 = a.descs[ex0];
                    const int n0 = a.is_down ? (int) d0.d_n : (int) d0.gu_n;
                    const size_t moff0 = a.is_down ? (size_t) d0.down_off : (size_t) m * (size_t) d0.up_off;
                    const char* t0 = (const char*) (a.grp_ptr[blockIdx.y] + moff0) +
                                     ((size_t) (band >> 1) * (size_t) kt_n * (size_t) n0) * sizeof(uint32_t);
                    for (int o = 128 * threadIdx.x; o < kt_n * n0 * 4; o += 128 * blockDim.x)
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
                }
            }
        }
    }
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3ExpertDesc& d = a.descs[ex];
        const int n = a.is_down ? (int) d.d_n : (int) d.gu_n;
        const uint32_t mult = a.is_down ? d.d_mult : d.gu_mult;
        const uint32_t mask0 = a.is_down ? d.d_mask0 : d.gu_mask0;
        const uint32_t mask1 = a.is_down ? d.d_mask1 : d.gu_mask1;
        const size_t moff = a.is_down ? (size_t) d.down_off : (size_t) m * (size_t) d.up_off;
        const size_t bwords = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + bwords;
        const bool more_groups = g + (int) gridDim.y < ng;
        if (n <= 42) {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn_u2<1, NWARP>(tiles, n, mult, mask0, mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        } else {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn_u2<2, NWARP>(tiles, n, mult, mask0, mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        }
    }
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 8 : (NWARP == 5 ? 6 : 4)) old_pair_rows_dev_kernel(
    PairV8DevArgs a) {
    __shared__ float part[NWARP][8][16];
    const int bands = a.n_out / 16, m = (int) blockIdx.x / bands, band = (int) blockIdx.x % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    pdl_launch_dependents();
    if ((band & 1) == 0) {
        const int ng0 = *a.n_groups;
        if ((int) blockIdx.y < ng0) {
            const int e0 = a.grp_start[blockIdx.y];
            if (e0 < a.grp_start[blockIdx.y + 1]) {
                const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
                if (ex0 >= 0) {
                    const Exl3ExpertDesc& d0 = a.descs[ex0];
                    const int n0 = a.is_down ? (int) d0.d_n : (int) d0.gu_n;
                    const size_t moff0 = a.is_down ? (size_t) d0.down_off : (size_t) m * (size_t) d0.up_off;
                    const char* t0 = (const char*) (a.grp_ptr[blockIdx.y] + moff0) +
                                     ((size_t) (band >> 1) * (size_t) kt_n * (size_t) n0) * sizeof(uint32_t);
                    for (int o = 128 * threadIdx.x; o < kt_n * n0 * 4; o += 128 * blockDim.x)
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
                }
            }
        }
    }
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3ExpertDesc& d = a.descs[ex];
        const int n = a.is_down ? (int) d.d_n : (int) d.gu_n;
        const uint32_t mult = a.is_down ? d.d_mult : d.gu_mult;
        const uint32_t mask0 = a.is_down ? d.d_mask0 : d.gu_mask0;
        const uint32_t mask1 = a.is_down ? d.d_mask1 : d.gu_mask1;
        const size_t moff = a.is_down ? (size_t) d.down_off : (size_t) m * (size_t) d.up_off;
        const size_t bwords = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + bwords;
        const bool more_groups = g + (int) gridDim.y < ng;
        if (n <= 42) {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<1, NWARP>(tiles, n, mult, mask0, mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        } else {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<2, NWARP>(tiles, n, mult, mask0, mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        }
    }
}

template<int NWARP>
double time_old(const PairV8DevArgs& a, dim3 grid, dim3 block, int iters) {
    for (int i = 0; i < 3; ++i) old_pair_rows_dev_kernel<NWARP><<<grid, block>>>(a);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) old_pair_rows_dev_kernel<NWARP><<<grid, block>>>(a);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (double) ms * 1e3 / iters;
}

template<int NWARP>
double time_u2(const PairV8DevArgs& a, dim3 grid, dim3 block, int iters) {
    for (int i = 0; i < 3; ++i) u2_pair_rows_dev_kernel<NWARP><<<grid, block>>>(a);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) u2_pair_rows_dev_kernel<NWARP><<<grid, block>>>(a);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (double) ms * 1e3 / iters;
}

template<int NWARP>
double time_new(const PairV8DevArgs& a, dim3 grid, dim3 block, int iters) {
    for (int i = 0; i < 3; ++i) exl3_pair_rows_v8_dev_kernel<NWARP><<<grid, block>>>(a);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) exl3_pair_rows_v8_dev_kernel<NWARP><<<grid, block>>>(a);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (double) ms * 1e3 / iters;
}

void check_(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { printf("ERROR %s: %s\n", what, cudaGetErrorString(e)); }
}

}  // namespace mbmoedecode

using namespace mbmoedecode;

int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 60;
    const int64_t ne = 2048, nf = 640;
    const int gu_type = 207, d_type = 208;   // STQ_P1_N54 / N56: most of this pack's layers
    const NativeExpertLayout L = exl3_expert_layout(gu_type, d_type, ne, nf);
    const Exl3ExpertDesc desc = exl3_expert_desc_pair1(gu_type, d_type, ne, nf);
    printf("expert blob %llu bytes: up_off %u down_off %u gu_n %u d_n %u\n", (unsigned long long) L.bytes,
           desc.up_off, desc.down_off, desc.gu_n, desc.d_n);

    const int groups = 6, cap = 8, per = 4;   // 6 distinct resident experts a layer, 4 rows in the window
    std::mt19937 rng(7);

    void* dblob = nullptr;
    cudaMalloc(&dblob, (size_t) L.bytes * 2);
    {
        std::vector<uint8_t> host((size_t) L.bytes * 2);
        for (auto& b : host) b = (uint8_t) rng();
        cudaMemcpy(dblob, host.data(), host.size(), cudaMemcpyHostToDevice);
    }
    unsigned long long* grp_ptr = nullptr;
    cudaMalloc(&grp_ptr, groups * sizeof(*grp_ptr));
    {
        std::vector<unsigned long long> p(groups);
        for (int g = 0; g < groups; ++g) p[(size_t) g] = (unsigned long long) dblob + (size_t) (g & 1) * (size_t) L.bytes;
        cudaMemcpy(grp_ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice);
    }
    int* grp_start = nullptr;
    cudaMalloc(&grp_start, (groups + 1) * sizeof(int));
    int* n_groups = nullptr;
    cudaMalloc(&n_groups, sizeof(int));
    int* ent_dst = nullptr;
    cudaMalloc(&ent_dst, (size_t) groups * per * sizeof(int));
    int* ent_expert_ids = nullptr;
    cudaMalloc(&ent_expert_ids, (size_t) per * sizeof(int));
    {
        std::vector<int> gs(groups + 1), ed((size_t) groups * per);
        for (int g = 0; g <= groups; ++g) gs[(size_t) g] = g * per;
        for (int i = 0; i < groups * per; ++i) ed[(size_t) i] = i;
        cudaMemcpy(grp_start, gs.data(), gs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(n_groups, &groups, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ent_dst, ed.data(), ed.size() * 4, cudaMemcpyHostToDevice);
        std::vector<int> ids(per);
        for (int i = 0; i < per; ++i) ids[(size_t) i] = (i * 5) % groups;
        cudaMemcpy(ent_expert_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    }
    Exl3ExpertDesc* descs = nullptr;
    cudaMalloc(&descs, groups * sizeof(*descs));
    {
        std::vector<Exl3ExpertDesc> d(groups, desc);
        cudaMemcpy(descs, d.data(), d.size() * sizeof(desc), cudaMemcpyHostToDevice);
    }
    __half *hi = nullptr, *lo = nullptr;
    float* inv = nullptr;
    cudaMalloc(&hi, (size_t) cap * ne * 2);
    cudaMalloc(&lo, (size_t) cap * ne * 2);
    cudaMalloc(&inv, (size_t) cap * (ne / kHad) * 4);
    {
        std::vector<uint16_t> h((size_t) cap * ne);
        for (auto& v : h) v = (uint16_t) (rng() & 0x3c00);   // small positive halfs
        cudaMemcpy(hi, h.data(), h.size() * 2, cudaMemcpyHostToDevice);
        for (auto& v : h) v = (uint16_t) (rng() & 0x3c00);
        cudaMemcpy(lo, h.data(), h.size() * 2, cudaMemcpyHostToDevice);
        std::vector<float> iv((size_t) cap * (ne / kHad), 1.0f);
        cudaMemcpy(inv, iv.data(), iv.size() * 4, cudaMemcpyHostToDevice);
    }
    float* out[2] = {nullptr, nullptr};
    cudaMalloc(&out[0], (size_t) cap * ne * 4);
    cudaMalloc(&out[1], (size_t) cap * ne * 4);

    struct Shape { const char* name; int n_in, n_out, down, warps; };
    const Shape shapes[2] = {{"gate+up 2048x1280", (int) ne, (int) (2 * nf), 0, 4},
                             {"down    640x2048", (int) nf, (int) ne, 1, 5}};
    double tot_old = 0, tot_new = 0, tot_bytes = 0;
    for (const Shape& sh : shapes) {
        PairV8DevArgs a{grp_ptr, grp_start, n_groups, ent_dst, ent_expert_ids, descs, ActRef{hi, lo, inv}, out[0],
                        (long long) cap, sh.down ? 1 : 2, sh.n_in, sh.n_out, sh.down};
        const dim3 grid_old((unsigned) (sh.n_out / 16), (unsigned) groups);   // HEAD: a block a band
        const dim3 block(32 * sh.warps);
        double t_old = 1e30, t_new = 1e30, t_u2 = 1e30;
        for (int rep = 0; rep < 3; ++rep) {   // alternate old / new / u2, keep the best of each
            PairV8DevArgs ao = a; ao.out = out[0];
            PairV8DevArgs an = a; an.out = out[1];
            double o, n, u;
            if (sh.warps == 4) {
                o = time_old<4>(ao, grid_old, block, iters); n = time_new<4>(an, grid_old, block, iters);
                u = time_u2<4>(ao, grid_old, block, iters);
            } else {
                o = time_old<5>(ao, grid_old, block, iters); n = time_new<5>(an, grid_old, block, iters);
                u = time_u2<5>(ao, grid_old, block, iters);
            }
            if (o < t_old) t_old = o;
            if (n < t_new) t_new = n;
            if (u < t_u2) t_u2 = u;
        }
        std::vector<float> hu((size_t) cap * sh.n_out);
        std::vector<float> ho((size_t) cap * sh.n_out), hn((size_t) cap * sh.n_out);
        cudaMemcpy(ho.data(), out[0], ho.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hn.data(), out[1], hn.size() * 4, cudaMemcpyDeviceToHost);
        size_t bad = 0;
        for (size_t i = 0; i < ho.size(); ++i) bad += std::memcmp(&ho[i], &hn[i], 4) != 0;
        const int n = sh.down ? (int) desc.d_n : (int) desc.gu_n;
        const double wbytes = (double) groups * (double) sh.n_in * (double) sh.n_out * (double) n / 128.0;
        tot_old += t_old; tot_new += t_new; tot_bytes += wbytes;
        printf("%-18s old %7.2f us  new %7.2f us  u2 %7.2f us  (new %+5.1f%%, u2 %+5.1f%%)  bits differ %zu  weights "
               "%.2f MB -> %.0f/%.0f/%.0f GB/s\n", sh.name, t_old, t_new, t_u2, 100.0 * (t_new - t_old) / t_old,
               100.0 * (t_u2 - t_old) / t_old, bad, wbytes / 1e6, wbytes / t_old / 1e3, wbytes / t_new / 1e3,
               wbytes / t_u2 / 1e3);
        check_("shape");
    }
    printf("both launches: old %.2f us  new %.2f us  (%+5.1f%%)  weights %.2f MB at 448 GB/s = %.2f us\n", tot_old,
           tot_new, 100.0 * (tot_new - tot_old) / tot_old, tot_bytes / 1e6, tot_bytes / 448e9 * 1e6);
    return 0;
}
